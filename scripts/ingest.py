import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg
from dotenv import load_dotenv
from pgvector import Vector

from app.config import get_database_url


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
JOB_BATCH_SIZE = 200
EMBED_BATCH_SIZE = 64
TRUE_VALUES = {"1", "1.0", "true", "yes"}
FALSE_VALUES = {"0", "0.0", "false", "no"}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class JobRecord:
    external_id: str
    company_name: str | None
    title: str
    location: str | None
    is_remote: bool | None
    employment_type: str | None
    seniority: str | None
    description: str
    skills: tuple[str, ...]
    posted_at: datetime | None
    source_url: str | None
    content_hash: str


def normalize_whitespace(value: str | None) -> str:
    return " ".join((value or "").split())


def optional_text(value: str | None) -> str | None:
    normalized = normalize_whitespace(value)
    return normalized or None


def parse_remote(value: str | None) -> bool | None:
    normalized = (value or "").strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    return None


def parse_epoch_milliseconds(value: str | None) -> datetime | None:
    normalized = (value or "").strip()
    if not normalized:
        return None
    try:
        milliseconds = int(Decimal(normalized))
        return EPOCH + timedelta(milliseconds=milliseconds)
    except (InvalidOperation, OverflowError, ValueError):
        return None


def parse_posted_at(original_value: str | None, listed_value: str | None) -> datetime | None:
    return parse_epoch_milliseconds(original_value) or parse_epoch_milliseconds(listed_value)


def calculate_content_hash(
    title: str,
    company_name: str | None,
    description: str,
) -> str:
    normalized_parts = (
        normalize_whitespace(title),
        normalize_whitespace(company_name),
        normalize_whitespace(description),
    )
    payload = "\x1e".join(normalized_parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def record_from_csv(row: dict[str, str]) -> JobRecord | None:
    external_id = normalize_whitespace(row.get("job_id"))
    title = normalize_whitespace(row.get("title"))
    description = normalize_whitespace(row.get("description"))
    if not external_id or not title or not description:
        return None

    company_name = optional_text(row.get("company_name"))
    skills_description = normalize_whitespace(row.get("skills_desc"))
    if skills_description:
        description = f"{description}\n\nSkills and requirements:\n{skills_description}"
    skills: tuple[str, ...] = ()
    return JobRecord(
        external_id=external_id,
        company_name=company_name,
        title=title,
        location=optional_text(row.get("location")),
        is_remote=parse_remote(row.get("remote_allowed")),
        employment_type=optional_text(row.get("formatted_work_type")),
        seniority=optional_text(row.get("formatted_experience_level")),
        description=description,
        skills=skills,
        posted_at=parse_posted_at(
            row.get("original_listed_time"),
            row.get("listed_time"),
        ),
        source_url=optional_text(row.get("job_posting_url")),
        content_hash=calculate_content_hash(title, company_name, description),
    )


def load_records(path: Path) -> tuple[list[JobRecord], dict[str, int]]:
    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    required = {"job_id", "title", "company_name", "description"}
    stats = {"input_rows": 0, "skipped_invalid": 0, "duplicate_job_ids": 0}
    records: list[JobRecord] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            stats["input_rows"] += 1
            record = record_from_csv(row)
            if record is None:
                stats["skipped_invalid"] += 1
                continue
            if record.external_id in seen_ids:
                stats["duplicate_job_ids"] += 1
                continue
            seen_ids.add(record.external_id)
            records.append(record)
    return records, stats


def record_values(record: JobRecord) -> tuple[Any, ...]:
    return (
        record.company_name,
        record.title,
        record.location,
        record.is_remote,
        record.employment_type,
        record.seniority,
        record.description,
        list(record.skills),
        record.posted_at,
        record.content_hash,
        True,
        record.source_url,
    )


def embedding_text(title: str, company_name: str, description: str, skills: list[str]) -> str:
    skill_text = ", ".join(skills)
    return f"{title} at {company_name or 'unknown company'}. Skills: {skill_text}. {description}"


def host_accessible_database_url(database_url: str) -> str:
    parts = urlsplit(database_url)
    if parts.hostname != "db":
        return database_url

    user_info = parts.netloc.rsplit("@", 1)
    host = f"localhost:{parts.port}" if parts.port is not None else "localhost"
    netloc = f"{user_info[0]}@{host}" if len(user_info) == 2 else host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def embed_jobs(
    connection: psycopg.Connection[Any],
    job_ids: list[int],
    model: Any | None,
) -> tuple[int, Any | None]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT j.id, j.title, COALESCE(c.name, ''), j.description, j.skills,
                   j.content_hash
            FROM jobs AS j
            LEFT JOIN companies AS c ON c.id = j.company_id
            LEFT JOIN job_embeddings AS e ON e.job_id = j.id
            WHERE j.id = ANY(%s)
              AND (e.job_id IS NULL OR e.model <> %s OR e.content_hash <> j.content_hash)
            ORDER BY j.id
            """,
            (job_ids, EMBEDDING_MODEL),
        )
        stale_jobs = cursor.fetchall()

    if not stale_jobs:
        return 0, model

    if model is None:
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name=EMBEDDING_MODEL)

    for start in range(0, len(stale_jobs), EMBED_BATCH_SIZE):
        batch = stale_jobs[start : start + EMBED_BATCH_SIZE]
        texts = [
            embedding_text(title, company_name, description, skills)
            for _, title, company_name, description, skills, _ in batch
        ]
        vectors = model.embed(texts, batch_size=EMBED_BATCH_SIZE)
        rows = [
            (
                int(job_id),
                EMBEDDING_MODEL,
                content_hash,
                Vector([float(value) for value in vector]),
            )
            for (job_id, _, _, _, _, content_hash), vector in zip(batch, vectors, strict=True)
        ]
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO job_embeddings (job_id, model, content_hash, embedding)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (job_id) DO UPDATE SET
                    model = EXCLUDED.model,
                    content_hash = EXCLUDED.content_hash,
                    embedding = EXCLUDED.embedding,
                    embedded_at = now()
                """,
                rows,
            )
    return len(stale_jobs), model


def ingest_batch(
    connection: psycopg.Connection[Any],
    records: list[JobRecord],
    model: Any | None,
) -> tuple[dict[str, int], Any | None]:
    counts = {"inserted": 0, "updated": 0, "unchanged": 0, "embedded": 0}
    company_names = sorted(
        {record.company_name for record in records if record.company_name is not None}
    )
    with connection.transaction():
        with connection.cursor() as cursor:
            if company_names:
                cursor.execute(
                    """
                    INSERT INTO companies (name)
                    SELECT unnest(%s::text[])
                    ON CONFLICT (name) DO NOTHING
                    """,
                    (company_names,),
                )
                cursor.execute(
                    "SELECT name, id FROM companies WHERE name = ANY(%s)",
                    (company_names,),
                )
                company_ids = {name: company_id for name, company_id in cursor.fetchall()}
            else:
                company_ids = {}

            external_ids = [record.external_id for record in records]
            cursor.execute(
                """
                SELECT j.id, j.external_id, c.name, j.title, j.location, j.is_remote,
                       j.employment_type, j.seniority, j.description, j.skills,
                       j.posted_at, j.content_hash, j.is_active, j.source_url
                FROM jobs AS j
                LEFT JOIN companies AS c ON c.id = j.company_id
                WHERE j.external_id = ANY(%s)
                """,
                (external_ids,),
            )
            existing = {
                row[1]: (row[0], tuple(row[2:]))
                for row in cursor.fetchall()
            }

            job_ids: list[int] = []
            for record in records:
                current = existing.get(record.external_id)
                if current is None:
                    cursor.execute(
                        """
                        INSERT INTO jobs (
                            external_id, company_id, title, location, is_remote,
                            employment_type, seniority, description, skills, posted_at,
                            source_url, content_hash, is_active, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, now())
                        RETURNING id
                        """,
                        (
                            record.external_id,
                            company_ids.get(record.company_name),
                            record.title,
                            record.location,
                            record.is_remote,
                            record.employment_type,
                            record.seniority,
                            record.description,
                            list(record.skills),
                            record.posted_at,
                            record.source_url,
                            record.content_hash,
                        ),
                    )
                    job_ids.append(cursor.fetchone()[0])
                    counts["inserted"] += 1
                    continue

                job_id, current_values = current
                target_values = record_values(record)
                job_ids.append(job_id)
                if current_values == target_values:
                    counts["unchanged"] += 1
                    continue

                cursor.execute(
                    """
                    UPDATE jobs SET company_id = %s, title = %s, location = %s,
                        is_remote = %s, employment_type = %s, seniority = %s,
                        description = %s, skills = %s, posted_at = %s,
                        content_hash = %s, is_active = TRUE, source_url = %s,
                        updated_at = now()
                    WHERE id = %s
                    """,
                    (
                        company_ids.get(record.company_name),
                        record.title,
                        record.location,
                        record.is_remote,
                        record.employment_type,
                        record.seniority,
                        record.description,
                        list(record.skills),
                        record.posted_at,
                        record.content_hash,
                        record.source_url,
                        job_id,
                    ),
                )
                counts["updated"] += 1

        embedded, model = embed_jobs(connection, job_ids, model)
        counts["embedded"] = embedded
    return counts, model


def run_ingest(path: Path, database_url: str, *, full_feed: bool) -> dict[str, int]:
    records, input_stats = load_records(path)
    if not records:
        raise ValueError("No valid postings found; refusing to run an empty ingestion")

    totals = {
        "input_rows": input_stats["input_rows"],
        "seen": len(records),
        "skipped_invalid": input_stats["skipped_invalid"],
        "duplicate_job_ids": input_stats["duplicate_job_ids"],
        "inserted": 0,
        "updated": 0,
        "unchanged": 0,
        "deactivated": 0,
        "embedded": 0,
    }
    model = None
    with psycopg.connect(database_url) as connection:
        from pgvector.psycopg import register_vector

        register_vector(connection)
        for start in range(0, len(records), JOB_BATCH_SIZE):
            batch_counts, model = ingest_batch(
                connection,
                records[start : start + JOB_BATCH_SIZE],
                model,
            )
            for key, value in batch_counts.items():
                totals[key] += value

        if full_feed:
            external_ids = [record.external_id for record in records]
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        UPDATE jobs SET is_active = FALSE, updated_at = now()
                        WHERE is_active = TRUE AND NOT (external_id = ANY(%s))
                        """,
                        (external_ids,),
                    )
                    totals["deactivated"] = cursor.rowcount
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally ingest a job-postings CSV.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--full-feed",
        action="store_true",
        help="Deactivate existing jobs absent from this complete input feed.",
    )
    args = parser.parse_args()
    load_dotenv()
    database_url = host_accessible_database_url(get_database_url())
    print(json.dumps(run_ingest(args.csv_path, database_url, full_feed=args.full_feed), indent=2))


if __name__ == "__main__":
    main()
