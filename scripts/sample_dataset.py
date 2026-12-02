import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path


SEED = 42
SAMPLE_PER_GROUP = 2_000
REQUIRED_COLUMNS = {"job_id", "title", "company_name", "description"}
TECH_TITLE = re.compile(
    r"\b(engineer(?:ing)?|developer|software|data|machine learning|"
    r"analyst|devops|intern|programmer|programming|scientist|"
    r"database|cloud|cybersecurity|information technology|"
    r"artificial intelligence|analytics|frontend|backend|full stack)\b",
    re.IGNORECASE,
)


def normalize_whitespace(value: str | None) -> str:
    return " ".join((value or "").split())


def reservoir_add(
    reservoir: list[dict[str, str]],
    row: dict[str, str],
    rows_seen: int,
    limit: int,
    rng: random.Random,
) -> int:
    rows_seen += 1
    if len(reservoir) < limit:
        reservoir.append(row)
    else:
        index = rng.randrange(rows_seen)
        if index < limit:
            reservoir[index] = row
    return rows_seen


def require_columns(fieldnames: list[str] | None) -> list[str]:
    if fieldnames is None:
        raise ValueError("CSV has no header row")
    missing = REQUIRED_COLUMNS.difference(fieldnames)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    return fieldnames


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_sample(
    input_path: Path,
    output_path: Path,
    *,
    seed: int = SEED,
    per_group: int = SAMPLE_PER_GROUP,
) -> dict[str, int | str]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")
    if per_group < 1:
        raise ValueError("per_group must be at least 1")

    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    rng = random.Random(seed)
    tech_reservoir: list[dict[str, str]] = []
    other_reservoir: list[dict[str, str]] = []
    seen_job_ids: set[str] = set()
    seen_content: set[tuple[str, str, str]] = set()
    stats = {
        "rows_read": 0,
        "dropped_missing_job_id": 0,
        "dropped_empty_title": 0,
        "dropped_empty_description": 0,
        "dropped_short_description": 0,
        "duplicate_job_ids": 0,
        "duplicate_content": 0,
        "eligible_tech_titles": 0,
        "eligible_other_titles": 0,
    }

    with input_path.open("r", encoding="utf-8-sig", newline="", errors="replace") as source:
        reader = csv.DictReader(source)
        fieldnames = require_columns(reader.fieldnames)
        for row in reader:
            stats["rows_read"] += 1
            job_id = normalize_whitespace(row.get("job_id"))
            title = normalize_whitespace(row.get("title"))
            description = normalize_whitespace(row.get("description"))
            company = normalize_whitespace(row.get("company_name"))

            if not job_id:
                stats["dropped_missing_job_id"] += 1
                continue
            if not title:
                stats["dropped_empty_title"] += 1
                continue
            if not description:
                stats["dropped_empty_description"] += 1
                continue
            if len(description) < 200:
                stats["dropped_short_description"] += 1
                continue
            if job_id in seen_job_ids:
                stats["duplicate_job_ids"] += 1
                continue
            seen_job_ids.add(job_id)

            description_hash = hashlib.sha256(description.encode("utf-8")).hexdigest()
            content_key = (title, company, description_hash)
            if content_key in seen_content:
                stats["duplicate_content"] += 1
                continue
            seen_content.add(content_key)

            cleaned_row = {key: value or "" for key, value in row.items() if key is not None}
            if TECH_TITLE.search(title):
                stats["eligible_tech_titles"] += 1
                reservoir_add(
                    tech_reservoir,
                    cleaned_row,
                    stats["eligible_tech_titles"],
                    per_group,
                    rng,
                )
            else:
                stats["eligible_other_titles"] += 1
                reservoir_add(
                    other_reservoir,
                    cleaned_row,
                    stats["eligible_other_titles"],
                    per_group,
                    rng,
                )

    sample = tech_reservoir + other_reservoir
    rng.shuffle(sample)
    write_rows(output_path, fieldnames, sample)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "seed": seed,
        "rows_read": stats["rows_read"],
        "dropped_missing_job_id": stats["dropped_missing_job_id"],
        "dropped_empty_title": stats["dropped_empty_title"],
        "dropped_empty_description": stats["dropped_empty_description"],
        "dropped_short_description": stats["dropped_short_description"],
        "duplicate_job_ids": stats["duplicate_job_ids"],
        "duplicate_content": stats["duplicate_content"],
        "eligible_tech_titles": stats["eligible_tech_titles"],
        "eligible_other_titles": stats["eligible_other_titles"],
        "selected_tech_titles": len(tech_reservoir),
        "selected_random_distractors": len(other_reservoir),
        "rows_written": len(sample),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reproducible stratified job sample.")
    parser.add_argument("input", type=Path, help="Path to Kaggle job_postings.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/samples/job_postings_sample.csv"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--per-group", type=int, default=SAMPLE_PER_GROUP)
    args = parser.parse_args()
    print(json.dumps(make_sample(args.input, args.output, seed=args.seed, per_group=args.per_group), indent=2))


if __name__ == "__main__":
    main()
