import time
from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.embeddings import EMBEDDING_MODEL, embed_query
from app.reranker import MAX_RERANK_CANDIDATES, rerank_candidates
from app.schemas import SearchFilters


VECTOR_CANDIDATE_LIMIT = 50
FUSED_CANDIDATE_LIMIT = 30
RRF_K = 60

JOB_FIELDS = """
    j.id, j.external_id, j.title, c.name AS company, j.location, j.is_remote,
    j.employment_type, j.seniority, j.description, j.source_url
"""


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    rrf_k: int = RRF_K,
    limit: int = FUSED_CANDIDATE_LIMIT,
) -> list[tuple[int, float]]:
    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    order = 0
    for ranking in rankings:
        seen_in_ranking: set[int] = set()
        for rank, job_id in enumerate(ranking, start=1):
            if job_id in seen_in_ranking:
                continue
            seen_in_ranking.add(job_id)
            if job_id not in scores:
                scores[job_id] = 0.0
                first_seen[job_id] = order
                order += 1
            scores[job_id] += 1.0 / (rrf_k + rank)

    ranked_ids = sorted(scores, key=lambda job_id: (-scores[job_id], first_seen[job_id]))
    return [(job_id, scores[job_id]) for job_id in ranked_ids[:limit]]


def _where_clause(filters: SearchFilters | None) -> tuple[str, list[Any]]:
    clauses = ["j.is_active IS TRUE"]
    parameters: list[Any] = []
    if filters is None:
        return " AND ".join(clauses), parameters

    if filters.location:
        clauses.append(
            "j.location IS NOT NULL AND position(lower(%s) in lower(j.location)) > 0"
        )
        parameters.append(filters.location)
    if filters.remote is not None:
        clauses.append("j.is_remote = %s")
        parameters.append(filters.remote)
    if filters.seniority:
        clauses.append("j.seniority IS NOT NULL AND lower(j.seniority) = lower(%s)")
        parameters.append(filters.seniority)
    return " AND ".join(clauses), parameters


def _vector_rows(
    connection: psycopg.Connection[Any],
    query: str,
    filters: SearchFilters | None,
    limit: int,
) -> tuple[list[dict[str, Any]], float]:
    where_sql, filter_parameters = _where_clause(filters)
    started = time.perf_counter()
    query_vector = Vector(embed_query(query))
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            f"""
            SELECT {JOB_FIELDS}, 1 - (e.embedding <=> %s) AS vector_score
            FROM jobs AS j
            LEFT JOIN companies AS c ON c.id = j.company_id
            JOIN job_embeddings AS e ON e.job_id = j.id
            WHERE {where_sql}
              AND e.model = %s
              AND e.content_hash = j.content_hash
            ORDER BY e.embedding <=> %s, j.id
            LIMIT %s
            """,
            [
                query_vector,
                *filter_parameters,
                EMBEDDING_MODEL,
                query_vector,
                limit,
            ],
        )
        rows = cursor.fetchall()
    return rows, (time.perf_counter() - started) * 1000


def _full_text_rows(
    connection: psycopg.Connection[Any],
    query: str,
    filters: SearchFilters | None,
    limit: int,
) -> tuple[list[dict[str, Any]], float]:
    where_sql, filter_parameters = _where_clause(filters)
    started = time.perf_counter()
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            f"""
            WITH parsed_query AS (
                SELECT websearch_to_tsquery('english', %s) AS tsquery
            )
            SELECT {JOB_FIELDS},
                   ts_rank_cd(j.search_tsv, parsed_query.tsquery) AS text_score
            FROM jobs AS j
            LEFT JOIN companies AS c ON c.id = j.company_id
            CROSS JOIN parsed_query
            WHERE {where_sql}
              AND j.search_tsv @@ parsed_query.tsquery
            ORDER BY text_score DESC, j.id
            LIMIT %s
            """,
            [query, *filter_parameters, limit],
        )
        rows = cursor.fetchall()
    return rows, (time.perf_counter() - started) * 1000


def _search_row(row: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "id": row["id"],
        "external_id": row["external_id"],
        "title": row["title"],
        "company": row["company"],
        "location": row["location"],
        "is_remote": row["is_remote"],
        "employment_type": row["employment_type"],
        "seniority": row["seniority"],
        "description": row["description"][:500],
        "description_full": row["description"],
        "source_url": row["source_url"],
        "score": score,
        "reason": None,
    }


def vector_only_search(
    database_url: str,
    query: str,
    top_k: int,
    filters: SearchFilters | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        register_vector(connection)
        rows, vector_ms = _vector_rows(connection, query, filters, top_k)
    results = [_search_row(row, float(row["vector_score"])) for row in rows]
    return {
        "results": results,
        "reranked": False,
        "latency_ms": {
            "vector": round(vector_ms, 3),
            "total": round((time.perf_counter() - started) * 1000, 3),
        },
    }


def full_text_only_search(
    database_url: str,
    query: str,
    top_k: int,
    filters: SearchFilters | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        rows, full_text_ms = _full_text_rows(connection, query, filters, top_k)
    results = [_search_row(row, float(row["text_score"])) for row in rows]
    return {
        "results": results,
        "reranked": False,
        "latency_ms": {
            "full_text": round(full_text_ms, 3),
            "total": round((time.perf_counter() - started) * 1000, 3),
        },
    }


def hybrid_search(
    database_url: str,
    query: str,
    top_k: int,
    filters: SearchFilters | None = None,
    rerank: bool = False,
    *,
    log_search: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        register_vector(connection)

        vector_rows, vector_ms = _vector_rows(
            connection,
            query,
            filters,
            VECTOR_CANDIDATE_LIMIT,
        )
        text_rows, full_text_ms = _full_text_rows(
            connection,
            query,
            filters,
            VECTOR_CANDIDATE_LIMIT,
        )

        rrf_started = time.perf_counter()
        vector_ids = [row["id"] for row in vector_rows]
        text_ids = [row["id"] for row in text_rows]
        fused = reciprocal_rank_fusion(
            [vector_ids, text_ids],
            rrf_k=RRF_K,
            limit=FUSED_CANDIDATE_LIMIT,
        )
        rows_by_id = {row["id"]: row for row in vector_rows}
        rows_by_id.update({row["id"]: row for row in text_rows})
        results = [
            _search_row(rows_by_id[job_id], score)
            for job_id, score in fused[:top_k]
        ]
        rrf_ms = (time.perf_counter() - rrf_started) * 1000
        reranked = False
        latency_ms = {
            "vector": round(vector_ms, 3),
            "full_text": round(full_text_ms, 3),
            "rrf": round(rrf_ms, 3),
            "total": round((time.perf_counter() - started) * 1000, 3),
        }
        if rerank:
            rerank_started = time.perf_counter()
            remaining_candidates = results[MAX_RERANK_CANDIDATES:]
            rerank_result = rerank_candidates(
                query,
                results[:MAX_RERANK_CANDIDATES],
            )
            if rerank_result.reranked:
                remaining_candidates = [
                    {
                        **candidate,
                        "score": 0.0,
                        "reason": "Not sent to the re-ranker.",
                    }
                    for candidate in remaining_candidates
                ]
            results = rerank_result.candidates + remaining_candidates
            reranked = rerank_result.reranked
            latency_ms["rerank"] = round(
                (time.perf_counter() - rerank_started) * 1000,
                3,
            )
            latency_ms["total"] = round((time.perf_counter() - started) * 1000, 3)

        if log_search:
            filter_log = filters.model_dump(exclude_none=True) if filters else {}
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO search_logs (query, filters, top_k, reranked, latency_ms)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (query, Jsonb(filter_log), top_k, reranked, Jsonb(latency_ms)),
                )

    return {"results": results, "reranked": reranked, "latency_ms": latency_ms}


def get_job(database_url: str, job_id: int) -> dict[str, Any] | None:
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"""
                SELECT {JOB_FIELDS}, j.skills, j.posted_at, j.is_active
                FROM jobs AS j
                LEFT JOIN companies AS c ON c.id = j.company_id
                WHERE j.id = %s
                """,
                (job_id,),
            )
            return cursor.fetchone()
