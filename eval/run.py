import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.config import get_database_url
from app.search import full_text_only_search, hybrid_search, vector_only_search
from eval.judgments import JUDGING_COLUMNS, load_judgments
from eval.metrics import mean_metrics
from scripts.ingest import host_accessible_database_url


VARIANTS = {
    "A": "Full-text only",
    "B": "Vector only",
    "C": "Hybrid RRF",
    "D": "Hybrid + LLM re-rank",
}
POOL_DEPTH = 8
EVALUATION_TOP_K = 20
SHUFFLE_SEED = 42
MIN_REQUESTS = 50


def load_queries(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("Query JSON must contain an array")
        queries = []
        seen_ids: set[int] = set()
        for line_number, row in enumerate(data, start=1):
            if not isinstance(row, dict):
                raise ValueError(f"Query JSON item {line_number} must be an object")
            try:
                query_id = int(row["query_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Query JSON item {line_number} has an invalid query_id") from exc
            query = str(row.get("query") or "").strip()
            if query_id < 1 or not query:
                raise ValueError(f"Query JSON item {line_number} needs a positive id and query")
            if query_id in seen_ids:
                raise ValueError("Query JSON has duplicate query_id")
            seen_ids.add(query_id)
            queries.append((query_id, query))
        if not queries:
            raise ValueError("Query JSON contains no queries")
        return queries

    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"query_id", "query"}.issubset(reader.fieldnames):
            raise ValueError("Query CSV must have query_id and query columns")

        queries = []
        seen_ids: set[int] = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                query_id = int(row["query_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Query CSV line {line_number} has an invalid query_id") from exc
            query = (row.get("query") or "").strip()
            if query_id < 1 or not query:
                raise ValueError(f"Query CSV line {line_number} needs a positive id and query")
            if query_id in seen_ids:
                raise ValueError(f"Query CSV has duplicate query_id {query_id}")
            seen_ids.add(query_id)
            queries.append((query_id, query))
    if not queries:
        raise ValueError("Query CSV contains no queries")
    return queries


def run_variant(
    database_url: str,
    variant: str,
    query: str,
) -> dict[str, Any]:
    if variant == "A":
        return full_text_only_search(database_url, query, EVALUATION_TOP_K)
    if variant == "B":
        return vector_only_search(database_url, query, EVALUATION_TOP_K)
    if variant == "C":
        return hybrid_search(
            database_url,
            query,
            EVALUATION_TOP_K,
            rerank=False,
            log_search=False,
        )
    if variant == "D":
        return hybrid_search(
            database_url,
            query,
            EVALUATION_TOP_K,
            rerank=True,
            log_search=False,
        )
    raise ValueError(f"Unknown evaluation variant: {variant}")


def build_pool(
    queries: list[tuple[int, str]],
    variant_results: dict[str, dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = []
    for query_id, query in queries:
        seen_job_ids: set[int] = set()
        query_rows = []
        for variant in VARIANTS:
            response = variant_results[variant][query_id]
            for result in response["results"][:POOL_DEPTH]:
                job_id = int(result["id"])
                if job_id in seen_job_ids:
                    continue
                title = str(result["title"])
                external_id = str(result.get("external_id") or "")
                description = str(result.get("description_full") or result["description"])
                if "[simulated addition]" in title.lower():
                    continue
                if external_id.lower().startswith("simulated-"):
                    continue
                if "[simulated new posting for incremental-ingestion testing.]".lower() in description.lower():
                    continue
                seen_job_ids.add(job_id)
                query_rows.append(
                    {
                        "query_id": query_id,
                        "query": query,
                        "job_id": job_id,
                        "title": title,
                        "company": result["company"] or "",
                        "location": result.get("location") or "",
                        "snippet": " ".join(description.split())[:900],
                        "relevance": "",
                    }
                )
        random.Random(SHUFFLE_SEED + query_id).shuffle(query_rows)
        rows.extend(query_rows)
    return rows


def write_pool(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=JUDGING_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize_latency(
    variant_results: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    summary = {}
    for variant, per_query in variant_results.items():
        stage_values: dict[str, list[float]] = {}
        for response in per_query.values():
            for stage, value in response["latency_ms"].items():
                stage_values.setdefault(stage, []).append(float(value))
        summary[variant] = {
            stage: {
                "p50": round(percentile(values, 50), 3),
                "p95": round(percentile(values, 95), 3),
                "samples": len(values),
            }
            for stage, values in stage_values.items()
        }
    return summary


def load_complete_judgments(
    path: Path,
    pool_rows: list[dict[str, Any]],
    query_ids: set[int],
) -> dict[int, dict[int, int]]:
    judgments = load_judgments(path, valid_query_ids=query_ids)
    expected = {(row["query_id"], row["job_id"]) for row in pool_rows}
    actual = {
        (query_id, job_id)
        for query_id, query_judgments in judgments.items()
        for job_id in query_judgments
    }
    if expected != actual:
        missing = len(expected - actual)
        extra = len(actual - expected)
        raise ValueError(
            f"Judgments must cover the current pool exactly "
            f"({missing} missing pairs, {extra} unexpected pairs)"
        )
    return judgments


def _format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def print_results(
    query_count: int,
    request_count: int,
    metrics: dict[str, dict[str, float] | None],
    latency: dict[str, dict[str, dict[str, float | int]]],
    fallback_rate: dict[str, float | int] | None,
    labels_loaded: bool,
) -> None:
    print(f"Queries: {query_count}; variant requests: {request_count}")
    if not labels_loaded:
        print("Ranking metrics: pending completed eval/judgments.csv labels")
    print()
    print("| Variant | Hit@5 | MRR@10 | nDCG@10 | Total p50 ms | Total p95 ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for variant, description in VARIANTS.items():
        metric = metrics[variant]
        total_latency = latency[variant]["total"]
        print(
            f"| {variant}: {description} "
            f"| {_format_metric(metric['Hit@5'] if metric else None)} "
            f"| {_format_metric(metric['MRR@10'] if metric else None)} "
            f"| {_format_metric(metric['nDCG@10'] if metric else None)} "
            f"| {total_latency['p50']:.3f} "
            f"| {total_latency['p95']:.3f} |"
        )

    print("\nLatency per stage (milliseconds; p50 / p95 / samples):")
    for variant, stages in latency.items():
        for stage, values in stages.items():
            print(
                f"  {variant} {stage}: {values['p50']:.3f} / "
                f"{values['p95']:.3f} / {values['samples']}"
            )
    if fallback_rate is not None:
        print(
            "\nRe-rank fallback rate: "
            f"{fallback_rate['fallbacks']}/{fallback_rate['attempts']} "
            f"({fallback_rate['rate']:.1%})"
        )


def run_evaluation(
    *,
    queries_path: Path,
    judgments_path: Path,
    pool_path: Path,
    results_path: Path,
) -> dict[str, Any]:
    paths = {
        queries_path.resolve(),
        judgments_path.resolve(),
        pool_path.resolve(),
        results_path.resolve(),
    }
    if len(paths) != 4:
        raise ValueError("Query, judgment, pool, and result files must be separate paths")

    queries = load_queries(queries_path)
    request_count = len(queries) * len(VARIANTS)
    if request_count < MIN_REQUESTS:
        raise ValueError(
            f"Evaluation needs at least {MIN_REQUESTS} variant requests; "
            f"the current query set produces {request_count}"
        )

    load_dotenv(".env")
    database_url = host_accessible_database_url(get_database_url())
    variant_results: dict[str, dict[int, dict[str, Any]]] = {
        variant: {} for variant in VARIANTS
    }
    for query_id, query in queries:
        for variant in VARIANTS:
            variant_results[variant][query_id] = run_variant(
                database_url,
                variant,
                query,
            )

    pool_rows = build_pool(queries, variant_results)
    write_pool(pool_path, pool_rows)

    judgments = None
    if judgments_path.exists():
        judgments = load_complete_judgments(
            judgments_path,
            pool_rows,
            {query_id for query_id, _ in queries},
        )

    metrics: dict[str, dict[str, float] | None] = {}
    for variant, per_query in variant_results.items():
        if judgments is None:
            metrics[variant] = None
        else:
            rankings = {
                query_id: [int(row["id"]) for row in response["results"]]
                for query_id, response in per_query.items()
            }
            metrics[variant] = mean_metrics(rankings, judgments)

    latency = summarize_latency(variant_results)
    rerank_attempts = len(queries)
    rerank_fallbacks = sum(
        not response["reranked"]
        for response in variant_results["D"].values()
    )
    fallback_rate = {
        "attempts": rerank_attempts,
        "fallbacks": rerank_fallbacks,
        "rate": rerank_fallbacks / rerank_attempts,
    }
    output = {
        "query_count": len(queries),
        "request_count": request_count,
        "metrics": metrics,
        "latency_ms": latency,
        "rerank_fallback_rate": fallback_rate,
        "judgments_loaded": judgments is not None,
        "judging_pool": _display_path(pool_path),
        "judging_pool_rows": len(pool_rows),
        "judgments_path": _display_path(judgments_path),
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print_results(
        len(queries),
        request_count,
        metrics,
        latency,
        fallback_rate,
        judgments is not None,
    )
    print(f"\nJudging pool: {_display_path(pool_path)} ({len(pool_rows)} rows)")
    print(f"Results JSON: {_display_path(results_path)}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the JobMatch retrieval evaluation.")
    parser.add_argument("--variants", choices=["all"], default="all")
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path(__file__).with_name("queries.json"),
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        default=Path(__file__).with_name("judgments.csv"),
    )
    parser.add_argument(
        "--pool-output",
        type=Path,
        default=Path(__file__).with_name("judging_pool.csv"),
    )
    parser.add_argument(
        "--results-output",
        type=Path,
        default=Path(__file__).with_name("results.json"),
    )
    args = parser.parse_args()
    run_evaluation(
        queries_path=args.queries,
        judgments_path=args.judgments,
        pool_path=args.pool_output,
        results_path=args.results_output,
    )


if __name__ == "__main__":
    main()
