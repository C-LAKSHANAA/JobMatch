import csv
import json

import pytest

from eval.judgments import JUDGING_COLUMNS
from eval.run import build_pool, percentile, run_evaluation


def test_percentile_interpolates_between_observations() -> None:
    assert percentile([0.0, 10.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0], 95) == pytest.approx(2.9)


def test_build_pool_unions_variant_results_and_leaves_labels_blank() -> None:
    query = [(1, "python engineer")]
    results = {
        "A": {1: {"results": [{"id": 10, "title": "A", "company": "Co", "description": "A"}]}},
        "B": {1: {"results": [{"id": 10, "title": "A", "company": "Co", "description": "A"},
                               {"id": 11, "title": "B", "company": "Co", "description": "B"}]}},
        "C": {1: {"results": [{"id": 12, "title": "C", "company": "Co", "description": "C"}]}},
        "D": {1: {"results": [{"id": 13, "title": "D", "company": "Co", "description": "D"}]}},
    }

    pool = build_pool(query, results)

    assert {row["job_id"] for row in pool} == {10, 11, 12, 13}
    assert all(row["relevance"] == "" for row in pool)


def test_runner_performs_all_variants_and_writes_blank_pool_and_results(
    tmp_path,
    monkeypatch,
) -> None:
    query_path = tmp_path / "queries.csv"
    with query_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["query_id", "query"])
        writer.writerows((query_id, f"query {query_id}") for query_id in range(1, 14))

    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    calls = []

    def fake_run_variant(_database_url, variant, query):
        calls.append((variant, query))
        job_id = ord(variant) * 1000 + int(query.split()[-1])
        return {
            "results": [
                {
                    "id": job_id,
                    "title": f"Job {job_id}",
                    "company": "Example Co",
                    "description": "Job summary",
                }
            ],
            "reranked": variant == "D",
            "latency_ms": {"total": 1.0, "test_stage": 0.5},
        }

    monkeypatch.setattr("eval.run.run_variant", fake_run_variant)
    pool_path = tmp_path / "judging_pool.csv"
    results_path = tmp_path / "results.json"

    output = run_evaluation(
        queries_path=query_path,
        judgments_path=tmp_path / "judgments.csv",
        pool_path=pool_path,
        results_path=results_path,
    )

    with pool_path.open("r", encoding="utf-8", newline="") as source:
        pool = list(csv.DictReader(source))
    saved_results = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(calls) == 52
    assert output["request_count"] == 52
    assert output["judging_pool_rows"] == 52
    assert list(pool[0]) == list(JUDGING_COLUMNS)
    assert all(row["relevance"] == "" for row in pool)
    assert saved_results["metrics"] == {"A": None, "B": None, "C": None, "D": None}
    assert output["rerank_fallback_rate"]["rate"] == 0
