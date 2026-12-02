import psycopg
from fastapi.testclient import TestClient

from app import main
from app.search import reciprocal_rank_fusion


def test_rrf_uses_reciprocal_ranks_and_stable_ties() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])

    assert fused[:2] == [
        (1, 1 / 61 + 1 / 62),
        (2, 1 / 61 + 1 / 62),
    ]
    assert fused[2:] == [(3, 1 / 63), (4, 1 / 63)]


def test_rrf_deduplicates_each_ranking_and_honors_limit() -> None:
    assert reciprocal_rank_fusion([[7, 7, 8], [9]], limit=2) == [
        (7, 1 / 61),
        (9, 1 / 61),
    ]


def test_rrf_rejects_invalid_parameters() -> None:
    try:
        reciprocal_rank_fusion([[1]], rrf_k=-1)
    except ValueError as exc:
        assert str(exc) == "rrf_k cannot be negative"
    else:
        raise AssertionError("negative rrf_k should be rejected")

    try:
        reciprocal_rank_fusion([[1]], limit=0)
    except ValueError as exc:
        assert str(exc) == "limit must be at least 1"
    else:
        raise AssertionError("zero limit should be rejected")


def test_search_validates_request_and_passes_filters(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    captured = {}

    def fake_search(_database_url, query, top_k, filters, rerank):
        captured.update(query=query, top_k=top_k, filters=filters, rerank=rerank)
        return {
            "results": [],
            "reranked": False,
            "latency_ms": {"vector": 1.0, "full_text": 2.0, "rrf": 0.1, "total": 3.2},
        }

    monkeypatch.setattr(main, "hybrid_search", fake_search)
    client = TestClient(main.app)

    response = client.post(
        "/search",
        json={
            "query": "  software engineer  ",
            "top_k": 5,
            "rerank": False,
            "filters": {
                "location": "  Boston ",
                "remote": False,
                "seniority": "Mid-Senior",
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["reranked"] is False
    assert captured["query"] == "software engineer"
    assert captured["top_k"] == 5
    assert captured["filters"].model_dump() == {
        "location": "Boston",
        "remote": False,
        "seniority": "Mid-Senior",
    }
    assert captured["rerank"] is False


def test_search_rejects_invalid_input(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    client = TestClient(main.app)

    assert client.post("/search", json={"query": "   "}).status_code == 422
    assert client.post("/search", json={"query": "developer", "top_k": 0}).status_code == 422
    assert client.post("/search", json={"query": "developer", "top_k": True}).status_code == 422
    assert client.post(
        "/search",
        json={"query": "developer", "filters": {"unknown": "value"}},
    ).status_code == 422


def test_search_passes_rerank_request_to_pipeline(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    captured = {}

    def fake_search(_database_url, _query, _top_k, _filters, rerank):
        captured["rerank"] = rerank
        return {
            "results": [],
            "reranked": False,
            "latency_ms": {"vector": 0.0, "full_text": 0.0, "rrf": 0.0, "total": 0.0},
        }

    monkeypatch.setattr(main, "hybrid_search", fake_search)

    response = TestClient(main.app).post(
        "/search",
        json={"query": "developer", "rerank": True},
    )

    assert response.status_code == 200
    assert captured["rerank"] is True
    assert response.json()["reranked"] is False


def test_search_reports_database_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")

    def fail_search(*_args, **_kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(main, "hybrid_search", fail_search)

    response = TestClient(main.app).post("/search", json={"query": "developer"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Search unavailable"}


def test_job_detail_returns_404_for_missing_job(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    monkeypatch.setattr(main, "get_job", lambda _database_url, _job_id: None)

    response = TestClient(main.app).get("/jobs/999999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Job not found"}
