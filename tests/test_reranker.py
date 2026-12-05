import httpx
import pytest

from app.reranker import clear_rerank_cache, rerank_candidates


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    clear_rerank_cache()


def candidate(job_id: int, score: float) -> dict:
    return {
        "id": job_id,
        "title": f"Engineer {job_id}",
        "company": "Example Co",
        "location": "Remote",
        "description": "Build software systems.",
        "score": score,
        "reason": None,
    }


def set_groq_config(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")


def response_with_content(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )


def test_reranker_parses_fenced_json_and_fills_missing_candidates(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    monkeypatch.setattr(
        "app.reranker.httpx.post",
        lambda *_args, **_kwargs: response_with_content(
            """Ranking results:
            ```json
            [
              {"job_id": 2, "score": 9.5, "reason": "Strong Python and data match."},
              {"job_id": 1, "score": 7, "reason": "Relevant software engineering background."}
            ]
            ```"""
        ),
    )

    result = rerank_candidates(
        "python data engineer",
        [candidate(1, 0.03), candidate(2, 0.02), candidate(3, 0.01)],
    )

    assert result.reranked is True
    assert [item["id"] for item in result.candidates] == [2, 1, 3]
    assert [item["score"] for item in result.candidates] == [9.5, 7.0, 0.0]
    assert result.candidates[-1]["reason"] == "Not included in the re-ranker response."


def test_successful_rerank_is_cached_by_query_and_candidate_ids(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    calls = 0

    def fake_post(_url, *, headers, json, timeout):
        nonlocal calls
        calls += 1
        assert headers["Authorization"] == "Bearer test-key"
        assert json["model"] == "test-model"
        assert timeout == 10.0
        return response_with_content(
            '[{"job_id": 1, "score": 8, "reason": "Relevant engineering experience."}]'
        )

    monkeypatch.setattr("app.reranker.httpx.post", fake_post)
    candidates = [candidate(1, 0.03)]

    first = rerank_candidates("software engineer", candidates)
    updated_candidate = {**candidate(1, 0.03), "title": "Updated title"}
    second = rerank_candidates("software engineer", [updated_candidate])

    assert first.reranked and second.reranked
    assert calls == 1
    assert second.candidates[0]["title"] == "Updated title"
    assert second.candidates[0]["score"] == first.candidates[0]["score"]


def test_broken_llm_response_falls_back_to_rrf_order(monkeypatch, caplog) -> None:
    set_groq_config(monkeypatch)

    def timeout(*_args, **_kwargs):
        raise httpx.ReadTimeout("request timed out")

    monkeypatch.setattr("app.reranker.httpx.post", timeout)
    candidates = [candidate(7, 0.03), candidate(4, 0.02), candidate(9, 0.01)]

    result = rerank_candidates("backend developer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates
    assert "returning RRF order" in caplog.text


def test_invalid_candidate_id_falls_back_to_rrf_order(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    monkeypatch.setattr(
        "app.reranker.httpx.post",
        lambda *_args, **_kwargs: response_with_content(
            '[{"job_id": 99, "score": 8, "reason": "Relevant engineering experience."}]'
        ),
    )
    candidates = [candidate(1, 0.03), candidate(2, 0.02)]

    result = rerank_candidates("software engineer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates


def test_reasons_over_25_words_fall_back_to_rrf_order(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    long_reason = " ".join(["word"] * 26)
    monkeypatch.setattr(
        "app.reranker.httpx.post",
        lambda *_args, **_kwargs: response_with_content(
            f'[{{"job_id": 1, "score": 8, "reason": "{long_reason}"}}]'
        ),
    )
    candidates = [candidate(1, 0.03)]

    result = rerank_candidates("software engineer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates


def test_malformed_json_falls_back_to_rrf_order(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    monkeypatch.setattr(
        "app.reranker.httpx.post",
        lambda *_args, **_kwargs: response_with_content("not valid json"),
    )
    candidates = [candidate(1, 0.03), candidate(2, 0.02)]

    result = rerank_candidates("software engineer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates


def test_rate_limit_falls_back_to_rrf_order(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    monkeypatch.setattr(
        "app.reranker.httpx.post",
        lambda *_args, **_kwargs: httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        ),
    )
    candidates = [candidate(1, 0.03), candidate(2, 0.02)]

    result = rerank_candidates("software engineer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates


def test_rate_limit_retries_once_before_falling_back(monkeypatch) -> None:
    set_groq_config(monkeypatch)
    calls = 0
    sleeps = []

    def fake_post(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        )

    monkeypatch.setattr("app.reranker.httpx.post", fake_post)
    monkeypatch.setattr("app.reranker.time.sleep", sleeps.append)
    candidates = [candidate(1, 0.03), candidate(2, 0.02)]

    result = rerank_candidates("software engineer", candidates)

    assert calls == 2
    assert sleeps == [1.0]
    assert result.reranked is False


def test_missing_groq_configuration_falls_back_to_rrf_order(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    candidates = [candidate(1, 0.03)]

    result = rerank_candidates("software engineer", candidates)

    assert result.reranked is False
    assert result.candidates == candidates


def test_reranker_rejects_more_than_twenty_candidates() -> None:
    with pytest.raises(ValueError, match="At most 20 candidates"):
        rerank_candidates(
            "software engineer",
            [candidate(job_id, 0.01) for job_id in range(1, 22)],
        )
