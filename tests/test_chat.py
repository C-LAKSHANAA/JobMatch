import json
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from app import chat, main
from app.chat import ChatResult, ChatServiceError, ChatSessionNotFound
from app.schemas import SearchJobsArguments


SESSION_ID = UUID("65b79fc7-260e-49ef-aefe-e88f12db5a8e")


def job_result() -> dict:
    return {
        "id": 7,
        "external_id": "job-7",
        "title": "Python Data Engineer",
        "company": "Example Co",
        "location": "Remote",
        "is_remote": True,
        "employment_type": "Full-time",
        "seniority": "Mid-Senior",
        "description": "Build data pipelines with Python.",
        "source_url": "https://example.test/jobs/7",
        "score": 0.03,
        "reason": None,
    }


def response_with_message(message: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": message}]},
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )


def test_chat_calls_search_tool_and_persists_turn(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    history = [
        {"role": "user", "content": "I want remote work"},
        {"role": "assistant", "content": "I can look for remote jobs."},
    ]
    monkeypatch.setattr(chat, "_load_history", lambda _url, _session_id: history)
    searches = []
    monkeypatch.setattr(
        chat,
        "hybrid_search",
        lambda *args, **kwargs: (
            searches.append((args, kwargs))
            or {
                "results": [job_result()],
                "reranked": False,
                "latency_ms": {"total": 1.0},
            }
        ),
    )
    saved_turns = []
    monkeypatch.setattr(
        chat,
        "_save_turn",
        lambda *args: saved_turns.append(args),
    )
    calls = []

    def fake_post(_url, *, headers, json, timeout):
        calls.append((headers, json, timeout))
        if len(calls) == 1:
            return response_with_message(
                {
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "search_jobs",
                                "arguments": (
                                    '{"query":"remote Python data engineer",'
                                    '"top_k":3,"filters":{"remote":true}}'
                                ),
                            },
                        }
                    ]
                }
            )
        return response_with_message({"content": "I found a remote Python role."})

    monkeypatch.setattr(chat.httpx, "post", fake_post)

    result = chat.chat_with_jobs(
        "postgresql://test:test@localhost/test",
        "Show me similar remote roles",
        SESSION_ID,
    )

    assert result.session_id == SESSION_ID
    assert result.reply == "I found a remote Python role."
    assert result.search_results == [job_result()]
    assert calls[0][0]["Authorization"] == "Bearer test-key"
    assert calls[0][1]["model"] == "test-model"
    assert calls[0][1]["tool_choice"]["function"]["name"] == "search_jobs"
    assert calls[0][1]["messages"][1:3] == history
    assert searches[0][0][1:] == (
        "remote Python data engineer",
        3,
        SearchJobsArguments.model_validate(
            {
                "query": "remote Python data engineer",
                "top_k": 3,
                "filters": {"remote": True},
            }
        ).filters,
    )
    tool_result = json.loads(calls[1][1]["messages"][-1]["content"])
    assert tool_result["results"][0]["id"] == 7
    assert saved_turns == [
        (
            "postgresql://test:test@localhost/test",
            SESSION_ID,
            "Show me similar remote roles",
            "I found a remote Python role.",
        )
    ]


def test_chat_rejects_malformed_tool_call_without_persisting(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    monkeypatch.setattr(chat, "_load_history", lambda *_args: [])
    monkeypatch.setattr(
        chat,
        "_request_completion",
        lambda *_args, **_kwargs: {"content": "No tool call"},
    )
    saved_turns = []
    monkeypatch.setattr(chat, "_save_turn", lambda *args: saved_turns.append(args))

    with pytest.raises(ChatServiceError, match="exactly one search_jobs"):
        chat.chat_with_jobs(
            "postgresql://test:test@localhost/test",
            "Find data roles",
            SESSION_ID,
        )

    assert saved_turns == []


def test_groq_http_failure_logs_status_without_response_body(monkeypatch, caplog) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    response = httpx.Response(
        401,
        text="sensitive provider response",
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )
    monkeypatch.setattr(chat.httpx, "post", lambda *_args, **_kwargs: response)

    with caplog.at_level("WARNING", logger="app.chat"):
        with pytest.raises(ChatServiceError, match="Groq chat request failed"):
            chat._request_completion([], use_search_tool=False)

    assert "HTTP 401" in caplog.text
    assert "sensitive provider response" not in caplog.text


def test_chat_creates_session_and_saves_first_turn(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    monkeypatch.setattr(chat, "uuid4", lambda: SESSION_ID)
    monkeypatch.setattr(
        chat,
        "_load_history",
        lambda *_args: pytest.fail("new sessions have no history"),
    )
    messages = iter(
        [
            {
                "tool_calls": [
                    {
                        "id": "call-2",
                        "function": {
                            "name": "search_jobs",
                            "arguments": '{"query":"data engineer"}',
                        },
                    }
                ]
            },
            {"content": "No matching jobs were found."},
        ]
    )
    monkeypatch.setattr(
        chat,
        "_request_completion",
        lambda *_args, **_kwargs: next(messages),
    )
    monkeypatch.setattr(
        chat,
        "hybrid_search",
        lambda *_args, **_kwargs: {"results": []},
    )
    saved_turns = []
    monkeypatch.setattr(chat, "_save_turn", lambda *args: saved_turns.append(args))

    result = chat.chat_with_jobs(
        "postgresql://test:test@localhost/test",
        "Find data engineer roles",
    )

    assert result.session_id == SESSION_ID
    assert result.reply == "No matching jobs were found."
    assert result.search_results == []
    assert saved_turns == [
        (
            "postgresql://test:test@localhost/test",
            SESSION_ID,
            "Find data engineer roles",
            "No matching jobs were found.",
        )
    ]


def test_chat_endpoint_returns_session_and_search_results(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    result = ChatResult(
        session_id=SESSION_ID,
        reply="I found a role.",
        search_results=[job_result()],
    )
    monkeypatch.setattr(main, "chat_with_jobs", lambda *_args: result)

    response = TestClient(main.app).post(
        "/chat",
        json={"message": "Find a Python data job"},
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == str(SESSION_ID)
    assert response.json()["reply"] == "I found a role."
    assert response.json()["search_results"][0]["id"] == 7


def test_chat_endpoint_validates_requests_and_unknown_sessions(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    client = TestClient(main.app)

    assert client.post("/chat", json={"message": "  "}).status_code == 422
    assert client.post("/chat", json={"message": "Find jobs", "unexpected": True}).status_code == 422

    def missing_session(*_args):
        raise ChatSessionNotFound("not found")

    monkeypatch.setattr(main, "chat_with_jobs", missing_session)
    response = client.post(
        "/chat",
        json={"message": "Find jobs", "session_id": str(SESSION_ID)},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Chat session not found"}


def test_chat_endpoint_returns_503_when_groq_is_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    monkeypatch.setattr(
        main,
        "chat_with_jobs",
        lambda *_args: (_ for _ in ()).throw(ChatServiceError("Groq unavailable")),
    )

    response = TestClient(main.app).post(
        "/chat",
        json={"message": "Find jobs"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Chat unavailable"}
