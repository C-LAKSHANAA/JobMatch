import psycopg
from fastapi.testclient import TestClient

from app import main


def test_health_reports_database_ready(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    monkeypatch.setattr(main, "check_database", lambda _database_url: None)

    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_reports_database_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")

    def fail_check(_database_url: str) -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(main, "check_database", fail_check)

    response = TestClient(main.app).get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}
