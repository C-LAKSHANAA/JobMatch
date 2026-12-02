import psycopg
from fastapi import FastAPI, HTTPException

from app.config import get_database_url
from app.db import check_database
from app.schemas import HealthResponse

app = FastAPI(title="JobMatch")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        check_database(get_database_url())
    except (psycopg.Error, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return HealthResponse(status="ok", database="ok")
