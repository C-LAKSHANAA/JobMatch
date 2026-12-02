import psycopg
from fastapi import FastAPI, HTTPException, Path

from app.config import get_database_url
from app.db import check_database
from app.schemas import (
    HealthResponse,
    JobDetailResponse,
    SearchRequest,
    SearchResponse,
)
from app.search import get_job, hybrid_search

app = FastAPI(title="JobMatch")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        check_database(get_database_url())
    except (psycopg.Error, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return HealthResponse(status="ok", database="ok")


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    if request.rerank:
        raise HTTPException(
            status_code=501,
            detail="LLM re-ranking is not implemented yet",
        )
    try:
        result = hybrid_search(
            get_database_url(),
            request.query,
            request.top_k,
            request.filters,
        )
    except (psycopg.Error, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Search unavailable") from exc
    return SearchResponse(**result)


@app.get("/jobs/{job_id}", response_model=JobDetailResponse)
def job_detail(job_id: int = Path(ge=1)) -> JobDetailResponse:
    try:
        job = get_job(get_database_url(), job_id)
    except (psycopg.Error, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobDetailResponse(**job)
