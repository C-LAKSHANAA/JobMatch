from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    database: str


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: str | None = Field(default=None, max_length=200)
    remote: bool | None = None
    seniority: str | None = Field(default=None, max_length=100)

    @field_validator("location", "seniority", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=30, strict=True)
    rerank: bool = False
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query cannot be blank")
        return normalized


class SearchJobsArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query cannot be blank")
        return normalized


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    session_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("message cannot be blank")
        return normalized


class SearchJob(BaseModel):
    id: int
    external_id: str
    title: str
    company: str | None
    location: str | None
    is_remote: bool | None
    employment_type: str | None
    seniority: str | None
    description: str
    source_url: str | None
    score: float
    reason: str | None = None


class SearchResponse(BaseModel):
    results: list[SearchJob]
    reranked: bool
    latency_ms: dict[str, float]


class ChatResponse(BaseModel):
    session_id: UUID
    reply: str
    search_results: list[SearchJob]


class JobDetailResponse(BaseModel):
    id: int
    external_id: str
    title: str
    company: str | None
    location: str | None
    is_remote: bool | None
    employment_type: str | None
    seniority: str | None
    description: str
    skills: list[str]
    posted_at: datetime | None
    source_url: str | None
    is_active: bool
