CREATE EXTENSION IF NOT EXISTS vector;

-- Generic array_to_string is STABLE; text[] concatenation is deterministic.
CREATE OR REPLACE FUNCTION text_array_to_string_immutable(TEXT[])
RETURNS TEXT
LANGUAGE SQL
IMMUTABLE
PARALLEL SAFE
AS $$ SELECT array_to_string($1, ' ') $$;

CREATE TABLE IF NOT EXISTS companies (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS jobs (
    id BIGSERIAL PRIMARY KEY,
    external_id TEXT NOT NULL UNIQUE,
    company_id BIGINT REFERENCES companies(id),
    title TEXT NOT NULL,
    location TEXT,
    is_remote BOOLEAN,
    employment_type TEXT,
    seniority TEXT,
    description TEXT NOT NULL,
    skills TEXT[] NOT NULL DEFAULT '{}',
    posted_at TIMESTAMPTZ,
    source_url TEXT,
    content_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A')
        || setweight(
            to_tsvector('english', coalesce(text_array_to_string_immutable(skills), '')),
            'B'
        )
        || setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED
);

ALTER TABLE jobs ALTER COLUMN is_remote DROP NOT NULL;
ALTER TABLE jobs ALTER COLUMN is_remote DROP DEFAULT;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS source_url TEXT;

CREATE TABLE IF NOT EXISTS job_embeddings (
    job_id BIGINT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_logs (
    id BIGSERIAL PRIMARY KEY,
    query TEXT NOT NULL,
    filters JSONB,
    top_k INT,
    reranked BOOLEAN,
    latency_ms JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_queries (
    id SERIAL PRIMARY KEY,
    query TEXT NOT NULL,
    kind TEXT
);

CREATE TABLE IF NOT EXISTS eval_judgments (
    query_id INT REFERENCES eval_queries(id) ON DELETE CASCADE,
    job_id BIGINT REFERENCES jobs(id) ON DELETE CASCADE,
    relevance SMALLINT NOT NULL CHECK (relevance IN (0, 1, 2)),
    PRIMARY KEY (query_id, job_id)
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS jobs_search_tsv_idx
    ON jobs USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS jobs_skills_idx
    ON jobs USING GIN (skills);
CREATE INDEX IF NOT EXISTS jobs_company_idx
    ON jobs (company_id);
CREATE INDEX IF NOT EXISTS jobs_location_idx
    ON jobs (location);
CREATE INDEX IF NOT EXISTS jobs_posted_idx
    ON jobs (posted_at DESC);
CREATE INDEX IF NOT EXISTS chat_messages_session_id_idx
    ON chat_messages (session_id, id DESC);
CREATE INDEX IF NOT EXISTS job_emb_hnsw_idx
    ON job_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
