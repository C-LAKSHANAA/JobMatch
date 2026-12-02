# JobMatch

JobMatch is a semantic job-search service built phase by phase. This repository
currently contains **Phase 0: local setup** only; retrieval, ingestion, and
re-ranking are not implemented yet.

## Phase 0: local setup

Requirements: Docker with Compose and Python 3.11 (for running the tests).

1. Copy `.env.example` to `.env`. The example values are for local development
   only; do not use them in a shared or deployed environment.
2. Start the API and PostgreSQL with pgvector:

   ```powershell
   docker compose up --build
   ```

   On the first database start, Compose applies `sql/schema.sql` to create the
   six tables, required indexes, and the pgvector extension.
3. Check the API:

   ```powershell
   Invoke-RestMethod http://localhost:8000/health
   ```

   A healthy response reports `status: ok` and `database: ok`. The endpoint
   returns HTTP 503 when the database cannot be reached.
4. Run the tests with Python 3.11:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m pytest
   ```

The local database listens on port 5432. Its Compose volume persists between
runs. Schema initialization scripts run only when PostgreSQL creates a new
data directory.

## Acceptance check

Phase 0 is accepted when `docker compose up --build` starts the API and database,
the schema is present, and `GET /health` returns HTTP 200 with both components
reported as `ok`.

## Later phases

No dataset, external database URL, or Groq key is needed for Phase 0. I will ask
for those choices before implementing the phases that need them.