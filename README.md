# <div align="center">JOBMATCH</div>

<p align="center">
  <strong>Hybrid semantic and full-text job search, powered by PostgreSQL and Groq.</strong>
</p>

<p align="center">
  <a href="https://jobmatch-vb1n.onrender.com/docs"><img alt="Live API" src="https://img.shields.io/badge/live%20demo-JobMatch-2563eb?style=for-the-badge"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white">
  <img alt="Groq" src="https://img.shields.io/badge/Groq-LLM-F97316">
</p>

## Quickstart

From a clean clone, create the local environment file and start PostgreSQL and
the API:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Docker Compose automatically reads `.env`. The database is available on port
5432 and the API on port 8000.

Verify the API in another terminal:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

A healthy local response is:

```json
{"status":"ok","database":"ok"}
```

Stop the stack with `docker compose down`. Use `docker compose down -v` only
when you also want to delete the local PostgreSQL volume.

## Intro

**JobMatch** is a job-search API that combines PostgreSQL full-text search with
vector similarity search. It ingests job postings, creates embeddings, fuses
retrieval results with reciprocal rank fusion (RRF), and optionally re-ranks
the best candidates with a Groq-hosted language model.

A conversational `/chat` endpoint can also search jobs through a tool call and
maintain short-lived chat sessions.

### Live deployment

- API: https://jobmatch-vb1n.onrender.com
- Interactive docs: https://jobmatch-vb1n.onrender.com/docs
- Health check: https://jobmatch-vb1n.onrender.com/health

## Technologies

- **Python 3.11**
- **FastAPI** and **Uvicorn**
- **PostgreSQL 16** with **pgvector**
- **FastEmbed** using `BAAI/bge-small-en-v1.5`
- **Groq** OpenAI-compatible chat completions
- **Docker** and **Docker Compose**
- **Pydantic** for request and response validation
- **pytest** for unit and API tests
- **Render** and **Neon** for deployment

## Features

- Hybrid retrieval using vector cosine similarity and PostgreSQL full-text rank
- Reciprocal rank fusion with configurable candidate and result limits
- Location, remote-work, and seniority filters
- Optional Groq re-ranking with 0-10 relevance scores and reasons
- Safe RRF fallback when re-ranking is unavailable or malformed
- Process-local re-ranking cache
- Incremental and full-feed dataset ingestion
- Embedding reuse based on content hash and model name
- Tool-based conversational job search with session history
- Evaluation harness for full-text, vector, hybrid, and re-ranked variants
- Docker image with a non-root runtime user
- Search latency and fallback metrics

## Keyboard Shortcuts

JobMatch is an API service rather than a graphical application, so it does not
provide keyboard shortcuts.

## The Process

1. **Ingest:** CSV postings are validated, normalized, de-duplicated, and stored
   in PostgreSQL.
2. **Embed:** `BAAI/bge-small-en-v1.5` creates 384-dimensional vectors for job
   descriptions.
3. **Retrieve:** A query runs through separate vector and full-text searches,
   with active-posting and filter conditions applied to both.
4. **Fuse:** Reciprocal rank fusion combines both rankings into one candidate
   list.
5. **Re-rank:** Groq may score the top candidates and add concise explanations.
   A failure, timeout, or invalid response preserves the RRF order.
6. **Evaluate:** The evaluation runner compares variants and records latency,
   Hit@5, MRR@10, nDCG@10, and re-rank fallback rates.
7. **Chat:** `/chat` asks Groq to call `search_jobs` once, executes hybrid
   search, and produces an answer grounded in the returned jobs.

## What I Learnt

- Designing a practical hybrid search pipeline instead of relying on one retrieval method
- Using PostgreSQL extensions and generated full-text search vectors
- Building type-safe API contracts with Pydantic and FastAPI
- Reusing embeddings safely with content hashes and model identifiers
- Handling third-party LLM failures and malformed output with deterministic fallbacks
- Creating reproducible evaluation pools and pending-metrics workflows
- Containerizing a Python API and deploying it to a managed environment
- Protecting credentials and avoiding secret logging

## How It Could Be Improved

- Add a frontend for searching, filtering, and viewing job details
- Label the evaluation judging pool and report ranking quality metrics
- Add persistent or distributed re-ranking and chat caching
- Add authentication and per-user chat/session ownership
- Refresh and expand the source dataset
- Add automated CI for tests, type checks, and Docker builds
- Add an observability stack for request traces and database metrics
- Stream LLM chat responses
- Improve reranker prompt validation and cost controls

## How to Run the Project

### Prerequisites

- Docker Desktop or Docker Engine with Compose
- Python 3.11
- Groq credentials only if re-ranking or chat is required

### Docker Compose

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The API is available at `http://localhost:8000`; Swagger UI is at
`http://localhost:8000/docs`.

Check the service:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### Local Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

Keep Docker Compose running while using host-run scripts. Configure Groq in
`.env` to enable re-ranking and chat:

```dotenv
GROQ_API_KEY=your-key
GROQ_MODEL=your-model-id
```

### Run database ingestion

Create a reproducible sample:

```powershell
python scripts\sample_dataset.py postings.csv
```

Ingest a sample feed:

```powershell
python -m scripts.ingest data\samples\job_postings_sample.csv --full-feed
```

### Measured ingestion run

One local ingestion run against 4,000 CSV rows reported:

| Input | Valid postings seen | Invalid rows | Duplicate IDs | Inserted | Updated | Unchanged | Deactivated |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | 4,000 | 0 | 0 | 2,800 | 0 | 1,200 | 0 |

Do not commit downloaded datasets or credentials.

### Try a search

```powershell
$body = @{
  query = "Python data engineer"
  top_k = 10
  rerank = $false
  filters = @{
    location = "Boston"
    remote = $false
  }
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/search `
  -ContentType "application/json" `
  -Body $body
```

Set `rerank` to `true` after configuring Groq.

### Run the evaluation

```powershell
python -m eval.run --variants all
```

The runner writes `eval/pool_to_label.csv` using the existing four-variant
pooling method. The completed relevance judgments are stored in
`eval/judgments.csv`, and rerunning the command calculates ranking metrics.

### Evaluation status

The current evaluation includes 25 queries, 300 pooled job judgments, and
100 retrieval variant requests. The pool descriptions contain the normalized
first 900 characters of each description, and simulated update-feed additions
are excluded.

| Variant | Hit@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| A: Full-text only | 0.9200 | 0.8533 | 0.4314 |
| B: Vector only | 1.0000 | 0.9600 | 0.8338 |
| C: Hybrid RRF | 1.0000 | 1.0000 | 0.8575 |
| D: Hybrid + LLM re-rank | 1.0000 | 1.0000 | 0.8575 |

LLM re-ranking fell back to the Hybrid RRF ranking for all 25 queries, so
variants C and D produced the same ranking metrics in this run.

## API Examples

### Health

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### Job detail

```powershell
Invoke-RestMethod http://localhost:8000/jobs/1
```

### Chat

```powershell
$body = @{
  message = "Find remote Python data engineer roles"
  session_id = $null
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/chat `
  -ContentType "application/json" `
  -Body $body
```

## Video Showing It Live

No demo video is included yet. The live deployment and Swagger documentation
are available at the links above.

## Dataset

The original data source is the
[LinkedIn Job Postings 2023-2024 dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
by Arsh Koneru. It is distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Raw and generated datasets are excluded from the repository and this project
uses only a local sample for development and evaluation.

## Evaluation Status

The evaluation is complete. It includes 25 queries, 300 pooled job judgments,
and 100 search requests across four variants. Human relevance judgments cover
every pool pair exactly and are stored in `eval/judgments.csv`. The re-ranker
fell back to Hybrid RRF for all 25 variant-D requests.

| Variant | Hit@5 | MRR@10 | nDCG@10 | Total p50 | Total p95 |
|---|---:|---:|---:|---:|---:|
| A: Full-text only | 0.9200 | 0.8533 | 0.4314 | 36.343 ms | 162.038 ms |
| B: Vector only | 1.0000 | 0.9600 | 0.8338 | 167.703 ms | 325.961 ms |
| C: Hybrid RRF | 1.0000 | 1.0000 | 0.8575 | 138.453 ms | 419.998 ms |
| D: Hybrid + re-rank | 1.0000 | 1.0000 | 0.8575 | 1109.918 ms | 2170.583 ms |
