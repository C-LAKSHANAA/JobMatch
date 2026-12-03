# JobMatch

JobMatch is a semantic job-search service built phase by phase. Phase 0
provides the local API and PostgreSQL setup; Phase 1 adds reproducible dataset
sampling and incremental ingestion. Phase 2 adds hybrid retrieval and
filtering. Phase 3 adds optional LLM re-ranking with an RRF fallback.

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

## Phase 1: dataset and ingestion

The source is [LinkedIn Job Postings (2023 - 2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
by Arsh Koneru (`arshkon`), Kaggle dataset version 13. The Kaggle page lists its license as **CC BY-SA 4.0**
([license text](https://creativecommons.org/licenses/by-sa/4.0/)).
The dataset page describes the postings as scraped from LinkedIn and links to
the [scraper project](https://github.com/ArshKA/LinkedIn-Job-Scraper). This copy
is used for a learning/portfolio project. The raw CSV and generated samples are
not redistributed in this repository.

Put the downloaded `job_postings.csv` at `data/raw/job_postings.csv` (or use
the provided local `postings.csv` path). Raw and sampled data paths are
gitignored. Create the reproducible stratified sample with seed 42:

```powershell
python scripts\sample_dataset.py postings.csv
```

The sampler removes rows with a missing job id, empty title or description, or
a description under 200 characters. It keeps the first valid row per job id,
then de-duplicates by normalized title, normalized company name, and SHA-256
of the normalized description. It uses reservoir sampling to select up to
2,000 technology-title rows and up to 2,000 random non-matching distractors.
The script prints the cleaned pool sizes and the actual selected split; it
does not assume the source contains enough rows in either group.

The column mapping for this CSV is:

| CSV column | Database field / handling |
| --- | --- |
| `job_id` | `jobs.external_id`, preserved as text; duplicate ids are skipped |
| `company_name` | Trim and collapse whitespace, preserving case; upsert to `companies.name` and reference from `jobs.company_id` |
| `title` | `jobs.title`, required |
| `location` | `jobs.location`; empty values become null |
| `remote_allowed` | `jobs.is_remote`; `1`/`1.0`/`true`/`yes` become true and `0`/`0.0`/`false`/`no` become false; blank or unknown means null (unknown) |
| `formatted_work_type` | `jobs.employment_type` |
| `formatted_experience_level` | `jobs.seniority` |
| `description` | `jobs.description`; normalized whitespace |
| `skills_desc` | Appended to the description under “Skills and requirements”; `jobs.skills` stays empty because this column is prose, not a structured list |
| `original_listed_time`, `listed_time` | `jobs.posted_at`; parse epoch milliseconds, including float/scientific notation, preferring the original value and falling back to the listed value |
| `job_posting_url` | `jobs.source_url` |

Other source columns are not stored in the six-table schema. The content hash is SHA-256 over normalized title, company name, and combined
description. Every ingested row starts with `is_active = TRUE`; a full-feed run
deactivates stored postings absent from that feed. Embeddings use the text
“title at company. Skills: … description” and are stored with model
`BAAI/bge-small-en-v1.5`.

Generate a deterministic update feed from the sample:

```powershell
python scripts\generate_update_batch.py data\samples\job_postings_sample.csv
```

By default this simulates a 5% description change, removes 10 rows, and adds
10 clearly marked synthetic postings. It is an incremental-ingestion test
fixture, not additional source data.

With Docker Compose running, `scripts\ingest.py` reads `DATABASE_URL` from
`.env`. For a host-run script, the Compose hostname `db` is mapped to the
published local database port. Compose only applies the schema automatically
when it creates a fresh database volume. For an existing Phase 0 database,
apply the idempotent schema updates with:

```powershell
docker compose cp .\sql\schema.sql db:/tmp/jobmatch-schema.sql
docker compose exec db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /tmp/jobmatch-schema.sql'
```

The sample is treated as the complete feed for this local demo; `--full-feed`
will deactivate any database postings not in the sample. Use `--full-feed` only
when the CSV represents the complete feed:

```powershell
python -m scripts.ingest data\samples\job_postings_sample.csv --full-feed
python -m scripts.ingest data\samples\job_postings_sample.csv --full-feed
python scripts\generate_update_batch.py data\samples\job_postings_sample.csv
python -m scripts.ingest data\samples\job_postings_update.csv --full-feed
```

The ingester reports input rows, unique valid postings seen, inserts, updates,
unchanged rows, deactivations, skipped invalid rows, duplicate ids, and
embeddings. It reuses embeddings when the stored content hash and model match.
Phase 2 search results include `source_url`.

## Phase 2: retrieval

`POST /search` embeds the query with `BAAI/bge-small-en-v1.5`, retrieves up to
50 active jobs by cosine distance and up to 50 by PostgreSQL full-text rank,
then fuses those lists with reciprocal rank fusion (`k=60`). It returns up to
30 fused candidates, limited by `top_k`. Filters and `is_active` are applied
inside both retrieval queries. Location is a case-insensitive substring,
`remote` matches `jobs.is_remote`, and seniority is a case-insensitive exact
match. The embedding model is downloaded on the first vector search and reused
by the running API process.

Example request:

```powershell
$body = @{
  query = "Python data engineer"
  top_k = 10
  rerank = $false
  filters = @{
    location = "Boston"
    remote = $false
    seniority = "Mid-Senior"
  }
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/search `
  -ContentType "application/json" -Body $body
```

Set `rerank` to `false` to skip LLM re-ranking. With `rerank: true`, up to 20
RRF candidates are sent to Groq. Successful results contain the LLM's 0-10
score and short reason; if Groq is not configured or any request/validation
step fails, the endpoint returns the original RRF order with `reranked: false`.
Search results include a `source_url`. `latency_ms` reports vector, full-text,
fusion, optional re-ranking, and total time; the request is also recorded in
`search_logs`.

`GET /jobs/{id}` returns the full posting by its internal database id.
Malformed search requests receive HTTP 422, and database failures receive
HTTP 503. Check the API with `GET /health`.

## Phase 3: LLM re-ranking

Set `GROQ_API_KEY` and `GROQ_MODEL` in the local `.env` file. The model ID is
read from `GROQ_MODEL`; there is no model default. Keep the key out of source
control. Groq requests use a 10-second timeout. The response is parsed as a
JSON array of `{job_id, score, reason}` items, with candidate-only IDs, scores
from 0 to 10, and reasons capped at 25 words. Markdown fences are accepted and
stripped. Missing candidate entries receive score 0; malformed output,
timeouts, and API errors retain the RRF ordering instead of failing search.

Successful re-ranking results are cached in-process by the query and ordered
candidate IDs (up to 256 cache entries). The cache is cleared when the API
process restarts. Re-ranking and fallback behavior are covered by mocked tests.

## Phase 4: evaluation

`eval/queries.csv` contains 15 editable starter queries for software and data
roles. Running all four variants for these queries makes 60 measured search
requests. The evaluation compares full-text only, vector only, hybrid RRF, and
hybrid plus re-ranking. It builds a pool from the top eight results of each
variant per query, unions duplicate jobs per query, and shuffles the pool with
seed 42.

Run the evaluation against the local database:

```powershell
python -m eval.run --variants all
```

The command writes `eval/judging_pool.csv` with columns
`query_id,query,job_id,title,company,snippet,relevance`. Labels are left blank;
copy the pool to `eval/judgments.csv`, fill every relevance value with `0`,
`1`, or `2`, then rerun the command to calculate Hit@5, MRR@10, and nDCG@10.
Until a complete judgments file is present, the metric values in the printed
table and `eval/results.json` are null rather than estimated. The results file
also contains measured p50/p95 latency by stage and the observed re-rank
fallback rate. Because the pool includes each variant's top eight, unjudged
ranked results at positions nine and ten are treated as relevance zero by
MRR@10 and nDCG@10.

The filled-CSV loader is `eval.judgments.load_judgments`; the runner checks
that labels cover the current pool exactly before calculating metrics. The
pool is regenerated on each run, so keep labels in `eval/judgments.csv`, not
in the generated pool file.

## Phase 5: Docker image and deployment

The Docker image uses Python 3.11 slim, downloads
`BAAI/bge-small-en-v1.5` into its image at build time, and runs the API as a
non-root user. The container uses Render's `PORT` variable when present and
defaults to port 8000 for local runs. `.dockerignore` excludes local
environment files, datasets, evaluation labels, and development-only files
from the build context.

### Deploy to Render with Neon

1. Create a Neon database and enable the `vector` extension. In the Neon SQL
   editor, run the contents of `sql/schema.sql`.
2. Connect the GitHub repository to Render as a Blueprint using `render.yaml`.
   Set `DATABASE_URL` to the Neon connection string in Render's environment
   settings. Never commit it or paste it into source files.
3. Set `GROQ_API_KEY` and `GROQ_MODEL` in Render to enable LLM features.
   `/search` can still use RRF fallback when re-ranking is unavailable, but
   `/chat` requires both variables.
4. In a trusted local shell, set `DATABASE_URL` to the same Neon database and
   run the ingestion script on the generated sample:

   ```powershell
   python -m scripts.ingest data\samples\job_postings_sample.csv --full-feed
   ```

   Do not put credentials in the command itself, source control, or this
   repository's documentation.
5. After Render deploys, verify `GET https://<your-render-service>.onrender.com/health`
   returns HTTP 200 and try a search request.

**Live URL:** [https://jobmatch-vb1n.onrender.com](https://jobmatch-vb1n.onrender.com)

Live smoke check on 2026-12-02: `/health` returned `status: ok` and
`database: ok`; a `Python data engineer ETL` search returned five results.

### Measured evaluation results

The following are measured on the local Docker/Compose database by
`python -m eval.run --variants all` (15 queries, 60 variant requests). Latencies
are milliseconds; each total column has 15 observations. Ranking metrics are
intentionally pending because the judging pool has not been labeled. The
re-ranker was not configured, so all 15 variant-D requests fell back to RRF.

| Variant | Hit@5 | MRR@10 | nDCG@10 | Total p50 ms | Total p95 ms |
|---|---:|---:|---:|---:|---:|
| A: Full-text only | Pending labels | Pending labels | Pending labels | 19.343 | 31.681 |
| B: Vector only | Pending labels | Pending labels | Pending labels | 54.355 | 373.654 |
| C: Hybrid RRF | Pending labels | Pending labels | Pending labels | 59.032 | 79.704 |
| D: Hybrid + LLM re-rank | Pending labels | Pending labels | Pending labels | 58.353 | 86.523 |

These are one local run, not a production benchmark. Re-run the harness after
labeling `eval/judgments.csv` to compute the ranking metrics; latency and
fallback measurements are generated from each run and are not hardcoded.

### Limitations

- The evaluation currently has 15 starter queries and no human relevance
  judgments, so ranking-quality metrics are unavailable.
- The dataset sample is small and sourced from scraped LinkedIn postings; it is
  a learning/portfolio dataset, not a current or comprehensive job feed.
- Groq behavior has only been verified with mocked tests and fallback behavior;
  no live Groq request has been measured.
- Re-rank caching is process-local and is lost on restart. The service has no
  authentication, user accounts, or multi-instance shared cache.
- The live service was smoke-tested, but production-load and live latency
  benchmarks have not been run.

## Stretch: tool-based chat

`POST /chat` accepts a message and an optional UUID `session_id`. On the first
message, omit the ID; the response returns a new ID to send with later messages.
Unknown session IDs return HTTP 404. The endpoint stores user and assistant
messages in `chat_messages`, and uses the latest 12 stored messages as context.
The Groq model is required to call the `search_jobs` tool once per request.
Search arguments are validated with the same location, remote, and seniority
filters used by `/search`; the response includes the assistant reply and the
jobs returned by the tool.

```powershell
$body = @{
  message = "Find remote Python data engineer roles"
  session_id = $null
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri https://jobmatch-vb1n.onrender.com/chat `
  -ContentType "application/json" -Body $body
```

Set `GROQ_API_KEY` and `GROQ_MODEL` in the local `.env` or Render environment
settings. Re-run the full `sql/schema.sql` against an existing database to add
the `chat_sessions` and `chat_messages` tables before calling `/chat`. Chat
messages are stored without authentication or per-user ownership; treat the
returned session ID as private. On Groq HTTP failures, server logs include the
status code but not the response body or API key.