# AI Investment Research Assistant

A production-oriented, multi-agent RAG system that answers investment research questions
with **source-backed citations**, retrieved from SEC filings, earnings call transcripts,
and financial reports via hybrid retrieval (dense + keyword search, fused with RRF).

Runs entirely at **zero cost** — no OpenAI key, no Pinecone account, no AWS account, no
paid observability platform required. Every optional integration degrades gracefully when
unconfigured; nothing is required for the full pipeline to run and be demonstrated.

## What it does

Ask a question like *"What was Solara Dynamics' gross margin in fiscal 2025?"* and get
back an answer that cites the exact source documents it came from, with the retrieval and
reasoning process fully inspectable — not a black box. Under the hood: a LangGraph
multi-agent pipeline plans sub-queries, retrieves across three complementary methods
(dense vector search via PGVector, optional Pinecone, and keyword/BM25 search), fuses and
filters the results, drafts a cited answer, and critiques its own output before returning
it — retrying once if the critique finds it ungrounded.

## Architecture

```mermaid
flowchart TB
    UI[Streamlit UI] -->|HTTP| API[FastAPI]
    API --> Graph[LangGraph pipeline]
    Graph --> Planner
    Planner --> Research
    Research --> Analysis
    Analysis --> Critique
    Critique -->|ungrounded, retry once| Research
    Critique -->|grounded| Out[Cited answer + trace]
    Research --> PG[(PGVector)]
    Research --> PC[(Pinecone, optional)]
    Research --> BM[BM25 keyword index]
    API --> MLflow[(MLflow)]
    API -.->|structured JSON logs| Logs[(stdout)]
```

Every request carries a short request ID through the whole pipeline, and every stage
records its own wall-clock latency — both surfaced in the API response's `trace` object
and the UI's "Research Trace" panel (see **Observability** below).

## Multi-Agent Workflow

Four LangGraph nodes (`src/agents/`), each independently testable:

1. **Planner** — breaks the question into 1-3 focused sub-queries.
2. **Research** — runs the hybrid retrieval pipeline (below) for every sub-query, dedupes
   results, caps the total at `MAX_CONTEXT_CHUNKS`.
3. **Analysis** — drafts an answer using only the retrieved context, citing every source
   by name.
4. **Critique** — structurally validates the draft (see **Citation Grounding**) and routes
   back to Research once if it's ungrounded, capped by `MAX_RETRIES` so it can never loop
   forever.

## RAG Pipeline

```
Query
 -> Query validation (empty/overlong rejected)
 -> Query planning (sub-query generation)
 -> Retrieval per sub-query:
      -> PGVector semantic retrieval
      -> Pinecone semantic retrieval (optional)
      -> BM25 keyword retrieval
      -> Reciprocal Rank Fusion (3-way)
      -> Metadata filtering (company/fiscal year, when detected in the question)
      -> Lightweight lexical rerank (optional, toggleable)
 -> Deduplication + context selection (MAX_CONTEXT_CHUNKS cap)
 -> LLM generation (cited answer)
 -> Citation validation
 -> Critique (structural + semantic checks)
 -> Retry if necessary (capped)
 -> Final answer + full trace
```

Every stage in this diagram is real, implemented code — nothing here is aspirational.

## Hybrid Retrieval

`src/retrieval/hybrid_retriever.py` fuses three retrieval methods via **reciprocal rank
fusion (RRF)**, which only needs each method's *rank order*, not comparable similarity
scores — important since a dense cosine-similarity score and a BM25 score aren't on the
same scale:

- **Semantic retrieval**: PGVector (`pgvector` extension, always on) and Pinecone
  (optional, used when `PINECONE_API_KEY` is set) — both vector similarity search over
  chunk embeddings.
- **Keyword retrieval**: BM25 (`rank-bm25`, `src/retrieval/bm25_store.py`), rebuilt from
  the current corpus on each query. Correct at this corpus's scale (tens of chunks); a
  real, documented limitation for much larger corpora (see **Limitations**).
- **Metadata filtering**: pushed down natively to PGVector/Pinecone's `filter=` support
  when the question confidently names a known company and/or year (e.g. *"Show me revenue
  growth from 2025 filings"* restricts retrieval to `fiscal_year=2025`). Falls back to
  unfiltered search when nothing is confidently detected — never guesses partially.
- **Reranking**: a lightweight **lexical/token-overlap re-score** against the full
  original question (not a trained cross-encoder model) — toggleable via
  `RERANK_ENABLED`. Labeled honestly as a heuristic tie-breaker, not an ML reranker.

## Citation Grounding

`src/agents/critique.py` returns a structured result, not a bare pass/fail:

```
grounded, citation_valid, has_sources, answer_addresses_question,
is_empty_or_malformed, reason, retry_required
```

Mock mode: every check is deterministic and rule-based (does the answer cite a source that
was actually retrieved? is it non-empty? does it share vocabulary with the question?).
Real (OpenAI/local) mode: keeps a semantic groundedness check via the LLM, with a safe
structural fallback if that call itself fails — a broken LLM call never crashes the
request. A hard retry cap (`MAX_RETRIES`, default 1) prevents infinite retry loops.

## Evaluation

**Retrieval comparison** (`src/eval/retrieval_comparison.py`) — real, zero-cost, no LLM
judge needed. Measures hit-rate (does the labeled `expected_source` document actually
appear in the top-k results?) and real wall-clock latency across four retrieval methods,
against the gold Q&A set in `src/eval/dataset.py`. `expected_source` is an accurate label,
not an LLM judgment — I wrote both the questions and the source documents. Last measured
run (6 gold questions):

| Method               | Hit rate | Avg latency |
|----------------------|---------:|------------:|
| PGVector only        |     0.5  |     17.2 ms |
| BM25 only            |    0.83  |      5.2 ms |
| Hybrid RRF           |     1.0  |      3.5 ms |
| Hybrid RRF + rerank  |     1.0  |      3.4 ms |

(Re-run `python -m src.eval.retrieval_comparison` any time — these numbers are measured on
every run, never hardcoded.)

**Ragas evaluation** (`src/eval/ragas_eval.py`) — faithfulness, answer relevancy, context
precision. These metrics fundamentally need an LLM judge. When one is configured
(`OPENAI_API_KEY` or `OLLAMA_MODEL`), this runs real Ragas scoring via that same model. **In
mock mode it prints no numbers at all** — it states plainly that evaluation needs a judge
model, rather than showing an approximate score that could be mistaken for a real one.

**TruLens** (`src/eval/trulens_eval.py`) — per-run groundedness/relevance tracking,
logged to a local TruLens session.

## Observability

- **Structured JSON logging** (`src/observability/logging.py`) — every log line is one
  JSON object on stdout. No new dependency (stdlib `logging` + a custom formatter).
- **Request correlation IDs** — generated per `/research` call, threaded through the
  entire LangGraph state, present in every log line and the API's `trace` object.
- **Per-stage latency** — every agent node records its own wall-clock time into
  `state["timings_ms"]`; real, measured on every request, never estimated.
- **MLflow** — the retrieval comparison and (when a judge is configured) Ragas scripts log
  real metrics to a local MLflow instance (`docker-compose`'s `mlflow` service, no hosted
  server required).
- **Research Trace UI** — the Streamlit app's "Why this answer?" and "Research Trace"
  panels render the same `trace` object live, per answer.

Secrets are never logged — nothing in this codebase serializes settings/env objects
wholesale into a log line.

## API

FastAPI, OpenAPI docs at `/docs`. Pydantic models validate every request/response.

| Method | Path        | Purpose                                                        |
|--------|-------------|------------------------------------------------------------------|
| GET    | `/health`   | Liveness — is the process alive. No dependency checks.          |
| GET    | `/ready`    | Readiness — real Postgres probe, Pinecone/MLflow/LLM-mode status. 503 if not ready. |
| POST   | `/research` | `{"question": "..."}` -> cited answer + full trace object.      |
| POST   | `/ingest`   | Ingests `data/sample/` (or `?data_dir=...`) into the vector store(s). |

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Solara Dynamics gross margin in fiscal 2025?"}'
```

Unexpected errors never leak a raw traceback — a global exception handler returns a safe
generic message while logging the real exception server-side. DB-unreachable and
LLM-provider failures return clean 503/502 responses respectively.

## Local Development

**Docker (recommended)**:

```bash
cp .env.example .env
docker compose up --build
```

- UI: http://localhost:8501 — API docs: http://localhost:8000/docs — MLflow: http://localhost:5000

**Native (without Docker)**:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -e ".[dev]"
pytest
```

> **Note on Windows ARM64**: `llama-index-readers-file` pins `pandas<3`, which has no
> prebuilt wheel for Windows ARM64. Native installs aren't practical on that platform —
> use Docker (the containers run Linux, where wheels are fully available).

## Docker

`docker-compose.yml` runs four services: `postgres` (pgvector extension), `mlflow`, `api`,
`ui`. All four have `HEALTHCHECK` directives; `api`/`ui` run as a non-root user
(`appuser`); `.dockerignore` keeps build context lean. `docker compose up --build` is the
entire startup procedure — no manual steps beyond copying `.env.example` to `.env`.

## Configuration

All settings centralize in `src/config.py`, documented with defaults in `.env.example`.
Everything defaults to zero-cost/local:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODE` | `auto` | `auto`/`mock`/`local`/`openai` — forces a mode, or auto-detects from what's configured |
| `OPENAI_API_KEY` | *(blank)* | Optional — switches to real GPT-4 chat + embeddings |
| `OLLAMA_MODEL` | *(blank)* | Optional — switches to a local model via Ollama; inert while blank |
| `PINECONE_API_KEY` | *(blank)* | Optional — adds Pinecone into hybrid retrieval |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking granularity vs. embedding precision trade-off |
| `TOP_K` | `5` | Candidates per retrieval method before fusion |
| `MAX_CONTEXT_CHUNKS` | `8` | Hard cap on chunks sent to the LLM per request |
| `MAX_RETRIES` | `1` | Critique retry cap |
| `RERANK_ENABLED` | `true` | Toggles the lexical rerank stage |

## Testing

`pytest` (56 tests: 55 passing + 1 environment-gated skip in this container context — see
below) covers: mock embeddings/chat determinism, chunking/metadata parsing, hashing-trick
math, RRF fusion (2-way and 3-way), BM25 scoring, metadata-filter detection and pushdown,
Pinecone graceful degradation (both "not configured" and "configured but erroring"),
structured critique (every branch), the retry cap, ingestion idempotency, config env-var
overrides, and API route contracts including error paths (400/422/502/503/500).

Tests are marked `@pytest.mark.integration` when they need a real reachable Postgres
(ingestion idempotency, the PGVector round-trip, the retrieval comparison script); these
auto-skip when Postgres isn't reachable rather than failing. Everything else runs with no
API keys and no live database.

```bash
pytest -m "not integration"   # fast, no external dependencies
pytest -m integration         # needs `docker compose up postgres`
pytest                        # everything
```

## CI/CD

`.github/workflows/ci.yml`: lint (`ruff`) -> type check (`mypy`) -> unit tests ->
integration tests (against a real Postgres service container) -> sample ingestion ->
retrieval comparison (real numbers, zero cost) -> eval smoke test (verifies no fake scores
are ever printed) -> Docker image builds. No secrets required anywhere in the pipeline.

## Project Structure

```
src/
  llm/            LLM + embeddings client — mock / local (Ollama) / OpenAI, one interface
  ingestion/      Loading, filename-derived metadata, chunking, idempotent ingestion
  retrieval/      PGVector, Pinecone, BM25 stores + the RRF hybrid retriever
  agents/         LangGraph nodes: planner, research, analysis, critique, graph wiring
  observability/  Structured JSON logging
  api/            FastAPI app, routes, Pydantic schemas
  ui/             Streamlit chat UI
  eval/           Gold Q&A set, retrieval comparison, Ragas + TruLens scripts
data/sample/      Synthetic sample filings/transcripts/shareholder letters
infra/docker/     Dockerfiles (api/ui/mlflow)
infra/k8s/        EKS manifests — not applied
infra/sagemaker/  SageMaker processing-job scaffolding — not applied
tests/            pytest suite (unit + integration-marked)
```

## Design Decisions

- **Why LangGraph?** Stateful workflow with a genuine conditional retry edge — the
  critique-fails-so-retry loop is real control flow, not a linear chain.
- **Why PGVector?** Zero-cost local vector storage; no signup, runs in `docker-compose`.
- **Why optional Pinecone?** Demonstrates production-scale managed vector retrieval
  without making local development depend on it.
- **Why add BM25?** Dense embeddings alone miss exact keyword/numeric matches common in
  financial text (e.g. "$150 million"); the retrieval comparison table above shows BM25
  alone measurably outperforming PGVector alone on this corpus.
- **Why RRF?** Combines ranked lists from fundamentally different scoring systems (cosine
  similarity vs. BM25 score) without needing them to be on comparable scales.
- **Why a lexical rerank instead of a trained reranker?** A cross-encoder model adds real
  latency/dependency weight for a demo-scale corpus; the heuristic re-score is honestly
  labeled as such rather than overclaiming an ML capability that isn't there.
- **Why mock mode?** Deterministic, reproducible tests and zero-cost local demonstration,
  without pretending the mock is something it isn't (see **Limitations**).
- **Why FastAPI?** Clean separation between the backend API and the UI — either is
  replaceable independently.
- **Why Docker Compose?** One reproducible command brings up every service the app needs.
- **Why critique + retry?** Measurably reduces unsupported/citation-invalid responses
  without unbounded cost — capped at one retry.
- **Why a manifest-based idempotency ledger instead of querying the vector store for
  existing IDs?** Simpler and doesn't depend on uncertain `langchain_postgres` internals;
  the vector stores also upsert by the same deterministic ID as a correctness backstop.

## Limitations

Stated plainly, not hidden:

- **Mock embeddings are a deterministic hashing-trick bag-of-words vector — not a
  semantic neural embedding model.** Documents/queries sharing more distinct words end up
  closer under cosine similarity; that's word overlap, not learned semantic understanding.
  Real semantic embeddings are available the moment `OPENAI_API_KEY` or `OLLAMA_MODEL` is
  configured, via the exact same `LLMClient.embeddings` interface.
- **`mock_synthesize()` is deterministic template extraction from retrieved
  `[Source: ...]` tags — not an LLM.** It reformats retrieved text; it does not reason.
- **BM25 is rebuilt from the full corpus on every query**, not incrementally maintained —
  fine at this corpus's scale (tens of chunks), a real bottleneck at much larger scale.
- **No true per-request timeout enforcement** — documented gap rather than added
  complexity for a demo-scale app.
- **AWS EKS/SageMaker scaffolding (`infra/k8s/`, `infra/sagemaker/`) is deploy-ready but
  not deployed** — no AWS resources exist, nothing has been verified against a live AWS
  environment.
- **No authentication or rate limiting** on the API — a single-tenant local/demo system.
- **Metadata-filter detection is a simple keyword/regex match** against known companies
  and a bare 4-digit-year pattern — not a full NLU query-understanding system.

## Future Improvements

- A real trained cross-encoder reranking model, gated behind the same optional pattern
  used for Pinecone/Ollama.
- An incrementally-maintained BM25 (or OpenSearch/Elasticsearch) index for larger corpora.
- API authentication and per-client rate limiting.
- An actual verified AWS EKS/SageMaker deployment, with the manifests in this repo applied
  for real and load-tested.
- A larger, more diverse gold evaluation dataset covering more question types.
