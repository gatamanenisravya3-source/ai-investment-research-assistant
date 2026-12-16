# AI Investment Research Assistant

A local portfolio application for source-cited financial research over synthetic filings, earnings transcripts, and shareholder letters. **LangGraph** coordinates planning, hybrid retrieval, answer generation, and critique through a **FastAPI** backend and **Streamlit** interface.

[Local Ollama setup](validation/OLLAMA-SETUP.md) Â· [Answer review](validation/OLLAMA-REVIEW.md) Â· [Raw evaluation](validation/ollama-evaluation.json) Â· [Tests](tests) Â· [CI](https://github.com/gatamanenisravya3-source/ai-investment-research-assistant/actions)

![Local Ollama answer with source citation](validation/ollama-ui.png)

## What works

- TXT loading, chunking, filename-derived metadata, and idempotent ingestion.
- PGVector dense retrieval plus BM25 keyword search, reciprocal rank fusion, company/year filters, and optional lexical reranking. Pinecone is an optional additional vector store.
- Planner, research, analysis, and critique agents with a bounded retry loop.
- Three model modes: deterministic mock, local Ollama, and OpenAI.
- A separate Ollama embedding model, configurable CPU threads, and source-name validation.
- Deterministic abstention when retrieval is empty. A failed semantic critique leaves the answer unverified.
- Source excerpts, structured logs, request IDs, and timing information in the API/UI.

## Quick start: mock demo

Install Docker with its Linux engine, then run from this repository:

```bash
cp .env.example .env
# PowerShell alternative: Copy-Item .env.example .env
# Set LLM_MODE=mock in .env for a deterministic demo.
docker compose up -d --build
docker compose exec api python -m src.ingestion.ingest
```

Default endpoints: UI http://localhost:8501, API docs http://localhost:8000/docs,
MLflow http://localhost:5000. Ports bind to loopback. Optional host-port overrides are
listed in `.env.example`; the recorded recovery laptop uses 58501, 58000, and 55000.

Mock mode has no model API cost, but its hashing embeddings and excerpt-based responses
are not semantic reasoning. It is useful for testing plumbing and UI behavior.

## Real local model: Ollama

Follow the [complete setup guide](validation/OLLAMA-SETUP.md). The optional Compose
profile runs Ollama with a persistent model volume:

```bash
docker compose --profile local up -d ollama
docker compose exec ollama ollama pull qwen2.5:3b
docker compose exec ollama ollama pull nomic-embed-text
```

Set `LLM_MODE=local`, `OLLAMA_BASE_URL=http://ollama:11434`, `OLLAMA_MODEL=qwen2.5:3b`,
and `OLLAMA_EMBEDDING_MODEL=nomic-embed-text`. Use a **separate empty PostgreSQL database**
when changing embedding models, recreate API/UI containers, and ingest the corpus.
Do not mix mock and semantic vectors. The setup guide includes database creation and
restart commands. Four chat CPU threads worked better than eight on the tested laptop;
that is hardware-specific, not a universal tuning recommendation.

OpenAI is also supported through `LLM_MODE=openai` and environment configuration.
It requires credentials and may incur provider fees. Never commit `.env` or API keys.

## Architecture

```mermaid
flowchart LR
  UI[Streamlit] --> API[FastAPI]
  API --> Planner
  Planner --> Research
  Research --> PG[PGVector]
  Research --> BM[BM25]
  Research -. optional .-> PC[Pinecone]
  Research --> Analysis
  Analysis --> Critique
  Critique -->|bounded retry| Research
  Critique --> Answer[Cited answer and trace]
```

BM25 caches an in-memory index and invalidates it after ingestion. It loads the corpus
from PostgreSQL; this design is intended for a small demonstration dataset. The reranker
uses token overlap, not a trained cross-encoder.

## Evaluation evidence

The **October 6, 2026** local run used six synthetic documents, 20 chunks, and six
handwritten questions with Qwen 2.5 3B and Nomic embeddings. All six answers contained
the requested facts and a correct source filename in the recorded review. Median
full-request time was 35.36 seconds, with a 25.63â€“131.01 second range. A separate warm
browser request took 8.85 seconds. These are historical laptop measurements, not a
current service guarantee or a production benchmark.

The model's self-critique rejected one correctly sourced answer. An empty-evidence run
also invented a filename; that failure led to deterministic abstention, verified in
[the final check](validation/ollama-final-check.json). Raw failure evidence is retained
rather than hidden. The review was performed by the coding assistant, not an independent
human evaluator. The six-question set is not held out and does not establish general accuracy.

[Mock/retrieval run](validation/LOCAL-RUN.md) documents separate results. Source hit rate
measures retrieval, not answer correctness. No fresh Ragas or TruLens score is claimed.
Those optional integrations require `pip install -e ".[eval]"` and suitable provider
configuration; their presence in the code is not proof that evaluation ran successfully.
MLflow's server runs in Compose, while evaluation scripts need the MLflow client dependency.

## Test and reproduce

Python 3.12 is the verification environment:

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e ".[dev]"
python -m pytest -m "not integration"
python -m ruff check .
python -m mypy src
```

Integration tests need reachable PostgreSQL. Use a dedicated test database and explicit
`POSTGRES_HOST`, `POSTGRES_PORT`, and `POSTGRES_DB` values so tests do not modify a demo
index. On Windows ARM64, Docker avoids dependency wheel limitations encountered in native installs.

CI runs lint, type checks, unit/integration tests with PostgreSQL, mock ingestion,
retrieval comparison, evaluation smoke checks, and Docker builds. Local HTTP scripts
under `scripts/` target the recovery laptop's API port 58000; adjust the URL for a default-port installation.

## API and configuration

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Process liveness |
| `GET /ready` | PostgreSQL probe, selected LLM mode, optional-service status; does not test model inference |
| `POST /ingest` | Index the sample TXT documents |
| `POST /research` | Accept `{"question":"..."}` and return answer, sources, critique, and trace |

Settings live in [src/config.py](src/config.py) and [.env.example](.env.example).
Retrieval controls include `TOP_K`, `MAX_CONTEXT_CHUNKS`, `RERANK_ENABLED`, and `MAX_RETRIES`.
Ollama controls include `OLLAMA_NUM_THREAD`, `OLLAMA_NUM_CTX`, `OLLAMA_NUM_PREDICT`, and
`OLLAMA_TIMEOUT`. Retry traces store the latest stage duration; use full-request latency
for end-to-end comparisons.

## Scope and next work

- Local demonstration only: no API authentication or rate limiting; no verified cloud deployment.
- `infra/k8s/` and `infra/sagemaker/` are unvalidated deployment scaffolding.
- TXT ingestion only; PDF upload is not implemented.
- Same-model critique and valid filenames do not establish claim-level factual support.
- The sample corpus contains an arithmetic inconsistency discussed in the answer review.
- No strict overall request deadline; local calls have a provider timeout and the UI allows longer CPU requests.
- Larger held-out evaluation, numeric consistency checks, ingestion provenance, and workload testing remain future work.
