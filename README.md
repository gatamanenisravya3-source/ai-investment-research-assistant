# AI Investment Research Assistant

A multi-agent AI research assistant that answers investment questions with **source-backed
citations**, retrieved from SEC-filing-style documents and earnings call transcripts via
hybrid semantic search (PGVector + Pinecone).

Built with Python, LangGraph, LangChain, LlamaIndex, OpenAI GPT-4, Pinecone, PGVector,
FastAPI, Streamlit, Docker, MLflow, Ragas, and TruLens, with AWS EKS/SageMaker deployment
scaffolding included (not deployed).

## How it works

```mermaid
flowchart LR
    U[User question] --> P[Planner agent]
    P -->|sub-queries| R[Research agent]
    R -->|hybrid retrieval| PG[(PGVector)]
    R -->|hybrid retrieval| PC[(Pinecone, optional)]
    R --> A[Analysis agent]
    A -->|draft answer + citations| C[Critique agent]
    C -->|grounded| OUT[Answer + citations]
    C -->|ungrounded, retry once| R
```

LangGraph wires four agents into a loop: **Planner** breaks the question into
sub-queries, **Research** runs hybrid retrieval (reciprocal rank fusion across PGVector
and, if configured, Pinecone), **Analysis** synthesizes an answer that cites every source
by name, and **Critique** checks the answer isn't citing anything that wasn't actually
retrieved — looping back to Research once if it is.

**Everything runs with zero external accounts.** Without an `OPENAI_API_KEY`, the LLM and
embeddings layer (`src/llm/client.py`) falls back to a deterministic mock: embeddings use
a hashing-trick bag-of-words vector, and chat completions extract and cite the retrieved
`[Source: ...]` tags directly. Add a real key to `.env` and the exact same code paths
switch to real GPT-4 calls — no other changes needed. The same pattern applies to
Pinecone: it's used when `PINECONE_API_KEY` is set, and silently skipped (PGVector-only)
otherwise.

## Quick start

Requires Docker Desktop (with its Linux/WSL2 engine running).

```bash
cp .env.example .env
docker compose up --build
```

Then:
- Open the UI at http://localhost:8501, click **Ingest sample documents** in the sidebar,
  and ask a question like *"What did Solara Dynamics say about gross margin?"*
- Or hit the API directly: `POST http://localhost:8000/research {"question": "..."}`
- API docs: http://localhost:8000/docs
- MLflow UI: http://localhost:5000

## Adding real API keys

Edit `.env`:
- `OPENAI_API_KEY` — switches chat/embeddings from mock mode to real GPT-4.
- `PINECONE_API_KEY` (+ `PINECONE_INDEX_NAME`) — adds Pinecone into the hybrid retriever
  alongside the always-on local PGVector.

Restart the stack (`docker compose up --build`) and re-ingest after adding keys, since
mock-mode embeddings and real embeddings aren't compatible with each other in the same
vector index.

## Local development (without Docker)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -e ".[dev]"
pytest
```

> **Note on Windows ARM64**: `llama-index-readers-file` pins `pandas<3`, which has no
> prebuilt wheel for Windows ARM64 (only pandas 3.0+ does). On an ARM64 Windows machine,
> installing everything natively isn't practical — use Docker (the `api`/`ui` containers
> run Linux, where pandas wheels are fully available) instead of a local venv for anything
> beyond linting/syntax checks.

## Running the eval harness

Requires the `eval` extra and, for real (non-proxy) scores, an `OPENAI_API_KEY`:

```bash
pip install -e ".[eval]"
python -m src.eval.ragas_eval      # faithfulness / answer relevancy / context precision -> logged to MLflow
python -m src.eval.trulens_eval    # per-run groundedness/relevance tracking via TruLens
```

Without an OpenAI key, `ragas_eval.py` prints deterministic word-overlap proxy metrics
instead of real Ragas scores (documented in the script), so it still runs end-to-end.

## Project layout

- `src/llm/` — LLM + embeddings client, real or deterministic-mock.
- `src/ingestion/` — LlamaIndex-based loading, chunking.
- `src/retrieval/` — PGVector store, Pinecone store, RRF hybrid retriever.
- `src/agents/` — LangGraph multi-agent pipeline (planner/research/analysis/critique).
- `src/api/` — FastAPI backend (`/research`, `/ingest`, `/health`).
- `src/ui/` — Streamlit chat UI.
- `src/eval/` — Ragas + TruLens evaluation scripts, gold Q&A set.
- `data/sample/` — synthetic sample filings/transcripts (see `data/sample/README.md`).
- `infra/docker/` — Dockerfiles for the api/ui/mlflow images.
- `infra/k8s/`, `infra/sagemaker/` — AWS EKS/SageMaker deploy scaffolding, **not applied**
  (see their READMEs for what actually deploying them would require).
- `.github/workflows/ci.yml` — lint + test (mock LLM, real Postgres service container) +
  Docker image builds, no secrets required.

## Tests

`pytest` covers ingestion/chunking, the mock LLM/embeddings, hybrid retriever fallback
logic, the multi-agent graph, and API route contracts — all with mocked or monkeypatched
dependencies, so the suite passes with no API keys and no live Postgres. One
Postgres-dependent round-trip test auto-skips unless a real Postgres is reachable on
`localhost:5432` (e.g. via `docker compose up postgres`).
