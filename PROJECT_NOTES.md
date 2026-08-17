# Project Notes

Internal reference for keeping resume/portfolio claims about this project technically
accurate. Everything below was actually measured against the running system — nothing is
estimated or aspirational. See the README for the full technical write-up; this is the
condensed, resume-facing summary.

## Architecture (one paragraph)

A LangGraph multi-agent pipeline (planner -> research -> analysis -> critique, with a
capped conditional retry) sits behind a FastAPI backend and a Streamlit UI. Retrieval is
genuinely hybrid: dense vector search (PGVector, always on; Pinecone, optional) fused via
reciprocal rank fusion with BM25 keyword search, then optionally metadata-filtered
(company/fiscal-year, pushed down natively to the vector stores) and lexically reranked.
An `LLMClient` abstraction gives one interface (`chat()`, `embeddings.embed_query()`,
`embeddings.embed_documents()`) across three backends — deterministic mock, local Ollama,
or OpenAI — so the entire system runs and is fully testable with zero external accounts.

## Key engineering decisions

See the README's "Design Decisions" section for the full list with rationale. The
short version: LangGraph for real conditional control flow (not a linear chain), RRF for
fusing dense + sparse retrieval without needing comparable score scales, a manifest-based
idempotency ledger for ingestion (simpler and more portable than depending on vector-store
internals), and a hard retry cap on critique to bound cost/latency.

## Performance measurements (real, measured on this run)

Single-request latency breakdown, mock mode, from the live Streamlit "Research Trace"
panel:

| Stage    | Latency |
|----------|--------:|
| Planner  |  0.18 ms |
| Research | 40.08 ms |
| Analysis |  0.19 ms |
| Critique |  0.12 ms |
| **Total**| **40.57 ms** |

Ingestion (6 sample documents -> 23 chunks): ~0.5s cold, near-instant on a re-run against
already-ingested content (idempotent — 0 chunks re-embedded, all reported as duplicates
skipped via the manifest).

These numbers are mock-mode (no network calls to an external LLM/embedding API) and will
be dominated by real network latency once `OPENAI_API_KEY` or `OLLAMA_MODEL` is set —
re-run and re-capture before quoting a "with a real model" number anywhere.

## Evaluation results (real, measured — never proxy/fake)

Retrieval comparison (`python -m src.eval.retrieval_comparison`), 6 gold questions,
measuring hit-rate against labeled `expected_source` ground truth and real wall-clock
latency — no LLM judge involved:

| Method               | Hit rate | Avg latency |
|-----------------------|--------:|------------:|
| PGVector only         |    0.5  |     17.2 ms |
| BM25 only             |   0.83  |      5.2 ms |
| Hybrid RRF            |    1.0  |      3.5 ms |
| Hybrid RRF + rerank   |    1.0  |      3.4 ms |

Interpretation worth stating precisely: PGVector alone underperforms here specifically
because its embeddings are the deterministic mock (hashing-trick, not semantic) in this
zero-cost configuration — BM25's exact keyword matching is a genuinely stronger signal for
this crude embedding. Hybrid fusion recovers full hit-rate regardless. This ordering may
shift once real semantic embeddings (`OPENAI_API_KEY`/`OLLAMA_MODEL`) are configured —
worth re-measuring at that point rather than assuming the same ranking holds.

**Ragas metrics (faithfulness/answer relevancy/context precision): not available in the
current zero-cost configuration** — they require an LLM judge (`OPENAI_API_KEY` or
`OLLAMA_MODEL`), which isn't configured. `python -m src.eval.ragas_eval` states this
plainly and prints no numbers, by design — do not report Ragas scores for this project
until it's actually been run with a judge model configured.

## Test suite (real, measured)

56 tests total: 55 pass without any extra install in a fresh container; 1 skips because it
needs `trulens-eval` (an optional `[eval]`-extra dependency not installed by default). 3 of
the 56 are `@pytest.mark.integration` (need a real reachable Postgres) and pass when run
against `docker compose up postgres`. `ruff check .` and `mypy src` both report zero
issues across 35 source files.

## Technologies actually implemented

**Core** (required for the app to run): Python, LangGraph, LangChain, LlamaIndex,
FastAPI, Streamlit, PostgreSQL + pgvector, Docker/Docker Compose, rank-bm25.

**Optional** (real integrations, inert until configured): OpenAI GPT-4 (chat +
embeddings), Ollama (local model chat + embeddings), Pinecone (vector store).

**Development/Infrastructure**: pytest, ruff, mypy, GitHub Actions CI, structured JSON
logging (stdlib `logging`), AWS EKS/SageMaker manifests (scaffolding only — **not
deployed, not verified against a live AWS environment** — do not claim this as a
production AWS deployment).

**Evaluation**: MLflow (local, real experiment tracking), Ragas (real when a judge model
is configured; prints nothing otherwise), TruLens (per-run tracking), a hand-labeled gold
Q&A set with `expected_source` ground truth for judge-free retrieval evaluation.
