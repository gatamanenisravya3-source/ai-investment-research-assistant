# Local recovery validation — October 6, 2026

## Open the application

- Research UI: http://localhost:58501
- API documentation: http://localhost:58000/docs
- MLflow server: http://localhost:55000
- PostgreSQL: 127.0.0.1:55432

The existing `resumepro` Docker project was left running. The recovery project's ports are bound to localhost and configured through the ignored `.env` file. Model mode is explicitly `mock`, with external model/vector-store keys blank.

From the repository folder:

```powershell
docker compose up -d --build
docker compose ps
# Stop only this project's services when finished:
docker compose stop
```

## Observed results

- API, UI, PostgreSQL, and MLflow containers reached healthy status.
- API readiness confirmed PostgreSQL and MLflow reachable, mock mode active, Pinecone disabled.
- Ingestion: six synthetic documents, 20 chunks, 20 stored vectors; 2.446 seconds in this run.
- Immediate repeat: zero new embeddings, 20 duplicates skipped; 0.002 seconds.
- All six existing gold questions returned answers and citations, including their expected source file.
- Blank question: HTTP 400.
- Solara question about year 2099: no retrieved citations and `grounded=false`.
- A question submitted in Streamlit displayed a mock response, source citation, and research trace controls.

Raw HTTP responses: `local-smoke.json`. Repeat the check with:

```powershell
./.venv/Scripts/python.exe scripts/verify_local.py
```

The script mutates only the demo's sample corpus through its ingestion endpoint. Expected-source coverage is recorded, not treated as proof that the answer is correct. Its no-evidence check exercises a metadata-filtered year absent from the corpus, not every type of unanswerable question.

## Retrieval comparison

Measured inside the API container using `python -m src.eval.retrieval_comparison`, before integration tests. Default top-k: 5; six gold questions; six synthetic documents; mock hashing embeddings. One run, sequential method order, no repeated-run confidence intervals; latency comparisons are affected by warm-up and caching.

| Method | Source hit rate @ 5 | Mean query latency |
| --- | --- | --- |
| PGVector | 6/6 | 16.86 ms |
| BM25 | 6/6 | 0.86 ms |
| Hybrid RRF | 6/6 | 2.95 ms |
| Hybrid RRF + lexical rerank | 6/6 | 2.79 ms |

These are document-level retrieval results on a tiny synthetic set, not real-model answer accuracy or production-scale performance. All methods found the correct file; this run does not establish an improvement from hybrid retrieval. The mock answer extracts/truncates passages and can omit the actual requested figure even when it cites the right document.

The MLflow server is healthy, but benchmark logging was skipped because the API image does not include the optional MLflow client. `src.eval.ragas_eval` correctly reported that a judge model is required and printed no quality scores. Real OpenAI/Ollama, Pinecone, and TruLens behavior was not validated.

## Tests and changes

Full local suite: **55 passed, 1 skipped** in 5.65 seconds. The skip is the optional TruLens smoke test. Three integration tests used a separate `investment_recovery_tests` database in the recovery PostgreSQL container, protecting the demo corpus. The integration benchmark test checks output structure/ranges; the separate populated-corpus run above supplies the retrieval measurements.

```powershell
$env:POSTGRES_HOST='127.0.0.1'
$env:POSTGRES_PORT='55432'
$env:POSTGRES_DB='investment_recovery_tests'
$env:PGCONNECT_TIMEOUT='5'
./.venv/Scripts/python.exe -m pytest -q
```

An initial run exposed a test fixture reading `.env`; the fixture now ignores that file and resets model configuration while preserving explicit database variables. The final run also used an explicit IPv4 address and connection timeout after the localhost-based run stalled. A non-failing pytest cache-write warning occurred. Lint and source type checks passed.

Other changes: configurable loopback host ports, reusable HTTP verification script, and automatic sidebar sizing instead of forcing it open on narrow screens. Changes are local and have not been pushed to GitHub.
