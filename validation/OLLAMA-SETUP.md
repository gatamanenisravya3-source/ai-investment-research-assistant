# Local model setup

This configuration runs inference locally with Ollama in Docker, without a paid API.
The sample companies and documents are fictional. This is a portfolio demonstration.

## Models

- Chat: `qwen2.5:3b` (about 1.9 GB download).
- Embeddings: `nomic-embed-text` (about 274 MB download).
- Runtime: official `ollama/ollama` Docker image; CPU inference on this machine.
- Chat context: 4,096 tokens; generated response limit: 512 tokens per agent call.
- Chat CPU threads: 4. On this Snapdragon X Plus, the default eight-thread planner
  generated 69 tokens at 0.95 tokens/second; a short four-thread diagnostic generated
  14 tokens at about 34 tokens/second. Different prompts, so this is diagnostic
  evidence rather than a controlled speed benchmark. Use full-request timings below.

Official references: [Qwen model](https://ollama.com/library/qwen2.5:3b),
[embedding model](https://ollama.com/library/nomic-embed-text),
[Ollama Docker setup](https://docs.ollama.com/docker).

## Reproduce

From the repository root, start the optional runtime and download the models once:

For a fresh clone, first copy `.env.example` to `.env` and leave it in mock mode.
Do not overwrite an existing configuration.

```powershell
docker compose --profile local up -d ollama
docker compose up -d postgres
docker compose exec ollama ollama pull qwen2.5:3b
docker compose exec ollama ollama pull nomic-embed-text
```

The `ollama-models` Docker volume preserves downloads across container recreation.
Do not use `docker compose down -v` if you want to retain that volume.

Create a separate database once, after starting PostgreSQL:

```powershell
docker compose exec postgres createdb -U postgres investment_research_ollama
```

Set these values in the ignored `.env`:

```dotenv
LLM_MODE=local
OPENAI_API_KEY=
PINECONE_API_KEY=
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
POSTGRES_DB=investment_research_ollama
POSTGRES_HOST_PORT=55432
MLFLOW_HOST_PORT=55000
API_HOST_PORT=58000
UI_HOST_PORT=58501
```

The port overrides above reproduce the recorded laptop setup. Use different available
ports if needed and pass the corresponding API URL to the verification script. Then:

```powershell
docker compose --profile local up -d --build
./.venv/Scripts/python.exe scripts/verify_ollama.py
```

Open http://localhost:58501. The verification script ingests the six sample documents,
asks the six reference questions, and saves each response as it completes to
`validation/ollama-evaluation.json`. It also asks about an absent year.

## Evaluation interpretation

Review generated answers against the saved reference answers. A retrieved source hit
does not establish that the generated answer is correct. The app's groundedness flag
is a same-model self-check, not an independent human or model evaluation. Six synthetic
questions do not establish performance on real filings or a held-out dataset.

`/ready` checks database connectivity and reports the selected model mode; it does not
probe model inference. Successful research requests provide that evidence.

For mock mode, set `LLM_MODE=mock` and `POSTGRES_DB=investment_research`, then recreate
API/UI containers with `docker compose up -d api ui`. Re-ingest after recreation if
needed. Keep mock and semantic embeddings in separate databases. If the embedding
model changes again, create another empty database and re-ingest.

## Validation changes

The Ollama client now uses a dedicated embedding model. Failed semantic critique calls
leave an answer unverified. UI research requests allow up to 15 minutes because a
multi-agent CPU request can involve several model calls; each Ollama call has a
300-second timeout. This is a local demo configuration, not a concurrency/load test.

Code checks: 58 tests passed (including three database integration tests), one optional
TruLens test skipped before the no-evidence fix. After that fix and its additional
regression test, 56 unit tests passed, one skipped, three integration tests deselected.
Ruff and mypy passed. The final no-evidence HTTP check is recorded separately.

See [answer review](OLLAMA-REVIEW.md) for results and remaining limitations.
