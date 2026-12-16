# Portfolio maintenance verification — December 16, 2026

The recovered feature branch and the previously local Ollama improvements are being
published together with their October evidence. No new model-quality or live cloud
deployment result is claimed for December.

Fresh local checks on Python 3.12:

- `python -m pytest -v -m "not integration"`: 56 passed, one optional TruLens test skipped,
  three database integration tests deselected. A pytest cache-permission warning did not
  affect test outcomes.
- `python -m ruff check .`: passed.
- `python -m mypy src`: passed for 35 source files.
- README relative links checked against the checkout.

The current machine did not rerun Docker, database integration, or local-model inference.
October results retain their original dates, limitations, raw answers, and screenshots.
GitHub CI separately runs integration tests with PostgreSQL and Docker builds after publication.

Documentation corrections remove stale retrieval benchmark claims, describe the cached
BM25 implementation accurately, explain model/embedding separation, and distinguish
failed critique from verified support. Raw download/build logs and local environment
files are excluded from publication.
