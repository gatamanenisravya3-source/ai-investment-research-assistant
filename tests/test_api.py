from fastapi.testclient import TestClient

import src.api.routes as routes_module
from src.api.main import app

client = TestClient(app)


def test_health_is_a_trivial_liveness_check():
    """Liveness must not depend on Postgres/anything else — it should succeed even if we
    don't touch any dependency mocks at all."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_ready_ok(monkeypatch):
    monkeypatch.setattr(routes_module, "check_postgres_reachable", lambda: True)
    monkeypatch.setattr(routes_module, "pinecone_enabled", lambda: False)
    monkeypatch.setattr(routes_module, "_mlflow_reachable", lambda: False)

    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["postgres"] is True
    assert body["llm_mode"] == "mock"


def test_ready_returns_503_when_postgres_unreachable(monkeypatch):
    monkeypatch.setattr(routes_module, "check_postgres_reachable", lambda: False)
    monkeypatch.setattr(routes_module, "_mlflow_reachable", lambda: False)

    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"]["postgres"] is False


def test_research_endpoint_returns_citations(monkeypatch):
    fake_result = {
        "draft_answer": "**doc.txt** says revenue grew.",
        "sub_queries": ["What happened?"],
        "retrieved": [{"source": "doc.txt", "chunk_id": "doc::0", "excerpt": "Revenue grew."}],
        "grounded": True,
    }
    monkeypatch.setattr(
        routes_module, "run_research", lambda question, request_id=None: fake_result
    )

    response = client.post("/research", json={"question": "What happened?"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == "doc.txt"
    assert body["citations"][0]["excerpt"] == "Revenue grew."
    assert body["grounded"] is True
    assert body["trace"]["request_id"]


def test_research_endpoint_rejects_empty_question():
    response = client.post("/research", json={"question": "   "})
    assert response.status_code == 400


def test_research_endpoint_rejects_overlong_question():
    response = client.post("/research", json={"question": "x" * 2001})
    assert response.status_code == 422


def test_research_endpoint_returns_503_on_db_error(monkeypatch):
    import psycopg

    def _raise(question, request_id=None):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(routes_module, "run_research", _raise)

    response = client.post("/research", json={"question": "Any question?"})
    assert response.status_code == 503


def test_research_endpoint_returns_502_on_llm_provider_error(monkeypatch):
    from src.llm.client import LLMProviderError

    def _raise(question, request_id=None):
        raise LLMProviderError("provider timed out")

    monkeypatch.setattr(routes_module, "run_research", _raise)

    response = client.post("/research", json={"question": "Any question?"})
    assert response.status_code == 502


def test_research_endpoint_returns_safe_500_on_unexpected_error(monkeypatch):
    def _raise(question, request_id=None):
        raise ValueError("something unexpected")

    monkeypatch.setattr(routes_module, "run_research", _raise)

    # A real ASGI server would never propagate this exception to the caller — it would hit
    # our global handler and come back as a clean 500. TestClient re-raises by default
    # (useful for debugging most tests), so this one test opts out to exercise that handler
    # for real, the same way it would behave in production.
    non_raising_client = TestClient(app, raise_server_exceptions=False)
    response = non_raising_client.post("/research", json={"question": "Any question?"})
    assert response.status_code == 500
    assert "internal error" in response.json()["detail"].lower()
    assert "ValueError" not in response.text


def test_ingest_endpoint(monkeypatch):
    fake_result = {
        "documents": 4,
        "documents_skipped": 0,
        "chunks": 12,
        "chunks_embedded": 12,
        "duplicates_skipped": 0,
        "pgvector_ids": 12,
        "pinecone_ids": 0,
        "pinecone_enabled": False,
        "processing_time_seconds": 0.5,
    }
    monkeypatch.setattr(routes_module, "run_ingestion", lambda data_dir="data/sample": fake_result)

    response = client.post("/ingest")
    assert response.status_code == 200
    assert response.json() == fake_result
