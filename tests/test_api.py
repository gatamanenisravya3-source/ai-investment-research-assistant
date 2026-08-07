from fastapi.testclient import TestClient

import src.api.routes as routes_module
from src.api.main import app

client = TestClient(app)


def test_health_ok(monkeypatch):
    monkeypatch.setattr(routes_module, "get_pgvector_store", lambda: object())
    monkeypatch.setattr(routes_module, "pinecone_enabled", lambda: False)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_mode"] == "mock"


def test_health_degraded_when_pgvector_unreachable(monkeypatch):
    def _raise():
        raise RuntimeError("no connection")

    monkeypatch.setattr(routes_module, "get_pgvector_store", _raise)

    response = client.get("/health")
    assert response.json()["status"] == "degraded"


def test_research_endpoint_returns_citations(monkeypatch):
    fake_result = {
        "draft_answer": "**doc.txt** says revenue grew.",
        "sub_queries": ["What happened?"],
        "retrieved": [{"source": "doc.txt", "chunk_id": "doc::0", "excerpt": "Revenue grew."}],
        "grounded": True,
    }
    monkeypatch.setattr(routes_module, "run_research", lambda question: fake_result)

    response = client.post("/research", json={"question": "What happened?"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == [{"source": "doc.txt", "excerpt": "Revenue grew."}]
    assert body["grounded"] is True


def test_research_endpoint_rejects_empty_question():
    response = client.post("/research", json={"question": "   "})
    assert response.status_code == 400


def test_ingest_endpoint(monkeypatch):
    fake_result = {
        "documents": 4,
        "chunks": 12,
        "pgvector_ids": 12,
        "pinecone_ids": 0,
        "pinecone_enabled": False,
    }
    monkeypatch.setattr(routes_module, "run_ingestion", lambda data_dir="data/sample": fake_result)

    response = client.post("/ingest")
    assert response.status_code == 200
    assert response.json() == fake_result
