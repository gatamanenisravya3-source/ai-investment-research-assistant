import socket

import pytest
from langchain_core.documents import Document

from src.retrieval import hybrid_retriever, pinecone_store


def _postgres_reachable(host: str = "localhost", port: int = 5432) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def test_hybrid_search_falls_back_to_pgvector_only(monkeypatch):
    fake_docs = [
        Document(page_content="Revenue grew.", metadata={"chunk_id": "a::0", "source": "a.txt"})
    ]
    monkeypatch.setattr(
        hybrid_retriever.pgvector_store, "similarity_search", lambda query, k: fake_docs
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: False)

    results = hybrid_retriever.hybrid_search("revenue", k=3)
    assert results == fake_docs


def test_hybrid_search_fuses_both_stores(monkeypatch):
    doc_a = Document(page_content="A", metadata={"chunk_id": "a::0", "source": "a.txt"})
    doc_b = Document(page_content="B", metadata={"chunk_id": "b::0", "source": "b.txt"})

    monkeypatch.setattr(
        hybrid_retriever.pgvector_store, "similarity_search", lambda query, k: [doc_a, doc_b]
    )
    monkeypatch.setattr(
        hybrid_retriever.pinecone_store, "similarity_search", lambda query, k: [doc_b, doc_a]
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: True)

    results = hybrid_retriever.hybrid_search("query", k=2)
    result_keys = {doc.metadata["chunk_id"] for doc in results}
    assert result_keys == {"a::0", "b::0"}


@pytest.mark.skipif(
    not _postgres_reachable(),
    reason="Postgres not reachable — run `docker compose up postgres` first",
)
def test_pgvector_ingest_and_search_roundtrip():
    from src.retrieval import pgvector_store

    docs = [
        Document(
            page_content="Solara gross margin was 27.4 percent in fiscal 2025.",
            metadata={"chunk_id": "roundtrip::0", "source": "roundtrip.txt"},
        )
    ]
    pgvector_store.add_documents(docs)
    results = pgvector_store.similarity_search("gross margin", k=1)
    assert any("gross margin" in doc.page_content.lower() for doc in results)


def test_pinecone_disabled_without_api_key():
    assert pinecone_store.pinecone_enabled() is False
    assert pinecone_store.similarity_search("anything") == []
    assert pinecone_store.add_documents([]) == []
