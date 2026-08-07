"""PGVector-backed vector store — always available, runs against the dockerized Postgres."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_postgres import PGVector

from src.config import get_settings
from src.llm.client import get_llm_client

COLLECTION_NAME = "investment_research"

_store: PGVector | None = None


def get_pgvector_store() -> PGVector:
    global _store
    if _store is None:
        settings = get_settings()
        llm_client = get_llm_client()
        _store = PGVector(
            embeddings=llm_client.embeddings,
            collection_name=COLLECTION_NAME,
            connection=settings.postgres_dsn,
            use_jsonb=True,
        )
    return _store


def add_documents(chunks: list[Document]) -> list[str]:
    if not chunks:
        return []
    store = get_pgvector_store()
    return store.add_documents(chunks)


def similarity_search(query: str, k: int = 5) -> list[Document]:
    store = get_pgvector_store()
    return store.similarity_search(query, k=k)
