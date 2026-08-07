"""Pinecone-backed vector store — optional. No-ops gracefully when PINECONE_API_KEY is
unset so hybrid_retriever.py transparently falls back to PGVector-only."""

from __future__ import annotations

from langchain_core.documents import Document

from src.config import get_settings
from src.llm.client import get_llm_client


def pinecone_enabled() -> bool:
    return get_settings().has_pinecone_key


def _embedding_dimension() -> int:
    return len(get_llm_client().embeddings.embed_query("dimension probe"))


def _get_index():
    from pinecone import Pinecone, ServerlessSpec

    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = {idx["name"] for idx in pc.list_indexes()}
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=_embedding_dimension(),
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    return pc.Index(settings.pinecone_index_name)


def get_pinecone_store():
    from langchain_pinecone import PineconeVectorStore

    if not pinecone_enabled():
        raise RuntimeError("Pinecone is not configured (PINECONE_API_KEY unset)")
    return PineconeVectorStore(index=_get_index(), embedding=get_llm_client().embeddings)


def add_documents(chunks: list[Document]) -> list[str]:
    if not pinecone_enabled() or not chunks:
        return []
    return get_pinecone_store().add_documents(chunks)


def similarity_search(query: str, k: int = 5) -> list[Document]:
    if not pinecone_enabled():
        return []
    return get_pinecone_store().similarity_search(query, k=k)
