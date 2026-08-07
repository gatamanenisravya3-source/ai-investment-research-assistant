"""Hybrid retrieval across PGVector + Pinecone via reciprocal rank fusion (RRF).

PGVector is always queried. Pinecone is queried too when configured, and the two ranked
lists are fused; when Pinecone isn't configured, this degrades to PGVector-only —
the "hybrid" architecture is real code exercised either way.
"""

from __future__ import annotations

from langchain_core.documents import Document

from src.retrieval import pgvector_store, pinecone_store

RRF_K = 60


def _doc_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content


def hybrid_search(query: str, k: int = 5) -> list[Document]:
    pgvector_results = pgvector_store.similarity_search(query, k=k * 2)

    if not pinecone_store.pinecone_enabled():
        return pgvector_results[:k]

    pinecone_results = pinecone_store.similarity_search(query, k=k * 2)

    by_key: dict[str, Document] = {}
    fused_scores: dict[str, float] = {}
    for result_list in (pgvector_results, pinecone_results):
        for rank, doc in enumerate(result_list):
            key = _doc_key(doc)
            by_key[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)

    ranked_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    return [by_key[key] for key in ranked_keys[:k]]
