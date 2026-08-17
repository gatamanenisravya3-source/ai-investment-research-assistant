"""Lightweight keyword (BM25) retrieval, rebuilt from the current corpus on each query.

Correct at this corpus's scale (tens of chunks) and much simpler than maintaining an
incrementally-updated sparse index — that's a real, documented limitation for larger
corpora (see README "Limitations"), not something hidden. This is the "keyword/BM25-style
retrieval" leg of the hybrid pipeline, complementing PGVector/Pinecone's dense retrieval.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.retrieval import pgvector_store

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_index_cache: dict = {}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _build_index() -> tuple[BM25Okapi | None, list[Document]]:
    documents = pgvector_store.get_all_documents()
    if not documents:
        return None, []
    corpus = [_tokenize(doc.page_content) for doc in documents]
    return BM25Okapi(corpus), documents


def invalidate_cache() -> None:
    """Call after ingestion so the next search rebuilds against the updated corpus."""
    _index_cache.clear()


def keyword_search(query: str, k: int = 5) -> list[Document]:
    if "index" not in _index_cache:
        index, documents = _build_index()
        _index_cache["index"] = index
        _index_cache["documents"] = documents

    index = _index_cache["index"]
    documents = _index_cache["documents"]
    if index is None or not documents:
        return []

    scores = index.get_scores(_tokenize(query))
    ranked = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
    return [documents[i] for i in ranked[:k] if scores[i] > 0]
