"""Hybrid retrieval: PGVector (dense) + Pinecone (dense, optional) + BM25 (keyword/sparse),
fused via reciprocal rank fusion (RRF), optionally metadata-filtered (pushed down to the
vector stores' native filter support) and lexically reranked.

This is the real hybrid-retrieval pipeline: dense embedding similarity from two possible
vector stores plus sparse keyword matching, combined without needing their similarity
scores to be on comparable scales (that's what RRF buys you — it only needs each list's
*rank order*, not its raw scores).
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

from src.config import get_settings
from src.ingestion.metadata import COMPANY_SLUGS
from src.retrieval import bm25_store, pgvector_store, pinecone_store

RRF_K = 60

_YEAR_RE = re.compile(r"20\d{2}")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _doc_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content


def detect_metadata_filter(query: str) -> dict | None:
    """Best-effort: if the query confidently names a known company and/or a year, build a
    metadata filter to push down to the vector stores. Returns None (search everything)
    when nothing is confidently detected — never guesses partially. This is what lets
    "revenue growth from 2025 filings" style questions restrict retrieval by company/year.
    """
    filters: dict = {}

    for company in COMPANY_SLUGS.values():
        if company.lower() in query.lower():
            filters["company"] = company
            break

    year_match = _YEAR_RE.search(query)
    if year_match:
        filters["fiscal_year"] = int(year_match.group(0))

    return filters or None


def _lexical_rerank(query: str, docs: list[Document]) -> list[Document]:
    """Lightweight heuristic re-score by token overlap with the *original* question — not a
    trained cross-encoder model. Tie-breaks the RRF fusion order using the full question,
    which an individual sub-query may only partially capture."""
    query_tokens = set(_TOKEN_RE.findall(query.lower()))

    def overlap_score(doc: Document) -> int:
        doc_tokens = set(_TOKEN_RE.findall(doc.page_content.lower()))
        return len(query_tokens & doc_tokens)

    return sorted(docs, key=overlap_score, reverse=True)


def hybrid_search(
    query: str,
    k: int | None = None,
    full_query: str | None = None,
    rerank: bool | None = None,
) -> tuple[list[Document], dict]:
    """Returns (results, trace). `full_query` is the user's original question — used for
    metadata-filter detection and reranking even when `query` is a narrower sub-query.
    `rerank` overrides settings.rerank_enabled when explicitly passed (used by
    src/eval/retrieval_comparison.py to compare with/without the rerank stage)."""
    settings = get_settings()
    k = k or settings.top_k
    rerank_enabled = settings.rerank_enabled if rerank is None else rerank
    filter_source = full_query or query
    metadata_filter = detect_metadata_filter(filter_source)

    pgvector_results = pgvector_store.similarity_search(query, k=k * 2, filter=metadata_filter)
    pinecone_results = (
        pinecone_store.similarity_search(query, k=k * 2, filter=metadata_filter)
        if pinecone_store.pinecone_enabled()
        else []
    )
    bm25_results = bm25_store.keyword_search(query, k=k * 2)

    by_key: dict[str, Document] = {}
    fused_scores: dict[str, float] = {}
    for result_list in (pgvector_results, pinecone_results, bm25_results):
        for rank, doc in enumerate(result_list):
            key = _doc_key(doc)
            by_key[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)

    ranked_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    fused = [by_key[key] for key in ranked_keys]

    # metadata_filter is pushed down natively to PGVector/Pinecone; BM25 has no filter
    # support, so post-filter its contributions here too for consistency.
    if metadata_filter:
        fused = [
            doc
            for doc in fused
            if all(doc.metadata.get(field) == value for field, value in metadata_filter.items())
        ]
    filtered_count = len(fused)

    candidates = fused[: max(k * 2, k)]
    if rerank_enabled:
        candidates = _lexical_rerank(filter_source, candidates)
    reranked_count = len(candidates)

    final = candidates[:k]

    trace = {
        "pgvector_count": len(pgvector_results),
        "pinecone_count": len(pinecone_results),
        "bm25_count": len(bm25_results),
        "fused_count": len(fused),
        "filtered_count": filtered_count,
        "reranked_count": reranked_count,
        "final_count": len(final),
        "metadata_filter": metadata_filter,
    }
    return final, trace
