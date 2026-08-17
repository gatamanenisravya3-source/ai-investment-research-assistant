"""Shared state threaded through the LangGraph research pipeline."""

from __future__ import annotations

from typing import TypedDict


class RetrievalTrace(TypedDict, total=False):
    pgvector_count: int
    pinecone_count: int
    bm25_count: int
    fused_count: int
    filtered_count: int
    reranked_count: int
    final_count: int
    metadata_filter: dict | None


class CritiqueResult(TypedDict, total=False):
    grounded: bool
    citation_valid: bool
    has_sources: bool
    answer_addresses_question: bool
    is_empty_or_malformed: bool
    reason: str
    retry_required: bool


class ResearchState(TypedDict, total=False):
    request_id: str
    question: str
    sub_queries: list[str]
    retrieved: list[dict]
    retrieval_trace: RetrievalTrace
    draft_answer: str
    grounded: bool
    critique_result: CritiqueResult
    retry_count: int
    timings_ms: dict[str, float]
