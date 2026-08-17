"""Runs hybrid retrieval for every sub-query and gathers source-tagged evidence, capped at
settings.max_context_chunks total."""

from __future__ import annotations

from src.agents.state import ResearchState, RetrievalTrace
from src.agents.timing import timed_stage
from src.config import get_settings
from src.observability.logging import get_logger, log_event
from src.retrieval.hybrid_retriever import hybrid_search

logger = get_logger(__name__)


@timed_stage("research")
def research(state: ResearchState) -> ResearchState:
    settings = get_settings()
    sub_queries = state.get("sub_queries") or [state["question"]]
    max_total = settings.max_context_chunks

    seen_chunk_ids: set[str] = set()
    retrieved: list[dict] = []
    trace_totals: RetrievalTrace = {
        "pgvector_count": 0,
        "pinecone_count": 0,
        "bm25_count": 0,
        "fused_count": 0,
        "filtered_count": 0,
        "reranked_count": 0,
        "final_count": 0,
        "metadata_filter": None,
    }

    for sub_query in sub_queries:
        docs, trace = hybrid_search(sub_query, full_query=state["question"])
        trace_totals["pgvector_count"] += trace.get("pgvector_count", 0)
        trace_totals["pinecone_count"] += trace.get("pinecone_count", 0)
        trace_totals["bm25_count"] += trace.get("bm25_count", 0)
        trace_totals["fused_count"] += trace.get("fused_count", 0)
        trace_totals["filtered_count"] += trace.get("filtered_count", 0)
        trace_totals["reranked_count"] += trace.get("reranked_count", 0)
        trace_totals["final_count"] += trace.get("final_count", 0)
        if trace.get("metadata_filter"):
            trace_totals["metadata_filter"] = trace["metadata_filter"]

        for doc in docs:
            chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            retrieved.append(
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "chunk_id": chunk_id,
                    "excerpt": doc.page_content,
                    "document_type": doc.metadata.get("document_type"),
                    "company": doc.metadata.get("company"),
                    "fiscal_year": doc.metadata.get("fiscal_year"),
                    "quarter": doc.metadata.get("quarter"),
                    "section": doc.metadata.get("section"),
                }
            )
            if len(retrieved) >= max_total:
                break
        if len(retrieved) >= max_total:
            break

    state["retrieved"] = retrieved
    state["retrieval_trace"] = trace_totals
    log_event(
        logger,
        "retrieval_completed",
        request_id=state.get("request_id"),
        chunk_count=len(retrieved),
        **trace_totals,
    )
    return state
