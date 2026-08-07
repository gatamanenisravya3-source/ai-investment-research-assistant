"""Runs hybrid retrieval for every sub-query and gathers source-tagged evidence."""

from __future__ import annotations

from src.agents.state import ResearchState
from src.retrieval.hybrid_retriever import hybrid_search

MAX_CHUNKS_PER_SUBQUERY = 3
MAX_TOTAL_CHUNKS = 8


def research(state: ResearchState) -> ResearchState:
    sub_queries = state.get("sub_queries") or [state["question"]]

    seen_chunk_ids: set[str] = set()
    retrieved: list[dict] = []
    for sub_query in sub_queries:
        for doc in hybrid_search(sub_query, k=MAX_CHUNKS_PER_SUBQUERY):
            chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            retrieved.append(
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "chunk_id": chunk_id,
                    "excerpt": doc.page_content,
                }
            )
            if len(retrieved) >= MAX_TOTAL_CHUNKS:
                break
        if len(retrieved) >= MAX_TOTAL_CHUNKS:
            break

    state["retrieved"] = retrieved
    return state
