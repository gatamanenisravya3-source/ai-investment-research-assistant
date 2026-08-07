"""Synthesizes a source-cited answer from the retrieved evidence."""

from __future__ import annotations

from src.agents.state import ResearchState
from src.llm.client import get_llm_client

SYSTEM_PROMPT = (
    "You are an investment research assistant. Answer the user's question using ONLY the "
    "provided context. Every claim must cite its source by name in bold, e.g. **source_name**. "
    "If the context doesn't support an answer, say so explicitly rather than guessing."
)


def analyze(state: ResearchState) -> ResearchState:
    llm_client = get_llm_client()
    context = "\n\n".join(
        f"[Source: {item['source']}] {item['excerpt']}" for item in state.get("retrieved", [])
    )
    user = f"Question: {state['question']}\n\nContext:\n{context}"
    state["draft_answer"] = llm_client.chat(SYSTEM_PROMPT, user)
    return state
