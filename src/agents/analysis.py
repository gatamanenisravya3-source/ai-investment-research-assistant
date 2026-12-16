"""Synthesizes a source-cited answer from the retrieved evidence."""

from __future__ import annotations

from src.agents.state import ResearchState
from src.agents.timing import timed_stage
from src.llm.client import get_llm_client
from src.observability.logging import get_logger, log_event

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an investment research assistant. Answer the user's question using ONLY the "
    "provided context. Every claim must cite its source by name in bold, e.g. **source_name**. "
    "If the context doesn't support an answer, say so explicitly rather than guessing."
    " Keep the answer concise. After each factual sentence, append the exact filename "
    "from its [Source: filename] tag in double asterisks. Use bold ONLY for filenames. "
    "Preserve the numbers, units, and reporting periods exactly."
)


@timed_stage("analysis")
def analyze(state: ResearchState) -> ResearchState:
    llm_client = get_llm_client()
    context = "\n\n".join(
        f"[Source: {item['source']}] {item['excerpt']}" for item in state.get("retrieved", [])
    )
    user = f"Question: {state['question']}\n\nContext:\n{context}"
    if not state.get("retrieved"):
        state["draft_answer"] = (
            "No supporting sources were retrieved for this question. "
            "I cannot answer it from the available documents."
        )
    else:
        state["draft_answer"] = llm_client.chat(SYSTEM_PROMPT, user)
    log_event(
        logger,
        "generation_completed",
        request_id=state.get("request_id"),
        answer_length=len(state["draft_answer"]),
        llm_mode=llm_client.mode,
    )
    return state
