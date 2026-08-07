"""Verifies that every claim in the draft answer is grounded in retrieved evidence.

Mock mode: deterministic check — grounded if evidence was retrieved and every bolded
source name in the answer actually came from retrieval (no fabricated citations).
Real mode: asks GPT-4 to judge groundedness directly against the retrieved context.
"""

from __future__ import annotations

import re

from src.agents.state import ResearchState
from src.llm.client import get_llm_client

_BOLD_SOURCE_RE = re.compile(r"\*\*([^*]+)\*\*")

_SYSTEM_PROMPT = (
    "You verify whether an answer's claims are fully supported by the given context. "
    'Respond with exactly one word: "GROUNDED" or "UNGROUNDED".'
)


def critique(state: ResearchState) -> ResearchState:
    llm_client = get_llm_client()
    retrieved = state.get("retrieved", [])
    draft_answer = state.get("draft_answer", "")
    retrieved_sources = {item["source"] for item in retrieved}

    if llm_client.mode == "mock":
        cited_sources = set(_BOLD_SOURCE_RE.findall(draft_answer))
        grounded = bool(retrieved_sources) and cited_sources.issubset(retrieved_sources)
    else:
        context = "\n".join(f"[Source: {item['source']}] {item['excerpt']}" for item in retrieved)
        user = f"Context:\n{context}\n\nAnswer to verify:\n{draft_answer}"
        verdict = llm_client.chat(_SYSTEM_PROMPT, user).strip().upper()
        grounded = verdict.startswith("GROUNDED")

    state["grounded"] = grounded
    state["retry_count"] = state.get("retry_count", 0) + (0 if grounded else 1)
    return state
