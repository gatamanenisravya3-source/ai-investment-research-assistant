"""Verifies the draft answer before it's returned: is it grounded in retrieved evidence,
does it cite only sources that were actually retrieved, is it non-empty, does it plausibly
address the question. Returns a structured CritiqueResult (not a bare bool) so the API/UI
can show *why* an answer passed or failed, not just a pass/fail flag.

Mock mode: every check is deterministic and rule-based. Real (openai/local) mode: keeps
the existing semantic groundedness call, with a safe structural fallback if that call
itself fails (a broken LLM call shouldn't crash the whole request).
"""

from __future__ import annotations

import re

from src.agents.state import CritiqueResult, ResearchState
from src.agents.timing import timed_stage
from src.config import get_settings
from src.llm.client import get_llm_client
from src.observability.logging import get_logger, log_event

logger = get_logger(__name__)

_BOLD_SOURCE_RE = re.compile(r"\*\*([^*]+)\*\*")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_SYSTEM_PROMPT = (
    "You verify whether an answer's claims are fully supported by the given context. "
    'Respond with exactly one word: "GROUNDED" or "UNGROUNDED".'
)


def _addresses_question(question: str, answer: str) -> bool:
    question_tokens = set(_TOKEN_RE.findall(question.lower()))
    answer_tokens = set(_TOKEN_RE.findall(answer.lower()))
    return bool(question_tokens & answer_tokens)


def _mock_critique(question: str, draft_answer: str, retrieved: list[dict]) -> CritiqueResult:
    retrieved_sources = {item["source"] for item in retrieved}
    cited_sources = set(_BOLD_SOURCE_RE.findall(draft_answer))

    has_sources = bool(retrieved_sources)
    citation_valid = cited_sources.issubset(retrieved_sources)
    is_empty_or_malformed = len(draft_answer.strip()) < 10
    answer_addresses_question = _addresses_question(question, draft_answer)

    grounded = has_sources and citation_valid and not is_empty_or_malformed

    if is_empty_or_malformed:
        reason = "The draft answer is empty or too short to be meaningful."
    elif not has_sources:
        reason = "No sources were retrieved to ground this answer."
    elif not citation_valid:
        reason = "The answer cites a source that was not actually retrieved."
    elif not answer_addresses_question:
        reason = "The answer shares no vocabulary with the question — likely off-topic."
    else:
        reason = "Every cited source was actually retrieved."

    return {
        "grounded": grounded,
        "citation_valid": citation_valid,
        "has_sources": has_sources,
        "answer_addresses_question": answer_addresses_question,
        "is_empty_or_malformed": is_empty_or_malformed,
        "reason": reason,
        "retry_required": not grounded,
    }


def _llm_critique(question: str, draft_answer: str, retrieved: list[dict]) -> CritiqueResult:
    llm_client = get_llm_client()
    retrieved_sources = {item["source"] for item in retrieved}
    has_sources = bool(retrieved_sources)
    is_empty_or_malformed = len(draft_answer.strip()) < 10
    cited_sources = set(_BOLD_SOURCE_RE.findall(draft_answer))
    citation_valid = cited_sources.issubset(retrieved_sources)
    answer_addresses_question = _addresses_question(question, draft_answer)

    context = "\n".join(f"[Source: {item['source']}] {item['excerpt']}" for item in retrieved)
    user = f"Context:\n{context}\n\nAnswer to verify:\n{draft_answer}"

    try:
        verdict = llm_client.chat(_SYSTEM_PROMPT, user).strip().upper()
        semantically_grounded = verdict.startswith("GROUNDED")
        reason = f"LLM groundedness check returned: {verdict[:80]!r}"
    except Exception as exc:
        # A failed semantic check must not crash the request — fall back to the same
        # structural checks mock mode uses, and say so plainly.
        semantically_grounded = has_sources and not is_empty_or_malformed
        reason = f"LLM groundedness check failed ({exc}); fell back to structural checks."

    grounded = (
        semantically_grounded and citation_valid and has_sources and not is_empty_or_malformed
    )

    return {
        "grounded": grounded,
        "citation_valid": citation_valid,
        "has_sources": has_sources,
        "answer_addresses_question": answer_addresses_question,
        "is_empty_or_malformed": is_empty_or_malformed,
        "reason": reason,
        "retry_required": not grounded,
    }


@timed_stage("critique")
def critique(state: ResearchState) -> ResearchState:
    llm_client = get_llm_client()
    retrieved = state.get("retrieved", [])
    draft_answer = state.get("draft_answer", "")
    question = state.get("question", "")

    if llm_client.mode == "mock":
        result = _mock_critique(question, draft_answer, retrieved)
    else:
        result = _llm_critique(question, draft_answer, retrieved)

    state["critique_result"] = result
    state["grounded"] = result["grounded"]
    state["retry_count"] = state.get("retry_count", 0) + (0 if result["grounded"] else 1)

    log_event(
        logger,
        "critique_completed",
        request_id=state.get("request_id"),
        grounded=result["grounded"],
        retry_required=result["retry_required"],
        reason=result["reason"],
    )
    settings = get_settings()
    if result["retry_required"] and state["retry_count"] <= settings.max_retries:
        log_event(
            logger,
            "retry_triggered",
            request_id=state.get("request_id"),
            retry_count=state["retry_count"],
        )
    return state
