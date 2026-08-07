"""Decomposes the user's question into 1-3 focused sub-queries for retrieval."""

from __future__ import annotations

import json
import re

from src.agents.state import ResearchState
from src.llm.client import get_llm_client

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

_SYSTEM_PROMPT = (
    "Break the user's investment research question into 1-3 focused sub-questions that "
    "together would let an analyst answer it. Respond with a JSON array of strings only, "
    "no other text."
)


def plan(state: ResearchState) -> ResearchState:
    question = state["question"]
    llm_client = get_llm_client()

    if llm_client.mode == "mock":
        sub_queries = _heuristic_split(question)
    else:
        raw = llm_client.chat(_SYSTEM_PROMPT, question)
        sub_queries = _parse_json_array(raw) or [question]

    state["sub_queries"] = sub_queries
    return state


def _heuristic_split(question: str) -> list[str]:
    parts = re.split(r"\band\b", question, flags=re.IGNORECASE)
    parts = [p.strip(" ?.") for p in parts if p.strip(" ?.")]
    return parts or [question]


def _parse_json_array(raw: str) -> list[str] | None:
    match = _JSON_ARRAY_RE.search(raw)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return parsed
    return None
