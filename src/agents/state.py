"""Shared state threaded through the LangGraph research pipeline."""

from __future__ import annotations

from typing import TypedDict


class ResearchState(TypedDict, total=False):
    question: str
    sub_queries: list[str]
    retrieved: list[dict]
    draft_answer: str
    grounded: bool
    retry_count: int
