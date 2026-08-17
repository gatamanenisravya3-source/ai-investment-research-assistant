"""Wires planner -> research -> analysis -> critique into a LangGraph StateGraph, with a
conditional retry back to research if critique finds the draft ungrounded, capped by
settings.max_retries."""

from __future__ import annotations

import uuid

from langgraph.graph import END, StateGraph

from src.agents.analysis import analyze
from src.agents.critique import critique
from src.agents.planner import plan
from src.agents.research import research
from src.agents.state import ResearchState
from src.config import get_settings


def _route_after_critique(state: ResearchState) -> str:
    settings = get_settings()
    if state.get("grounded", True) or state.get("retry_count", 0) > settings.max_retries:
        return END
    return "research"


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("planner", plan)
    graph.add_node("research", research)
    graph.add_node("analysis", analyze)
    graph.add_node("critique", critique)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "research")
    graph.add_edge("research", "analysis")
    graph.add_edge("analysis", "critique")
    graph.add_conditional_edges(
        "critique", _route_after_critique, {"research": "research", END: END}
    )

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_research(question: str, request_id: str | None = None) -> ResearchState:
    initial_state: ResearchState = {
        "request_id": request_id or uuid.uuid4().hex[:12],
        "question": question,
        "retry_count": 0,
        "timings_ms": {},
    }
    return get_graph().invoke(initial_state)
