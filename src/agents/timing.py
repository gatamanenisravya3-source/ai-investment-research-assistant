"""Wraps a LangGraph node so its wall-clock latency is recorded into
state["timings_ms"][stage_name] — real, measured per invocation, never estimated."""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import wraps

from src.agents.state import ResearchState

StageFn = Callable[[ResearchState], ResearchState]


def timed_stage(name: str) -> Callable:
    def decorator(fn: StageFn) -> StageFn:
        @wraps(fn)
        def wrapper(state: ResearchState) -> ResearchState:
            start = time.perf_counter()
            result = fn(state)
            elapsed_ms = (time.perf_counter() - start) * 1000
            timings = result.setdefault("timings_ms", {})
            timings[name] = round(elapsed_ms, 2)
            return result

        return wrapper

    return decorator
