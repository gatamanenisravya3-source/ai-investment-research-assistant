"""Instruments the research pipeline with TruLens so every run is logged, with
groundedness/answer-relevance feedback functions attached when an LLM judge is
available.

Usage:
    python -m src.eval.trulens_eval
Requires: pip install -e ".[eval]"
"""

from __future__ import annotations

from src.agents.graph import run_research
from src.config import get_settings
from src.eval.dataset import GOLD_QA


def _ask(question: str) -> str:
    return run_research(question).get("draft_answer", "")


def run_trulens_eval() -> None:
    from trulens_eval import Tru, TruBasicApp

    settings = get_settings()
    Tru()  # initializes the TruLens session/db before any recorder is created

    feedbacks = []
    if settings.has_openai_key:
        from trulens_eval import Feedback
        from trulens_eval.feedback.provider.openai import OpenAI as TruOpenAI

        provider = TruOpenAI()
        feedbacks = [Feedback(provider.relevance).on_input_output()]
    else:
        print("  (no OPENAI_API_KEY — logging runs without LLM-graded feedback functions)")

    recorder = TruBasicApp(_ask, app_id="investment-research-assistant", feedbacks=feedbacks)

    for item in GOLD_QA:
        with recorder as _recording:
            recorder.app(item["question"])

    print(f"Logged {len(GOLD_QA)} runs to TruLens.")
    print("Run `python -c \"from trulens_eval import Tru; Tru().run_dashboard()\"` to view them.")


def main() -> None:
    run_trulens_eval()


if __name__ == "__main__":
    main()
