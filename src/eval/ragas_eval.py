"""Runs Ragas evaluation (faithfulness, answer relevancy, context precision) over the
gold Q&A set in src/eval/dataset.py, logging real metrics to MLflow.

Ragas' metrics fundamentally need an LLM judge. When one is configured (OPENAI_API_KEY or
a local Ollama model via OLLAMA_MODEL), this runs the real Ragas evaluation using that same
model — via LangchainLLMWrapper/LangchainEmbeddingsWrapper, so it works identically for
either provider, not just OpenAI.

In mock mode (no judge available), this deliberately prints **no numbers at all** — see
src/eval/retrieval_comparison.py for a genuinely zero-cost, judge-free quality measurement
(retrieval hit-rate against labeled ground truth) instead of an approximate stand-in that
could be mistaken for a real evaluation score.

Usage:
    python -m src.eval.ragas_eval
Requires: pip install -e ".[eval]"
"""

from __future__ import annotations

from src.agents.graph import run_research
from src.config import get_settings
from src.eval.dataset import GOLD_QA
from src.llm.client import get_llm_client


def _judge_available() -> bool:
    return get_llm_client().mode in ("openai", "local")


def _collect_records() -> list[dict]:
    records = []
    for item in GOLD_QA:
        result = run_research(item["question"])
        contexts = [chunk["excerpt"] for chunk in result.get("retrieved", [])]
        records.append(
            {
                "question": item["question"],
                "answer": result.get("draft_answer", ""),
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
            }
        )
    return records


def _ragas_metrics(records: list[dict]) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    llm_client = get_llm_client()
    dataset = Dataset.from_list(records)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=LangchainLLMWrapper(llm_client.chat_model),
        embeddings=LangchainEmbeddingsWrapper(llm_client.embeddings),
    )
    return {name: round(float(value), 3) for name, value in result.items()}


def _log_to_mlflow(metrics: dict[str, float], source: str) -> None:
    try:
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("investment-research-assistant-eval")
        with mlflow.start_run(run_name=f"eval-{source}"):
            mlflow.log_param("metric_source", source)
            mlflow.log_metrics(metrics)
    except Exception as exc:  # best-effort logging only
        print(f"  (skipped MLflow logging: {exc})")


def run_eval() -> dict[str, float] | None:
    """Returns real Ragas metrics, or None if no judge model is configured — never a
    proxy/approximate score standing in for one."""
    if not _judge_available():
        return None

    records = _collect_records()
    metrics = _ragas_metrics(records)
    _log_to_mlflow(metrics, f"ragas-{get_llm_client().mode}")
    return metrics


def main() -> None:
    metrics = run_eval()
    if metrics is None:
        print(
            "Evaluation requires an external or local judge model. Set OPENAI_API_KEY or "
            "OLLAMA_MODEL in .env and re-run for real Ragas metrics.\n"
            "For a zero-cost, judge-free quality measurement, run:\n"
            "  python -m src.eval.retrieval_comparison"
        )
        return
    print("Ragas evaluation metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
