"""Runs Ragas evaluation (faithfulness, answer relevancy, context precision) over the
gold Q&A set in src/eval/dataset.py, and logs metrics to MLflow.

Ragas' default metrics use an LLM judge, so a real evaluation only runs when
OPENAI_API_KEY is set. Without one, this prints deterministic word-overlap proxy
metrics instead so the script still runs end-to-end in mock mode.

Usage:
    python -m src.eval.ragas_eval
Requires: pip install -e ".[eval]"
"""

from __future__ import annotations

from src.agents.graph import run_research
from src.config import get_settings
from src.eval.dataset import GOLD_QA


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


def _overlap_ratio(a: str, b: str) -> float:
    a_tokens = set(a.lower().split())
    b_tokens = set(b.lower().split())
    if not a_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens)


def _proxy_metrics(records: list[dict]) -> dict[str, float]:
    """Deterministic stand-in used only when no OPENAI_API_KEY is set."""
    context_recall = sum(
        _overlap_ratio(r["ground_truth"], " ".join(r["contexts"])) for r in records
    ) / len(records)
    answer_groundedness = sum(
        _overlap_ratio(r["answer"], " ".join(r["contexts"])) for r in records
    ) / len(records)
    return {
        "proxy_context_recall": round(context_recall, 3),
        "proxy_answer_groundedness": round(answer_groundedness, 3),
    }


def _ragas_metrics(records: list[dict]) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    dataset = Dataset.from_list(records)
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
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


def run_eval() -> dict[str, float]:
    settings = get_settings()
    records = _collect_records()

    if settings.has_openai_key:
        metrics = _ragas_metrics(records)
        source = "ragas"
    else:
        metrics = _proxy_metrics(records)
        source = "mock-proxy"

    _log_to_mlflow(metrics, source)
    return metrics


def main() -> None:
    metrics = run_eval()
    print("Evaluation metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
