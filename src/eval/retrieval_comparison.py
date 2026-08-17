"""Real, zero-cost retrieval quality comparison: PGVector-only vs BM25-only vs Hybrid RRF
vs Hybrid RRF + lexical rerank.

No LLM judge is involved. "Quality" here is measured hit-rate against `expected_source`
ground truth — src/eval/dataset.py states which real document actually answers each gold
question (an accurate label I can state directly, not an LLM judgment, since I wrote both
the questions and the source documents). Latency is real wall-clock time per query. Every
number this script prints was measured on this run, not estimated.

Usage:
    python -m src.eval.retrieval_comparison
"""

from __future__ import annotations

import time

from langchain_core.documents import Document

from src.config import get_settings
from src.eval.dataset import GOLD_QA
from src.retrieval import bm25_store, hybrid_retriever, pgvector_store


def _hit(expected_source: str, docs: list[Document]) -> bool:
    return any(doc.metadata.get("source") == expected_source for doc in docs)


def _measure(name: str, search_fn) -> dict:
    hits = 0
    latencies_ms = []
    for item in GOLD_QA:
        start = time.perf_counter()
        docs = search_fn(item["question"])
        latencies_ms.append((time.perf_counter() - start) * 1000)
        if _hit(item["expected_source"], docs):
            hits += 1
    return {
        "method": name,
        "hit_rate": round(hits / len(GOLD_QA), 3),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
    }


def run_comparison() -> list[dict]:
    settings = get_settings()
    k = settings.top_k

    return [
        _measure("PGVector only", lambda q: pgvector_store.similarity_search(q, k=k)),
        _measure("BM25 only", lambda q: bm25_store.keyword_search(q, k=k)),
        _measure(
            "Hybrid RRF",
            lambda q: hybrid_retriever.hybrid_search(q, k=k, full_query=q, rerank=False)[0],
        ),
        _measure(
            "Hybrid RRF + rerank",
            lambda q: hybrid_retriever.hybrid_search(q, k=k, full_query=q, rerank=True)[0],
        ),
    ]


def _log_to_mlflow(results: list[dict]) -> None:
    try:
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("investment-research-assistant-eval")
        with mlflow.start_run(run_name="retrieval-comparison"):
            for row in results:
                safe_name = row["method"].lower().replace(" ", "_").replace("+", "plus")
                mlflow.log_metric(f"{safe_name}_hit_rate", row["hit_rate"])
                mlflow.log_metric(f"{safe_name}_avg_latency_ms", row["avg_latency_ms"])
    except Exception as exc:  # best-effort logging only
        print(f"  (skipped MLflow logging: {exc})")


def main() -> None:
    results = run_comparison()
    _log_to_mlflow(results)

    print(f"Retrieval comparison over {len(GOLD_QA)} gold questions (measured, not estimated):")
    print(f"{'Method':<22}{'Hit rate':>10}{'Avg latency':>16}")
    for row in results:
        print(f"{row['method']:<22}{row['hit_rate']:>10}{row['avg_latency_ms']:>14}ms")


if __name__ == "__main__":
    main()
