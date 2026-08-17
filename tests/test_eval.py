"""Tests for the eval harness.

ragas_eval.py needs an LLM judge (OpenAI or local Ollama) and prints no numbers at all in
mock mode — that behavior is what's tested here, not a proxy score. retrieval_comparison.py
is judge-free and always runs; its hit-rate/latency numbers are tested for being real,
internally consistent measurements (right shape, valid ranges), not exact values (those
depend on the corpus and are expected to change as sample data changes).
"""

import pytest
from langchain_core.documents import Document

import src.agents.research as research_module
from src.eval import ragas_eval, retrieval_comparison, trulens_eval
from src.eval.dataset import GOLD_QA
from src.retrieval.pgvector_store import check_postgres_reachable


def _fake_hybrid_search(query, k=None, full_query=None):
    return [
        Document(
            page_content="Solara's gross margin improved due to lower input costs.",
            metadata={"chunk_id": "fake::0", "source": "fake.txt"},
        )
    ], {"final_count": 1}


def test_gold_qa_dataset_is_well_formed():
    assert len(GOLD_QA) > 0
    for item in GOLD_QA:
        assert item["question"].strip()
        assert item["ground_truth"].strip()
        assert item["expected_source"].endswith(".txt")


def test_collect_records_shapes_match_gold_qa(monkeypatch):
    monkeypatch.setattr(research_module, "hybrid_search", _fake_hybrid_search)
    records = ragas_eval._collect_records()
    assert len(records) == len(GOLD_QA)
    for record in records:
        assert set(record) == {"question", "answer", "contexts", "ground_truth"}
        assert record["contexts"]


def test_run_eval_returns_none_without_a_judge_model():
    """The core "no fake evaluation scores" guarantee: in mock mode there is no judge
    model, so run_eval must return None rather than any numeric stand-in."""
    assert ragas_eval._judge_available() is False
    assert ragas_eval.run_eval() is None


def test_log_to_mlflow_failure_is_non_fatal(capsys):
    # No live MLflow server in the test environment (and `mlflow` may not even be
    # installed, since it's behind the [eval] extra) — either way this must not raise.
    ragas_eval._log_to_mlflow({"metric": 1.0}, "test-source")
    captured = capsys.readouterr()
    assert "skipped MLflow logging" in captured.out


def test_ask_helper_returns_grounded_draft_answer(monkeypatch):
    monkeypatch.setattr(research_module, "hybrid_search", _fake_hybrid_search)
    answer = trulens_eval._ask("What happened to the gross margin?")
    assert "fake.txt" in answer


def test_run_trulens_eval_smoke(monkeypatch):
    pytest.importorskip("trulens_eval")
    monkeypatch.setattr(research_module, "hybrid_search", _fake_hybrid_search)
    trulens_eval.run_trulens_eval()


@pytest.mark.integration
@pytest.mark.skipif(
    not check_postgres_reachable(),
    reason="Postgres not reachable — run `docker compose up postgres` first",
)
def test_retrieval_comparison_produces_real_measurements():
    """Runs the actual comparison against live PGVector/BM25 (needs ingested data in
    Postgres — same precondition as the other integration-marked tests)."""
    results = retrieval_comparison.run_comparison()
    method_names = {row["method"] for row in results}
    assert method_names == {"PGVector only", "BM25 only", "Hybrid RRF", "Hybrid RRF + rerank"}
    for row in results:
        assert 0.0 <= row["hit_rate"] <= 1.0
        assert row["avg_latency_ms"] >= 0.0
