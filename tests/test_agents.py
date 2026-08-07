from langchain_core.documents import Document

import src.agents.research as research_module
from src.agents.graph import run_research


def test_run_research_produces_grounded_cited_answer(monkeypatch):
    fake_docs = [
        Document(
            page_content="Solara's fiscal 2025 gross margin was 27.4%, up from 24.1%.",
            metadata={"chunk_id": "solara::0", "source": "solara_dynamics_10k_2025.txt"},
        )
    ]
    monkeypatch.setattr(research_module, "hybrid_search", lambda query, k: fake_docs)

    result = run_research("What was Solara's gross margin?")

    assert result["grounded"] is True
    assert "solara_dynamics_10k_2025.txt" in result["draft_answer"]
    assert len(result["retrieved"]) == 1


def test_run_research_handles_no_retrieved_context(monkeypatch):
    monkeypatch.setattr(research_module, "hybrid_search", lambda query, k: [])

    result = run_research("What happened to a company with no data?")

    assert result["retrieved"] == []
    assert "No supporting sources" in result["draft_answer"]


def test_run_research_dedupes_chunks_across_subqueries(monkeypatch):
    shared_doc = Document(
        page_content="Shared evidence.",
        metadata={"chunk_id": "shared::0", "source": "shared.txt"},
    )
    monkeypatch.setattr(research_module, "hybrid_search", lambda query, k: [shared_doc])

    result = run_research("What about A and what about B?")

    assert len(result["retrieved"]) == 1
