from langchain_core.documents import Document

import src.agents.research as research_module
from src.agents.critique import _mock_critique
from src.agents.graph import run_research


def test_mock_critique_grounded_when_citation_valid():
    retrieved = [{"source": "doc.txt", "chunk_id": "d::0", "excerpt": "Revenue grew 10%."}]
    result = _mock_critique(
        question="What happened to revenue?",
        draft_answer="According to **doc.txt**: revenue grew.",
        retrieved=retrieved,
    )
    assert result["grounded"] is True
    assert result["citation_valid"] is True
    assert result["has_sources"] is True
    assert result["retry_required"] is False


def test_mock_critique_ungrounded_when_citation_not_retrieved():
    retrieved = [{"source": "doc.txt", "chunk_id": "d::0", "excerpt": "Revenue grew 10%."}]
    result = _mock_critique(
        question="What happened to revenue?",
        draft_answer="According to **made_up.txt**: revenue grew.",
        retrieved=retrieved,
    )
    assert result["grounded"] is False
    assert result["citation_valid"] is False
    assert result["retry_required"] is True
    assert "not actually retrieved" in result["reason"]


def test_mock_critique_ungrounded_when_no_sources():
    result = _mock_critique(
        question="Anything?", draft_answer="I have no information to answer this.", retrieved=[]
    )
    assert result["grounded"] is False
    assert result["has_sources"] is False
    assert "No sources" in result["reason"]


def test_mock_critique_flags_empty_answer():
    retrieved = [{"source": "doc.txt", "chunk_id": "d::0", "excerpt": "..."}]
    result = _mock_critique(question="Anything?", draft_answer="  ", retrieved=retrieved)
    assert result["is_empty_or_malformed"] is True
    assert result["grounded"] is False


def test_mock_critique_flags_off_topic_answer():
    retrieved = [{"source": "doc.txt", "chunk_id": "d::0", "excerpt": "unrelated text"}]
    result = _mock_critique(
        question="zzz qqq xxx",
        draft_answer="**doc.txt** says something completely different words here",
        retrieved=retrieved,
    )
    assert result["answer_addresses_question"] is False


def test_critique_result_present_on_full_run(monkeypatch):
    fake_doc = Document(
        page_content="Solara's gross margin was 27.4%.",
        metadata={"chunk_id": "solara::0", "source": "solara_dynamics_10k_2025.txt"},
    )
    monkeypatch.setattr(
        research_module, "hybrid_search", lambda query, k=None, full_query=None: ([fake_doc], {})
    )

    result = run_research("What was the gross margin?")
    critique_result = result["critique_result"]
    assert critique_result["grounded"] is True
    assert critique_result["has_sources"] is True
    assert critique_result["reason"]


def test_retry_capped_at_max_retries(monkeypatch):
    """An always-ungrounded answer (no sources ever retrieved) must not retry forever —
    it should stop exactly at settings.max_retries + 1 attempts."""
    from src.config import get_settings

    monkeypatch.setattr(
        research_module, "hybrid_search", lambda query, k=None, full_query=None: ([], {})
    )

    result = run_research("Unanswerable question with no matching data anywhere?")
    settings = get_settings()
    assert result["retry_count"] == settings.max_retries + 1
    assert result["grounded"] is False
