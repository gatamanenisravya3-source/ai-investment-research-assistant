import pytest
from langchain_core.documents import Document

from src.retrieval import bm25_store, hybrid_retriever, pinecone_store
from src.retrieval.pgvector_store import check_postgres_reachable


def _no_bm25(monkeypatch) -> None:
    """Silences BM25 for tests that care about dense-retrieval fusion specifically."""
    monkeypatch.setattr(hybrid_retriever.bm25_store, "keyword_search", lambda query, k: [])


def test_hybrid_search_falls_back_to_pgvector_only(monkeypatch):
    _no_bm25(monkeypatch)
    fake_docs = [
        Document(page_content="Revenue grew.", metadata={"chunk_id": "a::0", "source": "a.txt"})
    ]
    monkeypatch.setattr(
        hybrid_retriever.pgvector_store,
        "similarity_search",
        lambda query, k, filter=None: fake_docs,
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: False)

    results, trace = hybrid_retriever.hybrid_search("revenue", k=3)
    assert results == fake_docs
    assert trace["pinecone_count"] == 0
    assert trace["final_count"] == 1


def test_hybrid_search_fuses_pgvector_and_pinecone(monkeypatch):
    _no_bm25(monkeypatch)
    doc_a = Document(page_content="A", metadata={"chunk_id": "a::0", "source": "a.txt"})
    doc_b = Document(page_content="B", metadata={"chunk_id": "b::0", "source": "b.txt"})

    monkeypatch.setattr(
        hybrid_retriever.pgvector_store,
        "similarity_search",
        lambda query, k, filter=None: [doc_a, doc_b],
    )
    monkeypatch.setattr(
        hybrid_retriever.pinecone_store,
        "similarity_search",
        lambda query, k, filter=None: [doc_b, doc_a],
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: True)

    results, trace = hybrid_retriever.hybrid_search("query", k=2)
    result_keys = {doc.metadata["chunk_id"] for doc in results}
    assert result_keys == {"a::0", "b::0"}
    assert trace["pgvector_count"] == 2
    assert trace["pinecone_count"] == 2


def test_hybrid_search_includes_bm25_only_matches(monkeypatch):
    """A document only BM25 finds (dense retrieval missed it) should still surface in the
    fused results — proves BM25 is a genuine third input, not decoration."""
    bm25_only_doc = Document(
        page_content="Keyword only match.", metadata={"chunk_id": "kw::0", "source": "kw.txt"}
    )
    monkeypatch.setattr(
        hybrid_retriever.pgvector_store, "similarity_search", lambda query, k, filter=None: []
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: False)
    monkeypatch.setattr(
        hybrid_retriever.bm25_store, "keyword_search", lambda query, k: [bm25_only_doc]
    )

    results, trace = hybrid_retriever.hybrid_search("keyword", k=3)
    assert bm25_only_doc in results
    assert trace["bm25_count"] == 1


def test_detect_metadata_filter_finds_company_and_year():
    filters = hybrid_retriever.detect_metadata_filter(
        "Show me revenue growth from Solara Dynamics' 2025 filings"
    )
    assert filters == {"company": "Solara Dynamics", "fiscal_year": 2025}


def test_detect_metadata_filter_returns_none_when_nothing_detected():
    assert hybrid_retriever.detect_metadata_filter("What happened last quarter?") is None


def test_hybrid_search_pushes_filter_down_to_pgvector(monkeypatch):
    _no_bm25(monkeypatch)
    captured = {}

    def fake_similarity_search(query, k, filter=None):
        captured["filter"] = filter
        return []

    monkeypatch.setattr(
        hybrid_retriever.pgvector_store, "similarity_search", fake_similarity_search
    )
    monkeypatch.setattr(hybrid_retriever.pinecone_store, "pinecone_enabled", lambda: False)

    hybrid_retriever.hybrid_search("margin", full_query="Solara Dynamics 2025 gross margin")
    assert captured["filter"] == {"company": "Solara Dynamics", "fiscal_year": 2025}


def test_pinecone_similarity_search_degrades_gracefully_on_error(monkeypatch):
    """A Pinecone that's configured but currently erroring must not crash the request —
    it should degrade to empty results, same as "not configured"."""
    from src.config import get_settings

    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    get_settings.cache_clear()

    def _raise(*args, **kwargs):
        raise RuntimeError("simulated Pinecone outage")

    monkeypatch.setattr(pinecone_store, "get_pinecone_store", _raise)

    assert pinecone_store.similarity_search("anything") == []


@pytest.mark.integration
@pytest.mark.skipif(
    not check_postgres_reachable(),
    reason="Postgres not reachable — run `docker compose up postgres` first",
)
def test_pgvector_ingest_and_search_roundtrip():
    from src.retrieval import pgvector_store

    docs = [
        Document(
            page_content="Solara gross margin was 27.4 percent in fiscal 2025.",
            metadata={"chunk_id": "roundtrip::0", "source": "roundtrip.txt"},
        )
    ]
    pgvector_store.add_documents(docs)
    results = pgvector_store.similarity_search("gross margin", k=1)
    assert any("gross margin" in doc.page_content.lower() for doc in results)


def test_pinecone_disabled_without_api_key():
    assert pinecone_store.pinecone_enabled() is False
    assert pinecone_store.similarity_search("anything") == []
    assert pinecone_store.add_documents([]) == []


def test_pinecone_enabled_path_adds_and_searches(monkeypatch):
    """Proves the *enabled* Pinecone path actually works end to end (add -> search),
    not just that it gracefully no-ops when disabled. No real network calls: the
    pinecone.Pinecone client and langchain_pinecone.PineconeVectorStore are faked."""
    from src.config import get_settings

    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    get_settings.cache_clear()

    added_docs: list[Document] = []

    class FakePineconeClient:
        def __init__(self, api_key):
            self.api_key = api_key

        def list_indexes(self):
            return [{"name": "investment-research"}]

        def Index(self, name):
            return object()

    class FakeVectorStore:
        def __init__(self, index, embedding):
            pass

        def add_documents(self, docs):
            added_docs.extend(docs)
            return [f"id-{i}" for i in range(len(docs))]

        def similarity_search(self, query, k):
            return added_docs[:k]

    monkeypatch.setattr("pinecone.Pinecone", FakePineconeClient)
    monkeypatch.setattr("langchain_pinecone.PineconeVectorStore", FakeVectorStore)

    assert pinecone_store.pinecone_enabled() is True

    docs = [Document(page_content="Solara margin improved.", metadata={"source": "x.txt"})]
    ids = pinecone_store.add_documents(docs)
    assert ids == ["id-0"]

    results = pinecone_store.similarity_search("margin", k=1)
    assert len(results) == 1
    assert results[0].page_content == "Solara margin improved."


def test_bm25_keyword_search_ranks_exact_matches_first(monkeypatch):
    doc_relevant = Document(
        page_content="Gross margin expanded due to lower input costs.",
        metadata={"chunk_id": "rel::0", "source": "rel.txt"},
    )
    doc_irrelevant_a = Document(
        page_content="Unrelated customer concentration commentary.",
        metadata={"chunk_id": "irrel_a::0", "source": "irrel_a.txt"},
    )
    doc_irrelevant_b = Document(
        page_content="Outlook for next fiscal year guidance ranges.",
        metadata={"chunk_id": "irrel_b::0", "source": "irrel_b.txt"},
    )
    # BM25's IDF formula degenerates to exactly zero for a term appearing in exactly half
    # of a 2-document corpus — a real property of BM25 at tiny scale, not a bug. A third,
    # unrelated document avoids that degenerate case.
    monkeypatch.setattr(
        bm25_store.pgvector_store,
        "get_all_documents",
        lambda: [doc_irrelevant_a, doc_irrelevant_b, doc_relevant],
    )
    bm25_store.invalidate_cache()

    results = bm25_store.keyword_search("gross margin", k=2)
    assert results[0] is doc_relevant


def test_bm25_keyword_search_empty_corpus(monkeypatch):
    monkeypatch.setattr(bm25_store.pgvector_store, "get_all_documents", lambda: [])
    bm25_store.invalidate_cache()

    assert bm25_store.keyword_search("anything") == []
