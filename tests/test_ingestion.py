from pathlib import Path

import pytest

from src.ingestion.chunking import chunk_documents
from src.ingestion.loaders import load_source_documents
from src.retrieval.pgvector_store import check_postgres_reachable

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_load_source_documents_finds_sample_files():
    documents = load_source_documents(DATA_DIR)
    assert len(documents) == 6
    sources = {doc.metadata["source"] for doc in documents}
    assert "solara_dynamics_10k_2025.txt" in sources
    assert "northbridge_robotics_10k_2025.txt" in sources
    assert "solara_dynamics_q1_2026_shareholder_letter.txt" in sources
    assert "northbridge_robotics_q2_2026_shareholder_letter.txt" in sources


def test_chunk_documents_assigns_unique_ids_and_keeps_source():
    documents = load_source_documents(DATA_DIR)
    chunks = chunk_documents(documents, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > len(documents)
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    for chunk in chunks:
        assert chunk.metadata["source"]
        assert chunk.page_content.strip()


def test_loaded_documents_carry_real_metadata():
    documents = load_source_documents(DATA_DIR)
    solara_10k = next(
        d for d in documents if d.metadata["source"] == "solara_dynamics_10k_2025.txt"
    )
    assert solara_10k.metadata["company"] == "Solara Dynamics"
    assert solara_10k.metadata["document_type"] == "10-K"
    assert solara_10k.metadata["fiscal_year"] == 2025
    assert solara_10k.metadata["document_id"]


def test_chunk_ids_are_deterministic_across_runs():
    documents = load_source_documents(DATA_DIR)
    chunks_a = chunk_documents(documents, chunk_size=300, chunk_overlap=50)
    chunks_b = chunk_documents(documents, chunk_size=300, chunk_overlap=50)
    assert [c.metadata["chunk_id"] for c in chunks_a] == [
        c.metadata["chunk_id"] for c in chunks_b
    ]


@pytest.mark.integration
@pytest.mark.skipif(
    not check_postgres_reachable(),
    reason="Postgres not reachable — run `docker compose up postgres` first",
)
def test_ingestion_is_idempotent(tmp_path, monkeypatch):
    from src.config import get_settings
    from src.ingestion.ingest import run_ingestion

    sample_file = tmp_path / "idempotency_test_doc.txt"
    sample_file.write_text(
        "This is a unique idempotency test document about test revenue figures."
    )

    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setenv("INGESTION_MANIFEST_PATH", str(manifest_path))
    get_settings.cache_clear()
    try:
        first = run_ingestion(str(tmp_path))
        assert first["chunks_embedded"] > 0
        assert first["duplicates_skipped"] == 0

        second = run_ingestion(str(tmp_path))
        assert second["duplicates_skipped"] == first["chunks_embedded"]
        assert second["chunks_embedded"] == 0
    finally:
        get_settings.cache_clear()
