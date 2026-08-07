from pathlib import Path

from src.ingestion.chunking import chunk_documents
from src.ingestion.loaders import load_source_documents

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_load_source_documents_finds_sample_files():
    documents = load_source_documents(DATA_DIR)
    assert len(documents) == 4
    sources = {doc.metadata["source"] for doc in documents}
    assert "solara_dynamics_10k_2025.txt" in sources
    assert "northbridge_robotics_10k_2025.txt" in sources


def test_chunk_documents_assigns_unique_ids_and_keeps_source():
    documents = load_source_documents(DATA_DIR)
    chunks = chunk_documents(documents, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > len(documents)
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    for chunk in chunks:
        assert chunk.metadata["source"]
        assert chunk.page_content.strip()
