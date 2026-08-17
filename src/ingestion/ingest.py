"""CLI: embed sample documents and upsert into PGVector (and Pinecone, if configured).

Idempotent: a local JSON manifest tracks previously-ingested chunk IDs, so re-running this
against unchanged documents skips re-embedding them (reported as "duplicates skipped")
rather than creating duplicate vectors. The vector stores themselves also upsert by
chunk_id (see pgvector_store.py/pinecone_store.py), so this is belt-and-suspenders safe
even if the manifest file is ever lost or deleted.

Usage:
    python -m src.ingestion.ingest [--data-dir data/sample]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from langchain_core.documents import Document

from src.config import get_settings
from src.ingestion.chunking import chunk_documents
from src.ingestion.loaders import load_source_documents
from src.observability.logging import get_logger, log_event
from src.retrieval import bm25_store, pgvector_store, pinecone_store

logger = get_logger(__name__)


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def _validate_documents(documents: list[Document]) -> tuple[list[Document], int]:
    """Drops documents with no real content. Real check, not a formality — an empty file
    would otherwise silently produce zero usable chunks further down the pipeline."""
    valid: list[Document] = []
    skipped = 0
    for doc in documents:
        if not doc.page_content.strip():
            skipped += 1
            log_event(
                logger,
                "document_skipped",
                source=doc.metadata.get("source"),
                reason="empty content",
            )
            continue
        valid.append(doc)
    return valid, skipped


def run_ingestion(data_dir: str = "data/sample") -> dict:
    start = time.perf_counter()
    settings = get_settings()
    manifest_path = Path(settings.ingestion_manifest_path)
    manifest = _load_manifest(manifest_path)

    log_event(logger, "ingestion_started", data_dir=str(data_dir))

    raw_documents = load_source_documents(data_dir)
    documents, documents_skipped = _validate_documents(raw_documents)
    chunks = chunk_documents(documents)

    new_chunks = [c for c in chunks if c.metadata["chunk_id"] not in manifest]
    duplicates_skipped = len(chunks) - len(new_chunks)

    pgvector_ids = pgvector_store.add_documents(new_chunks)
    pinecone_ids = pinecone_store.add_documents(new_chunks)

    for chunk in new_chunks:
        manifest[chunk.metadata["chunk_id"]] = {
            "source": chunk.metadata.get("source"),
            "document_id": chunk.metadata.get("document_id"),
        }
    _save_manifest(manifest_path, manifest)
    bm25_store.invalidate_cache()

    elapsed = time.perf_counter() - start

    stats = {
        "documents": len(documents),
        "documents_skipped": documents_skipped,
        "chunks": len(chunks),
        "chunks_embedded": len(new_chunks),
        "duplicates_skipped": duplicates_skipped,
        "pgvector_ids": len(pgvector_ids),
        "pinecone_ids": len(pinecone_ids),
        "pinecone_enabled": pinecone_store.pinecone_enabled(),
        "processing_time_seconds": round(elapsed, 3),
    }
    log_event(logger, "ingestion_completed", **stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest sample documents into the vector store(s)."
    )
    parser.add_argument("--data-dir", default="data/sample")
    args = parser.parse_args()

    result = run_ingestion(args.data_dir)
    print(f"Documents loaded: {result['documents']} (skipped: {result['documents_skipped']})")
    print(f"Chunks created: {result['chunks']}")
    print(f"Embeddings generated: {result['chunks_embedded']}")
    print(f"Duplicates skipped: {result['duplicates_skipped']}")
    print(f"Processing time: {result['processing_time_seconds']}s")
    print(f"  PGVector: {result['pgvector_ids']} vectors upserted")
    if result["pinecone_enabled"]:
        print(f"  Pinecone: {result['pinecone_ids']} vectors upserted")
    else:
        print("  Pinecone: skipped (no PINECONE_API_KEY set)")


if __name__ == "__main__":
    main()
