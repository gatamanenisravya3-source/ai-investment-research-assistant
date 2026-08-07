"""CLI: embed sample documents and upsert into PGVector (and Pinecone, if configured).

Usage:
    python -m src.ingestion.ingest [--data-dir data/sample]
"""

from __future__ import annotations

import argparse

from src.ingestion.chunking import chunk_documents
from src.ingestion.loaders import load_source_documents
from src.retrieval import pgvector_store, pinecone_store


def run_ingestion(data_dir: str = "data/sample") -> dict:
    documents = load_source_documents(data_dir)
    chunks = chunk_documents(documents)

    pgvector_ids = pgvector_store.add_documents(chunks)
    pinecone_ids = pinecone_store.add_documents(chunks)

    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "pgvector_ids": len(pgvector_ids),
        "pinecone_ids": len(pinecone_ids),
        "pinecone_enabled": pinecone_store.pinecone_enabled(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest sample documents into the vector store(s)."
    )
    parser.add_argument("--data-dir", default="data/sample")
    args = parser.parse_args()

    result = run_ingestion(args.data_dir)
    print(f"Ingested {result['documents']} documents -> {result['chunks']} chunks")
    print(f"  PGVector: {result['pgvector_ids']} vectors upserted")
    if result["pinecone_enabled"]:
        print(f"  Pinecone: {result['pinecone_ids']} vectors upserted")
    else:
        print("  Pinecone: skipped (no PINECONE_API_KEY set)")


if __name__ == "__main__":
    main()
