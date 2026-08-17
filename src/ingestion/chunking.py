"""Splits source documents into retrieval-sized chunks, tagging each with a deterministic,
content-addressed chunk_id (same document_id + same chunk text -> same id, so re-ingesting
unchanged content upserts instead of duplicating) plus a best-effort section label.
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings
from src.ingestion.metadata import detect_section


def _chunk_id(document_id: str, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}::{text}".encode()).hexdigest()
    return digest[:16]


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    settings = get_settings()
    chunk_size = settings.chunk_size if chunk_size is None else chunk_size
    chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        document_id = chunk.metadata.get("document_id", chunk.metadata.get("source", "unknown"))
        chunk.metadata["chunk_id"] = _chunk_id(document_id, chunk.page_content)
        section = detect_section(chunk.page_content)
        if section:
            chunk.metadata["section"] = section

    return chunks
