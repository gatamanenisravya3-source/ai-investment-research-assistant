"""Load raw source documents (sample filings/transcripts) as LangChain Documents.

Uses LlamaIndex's SimpleDirectoryReader for file discovery/parsing, then converts to
langchain_core.documents.Document so the rest of the pipeline (chunking, vector stores)
only has to deal with one document type. Each document is tagged with a deterministic
content-hash document_id (same source + same content -> same id, enabling idempotent
re-ingestion) plus company/document_type/fiscal_year/quarter parsed from the filename.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from llama_index.core import SimpleDirectoryReader

from src.ingestion.metadata import parse_filename_metadata


def _document_id(source: str, text: str) -> str:
    digest = hashlib.sha256(f"{source}::{text}".encode()).hexdigest()
    return digest[:16]


def load_source_documents(data_dir: str | Path) -> list[Document]:
    data_dir = Path(data_dir)
    reader = SimpleDirectoryReader(input_dir=str(data_dir), required_exts=[".txt"], recursive=False)
    llama_docs = reader.load_data()

    documents: list[Document] = []
    for doc in llama_docs:
        file_path = doc.metadata.get("file_path") or doc.metadata.get("file_name", "unknown.txt")
        source = Path(file_path).name
        metadata = {
            "source": source,
            "document_id": _document_id(source, doc.text),
            **parse_filename_metadata(source),
        }
        documents.append(Document(page_content=doc.text, metadata=metadata))
    return documents
