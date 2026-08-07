"""Load raw source documents (sample filings/transcripts) as LangChain Documents.

Uses LlamaIndex's SimpleDirectoryReader for file discovery/parsing, then converts to
langchain_core.documents.Document so the rest of the pipeline (chunking, vector stores)
only has to deal with one document type.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from llama_index.core import SimpleDirectoryReader


def load_source_documents(data_dir: str | Path) -> list[Document]:
    data_dir = Path(data_dir)
    reader = SimpleDirectoryReader(input_dir=str(data_dir), required_exts=[".txt"], recursive=False)
    llama_docs = reader.load_data()

    documents: list[Document] = []
    for doc in llama_docs:
        file_path = doc.metadata.get("file_path") or doc.metadata.get("file_name", "unknown.txt")
        source = Path(file_path).name
        documents.append(Document(page_content=doc.text, metadata={"source": source}))
    return documents
