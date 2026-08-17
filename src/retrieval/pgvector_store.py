"""PGVector-backed vector store — always available, runs against the dockerized Postgres."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_postgres import PGVector

from src.config import get_settings
from src.llm.client import get_llm_client
from src.observability.logging import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "investment_research"

_store: PGVector | None = None


def get_pgvector_store() -> PGVector:
    global _store
    if _store is None:
        settings = get_settings()
        llm_client = get_llm_client()
        _store = PGVector(
            embeddings=llm_client.embeddings,
            collection_name=COLLECTION_NAME,
            connection=settings.postgres_dsn,
            use_jsonb=True,
        )
    return _store


def add_documents(chunks: list[Document]) -> list[str]:
    """Upserts by each chunk's own deterministic `chunk_id` metadata when present, so
    re-ingesting unchanged content overwrites the same row instead of duplicating it."""
    if not chunks:
        return []
    store = get_pgvector_store()
    ids = [chunk.metadata.get("chunk_id") for chunk in chunks]
    if all(ids):
        return store.add_documents(chunks, ids=ids)
    return store.add_documents(chunks)


def similarity_search(query: str, k: int = 5, filter: dict | None = None) -> list[Document]:
    store = get_pgvector_store()
    if filter:
        try:
            return store.similarity_search(query, k=k, filter=filter)
        except Exception as exc:
            logger.warning(
                "pgvector_filter_failed", extra={"fields": {"error": str(exc), "filter": filter}}
            )
    return store.similarity_search(query, k=k)


def get_all_documents() -> list[Document]:
    """Fetches every chunk currently stored, for BM25 index construction. Fine at this
    corpus's scale (tens of chunks); documented as a real limitation for larger corpora
    (see README) rather than pretending this is an incremental index.
    """
    store = get_pgvector_store()
    # A near-zero-similarity-threshold search over a large k is the simplest way to get
    # "everything" through the standard similarity_search API without depending on
    # langchain_postgres internals that vary across versions.
    return store.similarity_search("", k=10_000)


def check_postgres_reachable(timeout_seconds: float = 2.0) -> bool:
    """Real connectivity probe for /ready — opens and immediately closes a raw connection,
    unlike get_pgvector_store() which only constructs the LangChain wrapper object and may
    not actually touch the network."""
    import psycopg

    settings = get_settings()
    try:
        if settings.database_url:
            with psycopg.connect(
                settings.database_url, connect_timeout=int(timeout_seconds)
            ):
                return True
        with psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
            sslmode=settings.postgres_sslmode or None,
            connect_timeout=int(timeout_seconds),
        ):
            return True
    except Exception:
        return False
