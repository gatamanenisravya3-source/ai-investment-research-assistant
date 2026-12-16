"""Central settings. Every external integration is optional: missing keys degrade to
mock/local behavior instead of raising, so the whole stack runs with a blank .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM mode selection ---
    # "auto" (default): openai key present -> openai; else ollama configured -> local;
    # else -> mock. Set explicitly to force a mode regardless of what's configured.
    llm_mode: str = "auto"

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"

    # Optional local model runtime (Ollama). Inert unless OLLAMA_MODEL is set — no network
    # calls are made just by checking `has_ollama`.
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = ""
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_num_ctx: int = 4096
    ollama_num_predict: int = 512
    ollama_num_thread: int = 4
    ollama_timeout: float = 300

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "investment_research"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    # Set for managed Postgres (e.g. Neon, which requires TLS) — appended to the DSN and
    # passed to psycopg's connect_timeout probe. Left blank for local Docker Compose.
    postgres_sslmode: str = ""
    # A full connection string (e.g. Neon's "postgresql://user:pass@host/db?sslmode=require")
    # takes over entirely when set, so a managed-Postgres deploy needs one secret instead of
    # five. Discrete postgres_* fields above remain the default path for local Docker Compose.
    database_url: str = ""

    pinecone_api_key: str = ""
    pinecone_index_name: str = "investment-research"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    mlflow_tracking_uri: str = "http://localhost:5000"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    # --- Retrieval / chunking tuning ---
    # CHUNK_SIZE / CHUNK_OVERLAP: bigger chunks give the LLM more context per citation but
    # dilute embedding precision (a chunk about two topics embeds as a blurry average of
    # both); smaller chunks retrieve more precisely but need more of them to answer a
    # multi-part question. 800/120 is a reasonable default for dense financial-narrative text.
    chunk_size: int = 800
    chunk_overlap: int = 120
    # TOP_K: how many chunks each individual retrieval method (PGVector/Pinecone/BM25)
    # returns before fusion — set higher than what you actually want in the final answer so
    # RRF has enough candidates to rank across methods.
    top_k: int = 5
    # MAX_CONTEXT_CHUNKS: hard cap on how many fused/reranked chunks are ever sent to the
    # LLM, regardless of how many sub-queries were generated — bounds prompt size/cost.
    max_context_chunks: int = 8
    # MAX_RETRIES: how many times critique can send a draft back to research before the
    # pipeline gives up and returns its best (possibly ungrounded) answer. Keeps the retry
    # loop from running forever on a genuinely unanswerable question.
    max_retries: int = 1
    # Toggles the lightweight lexical rerank pass after RRF fusion (see retrieval docs for
    # why this is a heuristic re-score, not a trained cross-encoder model).
    rerank_enabled: bool = True

    ingestion_manifest_path: str = "data/.ingestion_manifest.json"

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def has_ollama(self) -> bool:
        return bool(self.ollama_model.strip())

    @property
    def has_pinecone_key(self) -> bool:
        return bool(self.pinecone_api_key.strip())

    @property
    def postgres_dsn(self) -> str:
        if self.database_url:
            # SQLAlchemy (used by langchain_postgres) needs the driver named explicitly;
            # a bare "postgresql://" (what Neon/most providers hand out) defaults to psycopg2,
            # which isn't installed here — this project uses psycopg3 throughout.
            url = self.database_url
            if url.startswith("postgresql://"):
                url = "postgresql+psycopg://" + url[len("postgresql://") :]
            elif url.startswith("postgres://"):
                url = "postgresql+psycopg://" + url[len("postgres://") :]
            return url
        dsn = (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
        if self.postgres_sslmode:
            dsn += f"?sslmode={self.postgres_sslmode}"
        return dsn


@lru_cache
def get_settings() -> Settings:
    return Settings()
