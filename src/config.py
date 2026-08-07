"""Central settings. Every external integration is optional: missing keys degrade to
mock/local behavior instead of raising, so the whole stack runs with a blank .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "investment_research"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    pinecone_api_key: str = ""
    pinecone_index_name: str = "investment-research"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    mlflow_tracking_uri: str = "http://localhost:5000"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def has_pinecone_key(self) -> bool:
        return bool(self.pinecone_api_key.strip())

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
