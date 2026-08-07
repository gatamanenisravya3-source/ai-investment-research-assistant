import pytest

import src.llm.client as llm_client_module
from src.config import get_settings


@pytest.fixture(autouse=True)
def _reset_singletons(monkeypatch):
    """Force mock mode and clear cached singletons so tests are deterministic
    regardless of what's in the shell environment or .env."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    get_settings.cache_clear()
    llm_client_module._client = None
    yield
    get_settings.cache_clear()
    llm_client_module._client = None
