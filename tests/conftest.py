import pytest

import src.llm.client as llm_client_module
from src.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _reset_singletons(monkeypatch):
    """Force mock mode and clear cached singletons so tests are deterministic
    regardless of what's in the shell environment or .env."""
    # Deleting an environment variable still lets BaseSettings load it from .env.
    # Isolate tests from local model credentials/settings, but preserve explicitly
    # supplied database connection variables for integration tests.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in ("OPENAI_API_KEY", "PINECONE_API_KEY", "OLLAMA_MODEL"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("LLM_MODE", "auto")
    get_settings.cache_clear()
    llm_client_module._client = None
    yield
    get_settings.cache_clear()
    llm_client_module._client = None
