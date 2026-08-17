from src.config import Settings, get_settings


def test_defaults_are_zero_cost():
    settings = Settings()
    assert settings.llm_mode == "auto"
    assert settings.has_openai_key is False
    assert settings.has_ollama is False
    assert settings.has_pinecone_key is False


def test_has_ollama_true_only_when_model_set():
    assert Settings(ollama_model="").has_ollama is False
    assert Settings(ollama_model="llama3").has_ollama is True


def test_has_openai_key_ignores_whitespace_only_value():
    assert Settings(openai_api_key="   ").has_openai_key is False
    assert Settings(openai_api_key="sk-real-key").has_openai_key is True


def test_retrieval_tuning_defaults():
    settings = Settings()
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120
    assert settings.top_k == 5
    assert settings.max_context_chunks == 8
    assert settings.max_retries == 1
    assert settings.rerank_enabled is True


def test_env_var_overrides(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("RERANK_ENABLED", "false")
    monkeypatch.setenv("LLM_MODE", "local")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.chunk_size == 500
        assert settings.top_k == 3
        assert settings.rerank_enabled is False
        assert settings.llm_mode == "local"
    finally:
        get_settings.cache_clear()


def test_postgres_dsn_format():
    settings = Settings(
        postgres_user="u",
        postgres_password="p",
        postgres_host="h",
        postgres_port=1234,
        postgres_db="d",
    )
    assert settings.postgres_dsn == "postgresql+psycopg://u:p@h:1234/d"
