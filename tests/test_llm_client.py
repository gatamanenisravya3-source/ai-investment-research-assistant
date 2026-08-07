from src.llm.client import LLMClient, mock_synthesize


def test_defaults_to_mock_mode_without_api_key():
    client = LLMClient()
    assert client.mode == "mock"


def test_mock_embeddings_are_deterministic():
    client = LLMClient()
    assert client.embeddings.embed_query("gross margin") == client.embeddings.embed_query(
        "gross margin"
    )


def test_mock_embeddings_share_dimension_across_calls():
    client = LLMClient()
    doc_vectors = client.embeddings.embed_documents(["revenue grew", "margin improved"])
    query_vector = client.embeddings.embed_query("revenue")
    assert len(doc_vectors[0]) == len(query_vector)


def test_mock_synthesize_cites_every_source_tag():
    prompt = (
        "Question: What happened?\n\nContext:\n"
        "[Source: doc_a.txt] Revenue grew 10%.\n\n"
        "[Source: doc_b.txt] Margin improved."
    )
    answer = mock_synthesize(prompt)
    assert "doc_a.txt" in answer
    assert "doc_b.txt" in answer


def test_mock_synthesize_handles_missing_context():
    answer = mock_synthesize("Question: anything?\n\nContext:\n")
    assert "No supporting sources" in answer
