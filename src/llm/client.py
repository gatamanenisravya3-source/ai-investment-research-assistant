"""LLM + embeddings access, with a deterministic mock mode.

When OPENAI_API_KEY is unset, LLMClient and MockEmbeddings take over so the whole
ingestion -> retrieval -> agent -> API -> UI -> eval pipeline runs end-to-end without
any external account. Setting OPENAI_API_KEY in .env switches to real GPT-4 calls and
real OpenAI embeddings with no other code changes required.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings

EMBEDDING_DIM = 512

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SOURCE_TAG_RE = re.compile(r"\[Source:\s*([^\]]+)\]\s*(.*?)(?=\[Source:|\Z)", re.DOTALL)


def _hashing_trick_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic bag-of-words style embedding via the hashing trick.

    Not a semantic embedding, but documents/queries sharing more distinct words end up
    closer under cosine similarity, which is enough to exercise retrieval end-to-end
    without any external embedding API. Unigrams alone let generic financial vocabulary
    ("gross margin", "fiscal year") dominate over distinguishing entity names, so bigrams
    are hashed in too — phrases like "solara dynamics" then carry more discriminating
    weight than either word alone.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]

    vec = [0.0] * dim
    for gram in grams:
        digest = hashlib.sha256(gram.encode()).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class MockEmbeddings(Embeddings):
    """Drop-in replacement for OpenAIEmbeddings — same interface, no API calls."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hashing_trick_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hashing_trick_embed(text)


def mock_synthesize(prompt: str) -> str:
    """Deterministic stand-in for GPT-4 synthesis.

    Expects the prompt to contain retrieved context tagged as `[Source: <name>] <excerpt>`
    (see src/agents/research.py) and builds a source-cited bullet summary from exactly
    that text, so the "source-backed" guarantee holds even without a real LLM.
    """
    matches = _SOURCE_TAG_RE.findall(prompt)
    if not matches:
        return (
            "No supporting sources were retrieved for this question. "
            "(Deterministic mock response — set OPENAI_API_KEY in .env for a real "
            "GPT-4-generated analysis.)"
        )
    bullets = []
    for source, excerpt in matches:
        snippet = " ".join(excerpt.strip().split())[:220]
        if snippet:
            bullets.append(f'- According to **{source.strip()}**: "{snippet}"')
    body = (
        "\n".join(bullets) if bullets else "No excerpts were extracted from the retrieved sources."
    )
    return (
        "Based on the retrieved sources:\n"
        f"{body}\n\n"
        "(Deterministic mock synthesis — set OPENAI_API_KEY in .env to get a real "
        "GPT-4-generated analysis instead.)"
    )


class LLMClient:
    """Single access point for chat + embeddings, real or mock depending on config."""

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self.mode = "openai" if self._settings.has_openai_key else "mock"

        if self.mode == "openai":
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            self._chat_model = ChatOpenAI(
                model=self._settings.openai_chat_model,
                api_key=self._settings.openai_api_key,
                temperature=0,
            )
            self._embeddings: Embeddings = OpenAIEmbeddings(
                model=self._settings.openai_embedding_model,
                api_key=self._settings.openai_api_key,
            )
        else:
            self._chat_model = None
            self._embeddings = MockEmbeddings()

    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    def chat(self, system: str, user: str) -> str:
        """Free-form chat completion. Used for the analysis/synthesis step."""
        if self.mode == "openai":
            from langchain_core.messages import HumanMessage, SystemMessage

            response = self._chat_model.invoke(
                [SystemMessage(content=system), HumanMessage(content=user)]
            )
            return response.content
        return mock_synthesize(user)


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
