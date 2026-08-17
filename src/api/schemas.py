from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Citation(BaseModel):
    source: str
    excerpt: str
    document_type: str | None = None
    company: str | None = None
    fiscal_year: int | None = None
    quarter: str | None = None
    section: str | None = None


class RetrievalTrace(BaseModel):
    pgvector_count: int = 0
    pinecone_count: int = 0
    bm25_count: int = 0
    fused_count: int = 0
    filtered_count: int = 0
    reranked_count: int = 0
    final_count: int = 0
    metadata_filter: dict | None = None


class CritiqueTrace(BaseModel):
    grounded: bool = False
    citation_valid: bool = False
    has_sources: bool = False
    answer_addresses_question: bool = False
    is_empty_or_malformed: bool = True
    reason: str = "No critique result recorded."
    retry_required: bool = False


class ResearchTrace(BaseModel):
    """Backs the UI's "Why this answer?" and "Research Trace" panels — every field here is
    real data captured during this specific request, not illustrative/sample data."""

    request_id: str
    sub_queries: list[str]
    retrieval: RetrievalTrace
    context_chunks: list[Citation]
    critique: CritiqueTrace
    retry_count: int
    timings_ms: dict[str, float]
    llm_mode: str


class ResearchResponse(BaseModel):
    answer: str
    sub_queries: list[str]
    citations: list[Citation]
    grounded: bool
    trace: ResearchTrace


class IngestResponse(BaseModel):
    documents: int
    documents_skipped: int
    chunks: int
    chunks_embedded: int
    duplicates_skipped: int
    pgvector_ids: int
    pinecone_ids: int
    pinecone_enabled: bool
    processing_time_seconds: float


class LivenessResponse(BaseModel):
    """GET /health — is the process alive at all. No dependency checks by design (that's
    what /ready is for) so this stays fast and never false-negatives on a slow dependency."""

    status: str


class ReadinessResponse(BaseModel):
    """GET /ready — are this app's actual dependencies available to serve traffic."""

    status: str
    postgres: bool
    pinecone_configured: bool
    llm_mode: str
    mlflow_available: bool
