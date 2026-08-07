from pydantic import BaseModel


class ResearchRequest(BaseModel):
    question: str


class Citation(BaseModel):
    source: str
    excerpt: str


class ResearchResponse(BaseModel):
    answer: str
    sub_queries: list[str]
    citations: list[Citation]
    grounded: bool


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    pgvector_ids: int
    pinecone_ids: int
    pinecone_enabled: bool


class HealthResponse(BaseModel):
    status: str
    pgvector: bool
    pinecone_configured: bool
    llm_mode: str
