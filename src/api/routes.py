from fastapi import APIRouter, HTTPException

from src.agents.graph import run_research
from src.api.schemas import (
    Citation,
    HealthResponse,
    IngestResponse,
    ResearchRequest,
    ResearchResponse,
)
from src.ingestion.ingest import run_ingestion
from src.llm.client import get_llm_client
from src.retrieval.pgvector_store import get_pgvector_store
from src.retrieval.pinecone_store import pinecone_enabled

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pgvector_ok = True
    try:
        get_pgvector_store()
    except Exception:
        pgvector_ok = False

    return HealthResponse(
        status="ok" if pgvector_ok else "degraded",
        pgvector=pgvector_ok,
        pinecone_configured=pinecone_enabled(),
        llm_mode=get_llm_client().mode,
    )


@router.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    result = run_research(request.question)

    seen: set[str] = set()
    citations: list[Citation] = []
    for item in result.get("retrieved", []):
        if item["source"] in seen:
            continue
        seen.add(item["source"])
        citations.append(Citation(source=item["source"], excerpt=item["excerpt"]))

    return ResearchResponse(
        answer=result.get("draft_answer", ""),
        sub_queries=result.get("sub_queries", []),
        citations=citations,
        grounded=result.get("grounded", False),
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(data_dir: str = "data/sample") -> IngestResponse:
    result = run_ingestion(data_dir)
    return IngestResponse(**result)
