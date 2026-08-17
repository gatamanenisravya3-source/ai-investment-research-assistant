import uuid

import psycopg
import requests
from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from src.agents.graph import run_research
from src.api.schemas import (
    Citation,
    CritiqueTrace,
    IngestResponse,
    LivenessResponse,
    ReadinessResponse,
    ResearchRequest,
    ResearchResponse,
    ResearchTrace,
    RetrievalTrace,
)
from src.config import get_settings
from src.ingestion.ingest import run_ingestion
from src.llm.client import LLMProviderError, get_llm_client
from src.observability.logging import get_logger, log_event
from src.retrieval.pgvector_store import check_postgres_reachable
from src.retrieval.pinecone_store import pinecone_enabled

router = APIRouter()
logger = get_logger(__name__)


def _mlflow_reachable(timeout_seconds: float = 1.5) -> bool:
    settings = get_settings()
    try:
        response = requests.get(f"{settings.mlflow_tracking_uri}/health", timeout=timeout_seconds)
        return response.status_code == 200
    except requests.RequestException:
        return False


@router.get("/health", response_model=LivenessResponse)
def health() -> LivenessResponse:
    """Liveness only — is the process up and responding. No dependency checks, so this
    can't false-negative just because Postgres is briefly slow; see /ready for that."""
    return LivenessResponse(status="alive")


@router.get("/ready", response_model=ReadinessResponse)
def ready() -> ReadinessResponse:
    """Readiness — are this app's actual dependencies available to serve traffic."""
    postgres_ok = check_postgres_reachable()
    response = ReadinessResponse(
        status="ready" if postgres_ok else "not_ready",
        postgres=postgres_ok,
        pinecone_configured=pinecone_enabled(),
        llm_mode=get_llm_client().mode,
        mlflow_available=_mlflow_reachable(),
    )
    if not postgres_ok:
        raise HTTPException(status_code=503, detail=response.model_dump())
    return response


def _build_citations(retrieved: list[dict]) -> list[Citation]:
    seen: set[str] = set()
    citations: list[Citation] = []
    for item in retrieved:
        if item["source"] in seen:
            continue
        seen.add(item["source"])
        citations.append(
            Citation(
                source=item["source"],
                excerpt=item["excerpt"],
                document_type=item.get("document_type"),
                company=item.get("company"),
                fiscal_year=item.get("fiscal_year"),
                quarter=item.get("quarter"),
                section=item.get("section"),
            )
        )
    return citations


@router.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    request_id = uuid.uuid4().hex[:12]
    log_event(
        logger, "request_received", request_id=request_id, question_length=len(request.question)
    )

    try:
        result = run_research(request.question, request_id=request_id)
    except LLMProviderError as exc:
        logger.exception("llm_provider_error", extra={"fields": {"request_id": request_id}})
        raise HTTPException(
            status_code=502, detail="The configured LLM provider is unavailable. Please try again."
        ) from exc
    except (psycopg.OperationalError, SQLAlchemyError) as exc:
        logger.exception(
            "retrieval_service_unavailable", extra={"fields": {"request_id": request_id}}
        )
        raise HTTPException(
            status_code=503, detail="The retrieval service is temporarily unavailable."
        ) from exc

    citations = _build_citations(result.get("retrieved", []))
    trace = ResearchTrace(
        request_id=result.get("request_id", request_id),
        sub_queries=result.get("sub_queries", []),
        retrieval=RetrievalTrace(**result.get("retrieval_trace", {})),
        context_chunks=citations,
        critique=CritiqueTrace(**result.get("critique_result", {})),
        retry_count=result.get("retry_count", 0),
        timings_ms=result.get("timings_ms", {}),
        llm_mode=get_llm_client().mode,
    )

    log_event(
        logger,
        "request_completed",
        request_id=request_id,
        grounded=result.get("grounded", False),
        retry_count=result.get("retry_count", 0),
        total_latency_ms=sum(result.get("timings_ms", {}).values()),
    )

    return ResearchResponse(
        answer=result.get("draft_answer", ""),
        sub_queries=result.get("sub_queries", []),
        citations=citations,
        grounded=result.get("grounded", False),
        trace=trace,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(data_dir: str = "data/sample") -> IngestResponse:
    try:
        result = run_ingestion(data_dir)
    except (psycopg.OperationalError, SQLAlchemyError) as exc:
        logger.exception("ingestion_failed_db_unavailable")
        raise HTTPException(
            status_code=503, detail="The retrieval service is temporarily unavailable."
        ) from exc
    return IngestResponse(**result)
