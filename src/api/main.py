from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.observability.logging import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="AI Investment Research Assistant",
    version="0.1.0",
    description="Source-backed financial research across SEC filings, earnings call "
    "transcripts, and financial reports via a multi-agent RAG pipeline.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak a raw Python traceback to a client. The real exception is logged
    server-side (with the request path, not any request body — bodies may contain user
    input we don't want duplicated into logs) and the client gets a generic, safe message.
    """
    logger.exception("unhandled_exception", extra={"fields": {"path": str(request.url.path)}})
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )


app.include_router(router)
