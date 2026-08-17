"""Structured JSON logging, shared by ingestion and the API request lifecycle.

Every log line is a single JSON object on stdout — easy to grep/pipe into a log
aggregator. Callers pass only whitelisted, already-safe fields via `log_event`; nothing
in this module ever serializes settings/env objects wholesale, so secrets can't leak in
by accident.
"""

from __future__ import annotations

import json
import logging
import sys

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload.update(fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


def log_event(logger: logging.Logger, event: str, **fields) -> None:
    """Log a structured lifecycle event, e.g.
    log_event(logger, "retrieval_completed", request_id=rid, latency_ms=42, chunk_count=5).
    """
    logger.info(event, extra={"fields": fields})
