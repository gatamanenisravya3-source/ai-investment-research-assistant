"""Entry point for a SageMaker Processing Job that re-ingests a larger document corpus.

Not run as part of this build. Intended to be packaged into a processing container and
submitted via launch_processing_job.py once real filings live in S3 at scale.

SageMaker Processing Jobs conventionally mount job input under /opt/ml/processing/input
and expect output under /opt/ml/processing/output; both are configurable in the
ProcessingInput/ProcessingOutput specs in launch_processing_job.py.
"""

from __future__ import annotations

import argparse
import time

from src.ingestion.chunking import chunk_documents
from src.ingestion.loaders import load_source_documents
from src.retrieval import pgvector_store, pinecone_store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/opt/ml/processing/input")
    parser.add_argument("--mlflow-tracking-uri", default=None)
    args = parser.parse_args()

    start = time.time()
    documents = load_source_documents(args.input_dir)
    chunks = chunk_documents(documents)

    pgvector_ids = pgvector_store.add_documents(chunks)
    pinecone_ids = pinecone_store.add_documents(chunks)
    elapsed = time.time() - start

    print(
        f"Re-ingested {len(documents)} documents -> {len(chunks)} chunks "
        f"({len(pgvector_ids)} PGVector, {len(pinecone_ids)} Pinecone) in {elapsed:.1f}s"
    )

    if args.mlflow_tracking_uri:
        _log_to_mlflow(args.mlflow_tracking_uri, documents, chunks, elapsed)


def _log_to_mlflow(tracking_uri: str, documents: list, chunks: list, elapsed: float) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("investment-research-assistant-eval")
    with mlflow.start_run(run_name="sagemaker-reembed"):
        mlflow.log_metric("documents_ingested", len(documents))
        mlflow.log_metric("chunks_ingested", len(chunks))
        mlflow.log_metric("elapsed_seconds", elapsed)


if __name__ == "__main__":
    main()
