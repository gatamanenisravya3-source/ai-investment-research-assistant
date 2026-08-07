# SageMaker batch re-ingestion (not deployed)

`reembed_processing_job.py` is the entry-point script a SageMaker **Processing Job**
would run to re-ingest a larger corpus (e.g. thousands of filings pulled from S3 instead
of the handful of sample files in `data/sample/`) on a schedule, at a scale beyond what
running `python -m src.ingestion.ingest` on a laptop can handle.

`launch_processing_job.py` shows how that job would be submitted via the SageMaker
Python SDK. **Neither script is executed as part of this build** — no SageMaker resources
are created and no AWS credentials are required to use the rest of the project.

To actually use this:

1. Upload source documents to an S3 bucket (`s3://<bucket>/filings/`).
2. Build and push a processing image containing this repo (can reuse
   `infra/docker/Dockerfile.api` as a base and add `reembed_processing_job.py` as the
   entrypoint).
3. Fill in the bucket/role/image placeholders in `launch_processing_job.py` and run it
   from a machine with AWS credentials configured (`aws configure`).
4. The job logs ingestion counts and timing to MLflow via `MLFLOW_TRACKING_URI`, the same
   way `src/eval/ragas_eval.py` does, so runs show up in the same experiment.
