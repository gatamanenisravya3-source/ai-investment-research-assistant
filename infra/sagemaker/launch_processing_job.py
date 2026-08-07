"""Shows how reembed_processing_job.py would be submitted as a SageMaker Processing Job.

Not executed as part of this build. Requires `pip install sagemaker boto3`, AWS
credentials, and the placeholders below filled in with a real role/bucket/image.
"""

from __future__ import annotations

from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor

ROLE_ARN = "arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_EXECUTION_ROLE>"
PROCESSING_IMAGE_URI = "<ECR_REPOSITORY_URI>/investment-research-reembed:latest"
INPUT_S3_URI = "s3://<BUCKET>/filings/"
MLFLOW_TRACKING_URI = "http://<MLFLOW_HOST>:5000"


def submit_job() -> None:
    processor = ScriptProcessor(
        role=ROLE_ARN,
        image_uri=PROCESSING_IMAGE_URI,
        command=["python3"],
        instance_type="ml.m5.xlarge",
        instance_count=1,
    )

    processor.run(
        code="infra/sagemaker/reembed_processing_job.py",
        inputs=[
            ProcessingInput(
                source=INPUT_S3_URI,
                destination="/opt/ml/processing/input",
            )
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination="s3://<BUCKET>/reembed-output/",
            )
        ],
        arguments=[
            "--input-dir",
            "/opt/ml/processing/input",
            "--mlflow-tracking-uri",
            MLFLOW_TRACKING_URI,
        ],
    )


if __name__ == "__main__":
    submit_job()
