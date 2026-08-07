# EKS deployment manifests (not applied)

These manifests describe how the API and UI containers would run on Amazon EKS. They
are **not applied** as part of this build — no AWS resources are created — but are kept
here as deploy-ready scaffolding.

To actually use them, you would need to, in order:

1. Push `investment-research-api` and `investment-research-ui` images (built from
   `infra/docker/Dockerfile.api` / `Dockerfile.ui`) to an ECR repository, and update the
   `image:` fields in `deployment.yaml` to point at that repository.
2. Create an EKS cluster (e.g. via `eksctl create cluster`) and point `kubectl` at it.
3. Create the `investment-research-secrets` Secret referenced by `deployment.yaml`:
   `kubectl create secret generic investment-research-secrets --from-literal=OPENAI_API_KEY=... --from-literal=PINECONE_API_KEY=...`
4. Provide Postgres+pgvector and MLflow as reachable services (e.g. Amazon RDS for
   Postgres with the pgvector extension, and MLflow on a small separate deployment or
   EC2 instance) and update the `POSTGRES_HOST` / `MLFLOW_TRACKING_URI` env vars
   accordingly — the local docker-compose Postgres/MLflow containers are dev-only.
5. Install the AWS Load Balancer Controller in the cluster (required for the
   `ingress.yaml` ALB annotations to provision anything).
6. `kubectl apply -f infra/k8s/`

None of this is required to run the project locally via `docker compose up`.
