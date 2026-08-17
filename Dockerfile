# Combined single-port image for Hugging Face Spaces (Docker SDK), which proxies to
# exactly one exposed port. Local development still uses the split
# infra/docker/Dockerfile.api + Dockerfile.ui services via docker-compose.yml — this
# file is unused by that path and only matters for the public Spaces deploy.
FROM python:3.12-slim

WORKDIR /app

COPY . .
RUN pip install --no-cache-dir -e .

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app \
    && chmod -R u+rwX /app
USER appuser

ENV API_BASE_URL=http://localhost:8000

EXPOSE 7860

CMD ["sh", "infra/huggingface/start.sh"]
