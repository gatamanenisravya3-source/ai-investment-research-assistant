#!/bin/sh
# HF Spaces (Docker SDK) exposes exactly one port, but this app is two processes
# (FastAPI + Streamlit) that normally run as separate Docker Compose services. Here
# they run in the same container: the API stays on localhost:8000 (never exposed
# publicly), and Streamlit — the only process HF actually proxies traffic to — talks
# to it over API_BASE_URL, same as it does in Docker Compose.
set -e

uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &

exec streamlit run src/ui/app.py \
    --server.port=7860 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
