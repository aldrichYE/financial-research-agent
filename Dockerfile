FROM node:22-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 \
    FINANCIAL_RAG_INDEX_DIR=/app/demo/public_demo_kb \
    FINANCIAL_RAG_FRONTEND_DIST=/app/frontend/dist \
    FINANCIAL_RAG_SESSION_DB=/tmp/fra-state/sessions.sqlite \
    FINANCIAL_RAG_MEMORY_DB=/tmp/fra-state/memory.sqlite \
    FINANCIAL_RAG_FEEDBACK_DIR=/tmp/fra-state/feedback
COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt
COPY src/ src/
COPY scripts/ scripts/
COPY demo/public_demo_kb/ demo/public_demo_kb/
COPY --from=frontend /ui/dist/ frontend/dist/
# Keep snapshots root-owned. Readers need only the lease registry and local state.
RUN useradd --uid 10001 --create-home fra && \
    install -d -m 700 -o fra /tmp/fra-state /app/demo/public_demo_kb/.active_leases
USER fra
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).close()"]
CMD ["python", "scripts/service/run_api.py", "--host", "0.0.0.0", "--ops-db", "/tmp/fra-state/ops.sqlite"]
