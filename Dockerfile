# DocChat and the `python -m rag` CLI. Ollama runs in its own container (docker-compose.yml).
FROM python:3.12-slim

# RAG_DB_DIR: the container keeps its own index next to the host's, so a Chroma index written by
# another Chroma version is never reused.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OLLAMA_HOST=http://ollama:11434 \
    RAG_DB_DIR=/app/data/chroma-docker

WORKDIR /app
# Exact versions (requirements-lock.txt), so a rebuild gets the same packages CI tested.
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt
COPY rag rag

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=30 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/health')"

# Index new and changed documents (fast when nothing changed), then start the app. If indexing fails,
# the app still starts and can try again (Settings, Read all documents again).
CMD ["sh", "-c", "python -m rag ingest || echo 'Indexing failed; try Settings, Read all documents again in the app.'; exec python -m rag serve --host 0.0.0.0 --port 8501 --no-browser"]
