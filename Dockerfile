# DocChat (Streamlit) and the `python -m rag` CLI. Ollama runs in its own container (docker-compose.yml).
FROM python:3.15-slim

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
COPY app.py .
COPY .streamlit .streamlit

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=30 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# Index new and changed documents (fast when nothing changed), then start the app. If indexing fails,
# the app still starts and its "Update index" button can retry.
CMD ["sh", "-c", "python -m rag ingest || echo 'Indexing failed; use Update index in the app.'; exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true"]
