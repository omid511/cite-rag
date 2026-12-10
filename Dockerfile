FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CITERAG_DB_PATH=/app/data/cite_rag.db \
    CITERAG_CORPUS_DIR=/app/data/corpus \
    CITERAG_EVAL_RESULTS_PATH=/app/eval/results.json

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/corpus ./data/corpus
COPY eval ./eval

RUN uv pip install --system --no-cache .

EXPOSE 8000

CMD ["uvicorn", "cite_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
