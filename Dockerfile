FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user:user backend ./backend
COPY --chown=user:user scripts/fetch_artifacts.py ./scripts/fetch_artifacts.py
RUN mkdir -p ./data && chown -R user:user /app

USER user
EXPOSE 7860

CMD ["sh", "-c", "python scripts/fetch_artifacts.py && uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
