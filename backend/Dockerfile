FROM python:3.11-slim

WORKDIR /app

# libgomp1 (GNU OpenMP runtime) isn't in the slim base image, but lightgbm's
# compiled extension links against it at import time - without it,
# `import lightgbm` fails with "OSError: libgomp.so.1: cannot open shared
# object file", which only surfaces the first time the price model actually
# loads (predictor.warm_up() / predictor.load() in app/ml/predictor.py).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

# Bakes the embedding model into the image at build time (not boot time), so a
# slow/unavailable Hugging Face download never blocks the container from
# starting.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY app ./app

# Hugging Face Spaces' Docker runtime expects the container to listen on 7860;
# Cloud Run instead injects its own PORT env var (8080) at startup and expects
# the container to honor it. The shell-form CMD below reads $PORT if the
# platform sets one, and falls back to 7860 (Hugging Face's default) if not -
# so the same image runs unmodified on either platform.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
