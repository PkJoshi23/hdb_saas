FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

# Bakes the embedding model into the image at build time (not boot time), so a
# slow/unavailable Hugging Face download never blocks the container from
# starting.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY app ./app

# Hugging Face Spaces' Docker runtime expects the container to listen on 7860.
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
