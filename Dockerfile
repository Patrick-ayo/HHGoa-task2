# Multi-stage / optimized Dockerfile for HHG Goa 2026 Task 2 — Voice RAG API
FROM python:3.10-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# Install system build tools and audio libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK tokenizers during container build
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

# Copy application source code and pre-ingested vector database (44,650 chunks)
COPY . .

# Re-combine and unpack pre-ingested vector database (44,650 chunks) during container build
RUN mkdir -p /app/data /app/data_seed \
    && cat /app/data_seed/data_chroma_seed.tar.gz.part* > /tmp/seed.tar.gz \
    && tar -xzf /tmp/seed.tar.gz -C /app/data/ \
    && tar -xzf /tmp/seed.tar.gz -C /app/data_seed/ \
    && rm -f /tmp/seed.tar.gz

# Expose port (Render overrides $PORT at runtime)
EXPOSE 8000

# Start production FastAPI server (no --reload)
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
