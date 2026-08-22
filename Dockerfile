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

# Copy pre-ingested database into a dedicated seed location inside the image
# (Ensures persistent volume mounts over data/chroma can be seeded on first mount)
RUN mkdir -p /app/data_seed && cp -r /app/data/chroma /app/data_seed/chroma

# Expose port (Render overrides $PORT at runtime)
EXPOSE 8000

# Start production FastAPI server (no --reload)
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
