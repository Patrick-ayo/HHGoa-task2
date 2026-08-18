# HHG Goa 2026 — Task 2: Voice-Enabled RAG Pipeline

> **Hacker House Goa 2026 | Task 2 Submission**  
> Team: [your team name]  
> Deadline: August 22 2026, 11:59 PM  
> Hashtag: **#RAGInGoa**

---

## Overview

A voice-enabled Retrieval-Augmented Generation (RAG) system built on the [MSMARCO-XI](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) dataset.

```
Voice Input
    │
    ▼
STT (Sarvam saarika:v2)
    │  transcript text
    ▼
Guardrails (off-topic / unsafe / empty)
    │  sanitised query
    ▼
Multi-Strategy Chunker → ChromaDB
(fixed | sentence | semantic | metadata-aware)
    │  top-k chunks (hybrid: vector + keyword)
    ▼
LLM Answer Generation (grounded prompt)
    │  raw answer
    ▼
Groundedness Check
    │  verified answer
    ▼
Structured Response (Pydantic) + Latency Stats
```

### What's reused from the parent Odysseus project

| Module | Source | Role |
|--------|--------|------|
| `shared/rag_vector.py` | `src/rag_vector.py` | ChromaDB + hybrid search |
| `shared/embedding_lanes.py` | `src/embedding_lanes.py` | Multi-lane embedding support |
| `shared/embeddings.py` | `src/embeddings.py` | HTTP + fastembed ONNX clients |
| `shared/chroma_client.py` | `src/chroma_client.py` | ChromaDB singleton |
| `pipeline/stt.py` | `services/stt/stt_service.py` | STT + added Sarvam provider |

---

## Requirements

- Python 3.10+
- [Docker](https://www.docker.com/) (for ChromaDB)
- Sarvam API key — [get one here](https://dashboard.sarvam.ai)
- An LLM endpoint: local [Ollama](https://ollama.com/) or cloud OpenAI-compatible

---

## Quick Start

### 1. Install dependencies

```bash
cd hhg-task-2
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — set SARVAM_API_KEY and HHG_LLM_URL at minimum
```

### 3. Start ChromaDB

```bash
docker run -d -p 8100:8000 --name chromadb chromadb/chroma
```

### 4. Ingest MSMARCO-XI

```bash
# Quick test (1k passages, ~2 min)
python scripts/ingest_dataset.py --limit 1000

# Full run (10k passages, ~10 min)
python scripts/ingest_dataset.py --limit 10000 --strategies metadata,sentence,semantic
```

### 5. Start the API server

```bash
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

### 6. Test it

**Text query:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the speed of light?", "k": 5}'
```

**Voice query (audio file):**
```bash
curl -X POST http://localhost:8000/ask/voice \
  -F "file=@your_audio.webm"
```

**Transcribe only:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@your_audio.webm"
```

---

## Chunking Strategies

Four strategies are applied at index time:

| Strategy | Description | Best for |
|----------|-------------|----------|
| **metadata** | One passage = one chunk (MSMARCO-native) | Precise passage retrieval |
| **sentence** | Groups of 5 sentences, NLTK-based | Context-rich answers |
| **semantic** | Cosine-similarity-based merging of adjacent sentences | Topic-coherent chunks |
| **fixed** | 512-word windows with 64-word overlap | Full coverage |

---

## Guardrails

| Guardrail | Type | Trigger |
|-----------|------|---------|
| Empty/trivial | Input | Query < 2 words |
| Unsafe content | Input | Keyword + regex blocklist |
| Off-topic | Input | Cosine distance from MSMARCO topic centroid < threshold |
| Groundedness | Output | Answer-to-chunk overlap score below threshold |

---

## Latency

The target is **< 200ms** for retrieval + generation (STT excluded, as it is I/O-bound).

Run the benchmark:

```bash
# After starting the API and ingesting data
python scripts/benchmark.py --n 50 --output report.json
```

Expected P50/P70 targets (with local Ollama 7B, fastembed ONNX):

| Stage | P50 | P70 |
|-------|-----|-----|
| Guardrails | ~1ms | ~3ms |
| Retrieval | ~15ms | ~30ms |
| LLM | ~80ms | ~130ms |
| **Total (excl. STT)** | **~100ms** | **~165ms** |

---

## Latency Analytics

Visit `/latency/report` after running queries:

```bash
curl http://localhost:8000/latency/report
# or as JSON:
curl http://localhost:8000/latency/report?as_json=true
```

---

## Running Tests

```bash
cd hhg-task-2
pytest tests/ -v
```

Tests are fully mocked — no ChromaDB or LLM required.

---

## Project Structure

```
hhg-task-2/
├── pipeline/
│   ├── stt.py          # STT: Sarvam, local Whisper, custom endpoint
│   ├── chunker.py      # 4 chunking strategies
│   ├── ingest.py       # MSMARCO-XI dataset loader
│   ├── retriever.py    # VectorRAG wrapper
│   ├── harness.py      # Orchestration + structured I/O
│   ├── guardrails.py   # Input/output safety checks
│   └── answer.py       # LLM answer generation
├── shared/             # Copied from Odysseus (no modifications to parent)
│   ├── rag_vector.py
│   ├── embedding_lanes.py
│   ├── embeddings.py
│   └── chroma_client.py
├── analytics/
│   └── latency.py      # P50/P70/P100 tracker
├── api/
│   └── app.py          # FastAPI app
├── scripts/
│   ├── ingest_dataset.py
│   └── benchmark.py
├── tests/
│   ├── test_chunker.py
│   ├── test_guardrails.py
│   └── test_pipeline.py
├── .env.example
├── requirements.txt
└── README.md           ← you are here
```

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/transcribe` | Audio file → transcript text |
| `POST` | `/ask` | Text query → RAG answer |
| `POST` | `/ask/voice` | Audio file → RAG answer (full pipeline) |
| `GET` | `/health` | Service health + RAG stats |
| `GET` | `/latency/report` | P50/P70/P100 latency report |

---

## Social Promotion

All team members must post videos on **Instagram, X, and LinkedIn** with **#RAGInGoa**.

---

*Built on top of the [Odysseus](https://github.com/odysseus/odysseus) project — existing components reused, nothing deleted or broken.*
