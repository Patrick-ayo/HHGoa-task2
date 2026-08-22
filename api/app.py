"""
api/app.py
FastAPI application — voice-enabled RAG pipeline for HHG Goa 2026 Task 2.

Endpoints:
  POST /transcribe         — upload audio, get transcript
  POST /ask                — text query → RAG answer
  POST /ask/voice          — upload audio → RAG answer (full pipeline)
  GET  /health             — service health + RAG stats
  GET  /latency/report     — P50/P70/P100 latency report
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

# Ensure project root is on the path when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analytics.latency import LatencyTracker
from pipeline.harness import RAGAnswer, run_pipeline, run_text_pipeline
from pipeline.stt import get_provider_info
from pipeline.retriever import rag_stats

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Global latency tracker (in-process; reset on restart)
_tracker = LatencyTracker()

STT_MAX_BYTES = 25 * 1024 * 1024  # 25 MB


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("HHG RAG API starting up…")
    try:
        from shared.embeddings import get_embedding_client
        cli = get_embedding_client()
        logger.info("Pre-warmed embedding client: %s", type(cli).__name__)

        from pipeline.guardrails import _get_topic_centroid
        _get_topic_centroid()
        logger.info("Pre-computed topic centroid for guardrails.")

        from pipeline.retriever import retrieve_context_string
        retrieve_context_string("warmup", k=1)
        logger.info("Pre-warmed VectorRAG and ChromaDB search.")
    except Exception as e:
        logger.warning("Startup pre-warming exception: %s", e)
    yield
    logger.info("HHG RAG API shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="HHG Goa 2026 — Voice RAG API",
    description=(
        "Voice-enabled Retrieval-Augmented Generation pipeline built for "
        "Hacker House Goa 2026 Task 2. Dataset: MSMARCO-XI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class TextQuery(BaseModel):
    query: str
    k: int = 5


class TranscriptResponse(BaseModel):
    transcript: str
    provider: str
    stt_ms: Optional[float] = None


class TTSRequest(BaseModel):
    text: str


class TTSResponse(BaseModel):
    audio_base64: str
    mime_type: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check + service stats")
async def health():
    stats = rag_stats()
    stt_info = get_provider_info()
    return {
        "status": "ok",
        "rag": stats,
        "stt": stt_info,
        "queries_tracked": _tracker.n(),
    }


@app.post("/transcribe", response_model=TranscriptResponse, summary="Audio → text")
async def transcribe(file: UploadFile = File(...)):
    """Upload an audio file (webm/wav/mp3) and receive its transcript."""
    audio_bytes = await file.read()
    if len(audio_bytes) > STT_MAX_BYTES:
        raise HTTPException(413, "Audio file too large (max 25 MB)")
    if not audio_bytes:
        raise HTTPException(400, "Empty audio file")

    import time
    from pipeline.stt import transcribe as stt_transcribe
    t0 = time.perf_counter()
    text = stt_transcribe(audio_bytes)
    stt_ms = round((time.perf_counter() - t0) * 1000, 2)

    if not text:
        raise HTTPException(422, "Transcription returned empty result")

    info = get_provider_info()
    return TranscriptResponse(transcript=text, provider=info["provider"], stt_ms=stt_ms)


@app.post("/ask", response_model=RAGAnswer, summary="Text query → RAG answer")
async def ask_text(body: TextQuery):
    """Submit a text question and receive a grounded answer from MSMARCO-XI."""
    result = run_text_pipeline(body.query, k=body.k)
    _tracker.record(result.latency)
    return result


@app.post("/ask/voice", response_model=RAGAnswer, summary="Audio → RAG answer (full pipeline)")
async def ask_voice(
    file: UploadFile = File(...),
    k: int = Query(default=5, ge=1, le=20),
):
    """
    Full voice pipeline: upload audio → STT → retrieve → generate → guardrails → answer.
    """
    audio_bytes = await file.read()
    if len(audio_bytes) > STT_MAX_BYTES:
        raise HTTPException(413, "Audio file too large (max 25 MB)")
    if not audio_bytes:
        raise HTTPException(400, "Empty audio file")

    result = run_pipeline(audio_bytes, k=k, synthesize_tts=False)
    _tracker.record(result.latency)
    return result


@app.post("/tts", response_model=TTSResponse, summary="Text → speech audio base64")
async def text_to_speech(body: TTSRequest):
    """Synthesize text into audio using Sarvam AI TTS."""
    from pipeline.tts import synthesize_speech
    b64, mime = synthesize_speech(body.text)
    if not b64:
        raise HTTPException(500, "Failed to synthesize speech")
    return TTSResponse(audio_base64=b64, mime_type=mime)


@app.get("/latency/report", summary="P50/P70/P100 latency report")
async def latency_report(as_json: bool = Query(default=False)):
    """Return aggregate latency statistics for all queries since startup."""
    if _tracker.n() == 0:
        return {"message": "No queries tracked yet. Run /ask or /ask/voice first."}
    if as_json:
        return _tracker.to_dict()
    return {"report": _tracker.report()}


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "static", html=True), name="workspace-ui")
