"""
pipeline/harness.py
Structured orchestration harness for the HHG voice RAG pipeline.

Implements:
  - Pydantic I/O models (QueryInput, RAGAnswer)
  - End-to-end pipeline: STT → Guardrails → Retrieve → Generate → Groundedness check
  - Per-stage latency tracking (passed to analytics)
  - Retry logic (delegated to answer.py)
  - Error recovery with structured failure responses

Entry point: run_pipeline(audio_bytes) or run_text_pipeline(query_text)
"""

import logging
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# I/O models
# ---------------------------------------------------------------------------

class QueryInput(BaseModel):
    query_text: str = Field(..., description="Transcribed or raw text question")
    k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class RAGAnswer(BaseModel):
    answer: str = Field(..., description="Generated answer or error/guardrail message")
    query: str = Field(..., description="The question that was answered")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Retrieved chunk metadata")
    grounded: bool = Field(default=True, description="Whether the answer passed groundedness check")
    guardrail_triggered: Optional[str] = Field(None, description="Name of the guardrail that fired, if any")
    latency: Dict[str, float] = Field(default_factory=dict, description="Per-stage latency in ms")
    error: Optional[str] = Field(None, description="Error message if pipeline failed")
    audio_base64: Optional[str] = Field(None, description="Base64 encoded TTS audio answer")
    audio_mime: Optional[str] = Field(None, description="MIME type of audio payload (e.g. audio/wav)")
    transcript: Optional[str] = Field(None, description="STT transcribed question text if from audio")


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def _timed(label: str, fn, latency: dict, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    latency[label] = round((time.perf_counter() - t0) * 1000, 2)
    return result


def run_text_pipeline(query_text: str, k: int = 5) -> RAGAnswer:
    """
    Run the full RAG pipeline for a text query.
    Stages: Guardrails → Retrieve → Generate → Groundedness

    Optimization: the query embedding is computed once and threaded through
    both the off-topic guardrail check and ChromaDB retrieval, eliminating
    two redundant ONNX forward passes per request.
    """
    latency: Dict[str, float] = {}

    # --- 1. Input guardrails (empty + unsafe — no embedding needed) ---
    from pipeline.guardrails import check_input, check_groundedness
    from pipeline.retriever import retrieve_context_string

    # Fast pre-checks: empty and unsafe do not need embeddings
    from pipeline.guardrails import _check_empty, _check_unsafe
    for fast_check in [_check_empty, _check_unsafe]:
        res = fast_check(query_text)
        if res is not None and not res.passed:
            latency["guardrails_ms"] = 0.0
            latency["total_ms"] = 0.0
            return RAGAnswer(
                answer=res.reason or "Query rejected by guardrails.",
                query=query_text,
                grounded=False,
                guardrail_triggered=res.check,
                latency=latency,
            )

    # --- 1b. Compute query vector ONCE — reused by off-topic check AND retrieval ---
    query_vector = None
    t_embed = time.perf_counter()
    try:
        from shared.embeddings import get_embedding_client
        client = get_embedding_client()
        query_vector = client.encode([query_text], normalize_embeddings=True)[0]
    except Exception as e:
        logger.warning(f"Query embedding failed (off-topic check and embedding reuse disabled): {e}")
    latency["embed_ms"] = round((time.perf_counter() - t_embed) * 1000, 2)

    # --- 1c. Off-topic guardrail with reused embedding ---
    from pipeline.guardrails import _check_offtopic
    t_guard = time.perf_counter()
    offtopic = _check_offtopic(query_text, pre_vec=query_vector)
    latency["guardrails_ms"] = round((time.perf_counter() - t_guard) * 1000, 2)
    if offtopic is not None and not offtopic.passed:
        latency["total_ms"] = round(sum(latency.values()), 2)
        return RAGAnswer(
            answer=offtopic.reason or "Query rejected by guardrails.",
            query=query_text,
            grounded=False,
            guardrail_triggered=offtopic.check,
            latency=latency,
        )

    # --- 2. Retrieval (reuses query_vector — no second encode) ---
    context, sources = _timed(
        "retrieval_ms", retrieve_context_string, latency, query_text, k, query_vector
    )

    if not context or context.startswith("No relevant"):
        latency["total_ms"] = round(sum(latency.values()), 2)
        return RAGAnswer(
            answer="I couldn't find relevant information in the knowledge base for your question.",
            query=query_text,
            sources=[],
            grounded=False,
            guardrail_triggered="no_context",
            latency=latency,
        )

    # --- 3. LLM answer generation ---
    from pipeline.answer import generate_answer
    raw_answer = _timed("llm_ms", generate_answer, latency, query_text, context)

    if raw_answer is None:
        latency["total_ms"] = round(sum(latency.values()), 2)
        return RAGAnswer(
            answer="The answer generation service is currently unavailable. Please try again.",
            query=query_text,
            sources=sources,
            grounded=False,
            error="LLM unavailable after retries",
            latency=latency,
        )

    # --- 4. Groundedness check (fast-path: word overlap only when above threshold) ---
    chunk_texts = [s.get("text", "") for s in sources if s.get("text")]

    ground = _timed(
        "groundedness_ms",
        check_groundedness,
        latency,
        raw_answer,
        chunk_texts,
    )

    # Track total pipeline time
    latency["total_ms"] = round(sum(latency.values()), 2)

    return RAGAnswer(
        answer=ground.reason if not ground.passed else raw_answer,
        query=query_text,
        sources=sources,
        grounded=ground.passed,
        guardrail_triggered="groundedness" if not ground.passed else None,
        latency=latency,
    )


def run_pipeline(audio_bytes: bytes, k: int = 5, synthesize_tts: bool = False) -> RAGAnswer:
    """
    Run the full voice-enabled RAG pipeline.
    Stages: STT → Text pipeline (identical to run_text_pipeline)
    """
    latency: Dict[str, float] = {}

    # --- STT ---
    from pipeline.stt import transcribe
    query_text = _timed("stt_ms", transcribe, latency, audio_bytes)

    if not query_text:
        return RAGAnswer(
            answer="Could not transcribe the audio. Please try speaking more clearly or check your microphone.",
            query="",
            grounded=False,
            error="STT returned empty transcript",
            latency=latency,
        )

    # Diagnostic: log exact transcript so it can be compared to text /ask
    logger.info("=== VOICE PIPELINE DIAGNOSTIC ===")
    logger.info(f"STT transcript (raw)  : {repr(query_text)}")
    logger.info(f"STT transcript (clean): {repr(query_text.strip())}")
    query_text = query_text.strip()

    # Run EXACTLY the same text pipeline as /ask — no separate retrieval
    result = run_text_pipeline(query_text, k=k)
    result.transcript = query_text

    # Diagnostic: log what retrieval returned
    logger.info(f"Voice /ask/voice query: {repr(query_text)}")
    logger.info(f"Retrieved sources     : {len(result.sources)}")
    for i, s in enumerate(result.sources[:3], 1):
        sim = s.get("similarity", 0)
        txt = s.get("text", "")[:80]
        logger.info(f"  Retrieved source #{i}: sim={sim:.4f}  text={repr(txt)}")
    logger.info(f"Grounded              : {result.grounded}")
    logger.info(f"Guardrail triggered   : {result.guardrail_triggered}")
    logger.info("=================================")

    # Merge STT latency into the result
    result.latency = {**latency, **result.latency}

    # Synthesize TTS audio ONLY if explicitly requested
    if synthesize_tts and result.grounded and not result.guardrail_triggered and not result.error and result.answer:
        from pipeline.tts import synthesize_speech
        b64, mime = _timed("tts_ms", synthesize_speech, result.latency, result.answer)
        if b64:
            result.audio_base64 = b64
            result.audio_mime = mime

    result.latency["total_ms"] = round(sum(result.latency.values()), 2)
    return result
