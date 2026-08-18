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
    """
    latency: Dict[str, float] = {}

    # --- 1. Input guardrails ---
    from pipeline.guardrails import check_input, check_groundedness
    guard = _timed("guardrails_ms", check_input, latency, query_text)
    if not guard.passed:
        latency["total_ms"] = round(sum(latency.values()), 2)
        return RAGAnswer(
            answer=guard.reason or "Query rejected by guardrails.",
            query=query_text,
            grounded=False,
            guardrail_triggered=guard.check,
            latency=latency,
        )

    # --- 2. Retrieval ---
    from pipeline.retriever import retrieve_context_string
    context, sources = _timed("retrieval_ms", retrieve_context_string, latency, query_text, k)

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

    # --- 4. Groundedness check ---
    # sources[*]["text"] is now always present (set by retrieve_context_string)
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


def run_pipeline(audio_bytes: bytes, k: int = 5) -> RAGAnswer:
    """
    Run the full voice-enabled RAG pipeline.
    Stages: STT → Text pipeline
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

    # Run text pipeline (its latency dict is separate — merge into ours)
    result = run_text_pipeline(query_text, k=k)

    # Merge STT latency into the result
    result.latency = {**latency, **result.latency}
    result.latency["total_ms"] = round(sum(result.latency.values()), 2)

    return result
