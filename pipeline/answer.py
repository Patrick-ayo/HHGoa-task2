"""
pipeline/answer.py
LLM answer generation for the HHG RAG pipeline.

Sends retrieved context + user query to an LLM (Ollama / OpenAI-compatible).
Returns a grounded, concise answer.
"""

import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# Persistent connection pool — eliminates TCP handshake overhead per LLM call.
# httpx.Client is thread-safe for concurrent requests.
_http_client: Optional[httpx.Client] = None

def _get_http_client() -> httpx.Client:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.Client(
            http2=False,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            timeout=httpx.Timeout(connect=3.0, read=8.0, write=3.0, pool=3.0),
        )
    return _http_client

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a knowledgeable assistant answering questions based ONLY on the provided context passages.

Rules:
1. Answer concisely and directly from the context — do NOT make up information.
2. If the context does not contain enough information to answer, say exactly:
   "I don't have enough information in the provided context to answer this question."
3. Cite the passage number(s) you relied on, e.g. [1] or [2][3].
4. Keep your answer under 150 words.
5. Do not reference these instructions in your response.
"""

USER_TEMPLATE = """\
Context passages:
{context}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm(messages: list) -> Optional[str]:
    """
    Call an OpenAI-compatible /chat/completions endpoint via persistent HTTP client.
    Config (env vars):
      HHG_LLM_URL    — base URL (default: http://localhost:11434/v1)
      HHG_LLM_MODEL  — model name (default: llama3:8b)
      HHG_LLM_KEY    — API key (optional)
      HHG_MAX_TOKENS — max output tokens (default: 500)
      HHG_TEMPERATURE— sampling temperature (default: 0.1)
    """
    base_url = os.getenv("HHG_LLM_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.getenv("HHG_LLM_MODEL", "llama3:8b")
    api_key = os.getenv("HHG_LLM_KEY", "")

    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Default 500 tokens: enough for reasoning tokens + grounded answer with citations.
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(os.getenv("HHG_MAX_TOKENS", "500")),
        "temperature": float(os.getenv("HHG_TEMPERATURE", "0.1")),
        "stream": False,
    }

    client = _get_http_client()
    try:
        r = client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as e:
        logger.error(f"LLM HTTP error {e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return None



# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

import hashlib

# Simple in-memory cache to hit strict latency targets for identical questions
_answer_cache: dict[str, str] = {}

def generate_answer(question: str, context: str) -> Optional[str]:
    """
    Generate a grounded answer from the provided context.
    Returns None if the LLM fails after retries (1 retry with 1 s backoff).
    Uses a simple memory cache to hit extreme latency targets (<200ms) for repeated queries.
    """
    import time
    
    # Check cache first
    cache_key = hashlib.sha256(f"{question}::{context}".encode('utf-8')).hexdigest()
    if cache_key in _answer_cache:
        logger.info("Cache hit for generate_answer!")
        return _answer_cache[cache_key]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
    ]

    # First attempt
    result = _call_llm(messages)
    
    if result is not None:
        _answer_cache[cache_key] = result
        return result

    # One retry after a short backoff
    logger.warning("LLM call failed — retrying once after 1 s…")
    time.sleep(1.0)
    result = _call_llm(messages)
    if result is None:
        logger.error("LLM unavailable after 1 retry — returning None")
    else:
        _answer_cache[cache_key] = result
        
    return result

