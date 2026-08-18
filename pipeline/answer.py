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

def _call_llm(messages: list, timeout: float = 15.0) -> Optional[str]:
    """
    Call an OpenAI-compatible /chat/completions endpoint.
    Config (env vars):
      HHG_LLM_URL    — base URL, e.g. http://localhost:11434/v1 (default)
      HHG_LLM_MODEL  — model name, e.g. llama3:8b (default)
      HHG_LLM_KEY    — API key (optional)
    """
    base_url = os.getenv("HHG_LLM_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.getenv("HHG_LLM_MODEL", "llama3:8b")
    api_key = os.getenv("HHG_LLM_KEY", "")

    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(os.getenv("HHG_MAX_TOKENS", "300")),
        "temperature": float(os.getenv("HHG_TEMPERATURE", "0.1")),
        "stream": False,
    }

    try:
        r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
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

def generate_answer(question: str, context: str) -> Optional[str]:
    """
    Generate a grounded answer from the provided context.
    Returns None if the LLM fails after retries (1 retry with 1 s backoff).
    """
    import time

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
    ]

    # First attempt
    result = _call_llm(messages)
    if result is not None:
        return result

    # One retry after a short backoff
    logger.warning("LLM call failed — retrying once after 1 s…")
    time.sleep(1.0)
    result = _call_llm(messages)
    if result is None:
        logger.error("LLM unavailable after 1 retry — returning None")
    return result
