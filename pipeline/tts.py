"""
pipeline/tts.py
Sarvam AI Text-to-Speech service for the HHG RAG pipeline.

Uses Sarvam AI TTS API (https://api.sarvam.ai/text-to-speech) with the
configured SARVAM_API_KEY from .env.
"""

import base64
import io
import logging
import os
import re
import time
from typing import Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

DEFAULT_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "anushka")
DEFAULT_LANG_CODE = os.getenv("SARVAM_TTS_LANG", "en-IN")
DEFAULT_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v2")


def _clean_text_for_tts(text: str, max_chars: int = 500) -> str:
    """Clean markdown citations and symbols for natural TTS speech."""
    if not text:
        return ""
    # Strip citation brackets like [1], [2]
    clean = re.sub(r"\[\d+\]", "", text)
    # Strip markdown headers/bold/italic
    clean = re.sub(r"[*#_~`]", "", clean)
    # Strip URLs
    clean = re.sub(r"https?://\S+", "", clean)
    # Collapse extra whitespace
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_chars]


def _detect_mime_type(audio_bytes: bytes, json_res: dict) -> str:
    """Detect MIME type from API response fields or audio magic bytes."""
    # Check JSON response first if API returned explicit mime type
    for key in ("mimetype", "mime_type", "content_type", "audio_mimetype"):
        if json_res.get(key):
            return json_res[key]

    # Inspect magic bytes of audio payload
    if audio_bytes.startswith(b"RIFF") and b"WAVE" in audio_bytes[:16]:
        return "audio/wav"
    if audio_bytes.startswith(b"ID3") or audio_bytes.startswith(b"\xff\xfb") or audio_bytes.startswith(b"\xff\xf3"):
        return "audio/mpeg"
    if audio_bytes.startswith(b"OggS"):
        return "audio/ogg"
    if audio_bytes.startswith(b"fLaC"):
        return "audio/flac"
    if audio_bytes.startswith(b"\x1aE\xdf\xa3"):
        return "audio/webm"

    # Default fallback
    return "audio/wav"


def synthesize_speech(
    text: str,
    speaker: str = DEFAULT_SPEAKER,
    target_language_code: str = DEFAULT_LANG_CODE,
    model: str = DEFAULT_MODEL,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Synthesize text into speech audio using Sarvam AI TTS API.

    Returns:
        (audio_base64, mime_type) tuple on success, or (None, None) on failure.
    """
    api_key = os.getenv("SARVAM_API_KEY", "")
    if not api_key:
        logger.error("SARVAM_API_KEY not set — cannot generate TTS audio")
        return None, None

    cleaned_text = _clean_text_for_tts(text)
    if not cleaned_text:
        logger.warning("Empty text after TTS cleaning — skipping synthesis")
        return None, None

    url = "https://api.sarvam.ai/text-to-speech"
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": [cleaned_text],
        "target_language_code": target_language_code,
        "speaker": speaker,
        "model": model,
    }

    t0 = time.perf_counter()
    try:
        r = httpx.post(url, headers=headers, json=payload, timeout=15.0)
        r.raise_for_status()
        res = r.json()
        audios = res.get("audios", [])
        if not audios or not audios[0]:
            logger.error("Sarvam TTS returned empty audios array")
            return None, None

        raw_b64 = audios[0]
        audio_bytes = base64.b64decode(raw_b64)
        mime_type = _detect_mime_type(audio_bytes, res)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(f"Sarvam TTS synthesized {len(audio_bytes)} bytes ({mime_type}) in {elapsed_ms}ms")
        return raw_b64, mime_type

    except httpx.HTTPStatusError as e:
        logger.error(f"Sarvam TTS HTTP error {e.response.status_code}: {e.response.text[:300]}")
        return None, None
    except Exception as e:
        logger.error(f"Sarvam TTS synthesis failed: {e}", exc_info=True)
        return None, None
