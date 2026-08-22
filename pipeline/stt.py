"""
pipeline/stt.py
Multi-provider Speech-to-Text service — adapted from Odysseus services/stt/stt_service.py.

Added provider: "sarvam" — Sarvam AI saarika:v2 (India-focused, task requirement).

Provider selection via HHG_STT_PROVIDER env var:
  sarvam   — Sarvam AI (recommended, use SARVAM_API_KEY)
  local    — faster-whisper on CPU/GPU (use HHG_STT_MODEL for size)
  endpoint:<url> — any OpenAI-compatible /audio/transcriptions endpoint
"""

import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

STT_MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _transcribe_sarvam(audio_bytes: bytes, language: str = "unknown") -> Optional[str]:
    """
    Sarvam AI speech-to-text transcription.

    Uses /speech-to-text (saarika:v2.5) for English/unknown audio — this is
    the *transcription* endpoint and accurately preserves English words.
    Falls back to /speech-to-text-translate (saaras:v3) if the primary call
    fails, which is better suited for Indian-language -> English translation.
    """
    api_key = os.getenv("SARVAM_API_KEY", "")
    if not api_key:
        logger.error("SARVAM_API_KEY not set — cannot use Sarvam STT")
        return None

    headers = {"api-subscription-key": api_key}

    # Detect format and set correct filename+MIME so Sarvam infers codec correctly.
    ext = _detect_audio_ext(audio_bytes)
    mime_map = {".wav": "audio/wav", ".mp3": "audio/mpeg",
                ".ogg": "audio/ogg", ".flac": "audio/flac", ".webm": "audio/webm"}
    mime = mime_map.get(ext, "audio/wav")
    filename = f"audio{ext}"

    # ---- Primary: /speech-to-text (transcription, not translation) ----
    # saarika:v2.5 accurately transcribes English; language_code en-IN is
    # the required value for English audio on the Sarvam API.
    try:
        url_transcribe = "https://api.sarvam.ai/speech-to-text"
        files = {"file": (filename, io.BytesIO(audio_bytes), mime)}
        data = {"model": "saarika:v2.5", "language_code": "en-IN"}
        r = httpx.post(url_transcribe, headers=headers, files=files, data=data, timeout=30)
        r.raise_for_status()
        result = r.json()
        text = result.get("transcript", "") or result.get("text", "")
        text = text.strip()
        if text:
            logger.info(f"Sarvam STT (transcribe) -> {len(text)} chars: {repr(text[:80])}")
            return text
        logger.warning("Sarvam /speech-to-text returned empty transcript, trying translate endpoint")
    except httpx.HTTPStatusError as e:
        logger.warning(
            f"Sarvam /speech-to-text HTTP {e.response.status_code}: {e.response.text[:200]} "
            f"— falling back to translate endpoint"
        )
    except Exception as e:
        logger.warning(f"Sarvam /speech-to-text failed ({e}) — falling back to translate endpoint")

    # ---- Fallback: /speech-to-text-translate (saaras:v3) ----
    # Better for Indian-language audio that needs translation to English.
    try:
        url_translate = "https://api.sarvam.ai/speech-to-text-translate"
        files = {"file": (filename, io.BytesIO(audio_bytes), mime)}
        data = {"model": "saaras:v3"}
        r = httpx.post(url_translate, headers=headers, files=files, data=data, timeout=30)
        r.raise_for_status()
        result = r.json()
        text = (result.get("transcript", "") or result.get("text", "")).strip()
        if text:
            logger.info(f"Sarvam STT (translate fallback) -> {len(text)} chars: {repr(text[:80])}")
            return text
        logger.error("Sarvam STT translate fallback also returned empty transcript")
        return None
    except httpx.HTTPStatusError as e:
        logger.error(f"Sarvam STT translate fallback HTTP {e.response.status_code}: {e.response.text[:300]}")
        return None
    except Exception as e:
        logger.error(f"Sarvam STT translate fallback failed: {e}", exc_info=True)
        return None


def _detect_audio_ext(audio_bytes: bytes) -> str:
    """Guess audio file extension from magic bytes."""
    if audio_bytes[:4] == b"RIFF":
        return ".wav"
    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb":
        return ".mp3"
    if audio_bytes[:4] in (b"OggS",):
        return ".ogg"
    if audio_bytes[:4] == b"fLaC":
        return ".flac"
    # Default: webm (browser MediaRecorder)
    return ".webm"


def _transcribe_local(audio_bytes: bytes, model_size: str = "base", language: str = "") -> Optional[str]:
    """faster-whisper local transcription."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.error("faster-whisper not installed: pip install faster-whisper")
        return None

    tmp_path = None
    try:
        try:
            import torch
            use_cuda = torch.cuda.is_available()
        except Exception:
            use_cuda = False

        device = "cuda" if use_cuda else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"

        # Lazy-load the model (cached in module scope for warmth)
        model = _get_whisper_model(model_size, device, compute_type)

        ext = _detect_audio_ext(audio_bytes)
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        kwargs = {}
        if language:
            kwargs["language"] = language

        segments, info = model.transcribe(tmp_path, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments)
        logger.info(f"Local STT: {len(text)} chars, lang={info.language}")
        return text.strip() or None
    except Exception as e:
        logger.error(f"Local STT failed: {e}", exc_info=True)
        return None
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


_whisper_cache: dict = {}


def _get_whisper_model(model_size: str, device: str, compute_type: str):
    key = (model_size, device)
    if key not in _whisper_cache:
        from faster_whisper import WhisperModel
        _whisper_cache[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
        logger.info(f"faster-whisper '{model_size}' loaded on {device}")
    return _whisper_cache[key]


def _transcribe_endpoint(audio_bytes: bytes, endpoint_url: str, model: str, language: str = "") -> Optional[str]:
    """OpenAI-compatible /audio/transcriptions endpoint."""
    api_key = os.getenv("ENDPOINT_STT_API_KEY", "")
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    files = {"file": ("audio.webm", io.BytesIO(audio_bytes), "audio/webm")}
    data = {"model": model or "whisper-1"}
    if language:
        data["language"] = language

    try:
        r = httpx.post(endpoint_url, headers=headers, files=files, data=data, timeout=60)
        r.raise_for_status()
        text = r.json().get("text", "")
        return text.strip() or None
    except Exception as e:
        logger.error(f"Endpoint STT failed: {e}")
        return None


def _transcribe_elevenlabs(audio_bytes: bytes, language: str = "") -> Optional[str]:
    """
    ElevenLabs Speech-to-Text (Scribe API).
    API: POST https://api.elevenlabs.io/v1/speech-to-text
    """
    api_key = os.getenv("ELEVENLABS_API_KEY", "")
    if not api_key:
        logger.error("ELEVENLABS_API_KEY not set — cannot use ElevenLabs STT")
        return None

    url = "https://api.elevenlabs.io/v1/speech-to-text"
    headers = {"xi-api-key": api_key}

    ext = _detect_audio_ext(audio_bytes)
    mime = "audio/wav" if ext == ".wav" else ("audio/mpeg" if ext == ".mp3" else "audio/webm")
    files = {"file": (f"audio{ext}", io.BytesIO(audio_bytes), mime)}
    data = {"model_id": os.getenv("ELEVENLABS_STT_MODEL", "scribe_v1")}
    if language and language not in ("", "unknown", "auto"):
        data["language_code"] = language

    try:
        r = httpx.post(url, headers=headers, files=files, data=data, timeout=30)
        r.raise_for_status()
        result = r.json()
        text = result.get("text", "")
        logger.info(f"ElevenLabs STT: {len(text)} chars")
        return text.strip() or None
    except httpx.HTTPStatusError as e:
        logger.error(f"ElevenLabs STT HTTP error {e.response.status_code}: {e.response.text[:300]}")
        return None
    except Exception as e:
        logger.error(f"ElevenLabs STT failed: {e}", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def transcribe(audio_bytes: bytes) -> Optional[str]:
    """
    Transcribe audio bytes to text using the configured STT provider.

    Config (env vars):
      HHG_STT_PROVIDER   — "sarvam" | "elevenlabs" | "local" | "endpoint:<url>" (default: sarvam)
      HHG_STT_MODEL      — model size for local whisper (default: base)
      HHG_STT_LANGUAGE   — BCP-47 language code hint (default: auto-detect)
      SARVAM_API_KEY     — required when provider == sarvam
      ELEVENLABS_API_KEY — required when provider == elevenlabs
    """
    if not audio_bytes:
        return None

    provider = os.getenv("HHG_STT_PROVIDER", "sarvam").strip().lower()
    model = os.getenv("HHG_STT_MODEL", "base")
    language = os.getenv("HHG_STT_LANGUAGE", "")

    t0 = time.perf_counter()

    if provider == "sarvam":
        text = _transcribe_sarvam(audio_bytes, language)
    elif provider in ("elevenlabs", "eleven_labs"):
        text = _transcribe_elevenlabs(audio_bytes, language)
    elif provider == "local":
        text = _transcribe_local(audio_bytes, model, language)
    elif provider.startswith("endpoint:"):
        url = provider[len("endpoint:"):]
        text = _transcribe_endpoint(audio_bytes, url, model, language)
    else:
        logger.error(f"Unknown STT provider: {provider}")
        return None

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(f"STT ({provider}) completed in {elapsed_ms:.1f}ms")
    return text


def get_provider_info() -> dict:
    provider = os.getenv("HHG_STT_PROVIDER", "sarvam").strip().lower()
    if "sarvam" in provider:
        has_key = bool(os.getenv("SARVAM_API_KEY")) and os.getenv("SARVAM_API_KEY") != "your_sarvam_api_key_here"
        model_name = "saarika:v2.5"  # transcription endpoint; saaras:v3 is fallback for translation
    elif provider in ("elevenlabs", "eleven_labs"):
        has_key = bool(os.getenv("ELEVENLABS_API_KEY")) and os.getenv("ELEVENLABS_API_KEY") != "your_elevenlabs_api_key_here"
        model_name = os.getenv("ELEVENLABS_STT_MODEL", "scribe_v1")
    elif provider == "local":
        has_key = True  # no API key needed for local whisper
        model_name = os.getenv("HHG_STT_MODEL", "base")
    else:
        ep_key = os.getenv("ENDPOINT_STT_API_KEY", "")
        has_key = bool(ep_key)  # optional for custom endpoints
        model_name = os.getenv("HHG_STT_MODEL", "endpoint")
    return {
        "provider": provider,
        "model": model_name,
        "language": os.getenv("HHG_STT_LANGUAGE", "auto"),
        "has_api_key": has_key,
    }
