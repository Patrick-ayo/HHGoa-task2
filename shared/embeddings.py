"""
shared/embeddings.py
Copied from Odysseus src/embeddings.py — adapted for standalone use in hhg-task-2.
Original: https://github.com/odysseus/odysseus/blob/main/src/embeddings.py

Embedding clients for RAG and vector search.

Priority order:
  1. HTTP API (Ollama / vLLM / llama.cpp) — set EMBEDDING_URL in .env
  2. Local fastembed (ONNX, ~50 MB)       — zero-config fallback
"""

import os

# Windows: force HuggingFace/fastembed to COPY model files rather than symlink.
if os.name == "nt":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import logging
import numpy as np
import httpx
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "all-minilm:l6-v2"
_DEFAULT_FASTEMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Track if the HTTP endpoint is known-down so we don't retry every call.
_http_embed_down = False


def reset_http_embed_state() -> None:
    global _http_embed_down
    _http_embed_down = False


def _load_persisted_endpoint() -> dict:
    """Load a previously saved custom endpoint from disk."""
    ep_file = Path(os.getenv("HHG_DATA_DIR", "data")) / "embedding_endpoint.json"
    try:
        if ep_file.exists():
            data = json.loads(ep_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


class EmbeddingClient:
    """Drop-in replacement for SentenceTransformer.encode() using an HTTP API."""

    def __init__(
        self,
        url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.url = url or os.getenv("EMBEDDING_URL", "").strip()
        self.model = model or os.getenv("EMBEDDING_MODEL", _DEFAULT_MODEL)
        self.api_key = api_key or os.getenv("EMBEDDING_API_KEY")
        self._dim: Optional[int] = None
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=1.0, read=5.0, write=3.0, pool=2.0)
        )

    def get_sentence_embedding_dimension(self) -> int:
        if self._dim is not None:
            return self._dim
        vec = self.encode(["hello"])
        self._dim = vec.shape[1]
        return self._dim

    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        if not texts or not self.url:
            return np.array([], dtype="float32")
        all_vecs: list = []
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            resp = self._client.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                json={"input": batch, "model": self.model},
            )
            resp.raise_for_status()
            data = resp.json()
            vecs = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
            all_vecs.extend(vecs)
        arr = np.array(all_vecs, dtype="float32")
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1
            arr = arr / norms
        return arr


class FastEmbedClient:
    """Local ONNX embedding client via fastembed — zero-config fallback."""

    def __init__(self, model: Optional[str] = None):
        self.model = model or os.getenv("FASTEMBED_MODEL", _DEFAULT_FASTEMBED_MODEL)
        cache = os.getenv("FASTEMBED_CACHE_PATH", str(Path("data") / "fastembed_cache"))
        self._model_name = self.model
        self.url = ""
        self._dim: Optional[int] = None
        try:
            from fastembed import TextEmbedding
            self._embed = TextEmbedding(model_name=self.model, cache_dir=cache)
            logger.info(f"FastEmbed loaded: {self.model}")
        except Exception as e:
            raise RuntimeError(f"fastembed unavailable: {e}") from e

    def get_sentence_embedding_dimension(self) -> int:
        if self._dim is not None:
            return self._dim
        vec = self.encode(["hello"])
        self._dim = vec.shape[1]
        return self._dim

    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        if not texts:
            return np.array([], dtype="float32")
        vecs = list(self._embed.embed(texts))
        arr = np.array(vecs, dtype="float32")
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1
            arr = arr / norms
        return arr


_embedding_client: Optional[object] = None


def get_embedding_client():
    """Return the best available embedding client (HTTP → fastembed)."""
    global _http_embed_down, _embedding_client
    if _embedding_client is not None:
        return _embedding_client

    ep = _load_persisted_endpoint()
    url = (ep.get("url") or os.getenv("EMBEDDING_URL", "")).strip()
    model = (ep.get("model") or os.getenv("EMBEDDING_MODEL", "")).strip()
    api_key = (ep.get("api_key") or os.getenv("EMBEDDING_API_KEY", "")).strip()

    # Only probe HTTP endpoint if EMBEDDING_URL is explicitly set in config
    if url and not _http_embed_down:
        try:
            client = EmbeddingClient(url=url, model=model or _DEFAULT_MODEL, api_key=api_key or None)
            client.get_sentence_embedding_dimension()  # probe
            _embedding_client = client
            logger.info(f"Using HTTP embedding endpoint: {url}")
            return client
        except Exception as e:
            logger.warning(f"HTTP embedding endpoint failed ({url}): {e} — falling back to fastembed")
            _http_embed_down = True

    try:
        client = FastEmbedClient()
        _embedding_client = client
        return client
    except Exception as e:
        raise RuntimeError(f"No embedding client available: {e}") from e
