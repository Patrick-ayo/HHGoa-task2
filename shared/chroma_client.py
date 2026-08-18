"""
shared/chroma_client.py
Copied from Odysseus src/chroma_client.py — adapted for standalone use.

Singleton ChromaDB client.

Strategy:
  - If CHROMADB_HOST / CHROMADB_PORT point to a running HTTP server (Docker),
    use chromadb.HttpClient to connect to it.
  - Otherwise fall back to chromadb.PersistentClient (local file-based storage).

Both modes use the same collection API, so the rest of the code is unchanged.
"""

import os
import socket
import logging

logger = logging.getLogger(__name__)

_client = None
_CONNECT_TIMEOUT = float(os.getenv("CHROMADB_CONNECT_TIMEOUT", "2.0"))

_DEFAULT_HOST = "localhost"
_DEFAULT_PORT = 8100


def _port_open(host: str, port: int, timeout: float = None) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout or _CONNECT_TIMEOUT):
            return True
    except OSError:
        return False


def get_chroma_client():
    """
    Get or create the singleton ChromaDB client.

    Tries HttpClient (Docker/remote) first; falls back to PersistentClient.
    """
    global _client
    if _client is not None:
        return _client

    try:
        import chromadb
    except ImportError as e:
        raise RuntimeError(
            "ChromaDB is not installed. Run: pip install chromadb"
        ) from e

    host = os.getenv("CHROMADB_HOST", _DEFAULT_HOST)
    port = int(os.getenv("CHROMADB_PORT", str(_DEFAULT_PORT)))
    chroma_dir = os.getenv("HHG_CHROMA_DIR", "data/chroma")

    # Try HTTP client first (works when Docker ChromaDB is up)
    if _port_open(host, port, timeout=_CONNECT_TIMEOUT):
        try:
            client = chromadb.HttpClient(host=host, port=port)
            client.heartbeat()
            _client = client
            logger.info("ChromaDB connected via HTTP at %s:%s", host, port)
            return _client
        except Exception as e:
            logger.warning("ChromaDB HTTP connect failed (%s:%s): %s — falling back to PersistentClient", host, port, e)

    # Fall back to local PersistentClient
    os.makedirs(chroma_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_dir)
    client.heartbeat()
    _client = client
    logger.info("ChromaDB connected via PersistentClient at %s", chroma_dir)
    return _client


def reset_client():
    global _client
    _client = None
