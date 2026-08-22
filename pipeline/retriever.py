"""
pipeline/retriever.py
Thin retrieval wrapper over shared.rag_vector.VectorRAG for the HHG task.

Provides a stable API for the harness, handling singleton lifecycle and
graceful degradation when ChromaDB isn't up.
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_rag_instance: Optional[Any] = None


def _get_rag() -> Any:
    global _rag_instance
    if _rag_instance is not None:
        return _rag_instance
    try:
        from shared.rag_vector import VectorRAG
        persist_dir = os.getenv("HHG_CHROMA_DIR", "data/chroma")
        collection = os.getenv("HHG_COLLECTION", "hhg_rag")
        _rag_instance = VectorRAG(persist_directory=persist_dir, collection=collection)
    except Exception as e:
        logger.error(f"Failed to initialise VectorRAG: {e}")
        _rag_instance = None
    return _rag_instance


def reset_rag():
    """Force re-initialisation (e.g. after ingest completes)."""
    global _rag_instance
    _rag_instance = None


def retrieve(query: str, k: int = 5, query_vector=None) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant chunks for a query using hybrid search.

    Args:
        query:        The text query (always used for keyword matching).
        k:            Number of chunks to retrieve.
        query_vector: Optional pre-computed embedding vector (list/ndarray).
                      When provided, skips the internal encode() call in ChromaDB
                      and saves one full ONNX forward pass.

    Returns list of dicts with keys: document, metadata, similarity.
    Returns [] if the vector store is unavailable.
    """
    rag = _get_rag()
    if rag is None or not rag.healthy:
        logger.warning("VectorRAG unavailable — returning empty context")
        return []
    results = rag.search(query, k=k, query_vector=query_vector)
    logger.debug(f"Retrieved {len(results)} chunks for query: {query[:60]}")
    return results


def retrieve_context_string(query: str, k: int = 5, query_vector=None) -> tuple:
    """
    Return (context_string, source_list) ready to inject into a prompt.

    context_string: numbered passages with metadata
    source_list: list of dicts — each has the ChromaDB metadata PLUS:
      - 'text': the passage text (same as the retrieved document)
      - 'similarity': the hybrid relevance score

    query_vector: optional pre-computed embedding; passed through to retrieve()
    to avoid a redundant encode call.
    """
    results = retrieve(query, k=k, query_vector=query_vector)
    if not results:
        return ("No relevant context found in the knowledge base.", [])

    parts = []
    sources = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        doc = r.get("document", "")
        sim = r.get("similarity", 0)
        passage_id = meta.get("passage_id", "")
        strategy = meta.get("chunk_strategy", "")
        parts.append(
            f"[{i}] (relevance={sim:.3f}, strategy={strategy}, id={passage_id})\n{doc}"
        )
        # Merge document text + similarity into the source dict so harness
        # groundedness check can do s.get("text") without a second retrieve() call.
        sources.append({**meta, "text": doc, "similarity": sim})

    return ("\n\n".join(parts), sources)



def rag_stats() -> Dict[str, Any]:
    rag = _get_rag()
    if rag is None:
        return {"healthy": False, "error": "VectorRAG not initialised"}
    return rag.get_stats()
