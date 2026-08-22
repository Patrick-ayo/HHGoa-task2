"""
pipeline/chunker.py
Multi-strategy text chunker for the MSMARCO-XI dataset.

Strategies:
  fixed     — fixed-size token windows with overlap
  sentence  — NLTK sentence tokenizer, max N sentences per chunk
  semantic  — embed sentences, merge adjacent high-similarity pairs
  metadata  — one chunk per passage, preserving MSMARCO metadata fields

All chunks include common metadata:
  chunk_strategy, chunk_index, total_chunks, source_id, doc_text_len
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Any, Generator, List, Optional

logger = logging.getLogger(__name__)

# Module-level name so tests can patch `pipeline.chunker.get_embedding_client`.
# This is a LAZY wrapper — it only imports shared.embeddings when actually called,
# so importing pipeline.chunker never triggers fastembed model loading.
def get_embedding_client():
    from shared.embeddings import get_embedding_client as _gec
    return _gec()

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_tuple(self) -> tuple:
        return (self.text, self.metadata)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _word_count(text: str) -> int:
    return len(text.split())


def _sentence_split(text: str) -> List[str]:
    """Split text into sentences using NLTK if available, else regex fallback."""
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            sentences = nltk.sent_tokenize(text)
        except LookupError:
            # NLTK 3.9 may require the separate punkt_tab package.
            nltk.download("punkt_tab", quiet=True)
            sentences = nltk.sent_tokenize(text)
    except (ImportError, LookupError):
        # Regex fallback — covers ., !, ? boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# Strategy 1: Fixed-size with overlap
# ---------------------------------------------------------------------------

def chunk_fixed(
    text: str,
    base_metadata: Dict[str, Any],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Chunk]:
    """
    Split text into fixed-size word windows with a configurable overlap.
    chunk_size and overlap are in words (fast, language-agnostic proxy for tokens).
    """
    words = text.split()
    if not words:
        return []

    # Guard: overlap must be strictly less than chunk_size to ensure progress
    overlap = min(overlap, chunk_size - 1)
    step = max(1, chunk_size - overlap)

    chunks: List[Chunk] = []
    start = 0
    idx = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                **base_metadata,
                "chunk_strategy": "fixed",
                "chunk_index": idx,
                "chunk_start_word": start,
                "chunk_end_word": end,
                "word_count": len(chunk_words),
            },
        ))
        idx += 1
        start += step
        if start >= len(words):
            break

    # Annotate total_chunks
    for c in chunks:
        c.metadata["total_chunks"] = len(chunks)

    return chunks


# ---------------------------------------------------------------------------
# Strategy 2: Sentence-aware
# ---------------------------------------------------------------------------

def chunk_sentence(
    text: str,
    base_metadata: Dict[str, Any],
    max_sentences: int = 5,
    min_words: int = 20,
) -> List[Chunk]:
    """
    Group text into chunks of at most max_sentences sentences.
    Short groups are merged with the next to avoid tiny chunks.
    """
    sentences = _sentence_split(text)
    if not sentences:
        return []

    groups: List[List[str]] = []
    current: List[str] = []

    for sent in sentences:
        current.append(sent)
        if len(current) >= max_sentences:
            groups.append(current)
            current = []

    if current:
        # Merge tiny trailing group into the previous one if possible
        if groups and _word_count(" ".join(current)) < min_words:
            groups[-1].extend(current)
        else:
            groups.append(current)

    chunks: List[Chunk] = []
    for idx, group in enumerate(groups):
        chunk_text = " ".join(group)
        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                **base_metadata,
                "chunk_strategy": "sentence",
                "chunk_index": idx,
                "total_chunks": len(groups),
                "sentence_count": len(group),
                "word_count": _word_count(chunk_text),
            },
        ))

    return chunks


# ---------------------------------------------------------------------------
# Strategy 3: Semantic (embed → cosine sim → merge adjacent similar sentences)
# ---------------------------------------------------------------------------

def chunk_semantic(
    text: str,
    base_metadata: Dict[str, Any],
    similarity_threshold: float = 0.75,
    max_chunk_words: int = 400,
) -> List[Chunk]:
    """
    Embed each sentence, then greedily merge adjacent high-similarity sentences
    into topic-coherent chunks. Falls back to sentence strategy on embed failure.

    similarity_threshold: cosine sim above which two adjacent sentences are merged.
    max_chunk_words: hard cap to prevent runaway merging.
    """
    sentences = _sentence_split(text)
    if len(sentences) <= 2:
        # Too short to benefit from semantic chunking
        return chunk_sentence(text, base_metadata)

    try:
        import numpy as np
        client = get_embedding_client()  # patched in tests via pipeline.chunker.get_embedding_client
        vecs = client.encode(sentences, normalize_embeddings=True)  # (N, D)
    except Exception as e:
        logger.warning(f"Semantic chunking: embed failed ({e}), falling back to sentence strategy")
        return chunk_sentence(text, base_metadata)

    # Cosine similarities between adjacent sentence pairs
    sims: List[float] = []
    for i in range(len(sentences) - 1):
        sim = float(np.dot(vecs[i], vecs[i + 1]))  # already normalised → cosine
        sims.append(sim)

    # Greedy grouping: start a new chunk when sim drops below threshold or chunk is too big
    groups: List[List[str]] = []
    current: List[str] = [sentences[0]]

    for i, sent in enumerate(sentences[1:]):
        merge_ok = sims[i] >= similarity_threshold
        size_ok = _word_count(" ".join(current)) + _word_count(sent) <= max_chunk_words
        if merge_ok and size_ok:
            current.append(sent)
        else:
            groups.append(current)
            current = [sent]
    groups.append(current)

    chunks: List[Chunk] = []
    for idx, group in enumerate(groups):
        chunk_text = " ".join(group)
        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                **base_metadata,
                "chunk_strategy": "semantic",
                "chunk_index": idx,
                "total_chunks": len(groups),
                "sentence_count": len(group),
                "word_count": _word_count(chunk_text),
                "sim_threshold": similarity_threshold,
            },
        ))

    return chunks


# ---------------------------------------------------------------------------
# Strategy 4: Metadata-aware (MSMARCO-XI native — one passage = one chunk)
# ---------------------------------------------------------------------------

def chunk_metadata(
    passage_text: str,
    base_metadata: Dict[str, Any],
    max_words: int = 600,
) -> List[Chunk]:
    """
    MSMARCO-XI has pre-segmented passages. Treat each passage as a single chunk
    (preserving query_id, doc_id, passage_id from the dataset as metadata).
    If the passage exceeds max_words it is split with sentence strategy to keep
    context semantically tight.
    """
    if _word_count(passage_text) <= max_words:
        return [Chunk(
            text=passage_text,
            metadata={
                **base_metadata,
                "chunk_strategy": "metadata",
                "chunk_index": 0,
                "total_chunks": 1,
                "word_count": _word_count(passage_text),
            },
        )]
    else:
        # Too long — sub-chunk with sentence strategy, keep metadata
        sub = chunk_sentence(passage_text, base_metadata)
        for c in sub:
            c.metadata["chunk_strategy"] = "metadata_split"
        return sub


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

STRATEGIES = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "semantic": chunk_semantic,
    "metadata": chunk_metadata,
}


def chunk(
    text: str,
    base_metadata: Optional[Dict[str, Any]] = None,
    strategy: str = "metadata",
    **kwargs,
) -> List[Chunk]:
    """
    Dispatch to the requested chunking strategy.

    Args:
        text: Raw document text.
        base_metadata: Dict of metadata fields to attach to every chunk.
        strategy: One of "fixed", "sentence", "semantic", "metadata".
        **kwargs: Strategy-specific keyword arguments.

    Returns:
        List of Chunk objects.
    """
    base_metadata = base_metadata or {}
    base_metadata.setdefault("source_doc_len", len(text))

    fn = STRATEGIES.get(strategy)
    if fn is None:
        logger.warning(f"Unknown chunking strategy '{strategy}', falling back to 'fixed'")
        fn = chunk_fixed

    chunks = fn(text, base_metadata, **kwargs)
    logger.debug(f"Chunked text ({len(text)} chars) → {len(chunks)} chunks using '{strategy}' strategy")
    return chunks


def multi_strategy_chunk(
    text: str,
    base_metadata: Optional[Dict[str, Any]] = None,
    strategies: Optional[List[str]] = None,
) -> List[Chunk]:
    """
    Run multiple strategies and return combined unique chunks.
    Useful for indexing a passage under multiple retrieval modes.

    Default strategies: all four (fixed, sentence, semantic, metadata).
    """
    if strategies is None:
        strategies = list(STRATEGIES.keys())

    all_chunks: List[Chunk] = []
    seen_texts: set = set()

    for strategy in strategies:
        for c in chunk(text, base_metadata=dict(base_metadata or {}), strategy=strategy):
            if c.text not in seen_texts:
                seen_texts.add(c.text)
                all_chunks.append(c)

    return all_chunks
