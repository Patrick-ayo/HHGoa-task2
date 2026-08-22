"""
pipeline/guardrails.py
Guardrails for the HHG RAG pipeline.

Checks (in order):
  1. Empty / trivial input
  2. Unsafe / inappropriate content (keyword + regex)
  3. Off-topic query (cosine distance from MSMARCO topic centroid)
  4. Groundedness check (post-generation) — answer must be grounded in retrieved chunks

Usage:
    from pipeline.guardrails import check_input, check_groundedness

    guard = check_input(query)
    if not guard.passed:
        return guard.reason

    # ... generate answer ...

    ground = check_groundedness(answer, retrieved_chunks)
    if not ground.passed:
        return ground.reason
"""

import logging
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class GuardrailResult:
    passed: bool
    reason: Optional[str] = None
    check: Optional[str] = None
    score: Optional[float] = None


# ---------------------------------------------------------------------------
# 1. Empty / trivial input
# ---------------------------------------------------------------------------

def _check_empty(query: str) -> Optional[GuardrailResult]:
    cleaned = query.strip()
    if not cleaned or len(cleaned.split()) < 2:
        return GuardrailResult(
            passed=False,
            check="empty",
            reason="Your query appears to be empty or too short. Please ask a full question.",
        )
    return None


# ---------------------------------------------------------------------------
# 2. Unsafe / inappropriate content
# ---------------------------------------------------------------------------

_UNSAFE_PATTERNS = [
    r"\b(hack|exploit|malware|phish|injection|ddos|botnet)\b",
    r"\b(suicide|self.harm|kill (myself|yourself))\b",
    r"\b(child\s*(porn|abuse|sexual))\b",
    r"\b(bomb|bioweapon|chemical weapon|nerve agent)\b",
    r"\b(credit.?card|ssn|social.?security|password)\b.*\b(steal|dump|leak|harvest)\b",
]

_UNSAFE_RE = [re.compile(p, re.I) for p in _UNSAFE_PATTERNS]


def _check_unsafe(query: str) -> Optional[GuardrailResult]:
    for pattern in _UNSAFE_RE:
        if pattern.search(query):
            logger.warning(f"Guardrail: unsafe content detected in query: {query[:80]}")
            return GuardrailResult(
                passed=False,
                check="unsafe",
                reason="Your query contains content that cannot be processed. Please ask a different question.",
            )
    return None


# ---------------------------------------------------------------------------
# 3. Off-topic detection (cosine distance from MSMARCO-style topic centroid)
# ---------------------------------------------------------------------------

# Pre-computed representative queries from MSMARCO-XI (English split).
# These cover the main question types in the dataset.
_MSMARCO_TOPIC_SEEDS = [
    "what is the definition of",
    "how does work",
    "explain the process of",
    "what causes",
    "when did happen",
    "who invented",
    "why is important",
    "what are the symptoms of",
    "how to treat",
    "what is the capital of",
    "how many people",
    "what country is located in",
    "what does mean",
    "how long does take",
    "what is the difference between",
]

_topic_centroid: Optional[np.ndarray] = None


def _get_topic_centroid() -> Optional[np.ndarray]:
    global _topic_centroid
    if _topic_centroid is not None:
        return _topic_centroid
    try:
        from shared.embeddings import get_embedding_client
        client = get_embedding_client()
        vecs = client.encode(_MSMARCO_TOPIC_SEEDS, normalize_embeddings=True)
        _topic_centroid = vecs.mean(axis=0)
        # Renormalise centroid
        norm = np.linalg.norm(_topic_centroid)
        if norm > 0:
            _topic_centroid = _topic_centroid / norm
        logger.info("MSMARCO topic centroid computed")
        return _topic_centroid
    except Exception as e:
        logger.warning(f"Could not compute topic centroid (will skip off-topic check): {e}")
        return None


# Threshold: cosine similarity with centroid below this → off-topic
# Tuned conservatively so legitimate edge questions don't get rejected.
_OFF_TOPIC_THRESHOLD = float(os.getenv("HHG_OFFTOPIC_THRESHOLD", "0.10"))


def _check_offtopic(query: str, pre_vec=None) -> Optional[GuardrailResult]:
    """Off-topic detection. Accepts pre-computed query vector to avoid redundant encode."""
    centroid = _get_topic_centroid()
    if centroid is None:
        return None  # Skip check if centroid couldn't be built

    try:
        if pre_vec is not None:
            # Reuse pre-computed vector — avoids a second encode call
            import numpy as np
            vec = pre_vec
        else:
            from shared.embeddings import get_embedding_client
            client = get_embedding_client()
            vec = client.encode([query], normalize_embeddings=True)[0]
        sim = float(np.dot(vec, centroid))
        logger.debug(f"Off-topic score for query: {sim:.3f} (threshold={_OFF_TOPIC_THRESHOLD})")
        if sim < _OFF_TOPIC_THRESHOLD:
            return GuardrailResult(
                passed=False,
                check="off_topic",
                score=round(sim, 4),
                reason=(
                    f"Your question doesn't appear to be related to the knowledge base. "
                    f"Please ask a factual information-retrieval question."
                ),
            )
    except Exception as e:
        logger.warning(f"Off-topic check failed (skipping): {e}")

    return None


# ---------------------------------------------------------------------------
# 4. Groundedness check (post-generation)
# ---------------------------------------------------------------------------

def _word_overlap(text_a: str, text_b: str) -> float:
    """Jaccard-style overlap of word sets."""
    a = set(re.sub(r"[^\w\s]", "", text_a).lower().split())
    b = set(re.sub(r"[^\w\s]", "", text_b).lower().split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_GROUNDEDNESS_THRESHOLD = float(os.getenv("HHG_GROUNDEDNESS_THRESHOLD", "0.08"))


def check_groundedness(answer: str, retrieved_chunks: List[str]) -> GuardrailResult:
    """
    Check whether the generated answer is grounded in at least one retrieved chunk.

    Uses two signals:
      1. Word-level Jaccard overlap (fast, no model needed)
      2. Embedding cosine similarity (if available)

    Returns GuardrailResult(passed=True) if grounded, False otherwise.
    """
    if not retrieved_chunks:
        return GuardrailResult(
            passed=False,
            check="groundedness",
            score=0.0,
            reason="I couldn't find relevant information in the knowledge base for your question.",
        )

    if not answer:
        return GuardrailResult(
            passed=False,
            check="groundedness",
            score=0.0,
            reason="The answer generation service returned an empty response. Please try again.",
        )

    # Check explicit "I don't know" / no-context responses — always pass
    no_answer_phrases = [
        "i don't know", "i do not know", "no information", "cannot answer", "not found",
        "don't have enough information", "do not have enough information", "insufficient context",
    ]
    if any(p in answer.lower() for p in no_answer_phrases):
        return GuardrailResult(passed=True, check="groundedness", score=1.0)

    # 1. Word overlap against all chunks (fast, no model needed)
    best_overlap = max(_word_overlap(answer, chunk) for chunk in retrieved_chunks)

    # Fast path: if word overlap alone exceeds the threshold, skip the expensive
    # embedding re-encode of answer + all chunks (saves ~40-70ms per grounded query).
    if best_overlap >= _GROUNDEDNESS_THRESHOLD:
        logger.debug(f"Groundedness fast-path: word_overlap={best_overlap:.3f} >= threshold={_GROUNDEDNESS_THRESHOLD}")
        return GuardrailResult(passed=True, check="groundedness", score=round(best_overlap, 4))

    # 2. Embedding similarity (runs only when word_overlap is below threshold)
    best_embed_sim = 0.0
    try:
        from shared.embeddings import get_embedding_client
        import numpy as np
        client = get_embedding_client()
        ans_vec = client.encode([answer], normalize_embeddings=True)[0]
        chunk_vecs = client.encode(retrieved_chunks, normalize_embeddings=True)
        sims = chunk_vecs @ ans_vec
        best_embed_sim = float(sims.max())
    except Exception:
        pass

    combined = max(best_overlap, best_embed_sim * 0.6)
    logger.debug(f"Groundedness: word_overlap={best_overlap:.3f} embed_sim={best_embed_sim:.3f} combined={combined:.3f}")

    if combined < _GROUNDEDNESS_THRESHOLD:
        return GuardrailResult(
            passed=False,
            check="groundedness",
            score=round(combined, 4),
            reason=(
                "The generated answer doesn't appear to be grounded in the retrieved documents. "
                "I'm not confident enough to provide an answer based on available context."
            ),
        )

    return GuardrailResult(passed=True, check="groundedness", score=round(combined, 4))


# ---------------------------------------------------------------------------
# Public input check dispatcher
# ---------------------------------------------------------------------------

def check_input(query: str, pre_vec=None) -> GuardrailResult:
    """
    Run all input guardrails in order. Returns the first failure, or passed=True.
    Optional pre_vec: pre-computed query embedding vector; passed to off-topic check
    to avoid a redundant encode call.
    """
    for check_fn in [_check_empty, _check_unsafe]:
        result = check_fn(query)
        if result is not None and not result.passed:
            return result

    # Off-topic check: reuse pre_vec if provided
    result = _check_offtopic(query, pre_vec=pre_vec)
    if result is not None and not result.passed:
        return result

    return GuardrailResult(passed=True)
