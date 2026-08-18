"""
pipeline/ingest.py
MSMARCO-XI dataset loader + ChromaDB ingestion for the HHG RAG pipeline.

Can be used as a library or run via scripts/ingest_dataset.py.
"""

import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Default subset config
_DEFAULT_SPLIT = "train"
_DEFAULT_LANG = "english"
_DEFAULT_LIMIT = int(os.getenv("HHG_INGEST_LIMIT", "5000"))
_DEFAULT_STRATEGIES = ["metadata", "sentence", "semantic"]  # skip "fixed" to save space


def load_msmarco_xi(
    split: str = _DEFAULT_SPLIT,
    lang: str = _DEFAULT_LANG,
    limit: Optional[int] = _DEFAULT_LIMIT,
) -> Iterator[Dict[str, Any]]:
    """
    Stream passages from the ai4bharat/MSMARCO-XI dataset.

    Note: ai4bharat/MSMARCO-XI has a single config (name='default') covering
    multiple languages. The `lang` parameter is stored as metadata only and
    does not select a dataset split — all languages live in the same split.

    Yields dicts with keys:
      query_id, query, passage_id, passage, text, is_selected, lang
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("datasets library not installed: pip install datasets")

    logger.info(f"Loading MSMARCO-XI (split={split}, lang_label={lang}, limit={limit})...")
    # The dataset uses name='default'; language is a field inside each example.
    dataset = load_dataset(
        "ai4bharat/MSMARCO-XI",
        name="default",
        split=split,
    )

    count = 0
    for example in dataset:
        if limit and count >= limit:
            break

        passages = example.get("passages", {})
        passage_texts = passages.get("passage_text", []) if isinstance(passages, dict) else []
        passage_ids = passages.get("passage_id", []) if isinstance(passages, dict) else []
        is_selected = passages.get("is_selected", []) if isinstance(passages, dict) else []

        for p_idx, (p_text, p_id) in enumerate(
            zip(passage_texts or [], passage_ids or [])
        ):
            if not p_text or not isinstance(p_text, str):
                continue
            yield {
                "query_id": str(example.get("query_id", "")),
                "query": example.get("query", ""),
                "passage_id": str(p_id),
                "passage": p_text,
                "text": p_text,          # alias used by retriever sources dict
                "lang": lang,            # label only — not a dataset filter
                "is_selected": (is_selected[p_idx] if p_idx < len(is_selected) else 0),
            }

        count += 1


def ingest_msmarco_xi(
    split: str = _DEFAULT_SPLIT,
    lang: str = _DEFAULT_LANG,
    limit: Optional[int] = _DEFAULT_LIMIT,
    strategies: Optional[List[str]] = None,
    batch_size: int = 200,
) -> Dict[str, Any]:
    """
    Load MSMARCO-XI passages, chunk them with the requested strategies,
    and index them into ChromaDB via VectorRAG.

    Returns stats dict: {total_passages, total_chunks, added_chunks, errors}
    """
    from pipeline.chunker import chunk, multi_strategy_chunk
    from pipeline.retriever import _get_rag, reset_rag

    if strategies is None:
        strategies = _DEFAULT_STRATEGIES

    reset_rag()
    rag = _get_rag()
    if rag is None or not rag.healthy:
        raise RuntimeError("VectorRAG is not healthy. Is ChromaDB running?")

    logger.info(f"Ingesting MSMARCO-XI with strategies={strategies}")

    total_passages = 0
    total_chunks = 0
    added_chunks = 0
    errors = 0
    batch: List[Tuple[str, Dict]] = []

    def flush_batch():
        nonlocal added_chunks, errors
        if not batch:
            return
        try:
            result = rag.add_documents_batch(batch)
            added_chunks += result.get("added_count", 0)
            if not result.get("success"):
                errors += 1
                logger.warning(f"Batch failed: {result.get('message')}")
        except Exception as e:
            errors += 1
            logger.error(f"Batch ingest error: {e}")
        batch.clear()

    for record in load_msmarco_xi(split=split, lang=lang, limit=limit):
        total_passages += 1
        passage_text = record["passage"]
        base_meta = {
            "query_id": record["query_id"],
            "query_text": record["query"][:200],
            "passage_id": record["passage_id"],
            "is_selected": int(record.get("is_selected", 0)),
            "lang": lang,
            "dataset": "MSMARCO-XI",
        }

        if len(strategies) == 1:
            chunks = chunk(passage_text, base_meta, strategy=strategies[0])
        else:
            chunks = multi_strategy_chunk(passage_text, base_meta, strategies=strategies)

        for c in chunks:
            batch.append(c.to_tuple())
            total_chunks += 1

        if len(batch) >= batch_size:
            flush_batch()
            if total_passages % 500 == 0:
                logger.info(
                    f"  Progress: {total_passages} passages / {total_chunks} chunks / {added_chunks} indexed"
                )

    flush_batch()  # final flush

    stats = {
        "total_passages": total_passages,
        "total_chunks": total_chunks,
        "added_chunks": added_chunks,
        "skipped_chunks": total_chunks - added_chunks,
        "errors": errors,
        "strategies": strategies,
        "lang_label": lang,
        "split": split,
    }
    logger.info(f"Ingest complete: {stats}")
    return stats
