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
_DEFAULT_SPLIT = "validation"  # Switched from "train" to avoid 3.4GB pyarrow chunk OOM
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
    Loads exactly the language requested by fetching the specific parquet file.
    Yields dicts with keys:
      query_id, query, passage_id, passage, text, is_selected, lang
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("datasets library not installed: pip install datasets")

    logger.info(f"Loading MSMARCO-XI (split={split}, lang={lang}, limit={limit})...")
    
    # Map common language names to MSMARCO-XI parquet prefixes
    lang_map = {
        "english": "eng", "eng": "eng", "ms_marco": "eng",
        "hindi": "hin", "hin": "hin",
        "tamil": "tam", "tam": "tam",
        "bengali": "ben", "ben": "ben",
        "gujarati": "guj", "guj": "guj",
        "kannada": "kan", "kan": "kan",
        "malayalam": "mal", "mal": "mal",
        "marathi": "mar", "mar": "mar",
        "nepali": "nep", "nep": "nep",
        "odia": "ori", "ori": "ori", "oriya": "ori",
        "punjabi": "pan", "pan": "pan",
        "sanskrit": "san", "san": "san",
        "telugu": "tel", "tel": "tel",
        "urdu": "urd", "urd": "urd"
    }
    lang_clean = lang.lower().strip()
    is_english = lang_clean in ("english", "eng", "ms_marco")
    
    suffix = "train" if split == "train" else "val"
    if is_english:
        lang_code = "hin"  # MSMARCO-XI stores English passages alongside Indic translations in parquet files like hinval.parquet
        filename = f"{lang_code}{suffix}.parquet"
    else:
        lang_code = lang_map.get(lang_clean, "hin")
        filename = f"{lang_code}{suffix}.parquet"

    local_path = os.path.join("data", filename)
    if os.path.exists(local_path):
        logger.info(f"Loading from local parquet file: {local_path}")
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(local_path)
        count = 0
        for batch in pf.iter_batches(batch_size=200):
            if limit and count >= limit:
                break
            examples = batch.to_pylist()
            for example in examples:
                if limit and count >= limit:
                    break
                passages = example.get("passages", {})
                query_str = (example.get("Eng_Query") if is_english else None) or example.get("query") or example.get("English_query") or ""
                
                passage_texts, passage_ids, is_selected = [], [], []
                if isinstance(passages, dict):
                    if is_english:
                        passage_texts = passages.get("English_passages") or passages.get("passage_text") or passages.get("Translated_passages", [])
                    else:
                        passage_texts = passages.get("Translated_passages") or passages.get("English_passages") or passages.get("passage_text", [])
                    
                    passage_texts = passage_texts if passage_texts is not None else []
                    passage_ids = passages.get("passage_id", []) or []
                    is_selected = passages.get("is_selected", []) or []
                elif isinstance(passages, list):
                    for p in passages:
                        if isinstance(p, dict):
                            if is_english:
                                p_text = p.get("English_passages") or p.get("passage_text") or p.get("Translated_passages", "")
                            else:
                                p_text = p.get("Translated_passages") or p.get("English_passages") or p.get("passage_text", "")
                            passage_texts.append(p_text)
                            passage_ids.append(p.get("passage_id", ""))
                            is_selected.append(p.get("is_selected", 0))

                for p_idx, p_text in enumerate(passage_texts or []):
                    p_id = passage_ids[p_idx] if passage_ids and p_idx < len(passage_ids) else None
                    p_text = str(p_text) if p_text is not None else ""
                    p_id = str(p_id) if p_id is not None else str(p_idx)
                    
                    if not p_text.strip():
                        continue
                    count += 1
                    yield {
                        "query_id": str(example.get("query_id", "")),
                        "query": str(query_str),
                        "passage_id": str(p_id),
                        "passage": p_text,
                        "text": p_text,          # alias used by retriever sources dict
                        "lang": lang,            # label only
                        "is_selected": (is_selected[p_idx] if p_idx < len(is_selected) else 0),
                    }
                    if limit and count >= limit:
                        break
        return

    url = f"https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/{split}/{filename}"
    logger.info(f"Using remote parquet URL: {url}")
    
    # Load just the specific parquet file in streaming mode
    dataset = load_dataset(
        "parquet",
        data_files={split: url},
        split=split,
        streaming=True
    )

    count = 0
    for example in dataset:
        if limit and count >= limit:
            break

        passages = example.get("passages", {})
        query_str = (example.get("English_query") if is_english else None) or example.get("query", "")
        
        # Handle both 'dict of lists' (default Hugging Face) and 'list of dicts' (raw parquet)
        passage_texts, passage_ids, is_selected = [], [], []
        if hasattr(passages, "get") and callable(passages.get):
            # It's a dict-like (struct of lists)
            if is_english:
                passage_texts = passages.get("English_passages") or passages.get("passage_text") or passages.get("Translated_passages", [])
            else:
                passage_texts = passages.get("Translated_passages") or passages.get("English_passages") or passages.get("passage_text", [])
            
            passage_texts = passage_texts if passage_texts is not None else []
            passage_ids = passages.get("passage_id", [])
            passage_ids = passage_ids if passage_ids is not None else []
            is_selected = passages.get("is_selected", [])
            is_selected = is_selected if is_selected is not None else []
        else:
            # Assume it's an iterable of dict-likes (list of structs)
            try:
                for p in passages:
                    if hasattr(p, "get") and callable(p.get):
                        if is_english:
                            p_text = p.get("English_passages") or p.get("passage_text") or p.get("Translated_passages", "")
                        else:
                            p_text = p.get("Translated_passages") or p.get("English_passages") or p.get("passage_text", "")
                        passage_texts.append(p_text)
                        passage_ids.append(p.get("passage_id", ""))
                        is_selected.append(p.get("is_selected", 0))
            except TypeError:
                logger.warning(f"Unexpected type for passages: {type(passages)}")

        for p_idx, p_text in enumerate(passage_texts or []):
            # Safe access to IDs if they exist
            p_id = passage_ids[p_idx] if passage_ids and p_idx < len(passage_ids) else None
            
            # PyArrow might return StringScalar instead of python str, so cast it.
            p_text = str(p_text) if p_text is not None else ""
            p_id = str(p_id) if p_id is not None else str(p_idx)
            
            if not p_text.strip():
                continue
            count += 1
            yield {
                "query_id": str(example.get("query_id", "")),
                "query": str(query_str),
                "passage_id": str(p_id),
                "passage": p_text,
                "text": p_text,          # alias used by retriever sources dict
                "lang": lang,            # label only
                "is_selected": (is_selected[p_idx] if p_idx < len(is_selected) else 0),
            }
            if limit and count >= limit:
                break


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
