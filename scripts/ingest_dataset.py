#!/usr/bin/env python3
"""
scripts/ingest_dataset.py
CLI script: download MSMARCO-XI from Hugging Face and index into ChromaDB.

Usage:
    python scripts/ingest_dataset.py [--limit N] [--lang LANG] [--strategies S1,S2]

Examples:
    python scripts/ingest_dataset.py --limit 1000
    python scripts/ingest_dataset.py --limit 10000 --strategies metadata,sentence
    python scripts/ingest_dataset.py --limit 50000 --strategies metadata,sentence,semantic
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")


def main():
    parser = argparse.ArgumentParser(description="Ingest MSMARCO-XI into ChromaDB")
    parser.add_argument("--limit", type=int, default=5000, help="Max passages to ingest (default: 5000)")
    parser.add_argument("--lang", type=str, default="english", help="MSMARCO-XI language split (default: english)")
    parser.add_argument("--split", type=str, default="validation", help="Dataset split (default: validation)")
    parser.add_argument(
        "--strategies",
        type=str,
        default="metadata,sentence,semantic",
        help="Comma-separated chunking strategies (default: metadata,sentence,semantic)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Load dataset only; don't index")
    args = parser.parse_args()

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    logger.info(f"Config: limit={args.limit} lang={args.lang} split={args.split} strategies={strategies}")

    if args.dry_run:
        from pipeline.ingest import load_msmarco_xi
        logger.info("Dry run — streaming dataset only")
        count = 0
        for record in load_msmarco_xi(split=args.split, lang=args.lang, limit=args.limit):
            count += 1
            if count % 500 == 0:
                logger.info(f"  Streamed {count} passages…")
        logger.info(f"Dry run complete — {count} passages found")
        return

    from pipeline.ingest import ingest_msmarco_xi

    t0 = time.perf_counter()
    stats = ingest_msmarco_xi(
        split=args.split,
        lang=args.lang,
        limit=args.limit,
        strategies=strategies,
    )
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 60)
    print("Ingestion complete!")
    print("=" * 60)
    for k, v in stats.items():
        print(f"  {k:<25} {v}")
    print(f"  {'elapsed_s':<25} {elapsed:.1f}s")
    print("=" * 60)
    print("\nNext step: start the API server")
    print("  uvicorn api.app:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
