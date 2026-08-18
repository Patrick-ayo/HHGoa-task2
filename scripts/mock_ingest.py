#!/usr/bin/env python3
"""
scripts/mock_ingest.py
Injects a small set of test documents into ChromaDB via VectorRAG.

Used for quick smoke-testing when MSMARCO-XI hasn't been ingested yet.
Run from the hhg-task-2 directory:
    python scripts/mock_ingest.py
"""

import sys
import os
from pathlib import Path

# Ensure the hhg-task-2/ directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load .env so HHG_CHROMA_DIR, FASTEMBED_MODEL etc. are respected
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from shared.rag_vector import VectorRAG

MOCK_DOCS = [
    (
        "The speed of light in a vacuum is precisely 299,792,458 meters per second (m/s). "
        "This is a fundamental physical constant denoted by the letter c.",
        {"source": "mock", "topic": "physics", "passage_id": "mock_001"},
    ),
    (
        "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide "
        "to produce oxygen and energy in the form of glucose.",
        {"source": "mock", "topic": "biology", "passage_id": "mock_002"},
    ),
    (
        "The Great Wall of China is a series of fortifications built across the historical "
        "northern borders of ancient Chinese states. Construction began as early as the 7th century BC.",
        {"source": "mock", "topic": "history", "passage_id": "mock_003"},
    ),
    (
        "Machine learning is a branch of artificial intelligence that enables systems to learn "
        "from data and improve their performance without being explicitly programmed.",
        {"source": "mock", "topic": "technology", "passage_id": "mock_004"},
    ),
    (
        "The human body contains 206 bones in adults. These bones form the skeletal system "
        "which provides structure, protects organs, and enables movement.",
        {"source": "mock", "topic": "biology", "passage_id": "mock_005"},
    ),
]


def main():
    rag = VectorRAG()
    if not rag.healthy:
        print("Error: VectorRAG is not healthy. Check ChromaDB setup.")
        sys.exit(1)

    print(f"Injecting {len(MOCK_DOCS)} mock documents into ChromaDB...")

    added = 0
    for text, metadata in MOCK_DOCS:
        success = rag.add_document(text, metadata)
        status = "OK" if success else "SKIP (already exists)"
        print(f"  [{metadata['passage_id']}] {status}: {text[:60]}...")
        if success:
            added += 1

    stats = rag.get_stats()
    print(f"\nDone. Added {added} new documents.")
    print(f"Total documents in store: {stats.get('total_documents', '?')}")
    print("\nThe RAG pipeline is now ready for text queries via /ask")


if __name__ == "__main__":
    main()
