#!/usr/bin/env python3
"""
scripts/benchmark.py
Run N test queries through the RAG pipeline, collect latency stats,
and print a P50 / P70 / P100 report.

Usage:
    python scripts/benchmark.py [--n 50] [--k 5] [--output report.json]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("benchmark")

# Representative MSMARCO-style test queries covering different topics
BENCHMARK_QUERIES = [
    "what is the speed of light in vacuum",
    "how does the immune system work",
    "when did the first world war start",
    "who discovered penicillin",
    "what is the capital of Japan",
    "how many bones are in the human body",
    "what causes earthquakes",
    "how does photosynthesis work",
    "what is the boiling point of water",
    "who wrote Romeo and Juliet",
    "what is the largest planet in the solar system",
    "how does a vaccine work",
    "what is inflation in economics",
    "when was the internet invented",
    "how do black holes form",
    "what is the difference between weather and climate",
    "who built the Great Wall of China",
    "what is DNA",
    "how does electricity work",
    "what are the symptoms of diabetes",
    "how long does it take to orbit the sun",
    "what is machine learning",
    "who was the first person on the moon",
    "how does the stock market work",
    "what is the greenhouse effect",
    "how do plants grow",
    "what is the deepest ocean",
    "how many countries are in the world",
    "what is artificial intelligence",
    "when did humans first walk on the moon",
    "how does the heart pump blood",
    "what is gravity",
    "how is glass made",
    "what causes thunder and lightning",
    "who invented the telephone",
    "what is the water cycle",
    "how does memory work in humans",
    "what is the speed of sound",
    "how do solar panels work",
    "what is the difference between bacteria and viruses",
    "how does the brain process information",
    "what is quantum mechanics",
    "how does an airplane fly",
    "what are the northern lights",
    "how is steel made",
    "what is the role of the liver",
    "how do muscles work",
    "what is the theory of evolution",
    "how does wifi work",
    "what is the Big Bang theory",
]


def main():
    parser = argparse.ArgumentParser(description="Benchmark the HHG RAG pipeline")
    parser.add_argument("--n", type=int, default=50, help="Number of queries to run (default: 50)")
    parser.add_argument("--k", type=int, default=5, help="Chunks to retrieve per query (default: 5)")
    parser.add_argument("--output", type=str, default="", help="Save JSON report to file")
    parser.add_argument("--verbose", action="store_true", help="Print per-query results")
    args = parser.parse_args()

    from pipeline.harness import run_text_pipeline
    from analytics.latency import LatencyTracker

    tracker = LatencyTracker()
    queries = (BENCHMARK_QUERIES * ((args.n // len(BENCHMARK_QUERIES)) + 1))[: args.n]

    print(f"Benchmarking {len(queries)} queries (k={args.k})…")
    print("-" * 50)

    guardrail_blocks = 0
    llm_failures = 0
    t_start = time.perf_counter()

    for i, query in enumerate(queries, 1):
        result = run_text_pipeline(query, k=args.k)
        tracker.record(result.latency)

        if result.guardrail_triggered:
            guardrail_blocks += 1
        if result.error:
            llm_failures += 1

        if args.verbose:
            total = result.latency.get("total_ms", 0)
            print(f"  [{i:3d}] {total:6.1f}ms | {query[:55]}")
        elif i % 10 == 0:
            print(f"  {i}/{len(queries)} done…")

    elapsed = time.perf_counter() - t_start
    print(f"\nCompleted {len(queries)} queries in {elapsed:.1f}s")
    print(f"Guardrail blocks: {guardrail_blocks} | LLM failures: {llm_failures}")
    print()
    print(tracker.report())

    if args.output:
        report_data = {
            "n": tracker.n(),
            "k": args.k,
            "guardrail_blocks": guardrail_blocks,
            "llm_failures": llm_failures,
            "elapsed_s": round(elapsed, 2),
            **tracker.to_dict(),
        }
        Path(args.output).write_text(json.dumps(report_data, indent=2), encoding="utf-8")
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
