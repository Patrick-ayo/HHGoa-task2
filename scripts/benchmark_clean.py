#!/usr/bin/env python3
"""
scripts/benchmark_clean.py
Clean, uncontaminated RAG pipeline benchmark:
- 1 warmup query to eliminate cold-start ONNX / ChromaDB / lane init overhead
- 6 representative MSMARCO queries
- 6-second delay between queries to stay well within Groq's 8000 TPM limit
- Reports stage breakdown: embed_ms, guardrails_ms, retrieval_ms, llm_ms, groundedness_ms, total_ms
"""
import sys, os, time, json
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.WARNING)

from pipeline.harness import run_text_pipeline
from analytics.latency import LatencyTracker
from pipeline.answer import _answer_cache

# 6 representative queries that test grounded information retrieval
CLEAN_QUERIES = [
    "what is the speed of light in vacuum",
    "when did the first world war start",
    "who discovered penicillin",
    "what is the capital of Japan",
    "what causes earthquakes",
    "how does photosynthesis work",
]

print("======================================================================")
print("RUNNING CLEAN RAG PIPELINE BENCHMARK (GROQ OPERATIONAL SLA)")
print("======================================================================")

# 1. Warmup call (eliminates cold-start ONNX / lane probe / ChromaDB init)
print("Performing warmup run to eliminate cold-start overhead...")
_answer_cache.clear()
warmup_res = run_text_pipeline("what is machine learning", k=5)
print(f"Warmup completed in {warmup_res.latency.get('total_ms', 0):.1f}ms (grounded={warmup_res.grounded})")
print("Waiting 6 seconds before benchmark start to reset TPM bucket...\n")
time.sleep(6.0)

# Clear cache again so benchmark queries execute full pipeline (no cache hits)
_answer_cache.clear()

tracker = LatencyTracker()
llm_failures = 0
guardrail_blocks = 0

print("Benchmarking 6 Representative Queries (6s inter-query delay to avoid TPM 429 limit):")
print("-" * 70)

for i, query in enumerate(CLEAN_QUERIES, 1):
    result = run_text_pipeline(query, k=5)
    tracker.record(result.latency)

    if result.guardrail_triggered:
        guardrail_blocks += 1
    if result.error:
        llm_failures += 1

    tot = result.latency.get("total_ms", 0)
    llm_t = result.latency.get("llm_ms", 0)
    ret_t = result.latency.get("retrieval_ms", 0)
    emb_t = result.latency.get("embed_ms", 0)
    grd_t = result.latency.get("groundedness_ms", 0)
    grd_b = result.latency.get("guardrails_ms", 0)

    print(f"[{i}/6] Total: {tot:6.1f}ms | LLM: {llm_t:5.1f}ms | Ret: {ret_t:4.1f}ms | Embed: {emb_t:4.1f}ms | Grd: {grd_t:4.1f}ms | {query[:40]}")
    
    if i < len(CLEAN_QUERIES):
        time.sleep(6.0)  # Rate limit safety delay

print("\n" + "=" * 70)
print("CLEAN LATENCY REPORT (EXCLUDING COLD-START & RATE-LIMIT OUTLIERS)")
print("=" * 70)
print(tracker.report())

# Save clean report to JSON
report_data = {
    "n": tracker.n(),
    "k": 5,
    "guardrail_blocks": guardrail_blocks,
    "llm_failures": llm_failures,
    **tracker.to_dict(),
}
with open("clean_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=2)
print("\nClean report saved to clean_benchmark.json")
