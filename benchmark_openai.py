#!/usr/bin/env python3
"""
benchmark_openai.py
Temporary benchmark script to evaluate OpenAI (e.g. gpt-4o-mini) as an alternative LLM provider.
Does NOT alter production configuration (.env or api/app.py).
Reads key from environment / .env without exposing or logging it.
"""
import sys, os, time, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\shash\OneDrive\Documents\rag\HHGoa-task2")
from dotenv import load_dotenv
load_dotenv()

import httpx
from pipeline.harness import run_text_pipeline
from analytics.latency import LatencyTracker

# Selected fast, low-cost OpenAI model for RAG answer generation
OPENAI_MODEL = os.getenv("OPENAI_BENCHMARK_MODEL", "gpt-4o-mini")
OPENAI_URL = "https://api.openai.com/v1"

# Read key securely from OPENAI_API_KEY in .env without logging it
api_key = os.getenv("OPENAI_API_KEY", "").strip()

SEP = "=" * 70

print(SEP)
print("OPENAI BENCHMARK PROBE")
print(SEP)
print(f"Target Endpoint: {OPENAI_URL}")
print(f"Target Model   : {OPENAI_MODEL}")
print(f"API Key Present: {bool(api_key and api_key != 'your_openai_api_key_here')}")
print()

if not api_key or api_key == "your_openai_api_key_here":
    print("STATUS: NO VALID OPENAI API KEY FOUND IN .env")
    print("To run this benchmark, add your OpenAI API key to .env as OPENAI_API_KEY=<your_key>")
    sys.exit(0)

# Probe single completion first
headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
payload = {
    "model": OPENAI_MODEL,
    "messages": [
        {"role": "system", "content": "You are a concise factual assistant."},
        {"role": "user", "content": "Say hello."},
    ],
    "max_tokens": 10,
    "temperature": 0.0,
}

print("Testing OpenAI API Connectivity...")
t0 = time.perf_counter()
try:
    r = httpx.post(f"{OPENAI_URL}/chat/completions", headers=headers, json=payload, timeout=10)
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        print(f"OpenAI API error {r.status_code}: {r.json().get('error', {}).get('message', r.text)}")
        sys.exit(1)
    print(f"OpenAI API probe successful! Connectivity latency: {ms:.1f}ms")
except Exception as e:
    print(f"OpenAI connection failed: {e}")
    sys.exit(1)

# Run benchmark using OpenAI for LLM generation
print()
print(SEP)
print(f"Running 10 Benchmark Queries via OpenAI ({OPENAI_MODEL})...")
print(SEP)

# Temporarily override LLM env vars in-process for pipeline run
os.environ["HHG_LLM_URL"] = OPENAI_URL
os.environ["HHG_LLM_MODEL"] = OPENAI_MODEL
os.environ["HHG_LLM_KEY"] = api_key

# Reset answer cache and http client so fresh OpenAI calls are made
from pipeline.answer import _answer_cache, _http_client
_answer_cache.clear()

from pipeline.answer import _call_llm
# Ensure connection pool is initialized with OpenAI URL headers
import pipeline.answer
pipeline.answer._http_client = None

queries = [
    "what is machine learning",
    "what is the speed of light in vacuum",
    "how does the immune system work",
    "when did the first world war start",
    "who discovered penicillin",
    "what is the capital of Japan",
    "what causes earthquakes",
    "how does photosynthesis work",
    "how does a vaccine work",
    "what is inflation in economics",
]

tracker = LatencyTracker()

for i, q in enumerate(queries, 1):
    result = run_text_pipeline(q, k=5)
    tracker.record(result.latency)
    total = result.latency.get("total_ms", 0)
    llm_t = result.latency.get("llm_ms", 0)
    print(f"  [{i:2d}/10] Total: {total:6.1f}ms | LLM: {llm_t:6.1f}ms | Query: {q}")

print()
print(SEP)
print("OPENAI LATENCY REPORT")
print(SEP)
print(tracker.report())

# Save report
report_data = {
    "provider": "OpenAI",
    "model": OPENAI_MODEL,
    "n": tracker.n(),
    **tracker.to_dict(),
}
with open("benchmark_openai.json", "w", encoding="utf-8") as f:
    json.dumps(report_data, indent=2)
print("Report saved to benchmark_openai.json")
