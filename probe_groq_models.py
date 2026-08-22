#!/usr/bin/env python3
"""probe_groq_models.py - Probe all available Groq models for actual RAG-context latency."""
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\shash\OneDrive\Documents\rag\HHGoa-task2")
from dotenv import load_dotenv
load_dotenv()

import httpx

base_url = "https://api.groq.com/openai/v1"
key = os.getenv("HHG_LLM_KEY", "")
headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

# Short representative RAG context (simulate real pipeline context)
CONTEXT = """[1] Machine learning is a method of data analysis that automates analytical model building.
[2] Deep learning is a subset of machine learning in artificial intelligence that has networks capable of learning unsupervised from data.
[3] Supervised learning is the machine learning task of learning a function that maps an input to an output based on example input-output pairs."""

QUESTION = "What is machine learning?"
SYSTEM = "Answer concisely from the context passages only. Cite passage numbers. Max 80 words."
USER_MSG = f"Context:\n{CONTEXT}\n\nQuestion: {QUESTION}\n\nAnswer:"

available_models = [
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "groq/compound",
    "groq/compound-mini",
    "allam-2-7b",
]

print(f"{'Model':<40s}  {'max_t=80':>10s}  {'max_t=150':>10s}  status")
print("-" * 80)

for model in available_models:
    results = []
    ok = True
    for max_tok in [80, 150]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_MSG},
            ],
            "max_tokens": max_tok,
            "temperature": 0.0,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=15)
            ms = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                results.append(f"{ms:8.1f}ms")
            else:
                results.append(f"ERR {r.status_code}")
                ok = False
                break
        except Exception as e:
            results.append("TIMEOUT")
            ok = False
            break

    row = "  ".join(results)
    print(f"  {model:<40s}  {row}")
