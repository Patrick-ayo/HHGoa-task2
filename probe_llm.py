#!/usr/bin/env python3
"""probe_llm.py - Benchmark bare LLM call latency and check available Groq models."""
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\shash\OneDrive\Documents\rag\HHGoa-task2")
from dotenv import load_dotenv
load_dotenv()

import httpx

base_url = os.getenv("HHG_LLM_URL", "").rstrip("/")
model = os.getenv("HHG_LLM_MODEL", "")
key = os.getenv("HHG_LLM_KEY", "")
max_tokens = os.getenv("HHG_MAX_TOKENS", "300")
temp = os.getenv("HHG_TEMPERATURE", "0.1")

print(f"LLM URL   : {base_url}")
print(f"LLM Model : {model}")
print(f"Max Tokens: {max_tokens}")
print(f"Temp      : {temp}")
print()

headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

# 1. Fetch available models
print("=== Available Models ===")
try:
    r = httpx.get(f"{base_url}/models", headers=headers, timeout=10)
    if r.status_code == 200:
        models = r.json().get("data", [])
        for m in models[:20]:
            mid = m.get("id", "?")
            print(f"  {mid}")
    else:
        print(f"  Error {r.status_code}: {r.text[:200]}")
except Exception as e:
    print(f"  Failed: {e}")

print()
print("=== LLM Latency Probe ===")
test_msgs = [{"role": "user", "content": "Say the word yes."}]

# Test tiny output (warmup network path)
for tok in [5, 50, 150]:
    payload = {
        "model": model,
        "messages": test_msgs,
        "max_tokens": tok,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=15)
    ms = (time.perf_counter() - t0) * 1000
    status = r.status_code
    reply_preview = ""
    if status == 200:
        reply_preview = r.json()["choices"][0]["message"]["content"][:40]
    elif status == 404:
        reply_preview = "MODEL NOT FOUND"
    else:
        reply_preview = r.text[:80]
    print(f"  max_tokens={tok:<4d}  {ms:6.1f}ms  [{status}]  reply={repr(reply_preview)}")

# 2. Probe fast Groq models if current is 404
print()
print("=== Probing Fast Groq Models ===")
fast_models = [
    "llama-3.1-8b-instant",
    "llama3-8b-8192",
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "gemma-7b-it",
    "gemma2-9b-it",
]
for m in fast_models:
    payload = {
        "model": m,
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "max_tokens": 20,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=10)
    ms = (time.perf_counter() - t0) * 1000
    status = r.status_code
    reply = ""
    if status == 200:
        reply = r.json()["choices"][0]["message"]["content"][:30]
    else:
        reply = r.text[:60]
    print(f"  {m:<35s}  {ms:6.1f}ms  [{status}]  {repr(reply)}")
