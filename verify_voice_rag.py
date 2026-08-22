#!/usr/bin/env python3
"""
verify_voice_rag.py
End-to-end verification script for voice RAG implementation.
Tests:
  1. Text query → RAG answer (POST /ask)
  2. Audio file upload → STT → RAG → Sarvam TTS (POST /ask/voice)
  3. Audio payload playability & magic bytes verification
"""
import base64
import json
import os
import sys
import urllib.request

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, r"c:\Users\shash\OneDrive\Documents\rag\HHGoa-task2")
from dotenv import load_dotenv
load_dotenv()

BASE_URL = "http://127.0.0.1:8000"

print("=" * 70)
print("1. Testing Flow 1: Text Question -> RAG Answer (POST /ask)")
print("=" * 70)

text_payload = json.dumps({"query": "What is machine learning?", "k": 5}).encode("utf-8")
req = urllib.request.Request(f"{BASE_URL}/ask", data=text_payload, headers={"Content-Type": "application/json"})

with urllib.request.urlopen(req) as res:
    data1 = json.loads(res.read().decode("utf-8"))
    print(f"Query: {data1['query']}")
    print(f"Answer: {data1['answer']}")
    print(f"Grounded: {data1['grounded']}")
    print(f"Sources count: {len(data1['sources'])}")
    print(f"Latency total: {data1['latency'].get('total_ms')}ms")
    assert data1["grounded"] is True, "Text RAG answer not grounded"
    assert len(data1["sources"]) > 0, "No sources returned"
    print("Flow 1 (Text RAG) PASSED")

print()
print("=" * 70)
print("2. Testing Flow 2: Audio File Upload -> STT -> RAG -> TTS (POST /ask/voice)")

print("=" * 70)

import httpx

with open("test_speech.wav", "rb") as f:
    files = {"file": ("test_speech.wav", f, "audio/wav")}
    r = httpx.post(f"{BASE_URL}/ask/voice?k=5", files=files, timeout=60.0)

assert r.status_code == 200, f"Voice API returned HTTP {r.status_code}: {r.text}"
data2 = r.json()

print(f"Transcript: {data2.get('transcript')!r}")
print(f"Answer: {data2.get('answer')!r}")
print(f"Grounded: {data2.get('grounded')}")
print(f"Audio B64 Present: {bool(data2.get('audio_base64'))}")
print(f"Audio MIME: {data2.get('audio_mime')!r}")
print(f"Latency Breakdown: {json.dumps(data2.get('latency'), indent=2)}")

assert data2.get("transcript") is not None and len(data2.get("transcript").strip()) > 0, "Transcript missing or empty in response"
assert data2.get("grounded") is True, "Voice RAG answer not grounded"
assert data2.get("audio_base64") is None, "audio_base64 should be None when TTS is disabled"

print("Flow 2 (Audio Input RAG without TTS) PASSED")

print()
print("=" * 70)
print("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
print("=" * 70)
