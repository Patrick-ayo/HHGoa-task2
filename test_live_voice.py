#!/usr/bin/env python3
"""
test_live_voice.py
Compare live /ask (text) vs /ask/voice (audio -> STT -> same pipeline).
"""
import sys, httpx, json
sys.stdout.reconfigure(encoding="utf-8")

SEP = "=" * 70

print(SEP)
print("POST /ask (text): 'What is machine learning?'")
print(SEP)
r1 = httpx.post("http://127.0.0.1:8000/ask", json={"query": "What is machine learning?", "k": 5}, timeout=30)
d1 = r1.json()
print(f"Grounded : {d1['grounded']}")
print(f"Guardrail: {d1.get('guardrail_triggered')}")
print(f"Answer   : {d1['answer'][:250]}")
if d1.get("sources"):
    print(f"Top src  : sim={d1['sources'][0].get('similarity', '?'):.4f}  {d1['sources'][0].get('text','')[:80]}")

print()
print(SEP)
print("POST /ask/voice (audio -> STT -> same pipeline)")
print(SEP)
with open("test_speech.wav", "rb") as f:
    wav = f.read()
r2 = httpx.post(
    "http://127.0.0.1:8000/ask/voice?k=5",
    files={"file": ("test_speech.wav", wav, "audio/wav")},
    timeout=60,
)
d2 = r2.json()
print(f"Transcript: {repr(d2.get('transcript'))}")
print(f"Grounded  : {d2['grounded']}")
print(f"Guardrail : {d2.get('guardrail_triggered')}")
print(f"Answer    : {d2['answer'][:250]}")
if d2.get("sources"):
    print(f"Top src   : sim={d2['sources'][0].get('similarity', 0):.4f}  {d2['sources'][0].get('text','')[:80]}")
print(f"Latency   :\n{json.dumps(d2.get('latency'), indent=2)}")

print()
print(SEP)
print("COMPARISON")
print(SEP)
print(f"Text grounded   : {d1['grounded']}")
print(f"Voice grounded  : {d2['grounded']}")
print(f"Both grounded   : {d1['grounded'] and d2['grounded']}")
print(f"STT transcript  : {repr(d2.get('transcript'))}")
src1 = d1['sources'][0].get('text','')[:80] if d1.get('sources') else ''
src2 = d2['sources'][0].get('text','')[:80] if d2.get('sources') else ''
print(f"Text top src    : {repr(src1)}")
print(f"Voice top src   : {repr(src2)}")
print(f"Same top source : {src1 == src2}")
