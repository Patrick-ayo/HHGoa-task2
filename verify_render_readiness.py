#!/usr/bin/env python3
"""
verify_render_readiness.py
Comprehensive verification script for Render deployment readiness.
Tests:
  1. GET /health (service status, vector DB total docs = 44,650, STT provider info)
  2. GET / (Frontend SPA serving, app.js, styles.css)
  3. POST /ask (Text RAG query -> grounded text answer + sources)
  4. POST /ask/voice (Audio file upload -> Sarvam STT -> grounded text answer + sources)
"""
import sys, os, urllib.request, json, httpx
sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = "http://127.0.0.1:8000"
SEP = "=" * 70

print(SEP)
print("RENDER DEPLOYMENT READINESS VERIFICATION")
print(SEP)

# 1. Test /health
print("\n--- 1. Testing GET /health ---")
req = urllib.request.Request(f"{BASE_URL}/health")
with urllib.request.urlopen(req) as r:
    h_data = json.loads(r.read().decode("utf-8"))
    status = h_data.get("status")
    healthy = h_data.get("rag", {}).get("healthy")
    docs = h_data.get("rag", {}).get("total_documents")
    stt_prov = h_data.get("stt", {}).get("provider")
    stt_model = h_data.get("stt", {}).get("model")
    stt_key = h_data.get("stt", {}).get("has_api_key")

    print(f"  Service Status     : {status}")
    print(f"  Vector DB Healthy  : {healthy}")
    print(f"  Total Chunks In DB : {docs}")
    print(f"  STT Provider       : {stt_prov} (model={stt_model}, has_key={stt_key})")

    assert status == "ok", "Health status not ok"
    assert healthy is True, "Vector DB not healthy"
    assert docs == 44650, f"Expected 44,650 chunks, got {docs}"
    assert stt_key is True, "Sarvam API key missing"
    print("  RESULT: PASS")

# 2. Test Frontend SPA serving
print("\n--- 2. Testing Static Frontend Serving ---")
with urllib.request.urlopen(f"{BASE_URL}/") as r:
    html = r.read().decode("utf-8")
    assert "Odysseus AI | Voice RAG Workspace" in html or "app" in html, "index.html missing"
    print("  GET /               : PASS (HTML served)")

with urllib.request.urlopen(f"{BASE_URL}/app.js?v=3") as r:
    js = r.read().decode("utf-8")
    assert "renderComposer" in js or "app" in js, "app.js missing"
    print("  GET /app.js?v=3     : PASS (JS served)")

with urllib.request.urlopen(f"{BASE_URL}/styles.css?v=3") as r:
    css = r.read().decode("utf-8")
    print("  GET /styles.css?v=3 : PASS (CSS served)")
print("  RESULT: PASS")

# 3. Test POST /ask (Text RAG)
print("\n--- 3. Testing POST /ask (Text Query RAG) ---")
payload = json.dumps({"query": "who discovered penicillin?", "k": 5}).encode("utf-8")
req = urllib.request.Request(f"{BASE_URL}/ask", data=payload, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    ask_data = json.loads(r.read().decode("utf-8"))
    answer = ask_data.get("answer", "")
    grounded = ask_data.get("grounded")
    sources = ask_data.get("sources", [])
    total_ms = ask_data.get("latency", {}).get("total_ms")

    print(f"  Grounded   : {grounded}")
    print(f"  Answer     : {repr(answer[:120])}...")
    print(f"  Sources    : {len(sources)} passages retrieved")
    print(f"  Total ms   : {total_ms} ms")

    assert grounded is True, "Text RAG answer not grounded"
    assert len(sources) > 0, "No sources returned"
    print("  RESULT: PASS")

# 4. Test POST /ask/voice (Audio Upload RAG)
print("\n--- 4. Testing POST /ask/voice (Audio File Upload RAG) ---")
with open("test_speech.wav", "rb") as f:
    wav_bytes = f.read()

r_voice = httpx.post(f"{BASE_URL}/ask/voice?k=5", files={"file": ("test_speech.wav", wav_bytes, "audio/wav")}, timeout=60)
assert r_voice.status_code == 200, f"ask/voice HTTP {r_voice.status_code}"
v_data = r_voice.json()
transcript = v_data.get("transcript")
v_answer = v_data.get("answer")
v_grounded = v_data.get("grounded")
v_sources = v_data.get("sources", [])

print(f"  Transcript : {repr(transcript)}")
print(f"  Grounded   : {v_grounded}")
print(f"  Answer     : {repr(v_answer[:120])}...")
print(f"  Sources    : {len(v_sources)} passages retrieved")

assert transcript is not None and len(transcript.strip()) > 0, "Transcript empty"
assert v_grounded is True, "Voice RAG answer not grounded"
assert len(v_sources) > 0, "No sources returned"
print("  RESULT: PASS")

print("\n" + SEP)
print("ALL RENDER READINESS CHECKS PASSED 100%!")
print(SEP)
