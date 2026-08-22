#!/usr/bin/env python3
"""
diag_voice.py
Diagnostic: compare /ask (text) vs /ask/voice (STT -> text) retrieval paths.
Shows exactly what transcript STT produces, what retrieval returns for each query,
and whether the pipeline stages differ.
"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"c:\Users\shash\OneDrive\Documents\rag\HHGoa-task2")
from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.WARNING)

from pipeline.stt import transcribe
from pipeline.retriever import retrieve_context_string
from pipeline.answer import _answer_cache
from pipeline.harness import run_text_pipeline

SEP = "=" * 70

# ---- STT ----
print(SEP)
print("STT Step")
print(SEP)
with open("test_speech.wav", "rb") as f:
    audio_bytes = f.read()

transcript = transcribe(audio_bytes)
print(f"Raw STT transcript    : {repr(transcript)}")
transcript_clean = transcript.strip() if transcript else ""
print(f"Stripped transcript   : {repr(transcript_clean)}")

TEXT_QUERY = "What is machine learning?"
print()
print(SEP)
print(f"Text /ask query       : {repr(TEXT_QUERY)}")
print(f"Voice /ask/voice query: {repr(transcript_clean)}")
print(SEP)
print()

# ---- Retrieval comparison ----
print("--- Retrieval: TEXT query ---")
ctx_text, src_text = retrieve_context_string(TEXT_QUERY, k=5)
for i, s in enumerate(src_text, 1):
    sim = s.get("similarity", 0)
    txt = s.get("text", "")[:100]
    print(f"  [{i}] sim={sim:.4f}  text: {repr(txt)}")

print()
print("--- Retrieval: VOICE/STT transcript ---")
ctx_voice, src_voice = retrieve_context_string(transcript_clean, k=5)
for i, s in enumerate(src_voice, 1):
    sim = s.get("similarity", 0)
    txt = s.get("text", "")[:100]
    print(f"  [{i}] sim={sim:.4f}  text: {repr(txt)}")

# ---- Full pipeline comparison ----
print()
print(SEP)
print("Full run_text_pipeline: TEXT query")
print(SEP)
_answer_cache.clear()
r_text = run_text_pipeline(TEXT_QUERY, k=5)
print(f"  grounded : {r_text.grounded}")
print(f"  guardrail: {r_text.guardrail_triggered}")
print(f"  answer   : {r_text.answer[:200]}")
print(f"  sources  : {len(r_text.sources)}")

print()
print(SEP)
print("Full run_text_pipeline: VOICE/STT transcript")
print(SEP)
_answer_cache.clear()
r_voice = run_text_pipeline(transcript_clean, k=5)
print(f"  grounded : {r_voice.grounded}")
print(f"  guardrail: {r_voice.guardrail_triggered}")
print(f"  answer   : {r_voice.answer[:200]}")
print(f"  sources  : {len(r_voice.sources)}")

print()
print(SEP)
print("COMPARISON SUMMARY")
print(SEP)
print(f"Text query             : {repr(TEXT_QUERY)}")
print(f"STT transcript         : {repr(transcript_clean)}")
print(f"Queries match exactly  : {TEXT_QUERY == transcript_clean}")
print(f"Text grounded          : {r_text.grounded}")
print(f"Voice grounded         : {r_voice.grounded}")
print(f"Text top sim           : {src_text[0].get('similarity', 0) if src_text else 'N/A'}")
print(f"Voice top sim          : {src_voice[0].get('similarity', 0) if src_voice else 'N/A'}")
