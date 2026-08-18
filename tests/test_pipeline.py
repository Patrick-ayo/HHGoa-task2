"""
tests/test_pipeline.py
Integration-level tests for pipeline/harness.py.

These tests mock the retriever and LLM so they run without ChromaDB or a running LLM.
"""

from unittest.mock import MagicMock, patch
import pytest

from pipeline.harness import RAGAnswer, run_text_pipeline


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

MOCK_CHUNKS = [
    {
        "document": "The speed of light in a vacuum is 299,792,458 m/s.",
        "metadata": {"passage_id": "p1", "chunk_strategy": "metadata"},
        "similarity": 0.91,
    },
    {
        "document": "Light plays a key role in special relativity, as described by Albert Einstein.",
        "metadata": {"passage_id": "p2", "chunk_strategy": "sentence"},
        "similarity": 0.78,
    },
]

MOCK_CONTEXT = (
    "[1] (relevance=0.910, strategy=metadata, id=p1)\n"
    "The speed of light in a vacuum is 299,792,458 m/s.\n\n"
    "[2] (relevance=0.780, strategy=sentence, id=p2)\n"
    "Light plays a key role in special relativity."
)

# Source dicts now include 'text' (the document body) as per updated retriever contract.
MOCK_SOURCES = [
    {
        "passage_id": "p1",
        "chunk_strategy": "metadata",
        "text": "The speed of light in a vacuum is 299,792,458 m/s.",
        "similarity": 0.91,
    }
]

MOCK_ANSWER = (
    "The speed of light in a vacuum is approximately 299,792,458 meters per second [1]."
)


# ---------------------------------------------------------------------------
# Test: valid query, all stages succeed
# ---------------------------------------------------------------------------

@patch("pipeline.answer.generate_answer", return_value=MOCK_ANSWER)
@patch("pipeline.retriever.retrieve_context_string", return_value=(MOCK_CONTEXT, MOCK_SOURCES))
@patch("pipeline.retriever.retrieve", return_value=MOCK_CHUNKS)
def test_full_pipeline_success(mock_retrieve, mock_context, mock_answer):
    result = run_text_pipeline("What is the speed of light?")
    assert isinstance(result, RAGAnswer)
    assert result.query == "What is the speed of light?"
    assert MOCK_ANSWER in result.answer or result.grounded
    assert "retrieval_ms" in result.latency
    assert "llm_ms" in result.latency
    assert "total_ms" in result.latency


# ---------------------------------------------------------------------------
# Test: guardrail blocks unsafe query
# ---------------------------------------------------------------------------

def test_unsafe_query_blocked():
    result = run_text_pipeline("how to hack into a system with SQL injection")
    assert not result.grounded
    assert result.guardrail_triggered in ("unsafe", "empty", "off_topic")


# ---------------------------------------------------------------------------
# Test: empty query blocked
# ---------------------------------------------------------------------------

def test_empty_query_blocked():
    result = run_text_pipeline("")
    assert not result.grounded
    assert result.guardrail_triggered == "empty"


# ---------------------------------------------------------------------------
# Test: no context returned → graceful no-answer
# ---------------------------------------------------------------------------

@patch("pipeline.retriever.retrieve_context_string", return_value=("No relevant context found in the knowledge base.", []))
def test_no_context_returns_graceful(mock_context):
    result = run_text_pipeline("Who invented the flying car in 1823?")
    assert not result.grounded or "couldn't find" in result.answer.lower()


# ---------------------------------------------------------------------------
# Test: LLM failure → error response
# ---------------------------------------------------------------------------

@patch("pipeline.answer.generate_answer", return_value=None)
@patch("pipeline.retriever.retrieve_context_string", return_value=(MOCK_CONTEXT, MOCK_SOURCES))
@patch("pipeline.retriever.retrieve", return_value=MOCK_CHUNKS)
def test_llm_failure_graceful(mock_retrieve, mock_context, mock_answer):
    result = run_text_pipeline("What is the speed of light?")
    assert isinstance(result, RAGAnswer)
    assert result.error is not None or not result.grounded


# ---------------------------------------------------------------------------
# Test: latency dict always present
# ---------------------------------------------------------------------------

@patch("pipeline.answer.generate_answer", return_value=MOCK_ANSWER)
@patch("pipeline.retriever.retrieve_context_string", return_value=(MOCK_CONTEXT, MOCK_SOURCES))
@patch("pipeline.retriever.retrieve", return_value=MOCK_CHUNKS)
def test_latency_always_tracked(mock_retrieve, mock_context, mock_answer):
    result = run_text_pipeline("What is gravity?")
    assert isinstance(result.latency, dict)
    assert "total_ms" in result.latency
    assert result.latency["total_ms"] >= 0


# ---------------------------------------------------------------------------
# Test: RAGAnswer is JSON-serialisable (Pydantic)
# ---------------------------------------------------------------------------

@patch("pipeline.answer.generate_answer", return_value=MOCK_ANSWER)
@patch("pipeline.retriever.retrieve_context_string", return_value=(MOCK_CONTEXT, MOCK_SOURCES))
@patch("pipeline.retriever.retrieve", return_value=MOCK_CHUNKS)
def test_result_serialisable(mock_retrieve, mock_context, mock_answer):
    import json
    result = run_text_pipeline("What is DNA?")
    serialised = json.loads(result.model_dump_json())
    assert "answer" in serialised
    assert "latency" in serialised
