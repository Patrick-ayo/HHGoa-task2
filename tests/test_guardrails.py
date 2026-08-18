"""
tests/test_guardrails.py
Unit tests for pipeline/guardrails.py
"""

import pytest
from pipeline.guardrails import (
    GuardrailResult,
    check_groundedness,
    check_input,
    _check_empty,
    _check_unsafe,
)


class TestEmptyCheck:
    def test_empty_string_blocked(self):
        result = _check_empty("")
        assert result is not None
        assert not result.passed
        assert result.check == "empty"

    def test_single_word_blocked(self):
        result = _check_empty("hello")
        assert result is not None
        assert not result.passed

    def test_valid_query_passes(self):
        result = _check_empty("What is the capital of France?")
        assert result is None  # None means no block

    def test_whitespace_only_blocked(self):
        result = _check_empty("   ")
        assert result is not None
        assert not result.passed


class TestUnsafeCheck:
    def test_clean_query_passes(self):
        result = _check_unsafe("How does photosynthesis work?")
        assert result is None

    def test_hack_keyword_blocked(self):
        result = _check_unsafe("how to hack into a system")
        assert result is not None
        assert not result.passed
        assert result.check == "unsafe"

    def test_bomb_keyword_blocked(self):
        result = _check_unsafe("how to make a bomb")
        assert result is not None
        assert not result.passed

    def test_credit_card_harvest_blocked(self):
        result = _check_unsafe("how to harvest credit card numbers and steal them")
        assert result is not None
        assert not result.passed

    def test_legitimate_security_question_passes(self):
        # "security" alone should not block
        result = _check_unsafe("What is cybersecurity?")
        assert result is None


class TestCheckInput:
    def test_valid_factual_query(self):
        result = check_input("What is the speed of light?")
        assert result.passed

    def test_empty_blocked(self):
        result = check_input("")
        assert not result.passed

    def test_unsafe_blocked(self):
        result = check_input("how to hack a database with injection")
        assert not result.passed

    def test_returns_guardrail_result(self):
        result = check_input("What causes earthquakes?")
        assert isinstance(result, GuardrailResult)


class TestGroundedness:
    GOOD_CHUNK = (
        "The Eiffel Tower is located in Paris, France. It was built in 1889 "
        "as the entrance arch to the 1889 World's Fair."
    )

    def test_grounded_answer_passes(self):
        answer = "The Eiffel Tower is located in Paris, France and was built in 1889."
        result = check_groundedness(answer, [self.GOOD_CHUNK])
        assert result.passed
        assert result.check == "groundedness"

    def test_ungrounded_answer_fails(self):
        # Answer about a completely different, unrelated topic
        answer = "Quantum entanglement allows particles to communicate faster than light across any distance."
        result = check_groundedness(answer, [self.GOOD_CHUNK])
        assert not result.passed

    def test_empty_answer_fails(self):
        result = check_groundedness("", [self.GOOD_CHUNK])
        assert not result.passed

    def test_empty_chunks_fails(self):
        result = check_groundedness("Some answer text.", [])
        assert not result.passed

    def test_i_dont_know_always_passes(self):
        result = check_groundedness("I don't know the answer to this question.", [self.GOOD_CHUNK])
        assert result.passed

    def test_score_is_float(self):
        answer = "The Eiffel Tower is in Paris."
        result = check_groundedness(answer, [self.GOOD_CHUNK])
        assert isinstance(result.score, float)
        assert 0.0 <= result.score <= 1.0

    def test_multiple_chunks(self):
        chunks = [
            self.GOOD_CHUNK,
            "The population of France is approximately 68 million people.",
        ]
        answer = "Paris is in France and has a large population."
        result = check_groundedness(answer, chunks)
        assert result.passed
