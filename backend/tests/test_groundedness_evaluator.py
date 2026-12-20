import json

import pytest

from backend.app.evaluation.groundedness_evaluator import (
    GroundednessEvaluator,
)


class MockLLM:
    def __init__(self, response):
        self.response = response

    def generate(self, messages):
        return self.response


def make_evaluator(claims):
    response = json.dumps({"claims": claims})
    return GroundednessEvaluator(MockLLM(response))


@pytest.fixture
def chunks():
    return [
        {
            "text": "RAG combines retrieval with text generation.",
            "metadata": {"document_name": "RAG Overview", "page_number": 1},
        }
    ]


def test_all_claims_supported(chunks):
    evaluator = make_evaluator(
        [
            {
                "claim": "RAG combines retrieval with generation.",
                "verdict": "supported",
                "supporting_chunk_indices": [0],
                "reason": "Directly stated in the source.",
            }
        ]
    )

    result = evaluator.evaluate_answer("What is RAG?", "RAG combines retrieval with generation.", chunks)

    assert result["groundedness_score"] == 1.0
    assert result["groundedness_passed"] is True
    assert result["supported_claims"] == 1


def test_partial_and_unsupported_claims(chunks):
    evaluator = make_evaluator(
        [
            {
                "claim": "RAG combines retrieval with generation.",
                "verdict": "supported",
                "supporting_chunk_indices": [0],
                "reason": "Supported.",
            },
            {
                "claim": "RAG always uses a particular database.",
                "verdict": "unsupported",
                "supporting_chunk_indices": [],
                "reason": "Not mentioned in the source.",
            },
        ]
    )

    result = evaluator.evaluate_answer("What is RAG?", "RAG uses retrieval and a database.", chunks)

    assert result["groundedness_score"] == 0.5
    assert result["unsupported_claims_count"] == 1
    assert result["groundedness_passed"] is False


def test_partial_support_gets_half_credit(chunks):
    evaluator = make_evaluator(
        [
            {
                "claim": "RAG combines retrieval with generation.",
                "verdict": "partially_supported",
                "supporting_chunk_indices": [0],
                "reason": "Only part of the claim is supported.",
            }
        ]
    )

    result = evaluator.evaluate_answer("What is RAG?", "RAG combines retrieval with generation.", chunks)

    assert result["groundedness_score"] == 0.5
    assert result["partially_supported_claims"] == 1


def test_no_factual_claims_is_not_applicable(chunks):
    evaluator = make_evaluator([])

    result = evaluator.evaluate_answer(
        "What is the capital of Japan?",
        "The supplied documents do not contain that information.",
        chunks,
    )

    assert result["groundedness_applicable"] is False
    assert result["groundedness_score"] is None
    assert result["groundedness_passed"] is None


def test_invalid_chunk_reference_is_rejected(chunks):
    evaluator = make_evaluator(
        [
            {
                "claim": "A claim.",
                "verdict": "supported",
                "supporting_chunk_indices": [5],
                "reason": "Invalid source reference.",
            }
        ]
    )

    with pytest.raises(ValueError, match="invalid chunk index"):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)


def test_invalid_verdict_is_rejected(chunks):
    evaluator = make_evaluator(
        [
            {
                "claim": "A claim.",
                "verdict": "maybe",
                "supporting_chunk_indices": [],
                "reason": "Invalid verdict.",
            }
        ]
    )

    with pytest.raises(ValueError, match="invalid verdict"):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        GroundednessEvaluator(MockLLM("{}"), groundedness_threshold=1.5)