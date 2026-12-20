import pytest

from backend.app.evaluation.faithfulness_evaluator import (
    evaluate_faithfulness
)


def valid_result():
    return {
        "faithfulness_score": 0.95,
        "is_faithful": True,
        "hallucination_detected": False,
        "unsupported_claims": [],
        "should_abstain": False,
        "passed": True
    }


def test_evaluate_faithfulness_success():
    result = evaluate_faithfulness(valid_result())

    assert result["faithfulness_score"] == 0.95
    assert result["is_faithful"] is True
    assert result["hallucination_detected"] is False
    assert result["faithfulness_passed"] is True


def test_evaluate_faithfulness_detects_unsupported_claims():
    evaluation = valid_result()
    evaluation["unsupported_claims"] = ["Claim not found in context."]

    result = evaluate_faithfulness(evaluation)

    assert result["faithfulness_passed"] is False
    assert result["unsupported_claims"] == [
        "Claim not found in context."
    ]


def test_evaluate_faithfulness_fails_when_not_faithful():
    evaluation = valid_result()
    evaluation["is_faithful"] = False

    result = evaluate_faithfulness(evaluation)

    assert result["faithfulness_passed"] is False


def test_evaluate_faithfulness_fails_when_abstention_required():
    evaluation = valid_result()
    evaluation["should_abstain"] = True

    result = evaluate_faithfulness(evaluation)

    assert result["faithfulness_passed"] is False


def test_evaluate_faithfulness_invalid_input_type():
    with pytest.raises(TypeError):
        evaluate_faithfulness("invalid")


def test_evaluate_faithfulness_missing_fields():
    with pytest.raises(ValueError):
        evaluate_faithfulness({"faithfulness_score": 0.9})