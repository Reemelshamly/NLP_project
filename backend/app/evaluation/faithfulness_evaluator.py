
"""Faithfulness and hallucination evaluation metrics."""


def evaluate_faithfulness(evaluation_result: dict) -> dict:
    """
    Extract faithfulness metrics from an AnswerEvaluator result.
    """

    if not isinstance(evaluation_result, dict):
        raise TypeError("evaluation_result must be a dictionary")

    required_fields = {
        "faithfulness_score",
        "is_faithful",
        "hallucination_detected",
        "unsupported_claims",
        "should_abstain",
        "passed"
    }

    if not required_fields.issubset(evaluation_result):
        raise ValueError(
            "evaluation_result is missing required fields"
        )

    return {
        "faithfulness_score": evaluation_result["faithfulness_score"],
        "is_faithful": evaluation_result["is_faithful"],
        "hallucination_detected": evaluation_result[
            "hallucination_detected"
        ],
        "unsupported_claims": evaluation_result["unsupported_claims"],
        "should_abstain": evaluation_result["should_abstain"],
        "faithfulness_passed": (
            evaluation_result["is_faithful"]
            and not evaluation_result["unsupported_claims"]
            and not evaluation_result["should_abstain"]
        )
    }
