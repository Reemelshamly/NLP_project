"""Conditional routing after answer evaluation."""

from typing import Any, Dict


HUMAN_APPROVAL_ROUTE = "human_approval"
ANSWER_RETRY_ROUTE = "answer_retry"
ANSWER_ABSTAIN_ROUTE = "answer_abstain"


def route_answer_evaluation(
    state: Dict[str, Any],
    max_retries: int = 2,
) -> str:
    """Choose the next step based on answer evaluation results."""

    if not isinstance(state, dict):
        raise TypeError("state must be a dictionary.")

    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer.")

    evaluation = state.get("answer_evaluation")

    if not isinstance(evaluation, dict):
        raise ValueError("state must contain answer_evaluation.")

    passed = evaluation.get("passed")
    should_abstain = evaluation.get("should_abstain")

    if not isinstance(passed, bool):
        raise ValueError("evaluation must contain boolean passed.")

    if not isinstance(should_abstain, bool):
        raise ValueError(
            "evaluation must contain boolean should_abstain."
        )

    retry_count = state.get("answer_retry_count", 0)

    if (
        not isinstance(retry_count, int)
        or isinstance(retry_count, bool)
        or retry_count < 0
    ):
        raise ValueError(
            "answer_retry_count must be a non-negative integer."
        )

    if should_abstain:
        return ANSWER_ABSTAIN_ROUTE

    if passed:
        return HUMAN_APPROVAL_ROUTE

    if retry_count < max_retries:
        return ANSWER_RETRY_ROUTE

    return ANSWER_ABSTAIN_ROUTE