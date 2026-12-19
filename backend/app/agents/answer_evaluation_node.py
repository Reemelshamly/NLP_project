
"""LangGraph-compatible answer evaluation node."""

from typing import Any, Dict


def create_answer_evaluation_node(evaluator: Any):
    """
    Create a node that evaluates generated answers against document context.

    Expected state:
        query
        answer
        relevant_chunks

    Returns:
        answer_evaluation
        answer_evaluation_status
    """

    if not callable(getattr(evaluator, "evaluate_answer", None)):
        raise ValueError(
            "evaluator must provide a callable evaluate_answer() method."
        )

    def answer_evaluation_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        answer = state.get("answer")
        chunks = state.get("relevant_chunks", [])

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("state must contain a non-empty answer.")

        if not isinstance(chunks, list):
            raise TypeError("relevant_chunks must be a list.")

        evaluation = evaluator.evaluate_answer(
            question=query.strip(),
            answer=answer.strip(),
            chunks=chunks,
        )

        if not isinstance(evaluation, dict):
            raise TypeError("evaluator must return a dictionary.")

        if not isinstance(evaluation.get("passed"), bool):
            raise ValueError("Evaluation must contain boolean passed.")

        if not isinstance(evaluation.get("should_abstain"), bool):
            raise ValueError(
                "Evaluation must contain boolean should_abstain."
            )

        return {
            "answer_evaluation": evaluation,
            "answer_evaluation_status": (
                "passed" if evaluation["passed"] else "failed"
            ),
        }

    return answer_evaluation_node
