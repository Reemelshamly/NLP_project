"""LangGraph-compatible answer retry node."""

from typing import Any, Dict


def create_answer_retry_node(
    generator: Any,
    max_retries: int = 2,
):
    """
    Create a node that regenerates an answer after failed evaluation.

    Expected state:
        query
        relevant_chunks
        answer_retry_count

    Returns:
        answer
        answer_retry_count
        answer_retry_status
    """

    if not callable(getattr(generator, "generate_answer", None)):
        raise ValueError(
            "generator must provide a callable generate_answer() method."
        )

    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer.")

    def answer_retry_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        chunks = state.get("relevant_chunks", [])
        retry_count = state.get("answer_retry_count", 0)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        if not isinstance(chunks, list):
            raise TypeError("relevant_chunks must be a list.")

        if (
            not isinstance(retry_count, int)
            or isinstance(retry_count, bool)
            or retry_count < 0
        ):
            raise ValueError(
                "answer_retry_count must be a non-negative integer."
            )

        if retry_count >= max_retries:
            return {
                "answer_retry_count": retry_count,
                "answer_retry_status": "exhausted",
            }

        answer = generator.generate_answer(
            question=query.strip(),
            chunks=chunks,
        )

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Generator must return a non-empty answer.")

        return {
            "answer": answer.strip(),
            "answer_retry_count": retry_count + 1,
            "answer_retry_status": "retried",
        }

    return answer_retry_node