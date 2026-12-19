"""LangGraph-compatible relevance grading node."""

from typing import Any, Dict


def create_relevance_grader_node(grader: Any):
    """
    Create a node that grades retrieved chunks for relevance.

    Expected state:
        query
        retrieved_chunks

    Returns:
        relevant_chunks
        irrelevant_chunks
        needs_rewrite
        retrieval_grade_status
    """
    if not callable(getattr(grader, "grade_documents", None)):
        raise ValueError(
            "grader must provide a callable grade_documents() method."
        )

    def relevance_grader_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        documents = state.get("retrieved_chunks", [])

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        if not isinstance(documents, list):
            raise TypeError("retrieved_chunks must be a list.")

        result = grader.grade_documents(
            query=query.strip(),
            documents=documents,
        )

        if not isinstance(result, dict):
            raise TypeError("grader must return a dictionary.")

        relevant_chunks = result.get("relevant_chunks")
        irrelevant_chunks = result.get("irrelevant_chunks")
        needs_rewrite = result.get("needs_rewrite")

        if not isinstance(relevant_chunks, list):
            raise ValueError("Grader result must contain relevant_chunks.")

        if not isinstance(irrelevant_chunks, list):
            raise ValueError("Grader result must contain irrelevant_chunks.")

        if not isinstance(needs_rewrite, bool):
            raise ValueError("Grader result must contain boolean needs_rewrite.")

        return {
            "relevant_chunks": relevant_chunks,
            "irrelevant_chunks": irrelevant_chunks,
            "needs_rewrite": needs_rewrite,
            "retrieval_grade_status": (
                "relevant" if relevant_chunks else "no_relevant_chunks"
            ),
        }

    return relevance_grader_node
