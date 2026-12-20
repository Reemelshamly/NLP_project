"""LangGraph-compatible answer retry node."""

from typing import Any, Dict


def create_answer_retry_node(
    generator: Any,
    max_retries: int = 2,
    *,
    rewriter: Any = None,
    retriever: Any = None,
    grader: Any = None,
    top_k: int = 5,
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

    retry_components = (rewriter, retriever, grader)
    if any(component is not None for component in retry_components):
        if not all(component is not None for component in retry_components):
            raise ValueError(
                "rewriter, retriever, and grader must be provided together."
            )
        if not callable(getattr(rewriter, "rewrite_query", None)):
            raise ValueError("rewriter must provide rewrite_query().")
        if not callable(getattr(retriever, "retrieve", None)):
            raise ValueError("retriever must provide retrieve().")
        if not callable(getattr(grader, "grade_documents", None)):
            raise ValueError("grader must provide grade_documents().")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

    def answer_retry_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        retry_count = state.get("answer_retry_count", 0)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        chunks = state.get("relevant_chunks", [])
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

        original_query = state.get("original_query", query.strip())
        if not isinstance(original_query, str) or not original_query.strip():
            raise ValueError("original_query must be a non-empty string.")
        result_state = {}

        if retriever is not None:
            notebook_id = state.get("notebook_id")
            if not isinstance(notebook_id, str) or not notebook_id.strip():
                raise ValueError(
                    "state must contain a non-empty notebook_id."
                )

            evaluation = state.get("answer_evaluation", {})
            if not isinstance(evaluation, dict):
                raise TypeError("answer_evaluation must be a dictionary.")
            explanation = evaluation.get("explanation", "")
            unsupported_claims = evaluation.get("unsupported_claims", [])
            if not isinstance(explanation, str):
                raise TypeError("Evaluation explanation must be a string.")
            if not isinstance(unsupported_claims, list) or not all(
                isinstance(claim, str) for claim in unsupported_claims
            ):
                raise TypeError("unsupported_claims must be a list of strings.")

            rewrite_input = (
                f"Question: {original_query.strip()}\n"
                f"Previous search query: {query.strip()}\n"
                f"Evaluation feedback: {explanation.strip()}\n"
                "Search for supporting evidence addressing the question. "
                "Do not change the question's meaning."
            )
            if unsupported_claims:
                rewrite_input += (
                    "\nUnsupported claims to avoid: "
                    + "; ".join(unsupported_claims)
                )

            refined_query = rewriter.rewrite_query(rewrite_input)
            if not isinstance(refined_query, str) or not refined_query.strip():
                raise ValueError("Rewriter returned an invalid query.")
            refined_query = refined_query.strip()

            retrieve_arguments = {
                "notebook_id": notebook_id.strip(),
                "query": refined_query,
                "top_k": top_k,
            }
            selected_document_names = state.get("selected_document_names")
            if selected_document_names is not None:
                retrieve_arguments["document_names"] = selected_document_names
            retrieved_chunks = retriever.retrieve(**retrieve_arguments)
            if not isinstance(retrieved_chunks, list):
                raise TypeError("retriever.retrieve() must return a list.")
            for index, chunk in enumerate(retrieved_chunks):
                if (
                    not isinstance(chunk, dict)
                    or not isinstance(chunk.get("text"), str)
                    or not chunk["text"].strip()
                ):
                    raise ValueError(
                        f"Invalid retrieved chunk at index {index}."
                    )

            grading = grader.grade_documents(
                query=original_query.strip(),
                documents=retrieved_chunks,
            )
            if not isinstance(grading, dict):
                raise TypeError("grader must return a dictionary.")
            chunks = grading.get("relevant_chunks")
            irrelevant_chunks = grading.get("irrelevant_chunks")
            if not isinstance(chunks, list) or not isinstance(
                irrelevant_chunks, list
            ):
                raise ValueError(
                    "Grader must return relevant_chunks and irrelevant_chunks."
                )
            result_state = {
                "query": refined_query,
                "original_query": original_query.strip(),
                "retrieved_chunks": retrieved_chunks,
                "relevant_chunks": chunks,
                "irrelevant_chunks": irrelevant_chunks,
                "needs_rewrite": not bool(chunks),
                "refined_query": refined_query,
            }

        answer = generator.generate_answer(
            question=original_query.strip(),
            chunks=chunks,
        )

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Generator must return a non-empty answer.")

        return {
            **result_state,
            "answer": answer.strip(),
            "answer_retry_count": retry_count + 1,
            "answer_retry_status": "retried",
        }

    return answer_retry_node