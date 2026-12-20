
from typing import Any, Dict


def create_query_rewriter_node(
    rewriter: Any,
    retriever: Any,
    grader: Any,
    top_k: int = 5,
    max_retries: int = 2,
):
    """Create a node that rewrites queries and retries retrieval."""

    if not callable(getattr(rewriter, "rewrite_query", None)):
        raise ValueError("rewriter must provide rewrite_query().")

    if not callable(getattr(retriever, "retrieve", None)):
        raise ValueError("retriever must provide retrieve().")

    if not callable(getattr(grader, "grade_documents", None)):
        raise ValueError("grader must provide grade_documents().")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer.")

    def query_rewriter_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        notebook_id = state.get("notebook_id")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("state must contain a non-empty notebook_id.")

        original_query = state.get("original_query", query.strip())
        retry_count = state.get("retry_count", 0)

        if not isinstance(original_query, str) or not original_query.strip():
            raise ValueError("original_query must be a non-empty string.")

        if (
            not isinstance(retry_count, int)
            or isinstance(retry_count, bool)
            or retry_count < 0
        ):
            raise ValueError("retry_count must be a non-negative integer.")

        needs_rewrite = state.get("needs_rewrite", False)

        if not isinstance(needs_rewrite, bool):
            raise ValueError("needs_rewrite must be a boolean.")

        # No rewriting is needed.
        if not needs_rewrite:
            return {
                "original_query": original_query.strip(),
                "retry_count": retry_count,
                "retry_status": "not_needed",
            }

        # Stop when the retry limit has been reached.
        if retry_count >= max_retries:
            return {
                "original_query": original_query.strip(),
                "retry_count": retry_count,
                "retry_status": "max_retries_reached",
                "retry_exhausted": True,
            }

        rewritten_query = rewriter.rewrite_query(query.strip())

        if (
            not isinstance(rewritten_query, str)
            or not rewritten_query.strip()
        ):
            raise ValueError("Rewriter returned an invalid query.")

        rewritten_query = rewritten_query.strip()

        if rewritten_query == query.strip():
            return {
                "original_query": original_query.strip(),
                "retry_count": retry_count,
                "retry_status": "no_improvement",
                "retry_exhausted": True,
            }

        # Retrieve documents using the rewritten query.
        retrieve_arguments = {
            "notebook_id": notebook_id.strip(),
            "query": rewritten_query,
            "top_k": top_k,
        }
        selected_document_names = state.get("selected_document_names")
        if selected_document_names is not None:
            retrieve_arguments["document_names"] = selected_document_names

        chunks = retriever.retrieve(**retrieve_arguments)

        if not isinstance(chunks, list):
            raise TypeError("retriever.retrieve() must return a list.")

        for index, chunk in enumerate(chunks):
            if (
                not isinstance(chunk, dict)
                or not isinstance(chunk.get("text"), str)
                or not chunk["text"].strip()
            ):
                raise ValueError(
                    f"Invalid retrieved chunk at index {index}."
                )

        # Grade the newly retrieved documents.
        grading = grader.grade_documents(
            query=rewritten_query,
            documents=chunks,
        )

        if not isinstance(grading, dict):
            raise TypeError("grader must return a dictionary.")

        relevant_chunks = grading.get("relevant_chunks")
        irrelevant_chunks = grading.get("irrelevant_chunks")
        next_needs_rewrite = grading.get("needs_rewrite")

        if not isinstance(relevant_chunks, list):
            raise ValueError("Grader must return relevant_chunks.")

        if not isinstance(irrelevant_chunks, list):
            raise ValueError("Grader must return irrelevant_chunks.")

        if not isinstance(next_needs_rewrite, bool):
            raise ValueError("Grader must return boolean needs_rewrite.")

        new_retry_count = retry_count + 1

        return {
            "query": rewritten_query,
            "original_query": original_query.strip(),
            "refined_query": rewritten_query,
            "retrieved_chunks": chunks,
            "relevant_chunks": relevant_chunks,
            "irrelevant_chunks": irrelevant_chunks,
            "needs_rewrite": next_needs_rewrite,
            "retrieval_status": "success" if chunks else "empty",
            "retrieval_grade_status": (
                "relevant" if relevant_chunks else "no_relevant_chunks"
            ),
            "retry_count": new_retry_count,
            "retry_status": (
                "success"
                if relevant_chunks
                else (
                    "max_retries_reached"
                    if new_retry_count >= max_retries
                    else "retry_needed"
                )
            ),
            "retry_exhausted": (
                not bool(relevant_chunks)
                and new_retry_count >= max_retries
            ),
        }

    return query_rewriter_node
