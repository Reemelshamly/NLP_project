"""LangGraph-compatible retrieval node for the Contexta workflow."""

from typing import Any, Dict


def create_retrieval_node(retriever: Any, top_k: int = 5):
    """
    Create a retrieval node using an existing retriever.

    Expected state:
        {
            "query": "...",
            "notebook_id": "..."
        }

    Returns a partial state update containing:
        retrieved_chunks
        retrieval_status
    """
    if not callable(getattr(retriever, "retrieve", None)):
        raise ValueError(
            "retriever must provide a callable retrieve() method."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    def retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        query = state.get("query")
        notebook_id = state.get("notebook_id")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty query.")

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("state must contain a non-empty notebook_id.")

        retrieve_arguments = {
            "notebook_id": notebook_id,
            "query": query.strip(),
            "top_k": top_k,
        }
        selected_document_names = state.get("selected_document_names")
        if selected_document_names is not None:
            retrieve_arguments["document_names"] = selected_document_names

        chunks = retriever.retrieve(
            **retrieve_arguments,
        )

        if not isinstance(chunks, list):
            raise TypeError("retriever.retrieve() must return a list.")

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError(
                    f"Retrieved chunk at index {index} must be a dictionary."
                )

            if (
                not isinstance(chunk.get("text"), str)
                or not chunk["text"].strip()
            ):
                raise ValueError(
                    f"Retrieved chunk at index {index} "
                    "must contain non-empty text."
                )

        return {
            "retrieved_chunks": chunks,
            "retrieval_status": "success" if chunks else "empty",
        }

    return retrieval_node
