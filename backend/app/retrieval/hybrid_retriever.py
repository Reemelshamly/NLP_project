
from typing import Any, Dict, List


class HybridRetriever:
    """
    Combine dense semantic retrieval and BM25 keyword retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        dense_retriever: Any,
        bm25_retriever: Any,
        rrf_k: int = 60
    ):
        if dense_retriever is None:
            raise ValueError("dense_retriever cannot be None")

        if bm25_retriever is None:
            raise ValueError("bm25_retriever cannot be None")

        if not callable(getattr(dense_retriever, "retrieve", None)):
            raise TypeError(
                "dense_retriever must provide a retrieve method"
            )

        if not callable(getattr(bm25_retriever, "retrieve", None)):
            raise TypeError(
                "bm25_retriever must provide a retrieve method"
            )

        if (
            not isinstance(rrf_k, int)
            or isinstance(rrf_k, bool)
            or rrf_k <= 0
        ):
            raise ValueError("rrf_k must be a positive integer")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self,
        notebook_id: str,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using dense and BM25 retrieval,
        then combine their rankings using RRF.

        Each returned chunk contains:
        - id
        - text
        - metadata
        - rrf_score
        """

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError(
                "notebook_id must be a non-empty string"
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string"
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        # Retrieve candidates independently.
        dense_results = self.dense_retriever.retrieve(
            notebook_id=notebook_id,
            query=query,
            top_k=top_k
        )

        bm25_results = self.bm25_retriever.retrieve(
            notebook_id=notebook_id,
            query=query,
            top_k=top_k
        )

        if not isinstance(dense_results, list):
            raise TypeError("Dense retrieval must return a list")

        if not isinstance(bm25_results, list):
            raise TypeError("BM25 retrieval must return a list")

        # Store unique chunks and their accumulated RRF scores.
        fused_results = {}

        def add_ranked_results(results):
            for rank, chunk in enumerate(results, start=1):

                if not isinstance(chunk, dict):
                    raise TypeError(
                        "Each retrieved chunk must be a dictionary"
                    )

                chunk_id = chunk.get("id")

                if not isinstance(chunk_id, str) or not chunk_id:
                    raise ValueError(
                        "Each retrieved chunk must have a valid ID"
                    )

                rrf_score = 1.0 / (self.rrf_k + rank)

                if chunk_id not in fused_results:
                    fused_results[chunk_id] = {
                        "id": chunk_id,
                        "text": chunk.get("text"),
                        "metadata": chunk.get("metadata"),
                        "rrf_score": 0.0
                    }

                fused_results[chunk_id]["rrf_score"] += rrf_score

        # Contributions from both ranking systems.
        add_ranked_results(dense_results)
        add_ranked_results(bm25_results)

        # Sort by descending RRF score.
        ranked_results = sorted(
            fused_results.values(),
            key=lambda chunk: chunk["rrf_score"],
            reverse=True
        )

        return ranked_results[:top_k]
