
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import CrossEncoder


class Reranker:
    """
    Rerank retrieved document chunks using a Cross-Encoder.

    A Cross-Encoder evaluates each query-document pair together
    and produces a relevance score.
    """

    DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model: Optional[Any] = None
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.model_name = model_name

        # Allow model injection for testing without downloading a model.
        self.model = (
            model if model is not None
            else CrossEncoder(model_name)
        )

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rerank retrieved chunks according to query relevance.

        Each document must contain a non-empty 'text' field.

        Returns copies of the original documents with an additional
        'rerank_score' field, sorted from highest to lowest score.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if not isinstance(documents, list):
            raise TypeError("documents must be a list")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")

        if not documents:
            return []

        for index, document in enumerate(documents):
            if not isinstance(document, dict):
                raise TypeError(
                    f"Document at index {index} must be a dictionary"
                )

            text = document.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Document at index {index} must contain "
                    "non-empty text"
                )

        # Build query-document pairs for the Cross-Encoder.
        pairs = [
            (query.strip(), document["text"].strip())
            for document in documents
        ]

        # Calculate relevance scores.
        scores = np.asarray(
            self.model.predict(pairs),
            dtype=np.float64
        ).reshape(-1)

        if len(scores) != len(documents):
            raise ValueError(
                "The model must return exactly one score per document"
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Reranking scores must contain finite values"
            )

        # Preserve the original document fields and add the new score.
        scored_documents = []

        for document, score in zip(documents, scores):
            result = document.copy()
            result["rerank_score"] = float(score)
            scored_documents.append(result)

        # Highest relevance score comes first.
        scored_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return scored_documents[:top_k]

