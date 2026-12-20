
from typing import Any, Dict, List

import numpy as np

from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.vectorstore import ChromaStore


class Retriever:
    """
    Retrieve the most relevant document chunks
    from a specific notebook using semantic similarity.
    """

    def __init__(
        self,
        vector_store: ChromaStore,
        embedding_model: EmbeddingModel
    ):
        if vector_store is None:
            raise ValueError("vector_store cannot be None")

        if embedding_model is None:
            raise ValueError("embedding_model cannot be None")

        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(
        self,
        notebook_id: str,
        query: str,
        top_k: int = 5,
        document_names: List[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks from a notebook.

        Returns a list containing:
        - id: chunk ID
        - text: chunk content
        - metadata: associated document metadata
        - distance: cosine distance from the query
        """

        # Validate notebook ID.
        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError(
                "notebook_id must be a non-empty string"
            )

        # Validate query.
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string"
            )

        # Validate top_k.
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        if document_names is not None:
            if not isinstance(document_names, list):
                raise TypeError("document_names must be a list or None")
            if any(
                not isinstance(name, str) or not name.strip()
                for name in document_names
            ):
                raise ValueError(
                    "document_names must contain non-empty strings"
                )
            if not document_names:
                return []

        # Retrieve the selected notebook collection.
        collection = self.vector_store.get_notebook(notebook_id)

        # Handle empty notebooks.
        if collection.count() == 0:
            return []

        # Convert the user question into an embedding.
        query_embedding = self.embedding_model.generate_embeddings(
            [query.strip()],
            input_type="query"
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        # Validate the generated query embedding.
        if query_embedding.ndim != 2:
            raise ValueError(
                "Query embedding must be a 2D array"
            )

        if query_embedding.shape[0] != 1:
            raise ValueError(
                "Exactly one query embedding is required"
            )

        if not np.isfinite(query_embedding).all():
            raise ValueError(
                "Query embedding must contain finite values"
            )

        # Search only the selected notebook.
        query_arguments = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": min(top_k, collection.count()),
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }
        if document_names is not None:
            query_arguments["where"] = {
                "document_name": {"$in": document_names}
            }

        results = collection.query(**query_arguments)

        # Format results into a convenient structure.
        retrieved_chunks = []

        for i, chunk_id in enumerate(results["ids"][0]):
            retrieved_chunks.append({
                "id": chunk_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks
