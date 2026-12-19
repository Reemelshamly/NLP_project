
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Generate numerical embeddings for text chunks.

    Model: all-MiniLM-L6-v2
    Embedding dimension: 384
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model: Optional[SentenceTransformer] = None
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.model = model if model is not None else SentenceTransformer(model_name)

        self.embedding_dimension = self.model.get_embedding_dimension()

    def generate_embeddings(
        self,
        chunks: List[str]
    ) -> np.ndarray:
        """
        Generate one embedding vector for each text chunk.
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")

        if not chunks:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        if not all(isinstance(chunk, str) for chunk in chunks):
            raise TypeError("All chunks must be strings")

        if not all(chunk.strip() for chunk in chunks):
            raise ValueError("Chunks cannot contain empty or whitespace-only strings")

        embeddings = self.model.encode(
            chunks,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(embeddings, dtype=np.float32)

    def get_embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self.embedding_dimension
