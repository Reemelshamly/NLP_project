from typing import List, Optional

import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings


class EmbeddingModel:
    """
    Generate normalized numerical embeddings for text chunks.

    Uses LangChain's HuggingFaceEmbeddings under the hood.
    Supports standard SentenceTransformer models and multilingual E5 models.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model: Optional[HuggingFaceEmbeddings] = None
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()

        self.model = (
            model if model is not None
            else HuggingFaceEmbeddings(model_name=model_name)
        )

        # Determine embedding dimension.
        if hasattr(self.model, "get_embedding_dimension"):
            self.embedding_dimension = self.model.get_embedding_dimension()
        else:
            sample = self.model.embed_documents(["dimension check"])
            self.embedding_dimension = len(sample[0])

    def generate_embeddings(
        self,
        chunks: List[str],
        input_type: str = "passage"
    ) -> np.ndarray:
        """
        Generate one normalized embedding per text chunk.

        E5 models require:
        - 'query: ' for search queries
        - 'passage: ' for documents or chunks
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")

        if input_type not in ("query", "passage"):
            raise ValueError("input_type must be 'query' or 'passage'")

        if not chunks:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32
            )

        if not all(isinstance(chunk, str) for chunk in chunks):
            raise TypeError("All chunks must be strings")

        if not all(chunk.strip() for chunk in chunks):
            raise ValueError(
                "Chunks cannot contain empty or whitespace-only strings"
            )

        if self.is_e5:
            prefix = f"{input_type}: "
            chunks = [prefix + chunk for chunk in chunks]

        if hasattr(self.model, "embed_documents"):
            embeddings = self.model.embed_documents(chunks)
        elif hasattr(self.model, "encode"):
            embeddings = self.model.encode(
                chunks,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        else:
            raise TypeError(
                "Embedding model must provide embed_documents or encode method"
            )

        return np.asarray(embeddings, dtype=np.float32)

    def get_embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self.embedding_dimension
