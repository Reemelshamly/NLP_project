
from typing import List, Optional
import re

import numpy as np
from sentence_transformers import SentenceTransformer


def semantic_chunking(
    text: str,
    chunk_size: int = 500,
    similarity_threshold: float = 0.5,
    model_name: str = "all-MiniLM-L6-v2",
    model: Optional[SentenceTransformer] = None
) -> List[str]:
    """
    Split text into semantically coherent chunks using sentence embeddings.

    Args:
        text: Input document text.
        chunk_size: Maximum number of characters per chunk.
        similarity_threshold: Similarity below this value starts a new chunk.
        model_name: Sentence Transformer model name.
        model: Optional preloaded embedding model.

    Returns:
        List of semantically coherent text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if not isinstance(similarity_threshold, (int, float)):
        raise TypeError("similarity_threshold must be numeric")

    if not -1 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between -1 and 1")

    if not text.strip():
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

    if not sentences:
        return []

    if model is None:
        model = SentenceTransformer(model_name)

    embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):
        similarity = float(np.dot(embeddings[i - 1], embeddings[i]))

        candidate = current_chunk + " " + sentences[i]

        if similarity < similarity_threshold or len(candidate) > chunk_size:
            chunks.append(current_chunk)
            current_chunk = sentences[i]
        else:
            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
