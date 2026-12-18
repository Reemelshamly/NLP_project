
import time
from statistics import mean

from backend.app.chunking.fixed_size_chunker import fixed_size_chunking
from backend.app.chunking.recursive_chunker import recursive_character_chunking
from backend.app.chunking.semantic_chunker import semantic_chunking


def evaluate_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    similarity_threshold: float = 0.5
) -> dict:
    """
    Compare fixed-size, recursive, and semantic chunking.

    Note:
    - Fixed-size chunking uses word-based chunk_size.
    - Recursive and semantic chunking use character-based chunk_size.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    if not isinstance(similarity_threshold, (int, float)):
        raise TypeError("similarity_threshold must be numeric")

    if not -1 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between -1 and 1")

    strategies = {
        "fixed_size": lambda: fixed_size_chunking(
            text,
            chunk_size,
            overlap
        ),
        "recursive": lambda: recursive_character_chunking(
            text,
            chunk_size,
            overlap
        ),
        "semantic": lambda: semantic_chunking(
            text,
            chunk_size,
            similarity_threshold
        )
    }

    results = {}

    for name, function in strategies.items():

        start_time = time.perf_counter()
        chunks = function()
        elapsed_time = time.perf_counter() - start_time

        lengths = [len(chunk) for chunk in chunks]

        results[name] = {
            "number_of_chunks": len(chunks),
            "average_chunk_length": round(mean(lengths), 2) if lengths else 0,
            "minimum_chunk_length": min(lengths) if lengths else 0,
            "maximum_chunk_length": max(lengths) if lengths else 0,
            "processing_time_seconds": round(elapsed_time, 4),
            "chunks": chunks
        }

    return results
