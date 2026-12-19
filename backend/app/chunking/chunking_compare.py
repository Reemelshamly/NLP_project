
import time
from collections import Counter
from statistics import mean

from backend.app.chunking.fixed_size_chunker import fixed_size_chunking
from backend.app.chunking.recursive_chunker import recursive_character_chunking
from backend.app.chunking.semantic_chunker import semantic_chunking


def _calculate_coverage(text, chunks):
    """Calculate source-token coverage, accounting for overlapping chunks."""
    source_tokens = text.lower().split()

    if not source_tokens:
        return 1.0

    source_counts = Counter(source_tokens)
    chunk_counts = Counter(
        token
        for chunk in chunks
        for token in chunk.lower().split()
    )

    matched = sum(
        min(count, chunk_counts[token])
        for token, count in source_counts.items()
    )

    return round(matched / len(source_tokens), 4)


def evaluate_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    similarity_threshold: float = 0.5
) -> dict:
    """
    Compare fixed-size, recursive, and semantic chunking.

    Fixed-size uses word-based chunk_size.
    Recursive and semantic use character-based chunk_size.

    Returns chunk statistics, coverage, duplication,
    size-limit compliance, and processing time.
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
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    if not isinstance(similarity_threshold, (int, float)):
        raise TypeError("similarity_threshold must be numeric")

    if not -1 <= similarity_threshold <= 1:
        raise ValueError(
            "similarity_threshold must be between -1 and 1"
        )

    strategies = {
        "fixed_size": {
            "function": lambda: fixed_size_chunking(
                text, chunk_size, overlap
            ),
            "unit": "words"
        },
        "recursive": {
            "function": lambda: recursive_character_chunking(
                text, chunk_size, overlap
            ),
            "unit": "characters"
        },
        "semantic": {
            "function": lambda: semantic_chunking(
                text, chunk_size, similarity_threshold
            ),
            "unit": "characters"
        }
    }

    results = {}

    for name, strategy in strategies.items():
        start_time = time.perf_counter()
        chunks = strategy["function"]()
        elapsed_time = time.perf_counter() - start_time

        lengths = [
            len(chunk.split()) if strategy["unit"] == "words"
            else len(chunk)
            for chunk in chunks
        ]

        normalized_chunks = [
            " ".join(chunk.split()).lower()
            for chunk in chunks
        ]

        duplicate_count = (
            len(normalized_chunks) - len(set(normalized_chunks))
        )

        empty_count = sum(
            1 for chunk in chunks if not chunk.strip()
        )

        within_limit = sum(
            length <= chunk_size for length in lengths
        )

        results[name] = {
            "number_of_chunks": len(chunks),
            "average_chunk_length": (
                round(mean([len(chunk) for chunk in chunks]), 2)
                if chunks else 0
            ),
            "minimum_chunk_length": (
                min([len(chunk) for chunk in chunks])
                if chunks else 0
            ),
            "maximum_chunk_length": (
                max([len(chunk) for chunk in chunks])
                if chunks else 0
            ),
            "processing_time_seconds": round(elapsed_time, 4),
            "chunks": chunks,

            # Additional evaluation metrics
            "chunk_size_unit": strategy["unit"],
            "average_chunk_size": (
                round(mean(lengths), 2) if lengths else 0
            ),
            "minimum_chunk_size": min(lengths) if lengths else 0,
            "maximum_chunk_size": max(lengths) if lengths else 0,
            "empty_chunks": empty_count,
            "duplicate_chunks": duplicate_count,
            "text_coverage": _calculate_coverage(text, chunks),
            "chunks_within_size_limit": within_limit,
            "chunk_size_limit_compliance": (
                round(within_limit / len(chunks), 4)
                if chunks else 1.0
            )
        }

    return results
