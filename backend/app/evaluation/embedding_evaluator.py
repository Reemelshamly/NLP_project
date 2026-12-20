import time
import numpy as np


def evaluate_embeddings(
    embedding_model,
    texts,
    related_pairs=None,
    unrelated_pairs=None
):
    """
    Evaluate embedding generation quality and performance.
    """

    if not callable(getattr(embedding_model, "generate_embeddings", None)):
        raise TypeError("embedding_model must provide generate_embeddings")

    if not isinstance(texts, list):
        raise TypeError("texts must be a list")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("All texts must be non-empty strings")

    start_time = time.perf_counter()

    embeddings = embedding_model.generate_embeddings(texts)

    processing_time = time.perf_counter() - start_time

    embeddings = np.asarray(embeddings)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    if embeddings.shape[0] != len(texts):
        raise ValueError("Embedding count must match text count")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings must contain finite values")

    norms = np.linalg.norm(embeddings, axis=1)

    normalized = (
        bool(np.allclose(norms, 1.0, atol=1e-5))
        if len(norms) else True
    )

    def calculate_similarities(pairs):
        if pairs is None:
            return []

        if not isinstance(pairs, list):
            raise TypeError("Similarity pairs must be a list")

        scores = []

        for pair in pairs:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(isinstance(text, str) and text.strip() for text in pair)
            ):
                raise ValueError("Each pair must contain two non-empty strings")

            vectors = embedding_model.generate_embeddings(list(pair))

            vectors = np.asarray(vectors)

            if (
                vectors.ndim != 2
                or vectors.shape[0] != 2
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Invalid pair embeddings")

            denominator = (
                np.linalg.norm(vectors[0])
                * np.linalg.norm(vectors[1])
            )

            if denominator == 0:
                raise ValueError("Embedding vectors cannot have zero norm")

            similarity = np.dot(vectors[0], vectors[1]) / denominator
            scores.append(float(similarity))

        return scores

    related_scores = calculate_similarities(related_pairs)
    unrelated_scores = calculate_similarities(unrelated_pairs)

    return {
        "number_of_texts": len(texts),
        "embedding_dimension": embeddings.shape[1],
        "normalized_embeddings": normalized,
        "average_vector_norm": (
            round(float(np.mean(norms)), 6) if len(norms) else 0.0
        ),
        "processing_time_seconds": round(processing_time, 6),
        "average_time_per_text": (
            round(processing_time / len(texts), 6)
            if texts else 0.0
        ),
        "related_pair_average_similarity": (
            round(float(np.mean(related_scores)), 6)
            if related_scores else None
        ),
        "unrelated_pair_average_similarity": (
            round(float(np.mean(unrelated_scores)), 6)
            if unrelated_scores else None
        )
    }