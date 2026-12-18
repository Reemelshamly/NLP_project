
import numpy as np
import pytest

from backend.app.chunking.semantic_chunker import semantic_chunking


class MockEmbeddingModel:
    """Mock model to avoid downloading a real model during tests."""

    def encode(self, sentences, convert_to_numpy=True,
               normalize_embeddings=True):

        embeddings = []

        for sentence in sentences:
            if "machine" in sentence.lower() or "learning" in sentence.lower():
                embeddings.append([1.0, 0.0])
            elif "network" in sentence.lower() or "deep" in sentence.lower():
                embeddings.append([0.9, 0.1])
            else:
                embeddings.append([0.0, 1.0])

        embeddings = np.array(embeddings, dtype=float)

        if normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-12)

        return embeddings


def test_semantic_chunking():
    text = (
        "Machine learning is important. "
        "Deep learning uses neural networks. "
        "Egypt has ancient history. "
        "The pyramids are famous landmarks."
    )

    chunks = semantic_chunking(
        text,
        chunk_size=200,
        similarity_threshold=0.5,
        model=MockEmbeddingModel()
    )

    assert len(chunks) == 2
    assert "Machine learning" in chunks[0]
    assert "Egypt" in chunks[1]


def test_empty_text():
    assert semantic_chunking("") == []


def test_whitespace_text():
    assert semantic_chunking("   \n\n  ") == []


def test_single_sentence():
    text = "Machine learning is fascinating."

    chunks = semantic_chunking(
        text,
        model=MockEmbeddingModel()
    )

    assert chunks == [text]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        semantic_chunking(
            "Machine learning is useful.",
            chunk_size=0,
            model=MockEmbeddingModel()
        )


def test_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        semantic_chunking(
            "Machine learning is useful.",
            similarity_threshold=2,
            model=MockEmbeddingModel()
        )


def test_non_string_input():
    with pytest.raises(TypeError):
        semantic_chunking(123)


def test_invalid_threshold_type():
    with pytest.raises(TypeError):
        semantic_chunking(
            "Machine learning is useful.",
            similarity_threshold="high",
            model=MockEmbeddingModel()
        )


def test_chunk_size_limit():
    text = (
        "Machine learning is useful. "
        "Machine learning improves predictions. "
        "Machine learning analyzes data."
    )

    chunks = semantic_chunking(
        text,
        chunk_size=60,
        similarity_threshold=0.5,
        model=MockEmbeddingModel()
    )

    assert all(len(chunk) <= 60 for chunk in chunks)


def test_all_sentences_preserved():
    text = (
        "Machine learning is useful. "
        "Deep learning uses networks. "
        "Egypt has ancient history."
    )

    chunks = semantic_chunking(
        text,
        similarity_threshold=0.5,
        model=MockEmbeddingModel()
    )

    combined = " ".join(chunks)

    assert "Machine learning is useful." in combined
    assert "Deep learning uses networks." in combined
    assert "Egypt has ancient history." in combined
