import numpy as np
import pytest

from backend.app.evaluation.embedding_evaluator import evaluate_embeddings


class MockEmbeddingModel:
    def generate_embeddings(self, texts, input_type="passage"):
        if not texts:
            return np.empty((0, 3), dtype=np.float32)

        vectors = {
            "machine learning": [1.0, 0.0, 0.0],
            "deep learning": [0.9, 0.1, 0.0],
            "artificial intelligence": [0.8, 0.2, 0.0],
            "cooking recipes": [0.0, 1.0, 0.0],
            "food preparation": [0.1, 0.9, 0.0],
        }

        return np.array(
            [vectors[text] for text in texts],
            dtype=np.float32
        )


@pytest.fixture
def model():
    return MockEmbeddingModel()


def test_embedding_evaluation_returns_metrics(model):
    result = evaluate_embeddings(
        model,
        ["machine learning", "deep learning"]
    )

    assert result["number_of_texts"] == 2
    assert result["embedding_dimension"] == 3
    assert result["normalized_embeddings"] is False
    assert result["processing_time_seconds"] >= 0


def test_related_similarity_is_calculated(model):
    result = evaluate_embeddings(
        model,
        ["machine learning"],
        related_pairs=[
            ("machine learning", "deep learning")
        ]
    )

    assert result["related_pair_average_similarity"] > 0.9


def test_unrelated_similarity_is_calculated(model):
    result = evaluate_embeddings(
        model,
        ["machine learning"],
        unrelated_pairs=[
            ("machine learning", "cooking recipes")
        ]
    )

    assert result["unrelated_pair_average_similarity"] == pytest.approx(0.0)


def test_empty_text_list(model):
    result = evaluate_embeddings(model, [])

    assert result["number_of_texts"] == 0
    assert result["embedding_dimension"] == 3
    assert result["average_time_per_text"] == 0


def test_invalid_text_input(model):
    with pytest.raises(TypeError):
        evaluate_embeddings(model, "not a list")


def test_empty_text_rejected(model):
    with pytest.raises(ValueError):
        evaluate_embeddings(model, ["valid text", " "])


def test_invalid_embedding_shape():
    class BadModel:
        def generate_embeddings(self, texts):
            return np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        evaluate_embeddings(BadModel(), ["some text"])


def test_non_finite_embeddings_rejected():
    class BadModel:
        def generate_embeddings(self, texts):
            return np.array([[float("nan"), 0.0]])

    with pytest.raises(ValueError):
        evaluate_embeddings(BadModel(), ["some text"])


def test_invalid_similarity_pair(model):
    with pytest.raises(ValueError):
        evaluate_embeddings(
            model,
            ["machine learning"],
            related_pairs=[("machine learning",)]
        )