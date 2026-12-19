
import pytest

from backend.app.retrieval import Reranker


class FakeCrossEncoder:
    """Fake CrossEncoder for deterministic unit tests."""

    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def predict(self, pairs):
        self.received_pairs = pairs
        return self.scores


@pytest.fixture
def documents():
    return [
        {
            "id": "chunk_1",
            "text": "Cooking requires ingredients.",
            "metadata": {"document_id": "doc_1"},
            "distance": 0.8,
        },
        {
            "id": "chunk_2",
            "text": "Machine learning uses algorithms.",
            "metadata": {"document_id": "doc_1"},
            "distance": 0.2,
        },
        {
            "id": "chunk_3",
            "text": "Deep learning uses neural networks.",
            "metadata": {"document_id": "doc_2"},
            "distance": 0.4,
        },
    ]


def test_rerank_orders_documents_by_score(documents):
    model = FakeCrossEncoder([0.1, 0.9, 0.7])
    reranker = Reranker(model=model)

    results = reranker.rerank(
        "Explain machine learning",
        documents
    )

    assert [item["id"] for item in results] == [
        "chunk_2", "chunk_3", "chunk_1"
    ]


def test_rerank_adds_scores(documents):
    model = FakeCrossEncoder([0.1, 0.9, 0.7])
    reranker = Reranker(model=model)

    results = reranker.rerank(
        "Explain machine learning",
        documents
    )

    assert results[0]["rerank_score"] == pytest.approx(0.9)
    assert results[1]["rerank_score"] == pytest.approx(0.7)


def test_rerank_preserves_original_fields(documents):
    model = FakeCrossEncoder([0.1, 0.9, 0.7])
    reranker = Reranker(model=model)

    results = reranker.rerank(
        "Explain machine learning",
        documents
    )

    best = results[0]

    assert best["id"] == "chunk_2"
    assert best["text"] == "Machine learning uses algorithms."
    assert best["metadata"] == {"document_id": "doc_1"}
    assert best["distance"] == 0.2
    assert "rerank_score" in best


def test_rerank_top_k(documents):
    model = FakeCrossEncoder([0.1, 0.9, 0.7])
    reranker = Reranker(model=model)

    results = reranker.rerank(
        "Explain machine learning",
        documents,
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["id"] == "chunk_2"
    assert results[1]["id"] == "chunk_3"


def test_rerank_empty_documents():
    model = FakeCrossEncoder([])
    reranker = Reranker(model=model)

    assert reranker.rerank(
        "Explain machine learning",
        []
    ) == []


def test_rerank_rejects_empty_query(documents):
    reranker = Reranker(model=FakeCrossEncoder([0.1, 0.9, 0.7]))

    with pytest.raises(ValueError):
        reranker.rerank("   ", documents)


def test_rerank_rejects_invalid_documents():
    reranker = Reranker(model=FakeCrossEncoder([]))

    with pytest.raises(TypeError):
        reranker.rerank("query", "not a list")


def test_rerank_rejects_missing_text():
    reranker = Reranker(model=FakeCrossEncoder([]))

    with pytest.raises(ValueError):
        reranker.rerank("query", [{"id": "chunk_1"}])


def test_rerank_rejects_invalid_top_k(documents):
    reranker = Reranker(model=FakeCrossEncoder([0.1, 0.9, 0.7]))

    with pytest.raises(ValueError):
        reranker.rerank("query", documents, top_k=0)


def test_rerank_rejects_boolean_top_k(documents):
    reranker = Reranker(model=FakeCrossEncoder([0.1, 0.9, 0.7]))

    with pytest.raises(ValueError):
        reranker.rerank("query", documents, top_k=True)


def test_rerank_rejects_wrong_number_of_scores(documents):
    reranker = Reranker(model=FakeCrossEncoder([0.9]))

    with pytest.raises(ValueError):
        reranker.rerank("query", documents)


def test_rerank_rejects_non_finite_scores(documents):
    reranker = Reranker(
        model=FakeCrossEncoder([0.9, float("nan"), 0.1])
    )

    with pytest.raises(ValueError):
        reranker.rerank("query", documents)


def test_rerank_passes_query_document_pairs(documents):
    model = FakeCrossEncoder([0.1, 0.9, 0.7])
    reranker = Reranker(model=model)

    reranker.rerank(
        "  Explain machine learning  ",
        documents
    )

    assert model.received_pairs == [
        ("Explain machine learning", "Cooking requires ingredients."),
        ("Explain machine learning", "Machine learning uses algorithms."),
        ("Explain machine learning", "Deep learning uses neural networks."),
    ]


def test_rerank_does_not_modify_original_documents(documents):
    original = [document.copy() for document in documents]

    reranker = Reranker(
        model=FakeCrossEncoder([0.1, 0.9, 0.7])
    )

    reranker.rerank("query", documents)

    assert documents == original
    assert all("rerank_score" not in item for item in documents)
