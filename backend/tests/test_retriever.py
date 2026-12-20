
import numpy as np
import pytest

from backend.app.vectorstore import ChromaStore
from backend.app.retrieval import Retriever


class FakeEmbeddingModel:

    def generate_embeddings(self, chunks, input_type="passage"):
        assert input_type == "query"

        return np.array(
            [[1.0, 0.0, 0.0] for _ in chunks],
            dtype=np.float32
        )


@pytest.fixture
def store(tmp_path):
    return ChromaStore(
        persist_directory=str(tmp_path / "retrieval_test")
    )


@pytest.fixture
def retriever(store):
    return Retriever(
        vector_store=store,
        embedding_model=FakeEmbeddingModel()
    )


def test_retrieve_relevant_chunks(store, retriever):
    store.create_notebook("ml_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_001",
        [
            "Machine learning uses algorithms.",
            "Cooking requires ingredients."
        ],
        np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=np.float32)
    )

    results = retriever.retrieve(
        "ml_001",
        "Explain machine learning",
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["text"] == (
        "Machine learning uses algorithms."
    )
    assert results[0]["metadata"]["document_id"] == "doc_001"
    assert results[0]["distance"] == pytest.approx(0.0)


def test_retrieve_top_k(store, retriever):
    store.create_notebook("ml_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_001",
        ["Chunk one", "Chunk two", "Chunk three"],
        np.array([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=np.float32)
    )

    results = retriever.retrieve(
        "ml_001",
        "machine learning",
        top_k=2
    )

    assert len(results) == 2


def test_retrieve_filters_to_selected_document_names(store, retriever):
    store.create_notebook("selected_docs")
    store.add_notebook_chunks(
        "selected_docs",
        "doc_a",
        ["Selected lecture content."],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        metadatas=[{"document_name": "lecture-a.pdf"}],
    )
    store.add_notebook_chunks(
        "selected_docs",
        "doc_b",
        ["Unselected lecture content."],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        metadatas=[{"document_name": "lecture-b.pdf"}],
    )

    results = retriever.retrieve(
        "selected_docs",
        "lecture content",
        document_names=["lecture-a.pdf"],
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_name"] == "lecture-a.pdf"


def test_empty_document_selection_returns_no_results(store, retriever):
    store.create_notebook("no_selected_docs")
    store.add_notebook_chunks(
        "no_selected_docs",
        "doc_a",
        ["Lecture content."],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        metadatas=[{"document_name": "lecture-a.pdf"}],
    )

    assert retriever.retrieve(
        "no_selected_docs",
        "lecture content",
        document_names=[],
    ) == []


def test_notebook_isolation(store, retriever):
    store.create_notebook("ml_001")
    store.create_notebook("nlp_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_ml",
        ["Machine learning content"],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    )

    store.add_notebook_chunks(
        "nlp_001",
        "doc_nlp",
        ["Natural language content"],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    )

    results = retriever.retrieve(
        "ml_001",
        "Explain machine learning"
    )

    assert len(results) == 1
    assert results[0]["text"] == "Machine learning content"
    assert results[0]["metadata"]["document_id"] == "doc_ml"


def test_empty_notebook(store, retriever):
    store.create_notebook("empty_001")

    results = retriever.retrieve(
        "empty_001",
        "What is machine learning?"
    )

    assert results == []


def test_reject_empty_query(store, retriever):
    store.create_notebook("ml_001")

    with pytest.raises(ValueError):
        retriever.retrieve("ml_001", "   ")


def test_reject_invalid_top_k(store, retriever):
    store.create_notebook("ml_001")

    with pytest.raises(ValueError):
        retriever.retrieve(
            "ml_001",
            "Machine learning",
            top_k=0
        )


def test_reject_invalid_notebook(store, retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "unknown",
            "Machine learning"
        )


def test_top_k_cannot_be_boolean(store, retriever):
    store.create_notebook("ml_001")

    with pytest.raises(ValueError):
        retriever.retrieve(
            "ml_001",
            "Machine learning",
            top_k=True
        )
