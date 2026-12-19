
import numpy as np
import pytest

from backend.app.vectorstore import ChromaStore


@pytest.fixture
def store(tmp_path):
    return ChromaStore(
        persist_directory=str(tmp_path / "notebook_test")
    )


def sample_embeddings(count):
    return np.array(
        [[float(i + 1), 0.2, 0.3] for i in range(count)],
        dtype=np.float32
    )


def test_create_multiple_notebooks(store):
    store.create_notebook("ml_001")
    store.create_notebook("nlp_001")

    assert store.list_notebooks() == ["ml_001", "nlp_001"]


def test_reject_duplicate_notebook(store):
    store.create_notebook("ml_001")

    with pytest.raises(ValueError):
        store.create_notebook("ml_001")


def test_get_notebook(store):
    store.create_notebook("ml_001")

    collection = store.get_notebook("ml_001")

    assert collection.name == "notebook_ml_001"


def test_reject_nonexistent_notebook(store):
    with pytest.raises(ValueError):
        store.get_notebook("unknown")


def test_add_documents_to_separate_notebooks(store):
    store.create_notebook("ml_001")
    store.create_notebook("nlp_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_ml",
        ["Machine learning content"],
        sample_embeddings(1)
    )

    store.add_notebook_chunks(
        "nlp_001",
        "doc_nlp",
        ["Natural language processing content"],
        sample_embeddings(1)
    )

    assert store.count("notebook_ml_001") == 1
    assert store.count("notebook_nlp_001") == 1


def test_notebook_isolation(store):
    store.create_notebook("ml_001")
    store.create_notebook("nlp_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_ml",
        ["Machine learning"],
        sample_embeddings(1)
    )

    store.add_notebook_chunks(
        "nlp_001",
        "doc_nlp",
        ["Natural language processing"],
        sample_embeddings(1)
    )

    ml_results = store.get_notebook("ml_001").get(
        include=["documents", "metadatas"]
    )

    nlp_results = store.get_notebook("nlp_001").get(
        include=["documents", "metadatas"]
    )

    assert ml_results["documents"] == ["Machine learning"]
    assert nlp_results["documents"] == [
        "Natural language processing"
    ]

    assert all(
        metadata["document_id"] == "doc_ml"
        for metadata in ml_results["metadatas"]
    )

    assert all(
        metadata["document_id"] == "doc_nlp"
        for metadata in nlp_results["metadatas"]
    )


def test_list_documents(store):
    store.create_notebook("ml_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_001",
        ["Chunk 1", "Chunk 2"],
        sample_embeddings(2)
    )

    store.add_notebook_chunks(
        "ml_001",
        "doc_002",
        ["Another document"],
        sample_embeddings(1)
    )

    assert store.list_documents("ml_001") == [
        "doc_001",
        "doc_002"
    ]


def test_delete_notebook_does_not_affect_another(store):
    store.create_notebook("ml_001")
    store.create_notebook("nlp_001")

    store.add_notebook_chunks(
        "ml_001",
        "doc_ml",
        ["Machine learning"],
        sample_embeddings(1)
    )

    store.add_notebook_chunks(
        "nlp_001",
        "doc_nlp",
        ["NLP content"],
        sample_embeddings(1)
    )

    store.delete_notebook("ml_001")

    assert store.list_notebooks() == ["nlp_001"]
    assert store.count("notebook_nlp_001") == 1


def test_persistence_after_reopening_notebooks(tmp_path):
    db_path = str(tmp_path / "persistent_notebooks")

    store1 = ChromaStore(db_path)
    store1.create_notebook("ml_001")

    store1.add_notebook_chunks(
        "ml_001",
        "doc_001",
        ["Persistent content"],
        sample_embeddings(1)
    )

    store2 = ChromaStore(db_path)

    assert store2.list_notebooks() == ["ml_001"]
    assert store2.count("notebook_ml_001") == 1

    documents = store2.list_documents("ml_001")
    assert documents == ["doc_001"]


def test_reject_document_metadata_mismatch(store):
    store.create_notebook("ml_001")

    with pytest.raises(ValueError):
        store.add_notebook_chunks(
            "ml_001",
            "doc_001",
            ["Some content"],
            sample_embeddings(1),
            metadatas=[{"document_id": "doc_002"}]
        )
