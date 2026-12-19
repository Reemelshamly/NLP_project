
import numpy as np
import pytest

from backend.app.vectorstore import ChromaStore


@pytest.fixture
def store(tmp_path):
    """Create an isolated temporary ChromaDB instance."""
    return ChromaStore(
        persist_directory=str(tmp_path / "chroma_test")
    )


@pytest.fixture
def sample_data():
    chunks = [
        "Natural Language Processing processes human language.",
        "Vector databases store numerical embeddings.",
        "Semantic chunking groups related text."
    ]

    embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9]
    ], dtype=np.float32)

    metadatas = [
        {
            "document_id": "doc_001",
            "chunk_index": 0,
            "chunking_method": "fixed"
        },
        {
            "document_id": "doc_001",
            "chunk_index": 1,
            "chunking_method": "recursive"
        },
        {
            "document_id": "doc_002",
            "chunk_index": 0,
            "chunking_method": "semantic"
        }
    ]

    return chunks, embeddings, metadatas


def test_store_and_count(store, sample_data):
    chunks, embeddings, metadatas = sample_data

    ids = store.add_chunks(
        "test_collection",
        chunks,
        embeddings,
        metadatas
    )

    assert len(ids) == 3
    assert store.count("test_collection") == 3


def test_retrieve_chunks(store, sample_data):
    chunks, embeddings, metadatas = sample_data

    store.add_chunks(
        "test_collection",
        chunks,
        embeddings,
        metadatas
    )

    results = store.get_chunks("test_collection")

    assert len(results["documents"]) == 3
    assert set(results["documents"]) == set(chunks)


def test_metadata_preservation(store, sample_data):
    chunks, embeddings, metadatas = sample_data

    store.add_chunks(
        "test_collection",
        chunks,
        embeddings,
        metadatas
    )

    results = store.get_chunks("test_collection")

    assert len(results["metadatas"]) == 3

    for metadata in results["metadatas"]:
        assert "document_id" in metadata
        assert "chunk_index" in metadata
        assert "chunking_method" in metadata


def test_persistence_after_reopening(tmp_path, sample_data):
    chunks, embeddings, metadatas = sample_data

    db_path = str(tmp_path / "persistent_db")

    store1 = ChromaStore(db_path)

    store1.add_chunks(
        "persistent_collection",
        chunks,
        embeddings,
        metadatas
    )

    # Create another client using the same database path.
    store2 = ChromaStore(db_path)

    assert store2.count("persistent_collection") == 3

    results = store2.get_chunks("persistent_collection")

    assert len(results["documents"]) == 3


def test_delete_document(store, sample_data):
    chunks, embeddings, metadatas = sample_data

    store.add_chunks(
        "test_collection",
        chunks,
        embeddings,
        metadatas
    )

    store.delete_document(
        "test_collection",
        "doc_001"
    )

    assert store.count("test_collection") == 1

    results = store.get_chunks("test_collection")

    assert results["metadatas"][0]["document_id"] == "doc_002"


def test_reject_mismatched_embedding_count(store):
    chunks = ["First chunk", "Second chunk"]

    embeddings = np.array([
        [0.1, 0.2, 0.3]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(
            "test_collection",
            chunks,
            embeddings
        )


def test_reject_mismatched_metadata_count(store):
    chunks = ["First chunk", "Second chunk"]

    embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(
            "test_collection",
            chunks,
            embeddings,
            metadatas=[{"document_id": "doc_001"}]
        )


def test_reject_duplicate_ids(store):
    chunks = ["First chunk", "Second chunk"]

    embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(
            "test_collection",
            chunks,
            embeddings,
            ids=["same_id", "same_id"]
        )


def test_reject_empty_chunks(store):
    with pytest.raises(ValueError):
        store.add_chunks(
            "test_collection",
            ["Valid chunk", "   "],
            np.array([
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6]
            ], dtype=np.float32)
        )


def test_invalid_embedding_values(store):
    chunks = ["First chunk"]

    embeddings = np.array([
        [float("nan"), 0.2, 0.3]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add_chunks(
            "test_collection",
            chunks,
            embeddings
        )
