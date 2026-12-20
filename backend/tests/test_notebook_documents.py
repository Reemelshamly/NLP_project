import numpy as np
import pytest

from backend.app.generation.notebook_documents import (
    load_notebook_document_summaries,
    load_notebook_documents,
)
from backend.app.vectorstore import ChromaStore


@pytest.fixture
def store(tmp_path):
    vector_store = ChromaStore(
        persist_directory=str(tmp_path / "notebook_documents")
    )
    vector_store.create_notebook("research")
    vector_store.add_notebook_chunks(
        notebook_id="research",
        document_id="doc-a",
        chunks=["second chunk", "first chunk", "other document"],
        embeddings=np.ones((3, 3), dtype=np.float32),
        metadatas=[
            {"document_name": "a.txt", "chunk_index": 1},
            {"document_name": "a.txt", "chunk_index": 0},
            {"document_name": "b.txt", "chunk_index": 0},
        ],
    )
    return vector_store


def test_load_selected_document_chunks_in_order(store):
    documents = load_notebook_documents(
        vector_store=store,
        notebook_id="research",
        document_names=["a.txt"],
    )

    assert documents == {"a.txt": "first chunk\n\nsecond chunk"}


def test_load_document_summaries_include_selected_document_content(store):
    summaries = load_notebook_document_summaries(
        vector_store=store,
        notebook_id="research",
        document_names=["a.txt"],
    )

    assert len(summaries) == 1
    assert summaries[0].startswith("a.txt: first chunk second chunk")
    assert "other document" not in summaries[0]


def test_load_document_summaries_reject_missing_indexed_sources(store):
    with pytest.raises(ValueError, match="No indexed text found"):
        load_notebook_document_summaries(
            vector_store=store,
            notebook_id="research",
            document_names=["missing.txt"],
        )


def test_load_documents_rejects_empty_selection(store):
    with pytest.raises(ValueError, match="non-empty list"):
        load_notebook_documents(
            vector_store=store,
            notebook_id="research",
            document_names=[],
        )
