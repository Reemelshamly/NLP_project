
import pytest

from backend.app.retrieval import BM25Retriever


class FakeCollection:
    def __init__(self, ids=None, documents=None, metadatas=None):
        self.ids = ids or []
        self.documents = documents or []
        self.metadatas = metadatas or []

    def get(self, include=None):
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas
        }


class FakeVectorStore:
    def __init__(self, collections):
        self.collections = collections
        self.requested_notebook = None

    def get_notebook(self, notebook_id):
        self.requested_notebook = notebook_id

        if notebook_id not in self.collections:
            raise ValueError("Notebook does not exist")

        return self.collections[notebook_id]


@pytest.fixture
def vector_store():
    return FakeVectorStore({
        "notebook_1": FakeCollection(
            ids=["chunk1", "chunk2", "chunk3"],
            documents=[
                "Quantum computing uses quantum bits.",
                "Cooking recipes use fresh ingredients.",
                "Quantum computers process information."
            ],
            metadatas=[
                {"document_id": "doc1", "page": 1},
                {"document_id": "doc2", "page": 2},
                {"document_id": "doc3", "page": 3}
            ]
        ),
        "notebook_2": FakeCollection(
            ids=["chunk4"],
            documents=["This notebook discusses gardening."],
            metadatas=[{"document_id": "doc4"}]
        )
    })


@pytest.fixture
def retriever(vector_store):
    return BM25Retriever(vector_store)


def test_retrieves_relevant_chunks(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "quantum computing",
        top_k=3
    )

    assert len(results) == 3
    assert results[0]["id"] == "chunk1"
    assert results[0]["score"] > results[1]["score"]


def test_results_are_sorted_by_score(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "quantum",
        top_k=3
    )

    scores = [result["score"] for result in results]

    assert scores == sorted(scores, reverse=True)


def test_top_k_limit(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "quantum",
        top_k=1
    )

    assert len(results) == 1


def test_preserves_original_metadata(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "quantum",
        top_k=3
    )

    first_result = next(
        result for result in results
        if result["id"] == "chunk1"
    )

    assert first_result["metadata"] == {
        "document_id": "doc1",
        "page": 1
    }


def test_preserves_original_text_and_ids(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "quantum",
        top_k=3
    )

    result = next(
        item for item in results
        if item["id"] == "chunk1"
    )

    assert result["text"] == "Quantum computing uses quantum bits."


def test_notebook_isolation(retriever, vector_store):
    results = retriever.retrieve(
        "notebook_2",
        "gardening"
    )

    assert vector_store.requested_notebook == "notebook_2"
    assert len(results) == 1
    assert results[0]["id"] == "chunk4"


def test_empty_notebook(vector_store):
    vector_store.collections["empty"] = FakeCollection()

    retriever = BM25Retriever(vector_store)

    assert retriever.retrieve("empty", "anything") == []


def test_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("notebook_1", "")


def test_whitespace_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("notebook_1", "   ")


def test_invalid_notebook_id(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("", "quantum")


def test_nonexistent_notebook(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("missing", "quantum")


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, None])
def test_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("notebook_1", "quantum", top_k)


def test_tokenization_handles_unicode():
    tokens = BM25Retriever._tokenize(
        "Machine Learning تعلم الآلة"
    )

    assert "machine" in tokens
    assert "learning" in tokens
    assert "تعلم" in tokens
    assert "الآلة" in tokens


def test_punctuation_only_query_returns_empty(retriever):
    results = retriever.retrieve(
        "notebook_1",
        "!!! ??? ..."
    )

    assert results == []


def test_constructor_rejects_none():
    with pytest.raises(ValueError):
        BM25Retriever(None)
