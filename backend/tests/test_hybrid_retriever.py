
import pytest

from backend.app.retrieval import HybridRetriever


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, notebook_id, query, top_k=5):
        self.calls.append({
            "notebook_id": notebook_id,
            "query": query,
            "top_k": top_k
        })
        return self.results[:top_k]


def make_chunk(chunk_id, text=None, metadata=None):
    return {
        "id": chunk_id,
        "text": text or f"Text for {chunk_id}",
        "metadata": metadata or {"source": "test"}
    }


# -------------------------
# Constructor tests
# -------------------------

def test_initialization():
    dense = FakeRetriever([])
    bm25 = FakeRetriever([])

    retriever = HybridRetriever(dense, bm25)

    assert retriever.dense_retriever is dense
    assert retriever.bm25_retriever is bm25
    assert retriever.rrf_k == 60


def test_rejects_none_dense_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(None, FakeRetriever([]))


def test_rejects_none_bm25_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(FakeRetriever([]), None)


def test_rejects_retriever_without_retrieve_method():
    with pytest.raises(TypeError):
        HybridRetriever(object(), FakeRetriever([]))


@pytest.mark.parametrize("rrf_k", [0, -1, 1.5, True, "60", None])
def test_rejects_invalid_rrf_k(rrf_k):
    with pytest.raises(ValueError):
        HybridRetriever(
            FakeRetriever([]),
            FakeRetriever([]),
            rrf_k=rrf_k
        )


# -------------------------
# Input validation
# -------------------------

@pytest.mark.parametrize("notebook_id", ["", " ", None, 123])
def test_rejects_invalid_notebook_id(notebook_id):
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        retriever.retrieve(notebook_id, "query")


@pytest.mark.parametrize("query", ["", " ", None, 123])
def test_rejects_invalid_query(query):
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        retriever.retrieve("notebook_1", query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_rejects_invalid_top_k(top_k):
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        retriever.retrieve("notebook_1", "query", top_k)


# -------------------------
# RRF calculations
# -------------------------

def test_rrf_score_for_chunk_in_both_retrievers():
    dense = FakeRetriever([
        make_chunk("A"),
        make_chunk("B")
    ])

    bm25 = FakeRetriever([
        make_chunk("B"),
        make_chunk("A")
    ])

    retriever = HybridRetriever(dense, bm25)

    results = retriever.retrieve("nb1", "query")

    scores = {item["id"]: item["rrf_score"] for item in results}

    expected_a = (1 / 61) + (1 / 62)
    expected_b = (1 / 62) + (1 / 61)

    assert scores["A"] == pytest.approx(expected_a)
    assert scores["B"] == pytest.approx(expected_b)


def test_chunk_ranked_first_in_both_retrievers_wins():
    dense = FakeRetriever([
        make_chunk("A"),
        make_chunk("B")
    ])

    bm25 = FakeRetriever([
        make_chunk("A"),
        make_chunk("C")
    ])

    retriever = HybridRetriever(dense, bm25)

    results = retriever.retrieve("nb1", "query")

    assert results[0]["id"] == "A"


def test_rrf_ranking_combines_both_rankings():
    dense = FakeRetriever([
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C")
    ])

    bm25 = FakeRetriever([
        make_chunk("C"),
        make_chunk("B"),
        make_chunk("A")
    ])

    retriever = HybridRetriever(dense, bm25)

    results = retriever.retrieve("nb1", "query")

    assert len(results) == 3
    assert {item["id"] for item in results} == {"A", "B", "C"}


# -------------------------
# Duplicate handling
# -------------------------

def test_duplicate_chunks_are_removed():
    dense = FakeRetriever([
        make_chunk("A"),
        make_chunk("B")
    ])

    bm25 = FakeRetriever([
        make_chunk("A"),
        make_chunk("C")
    ])

    retriever = HybridRetriever(dense, bm25)

    results = retriever.retrieve("nb1", "query")

    ids = [item["id"] for item in results]

    assert len(ids) == len(set(ids))
    assert len(ids) == 3


# -------------------------
# Empty results
# -------------------------

def test_empty_dense_results():
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([make_chunk("A")])
    )

    results = retriever.retrieve("nb1", "query")

    assert len(results) == 1
    assert results[0]["id"] == "A"


def test_empty_bm25_results():
    retriever = HybridRetriever(
        FakeRetriever([make_chunk("A")]),
        FakeRetriever([])
    )

    results = retriever.retrieve("nb1", "query")

    assert len(results) == 1
    assert results[0]["id"] == "A"


def test_both_retrievers_return_empty_results():
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([])
    )

    assert retriever.retrieve("nb1", "query") == []


# -------------------------
# Top-k behavior
# -------------------------

def test_respects_top_k():
    dense = FakeRetriever([
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C")
    ])

    bm25 = FakeRetriever([
        make_chunk("D"),
        make_chunk("E")
    ])

    retriever = HybridRetriever(dense, bm25)

    results = retriever.retrieve("nb1", "query", top_k=2)

    assert len(results) == 2


def test_top_k_is_forwarded_to_both_retrievers():
    dense = FakeRetriever([])
    bm25 = FakeRetriever([])

    retriever = HybridRetriever(dense, bm25)

    retriever.retrieve("nb1", "query", top_k=3)

    assert dense.calls[0]["top_k"] == 3
    assert bm25.calls[0]["top_k"] == 3


# -------------------------
# Notebook and query forwarding
# -------------------------

def test_forwards_notebook_id_and_query():
    dense = FakeRetriever([])
    bm25 = FakeRetriever([])

    retriever = HybridRetriever(dense, bm25)

    retriever.retrieve("notebook_123", "machine learning")

    for call in [dense.calls[0], bm25.calls[0]]:
        assert call["notebook_id"] == "notebook_123"
        assert call["query"] == "machine learning"


# -------------------------
# Result preservation
# -------------------------

def test_preserves_chunk_text_and_metadata():
    metadata = {
        "source": "document.pdf",
        "page": 5
    }

    chunk = make_chunk(
        "chunk_1",
        "Machine learning content",
        metadata
    )

    retriever = HybridRetriever(
        FakeRetriever([chunk]),
        FakeRetriever([])
    )

    results = retriever.retrieve("nb1", "machine learning")

    assert results[0]["id"] == "chunk_1"
    assert results[0]["text"] == "Machine learning content"
    assert results[0]["metadata"] == metadata
    assert "rrf_score" in results[0]


# -------------------------
# Invalid retrieval outputs
# -------------------------

def test_rejects_non_list_dense_results():
    retriever = HybridRetriever(
        FakeRetriever(None),
        FakeRetriever([])
    )

    with pytest.raises(TypeError):
        retriever.retrieve("nb1", "query")


def test_rejects_non_list_bm25_results():
    retriever = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever(None)
    )

    with pytest.raises(TypeError):
        retriever.retrieve("nb1", "query")


def test_rejects_invalid_chunk():
    retriever = HybridRetriever(
        FakeRetriever(["invalid"]),
        FakeRetriever([])
    )

    with pytest.raises(TypeError):
        retriever.retrieve("nb1", "query")


def test_rejects_chunk_without_id():
    retriever = HybridRetriever(
        FakeRetriever([{"text": "No ID"}]),
        FakeRetriever([])
    )

    with pytest.raises(ValueError):
        retriever.retrieve("nb1", "query")
