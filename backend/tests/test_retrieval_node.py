import pytest

from backend.app.agents.retrieval_node import create_retrieval_node


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.received_args = None

    def retrieve(self, notebook_id, query, top_k=5, document_names=None):
        self.received_args = {
            "notebook_id": notebook_id,
            "query": query,
            "top_k": top_k,
        }
        if document_names is not None:
            self.received_args["document_names"] = document_names
        return self.results


@pytest.fixture
def chunks():
    return [
        {
            "id": "chunk_1",
            "text": "Python is a programming language.",
            "metadata": {"source": "python.pdf"},
            "distance": 0.1,
        },
        {
            "id": "chunk_2",
            "text": "Python supports object-oriented programming.",
            "metadata": {"source": "python.pdf"},
            "distance": 0.2,
        },
    ]


def test_retrieval_node_returns_chunks(chunks):
    retriever = FakeRetriever(chunks)
    node = create_retrieval_node(retriever)

    result = node({
        "query": "What is Python?",
        "notebook_id": "notebook_1",
    })

    assert result["retrieved_chunks"] == chunks
    assert result["retrieval_status"] == "success"


def test_retrieval_node_passes_correct_arguments(chunks):
    retriever = FakeRetriever(chunks)
    node = create_retrieval_node(retriever, top_k=3)

    node({
        "query": "  What is Python?  ",
        "notebook_id": "notebook_1",
    })

    assert retriever.received_args == {
        "notebook_id": "notebook_1",
        "query": "What is Python?",
        "top_k": 3,
    }


def test_retrieval_node_passes_selected_document_names(chunks):
    retriever = FakeRetriever(chunks)
    node = create_retrieval_node(retriever)

    node({
        "query": "What is Python?",
        "notebook_id": "notebook_1",
        "selected_document_names": ["python.pdf"],
    })

    assert retriever.received_args["document_names"] == ["python.pdf"]


def test_retrieval_node_handles_empty_results():
    retriever = FakeRetriever([])
    node = create_retrieval_node(retriever)

    result = node({
        "query": "What is Python?",
        "notebook_id": "notebook_1",
    })

    assert result["retrieved_chunks"] == []
    assert result["retrieval_status"] == "empty"


def test_invalid_retriever():
    with pytest.raises(ValueError):
        create_retrieval_node(object())


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        create_retrieval_node(FakeRetriever([]), top_k=top_k)


def test_state_must_be_dictionary():
    node = create_retrieval_node(FakeRetriever([]))

    with pytest.raises(TypeError):
        node("invalid state")


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_invalid_query(query):
    node = create_retrieval_node(FakeRetriever([]))

    with pytest.raises(ValueError):
        node({
            "query": query,
            "notebook_id": "notebook_1",
        })


@pytest.mark.parametrize("notebook_id", ["", "   ", None, 123])
def test_invalid_notebook_id(notebook_id):
    node = create_retrieval_node(FakeRetriever([]))

    with pytest.raises(ValueError):
        node({
            "query": "What is Python?",
            "notebook_id": notebook_id,
        })


def test_retriever_must_return_list():
    node = create_retrieval_node(FakeRetriever(None))

    with pytest.raises(TypeError, match="must return a list"):
        node({
            "query": "What is Python?",
            "notebook_id": "notebook_1",
        })


@pytest.mark.parametrize(
    "invalid_chunk",
    [
        None,
        "invalid",
        {},
        {"text": ""},
        {"text": "   "},
        {"text": None},
        {"text": 123},
    ],
)
def test_invalid_retrieved_chunks(invalid_chunk):
    node = create_retrieval_node(FakeRetriever([invalid_chunk]))

    with pytest.raises((TypeError, ValueError)):
        node({
            "query": "What is Python?",
            "notebook_id": "notebook_1",
        })