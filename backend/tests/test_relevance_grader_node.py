import pytest

from backend.app.agents.relevance_grader_node import (
    create_relevance_grader_node,
)


class FakeGrader:
    def __init__(self, result):
        self.result = result
        self.received_args = None

    def grade_documents(self, query, documents):
        self.received_args = {
            "query": query,
            "documents": documents,
        }
        return self.result


@pytest.fixture
def documents():
    return [
        {"id": "chunk_1", "text": "Python is a programming language."},
        {"id": "chunk_2", "text": "Cooking requires ingredients."},
    ]


@pytest.fixture
def grading_result():
    return {
        "relevant_chunks": [
            {
                "id": "chunk_1",
                "text": "Python is a programming language.",
                "relevance_grade": "yes",
            }
        ],
        "irrelevant_chunks": [
            {
                "id": "chunk_2",
                "text": "Cooking requires ingredients.",
                "relevance_grade": "no",
            }
        ],
        "needs_rewrite": False,
    }


def test_node_returns_grading_results(documents, grading_result):
    grader = FakeGrader(grading_result)
    node = create_relevance_grader_node(grader)

    result = node({
        "query": "What is Python?",
        "retrieved_chunks": documents,
    })

    assert result["relevant_chunks"] == grading_result["relevant_chunks"]
    assert result["irrelevant_chunks"] == grading_result["irrelevant_chunks"]
    assert result["needs_rewrite"] is False
    assert result["retrieval_grade_status"] == "relevant"


def test_node_passes_correct_arguments(documents, grading_result):
    grader = FakeGrader(grading_result)
    node = create_relevance_grader_node(grader)

    node({
        "query": "  What is Python?  ",
        "retrieved_chunks": documents,
    })

    assert grader.received_args == {
        "query": "What is Python?",
        "documents": documents,
    }


def test_node_handles_no_relevant_chunks(documents):
    result_data = {
        "relevant_chunks": [],
        "irrelevant_chunks": documents,
        "needs_rewrite": True,
    }
    node = create_relevance_grader_node(FakeGrader(result_data))

    result = node({
        "query": "What is Python?",
        "retrieved_chunks": documents,
    })

    assert result["relevant_chunks"] == []
    assert result["needs_rewrite"] is True
    assert result["retrieval_grade_status"] == "no_relevant_chunks"


def test_node_handles_empty_retrieved_chunks():
    result_data = {
        "relevant_chunks": [],
        "irrelevant_chunks": [],
        "needs_rewrite": True,
    }
    grader = FakeGrader(result_data)
    node = create_relevance_grader_node(grader)

    result = node({"query": "What is Python?"})

    assert grader.received_args["documents"] == []
    assert result["needs_rewrite"] is True
    assert result["retrieval_grade_status"] == "no_relevant_chunks"


def test_invalid_grader():
    with pytest.raises(ValueError):
        create_relevance_grader_node(object())


def test_state_must_be_dictionary():
    node = create_relevance_grader_node(FakeGrader({}))

    with pytest.raises(TypeError):
        node("invalid state")


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_invalid_query(query):
    node = create_relevance_grader_node(FakeGrader({}))

    with pytest.raises(ValueError):
        node({
            "query": query,
            "retrieved_chunks": [],
        })


@pytest.mark.parametrize("documents", ["invalid", None, 123])
def test_retrieved_chunks_must_be_list(documents):
    node = create_relevance_grader_node(FakeGrader({}))

    with pytest.raises(TypeError):
        node({
            "query": "What is Python?",
            "retrieved_chunks": documents,
        })


@pytest.mark.parametrize(
    "invalid_result",
    [
        None,
        [],
        {"irrelevant_chunks": [], "needs_rewrite": True},
        {"relevant_chunks": [], "needs_rewrite": True},
        {
            "relevant_chunks": "invalid",
            "irrelevant_chunks": [],
            "needs_rewrite": True,
        },
        {
            "relevant_chunks": [],
            "irrelevant_chunks": "invalid",
            "needs_rewrite": True,
        },
        {
            "relevant_chunks": [],
            "irrelevant_chunks": [],
            "needs_rewrite": "yes",
        },
    ],
)
def test_invalid_grader_results_are_rejected(invalid_result):
    node = create_relevance_grader_node(FakeGrader(invalid_result))

    with pytest.raises((TypeError, ValueError)):
        node({
            "query": "What is Python?",
            "retrieved_chunks": [],
        })
