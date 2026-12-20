import pytest

from backend.app.agents.answer_retry_node import (
    create_answer_retry_node,
)


class FakeGenerator:
    def __init__(self, answer="Regenerated answer"):
        self.answer = answer
        self.calls = []

    def generate_answer(self, question, chunks):
        self.calls.append({
            "question": question,
            "chunks": chunks,
        })
        return self.answer


class FakeRewriter:
    def __init__(self):
        self.calls = []

    def rewrite_query(self, query):
        self.calls.append(query)
        return "refined supporting-evidence query"


class FakeRetriever:
    def __init__(self):
        self.calls = []
        self.chunks = [{
            "id": "fresh-chunk",
            "text": "Fresh evidence from the selected lecture.",
            "metadata": {"document_name": "lecture.pdf"},
        }]

    def retrieve(self, notebook_id, query, top_k, document_names=None):
        self.calls.append({
            "notebook_id": notebook_id,
            "query": query,
            "top_k": top_k,
            "document_names": document_names,
        })
        return self.chunks


class FakeGrader:
    def grade_documents(self, query, documents):
        return {
            "relevant_chunks": documents,
            "irrelevant_chunks": [],
            "needs_rewrite": False,
        }


@pytest.fixture
def state():
    return {
        "query": "What language does the project use?",
        "relevant_chunks": [
            {"text": "The project uses Python."}
        ],
        "answer_retry_count": 0,
        "retry_count": 1,
    }


def test_successful_retry(state):
    generator = FakeGenerator()
    node = create_answer_retry_node(generator)

    result = node(state)

    assert result["answer"] == "Regenerated answer"
    assert result["answer_retry_count"] == 1
    assert result["answer_retry_status"] == "retried"
    assert len(generator.calls) == 1


def test_retry_preserves_retrieval_retry_count(state):
    generator = FakeGenerator()
    node = create_answer_retry_node(generator)

    result = node(state)

    assert state["retry_count"] == 1
    assert "retry_count" not in result


def test_retry_refines_query_retrieves_and_grades_selected_sources(state):
    generator = FakeGenerator()
    rewriter = FakeRewriter()
    retriever = FakeRetriever()
    node = create_answer_retry_node(
        generator,
        rewriter=rewriter,
        retriever=retriever,
        grader=FakeGrader(),
        top_k=7,
    )
    state.update({
        "original_query": state["query"],
        "notebook_id": "course-notebook",
        "selected_document_names": ["lecture.pdf"],
        "answer_evaluation": {
            "explanation": "The answer lacked evidence for the definition.",
            "unsupported_claims": ["It was invented."],
        },
    })

    result = node(state)

    assert "lacked evidence" in rewriter.calls[0]
    assert "It was invented." in rewriter.calls[0]
    assert retriever.calls == [{
        "notebook_id": "course-notebook",
        "query": "refined supporting-evidence query",
        "top_k": 7,
        "document_names": ["lecture.pdf"],
    }]
    assert generator.calls[0]["question"] == state["original_query"]
    assert generator.calls[0]["chunks"] == retriever.chunks
    assert result["retrieved_chunks"] == retriever.chunks
    assert result["refined_query"] == "refined supporting-evidence query"


def test_retry_exhausted(state):
    state["answer_retry_count"] = 2

    generator = FakeGenerator()
    node = create_answer_retry_node(generator, max_retries=2)

    result = node(state)

    assert result["answer_retry_status"] == "exhausted"
    assert result["answer_retry_count"] == 2
    assert len(generator.calls) == 0


def test_invalid_generator():
    with pytest.raises(ValueError):
        create_answer_retry_node(object())


def test_invalid_max_retries():
    with pytest.raises(ValueError):
        create_answer_retry_node(FakeGenerator(), max_retries=-1)


def test_invalid_state():
    node = create_answer_retry_node(FakeGenerator())

    with pytest.raises(TypeError):
        node([])


def test_empty_query(state):
    state["query"] = " "

    node = create_answer_retry_node(FakeGenerator())

    with pytest.raises(ValueError):
        node(state)


def test_invalid_chunks(state):
    state["relevant_chunks"] = "invalid"

    node = create_answer_retry_node(FakeGenerator())

    with pytest.raises(TypeError):
        node(state)


def test_invalid_retry_count(state):
    state["answer_retry_count"] = -1

    node = create_answer_retry_node(FakeGenerator())

    with pytest.raises(ValueError):
        node(state)


def test_empty_generated_answer(state):
    generator = FakeGenerator(answer=" ")

    node = create_answer_retry_node(generator)

    with pytest.raises(ValueError):
        node(state)