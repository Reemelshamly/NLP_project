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