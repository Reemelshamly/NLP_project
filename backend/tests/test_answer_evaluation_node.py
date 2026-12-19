
import pytest

from backend.app.agents.answer_evaluation_node import (
    create_answer_evaluation_node,
)


class FakeEvaluator:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def evaluate_answer(self, question, answer, chunks):
        self.calls.append({
            "question": question,
            "answer": answer,
            "chunks": chunks,
        })
        return self.result


@pytest.fixture
def valid_result():
    return {
        "faithfulness_score": 0.95,
        "relevance_score": 0.90,
        "is_faithful": True,
        "is_relevant": True,
        "hallucination_detected": False,
        "unsupported_claims": [],
        "should_abstain": False,
        "explanation": "The answer is supported.",
        "passed": True,
    }


@pytest.fixture
def state():
    return {
        "query": "Which language is used?",
        "answer": "The project uses Python.",
        "relevant_chunks": [
            {"text": "The project uses Python."}
        ],
    }


def test_successful_evaluation(valid_result, state):
    evaluator = FakeEvaluator(valid_result)
    node = create_answer_evaluation_node(evaluator)

    result = node(state)

    assert result["answer_evaluation"] == valid_result
    assert result["answer_evaluation_status"] == "passed"
    assert len(evaluator.calls) == 1


def test_failed_evaluation(valid_result, state):
    valid_result["passed"] = False
    valid_result["should_abstain"] = False

    evaluator = FakeEvaluator(valid_result)
    result = create_answer_evaluation_node(evaluator)(state)

    assert result["answer_evaluation_status"] == "failed"


def test_abstention_result(valid_result, state):
    valid_result["passed"] = False
    valid_result["should_abstain"] = True

    evaluator = FakeEvaluator(valid_result)
    result = create_answer_evaluation_node(evaluator)(state)

    assert result["answer_evaluation"]["should_abstain"] is True
    assert result["answer_evaluation_status"] == "failed"


def test_invalid_evaluator():
    with pytest.raises(ValueError):
        create_answer_evaluation_node(object())


def test_invalid_state_type(valid_result):
    node = create_answer_evaluation_node(FakeEvaluator(valid_result))

    with pytest.raises(TypeError):
        node([])


@pytest.mark.parametrize("query, answer", [
    ("", "Some answer"),
    ("   ", "Some answer"),
    ("Some question", ""),
    ("Some question", "   "),
])
def test_empty_query_or_answer(valid_result, query, answer, state):
    state["query"] = query
    state["answer"] = answer

    node = create_answer_evaluation_node(FakeEvaluator(valid_result))

    with pytest.raises(ValueError):
        node(state)


def test_invalid_chunks(valid_result, state):
    state["relevant_chunks"] = "invalid"

    node = create_answer_evaluation_node(FakeEvaluator(valid_result))

    with pytest.raises(TypeError):
        node(state)


def test_invalid_evaluation_result(state):
    evaluator = FakeEvaluator(None)
    node = create_answer_evaluation_node(evaluator)

    with pytest.raises(TypeError):
        node(state)


def test_missing_passed_field(state):
    evaluator = FakeEvaluator({
        "should_abstain": False,
    })

    node = create_answer_evaluation_node(evaluator)

    with pytest.raises(ValueError):
        node(state)
