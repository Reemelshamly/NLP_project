import json

import pytest

from backend.app.generation.answer_evaluator import AnswerEvaluator


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages
        return self.response


@pytest.fixture
def chunks():
    return [
        {
            "text": "The project uses Python for backend development.",
            "metadata": {
                "document_name": "project.pdf",
                "page_number": 5,
            },
        }
    ]


@pytest.fixture
def valid_result():
    return {
        "faithfulness_score": 0.95,
        "relevance_score": 0.90,
        "unsupported_claims": [],
        "should_abstain": False,
        "explanation": "The answer is supported by the document.",
    }


def test_successful_evaluation(chunks, valid_result):
    llm = FakeLLM(json.dumps(valid_result))
    evaluator = AnswerEvaluator(llm)

    result = evaluator.evaluate_answer(
        "Which language is used?",
        "The project uses Python.",
        chunks,
    )

    assert result["is_faithful"] is True
    assert result["is_relevant"] is True
    assert result["hallucination_detected"] is False
    assert result["passed"] is True

    assert "project.pdf" in llm.received_messages[1]["content"]
    assert "Page 5" in llm.received_messages[1]["content"]


def test_unsupported_claim_detected(chunks, valid_result):
    valid_result["unsupported_claims"] = ["The project uses Java."]
    llm = FakeLLM(json.dumps(valid_result))

    result = AnswerEvaluator(llm).evaluate_answer(
        "Which language is used?",
        "The project uses Python and Java.",
        chunks,
    )

    assert result["hallucination_detected"] is True
    assert result["passed"] is False


def test_low_faithfulness_score(chunks, valid_result):
    valid_result["faithfulness_score"] = 0.3
    llm = FakeLLM(json.dumps(valid_result))

    result = AnswerEvaluator(llm).evaluate_answer(
        "Which language is used?",
        "The project uses Python.",
        chunks,
    )

    assert result["is_faithful"] is False
    assert result["hallucination_detected"] is True
    assert result["passed"] is False


def test_irrelevant_answer(chunks, valid_result):
    valid_result["relevance_score"] = 0.2
    llm = FakeLLM(json.dumps(valid_result))

    result = AnswerEvaluator(llm).evaluate_answer(
        "Which language is used?",
        "The document is five pages long.",
        chunks,
    )

    assert result["is_relevant"] is False
    assert result["passed"] is False


def test_insufficient_context_requires_abstention(valid_result):
    valid_result["should_abstain"] = True
    llm = FakeLLM(json.dumps(valid_result))

    result = AnswerEvaluator(llm).evaluate_answer(
        "Who is the project manager?",
        "I cannot determine this from the available documents.",
        [],
    )

    assert result["should_abstain"] is True
    assert result["passed"] is False
    assert "No relevant document context was found." in (
        llm.received_messages[1]["content"]
    )


def test_invalid_client():
    with pytest.raises(TypeError):
        AnswerEvaluator(object())


@pytest.mark.parametrize("question, answer", [
    ("", "Some answer"),
    ("   ", "Some answer"),
    ("Some question", ""),
    ("Some question", "   "),
])
def test_empty_question_or_answer(question, answer, chunks):
    evaluator = AnswerEvaluator(FakeLLM("{}"))

    with pytest.raises(ValueError):
        evaluator.evaluate_answer(question, answer, chunks)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        AnswerEvaluator(
            FakeLLM("{}"),
            faithfulness_threshold=threshold,
        )


def test_invalid_json_response(chunks):
    evaluator = AnswerEvaluator(FakeLLM("not valid JSON"))

    with pytest.raises(ValueError, match="valid JSON"):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)


def test_missing_required_field(chunks):
    evaluator = AnswerEvaluator(FakeLLM('{"faithfulness_score": 0.9}'))

    with pytest.raises(ValueError, match="missing required fields"):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)


def test_invalid_score(chunks, valid_result):
    valid_result["faithfulness_score"] = 1.5
    evaluator = AnswerEvaluator(FakeLLM(json.dumps(valid_result)))

    with pytest.raises(ValueError, match="faithfulness_score"):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)


def test_non_string_evaluator_response(chunks):
    evaluator = AnswerEvaluator(FakeLLM(None))

    with pytest.raises(TypeError):
        evaluator.evaluate_answer("Question?", "Answer.", chunks)