import pytest

from backend.app.evaluation.generation_evaluator import evaluate_generation


class FakeAnswerEvaluator:
    def evaluate_answer(self, question, answer, chunks):
        return {
            "faithfulness_score": 0.9,
            "relevance_score": 0.85,
            "is_faithful": True,
            "is_relevant": True,
            "hallucination_detected": False,
            "unsupported_claims": [],
            "should_abstain": False,
            "explanation": "The answer is supported by the context.",
            "passed": True
        }


def test_evaluate_generation_success():
    evaluator = FakeAnswerEvaluator()

    result = evaluate_generation(
        evaluator,
        "What is NLP?",
        "NLP is natural language processing.",
        ["NLP is natural language processing."]
    )

    assert result["relevance_score"] == 0.85
    assert result["is_relevant"] is True
    assert result["generation_passed"] is True
    assert result["should_abstain"] is False


def test_evaluate_generation_invalid_evaluator():
    with pytest.raises(TypeError):
        evaluate_generation(
            object(),
            "What is NLP?",
            "NLP is natural language processing.",
            []
        )


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_evaluate_generation_invalid_question(question):
    with pytest.raises(ValueError):
        evaluate_generation(
            FakeAnswerEvaluator(),
            question,
            "A valid answer.",
            []
        )


@pytest.mark.parametrize("answer", ["", "   ", None, 123])
def test_evaluate_generation_invalid_answer(answer):
    with pytest.raises(ValueError):
        evaluate_generation(
            FakeAnswerEvaluator(),
            "A valid question?",
            answer,
            []
        )