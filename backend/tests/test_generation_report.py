import json

from backend.app.evaluation.generation_report import (
    generate_generation_report
)


class FakeAnswerEvaluator:
    def evaluate_answer(self, question, answer, chunks):
        return {
            "faithfulness_score": 0.95,
            "relevance_score": 0.90,
            "is_faithful": True,
            "is_relevant": True,
            "hallucination_detected": False,
            "unsupported_claims": [],
            "should_abstain": False,
            "explanation": "The answer is supported by the context.",
            "passed": True
        }


def test_generate_generation_report(tmp_path):
    output_file = tmp_path / "reports" / "generation_report.json"

    report = generate_generation_report(
        answer_evaluator=FakeAnswerEvaluator(),
        question="What is NLP?",
        answer="NLP is natural language processing.",
        chunks=["NLP is natural language processing."],
        output_path=str(output_file)
    )

    assert report["generation_evaluation"]["relevance_score"] == 0.90
    assert report["faithfulness_evaluation"]["faithfulness_score"] == 0.95
    assert report["overall_passed"] is True
    assert output_file.exists()

    with output_file.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report == report


def test_generate_generation_report_fails_if_generation_fails(tmp_path):
    class FailingEvaluator:
        def evaluate_answer(self, question, answer, chunks):
            return {
                "faithfulness_score": 0.95,
                "relevance_score": 0.40,
                "is_faithful": True,
                "is_relevant": False,
                "hallucination_detected": False,
                "unsupported_claims": [],
                "should_abstain": False,
                "explanation": "The answer is not relevant.",
                "passed": False
            }

    report = generate_generation_report(
        answer_evaluator=FailingEvaluator(),
        question="What is NLP?",
        answer="An unrelated answer.",
        chunks=[],
        output_path=str(tmp_path / "failed_report.json")
    )

    assert report["generation_evaluation"]["generation_passed"] is False
    assert report["overall_passed"] is False


def test_generate_generation_report_fails_if_faithfulness_fails(tmp_path):
    class UnfaithfulEvaluator:
        def evaluate_answer(self, question, answer, chunks):
            return {
                "faithfulness_score": 0.30,
                "relevance_score": 0.90,
                "is_faithful": False,
                "is_relevant": True,
                "hallucination_detected": True,
                "unsupported_claims": ["Unsupported claim."],
                "should_abstain": False,
                "explanation": "The answer contains an unsupported claim.",
                "passed": False
            }

    report = generate_generation_report(
        answer_evaluator=UnfaithfulEvaluator(),
        question="What is NLP?",
        answer="An unsupported answer.",
        chunks=[],
        output_path=str(tmp_path / "unfaithful_report.json")
    )

    assert report["faithfulness_evaluation"]["faithfulness_passed"] is False
    assert report["overall_passed"] is False