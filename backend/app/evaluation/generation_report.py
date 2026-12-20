
"""Generate and save generation and faithfulness evaluation reports."""

import json
from pathlib import Path

from backend.app.evaluation.faithfulness_evaluator import evaluate_faithfulness


def generate_generation_report(
    answer_evaluator,
    question: str,
    answer: str,
    chunks: list,
    output_path: str = "generation_report.json"
) -> dict:
    """Evaluate a generated answer and save a JSON report."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")

    raw_result = answer_evaluator.evaluate_answer(
        question=question,
        answer=answer,
        chunks=chunks
    )

    generation_metrics = {
        "relevance_score": raw_result["relevance_score"],
        "is_relevant": raw_result["is_relevant"],
        "generation_passed": raw_result["passed"],
        "should_abstain": raw_result["should_abstain"],
        "explanation": raw_result["explanation"]
    }

    faithfulness_metrics = evaluate_faithfulness(raw_result)

    report = {
        "question": question,
        "answer": answer,
        "generation_evaluation": generation_metrics,
        "faithfulness_evaluation": faithfulness_metrics,
        "overall_passed": (
            generation_metrics["generation_passed"]
            and faithfulness_metrics["faithfulness_passed"]
        )
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report
