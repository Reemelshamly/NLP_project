
"""Generation quality evaluation using the existing AnswerEvaluator."""


def evaluate_generation(
    answer_evaluator,
    question: str,
    answer: str,
    chunks: list
) -> dict:
    """
    Evaluate a generated answer for relevance and overall quality.

    Reuses the existing AnswerEvaluator to avoid duplicating
    LLM-based evaluation logic.
    """

    if not callable(
        getattr(answer_evaluator, "evaluate_answer", None)
    ):
        raise TypeError(
            "answer_evaluator must provide evaluate_answer()"
        )

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")

    result = answer_evaluator.evaluate_answer(
        question=question,
        answer=answer,
        chunks=chunks
    )

    return {
        "relevance_score": result["relevance_score"],
        "is_relevant": result["is_relevant"],
        "generation_passed": result["passed"],
        "should_abstain": result["should_abstain"],
        "explanation": result["explanation"]
    }
