
import json

import pytest

from backend.app.generation.quiz_generator import QuizGenerator


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages
        return self.response


def make_quiz(count=1):
    return {
        "questions": [
            {
                "question": f"What is question {i + 1}?",
                "options": ["A", "B", "C", "D"],
                "correct_answer": "A",
                "explanation": "The document supports answer A.",
            }
            for i in range(count)
        ]
    }


def make_true_false_quiz(count=1):
    return {
        "questions": [
            {
                "question": f"Statement {i + 1} is supported by the document.",
                "options": ["True", "False"],
                "correct_answer": "True",
                "explanation": "The document supports this statement.",
            }
            for i in range(count)
        ]
    }


def test_successful_quiz_generation():
    response = json.dumps(make_quiz(2))
    llm = FakeLLM(response)
    generator = QuizGenerator(llm)

    result = generator.generate_quiz("Sample document.", 2)

    assert len(result) == 2
    assert result[0]["correct_answer"] == "A"
    assert result[0]["explanation"]
    assert len(result[0]["options"]) == 4


def test_true_false_quiz_generation_and_prompt():
    llm = FakeLLM(json.dumps(make_true_false_quiz(2)))
    generator = QuizGenerator(llm)

    result = generator.generate_quiz(
        "Sample document.",
        2,
        question_type="true_false",
    )

    assert len(result) == 2
    assert result[0]["options"] == ["True", "False"]
    assert result[0]["correct_answer"] == "True"
    assert "true/false" in llm.received_messages[0]["content"]
    assert '["True", "False"]' in llm.received_messages[1]["content"]


def test_true_false_requires_true_and_false_options():
    quiz = make_true_false_quiz()
    quiz["questions"][0]["options"] = ["Yes", "No"]
    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="must use 'True' and 'False'"):
        generator.generate_quiz(
            "Sample document.",
            num_questions=1,
            question_type="true_false",
        )


def test_true_false_requires_two_options():
    quiz = make_true_false_quiz()
    quiz["questions"][0]["options"] = ["True"]
    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="exactly two options"):
        generator.generate_quiz(
            "Sample document.",
            num_questions=1,
            question_type="true_false",
        )


def test_unsupported_question_type_is_rejected():
    generator = QuizGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError, match="question_type must be"):
        generator.generate_quiz(
            "Sample document.",
            question_type="short_answer",
        )


def test_default_question_count():
    response = json.dumps(make_quiz(5))
    generator = QuizGenerator(FakeLLM(response))

    result = generator.generate_quiz("Sample document.")

    assert len(result) == 5


def test_prompt_contains_document_and_question_count():
    llm = FakeLLM(json.dumps(make_quiz(1)))
    generator = QuizGenerator(llm)

    generator.generate_quiz("Important document content.", 1)

    user_prompt = llm.received_messages[1]["content"]

    assert "Important document content." in user_prompt
    assert "exactly 1" in user_prompt


def test_invalid_llm_client():
    with pytest.raises(TypeError):
        QuizGenerator(object())


def test_empty_document():
    generator = QuizGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError):
        generator.generate_quiz("   ")


def test_invalid_question_count():
    generator = QuizGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError):
        generator.generate_quiz("Document.", 0)


def test_question_count_must_be_integer():
    generator = QuizGenerator(FakeLLM("{}"))

    with pytest.raises(TypeError):
        generator.generate_quiz("Document.", 2.5)


def test_invalid_json_response():
    generator = QuizGenerator(FakeLLM("not valid json"))

    with pytest.raises(ValueError, match="invalid JSON"):
        generator.generate_quiz("Document.", 1)


def test_wrong_number_of_questions():
    generator = QuizGenerator(FakeLLM(json.dumps(make_quiz(1))))

    with pytest.raises(ValueError, match="Expected 2 questions"):
        generator.generate_quiz("Document.", 2)


def test_question_must_have_four_options():
    quiz = make_quiz()
    quiz["questions"][0]["options"] = ["A", "B", "C"]

    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="four options"):
        generator.generate_quiz("Document.", 1)


def test_duplicate_options_are_rejected():
    quiz = make_quiz()
    quiz["questions"][0]["options"] = ["A", "A", "C", "D"]

    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="duplicate"):
        generator.generate_quiz("Document.", 1)


def test_invalid_correct_answer():
    quiz = make_quiz()
    quiz["questions"][0]["correct_answer"] = "Unknown"

    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="correct answer"):
        generator.generate_quiz("Document.", 1)


def test_empty_explanation_is_rejected():
    quiz = make_quiz()
    quiz["questions"][0]["explanation"] = " "

    generator = QuizGenerator(FakeLLM(json.dumps(quiz)))

    with pytest.raises(ValueError, match="explanation"):
        generator.generate_quiz("Document.", 1)


def test_non_string_llm_response():
    generator = QuizGenerator(FakeLLM(None))

    with pytest.raises(TypeError):
        generator.generate_quiz("Document.", 1)


def test_empty_llm_response():
    generator = QuizGenerator(FakeLLM("  "))

    with pytest.raises(ValueError):
        generator.generate_quiz("Document.", 1)
