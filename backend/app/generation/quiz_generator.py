
"""Document-grounded multiple-choice and true/false quiz generation."""

import json
from typing import Any, Dict, List


class QuizGenerator:
    """Generate and validate quizzes using an injected LLM."""

    def __init__(self, llm_client: Any):
        if llm_client is None or not callable(
            getattr(llm_client, "generate", None)
        ):
            raise TypeError(
                "llm_client must provide a callable generate(messages) method"
            )

        self.llm_client = llm_client

    def _build_messages(
        self,
        text: str,
        num_questions: int,
        question_type: str,
    ) -> List[Dict[str, str]]:
        """Build structured quiz-generation prompts."""

        if question_type == "true_false":
            question_type_label = "true/false"
            question_guidance = (
                "Create true/false questions and write each as a factual statement that can be "
                "judged true or false. Every question must have the options "
                '["True", "False"] and one correct answer.'
            )
            options_json = '["True", "False"]'
            correct_answer_json = '"True" or "False"'
        else:
            question_type_label = "multiple-choice"
            question_guidance = (
                "Create clear, unambiguous multiple-choice questions. "
                "Each question must have exactly four distinct options "
                "and exactly one correct answer."
            )
            options_json = '["Option A", "Option B", "Option C", "Option D"]'
            correct_answer_json = '"Option A"'

        system_prompt = (
            "You are an educational quiz-generation assistant helping "
            "university students study. "
            "Generate questions using only the supplied document. "
            "Do not invent facts or use outside knowledge. "
            f"{question_guidance} "
            "Return valid JSON only, without Markdown fences."
        )

        user_prompt = f"""
Create exactly {num_questions} {question_type_label} questions
based on the following document.

Return JSON in this exact structure:

{{
    "questions": [
        {{
            "question": "Question text",
            "options": {options_json},
            "correct_answer": {correct_answer_json},
            "explanation": "Explanation based on the document."
        }}
    ]
}}

Document:
{text}
"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _validate_questions(
        self,
        data: Any,
        expected_count: int,
        question_type: str,
    ) -> List[Dict[str, Any]]:
        """Validate the generated quiz structure and its answers."""

        if not isinstance(data, dict):
            raise ValueError("Quiz response must be a JSON object")

        questions = data.get("questions")

        if not isinstance(questions, list):
            raise ValueError("'questions' must be a list")

        if len(questions) != expected_count:
            raise ValueError(
                f"Expected {expected_count} questions, "
                f"received {len(questions)}"
            )

        validated = []

        for index, item in enumerate(questions):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Question {index + 1} must be an object"
                )

            question = item.get("question")
            options = item.get("options")
            correct_answer = item.get("correct_answer")
            explanation = item.get("explanation")
            expected_options = 2 if question_type == "true_false" else 4
            expected_options_word = "two" if expected_options == 2 else "four"

            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"Question {index + 1} has invalid question text"
                )

            if (
                not isinstance(options, list)
                or len(options) != expected_options
            ):
                raise ValueError(
                    f"Question {index + 1} must have exactly "
                    f"{expected_options_word} options"
                )

            if any(
                not isinstance(option, str) or not option.strip()
                for option in options
            ):
                raise ValueError(
                    f"Question {index + 1} has an invalid option"
                )

            normalized_options = [option.strip() for option in options]

            if len(set(normalized_options)) != expected_options:
                raise ValueError(
                    f"Question {index + 1} has duplicate options"
                )

            if (
                question_type == "true_false"
                and set(normalized_options) != {"True", "False"}
            ):
                raise ValueError(
                    f"Question {index + 1} must use 'True' and 'False' options"
                )

            if (
                not isinstance(correct_answer, str)
                or correct_answer.strip() not in normalized_options
            ):
                raise ValueError(
                    f"Question {index + 1} has an invalid correct answer"
                )

            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError(
                    f"Question {index + 1} has an invalid explanation"
                )

            validated.append({
                "question": question.strip(),
                "options": normalized_options,
                "correct_answer": correct_answer.strip(),
                "explanation": explanation.strip(),
            })

        return validated

    def generate_quiz(
        self,
        text: str,
        num_questions: int = 5,
        question_type: str = "multiple_choice",
    ) -> List[Dict[str, Any]]:
        """Generate a validated quiz from document text."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        if (
            not isinstance(num_questions, int)
            or isinstance(num_questions, bool)
        ):
            raise TypeError("num_questions must be an integer")

        if num_questions <= 0:
            raise ValueError("num_questions must be greater than zero")

        if not isinstance(question_type, str):
            raise TypeError("question_type must be a string")
        if question_type not in {"multiple_choice", "true_false"}:
            raise ValueError(
                "question_type must be 'multiple_choice' or 'true_false'"
            )

        messages = self._build_messages(
            text,
            num_questions,
            question_type,
        )
        response = self.llm_client.generate(messages)

        if not isinstance(response, str):
            raise TypeError("LLM response must be a string")

        if not response.strip():
            raise ValueError("LLM returned an empty response")

        try:
            data = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid JSON") from exc

        return self._validate_questions(
            data,
            num_questions,
            question_type,
        )
