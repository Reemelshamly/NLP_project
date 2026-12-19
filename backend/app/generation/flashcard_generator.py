"""Document-grounded flashcard generation."""

import json
from typing import Any, Dict, List


class FlashcardGenerator:
    """Generate and validate flashcards using an injected LLM."""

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
        num_flashcards: int,
    ) -> List[Dict[str, str]]:
        """Build structured flashcard-generation prompts."""

        system_prompt = (
            "You are an educational flashcard-generation assistant. "
            "Generate flashcards using only the supplied document. "
            "Do not invent facts or use outside knowledge. "
            "Write clear, focused questions and accurate answers. "
            "Return valid JSON only, without Markdown fences."
        )

        user_prompt = f"""
Create exactly {num_flashcards} flashcards
based on the following document.

Each flashcard must contain a question and its answer.

Return JSON in this exact structure:

{{
    "flashcards": [
        {{
            "question": "Question about an important concept",
            "answer": "Clear answer based on the document."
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

    def _validate_flashcards(
        self,
        data: Any,
        expected_count: int,
    ) -> List[Dict[str, str]]:
        """Validate the generated flashcard structure."""

        if not isinstance(data, dict):
            raise ValueError("Flashcard response must be a JSON object")

        flashcards = data.get("flashcards")

        if not isinstance(flashcards, list):
            raise ValueError("'flashcards' must be a list")

        if len(flashcards) != expected_count:
            raise ValueError(
                f"Expected {expected_count} flashcards, "
                f"received {len(flashcards)}"
            )

        validated = []

        for index, item in enumerate(flashcards):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Flashcard {index + 1} must be an object"
                )

            question = item.get("question")
            answer = item.get("answer")

            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"Flashcard {index + 1} has invalid question text"
                )

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(
                    f"Flashcard {index + 1} has an invalid answer"
                )

            validated.append({
                "question": question.strip(),
                "answer": answer.strip(),
            })

        return validated

    def generate_flashcards(
        self,
        text: str,
        num_flashcards: int = 10,
    ) -> List[Dict[str, str]]:
        """Generate validated flashcards from document text."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        if (
            not isinstance(num_flashcards, int)
            or isinstance(num_flashcards, bool)
        ):
            raise TypeError("num_flashcards must be an integer")

        if num_flashcards <= 0:
            raise ValueError("num_flashcards must be greater than zero")

        messages = self._build_messages(text, num_flashcards)
        response = self.llm_client.generate(messages)

        if not isinstance(response, str):
            raise TypeError("LLM response must be a string")

        if not response.strip():
            raise ValueError("LLM returned an empty response")

        try:
            data = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid JSON") from exc

        return self._validate_flashcards(data, num_flashcards)
