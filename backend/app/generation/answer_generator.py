"""Provider-independent answer generation for document-grounded QA."""

from typing import Any, Dict, List

from backend.app.generation.context_formatter import format_context
from backend.app.generation.prompts import build_messages


class AnswerGenerator:
    """
    Generate answers using retrieved document chunks and an injected LLM client.

    The client must expose:
        generate(messages: List[Dict[str, str]]) -> str

    Provider-specific setup and API calls belong outside this class.
    """

    def __init__(self, llm_client: Any):
        if llm_client is None or not callable(
            getattr(llm_client, "generate", None)
        ):
            raise TypeError(
                "llm_client must provide a callable generate(messages) method"
            )

        self.llm_client = llm_client

    def generate_answer(
        self,
        question: str,
        chunks: List[Dict[str, Any]]
    ) -> str:
        """Generate an answer grounded in the supplied retrieved chunks."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        context = format_context(chunks)
        messages = build_messages(question, context)

        response = self.llm_client.generate(messages)

        if not isinstance(response, str):
            raise TypeError("LLM response must be a string")

        if not response.strip():
            raise ValueError("LLM returned an empty response")

        return response.strip()
