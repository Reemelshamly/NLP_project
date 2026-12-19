from backend.app.generation.answer_generator import AnswerGenerator
"""Generation module."""
from backend.app.generation.answer_evaluator import AnswerEvaluator

from backend.app.generation.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_user_prompt,
    build_messages,
)

from backend.app.generation.context_formatter import (
    format_context,
    format_citation,
    extract_source_metadata,
)


__all__ = [
    "SYSTEM_PROMPT",
    "USER_PROMPT_TEMPLATE",
    "build_user_prompt",
    "build_messages",
    "format_context",
    "format_citation",
    "extract_source_metadata",
    "AnswerGenerator",
    "AnswerEvaluator",
    "DocumentSummarizer",
    "QuizGenerator",
    "FlashcardGenerator",
    "DocumentComparator",
]

from backend.app.generation.summarizer import DocumentSummarizer
from backend.app.generation.quiz_generator import QuizGenerator
from backend.app.generation.flashcard_generator import FlashcardGenerator
from backend.app.generation.document_comparator import DocumentComparator