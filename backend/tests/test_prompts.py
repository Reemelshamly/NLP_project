
import pytest

from backend.app.generation.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_user_prompt,
    build_messages,
)


def test_system_prompt_exists():
    assert isinstance(SYSTEM_PROMPT, str)
    assert SYSTEM_PROMPT.strip()


def test_system_prompt_requires_grounded_answers():
    assert "context" in SYSTEM_PROMPT.lower()
    assert "unsupported" in SYSTEM_PROMPT.lower()


def test_user_prompt_template_contains_placeholders():
    assert "{question}" in USER_PROMPT_TEMPLATE
    assert "{context}" in USER_PROMPT_TEMPLATE


def test_build_user_prompt():
    prompt = build_user_prompt(
        "What is NLP?",
        "NLP is Natural Language Processing."
    )

    assert "What is NLP?" in prompt
    assert "NLP is Natural Language Processing." in prompt


def test_build_user_prompt_strips_whitespace():
    prompt = build_user_prompt("  What is NLP?  ", "  NLP context  ")

    assert "What is NLP?" in prompt
    assert "NLP context" in prompt


def test_build_user_prompt_rejects_empty_question():
    with pytest.raises(ValueError):
        build_user_prompt("", "Some context")


def test_build_user_prompt_rejects_whitespace_question():
    with pytest.raises(ValueError):
        build_user_prompt("   ", "Some context")


def test_build_user_prompt_rejects_non_string_question():
    with pytest.raises(ValueError):
        build_user_prompt(123, "Some context")


def test_build_user_prompt_rejects_non_string_context():
    with pytest.raises(TypeError):
        build_user_prompt("Question", 123)


def test_build_user_prompt_handles_empty_context():
    prompt = build_user_prompt("What is NLP?", "")

    assert "No relevant document context was found." in prompt


def test_build_messages_structure():
    messages = build_messages(
        "What is NLP?",
        "NLP means Natural Language Processing."
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_build_messages_contains_system_prompt():
    messages = build_messages("Question", "Context")

    assert messages[0]["content"] == SYSTEM_PROMPT


def test_build_messages_contains_question_and_context():
    messages = build_messages("What is NLP?", "NLP context")

    assert "What is NLP?" in messages[1]["content"]
    assert "NLP context" in messages[1]["content"]


def test_build_messages_handles_empty_context():
    messages = build_messages("Question", "")

    assert "No relevant document context was found." in (
        messages[1]["content"]
    )
