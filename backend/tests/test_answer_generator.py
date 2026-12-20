import pytest

from backend.app.generation.answer_generator import AnswerGenerator


class FakeLLM:
    """Fake provider used to test generation without an API."""

    def __init__(self, response="The answer is 42."):
        self.response = response
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages
        return self.response


@pytest.fixture
def chunks():
    return [
        {
            "text": "The answer to the question is 42.",
            "metadata": {
                "document_name": "sample.pdf",
                "page_number": 3,
            },
        }
    ]


def test_successful_answer_generation(chunks):
    llm = FakeLLM("The answer is 42.")
    generator = AnswerGenerator(llm)

    answer = generator.generate_answer("What is the answer?", chunks)

    assert answer == "The answer is 42."
    assert len(llm.received_messages) == 2
    assert llm.received_messages[0]["role"] == "system"
    assert llm.received_messages[1]["role"] == "user"
    assert "sample.pdf" in llm.received_messages[1]["content"]
    assert "Page 3" in llm.received_messages[1]["content"]


def test_general_response_does_not_claim_document_grounding():
    llm = FakeLLM("Try studying in short, focused sessions.")
    generator = AnswerGenerator(llm)

    answer = generator.generate_general_response("Any study tips?")

    assert answer == "Try studying in short, focused sessions."
    assert "Do not claim to have searched" in llm.received_messages[0]["content"]
    assert llm.received_messages[1]["content"] == "Any study tips?"


def test_empty_chunks_are_supported():
    llm = FakeLLM("I cannot answer from the available documents.")
    generator = AnswerGenerator(llm)

    answer = generator.generate_answer("What is the answer?", [])

    assert answer == "I cannot answer from the available documents."
    assert "No relevant document context was found." in (
        llm.received_messages[1]["content"]
    )


def test_question_must_not_be_empty():
    generator = AnswerGenerator(FakeLLM())

    with pytest.raises(ValueError):
        generator.generate_answer("   ", [])


def test_invalid_llm_client():
    with pytest.raises(TypeError):
        AnswerGenerator(object())


def test_llm_response_must_be_string(chunks):
    generator = AnswerGenerator(FakeLLM(response=None))

    with pytest.raises(TypeError):
        generator.generate_answer("What is the answer?", chunks)


def test_empty_llm_response_is_rejected(chunks):
    generator = AnswerGenerator(FakeLLM(response="   "))

    with pytest.raises(ValueError):
        generator.generate_answer("What is the answer?", chunks)


def test_invalid_chunks_are_rejected():
    generator = AnswerGenerator(FakeLLM())

    with pytest.raises(TypeError):
        generator.generate_answer("What is the answer?", "not a list")


def test_response_is_stripped(chunks):
    generator = AnswerGenerator(FakeLLM("  Answer with whitespace.  "))

    answer = generator.generate_answer("Question?", chunks)

    assert answer == "Answer with whitespace."
