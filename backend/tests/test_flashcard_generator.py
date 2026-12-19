import json

import pytest

from backend.app.generation.flashcard_generator import FlashcardGenerator


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages
        return self.response


def make_flashcards(count=1):
    return {
        "flashcards": [
            {
                "question": f"What is concept {i + 1}?",
                "answer": f"Concept {i + 1} is explained in the document.",
            }
            for i in range(count)
        ]
    }


def test_successful_flashcard_generation():
    response = json.dumps(make_flashcards(2))
    generator = FlashcardGenerator(FakeLLM(response))

    result = generator.generate_flashcards("Sample document.", 2)

    assert len(result) == 2
    assert result[0]["question"] == "What is concept 1?"
    assert result[0]["answer"]


def test_default_flashcard_count():
    generator = FlashcardGenerator(
        FakeLLM(json.dumps(make_flashcards(10)))
    )

    result = generator.generate_flashcards("Sample document.")

    assert len(result) == 10


def test_prompt_contains_document_and_count():
    llm = FakeLLM(json.dumps(make_flashcards(1)))
    generator = FlashcardGenerator(llm)

    generator.generate_flashcards("Important document content.", 1)

    user_prompt = llm.received_messages[1]["content"]

    assert "Important document content." in user_prompt
    assert "exactly 1" in user_prompt


def test_invalid_llm_client():
    with pytest.raises(TypeError):
        FlashcardGenerator(object())


def test_empty_document():
    generator = FlashcardGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError):
        generator.generate_flashcards("   ")


def test_invalid_flashcard_count():
    generator = FlashcardGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError):
        generator.generate_flashcards("Document.", 0)


def test_flashcard_count_must_be_integer():
    generator = FlashcardGenerator(FakeLLM("{}"))

    with pytest.raises(TypeError):
        generator.generate_flashcards("Document.", 2.5)


def test_boolean_flashcard_count_is_rejected():
    generator = FlashcardGenerator(FakeLLM("{}"))

    with pytest.raises(TypeError):
        generator.generate_flashcards("Document.", True)


def test_invalid_json_response():
    generator = FlashcardGenerator(FakeLLM("not valid json"))

    with pytest.raises(ValueError, match="invalid JSON"):
        generator.generate_flashcards("Document.", 1)


def test_wrong_number_of_flashcards():
    generator = FlashcardGenerator(
        FakeLLM(json.dumps(make_flashcards(1)))
    )

    with pytest.raises(ValueError, match="Expected 2 flashcards"):
        generator.generate_flashcards("Document.", 2)


def test_missing_flashcards_list():
    generator = FlashcardGenerator(FakeLLM("{}"))

    with pytest.raises(ValueError, match="'flashcards' must be a list"):
        generator.generate_flashcards("Document.", 1)


def test_flashcard_must_be_an_object():
    response = json.dumps({"flashcards": ["invalid"]})
    generator = FlashcardGenerator(FakeLLM(response))

    with pytest.raises(ValueError, match="must be an object"):
        generator.generate_flashcards("Document.", 1)


def test_empty_question_is_rejected():
    cards = make_flashcards()
    cards["flashcards"][0]["question"] = " "

    generator = FlashcardGenerator(FakeLLM(json.dumps(cards)))

    with pytest.raises(ValueError, match="question"):
        generator.generate_flashcards("Document.", 1)


def test_empty_answer_is_rejected():
    cards = make_flashcards()
    cards["flashcards"][0]["answer"] = " "

    generator = FlashcardGenerator(FakeLLM(json.dumps(cards)))

    with pytest.raises(ValueError, match="answer"):
        generator.generate_flashcards("Document.", 1)


def test_non_string_question_is_rejected():
    cards = make_flashcards()
    cards["flashcards"][0]["question"] = 123

    generator = FlashcardGenerator(FakeLLM(json.dumps(cards)))

    with pytest.raises(ValueError, match="question"):
        generator.generate_flashcards("Document.", 1)


def test_non_string_answer_is_rejected():
    cards = make_flashcards()
    cards["flashcards"][0]["answer"] = None

    generator = FlashcardGenerator(FakeLLM(json.dumps(cards)))

    with pytest.raises(ValueError, match="answer"):
        generator.generate_flashcards("Document.", 1)


def test_non_string_llm_response():
    generator = FlashcardGenerator(FakeLLM(None))

    with pytest.raises(TypeError):
        generator.generate_flashcards("Document.", 1)


def test_empty_llm_response():
    generator = FlashcardGenerator(FakeLLM("  "))

    with pytest.raises(ValueError):
        generator.generate_flashcards("Document.", 1)


def test_flashcard_text_is_stripped():
    cards = {
        "flashcards": [
            {
                "question": "  What is NLP?  ",
                "answer": "  Natural language processing.  ",
            }
        ]
    }

    generator = FlashcardGenerator(FakeLLM(json.dumps(cards)))

    result = generator.generate_flashcards("Document.", 1)

    assert result[0]["question"] == "What is NLP?"
    assert result[0]["answer"] == "Natural language processing."
