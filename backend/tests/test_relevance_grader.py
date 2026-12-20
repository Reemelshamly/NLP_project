import json

import pytest

from backend.app.agents.relevance_grader import RelevanceGrader


class FakeLLM:
    """Fake LLM client for testing without external API calls."""

    def __init__(self, response):
        self.responses = response if isinstance(response, list) else [response]
        self.received_messages = None
        self.calls = []

    def generate(self, messages):
        self.received_messages = messages
        self.calls.append(messages)
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]


@pytest.fixture
def documents():
    return [
        {
            "id": "chunk_1",
            "text": "Python is a programming language.",
            "metadata": {"source": "python.pdf"},
        },
        {
            "id": "chunk_2",
            "text": "Cooking requires fresh ingredients.",
            "metadata": {"source": "cooking.pdf"},
        },
    ]


@pytest.fixture
def valid_response():
    return {
        "grades": [
            {
                "index": 0,
                "relevant": True,
                "reason": "The chunk discusses Python.",
            },
            {
                "index": 1,
                "relevant": False,
                "reason": "The chunk discusses cooking.",
            },
        ]
    }


def test_grade_documents_separates_relevant_and_irrelevant(
    documents, valid_response
):
    grader = RelevanceGrader(FakeLLM(json.dumps(valid_response)))

    result = grader.grade_documents("What is Python?", documents)

    assert len(result["relevant_chunks"]) == 1
    assert len(result["irrelevant_chunks"]) == 1
    assert result["relevant_chunks"][0]["id"] == "chunk_1"
    assert result["irrelevant_chunks"][0]["id"] == "chunk_2"
    assert result["needs_rewrite"] is False


def test_grade_documents_adds_relevance_metadata(documents, valid_response):
    grader = RelevanceGrader(FakeLLM(json.dumps(valid_response)))

    result = grader.grade_documents("What is Python?", documents)

    relevant = result["relevant_chunks"][0]
    irrelevant = result["irrelevant_chunks"][0]

    assert relevant["relevance_grade"] == "yes"
    assert relevant["relevance_reason"] == "The chunk discusses Python."
    assert irrelevant["relevance_grade"] == "no"
    assert irrelevant["relevance_reason"] == "The chunk discusses cooking."


def test_original_documents_are_not_modified(documents, valid_response):
    original = [document.copy() for document in documents]
    grader = RelevanceGrader(FakeLLM(json.dumps(valid_response)))

    grader.grade_documents("What is Python?", documents)

    assert documents == original


def test_needs_rewrite_when_all_chunks_are_irrelevant(documents):
    response = {
        "grades": [
            {"index": 0, "relevant": False, "reason": "Unrelated."},
            {"index": 1, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    result = grader.grade_documents("What is Python?", documents)

    assert result["relevant_chunks"] == []
    assert len(result["irrelevant_chunks"]) == 2
    assert result["needs_rewrite"] is True


def test_no_documents_returns_empty_result():
    grader = RelevanceGrader(FakeLLM("{}"))

    result = grader.grade_documents("What is Python?", [])

    assert result == {
        "relevant_chunks": [],
        "irrelevant_chunks": [],
        "needs_rewrite": True,
    }


def test_empty_documents_do_not_call_llm():
    llm = FakeLLM("{}")
    grader = RelevanceGrader(llm)

    grader.grade_documents("What is Python?", [])

    assert llm.received_messages is None


def test_query_is_included_in_prompt(documents, valid_response):
    llm = FakeLLM(json.dumps(valid_response))
    grader = RelevanceGrader(llm)

    grader.grade_documents("What is Python?", documents)

    assert "What is Python?" in llm.received_messages[1]["content"]


def test_chunks_are_included_in_prompt(documents, valid_response):
    llm = FakeLLM(json.dumps(valid_response))
    grader = RelevanceGrader(llm)

    grader.grade_documents("What is Python?", documents)

    prompt = llm.received_messages[1]["content"]

    assert "Python is a programming language." in prompt
    assert "Cooking requires fresh ingredients." in prompt


def test_grader_uses_system_and_user_messages(documents, valid_response):
    llm = FakeLLM(json.dumps(valid_response))
    grader = RelevanceGrader(llm)

    grader.grade_documents("What is Python?", documents)

    assert len(llm.received_messages) == 2
    assert llm.received_messages[0]["role"] == "system"
    assert llm.received_messages[1]["role"] == "user"


def test_invalid_llm_client():
    with pytest.raises(ValueError):
        RelevanceGrader(object())


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_invalid_query(query, documents):
    grader = RelevanceGrader(FakeLLM("{}"))

    with pytest.raises(ValueError):
        grader.grade_documents(query, documents)


def test_documents_must_be_a_list():
    grader = RelevanceGrader(FakeLLM("{}"))

    with pytest.raises(TypeError):
        grader.grade_documents("Question?", "not a list")


@pytest.mark.parametrize(
    "invalid_document",
    [
        None,
        "not a dictionary",
        {},
        {"text": ""},
        {"text": "   "},
        {"text": None},
        {"text": 123},
    ],
)
def test_invalid_documents_are_rejected(invalid_document):
    grader = RelevanceGrader(FakeLLM("{}"))

    with pytest.raises((TypeError, ValueError)):
        grader.grade_documents("Question?", [invalid_document])


def test_invalid_json_response(documents):
    grader = RelevanceGrader(FakeLLM("Not JSON"))

    with pytest.raises(ValueError, match="valid JSON"):
        grader.grade_documents("Question?", documents)


@pytest.mark.parametrize("response", ["", "   ", None, 123])
def test_empty_or_non_string_response_is_rejected(documents, response):
    grader = RelevanceGrader(FakeLLM(response))

    with pytest.raises(ValueError, match="empty or invalid"):
        grader.grade_documents("Question?", documents)


def test_non_object_json_response(documents):
    grader = RelevanceGrader(FakeLLM('["yes", "no"]'))

    with pytest.raises(ValueError, match="JSON object"):
        grader.grade_documents("Question?", documents)


def test_missing_grades_list(documents):
    grader = RelevanceGrader(FakeLLM("{}"))

    with pytest.raises(ValueError, match="grades list"):
        grader.grade_documents("Question?", documents)


def test_omitted_grade_is_retried_individually(documents):
    llm = FakeLLM([
        json.dumps({
            "grades": [
                {"index": 0, "relevant": True, "reason": "Relevant."}
            ]
        }),
        json.dumps({
            "relevant": False,
            "reason": "The chunk is unrelated to Python.",
        }),
    ])
    grader = RelevanceGrader(llm)

    result = grader.grade_documents("What is Python?", documents)

    assert len(llm.calls) == 2
    assert len(result["relevant_chunks"]) == 1
    assert len(result["irrelevant_chunks"]) == 1
    assert result["relevant_chunks"][0]["id"] == "chunk_1"
    assert result["irrelevant_chunks"][0]["id"] == "chunk_2"
    assert "Cooking requires fresh ingredients." in llm.calls[1][1]["content"]


def test_invalid_individual_retry_response_fails_explicitly(documents):
    llm = FakeLLM([
        json.dumps({
            "grades": [
                {"index": 0, "relevant": True, "reason": "Relevant."}
            ]
        }),
        json.dumps({"relevant": "no", "reason": "Unrelated."}),
    ])
    grader = RelevanceGrader(llm)

    with pytest.raises(ValueError, match="boolean relevant"):
        grader.grade_documents("What is Python?", documents)


def test_duplicate_document_indices_are_rejected(documents):
    response = {
        "grades": [
            {"index": 0, "relevant": True, "reason": "Relevant."},
            {"index": 0, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="duplicate"):
        grader.grade_documents("Question?", documents)


def test_invalid_document_index_is_rejected(documents):
    response = {
        "grades": [
            {"index": 0, "relevant": True, "reason": "Relevant."},
            {"index": 5, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="invalid document index"):
        grader.grade_documents("Question?", documents)


def test_boolean_index_is_rejected(documents):
    response = {
        "grades": [
            {"index": True, "relevant": True, "reason": "Relevant."},
            {"index": 1, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="invalid document index"):
        grader.grade_documents("Question?", documents)


def test_non_boolean_relevance_is_rejected(documents):
    response = {
        "grades": [
            {"index": 0, "relevant": "yes", "reason": "Relevant."},
            {"index": 1, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="boolean relevant"):
        grader.grade_documents("Question?", documents)


def test_missing_reason_is_rejected(documents):
    response = {
        "grades": [
            {"index": 0, "relevant": True, "reason": ""},
            {"index": 1, "relevant": False, "reason": "Unrelated."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="non-empty reason"):
        grader.grade_documents("Question?", documents)


def test_grades_can_be_returned_in_different_order(documents):
    response = {
        "grades": [
            {"index": 1, "relevant": False, "reason": "Unrelated."},
            {"index": 0, "relevant": True, "reason": "Relevant."},
        ]
    }
    grader = RelevanceGrader(FakeLLM(json.dumps(response)))

    result = grader.grade_documents("What is Python?", documents)

    assert result["relevant_chunks"][0]["id"] == "chunk_1"
    assert result["irrelevant_chunks"][0]["id"] == "chunk_2"
