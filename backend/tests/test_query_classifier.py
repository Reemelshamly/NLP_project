
import json

import pytest

from backend.app.agents.query_classifier import (
    QueryClassifier,
    DOCUMENT_QUERY,
    GENERAL_CONVERSATION,
    OUT_OF_SCOPE,
    CLARIFICATION_NEEDED,
)


class FakeLLM:
    """Fake LLM client for testing without external API calls."""

    def __init__(self, response):
        self.response = response
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages
        return self.response


@pytest.fixture
def document_summaries():
    return [
        "A project report about Python backend development and FastAPI.",
        "A technical document explaining database integration and APIs.",
    ]


def test_document_query_classification(document_summaries):
    response = {
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "The question concerns Python backend development.",
    }
    llm = FakeLLM(json.dumps(response))
    classifier = QueryClassifier(llm)

    result = classifier.classify_query(
        "Which backend framework is discussed?",
        document_summaries,
    )

    assert result["query_category"] == DOCUMENT_QUERY
    assert result["reason"] == response["reason"]


def test_out_of_scope_classification(document_summaries):
    response = {
        "query_category": OUT_OF_SCOPE,
        "complexity": "simple",
        "data_source": "none",
        "reason": "The question is unrelated to the uploaded documents.",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    result = classifier.classify_query(
        "What is the capital of France?",
        document_summaries,
    )

    assert result["query_category"] == OUT_OF_SCOPE


def test_clarification_needed_classification(document_summaries):
    response = {
        "query_category": CLARIFICATION_NEEDED,
        "complexity": "simple",
        "data_source": "none",
        "reason": "The question does not provide enough information.",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    result = classifier.classify_query(
        "Can you explain this?",
        document_summaries,
    )

    assert result["query_category"] == CLARIFICATION_NEEDED


def test_document_summaries_are_included_in_prompt(document_summaries):
    llm = FakeLLM(json.dumps({
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "Related to the documents.",
    }))
    classifier = QueryClassifier(llm)

    classifier.classify_query("What is FastAPI?", document_summaries)

    user_message = llm.received_messages[1]["content"]

    assert "Python backend development" in user_message
    assert "database integration" in user_message
    assert "What is FastAPI?" in user_message


def test_selected_filenames_are_distinct_from_summary_content():
    llm = FakeLLM(json.dumps({
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "The selected course material is relevant.",
    }))
    classifier = QueryClassifier(llm)

    classifier.classify_query(
        "What does this lecture explain?",
        ["Course content excerpt: neural networks."],
        selected_document_names=["lecture-1.pdf"],
    )

    user_message = llm.received_messages[1]["content"]
    assert "Course content excerpt: neural networks." in user_message
    assert "lecture-1.pdf" in user_message
    assert "filenames identify selected documents only" in user_message


def test_classifier_uses_system_and_user_messages(document_summaries):
    llm = FakeLLM(json.dumps({
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "Related.",
    }))
    classifier = QueryClassifier(llm)

    classifier.classify_query("Question?", document_summaries)

    assert len(llm.received_messages) == 2
    assert llm.received_messages[0]["role"] == "system"
    assert llm.received_messages[1]["role"] == "user"


def test_result_reason_is_stripped(document_summaries):
    llm = FakeLLM(json.dumps({
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "  Related to documents.  ",
    }))
    classifier = QueryClassifier(llm)

    result = classifier.classify_query("Question?", document_summaries)

    assert result["reason"] == "Related to documents."


def test_invalid_llm_client():
    with pytest.raises(ValueError):
        QueryClassifier(object())


def test_empty_query_is_rejected(document_summaries):
    classifier = QueryClassifier(FakeLLM("{}"))

    with pytest.raises(ValueError):
        classifier.classify_query("   ", document_summaries)


@pytest.mark.parametrize("summaries", [
    "not a list",
    ["Valid summary", ""],
    ["Valid summary", "   "],
    ["Valid summary", None],
])
def test_invalid_document_summaries_are_rejected(summaries):
    classifier = QueryClassifier(FakeLLM("{}"))

    with pytest.raises(ValueError):
        classifier.classify_query("Question?", summaries)


def test_invalid_json_response(document_summaries):
    classifier = QueryClassifier(FakeLLM("Not JSON"))

    with pytest.raises(ValueError, match="valid JSON"):
        classifier.classify_query("Question?", document_summaries)


def test_empty_llm_response(document_summaries):
    classifier = QueryClassifier(FakeLLM("   "))

    with pytest.raises(ValueError, match="empty or invalid"):
        classifier.classify_query("Question?", document_summaries)


def test_non_string_llm_response(document_summaries):
    classifier = QueryClassifier(FakeLLM(None))

    with pytest.raises(ValueError, match="empty or invalid"):
        classifier.classify_query("Question?", document_summaries)


def test_invalid_category(document_summaries):
    response = {
        "query_category": "GENERAL_QUERY",
        "reason": "Some reason.",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="Invalid query category"):
        classifier.classify_query("Question?", document_summaries)


def test_general_conversation_works_without_selected_documents():
    response = {
        "query_category": GENERAL_CONVERSATION,
        "complexity": "simple",
        "data_source": "general_assistant",
        "reason": "The user is greeting the assistant.",
    }
    llm = FakeLLM(json.dumps(response))

    result = QueryClassifier(llm).classify_query("Hi!", [])

    assert result == response
    assert "No documents are selected." in llm.received_messages[1]["content"]


def test_complex_document_query_returns_complexity_and_data_source():
    response = {
        "query_category": DOCUMENT_QUERY,
        "complexity": "complex",
        "data_source": "uploaded_documents",
        "reason": "The question asks for a comparison across documents.",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    result = classifier.classify_query("Compare the two lectures.", ["Lecture A", "Lecture B"])

    assert result["complexity"] == "complex"
    assert result["data_source"] == "uploaded_documents"


def test_inconsistent_data_source_is_rejected(document_summaries):
    response = {
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "general_assistant",
        "reason": "Related to the documents.",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="Data source for DOCUMENT_QUERY"):
        classifier.classify_query("Question?", document_summaries)


def test_missing_reason(document_summaries):
    response = {
        "query_category": DOCUMENT_QUERY,
        "complexity": "simple",
        "data_source": "uploaded_documents",
    }
    classifier = QueryClassifier(FakeLLM(json.dumps(response)))

    with pytest.raises(ValueError, match="non-empty reason"):
        classifier.classify_query("Question?", document_summaries)


def test_non_object_json_response(document_summaries):
    classifier = QueryClassifier(FakeLLM('["DOCUMENT_QUERY"]'))

    with pytest.raises(ValueError, match="JSON object"):
        classifier.classify_query("Question?", document_summaries)
