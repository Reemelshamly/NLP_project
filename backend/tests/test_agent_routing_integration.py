
import json

from backend.app.agents import QueryClassifier, route_query


class FakeLLM:
    def __init__(self, response):
        self.response = response

    def generate(self, messages):
        return self.response


def test_document_query_reaches_retrieval():
    llm = FakeLLM(json.dumps({
        "query_category": "DOCUMENT_QUERY",
        "complexity": "simple",
        "data_source": "uploaded_documents",
        "reason": "The question relates to the uploaded documents.",
    }))

    classifier = QueryClassifier(llm)

    classification = classifier.classify_query(
        "Which framework does the project use?",
        ["The project uses Python and FastAPI."],
    )

    state = {**classification, "documents_available": True}

    assert route_query(state) == "retrieval"


def test_out_of_scope_query_is_rejected():
    llm = FakeLLM(json.dumps({
        "query_category": "OUT_OF_SCOPE",
        "complexity": "simple",
        "data_source": "none",
        "reason": "The question is unrelated to the documents.",
    }))

    classifier = QueryClassifier(llm)

    classification = classifier.classify_query(
        "What is the weather today?",
        ["The project uses Python and FastAPI."],
    )

    assert route_query(classification) == "out_of_scope"


def test_unclear_query_requests_clarification():
    llm = FakeLLM(json.dumps({
        "query_category": "CLARIFICATION_NEEDED",
        "complexity": "simple",
        "data_source": "none",
        "reason": "The question is incomplete.",
    }))

    classifier = QueryClassifier(llm)

    classification = classifier.classify_query(
        "Can you explain this?",
        ["The project uses Python and FastAPI."],
    )

    assert route_query(classification) == "clarification"


def test_general_conversation_is_routed_without_document_retrieval():
    llm = FakeLLM(json.dumps({
        "query_category": "GENERAL_CONVERSATION",
        "complexity": "simple",
        "data_source": "general_assistant",
        "reason": "The user is asking how the assistant can help.",
    }))
    classifier = QueryClassifier(llm)
    classification = classifier.classify_query(
        "How can you help me study?",
        [],
    )

    assert route_query(classification) == "general_conversation"


def test_complex_document_question_uses_expanded_retrieval_route():
    llm = FakeLLM(json.dumps({
        "query_category": "DOCUMENT_QUERY",
        "complexity": "complex",
        "data_source": "uploaded_documents",
        "reason": "The question requires comparing course documents.",
    }))
    classifier = QueryClassifier(llm)
    classification = classifier.classify_query(
        "Compare the two lecture explanations.",
        ["Lecture A", "Lecture B"],
    )

    assert route_query({
        **classification,
        "documents_available": True,
    }) == "expanded_retrieval"
