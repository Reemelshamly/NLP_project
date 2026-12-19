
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
        "reason": "The question relates to the uploaded documents.",
    }))

    classifier = QueryClassifier(llm)

    classification = classifier.classify_query(
        "Which framework does the project use?",
        ["The project uses Python and FastAPI."],
    )

    state = {
        "query_category": classification["query_category"],
        "reason": classification["reason"],
    }

    assert route_query(state) == "retrieval"


def test_out_of_scope_query_is_rejected():
    llm = FakeLLM(json.dumps({
        "query_category": "OUT_OF_SCOPE",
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
        "reason": "The question is incomplete.",
    }))

    classifier = QueryClassifier(llm)

    classification = classifier.classify_query(
        "Can you explain this?",
        ["The project uses Python and FastAPI."],
    )

    assert route_query(classification) == "clarification"
