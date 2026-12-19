
import json
import pytest

from backend.app.agents.query_rewriter import QueryRewriter


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def generate(self, messages):
        self.messages = messages
        return self.response


def test_successful_query_rewriting():
    llm = FakeLLM(
        json.dumps({
            "rewritten_query": "What are the main causes of climate change?"
        })
    )

    rewriter = QueryRewriter(llm)

    result = rewriter.rewrite_query("Why is the climate changing?")

    assert result == "What are the main causes of climate change?"
    assert llm.messages is not None


def test_rewritten_query_is_stripped():
    llm = FakeLLM(
        json.dumps({"rewritten_query": "  improved query  "})
    )

    rewriter = QueryRewriter(llm)

    assert rewriter.rewrite_query("original query") == "improved query"


def test_empty_query_raises_error():
    rewriter = QueryRewriter(FakeLLM("{}"))

    with pytest.raises(ValueError):
        rewriter.rewrite_query("   ")


def test_invalid_llm_client_raises_error():
    with pytest.raises(ValueError):
        QueryRewriter(object())


def test_empty_llm_response_raises_error():
    rewriter = QueryRewriter(FakeLLM(""))

    with pytest.raises(ValueError):
        rewriter.rewrite_query("original query")


def test_invalid_json_raises_error():
    rewriter = QueryRewriter(FakeLLM("not json"))

    with pytest.raises(ValueError):
        rewriter.rewrite_query("original query")


def test_missing_rewritten_query_raises_error():
    rewriter = QueryRewriter(FakeLLM('{"other": "value"}'))

    with pytest.raises(ValueError):
        rewriter.rewrite_query("original query")


def test_empty_rewritten_query_raises_error():
    rewriter = QueryRewriter(
        FakeLLM(json.dumps({"rewritten_query": "  "}))
    )

    with pytest.raises(ValueError):
        rewriter.rewrite_query("original query")


def test_non_string_rewritten_query_raises_error():
    rewriter = QueryRewriter(
        FakeLLM(json.dumps({"rewritten_query": 123}))
    )

    with pytest.raises(ValueError):
        rewriter.rewrite_query("original query")
