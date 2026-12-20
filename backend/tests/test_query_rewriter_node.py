
import pytest

from backend.app.agents.query_rewriter_node import (
    create_query_rewriter_node,
)


class FakeRewriter:
    def __init__(self, rewritten_query):
        self.rewritten_query = rewritten_query
        self.calls = []

    def rewrite_query(self, query):
        self.calls.append(query)
        return self.rewritten_query


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, notebook_id, query, top_k, document_names=None):
        call = {
            "notebook_id": notebook_id,
            "query": query,
            "top_k": top_k,
        }
        if document_names is not None:
            call["document_names"] = document_names
        self.calls.append(call)
        return self.chunks


class FakeGrader:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def grade_documents(self, query, documents):
        self.calls.append({
            "query": query,
            "documents": documents,
        })
        return self.result


def make_grading(relevant=True, needs_rewrite=False):
    chunks = [{"text": "Relevant document content"}] if relevant else []

    return {
        "relevant_chunks": chunks,
        "irrelevant_chunks": [],
        "needs_rewrite": needs_rewrite,
    }


def make_node(rewritten_query="improved query", relevant=True,
              needs_rewrite=False, max_retries=2):
    chunks = [{"text": "Relevant document content"}]

    rewriter = FakeRewriter(rewritten_query)
    retriever = FakeRetriever(chunks)
    grader = FakeGrader(make_grading(relevant, needs_rewrite))

    node = create_query_rewriter_node(
        rewriter=rewriter,
        retriever=retriever,
        grader=grader,
        max_retries=max_retries,
    )

    return node, rewriter, retriever, grader


def make_state(**overrides):
    state = {
        "query": "original query",
        "notebook_id": "notebook-123",
        "needs_rewrite": True,
        "retry_count": 0,
    }
    state.update(overrides)
    return state


def test_no_rewrite_needed():
    node, rewriter, retriever, grader = make_node()

    result = node(make_state(needs_rewrite=False))

    assert result["retry_status"] == "not_needed"
    assert result["retry_count"] == 0
    assert rewriter.calls == []
    assert retriever.calls == []
    assert grader.calls == []


def test_successful_rewrite_and_retrieval():
    node, rewriter, retriever, grader = make_node()

    result = node(make_state())

    assert result["query"] == "improved query"
    assert result["retry_count"] == 1
    assert result["retry_status"] == "success"
    assert result["retrieval_status"] == "success"
    assert len(result["relevant_chunks"]) == 1
    assert rewriter.calls == ["original query"]
    assert retriever.calls[0]["query"] == "improved query"
    assert grader.calls[0]["query"] == "improved query"


def test_rewrite_retrieval_is_limited_to_selected_documents():
    node, _, retriever, _ = make_node()

    node(make_state(selected_document_names=["lecture-a.pdf"]))

    assert retriever.calls[0]["document_names"] == ["lecture-a.pdf"]


def test_retry_needed_when_no_relevant_chunks():
    node, _, _, _ = make_node(
        relevant=False,
        needs_rewrite=True,
        max_retries=2,
    )

    result = node(make_state())

    assert result["retry_status"] == "retry_needed"
    assert result["retry_count"] == 1
    assert result["retry_exhausted"] is False


def test_retry_limit_reached():
    node, rewriter, retriever, grader = make_node(max_retries=2)

    result = node(make_state(retry_count=2))

    assert result["retry_status"] == "max_retries_reached"
    assert result["retry_exhausted"] is True
    assert rewriter.calls == []
    assert retriever.calls == []
    assert grader.calls == []


def test_no_improvement_stops_retrying():
    node, rewriter, retriever, grader = make_node(
        rewritten_query="original query"
    )

    result = node(make_state())

    assert result["retry_status"] == "no_improvement"
    assert result["retry_exhausted"] is True
    assert rewriter.calls == ["original query"]
    assert retriever.calls == []
    assert grader.calls == []


def test_original_query_is_preserved():
    node, _, _, _ = make_node()

    result = node(make_state())

    assert result["original_query"] == "original query"


def test_invalid_state_raises_error():
    node, _, _, _ = make_node()

    with pytest.raises(ValueError):
        node({"query": "", "notebook_id": "notebook-123"})


def test_invalid_retry_count_raises_error():
    node, _, _, _ = make_node()

    with pytest.raises(ValueError):
        node(make_state(retry_count=-1))


def test_invalid_needs_rewrite_raises_error():
    node, _, _, _ = make_node()

    with pytest.raises(ValueError):
        node(make_state(needs_rewrite="yes"))


def test_invalid_max_retries_raises_error():
    with pytest.raises(ValueError):
        create_query_rewriter_node(
            rewriter=FakeRewriter("new query"),
            retriever=FakeRetriever([]),
            grader=FakeGrader(make_grading()),
            max_retries=-1,
        )
