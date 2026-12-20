import pytest
from langgraph.checkpoint.memory import MemorySaver

from backend.app.graph.build_graph import (
    ContextaGraph,
    N_HUMAN_APPROVAL,
)


class FakeClassifier:
    def classify_query(
        self,
        query,
        document_summaries,
        selected_document_names=None,
    ):
        return {
            "query_category": "DOCUMENT_QUERY",
            "complexity": "simple",
            "data_source": "uploaded_documents",
            "reason": "The query asks about the selected course materials.",
        }


class FakeVectorStore:
    def get_notebook(self, notebook_id):
        return object()


class FakeRetriever:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []
        self.default_chunk = {
            "id": "chunk-1",
            "text": "The lecture defines retrieval-augmented generation.",
            "metadata": {"document_name": "lecture.txt"},
        }

    def retrieve(self, notebook_id, query, top_k, document_names=None):
        self.calls.append({
            "notebook_id": notebook_id,
            "query": query,
            "top_k": top_k,
            "document_names": document_names,
        })
        if self.results:
            return self.results.pop(0)
        return [self.default_chunk]


class FakeGrader:
    def grade_documents(self, query, documents):
        return {
            "relevant_chunks": documents,
            "irrelevant_chunks": [],
            "needs_rewrite": False,
        }


class FakeRewriter:
    def __init__(self, rewritten_queries=None):
        self.rewritten_queries = list(rewritten_queries or [])
        self.calls = []

    def rewrite_query(self, query):
        self.calls.append(query)
        if self.rewritten_queries:
            return self.rewritten_queries.pop(0)
        return query


class FakeAnswerGenerator:
    def __init__(self):
        self.calls = []

    def generate_answer(self, question, chunks):
        self.calls.append({"question": question, "chunks": chunks})
        return "RAG combines retrieval with answer generation."


class FakeAnswerEvaluator:
    def evaluate_answer(self, question, answer, chunks):
        return {
            "passed": True,
            "should_abstain": False,
            "faithfulness_score": 1.0,
            "relevance_score": 1.0,
        }


class AbstainingAnswerEvaluator:
    def evaluate_answer(self, question, answer, chunks):
        return {
            "passed": False,
            "should_abstain": True,
            "faithfulness_score": 0.0,
            "relevance_score": 0.0,
        }


class RetryThenPassAnswerEvaluator:
    def __init__(self):
        self.calls = 0

    def evaluate_answer(self, question, answer, chunks):
        self.calls += 1
        if self.calls == 1:
            return {
                "passed": False,
                "should_abstain": False,
                "faithfulness_score": 0.3,
                "relevance_score": 0.5,
                "unsupported_claims": ["A claim without evidence."],
                "explanation": "The answer needs evidence for the definition.",
            }
        return {
            "passed": True,
            "should_abstain": False,
            "faithfulness_score": 1.0,
            "relevance_score": 1.0,
            "unsupported_claims": [],
            "explanation": "The answer is supported.",
        }


class SequencedGrader:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def grade_documents(self, query, documents):
        self.calls += 1
        result = self.results.pop(0)
        relevant = list(documents) if result else []
        return {
            "relevant_chunks": relevant,
            "irrelevant_chunks": [] if result else list(documents),
            "needs_rewrite": not bool(relevant),
        }


def create_test_graph(answer_evaluator=None):
    graph = object.__new__(ContextaGraph)
    graph.query_classifier = FakeClassifier()
    graph.vector_store = FakeVectorStore()
    graph.retriever = FakeRetriever()
    graph.relevance_grader = FakeGrader()
    graph.query_rewriter = FakeRewriter()
    graph.answer_generator = FakeAnswerGenerator()
    graph.answer_evaluator = answer_evaluator or FakeAnswerEvaluator()
    graph.top_k = 2
    graph.complex_top_k = 4
    graph.max_retries = 1
    graph.graph = graph._build()
    graph.checkpointer = MemorySaver()
    graph.compiled = graph.graph.compile(checkpointer=graph.checkpointer)
    return graph


@pytest.mark.parametrize(
    ("decision", "expected_status", "expected_answer"),
    [
        (True, "approved", "RAG combines retrieval with answer generation."),
        (False, "rejected", None),
    ],
)
def test_graph_pauses_and_resumes_for_human_approval(
    decision,
    expected_status,
    expected_answer,
):
    graph = create_test_graph()
    thread_id = f"hitl-{decision}"

    pending = graph.run(
        query="What is RAG?",
        notebook_id="test-notebook",
        thread_id=thread_id,
        document_summaries=["A lecture about RAG."],
    )

    assert pending["approval_status"] == "pending"
    snapshot = graph.get_state(thread_id)
    assert snapshot["next"] == (N_HUMAN_APPROVAL,)
    assert snapshot["values"]["answer"] == (
        "RAG combines retrieval with answer generation."
    )

    result = graph.resume(thread_id, decision=decision)

    assert result["approval_status"] == expected_status
    assert result["final_answer"] == expected_answer
    assert result["retrieval_path"][-1] == N_HUMAN_APPROVAL


def test_resume_requires_a_pending_approval_interrupt():
    graph = create_test_graph()
    thread_id = "no-pending-approval"
    graph.run(
        query="What is RAG?",
        notebook_id="test-notebook",
        thread_id=thread_id,
        document_summaries=["A lecture about RAG."],
    )
    graph.resume(thread_id, decision=True)

    with pytest.raises(ValueError, match="No human approval is pending"):
        graph.resume(thread_id, decision=False)


def test_abstained_answer_does_not_create_a_false_pending_approval():
    graph = create_test_graph(AbstainingAnswerEvaluator())

    result = graph.run(
        query="What is RAG?",
        notebook_id="test-notebook",
        thread_id="abstained-answer",
        document_summaries=["A lecture about RAG."],
    )

    assert result["approval_status"] == "completed"
    assert result["final_answer"] is None
    assert result["retrieved_chunks"] == []
    assert graph.get_state("abstained-answer")["next"] == ()


def test_failed_answer_evaluation_refines_and_retrieves_with_selected_sources():
    graph = create_test_graph(RetryThenPassAnswerEvaluator())
    initial_chunk = {
        "id": "initial-chunk",
        "text": "Initial evidence.",
        "metadata": {"document_name": "lecture.txt"},
    }
    fresh_chunk = {
        "id": "fresh-chunk",
        "text": "Fresh evidence.",
        "metadata": {"document_name": "lecture.txt"},
    }
    retriever = FakeRetriever([[initial_chunk], [fresh_chunk]])
    rewriter = FakeRewriter(["refined evidence query"])
    graph.retriever = retriever
    graph.query_rewriter = rewriter
    thread_id = "answer-retrieval-retry"

    result = graph.run(
        query="What is RAG?",
        notebook_id="test-notebook",
        thread_id=thread_id,
        document_summaries=["A lecture about RAG."],
        selected_document_names=["lecture.txt"],
    )

    assert result["approval_status"] == "pending"
    assert result["answer_retry_count"] == 1
    assert len(retriever.calls) == 2
    assert all(
        call["document_names"] == ["lecture.txt"]
        for call in retriever.calls
    )
    assert retriever.calls[1]["query"] == "refined evidence query"
    assert "needs evidence" in rewriter.calls[0]
    assert "A claim without evidence." in rewriter.calls[0]
    assert "retrieve_after_answer_evaluation" in result["retrieval_path"]
    assert graph.answer_generator.calls[1] == {
        "question": "What is RAG?",
        "chunks": [fresh_chunk],
    }


def test_relevance_rewrite_loops_until_retries_are_exhausted_or_relevant():
    graph = create_test_graph()
    graph.max_retries = 2
    retriever = FakeRetriever()
    rewriter = FakeRewriter([
        "first refined query",
        "second refined query",
    ])
    graph.retriever = retriever
    graph.query_rewriter = rewriter
    graph.relevance_grader = SequencedGrader([False, False, True])

    result = graph.run(
        query="What is RAG?",
        notebook_id="test-notebook",
        thread_id="retrieval-rewrite-loop",
        document_summaries=["A lecture about RAG."],
        selected_document_names=["lecture.txt"],
    )

    assert result["approval_status"] == "pending"
    assert result["retry_count"] == 2
    assert result["query"] == "second refined query"
    assert len(retriever.calls) == 3
    assert len(rewriter.calls) == 2
    assert all(
        call["document_names"] == ["lecture.txt"]
        for call in retriever.calls
    )
