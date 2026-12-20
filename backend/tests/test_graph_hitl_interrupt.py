import pytest
from langgraph.checkpoint.memory import MemorySaver

from backend.app.graph.build_graph import (
    ContextaGraph,
    N_HUMAN_APPROVAL,
)


class FakeClassifier:
    def classify_query(self, query, document_summaries):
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
    def retrieve(self, notebook_id, query, top_k):
        return [{
            "id": "chunk-1",
            "text": "The lecture defines retrieval-augmented generation.",
            "metadata": {"document_name": "lecture.txt"},
        }]


class FakeGrader:
    def grade_documents(self, query, documents):
        return {
            "relevant_chunks": documents,
            "irrelevant_chunks": [],
            "needs_rewrite": False,
        }


class FakeRewriter:
    def rewrite_query(self, query):
        return query


class FakeAnswerGenerator:
    def generate_answer(self, question, chunks):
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

    assert result.get("approval_status") is None
    assert graph.get_state("abstained-answer")["next"] == ()
