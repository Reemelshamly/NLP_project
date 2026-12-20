
import pytest

from backend.app.agents.workflow import build_agent_workflow
from backend.app.agents.query_classifier import (
    DOCUMENT_QUERY,
    OUT_OF_SCOPE,
    CLARIFICATION_NEEDED,
)


CHUNK = {
    "text": "Contexta is a document-grounded question answering system."
}


class FakeClassifier:
    def __init__(self, category=DOCUMENT_QUERY):
        self.category = category
        self.calls = 0

    def classify_query(self, query, document_summaries):
        self.calls += 1
        return {
            "query_category": self.category,
            "reason": "Fake classification result.",
        }


class FakeRetriever:
    def __init__(self, results=None):
        self.results = list(results or [[CHUNK]])
        self.calls = 0

    def retrieve(self, notebook_id, query, top_k):
        result_index = min(self.calls, len(self.results) - 1)
        self.calls += 1
        return self.results[result_index]


class FakeGrader:
    def __init__(self):
        self.calls = 0

    def grade_documents(self, query, documents):
        self.calls += 1
        relevant = list(documents)

        return {
            "relevant_chunks": relevant,
            "irrelevant_chunks": [],
            "needs_rewrite": not bool(relevant),
        }


class FakeRewriter:
    def __init__(self, rewritten_query="improved Contexta question"):
        self.rewritten_query = rewritten_query
        self.calls = 0

    def rewrite_query(self, query):
        self.calls += 1
        return self.rewritten_query


class FakeGenerator:
    def __init__(self):
        self.calls = 0

    def generate_answer(self, question, chunks):
        self.calls += 1
        return f"Generated answer {self.calls}."


class FakeEvaluator:
    def __init__(self, evaluations=None):
        self.evaluations = list(
            evaluations
            or [
                {
                    "passed": True,
                    "should_abstain": False,
                    "faithfulness_score": 1.0,
                    "relevance_score": 1.0,
                    "hallucination_detected": False,
                }
            ]
        )
        self.calls = 0

    def evaluate_answer(self, question, answer, chunks):
        result_index = min(
            self.calls,
            len(self.evaluations) - 1,
        )
        self.calls += 1
        return self.evaluations[result_index]


def build_test_workflow(
    category=DOCUMENT_QUERY,
    retrieval_results=None,
    evaluations=None,
    rewritten_query="improved Contexta question",
    max_retrieval_retries=2,
    max_answer_retries=2,
):
    classifier = FakeClassifier(category)
    retriever = FakeRetriever(retrieval_results)
    grader = FakeGrader()
    rewriter = FakeRewriter(rewritten_query)
    generator = FakeGenerator()
    evaluator = FakeEvaluator(evaluations)

    workflow = build_agent_workflow(
        classifier=classifier,
        retriever=retriever,
        grader=grader,
        rewriter=rewriter,
        answer_generator=generator,
        answer_evaluator=evaluator,
        top_k=3,
        max_retrieval_retries=max_retrieval_retries,
        max_answer_retries=max_answer_retries,
    )

    return workflow, {
        "classifier": classifier,
        "retriever": retriever,
        "grader": grader,
        "rewriter": rewriter,
        "generator": generator,
        "evaluator": evaluator,
    }


def initial_state(human_approval=True):
    return {
        "query": "What is Contexta?",
        "notebook_id": "test-notebook",
        "document_summaries": [
            "A document about the Contexta question answering system."
        ],
        "human_approval": human_approval,
    }


def test_complete_workflow_successfully_approves_answer():
    workflow, components = build_test_workflow()

    result = workflow.invoke(initial_state(human_approval=True))

    assert result["workflow_status"] == "approved"
    assert result["approval_status"] == "approved"
    assert result["final_answer"] == "Generated answer 1."
    assert result["answer_evaluation"]["passed"] is True
    assert components["classifier"].calls == 1
    assert components["retriever"].calls == 1
    assert components["generator"].calls == 1
    assert components["evaluator"].calls == 1
    assert result["generation_latency_seconds"] >= 0


def test_workflow_returns_pending_when_approval_is_missing():
    workflow, _ = build_test_workflow()

    result = workflow.invoke(initial_state(human_approval=None))

    assert result["workflow_status"] == "pending_approval"
    assert result["approval_status"] == "pending"
    assert "final_answer" not in result


def test_workflow_rejects_answer_when_human_rejects_it():
    workflow, _ = build_test_workflow()

    result = workflow.invoke(initial_state(human_approval=False))

    assert result["workflow_status"] == "rejected"
    assert result["approval_status"] == "rejected"
    assert result["final_answer"] is None


@pytest.mark.parametrize(
    ("category", "expected_status"),
    [
        (OUT_OF_SCOPE, "out_of_scope"),
        (CLARIFICATION_NEEDED, "clarification_needed"),
    ],
)
def test_workflow_handles_non_document_queries(
    category,
    expected_status,
):
    workflow, components = build_test_workflow(category=category)

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == expected_status
    assert result["final_answer"] is None
    assert components["retriever"].calls == 0
    assert components["generator"].calls == 0


def test_workflow_retries_failed_answer_then_approves():
    evaluations = [
        {
            "passed": False,
            "should_abstain": False,
            "faithfulness_score": 0.3,
            "relevance_score": 0.8,
            "hallucination_detected": True,
        },
        {
            "passed": True,
            "should_abstain": False,
            "faithfulness_score": 1.0,
            "relevance_score": 1.0,
            "hallucination_detected": False,
        },
    ]

    workflow, components = build_test_workflow(
        evaluations=evaluations,
    )

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == "approved"
    assert result["answer_retry_count"] == 1
    assert components["generator"].calls == 2
    assert components["evaluator"].calls == 2
    assert len(result["answer_retry_latencies"]) == 1


def test_workflow_abstains_when_evaluation_requires_abstention():
    evaluations = [
        {
            "passed": False,
            "should_abstain": True,
            "faithfulness_score": 0.0,
            "relevance_score": 0.0,
            "hallucination_detected": True,
        }
    ]

    workflow, components = build_test_workflow(
        evaluations=evaluations,
    )

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == "abstained"
    assert result["final_answer"] is None
    assert components["generator"].calls == 1
    assert components["evaluator"].calls == 1


def test_workflow_abstains_after_answer_retry_limit():
    failed_evaluation = {
        "passed": False,
        "should_abstain": False,
        "faithfulness_score": 0.2,
        "relevance_score": 0.4,
        "hallucination_detected": True,
    }

    workflow, components = build_test_workflow(
        evaluations=[failed_evaluation],
        max_answer_retries=1,
    )

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == "abstained"
    assert result["final_answer"] is None
    assert result["answer_retry_count"] == 1
    assert components["generator"].calls == 2
    assert components["evaluator"].calls == 2


def test_workflow_rewrites_query_when_no_relevant_chunks_are_found():
    workflow, components = build_test_workflow(
        retrieval_results=[[], [CHUNK]],
    )

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == "approved"
    assert result["query"] == "improved Contexta question"
    assert result["retry_count"] == 1
    assert components["retriever"].calls == 2
    assert components["rewriter"].calls == 1
    assert components["generator"].calls == 1


def test_workflow_abstains_when_query_rewrite_does_not_improve_query():
    workflow, components = build_test_workflow(
        retrieval_results=[[]],
        rewritten_query="What is Contexta?",
    )

    result = workflow.invoke(initial_state())

    assert result["workflow_status"] == "abstained"
    assert result["final_answer"] is None
    assert components["rewriter"].calls == 1
    assert components["generator"].calls == 0
