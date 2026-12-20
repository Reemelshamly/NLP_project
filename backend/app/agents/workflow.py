
"""End-to-end LangGraph workflow for the Contexta RAG agent."""

import time
from typing import Any, Dict, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.agents.routing import (
    route_query,
    RETRIEVAL_ROUTE,
    EXPANDED_RETRIEVAL_ROUTE,
    GENERAL_CONVERSATION_ROUTE,
    DOCUMENTS_REQUIRED_ROUTE,
    OUT_OF_SCOPE_ROUTE,
    CLARIFICATION_ROUTE,
)
from backend.app.agents.retrieval_node import create_retrieval_node
from backend.app.agents.relevance_grader_node import (
    create_relevance_grader_node,
)
from backend.app.agents.query_rewriter_node import (
    create_query_rewriter_node,
)
from backend.app.agents.answer_evaluation_node import (
    create_answer_evaluation_node,
)
from backend.app.agents.answer_retry_node import create_answer_retry_node
from backend.app.agents.answer_routing import (
    route_answer_evaluation,
    HUMAN_APPROVAL_ROUTE,
    ANSWER_RETRY_ROUTE,
    ANSWER_ABSTAIN_ROUTE,
)
from backend.app.agents.human_approval_node import (
    create_human_approval_node,
)


class WorkflowState(TypedDict, total=False):
    query: str
    original_query: str
    notebook_id: str
    document_summaries: list
    selected_document_names: list
    query_category: str
    complexity: str
    data_source: str
    documents_available: bool
    reason: str
    original_query: str
    retrieved_chunks: list
    relevant_chunks: list
    irrelevant_chunks: list
    needs_rewrite: bool
    retry_count: int
    answer: str
    answer_evaluation: dict
    answer_retry_count: int
    human_approval: Any
    approval_status: str
    final_answer: Any
    workflow_status: str
    abstention_reason: str
    generation_attempt_latencies: list
    answer_retry_latencies: list
    generation_latency_seconds: float


def build_agent_workflow(
    classifier: Any,
    retriever: Any,
    grader: Any,
    rewriter: Any,
    answer_generator: Any,
    answer_evaluator: Any,
    top_k: int = 5,
    max_retrieval_retries: int = 2,
    max_answer_retries: int = 2,
):
    """Build and compile the complete document-grounded agent workflow."""

    if not callable(getattr(classifier, "classify_query", None)):
        raise ValueError("classifier must provide classify_query().")

    if not callable(getattr(answer_generator, "generate_answer", None)):
        raise ValueError("answer_generator must provide generate_answer().")

    if not callable(
        getattr(answer_generator, "generate_general_response", None)
    ):
        raise ValueError(
            "answer_generator must provide generate_general_response()."
        )

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(max_retrieval_retries, int)
        or isinstance(max_retrieval_retries, bool)
        or max_retrieval_retries < 0
    ):
        raise ValueError("max_retrieval_retries must be non-negative.")

    if (
        not isinstance(max_answer_retries, int)
        or isinstance(max_answer_retries, bool)
        or max_answer_retries < 0
    ):
        raise ValueError("max_answer_retries must be non-negative.")

    complex_top_k = max(top_k + 1, top_k * 2)
    retrieval_node = create_retrieval_node(retriever, top_k)
    complex_retrieval_node = create_retrieval_node(retriever, complex_top_k)
    grading_node = create_relevance_grader_node(grader)

    rewrite_node = create_query_rewriter_node(
        rewriter=rewriter,
        retriever=retriever,
        grader=grader,
        top_k=top_k,
        max_retries=max_retrieval_retries,
    )
    complex_rewrite_node = create_query_rewriter_node(
        rewriter=rewriter,
        retriever=retriever,
        grader=grader,
        top_k=complex_top_k,
        max_retries=max_retrieval_retries,
    )

    evaluation_node = create_answer_evaluation_node(answer_evaluator)
    approval_node = create_human_approval_node()

    def classify_node(state: Dict[str, Any]) -> Dict[str, Any]:
        result = classifier.classify_query(
            query=state["query"],
            document_summaries=state["document_summaries"],
        )
        return {
            **result,
            "original_query": state.get("original_query", state["query"]),
            "documents_available": bool(state["document_summaries"]),
        }

    def generate_node(state: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()

        answer = answer_generator.generate_answer(
            question=state.get("original_query", state["query"]),
            chunks=state.get("relevant_chunks", []),
        )

        elapsed = time.perf_counter() - start

        latencies = list(
            state.get("generation_attempt_latencies", [])
        )
        latencies.append(elapsed)

        return {
            "answer": answer,
            "generation_latency_seconds": elapsed,
            "generation_attempt_latencies": latencies,
        }

    def timed_retry_node(state: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        retry_node = create_answer_retry_node(
            answer_generator,
            max_retries=max_answer_retries,
            rewriter=rewriter,
            retriever=retriever,
            grader=grader,
            top_k=(
                complex_top_k
                if state.get("complexity") == "complex"
                else top_k
            ),
        )
        result = retry_node(state)
        elapsed = time.perf_counter() - start

        latencies = list(state.get("answer_retry_latencies", []))
        if result.get("answer_retry_status") == "retried":
            latencies.append(elapsed)

        result["answer_retry_latencies"] = latencies
        return result

    def evaluate_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return evaluation_node({
            **state,
            "query": state.get("original_query", state["query"]),
        })

    def out_of_scope_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "workflow_status": "out_of_scope",
            "final_answer": None,
        }

    def clarification_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "workflow_status": "clarification_needed",
            "final_answer": None,
        }

    def general_conversation_node(state: Dict[str, Any]) -> Dict[str, Any]:
        answer = answer_generator.generate_general_response(state["query"])
        return {
            "answer": answer,
            "final_answer": answer,
            "approval_status": "completed",
            "workflow_status": "general_conversation",
        }

    def documents_required_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "answer": (
                "Select or upload course materials before asking a "
                "document-grounded question. You can still ask about study "
                "strategies or how Contexta works."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "workflow_status": "documents_required",
        }

    def abstain_node(state: Dict[str, Any]) -> Dict[str, Any]:
        evaluation = state.get("answer_evaluation", {})
        reason = evaluation.get(
            "explanation",
            "No sufficiently relevant document evidence was found.",
        )

        return {
            "workflow_status": "abstained",
            "final_answer": None,
            "abstention_reason": reason,
        }

    def approval_result_node(state: Dict[str, Any]) -> Dict[str, Any]:
        result = approval_node(state)

        if result["approval_status"] == "approved":
            result["workflow_status"] = "approved"
        elif result["approval_status"] == "rejected":
            result["workflow_status"] = "rejected"
        else:
            result["workflow_status"] = "pending_approval"

        return result

    def route_after_relevance(state: Dict[str, Any]) -> str:
        if state.get("relevant_chunks"):
            return "generate"

        if (
            state.get("needs_rewrite", False)
            and state.get("retry_count", 0) < max_retrieval_retries
        ):
            return (
                "rewrite_complex"
                if state.get("complexity") == "complex"
                else "rewrite"
            )

        return "abstain"

    def route_after_rewrite(state: Dict[str, Any]) -> str:
        if state.get("relevant_chunks"):
            return "generate"

        if state.get("retry_exhausted", False):
            return "abstain"

        if state.get("retry_count", 0) >= max_retrieval_retries:
            return "abstain"

        if state.get("needs_rewrite", False):
            return (
                "rewrite_complex"
                if state.get("complexity") == "complex"
                else "rewrite"
            )

        return "abstain"

    def route_after_answer_evaluation(state: Dict[str, Any]) -> str:
        return route_answer_evaluation(
            state,
            max_retries=max_answer_retries,
        )

    graph = StateGraph(WorkflowState)

    graph.add_node("classify", classify_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("expanded_retrieval", complex_retrieval_node)
    graph.add_node("grade_relevance", grading_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("rewrite_complex", complex_rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("evaluate_answer", evaluate_node)
    graph.add_node("retry_answer", timed_retry_node)
    graph.add_node("human_approval", approval_result_node)
    graph.add_node("abstain", abstain_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("clarification", clarification_node)
    graph.add_node("general_conversation", general_conversation_node)
    graph.add_node("documents_required", documents_required_node)

    graph.add_edge(START, "classify")

    graph.add_conditional_edges(
        "classify",
        route_query,
        {
            RETRIEVAL_ROUTE: "retrieval",
            EXPANDED_RETRIEVAL_ROUTE: "expanded_retrieval",
            GENERAL_CONVERSATION_ROUTE: "general_conversation",
            DOCUMENTS_REQUIRED_ROUTE: "documents_required",
            OUT_OF_SCOPE_ROUTE: "out_of_scope",
            CLARIFICATION_ROUTE: "clarification",
        },
    )

    graph.add_edge("retrieval", "grade_relevance")
    graph.add_edge("expanded_retrieval", "grade_relevance")

    graph.add_conditional_edges(
        "grade_relevance",
        route_after_relevance,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "rewrite_complex": "rewrite_complex",
            "abstain": "abstain",
        },
    )

    graph.add_conditional_edges(
        "rewrite",
        route_after_rewrite,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "rewrite_complex": "rewrite_complex",
            "abstain": "abstain",
        },
    )

    graph.add_conditional_edges(
        "rewrite_complex",
        route_after_rewrite,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "rewrite_complex": "rewrite_complex",
            "abstain": "abstain",
        },
    )

    graph.add_edge("generate", "evaluate_answer")

    graph.add_conditional_edges(
        "evaluate_answer",
        route_after_answer_evaluation,
        {
            HUMAN_APPROVAL_ROUTE: "human_approval",
            ANSWER_RETRY_ROUTE: "retry_answer",
            ANSWER_ABSTAIN_ROUTE: "abstain",
        },
    )

    graph.add_edge("retry_answer", "evaluate_answer")

    graph.add_edge("human_approval", END)
    graph.add_edge("abstain", END)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("clarification", END)
    graph.add_edge("general_conversation", END)
    graph.add_edge("documents_required", END)

    return graph.compile()
