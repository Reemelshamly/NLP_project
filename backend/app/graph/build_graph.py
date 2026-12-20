"""LangGraph assembly for the Contexta agentic RAG workflow.

Wires the existing agent nodes into a stateful graph with conditional
routing, a retrieval self-correction loop, answer evaluation with retry,
and a human-in-the-loop approval checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure the project root is on the import path (matches backend run scripts).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from backend.app.agents.query_classifier import QueryClassifier
from backend.app.agents.routing import route_query
from backend.app.agents.retrieval_node import create_retrieval_node
from backend.app.agents.relevance_grader import RelevanceGrader
from backend.app.agents.relevance_grader_node import (
    create_relevance_grader_node,
)
from backend.app.agents.query_rewriter import QueryRewriter
from backend.app.agents.query_rewriter_node import create_query_rewriter_node
from backend.app.generation.answer_generator import AnswerGenerator
from backend.app.generation.answer_evaluator import AnswerEvaluator
from backend.app.agents.answer_evaluation_node import (
    create_answer_evaluation_node,
)
from backend.app.agents.answer_routing import route_answer_evaluation
from backend.app.agents.answer_retry_node import create_answer_retry_node
from backend.app.agents.human_approval_node import create_human_approval_node
from backend.app.llm_client import LLMClient
from backend.app.retrieval.retriever import Retriever
from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.vectorstore.chroma_store import ChromaStore


# ---------------------------------------------------------------------------
# Node name constants
# ---------------------------------------------------------------------------
N_CLASSIFY = "classify"
N_RETRIEVE = "retrieve"
N_GRADE = "grade"
N_REWRITE = "rewrite"
N_GENERATE = "generate"
N_EVALUATE = "evaluate"
N_RETRY = "retry"
N_HUMAN_APPROVAL = "human_approval"
N_OUT_OF_SCOPE = "out_of_scope"
N_CLARIFICATION = "clarification"


def _ensure_list(value: Any, default: List | None = None) -> List:
    if default is None:
        default = []
    if isinstance(value, list) and value:
        return value
    return default


class ContextaGraph:
    """Compiled LangGraph with checkpointer for HITL pause/resume."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm_client: LLMClient | None = None,
        top_k: int = 5,
        max_retries: int = 2,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.embedding_model = EmbeddingModel()
        self.vector_store = ChromaStore()
        self.retriever = retriever or Retriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
        )

        self.query_classifier = QueryClassifier(llm_client=self.llm_client)
        self.relevance_grader = RelevanceGrader(llm_client=self.llm_client)
        self.query_rewriter = QueryRewriter(llm_client=self.llm_client)
        self.answer_generator = AnswerGenerator(llm_client=self.llm_client)
        self.answer_evaluator = AnswerEvaluator(llm_client=self.llm_client)

        self.top_k = top_k
        self.max_retries = max_retries
        self.graph = self._build()
        self.checkpointer = MemorySaver()
        self.compiled = self.graph.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------
    # Node wrappers
    # ------------------------------------------------------------------
    def _classify_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        notebook_id = state.get("notebook_id", "")
        summaries = _ensure_list(
            state.get("document_summaries"), [f"Notebook {notebook_id} sources"]
        )
        result = self.query_classifier.classify_query(query, summaries)
        route = route_query({"query_category": result["query_category"]})
        return {
            **state,
            "query_category": result["query_category"],
            "route": route,
            "classification_reason": result.get("reason", ""),
            "retrieval_path": [N_CLASSIFY],
        }

    def _retrieve_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        notebook_id = state.get("notebook_id", "")
        # Ensure the Chroma notebook collection exists so retrieval on an
        # empty notebook returns [] instead of crashing.
        try:
            self.vector_store.get_notebook(notebook_id)
        except Exception:
            try:
                self.vector_store.create_notebook(notebook_id)
            except Exception:
                pass
        node = create_retrieval_node(retriever=self.retriever, top_k=self.top_k)
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_RETRIEVE)
        return {**state, **result, "retrieval_path": path}

    def _grade_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_relevance_grader_node(grader=self.relevance_grader)
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_GRADE)
        return {**state, **result, "retrieval_path": path}

    def _rewrite_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_query_rewriter_node(
            rewriter=self.query_rewriter,
            retriever=self.retriever,
            grader=self.relevance_grader,
            top_k=self.top_k,
            max_retries=self.max_retries,
        )
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_REWRITE)
        return {**state, **result, "retrieval_path": path}

    def _generate_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        chunks = _ensure_list(state.get("relevant_chunks"))
        answer = self.answer_generator.generate_answer(question=query, chunks=chunks)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_GENERATE)
        return {
            **state,
            "answer": answer,
            "answer_retry_count": state.get("answer_retry_count", 0),
            "retrieval_path": path,
        }

    def _evaluate_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_answer_evaluation_node(evaluator=self.answer_evaluator)
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_EVALUATE)
        return {**state, **result, "retrieval_path": path}

    def _retry_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_answer_retry_node(
            generator=self.answer_generator,
            max_retries=self.max_retries,
        )
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_RETRY)
        return {**state, **result, "retrieval_path": path}

    def _human_approval_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_human_approval_node()
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_HUMAN_APPROVAL)
        return {**state, **result, "retrieval_path": path}

    def _out_of_scope_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            **state,
            "answer": (
                "This request is outside the scope of your uploaded documents. "
                "Please ask a question related to the indexed sources."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path")) + [N_OUT_OF_SCOPE]
            ),
        }

    def _clarification_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            **state,
            "answer": (
                "Your query is too vague to classify. Please rephrase with more "
                "detail about what you would like to know from your documents."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path")) + [N_CLARIFICATION]
            ),
        }

    # ------------------------------------------------------------------
    # Conditional edges
    # ------------------------------------------------------------------
    def _route_after_classify(self, state: Dict[str, Any]) -> str:
        route = state.get("route")
        if route == "retrieval":
            return N_RETRIEVE
        if route == "out_of_scope":
            return N_OUT_OF_SCOPE
        return N_CLARIFICATION

    def _route_after_grade(self, state: Dict[str, Any]) -> str:
        if state.get("needs_rewrite"):
            return N_REWRITE
        return N_GENERATE

    def _route_after_rewrite(self, state: Dict[str, Any]) -> str:
        status = state.get("retry_status")
        if status in ("success", "not_needed"):
            return N_GENERATE
        # Max retries reached or no improvement -> proceed with what we have
        return N_GENERATE

    def _route_after_evaluate(self, state: Dict[str, Any]) -> str:
        return route_answer_evaluation(state, max_retries=self.max_retries)

    def _route_after_retry(self, state: Dict[str, Any]) -> str:
        status = state.get("answer_retry_status")
        if status == "exhausted":
            return "answer_abstain"
        return N_EVALUATE

    # ------------------------------------------------------------------
    # Graph assembly
    # ------------------------------------------------------------------
    def _build(self) -> StateGraph:
        builder = StateGraph(dict)

        builder.add_node(N_CLASSIFY, self._classify_node)
        builder.add_node(N_RETRIEVE, self._retrieve_node)
        builder.add_node(N_GRADE, self._grade_node)
        builder.add_node(N_REWRITE, self._rewrite_node)
        builder.add_node(N_GENERATE, self._generate_node)
        builder.add_node(N_EVALUATE, self._evaluate_node)
        builder.add_node(N_RETRY, self._retry_node)
        builder.add_node(N_HUMAN_APPROVAL, self._human_approval_node)
        builder.add_node(N_OUT_OF_SCOPE, self._out_of_scope_node)
        builder.add_node(N_CLARIFICATION, self._clarification_node)

        builder.set_entry_point(N_CLASSIFY)

        # Initial routing: classification -> retrieval / out_of_scope / clarification
        builder.add_conditional_edges(
            N_CLASSIFY,
            self._route_after_classify,
            {
                N_RETRIEVE: N_RETRIEVE,
                N_OUT_OF_SCOPE: N_OUT_OF_SCOPE,
                N_CLARIFICATION: N_CLARIFICATION,
            },
        )

        # Retrieval -> grading
        builder.add_edge(N_RETRIEVE, N_GRADE)

        # Grading -> rewrite loop or generation
        builder.add_conditional_edges(
            N_GRADE,
            self._route_after_grade,
            {
                N_REWRITE: N_REWRITE,
                N_GENERATE: N_GENERATE,
            },
        )

        # Rewrite -> generation (loop back handled inside query_rewriter_node)
        builder.add_conditional_edges(
            N_REWRITE,
            self._route_after_rewrite,
            {
                N_GENERATE: N_GENERATE,
            },
        )

        # Generation -> evaluation
        builder.add_edge(N_GENERATE, N_EVALUATE)

        # Evaluation -> human_approval / retry / abstain
        builder.add_conditional_edges(
            N_EVALUATE,
            self._route_after_evaluate,
            {
                "human_approval": N_HUMAN_APPROVAL,
                "answer_retry": N_RETRY,
                "answer_abstain": END,
            },
        )

        # Retry -> re-evaluate or abstain
        builder.add_conditional_edges(
            N_RETRY,
            self._route_after_retry,
            {
                N_EVALUATE: N_EVALUATE,
                "answer_abstain": END,
            },
        )

        # Human approval is the HITL interrupt point -> end after decision
        builder.add_edge(N_HUMAN_APPROVAL, END)
        builder.add_edge(N_OUT_OF_SCOPE, END)
        builder.add_edge(N_CLARIFICATION, END)

        return builder

    # ------------------------------------------------------------------
    # Public run entrypoint
    # ------------------------------------------------------------------
    def run(
        self,
        query: str,
        notebook_id: str,
        thread_id: str | None = None,
        document_summaries: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Run the graph to completion (or to the first HITL interrupt)."""
        if thread_id is None:
            thread_id = f"notebook-{notebook_id}"

        config = {"configurable": {"thread_id": thread_id}}

        initial_state: Dict[str, Any] = {
            "query": query,
            "notebook_id": notebook_id,
            "document_summaries": document_summaries or [],
            "retrieval_path": [],
            "answer_retry_count": 0,
        }

        result = self.compiled.invoke(initial_state, config)
        return dict(result)

    def run(
        self,
        query: str,
        notebook_id: str,
        thread_id: str | None = None,
        document_summaries: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Run the graph to completion (or to a HITL-pending state).

        When the answer passes evaluation the graph reaches
        ``human_approval`` with no decision yet, so ``approval_status`` is
        ``"pending"`` and the UI can surface a pause-and-resume state.
        """
        if thread_id is None:
            thread_id = f"notebook-{notebook_id}"

        config = {"configurable": {"thread_id": thread_id}}

        initial_state: Dict[str, Any] = {
            "query": query,
            "notebook_id": notebook_id,
            "document_summaries": document_summaries or [],
            "retrieval_path": [],
            "answer_retry_count": 0,
        }

        result = self.compiled.invoke(initial_state, config)
        values = dict(result) if result else {}
        values["_thread_id"] = thread_id
        # Human approval is pending until the user decides.
        if values.get("approval_status") in (None, ""):
            values["approval_status"] = "pending"
        return values

    def get_state(self, thread_id: str) -> Dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        state = self.compiled.get_state(config)
        if not state:
            return {}
        return {
            "values": dict(state.values) if state.values else {},
            "next": tuple(state.next),
        }

    def update_state(self, thread_id: str, values: Dict[str, Any]) -> None:
        config = {"configurable": {"thread_id": thread_id}}
        self.compiled.update_state(config, values)

    def resume(self, thread_id: str, decision: bool | None = None) -> Dict[str, Any]:
        """Record a human-in-the-loop decision and finalize the answer.

        ``decision=True`` approves the generated answer; ``False`` rejects it.
        """
        config = {"configurable": {"thread_id": thread_id}}
        state = self.compiled.get_state(config)
        values = dict(state.values) if state and state.values else {}

        if decision is None:
            return values

        values["human_approval"] = decision
        approved = self._human_approval_node({**values, "human_approval": decision})
        values.update(approved)

        self.compiled.update_state(config, values)
        return values


def build_graph() -> ContextaGraph:
    return ContextaGraph()
