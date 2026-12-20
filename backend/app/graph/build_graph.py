"""LangGraph assembly for the Contexta agentic RAG workflow.

Wires the existing agent nodes into a stateful graph with conditional
routing, a retrieval self-correction loop, answer evaluation with retry,
and a human-in-the-loop approval checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure the project root is on the import path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt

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
N_RETRIEVE_COMPLEX = "retrieve_complex"
N_GRADE = "grade"
N_REWRITE = "rewrite"
N_GENERATE = "generate"
N_EVALUATE = "evaluate"
N_RETRY = "retry"
N_ABSTAIN = "answer_abstain"
N_HUMAN_APPROVAL = "human_approval"
N_GENERAL_CONVERSATION = "general_conversation"
N_DOCUMENTS_REQUIRED = "documents_required"
N_OUT_OF_SCOPE = "out_of_scope"
N_CLARIFICATION = "clarification"


def _ensure_list(value: Any, default: List | None = None) -> List:
    """Return a list value or a default empty list."""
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
        vector_store: ChromaStore | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        self.llm_client = (
            llm_client if llm_client is not None else LLMClient()
        )

        # Optional dependency injection supports isolated experiments and
        # tests without changing the default application behavior.
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else EmbeddingModel()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else ChromaStore()
        )

        self.retriever = (
            retriever
            if retriever is not None
            else Retriever(
                vector_store=self.vector_store,
                embedding_model=self.embedding_model,
            )
        )

        self.query_classifier = QueryClassifier(
            llm_client=self.llm_client
        )
        self.relevance_grader = RelevanceGrader(
            llm_client=self.llm_client
        )
        self.query_rewriter = QueryRewriter(
            llm_client=self.llm_client
        )
        self.answer_generator = AnswerGenerator(
            llm_client=self.llm_client
        )
        self.answer_evaluator = AnswerEvaluator(
            llm_client=self.llm_client
        )

        self.top_k = top_k
        self.complex_top_k = max(top_k + 1, top_k * 2)
        self.max_retries = max_retries

        self.graph = self._build()
        self.checkpointer = MemorySaver()
        self.compiled = self.graph.compile(
            checkpointer=self.checkpointer
        )

    # ------------------------------------------------------------------
    # Node wrappers
    # ------------------------------------------------------------------

    def _classify_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        summaries = state.get("document_summaries", [])
<<<<<<< HEAD
        result = self.query_classifier.classify_query(query, summaries)
        selected_document_names = state.get("selected_document_names")
        documents_available = (
            bool(selected_document_names)
            if selected_document_names is not None
            else bool(summaries)
        )
=======
        document_names = state.get("selected_document_names", [])

        # Preserve compatibility with existing two-argument fake
        # classifiers used in graph tests when no filenames are supplied.
        if document_names:
            result = self.query_classifier.classify_query(
                query,
                summaries,
                selected_document_names=document_names,
            )
        else:
            result = self.query_classifier.classify_query(
                query,
                summaries,
            )

        # A selected filename is sufficient to indicate that the user has
        # selected a document. The actual content is checked by retrieval.
        documents_available = bool(summaries or document_names)

>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        classification_state = {
            **result,
            "documents_available": documents_available,
        }

        route = route_query(classification_state)

        return {
            **state,
            "query_category": result["query_category"],
            "complexity": result["complexity"],
            "data_source": result["data_source"],
            "route": route,
            "classification_reason": result.get("reason", ""),
            "documents_available": documents_available,
            "retrieval_path": [N_CLASSIFY],
        }

    def _retrieve_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return self._retrieve_with_top_k(
            state,
            self.top_k,
            N_RETRIEVE,
        )

    def _retrieve_complex_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._retrieve_with_top_k(
            state,
            self.complex_top_k,
            N_RETRIEVE_COMPLEX,
        )

    def _retrieve_with_top_k(
        self,
        state: Dict[str, Any],
        top_k: int,
        node_name: str,
    ) -> Dict[str, Any]:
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

        node = create_retrieval_node(
            retriever=self.retriever,
            top_k=top_k,
        )

        result = node(state)

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(node_name)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }

    def _grade_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_relevance_grader_node(
            grader=self.relevance_grader
        )

        result = node(state)

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(N_GRADE)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }

    def _rewrite_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        node = create_query_rewriter_node(
            rewriter=self.query_rewriter,
            retriever=self.retriever,
            grader=self.relevance_grader,
            top_k=(
                self.complex_top_k
                if state.get("complexity") == "complex"
                else self.top_k
            ),
            max_retries=self.max_retries,
        )

        result = node(state)

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(N_REWRITE)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }

    def _generate_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("original_query") or state.get("query", "")
        chunks = _ensure_list(state.get("relevant_chunks"))

        answer = self.answer_generator.generate_answer(
            question=query,
            chunks=chunks,
        )

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(N_GENERATE)

        return {
            **state,
            "answer": answer,
            "answer_retry_count": state.get(
                "answer_retry_count",
                0,
            ),
            "retrieval_path": path,
        }


    def _evaluate_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
<<<<<<< HEAD
        node = create_answer_evaluation_node(evaluator=self.answer_evaluator)
        evaluation_state = {
            **state,
            "query": state.get("original_query") or state.get("query", ""),
        }
        result = node(evaluation_state)
        path = list(_ensure_list(state.get("retrieval_path")))
=======
        node = create_answer_evaluation_node(
            evaluator=self.answer_evaluator
        )

        result = node(state)

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        path.append(N_EVALUATE)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }


    def _retry_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        top_k = (
            self.complex_top_k
            if state.get("complexity") == "complex"
            else self.top_k
        )
        node = create_answer_retry_node(
            generator=self.answer_generator,
            max_retries=self.max_retries,
            rewriter=self.query_rewriter,
            retriever=self.retriever,
            grader=self.relevance_grader,
            top_k=top_k,
        )
<<<<<<< HEAD
        result = node(state)
        path = list(_ensure_list(state.get("retrieval_path")))
        path.extend(
            [
                "rewrite_after_answer_evaluation",
                "retrieve_after_answer_evaluation",
                "grade_after_answer_evaluation",
                N_RETRY,
            ]
        )
        return {**state, **result, "retrieval_path": path}

    def _abstain_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        path = list(_ensure_list(state.get("retrieval_path")))
        path.append(N_ABSTAIN)
        return {
            **state,
            "answer": (
                "I couldn't find enough relevant support in the selected "
                "documents to answer reliably."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieved_chunks": [],
            "relevant_chunks": [],
            "retrieval_path": path,
        }

    def _human_approval_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
=======

        result = node(state)

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(N_RETRY)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }

    def _human_approval_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        decision = interrupt({
            "type": "answer_approval",
            "message": "Approve or reject the generated answer.",
        })

        node = create_human_approval_node()
        result = node({
            **state,
            "human_approval": decision,
        })

        path = list(
            _ensure_list(state.get("retrieval_path"))
        )
        path.append(N_HUMAN_APPROVAL)

        return {
            **state,
            **result,
            "retrieval_path": path,
        }

    def _out_of_scope_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            **state,
            "answer": (
                "This request is outside the scope of your uploaded documents. "
                "Please ask a question related to the indexed sources."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path"))
                + [N_OUT_OF_SCOPE]
            ),
        }

    def _clarification_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            **state,
            "answer": (
                "Your query is too vague to classify. Please rephrase with "
                "more detail about what you would like to know from your "
                "documents."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path"))
                + [N_CLARIFICATION]
            ),
        }

    def _general_conversation_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        answer = self.answer_generator.generate_general_response(
            state.get("query", "")
        )

        return {
            **state,
            "answer": answer,
            "final_answer": answer,
            "retrieved_chunks": [],
            "relevant_chunks": [],
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path"))
                + [N_GENERAL_CONVERSATION]
            ),
        }

    def _documents_required_node(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            **state,
            "answer": (
                "Select or upload course materials before asking a "
                "document-grounded question. You can still ask me about "
                "study strategies or how Contexta works."
            ),
            "final_answer": None,
            "approval_status": "completed",
            "retrieval_path": list(
                _ensure_list(state.get("retrieval_path"))
                + [N_DOCUMENTS_REQUIRED]
            ),
        }

    # ------------------------------------------------------------------
    # Conditional edges
    # ------------------------------------------------------------------

    def _route_after_classify(self, state: Dict[str, Any]) -> str:
        route = state.get("route")

        if route == "retrieval":
            return N_RETRIEVE

        if route == "expanded_retrieval":
            return N_RETRIEVE_COMPLEX

        if route == "general_conversation":
            return N_GENERAL_CONVERSATION

        if route == "documents_required":
            return N_DOCUMENTS_REQUIRED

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
<<<<<<< HEAD
        if status == "retry_needed":
            return N_REWRITE
        # Max retries reached or no improvement -> let answer evaluation decide.
=======

        # Max retries reached or no improvement: proceed with what we have.
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        return N_GENERATE

    def _route_after_evaluate(self, state: Dict[str, Any]) -> str:
        return route_answer_evaluation(
            state,
            max_retries=self.max_retries,
        )

    def _route_after_retry(self, state: Dict[str, Any]) -> str:
        status = state.get("answer_retry_status")

        if status == "exhausted":
<<<<<<< HEAD
            return N_ABSTAIN
=======
            return "answer_abstain"

>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        return N_EVALUATE

    # ------------------------------------------------------------------
    # Graph assembly
    # ------------------------------------------------------------------

    def _build(self) -> StateGraph:
        builder = StateGraph(dict)

        builder.add_node(N_CLASSIFY, self._classify_node)
        builder.add_node(N_RETRIEVE, self._retrieve_node)
        builder.add_node(
            N_RETRIEVE_COMPLEX,
            self._retrieve_complex_node,
        )
        builder.add_node(N_GRADE, self._grade_node)
        builder.add_node(N_REWRITE, self._rewrite_node)
        builder.add_node(N_GENERATE, self._generate_node)
        builder.add_node(N_EVALUATE, self._evaluate_node)
        builder.add_node(N_RETRY, self._retry_node)
<<<<<<< HEAD
        builder.add_node(N_ABSTAIN, self._abstain_node)
        builder.add_node(N_HUMAN_APPROVAL, self._human_approval_node)
        builder.add_node(N_GENERAL_CONVERSATION, self._general_conversation_node)
        builder.add_node(N_DOCUMENTS_REQUIRED, self._documents_required_node)
        builder.add_node(N_OUT_OF_SCOPE, self._out_of_scope_node)
        builder.add_node(N_CLARIFICATION, self._clarification_node)
=======
        builder.add_node(
            N_HUMAN_APPROVAL,
            self._human_approval_node,
        )
        builder.add_node(
            N_GENERAL_CONVERSATION,
            self._general_conversation_node,
        )
        builder.add_node(
            N_DOCUMENTS_REQUIRED,
            self._documents_required_node,
        )
        builder.add_node(
            N_OUT_OF_SCOPE,
            self._out_of_scope_node,
        )
        builder.add_node(
            N_CLARIFICATION,
            self._clarification_node,
        )
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b

        builder.set_entry_point(N_CLASSIFY)

        # Initial routing follows intent, complexity, and data availability.
        builder.add_conditional_edges(
            N_CLASSIFY,
            self._route_after_classify,
            {
                N_RETRIEVE: N_RETRIEVE,
                N_RETRIEVE_COMPLEX: N_RETRIEVE_COMPLEX,
                N_GENERAL_CONVERSATION: N_GENERAL_CONVERSATION,
                N_DOCUMENTS_REQUIRED: N_DOCUMENTS_REQUIRED,
                N_OUT_OF_SCOPE: N_OUT_OF_SCOPE,
                N_CLARIFICATION: N_CLARIFICATION,
            },
        )

        # Retrieval -> grading.
        builder.add_edge(N_RETRIEVE, N_GRADE)
        builder.add_edge(N_RETRIEVE_COMPLEX, N_GRADE)

        # Grading -> rewrite loop or generation.
        builder.add_conditional_edges(
            N_GRADE,
            self._route_after_grade,
            {
                N_REWRITE: N_REWRITE,
                N_GENERATE: N_GENERATE,
            },
        )

<<<<<<< HEAD
        # Rewrite and re-retrieve until relevance is adequate or retries expire.
=======
        # Rewrite -> generation.
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
        builder.add_conditional_edges(
            N_REWRITE,
            self._route_after_rewrite,
            {
                N_GENERATE: N_GENERATE,
                N_REWRITE: N_REWRITE,
            },
        )

        # Generation -> evaluation.
        builder.add_edge(N_GENERATE, N_EVALUATE)

        # Evaluation -> human approval / retry / abstain.
        builder.add_conditional_edges(
            N_EVALUATE,
            self._route_after_evaluate,
            {
                "human_approval": N_HUMAN_APPROVAL,
                "answer_retry": N_RETRY,
                "answer_abstain": N_ABSTAIN,
            },
        )

        # Retry -> re-evaluate or abstain.
        builder.add_conditional_edges(
            N_RETRY,
            self._route_after_retry,
            {
                N_EVALUATE: N_EVALUATE,
                N_ABSTAIN: N_ABSTAIN,
            },
        )

        # Human approval is the HITL interrupt point.
        builder.add_edge(N_HUMAN_APPROVAL, END)
        builder.add_edge(N_ABSTAIN, END)
        builder.add_edge(N_GENERAL_CONVERSATION, END)
        builder.add_edge(N_DOCUMENTS_REQUIRED, END)
        builder.add_edge(N_OUT_OF_SCOPE, END)
        builder.add_edge(N_CLARIFICATION, END)

        return builder

    # ------------------------------------------------------------------
    # Public run entrypoint
    # ------------------------------------------------------------------
<<<<<<< HEAD
=======

>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
    def run(
        self,
        query: str,
        notebook_id: str,
        thread_id: str | None = None,
        document_summaries: List[str] | None = None,
        selected_document_names: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Run the graph until completion or the human-approval interrupt."""

        if thread_id is None:
            thread_id = f"notebook-{notebook_id}"

<<<<<<< HEAD
        if selected_document_names is not None and (
            not isinstance(selected_document_names, list)
            or any(
                not isinstance(name, str) or not name.strip()
                for name in selected_document_names
            )
        ):
            raise ValueError(
                "selected_document_names must be a list of non-empty strings."
            )

        config = {"configurable": {"thread_id": thread_id}}
=======
        config = {
            "configurable": {
                "thread_id": thread_id,
            }
        }
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b

        initial_state: Dict[str, Any] = {
            "query": query,
            "original_query": query,
            "notebook_id": notebook_id,
            "document_summaries": document_summaries or [],
<<<<<<< HEAD
            "selected_document_names": selected_document_names,
=======
            "selected_document_names": selected_document_names or [],
>>>>>>> 338517edd9efe1d04fc0e963966d0c0be2dd771b
            "retrieval_path": [],
            "retry_count": 0,
            "answer_retry_count": 0,
        }

        result = self.compiled.invoke(
            initial_state,
            config,
        )

        values = dict(result) if result else {}
        values["_thread_id"] = thread_id

        snapshot = self.compiled.get_state(config)

        if (
            values.get("approval_status") in (None, "")
            and snapshot
            and N_HUMAN_APPROVAL in snapshot.next
        ):
            values["approval_status"] = "pending"

        return values

    def get_state(self, thread_id: str) -> Dict[str, Any]:
        """Return the current checkpoint state for a graph thread."""

        config = {
            "configurable": {
                "thread_id": thread_id,
            }
        }

        state = self.compiled.get_state(config)

        if not state:
            return {}

        return {
            "values": dict(state.values) if state.values else {},
            "next": tuple(state.next),
        }

    def resume(
        self,
        thread_id: str,
        decision: bool | None = None,
    ) -> Dict[str, Any]:
        """Resume the graph's pending approval interrupt with the decision."""

        config = {
            "configurable": {
                "thread_id": thread_id,
            }
        }

        state = self.compiled.get_state(config)
        values = dict(state.values) if state and state.values else {}

        if decision is None:
            values["_thread_id"] = thread_id
            return values

        if not isinstance(decision, bool):
            raise ValueError(
                "decision must be True, False, or None."
            )

        if not state or N_HUMAN_APPROVAL not in state.next:
            raise ValueError(
                "No human approval is pending for this thread."
            )

        result = self.compiled.invoke(
            Command(resume=decision),
            config,
        )

        values = dict(result) if result else {}
        values["_thread_id"] = thread_id

        return values


def build_graph() -> ContextaGraph:
    """Build and return the default Contexta graph."""
    return ContextaGraph()
