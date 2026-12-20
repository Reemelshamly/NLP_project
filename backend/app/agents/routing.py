
"""Conditional routing for the Contexta agent workflow."""

from typing import Any, Dict

from backend.app.agents.query_classifier import (
    DOCUMENT_QUERY,
    GENERAL_CONVERSATION,
    OUT_OF_SCOPE,
    CLARIFICATION_NEEDED,
    VALID_COMPLEXITIES,
)


RETRIEVAL_ROUTE = "retrieval"
EXPANDED_RETRIEVAL_ROUTE = "expanded_retrieval"
GENERAL_CONVERSATION_ROUTE = "general_conversation"
DOCUMENTS_REQUIRED_ROUTE = "documents_required"
OUT_OF_SCOPE_ROUTE = "out_of_scope"
CLARIFICATION_ROUTE = "clarification"


EXPECTED_DATA_SOURCES = {
    DOCUMENT_QUERY: "uploaded_documents",
    GENERAL_CONVERSATION: "general_assistant",
    OUT_OF_SCOPE: "none",
    CLARIFICATION_NEEDED: "none",
}

STATIC_ROUTE_MAPPING = {
    GENERAL_CONVERSATION: GENERAL_CONVERSATION_ROUTE,
    OUT_OF_SCOPE: OUT_OF_SCOPE_ROUTE,
    CLARIFICATION_NEEDED: CLARIFICATION_ROUTE,
}


def route_query(state: Dict[str, Any]) -> str:
    """
    Select the next workflow node based on query classification.

    Document queries are routed by complexity and document availability;
    conversational queries bypass retrieval.

    Returns:
        A route name suitable for a LangGraph conditional edge.

    This function can be used as a LangGraph conditional edge function.
    """

    if not isinstance(state, dict):
        raise TypeError("state must be a dictionary.")

    category = state.get("query_category")

    if not isinstance(category, str):
        raise ValueError(
            "state must contain a valid query_category."
        )

    if category not in EXPECTED_DATA_SOURCES:
        raise ValueError(
            f"Unknown query category: {category}"
        )

    expected_source = EXPECTED_DATA_SOURCES[category]
    data_source = state.get("data_source", expected_source)
    if data_source != expected_source:
        raise ValueError(
            f"Data source for {category} must be {expected_source}."
        )

    if category == DOCUMENT_QUERY:
        complexity = state.get("complexity", "simple")
        if (
            not isinstance(complexity, str)
            or complexity not in VALID_COMPLEXITIES
        ):
            raise ValueError(f"Unknown query complexity: {complexity}")
        if state.get("documents_available") is False:
            return DOCUMENTS_REQUIRED_ROUTE
        if complexity == "complex":
            return EXPANDED_RETRIEVAL_ROUTE
        return RETRIEVAL_ROUTE

    return STATIC_ROUTE_MAPPING[category]
