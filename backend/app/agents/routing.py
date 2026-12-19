
"""Conditional routing for the Contexta agent workflow."""

from typing import Any, Dict

from backend.app.agents.query_classifier import (
    DOCUMENT_QUERY,
    OUT_OF_SCOPE,
    CLARIFICATION_NEEDED,
)


RETRIEVAL_ROUTE = "retrieval"
OUT_OF_SCOPE_ROUTE = "out_of_scope"
CLARIFICATION_ROUTE = "clarification"


ROUTE_MAPPING = {
    DOCUMENT_QUERY: RETRIEVAL_ROUTE,
    OUT_OF_SCOPE: OUT_OF_SCOPE_ROUTE,
    CLARIFICATION_NEEDED: CLARIFICATION_ROUTE,
}


def route_query(state: Dict[str, Any]) -> str:
    """
    Select the next workflow node based on query classification.

    Expected input:
        {
            "query_category": "DOCUMENT_QUERY"
        }

    Returns:
        "retrieval", "out_of_scope", or "clarification"

    This function can be used as a LangGraph conditional edge function.
    """

    if not isinstance(state, dict):
        raise TypeError("state must be a dictionary.")

    category = state.get("query_category")

    if not isinstance(category, str):
        raise ValueError(
            "state must contain a valid query_category."
        )

    if category not in ROUTE_MAPPING:
        raise ValueError(
            f"Unknown query category: {category}"
        )

    return ROUTE_MAPPING[category]
