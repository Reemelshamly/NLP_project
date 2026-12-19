
import pytest

from backend.app.agents.routing import (
    route_query,
    RETRIEVAL_ROUTE,
    OUT_OF_SCOPE_ROUTE,
    CLARIFICATION_ROUTE,
)


@pytest.mark.parametrize(
    "category, expected_route",
    [
        ("DOCUMENT_QUERY", RETRIEVAL_ROUTE),
        ("OUT_OF_SCOPE", OUT_OF_SCOPE_ROUTE),
        ("CLARIFICATION_NEEDED", CLARIFICATION_ROUTE),
    ],
)
def test_query_routing(category, expected_route):
    state = {"query_category": category}

    result = route_query(state)

    assert result == expected_route


def test_document_query_routes_to_retrieval():
    assert route_query({
        "query_category": "DOCUMENT_QUERY"
    }) == "retrieval"


def test_out_of_scope_routes_correctly():
    assert route_query({
        "query_category": "OUT_OF_SCOPE"
    }) == "out_of_scope"


def test_clarification_routes_correctly():
    assert route_query({
        "query_category": "CLARIFICATION_NEEDED"
    }) == "clarification"


def test_missing_category():
    with pytest.raises(ValueError):
        route_query({})


def test_invalid_category():
    with pytest.raises(ValueError, match="Unknown query category"):
        route_query({
            "query_category": "GENERAL_QUERY"
        })


@pytest.mark.parametrize("state", [
    None,
    "DOCUMENT_QUERY",
    [],
    123,
])
def test_invalid_state_type(state):
    with pytest.raises(TypeError):
        route_query(state)


@pytest.mark.parametrize("category", [
    None,
    123,
    [],
])
def test_invalid_category_type(category):
    with pytest.raises(ValueError):
        route_query({
            "query_category": category
        })
