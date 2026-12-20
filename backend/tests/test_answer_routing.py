import pytest

from backend.app.agents.answer_routing import (
    route_answer_evaluation,
    HUMAN_APPROVAL_ROUTE,
    ANSWER_RETRY_ROUTE,
    ANSWER_ABSTAIN_ROUTE,
)


def test_passed_answer_routes_to_human_approval():
    state = {
        "answer_evaluation": {
            "passed": True,
            "should_abstain": False,
        },
        "answer_retry_count": 0,
    }

    assert route_answer_evaluation(state) == HUMAN_APPROVAL_ROUTE


def test_failed_answer_routes_to_retry():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": False,
        },
        "answer_retry_count": 0,
    }

    assert route_answer_evaluation(state) == ANSWER_RETRY_ROUTE


def test_abstention_retrieves_again_while_retries_remain():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": True,
        },
        "answer_retry_count": 0,
    }

    assert route_answer_evaluation(state) == ANSWER_RETRY_ROUTE


def test_abstention_routes_to_abstain_after_retry_limit():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": True,
        },
        "answer_retry_count": 2,
    }

    assert route_answer_evaluation(state) == ANSWER_ABSTAIN_ROUTE


def test_exhausted_retries_routes_to_abstain():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": False,
        },
        "answer_retry_count": 2,
    }

    assert route_answer_evaluation(state, max_retries=2) == ANSWER_ABSTAIN_ROUTE


def test_custom_retry_limit():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": False,
        },
        "answer_retry_count": 2,
    }

    assert route_answer_evaluation(state, max_retries=3) == ANSWER_RETRY_ROUTE


def test_invalid_state():
    with pytest.raises(TypeError):
        route_answer_evaluation([])


def test_missing_evaluation():
    with pytest.raises(ValueError):
        route_answer_evaluation({})


def test_invalid_retry_count():
    state = {
        "answer_evaluation": {
            "passed": False,
            "should_abstain": False,
        },
        "answer_retry_count": -1,
    }

    with pytest.raises(ValueError):
        route_answer_evaluation(state)


def test_invalid_max_retries():
    state = {
        "answer_evaluation": {
            "passed": True,
            "should_abstain": False,
        }
    }

    with pytest.raises(ValueError):
        route_answer_evaluation(state, max_retries=-1)