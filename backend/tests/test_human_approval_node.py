import pytest

from backend.app.agents.human_approval_node import (
    create_human_approval_node,
)


@pytest.fixture
def state():
    return {
        "answer": "The project uses Python.",
    }


def test_pending_approval(state):
    state["human_approval"] = None

    node = create_human_approval_node()
    result = node(state)

    assert result["approval_status"] == "pending"
    assert "final_answer" not in result


def test_approved_answer(state):
    state["human_approval"] = True

    node = create_human_approval_node()
    result = node(state)

    assert result["approval_status"] == "approved"
    assert result["final_answer"] == "The project uses Python."


def test_rejected_answer(state):
    state["human_approval"] = False

    node = create_human_approval_node()
    result = node(state)

    assert result["approval_status"] == "rejected"
    assert result["final_answer"] is None


def test_invalid_state():
    node = create_human_approval_node()

    with pytest.raises(TypeError):
        node([])


def test_missing_answer():
    node = create_human_approval_node()

    with pytest.raises(ValueError):
        node({"human_approval": True})


def test_empty_answer():
    node = create_human_approval_node()

    with pytest.raises(ValueError):
        node({
            "answer": " ",
            "human_approval": True,
        })


def test_invalid_approval_value(state):
    state["human_approval"] = "yes"

    node = create_human_approval_node()

    with pytest.raises(ValueError):
        node(state)