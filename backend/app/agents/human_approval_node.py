"""LangGraph-compatible human approval checkpoint."""

from typing import Any, Dict


def create_human_approval_node():

    def human_approval_node(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        answer = state.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("state must contain a non-empty answer.")

        approval = state.get("human_approval")

        # No decision has been provided yet.
        if approval is None:
            return {
                "approval_status": "pending",
            }

        if not isinstance(approval, bool):
            raise ValueError("human_approval must be True, False, or None.")

        # The answer is explicitly approved.
        if approval is True:
            return {
                "approval_status": "approved",
                "final_answer": answer.strip(),
            }

        # The answer is explicitly rejected.
        return {
            "approval_status": "rejected",
            "final_answer": None,
        }

    return human_approval_node