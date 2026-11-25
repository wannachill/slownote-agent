"""离线验证阶段 1 的路由边界；不需要密钥、业务库或网络。"""

import unittest
from datetime import UTC, datetime

from src.graph.state import Evidence, GraphState, TurnInput
from src.graph.workflow import _after_confirmation, _after_plan, _after_retrieval, _after_review, build_graph


def mock_turn() -> TurnInput:
    return {
        "turn_id": "turn-1", "baby_id": "demo-baby", "text": "刚喝了 120 毫升",
        "source": "text", "received_at": datetime(2026, 1, 5, tzinfo=UTC),
    }


class ScaffoldTests(unittest.TestCase):
    def test_compiles_and_write_has_one_predecessor(self) -> None:
        graph = build_graph().compile().get_graph()
        self.assertIn("emit_run_summary", graph.nodes)
        incoming = [edge.source for edge in graph.edges if edge.target == "persist_record"]
        self.assertEqual(incoming, ["confirm_draft"])

    def test_invocation_explicitly_fails_closed_at_first_stub(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "accept_input"):
            build_graph().compile().invoke({"turn": mock_turn()})

    def test_missing_plan_clarifies(self) -> None:
        self.assertEqual(_after_plan({}), "clarify")

    def test_only_review_pass_proceeds_to_confirmation(self) -> None:
        self.assertEqual(_after_review({}), "reply")
        for status in ("clarify", "reject"):
            self.assertEqual(_after_review({"review": {"status": status, "reasons": []}}), "reply")
        self.assertEqual(_after_review({"review": {"status": "pass", "reasons": []}}), "preview")

    def test_only_matching_approval_can_reach_write(self) -> None:
        state: GraphState = {
            "turn": mock_turn(),
            "pending_confirmation": {
                "turn_id": "turn-1", "baby_id": "demo-baby", "draft_version": "draft-1", "preview": "120 mL",
            },
        }
        self.assertEqual(_after_confirmation(state), "reply")
        for action in ("revise", "cancel"):
            state["confirmation"] = {"action": action, "draft_version": "draft-1"}
            self.assertEqual(_after_confirmation(state), "reply")
        state["confirmation"] = {"action": "approve", "draft_version": "old-draft"}
        self.assertEqual(_after_confirmation(state), "reply")
        state["confirmation"]["draft_version"] = "draft-1"
        self.assertEqual(_after_confirmation(state), "write")
        state["turn"]["baby_id"] = "other-baby"
        self.assertEqual(_after_confirmation(state), "reply")
        state["turn"]["baby_id"] = "demo-baby"
        state["turn"]["turn_id"] = "other-turn"
        self.assertEqual(_after_confirmation(state), "reply")

    def test_empty_retrieval_refuses(self) -> None:
        self.assertEqual(_after_retrieval({}), "refuse")
        self.assertEqual(_after_retrieval({"evidence": []}), "refuse")
        fixture: Evidence = {"source_id": "mock", "title": "Fixture", "locator": "§1", "excerpt": "test"}
        self.assertEqual(_after_retrieval({"evidence": [fixture]}), "advisor")
