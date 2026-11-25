"""阶段 2 回归：校验真实 SQL 副作用。外部模型由测试替身代替。"""

import json
import sqlite3
import unittest
from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import httpx
from openai import OpenAI

from src.agents.main_agent import TextAgent
from src.graph.services import RuntimeServices
from src.graph.state import TurnInput
from src.guardrails.policy import build_preview
from src.models.deepseek import DeepSeekTurnModel, ModelResponseError, OfflineTurnModel
from src.tools.sqlite_feeding import RecordRejected, SQLiteFeedingTools


class TextFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.tools = SQLiteFeedingTools(self.db)
        self.model = Mock(spec=OfflineTurnModel, wraps=OfflineTurnModel())
        self.agent = TextAgent(RuntimeServices(self.model, self.tools))
        self.now = datetime(2026, 1, 5, 12, tzinfo=ZoneInfo("Asia/Shanghai"))
        self.serial = 0

    def turn(self, text: str, *, baby: str = "demo-baby", when: datetime | None = None) -> TurnInput:
        self.serial += 1
        return {"turn_id": f"turn-{self.serial}", "baby_id": baby, "text": text,
                "received_at": when or self.now, "source": "text"}

    def ask(self, text: str, **kwargs):
        return self.agent.handle_turn(thread_id="session", turn=self.turn(text, **kwargs))

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM feeding_records").fetchone()[0]

    def test_confirm_writes_once_and_query_reads_actual_total(self) -> None:
        self.model.classify.return_value = {"intent": "record", "confidence": 0.92, "source": "llm"}
        turn = self.turn("刚喝了 120 毫升")
        result = self.agent.handle_turn(thread_id="session", turn=turn)
        self.assertEqual(result["status"], "needs_confirmation")
        self.assertIn("120 mL", result["text"])
        self.assertIn("+08:00", result["text"])
        decision = {"action": "approve", "draft_version": result["confirmation"]["draft_version"]}
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.agent.resume_confirmation(thread_id="other", decision=decision)["status"], "needs_clarification")
        self.assertEqual(self.agent.resume_confirmation(thread_id="session", decision={**decision, "draft_version": "stale"})["status"], "needs_confirmation")
        self.assertEqual(self.ask("今天喝了多少奶？")["status"], "needs_confirmation")
        self.assertEqual(self.count(), 0)
        # Simulate retry of the exact same input/version through a second execution.
        self.assertEqual(self.agent.resume_confirmation(thread_id="session", decision=decision)["status"], "done")
        self.assertEqual(self.agent.resume_confirmation(thread_id="session", decision=decision)["status"], "needs_clarification")
        self.agent.handle_turn(thread_id="session", turn=turn)
        self.agent.resume_confirmation(thread_id="session", decision=decision)
        self.assertEqual(self.count(), 1)
        self.model.classify.return_value = {"intent": "query", "confidence": 0.9, "source": "llm"}
        self.assertIn("1 次喂养，合计 120 mL", self.ask("今天喝了多少奶？")["text"])
        self.assertIn("没有喂养记录", self.ask("今天喝了多少奶？", baby="other-baby")["text"])
        self.assertEqual(self.model.propose_feeding.call_count, 2)

    def test_cancel_and_revise_do_not_write(self) -> None:
        for action, status in (("cancel", "cancelled"), ("revise", "needs_clarification")):
            result = self.ask("喂了90ml")
            self.assertEqual(result["status"], "needs_confirmation")
            decision = {"action": action, "draft_version": result["confirmation"]["draft_version"]}
            self.assertEqual(self.agent.resume_confirmation(thread_id="session", decision=decision)["status"], status)
        self.assertEqual(self.count(), 0)

    def test_low_confidence_conflict_and_unsafe_phrasings_never_propose(self) -> None:
        for label, score, text in (
            ("record", 0.4, "刚喝了120毫升"), ("query", 0.9, "刚喝了120毫升"),
            ("record", 0.99, "宝宝没喝120毫升"), ("record", 0.99, "如果喝了120毫升"),
            ("record", 0.99, "不用记刚喝了120毫升"), ("record", 0.99, "刚喝了120毫升？"),
            ("record", 0.99, "刚喝了120毫升，昨天喝了多少？"), ("record", 0.99, "还是老样子"),
            ("record", 0.99, "别把宝宝这顿110毫升奶记一下"),
            ("record", 0.99, "把宝宝这顿110毫升奶记一下？"),
            ("record", 0.99, "如果把宝宝这顿110毫升奶记一下"),
            ("record", 0.99, "把宝宝这顿110毫升奶记一下，今天奶喝了多少？"),
        ):
            with self.subTest(text=text):
                self.model.classify.return_value = {"intent": label, "confidence": score, "source": "llm"}
                self.assertEqual(self.ask(text)["status"], "needs_clarification")
        self.model.propose_feeding.assert_not_called()
        self.assertEqual(self.count(), 0)

    def test_model_outage_uses_rule_for_query_without_guessing_write_args(self) -> None:
        self.model.classify.side_effect = ModelResponseError("offline")
        self.model.propose_feeding.side_effect = ModelResponseError("offline")
        self.assertIn("没有喂养记录", self.ask("昨天喝了多少奶？")["text"])
        self.assertEqual(self.ask("刚喝了120毫升")["status"], "error")
        self.assertEqual(self.count(), 0)

    def test_malformed_or_hallucinated_model_args_do_not_reach_preview(self) -> None:
        for proposal in ({"amount_ml": "120"}, {"amount_ml": 120.0}, {"amount_ml": 125},
                         {"amount_ml": True}, {"amount_ml": 120, "unit": "oz"}, {}):
            with self.subTest(proposal=proposal):
                self.model.propose_feeding.return_value = proposal
                self.assertEqual(self.ask("刚喝了120毫升")["status"], "needs_clarification")
        self.assertEqual(self.count(), 0)

    def test_abnormal_values_and_unsupported_qa_do_not_write(self) -> None:
        self.assertIn("超出", self.ask("喝了800毫升")["text"])
        self.assertIn("超出", self.ask("喝了-1毫升")["text"])
        self.assertEqual(self.ask("宝宝喝奶太少怎么办？")["status"], "refused")
        self.assertEqual(self.count(), 0)

    def test_query_uses_local_day_boundary_and_tool_checks_draft_version(self) -> None:
        midnight = self.now.replace(hour=0)
        for when, volume in ((midnight, 100), (midnight.replace(day=4, hour=23, minute=59), 90)):
            turn = self.turn(f"喂了{volume}ml", when=when)
            draft = {"kind": "feeding", "value": volume, "unit": "mL", "occurred_at": when}
            preview = build_preview(turn, draft)
            with self.assertRaises(RecordRejected):
                self.tools.save_record("demo-baby", draft, turn_id=turn["turn_id"], confirmation_token="wrong")
            self.tools.save_record("demo-baby", draft, turn_id=turn["turn_id"], confirmation_token=preview["draft_version"])
        self.assertIn("90 mL", self.ask("昨天喝了多少奶？")["text"])
        self.assertIn("100 mL", self.ask("今天喝了多少奶？")["text"])
        self.assertIn("190 mL", self.ask("最近7天喝了多少奶？")["text"])


class DeepSeekContractTests(unittest.TestCase):
    def model(self, handler) -> DeepSeekTurnModel:
        http = httpx.Client(transport=httpx.MockTransport(handler))
        client = OpenAI(api_key="not-a-real-key", base_url="https://api.deepseek.com", http_client=http, max_retries=0)
        self.addCleanup(client.close)
        return DeepSeekTurnModel(client, "deepseek-v4-flash")

    @staticmethod
    def response(message, finish_reason):
        return httpx.Response(200, json={
            "id": "demo", "created": 0, "model": "deepseek-v4-flash", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
        })

    def test_openai_compatible_wire_format(self) -> None:
        def handler(request):
            self.assertEqual(request.url.path, "/chat/completions")
            payload = json.loads(request.content)
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            if "tools" not in payload:
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                return self.response({"content": '{"intent":"record","confidence":0.91}'}, "stop")
            self.assertEqual([tool["function"]["name"] for tool in payload["tools"]], ["propose_feeding"])
            return self.response({"tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": "propose_feeding", "arguments": '{"amount_ml":120}',
            }}]}, "tool_calls")
        model = self.model(handler)
        self.assertEqual(model.classify("刚喝了120毫升")["intent"], "record")
        self.assertEqual(model.propose_feeding("刚喝了120毫升"), {"amount_ml": 120})

    def test_duplicate_fields_and_non_proposal_tools_are_rejected(self) -> None:
        def handler(request):
            payload = json.loads(request.content)
            if "tools" not in payload:
                return self.response({"content": '{"intent":"record","confidence":0.99,"intent":"query"}'}, "stop")
            return self.response({"tool_calls": [{"id": "call-2", "type": "function", "function": {
                "name": "save_record", "arguments": '{"amount_ml":120}',
            }}]}, "tool_calls")
        model = self.model(handler)
        with self.assertRaises(ModelResponseError):
            model.classify("今天喝了多少奶？")
        with self.assertRaises(ModelResponseError):
            model.propose_feeding("刚喝了120毫升")
