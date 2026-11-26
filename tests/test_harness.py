"""Harness 测试：自主工具选择、多轮 loop、确认写库、可撤销审计。"""

import shutil
import tempfile
import unittest
from pathlib import Path

from harness import AuditLog, ToolResult, open_harness
from harness.agent import RuleClient
from harness.tools import ToolRegistry, ToolSpec


class HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="harness-test-")
        self.ns = Path(self.tmp).name
        shutil.rmtree(Path("data/runtime") / self.ns, ignore_errors=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)
        shutil.rmtree(Path("data/runtime") / self.ns, ignore_errors=True)

    def test_tool_registry_filters_unknown_args(self) -> None:
        reg = ToolRegistry()
        reg.register(ToolSpec(name="ping", description="", parameters={
            "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"],
        }, handler=lambda x: ToolResult(True, str(x))))
        self.assertTrue(reg.call("ping", {"x": 1, "baby_id": "extra"}).ok)
        self.assertFalse(reg.call("missing", {}).ok)

    def test_autonomous_loop_query_and_rag(self) -> None:
        with open_harness(offline=True, namespace=self.ns) as (agent, _):
            stats = agent.run("今天喝了多少奶？", baby_id="b1")
            self.assertTrue(any("query_records" in s.tool_calls for s in stats.steps))
            self.assertIn("没有记录不代表没有喂养", stats.text)
            guide = agent.run("什么时候添加辅食", baby_id="b1")
            self.assertTrue(any("retrieve_guide" in s.tool_calls for s in guide.steps))
            self.assertIn("六个月", guide.text)
            self.assertIn("不作个体化健康判断", guide.text)

    def test_propose_confirm_write_audit_undo(self) -> None:
        with open_harness(offline=True, namespace=self.ns) as (agent, audit):
            preview = agent.run("刚喝了120毫升", baby_id="b1")
            self.assertIn("尚未写入", preview.text)
            self.assertIn("draft_version", preview.text)
            self.assertEqual(audit.list_entries(), [])

            confirmed = agent.run("确认", baby_id="b1")
            self.assertTrue(any("commit_record" in s.tool_calls for s in confirmed.steps))
            self.assertIn("已记录", confirmed.text)
            entries = audit.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertFalse(entries[0].undone)

            after_write = agent.run("今天喝了多少奶？", baby_id="b1")
            self.assertIn("1 次喂养，合计 120 mL", after_write.text)

            undone = agent.run("撤销", baby_id="b1")
            self.assertTrue(any("undo_last" in s.tool_calls for s in undone.steps))
            self.assertIn("已撤销", undone.text)
            self.assertTrue(audit.list_entries()[0].undone)

            after_undo = agent.run("今天喝了多少奶？", baby_id="b1")
            self.assertIn("没有记录不代表没有喂养", after_undo.text)

    def test_abnormal_value_rejected_before_write(self) -> None:
        with open_harness(offline=True, namespace=self.ns) as (agent, audit):
            result = agent.run("刚喝了1200毫升", baby_id="b1")
            self.assertLessEqual(len([s for s in result.steps if "commit_record" in s.tool_calls]), 1)
            self.assertEqual(audit.list_entries(), [])


if __name__ == "__main__":
    unittest.main()
