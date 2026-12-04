"""阶段 3 smoke：真实 stdio 协议、磁盘 checkpoint、画像与 Chroma；无网络。"""
import io
import unittest
import wave
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.asr import TranscriptionError, transcribe_wav
from src.graph.state import TurnInput
from src.paths import ROOT, validate_runtime_path
from src.runtime import open_runtime
from src.tools.mcp_client import LocalMcpReadTools, LocalToolError

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace


def turn(text: str, *, source="text") -> TurnInput:
    return {"turn_id": uuid4().hex, "baby_id": "demo-baby", "text": text, "source": source,
            "received_at": datetime(2026, 1, 5, 10, tzinfo=ZoneInfo("Asia/Shanghai"))}


class StageThreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = validate_runtime_path("data/runtime/test-sentinel").parent
        runtime.mkdir(parents=True, exist_ok=True)
        cls.tmp = temp_namespace("qa-", root=runtime)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.ns = Path(cls.tmp.name).name

    def test_real_mcp_discovery_and_persisted_graph_confirmation(self):
        session = uuid4().hex
        with open_runtime(offline=True, namespace=self.ns) as (agent, _):
            response = agent.handle_turn(thread_id=session, turn=turn("刚喝了77毫升", source="voice"))
            self.assertEqual(response["status"], "needs_confirmation")
            version = response["confirmation"]["draft_version"]
        with open_runtime(offline=True, namespace=self.ns) as (agent, _):
            self.assertIsNone(agent.pending(thread_id="not-my-session"))
            self.assertEqual(agent.pending(thread_id=session)["draft_version"], version)
            self.assertEqual(agent.resume_confirmation(thread_id=session, decision={"draft_version": version, "action": "approve"})["status"], "done")
            self.assertIsNone(agent.pending(thread_id=session))
            self.assertIn("77 mL", agent.handle_turn(thread_id=session, turn=turn("今天喝了多少奶？"))["text"])
            self.assertIn("覆盖 1/7 天", agent.handle_turn(thread_id=session, turn=turn("生成周报"))["text"])
        client = LocalMcpReadTools(Path(self.tmp.name) / "offline-records.sqlite3", ROOT)
        self.assertEqual({item["name"] for item in client.discover_read()}, {"list_records", "summarize_records"})
        with self.assertRaises(LocalToolError):
            client._run("read", "save_record", {})
        with self.assertRaises(LocalToolError):
            client._run("write", "save_record", {
                "baby_id": "demo-baby", "turn_id": "not-approved", "kind": "feeding",
                "occurred_at": "2026-01-05T10:00:00+08:00", "value": 10, "unit": "mL",
                "version": "forged", "grant": "forged",
            }, secret=bytes(32))

    def test_profile_conflict_fails_closed_while_explicit_values_win(self):
        session = uuid4().hex
        with open_runtime(offline=True, namespace=self.ns) as (agent, profiles):
            baby = "profile-test"
            start = {**turn("还是老样子"), "baby_id": baby}
            self.assertEqual(agent.handle_turn(thread_id=session, turn=start)["status"], "needs_clarification")
            saved = profiles.save_confirmed({"baby_id": baby, "version": "", "confirmed_defaults": {"amount_ml": 111}}, expected_version=None)
            choice = agent.handle_turn(thread_id=session, turn=start)
            self.assertIn("111 mL", choice["text"])
            from src.memory.profile import ProfileConflict
            with self.assertRaises(ProfileConflict):
                profiles.save_confirmed(saved, expected_version=None)
            profiles.save_confirmed({**saved, "confirmed_defaults": {"amount_ml": 112}}, expected_version=saved["version"])
            outcome = agent.resume_confirmation(thread_id=session, decision={"action": "approve", "draft_version": choice["confirmation"]["draft_version"]})
            self.assertIn("已变更", outcome["text"])
            explicit = agent.handle_turn(thread_id=session, turn={**turn("喂了113ml"), "baby_id": baby})
            self.assertIn("113 mL", explicit["text"])
            self.assertEqual(profiles.load(baby)["confirmed_defaults"]["amount_ml"], 112)
            agent.resume_confirmation(thread_id=session, decision={"action": "cancel", "draft_version": explicit["confirmation"]["draft_version"]})

    def test_chroma_source_and_refusal(self):
        session = uuid4().hex
        with open_runtime(offline=True, namespace=self.ns) as (agent, _):
            result = agent.handle_turn(thread_id=session, turn=turn("什么时候添加辅食？"))
            self.assertEqual(result["status"], "done")
            self.assertIn("NHS", result["evidence"][0]["title"])
            for text in ("指南：火星上有水吗？", "宝宝喝奶太少怎么办？", "指南：早产宝宝多久添加辅食？"):
                self.assertEqual(agent.handle_turn(thread_id=session, turn=turn(text))["status"], "refused")

    def test_local_wav_adapter_never_creates_a_record(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(3200))
        rec = Mock()
        rec.AcceptWaveform.return_value = False
        rec.FinalResult.return_value = '{"text":"刚 喝 了 120 毫升"}'
        with patch("vosk.KaldiRecognizer", return_value=rec) as make:
            self.assertEqual(transcribe_wav(buffer.getvalue(), object()), "刚喝了120毫升")
            self.assertEqual(make.call_args.args[1], 16000)
        with self.assertRaises(TranscriptionError):
            transcribe_wav(b"not wav", object())

    def test_model_reflection_cannot_overrule_hard_check(self):
        from dataclasses import replace
        from src.agents.main_agent import TextAgent
        checker = Mock(return_value={"consistent": True})
        with open_runtime(offline=True, namespace=self.ns) as (agent, _):
            trial = TextAgent(replace(agent._services, reflect=checker))
            self.assertEqual(trial.handle_turn(thread_id="review", turn=turn("喂了999ml"))["status"], "needs_clarification")
            checker.assert_not_called()
            checker.return_value = {"consistent": False}
            self.assertIn("自检未通过", trial.handle_turn(thread_id="review", turn=turn("喂了123ml"))["text"])
