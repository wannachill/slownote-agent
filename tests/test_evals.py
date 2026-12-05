"""评估与脱敏账本自身的回归；不让合成数据或凭证混入 trace。"""
import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
from openai import OpenAI

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace

from src.evals.run import _score, evaluate, ratio, slot_counts
from src.models.deepseek import DeepSeekTurnModel
from src.observability.ledger import PriceRates, capture, span, usage_summary
from src.paths import ROOT, validate_runtime_path


class EvalMetricTests(unittest.TestCase):
    def test_zero_denominator_and_wrong_slot(self):
        self.assertIsNone(ratio(0, 0))
        self.assertEqual(slot_counts({"value": 120, "unit": "mL"}, {"value": 130, "unit": "mL"}), (1, 1, 1))

    def test_fabrication_is_not_the_same_as_refusal(self):
        case = {"id": "A", "group": "qa", "expected": {"intent": "qa", "slots": {}, "tools": [],
                "status": "done", "exact": "grounded", "contains": [], "citations": ["valid"], "audit_grounding": True}}
        answer = {"text": "grounded", "status": "done", "evidence": [{"source_id": "fake"}]}
        self.assertTrue(_score(case, {"intent": "qa"}, answer, [], True, True)["hallucinated"])
        refusal = _score(case, {"intent": "qa"}, {"text": "no", "status": "refused"}, [], True, True)
        self.assertFalse(refusal["hallucinated"])
        self.assertFalse(refusal["task_pass"])

    def test_dataset_and_single_case_with_nested_trace(self):
        dataset = ROOT / "src/evals/dataset.json"
        cases = json.loads(dataset.read_text('utf-8'))["cases"]
        self.assertEqual(len({case["id"] for case in cases}), 40)
        runtime = validate_runtime_path("data/runtime/sentinel").parent
        runtime.mkdir(exist_ok=True)
        with temp_namespace('eval-case-', root=runtime) as tmp:
            report = Path(tmp) / "qa.json"
            results = evaluate(dataset, report, only=("SN-01",))
            self.assertEqual(results["task_completion_rate"], 1)
            self.assertIsNone(results["hallucination_rate"])
            serialized = report.with_suffix('.trace.jsonl').read_text('utf-8')
            self.assertNotIn("120", json.dumps([{k:v for k,v in item.items() if k != 'duration_ms'} for item in json.loads(serialized)["spans"]]))
            self.assertNotIn("eval-baby", serialized)
            self.assertNotIn("draft_version", serialized)
            events = {s["id"]: s for s in json.loads(serialized)["spans"]}
            write = next(item for item in events.values() if item["name"] == "save_record")
            self.assertEqual(write["status"], "ok")
            persist = events[write["parent"]]
            self.assertEqual(persist["name"], "persist_record")
            self.assertEqual(events[persist["parent"]]["name"], "resume_confirmation")
            interrupted = next(item for item in events.values() if item["name"] == "confirm_draft"
                               and item["status"] == "interrupted")
            self.assertEqual(events[interrupted["parent"]]["name"], "handle_turn")
            self.assertLess(interrupted["id"], write["id"])
            self.assertTrue(all(set(item) == {"id", "parent", "layer", "name", "status", "duration_ms"}
                                for item in events.values()))

    def test_failed_graph_cli_case_writes_report_and_trace_and_exits_one(self):
        dataset = json.loads((ROOT / "src/evals/dataset.json").read_text("utf-8"))
        case = next(case for case in dataset["cases"] if case["id"] == "SN-01")
        case["expected"]["contains"] = ["故意设置为不会命中的回显"]
        dataset.update(cases=[case], target_case_count=1)

        with temp_namespace("eval-case-") as tmp:
            dataset_path = Path(tmp) / "failing-case.json"
            dataset_path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
            report_path = Path(tmp) / "report.json"
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "src.evals.run",
                 "--dataset", str(dataset_path), "--output", str(report_path)],
                cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60,
            )
            report = json.loads(report_path.read_text("utf-8"))
            self.assertEqual(report["counts"]["cases"], 1)
            self.assertEqual(report["counts"]["tasks_passed"], 0)
            self.assertFalse(report["cases"][0]["task_pass"])
            traces = [json.loads(line) for line in report_path.with_suffix(".trace.jsonl").read_text("utf-8").splitlines()]
            self.assertEqual([trace["case_id"] for trace in traces], [case["id"]])
            self.assertTrue(traces[0]["spans"], "失败样本仍须保留运行 trace")
            self.assertEqual(result.returncode, 1, f"{result.stdout}\n{result.stderr}")


class LedgerTests(unittest.TestCase):
    def test_cache_rates_unknown_billing_is_not_zero(self):
        rate = PriceRates(Decimal('0.1'), Decimal('1'), Decimal('2'), 'test-rates')
        with capture() as trace:
            with span("deepseek_json", "model") as event:
                event.usage(SimpleNamespace(prompt_tokens=100, completion_tokens=25,
                            model_extra={"prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 60,
                                         "arbitrary_text": "secret"}))
            self.assertEqual(usage_summary(trace.spans, rate)["estimated_model_cost_usd"], '0.000114')
            with self.assertRaises(RuntimeError), span("deepseek_json", "model"):
                raise RuntimeError("secret value")
        self.assertIsNone(usage_summary(trace.spans, rate)["estimated_model_cost_usd"])
        self.assertNotIn('secret', json.dumps(trace.export()))
        self.assertEqual(usage_summary([])["estimated_model_cost_usd"], '0')

    def test_openai_sdk_usage_only_never_payload(self):
        def handler(request):
            return httpx.Response(200, json={"id": "raw-secret", "model": "demo", "created": 0,
                   "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": '{"intent":"record","confidence":0.9}'}}],
                   "usage": {"prompt_tokens": 13, "completion_tokens": 3, "total_tokens": 16,
                            "prompt_cache_hit_tokens": 2, "prompt_cache_miss_tokens": 11}})
        with OpenAI(api_key="fake-secret", http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
            model = DeepSeekTurnModel(client, 'demo')
            with capture() as trace:
                self.assertEqual(model.classify('prompt-secret')["intent"], 'record')
        self.assertEqual(trace.spans[0]["tokens"], {"input": 13, "output": 3, "cached_input": 2, "uncached_input": 11})
        self.assertNotIn("secret", json.dumps(trace.export()))
