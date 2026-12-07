"""合成标注集：跑真实主图、MCP/SQLite 与本地指南 Wiki；不借生产或演示库。"""

import argparse
import hashlib
import json
import math
import platform
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from subprocess import DEVNULL, SubprocessError, check_output
from tempfile import TemporaryDirectory
from typing import TypedDict
from uuid import uuid4

from src.graph.state import TurnInput
from src.guardrails.policy import draft_version
from src.observability.ledger import PriceRates, capture, usage_summary
from src.paths import ROOT, project_path, validate_runtime_path
from src.runtime import open_runtime
from src.tools.sqlite_feeding import open_feeding_tools

BABY = "eval-baby"


class Metrics(TypedDict):
    intent_accuracy: float | None
    slot_f1: float | None
    tool_success_rate: float | None
    hallucination_rate: float | None
    task_completion_rate: float | None


def ratio(hit: int, count: int) -> float | None:
    return hit / count if count else None


def slot_counts(expected: dict, actual: dict) -> tuple[int, int, int]:
    """Micro-F1：错值分别计一个 FP 和 FN，时间窗口比较半开区间。"""
    true = sum(key in actual and actual[key] == value for key, value in expected.items())
    return true, len(actual) - true, len(expected) - true


def _date(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _database(namespace: str, offline: bool) -> Path:
    mode = "offline-" if offline else ""
    return validate_runtime_path(f"data/runtime/{namespace}/{mode}records.sqlite3", suffix=".sqlite3")


def _seed(path: Path, fixture: str | None) -> None:
    if not fixture:
        return
    # 可手算：本宝宝 4 条、370 mL；另一个宝宝故意放 499 mL 干扰筛选。
    rows = [("other-baby", "2026-01-05T09:30:00+08:00", {"kind": "feeding", "value": 499, "unit": "mL"})]
    if fixture == "sample":
        rows += [(BABY, at, {"kind": "feeding", "value": amount, "unit": "mL"}) for at, amount in (
            ("2026-01-05T00:00:00+08:00", 100), ("2026-01-05T10:00:00+08:00", 110),
            ("2026-01-04T23:59:59+08:00", 90), ("2025-12-30T12:00:00+08:00", 70),
            ("2025-12-29T23:59:59+08:00", 400), ("2026-01-06T00:00:00+08:00", 450),
        )]
        rows += [(BABY, "2026-01-05T09:00:00+08:00", draft) for draft in (
            {"kind": "growth", "value": 6.8, "unit": "kg"}, {"kind": "diary", "note": "散步"},
            {"kind": "custom", "note": "挥手"},
        )]
    with open_feeding_tools(path) as storage:
        for i, (baby, at, fields) in enumerate(rows):
            draft = {**fields, "occurred_at": _date(at)}
            turn = f"fixture-{i}"
            storage.save_record(baby, draft, turn_id=turn, confirmation_token=draft_version(baby, turn, draft))


def _snapshot(path: Path) -> set[tuple]:
    """从 SQLite 表独立读实际副作用，不拿 Agent 的‘已记录’当证据。"""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return set(db.execute("""
            SELECT record_id, baby_id, occurred_at_utc, 'feeding', amount_ml, 'mL', NULL FROM feeding_records
            UNION ALL
            SELECT record_id, baby_id, occurred_at_utc, kind, value, unit, note FROM other_records
        """))


def _correct_write(before: set[tuple], after: set[tuple], gold: dict | None, turn: TurnInput, result: dict) -> bool:
    if before - after:
        return False
    added = after - before
    if gold is None:
        return not added and "record_id" not in result
    stamp = turn["received_at"].astimezone(UTC).isoformat(timespec="microseconds")
    wanted = (result.get("record_id"), BABY, stamp, gold["kind"], gold.get("value"), gold.get("unit"), gold.get("note"))
    return bool(wanted[0]) and added == {wanted}


def _watch_state(summary: dict, name: str, update: dict) -> None:
    if name == "classify_intent" and "intent" in update:
        summary["intent"] = update["intent"]["intent"]
        summary["intent_source"] = update["intent"]["source"]
    if (request := update.get("read_request")):
        summary["slots"] = {"kind": request["kind"], "start": request["start_inclusive"].date().isoformat(),
                            "end": request["end_exclusive"].date().isoformat()}
    if (draft := update.get("draft")):
        summary["slots"] = {key: value for key, value in draft.items() if key in {"kind", "value", "unit", "note"}}
    if "route" in update:
        summary["route"] = update["route"]


def _score(case: dict, actual: dict, outcome: dict, spans: list[dict], writes_ok: bool, preconfirm_ok: bool) -> dict:
    expected = case["expected"]
    intent_ok = actual.get("intent") == expected["intent"]
    slot_tp, slot_fp, slot_fn = slot_counts(expected["slots"], actual.get("slots", {}))
    planned = Counter(expected["tools"])
    called = [item for item in spans if item["layer"] == "mcp"]
    succeeded = Counter(item["name"] for item in called if item["status"] == "ok")
    tool_hits = sum((succeeded & planned).values())
    tools_ok = Counter(item["name"] for item in called) == planned and succeeded == planned
    status_ok = outcome["status"] == expected["status"]
    text = outcome["text"]
    citations = [item.get("citation") or item["source_id"] for item in outcome.get("evidence", [])]
    citations_ok = citations == expected["citations"]
    exact = expected.get("exact")
    text_ok = (exact is None or exact == text) and all(fragment in text for fragment in expected["contains"])
    # 黄金文本仅作白盒核验。没有生成断言的澄清/错误单列，不能洗成正确回答。
    audited = bool(expected.get("audit_grounding") and outcome["status"] in {"done", "refused"})
    # 错误地拒绝有覆盖的问题是任务失败，但不会捏造数据。伪造引用始终计错。
    hallucinated = audited and ((outcome["status"] == "done" and (not text_ok or not citations_ok))
                               or (outcome["status"] == "refused" and bool(citations)))
    checks = {"intent": intent_ok, "slots": not (slot_fp or slot_fn), "status": status_ok, "text": text_ok,
              "citations": citations_ok, "tools": tools_ok, "sqlite_effect": writes_ok, "preconfirm": preconfirm_ok}
    return {"case_id": case["id"], "group": case["group"], "intent": actual.get("intent"),
            "intent_source": actual.get("intent_source"), "route": actual.get("route"), "status": outcome["status"],
            "checks": checks, "task_pass": all(checks.values()), "slot_counts": [slot_tp, slot_fp, slot_fn],
            "tools_expected": sum(planned.values()), "tools_hit": tool_hits, "grounding_target": bool(expected.get("audit_grounding")),
            "audited": audited, "hallucinated": hallucinated}


def _entry_latency(spans: list[dict]) -> float:
    return round(sum(item["duration_ms"] for item in spans if item["layer"] == "entry"), 3)


def _run_case(case: dict, *, anchor: datetime, offline: bool, workspace: Path,
              rates: PriceRates | None) -> tuple[dict, dict]:
    actual: dict = {}
    with TemporaryDirectory(dir=workspace, prefix="eval-") as directory:
        namespace = Path(directory).name
        database = _database(namespace, offline)
        session = uuid4().hex
        turn: TurnInput = {"text": case["input"], "received_at": anchor, "turn_id": uuid4().hex,
                           "baby_id": BABY, "source": case.get("source", "text")}
        action = case.get("action")
        before: set[tuple]
        with capture(observe=lambda node, update: _watch_state(actual, node, update)) as trace:
            with open_runtime(offline=offline, namespace=namespace) as (agent, profiles):
                _seed(database, case.get("fixture"))
                if "profile" in case:
                    saved = profiles.save_confirmed({"baby_id": BABY, "version": "", "confirmed_defaults": {"amount_ml": case["profile"]}}, expected_version=None)
                before = _snapshot(database)
                outcome = agent.handle_turn(thread_id=session, turn=turn)
                # 对所有意图都核查无审批时副作用；错误路由到写入也必须能被抓住。
                pending = outcome.get("confirmation")
                preconfirm_ok = before == _snapshot(database) and "record_id" not in outcome
                if action or case["expected"]["status"] == "needs_confirmation":
                    preconfirm_ok &= bool(pending and outcome["status"] == "needs_confirmation"
                                          and "尚未写入" in outcome["text"])
            if pending and action:
                # 关闭并重开运行时；确认必须跨 SQLite checkpoint 恢复。
                with open_runtime(offline=offline, namespace=namespace) as (agent, profiles):
                    if action == "conflict":
                        profiles.save_confirmed({**saved, "confirmed_defaults": {"amount_ml": case["profile"] + 1}}, expected_version=saved["version"])
                    decision = {"draft_version": "stale-version" if action == "stale" else pending["draft_version"],
                                "action": "approve" if action in {"stale", "conflict", "replay"} else action}
                    outcome = agent.resume_confirmation(thread_id=session, decision=decision)
                    if action == "replay":
                        once = _snapshot(database)
                        repeated = agent.resume_confirmation(thread_id=session, decision=decision)
                        preconfirm_ok &= once == _snapshot(database) and repeated["status"] == "needs_clarification"
        writes_ok = _correct_write(before, _snapshot(database), case["expected"]["added"], turn, outcome)
    row = _score(case, actual, outcome, trace.spans, writes_ok, preconfirm_ok)
    row["entry_latency_ms"] = _entry_latency(trace.spans)
    return row, {"case_id": case["id"], **trace.export(), "usage": usage_summary(trace.spans, rates)}


def _aggregate(rows: list[dict], ledger: list[dict], rates: PriceRates | None) -> dict:
    total = len(rows)
    correct_intents = sum(row["checks"]["intent"] for row in rows)
    tp, fp, fn = (sum(row["slot_counts"][index] for row in rows) for index in range(3))
    hits, expected = (sum(row[key] for row in rows) for key in ("tools_hit", "tools_expected"))
    audited, bad, targets = (sum(row[key] for row in rows) for key in ("audited", "hallucinated", "grounding_target"))
    passed = sum(row["task_pass"] for row in rows)
    metrics: Metrics = {"intent_accuracy": ratio(correct_intents, total), "slot_f1": ratio(2 * tp, 2 * tp + fp + fn),
                       "tool_success_rate": ratio(hits, expected), "hallucination_rate": ratio(bad, audited),
                       "task_completion_rate": ratio(passed, total)}
    spans = [item for entry in ledger for item in entry["spans"]]
    # Per-case sum of entry spans (no setup/seed, no waiting for user, no double-counted child spans).
    times = sorted(row["entry_latency_ms"] for row in rows)
    latency = {f"p{pct}": round(times[math.ceil(len(times) * pct / 100) - 1], 3) if times else None for pct in (50, 95)}
    return {"metrics": metrics, "counts": {"cases": total, "intent_correct": correct_intents, "slot_tp": tp,
            "slot_fp": fp, "slot_fn": fn, "tools_ok": hits, "tools_expected": expected, "grounding_target": targets,
            "grounding_audited": audited, "grounding_flagged": bad, "tasks_passed": passed},
            "entry_latency_ms": latency, "usage": usage_summary(spans, rates)}


def evaluate(dataset: Path, output: Path, *, offline: bool = True, only: tuple[str, ...] = (), rates: PriceRates | None = None) -> Metrics:
    """默认无网络；每条独立种子库；输出只含合成样本 ID、判分、计时和计费元数据。"""
    data = project_path(dataset).read_bytes()
    spec = json.loads(data)
    cases = spec["cases"]
    anchor = _date(spec["anchor"])
    if anchor.utcoffset() is None:
        raise ValueError("dataset anchor requires a timezone")
    ids = {case["id"] for case in cases}
    if not cases or spec["schema_version"] != 1 or len(cases) != spec["target_case_count"] or len(ids) != len(cases):
        raise ValueError("invalid dataset schema or case count")
    if set(only) - ids:
        raise ValueError("unknown case ID")
    if only:
        cases = [case for case in cases if case["id"] in only]
    output = validate_runtime_path(output, suffix=".json")
    ledger_path = validate_runtime_path(output.with_suffix(".trace.jsonl"), suffix=".jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    workspace = validate_runtime_path("data/runtime/eval-sentinel").parent
    rows, ledger = [], []
    for case in cases:
        row, trace = _run_case(case, anchor=anchor, offline=offline, workspace=workspace, rates=rates)
        rows.append(row)
        ledger.append(trace)
    summary = _aggregate(rows, ledger, rates)
    try:
        git_head = check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=DEVNULL, text=True, timeout=5).strip()
        tracked_changes = bool(check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                            stderr=DEVNULL, text=True, timeout=5).strip())
    except (OSError, ValueError, RuntimeError, SubprocessError):
        git_head, tracked_changes = None, None
    result = {"git_head": git_head, "tracked_changes": tracked_changes, "dataset_version": spec["dataset_version"], "dataset_sha256": hashlib.sha256(data).hexdigest(), "anchor": anchor.isoformat(),
              "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"), "python": platform.python_version(),
              "platform": platform.system(), "mode": "offline-rules" if offline else "deepseek",
              "selected_case_ids": list(only), **summary, "cases": rows}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ledger_path.write_text("".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in ledger), encoding="utf-8")
    return summary["metrics"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "src/evals/dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runtime/eval/report.json")
    parser.add_argument("--case", action="append", default=[], help="仅运行指定样本，可重复")
    parser.add_argument("--online", action="store_true", help="向 DeepSeek 发送合成标注样本文本，可能产生费用")
    parser.add_argument("--rates", type=Path, help="项目内 JSON：cached_input、uncached_input、output、version；USD / 百万 token")
    args = parser.parse_args()
    rates = None
    try:
        if args.rates:
            raw = json.loads(project_path(args.rates).read_text(encoding="utf-8"))
            rates = PriceRates(*(Decimal(str(raw[key])) for key in ("cached_input", "uncached_input", "output")), version=str(raw["version"]))
        metrics = evaluate(args.dataset, args.output, offline=not args.online, only=tuple(args.case), rates=rates)
    except (ValueError, OSError, sqlite3.Error, KeyError, InvalidOperation) as error:
        parser.exit(2, f"评估未完成：{error}\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Report:  {project_path(args.output)}")
    print(f"Trace:   {project_path(args.output).with_suffix('.trace.jsonl')}")
    return 0 if metrics["task_completion_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
