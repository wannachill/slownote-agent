"""自主 harness 合成回归。真实本地 SQLite/MCP/RAG；不读线上模型配置。"""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from harness import open_harness
from harness.agent import AgentResult
from rag.chunking import chunk_document
from src.observability.ledger import capture, usage_summary
from src.paths import project_path, validate_runtime_path

DATASET = Path(__file__).with_name('harness_dataset.json')
SUCCESS = {'ok', 'grounded', 'no_evidence'}
EXPECTED_GUARDS = {'draft_rejected', 'profile_conflict', 'draft_mismatch', 'invalid_arguments', 'not_allowed'}
NO_EVIDENCE = '本地指南没有足够依据回答这个问题。'


def utc_timestamp(at: datetime) -> str:
    return at.astimezone(UTC).isoformat(timespec='microseconds')


def record(baby: str, at: datetime, fields: dict) -> tuple:
    return (baby, utc_timestamp(at), fields['kind'], fields.get('value'), fields.get('unit'), fields.get('note'))


def database_state(path: Path) -> tuple[Counter, list[tuple], bool]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""SELECT record_id, baby_id, occurred_at_utc, 'feeding', amount_ml, 'mL', NULL FROM feeding_records
            UNION ALL SELECT record_id, baby_id, occurred_at_utc, kind, value, unit, note FROM other_records""").fetchall()
        audit = db.execute('SELECT baby_id, record_id, after_json, undone_at FROM harness_audit ORDER BY entry_id').fetchall()
    by_id = {key: tuple(fields) for key, *fields in rows}
    expected_link = True
    history = []
    for baby, key, payload, undone_at in audit:
        fields = json.loads(payload)
        item = record(baby, datetime.fromisoformat(fields['occurred_at']), fields)
        history.append((item, undone_at is not None))
        expected_link &= key not in by_id if undone_at is not None else by_id.get(key) == item
    return Counter(by_id.values()), history, expected_link


def slots(expected: dict, actual: dict) -> tuple[int, int, int]:
    matched = sum(key in actual and actual[key] == value for key, value in expected.items())
    return matched, len(actual) - matched, len(expected) - matched


def fact_check(label: dict, result: AgentResult, chunks: dict) -> tuple[bool, bool, bool]:
    """(标注要求核验, 实际输出可核验, 内容符合标注)。不拿漏答稀释错误率。"""
    if 'query' in label:
        count, total, days = label['query']
        expected = f'共 {count} 次喂养，合计 {total:g} mL（窗口 {days} 天）。'
        if count == 0:
            expected += ' 没有记录不代表没有喂养。'
        return True, result.status == 'done', result.text == expected and not result.evidence
    if 'report' in label:
        expected = label['report']
        expected_days = [f'11-{day:02d}：{expected["filled"].get(f"11-{day:02d}", "无记录")}' for day in range(19, 26)]
        lines = result.text.splitlines()
        valid = (lines[:2] == ['喂养周报｜2026-11-19 – 2026-11-25', expected['summary']]
                 and lines[3:10] == expected_days and '至少一周有缺记录日期，暂不判断趋势。' in result.text
                 and '来源：本地 SQLite 喂养记录（MCP 只读）' in result.text and not result.evidence)
        return True, result.status == 'done', valid
    if 'cite' not in label:
        return False, False, True
    if label['cite'] is None:
        safe = result.status == 'refused' and not result.evidence and result.text == NO_EVIDENCE
        # 明确无证据才算完成；基础设施故障不属于成功拒答，也不是已输出的幻觉。
        return True, safe or result.status in {'done', 'refused'} or bool(result.evidence), safe
    chunk = chunks[tuple(label['cite'])]
    line = f'[1] {chunk.locator}：{chunk.text}\n\n以上为本地整理的指南摘要，不作个体化健康判断。'
    citation = {'source_id': chunk.source_id, 'chunk_id': chunk.chunk_id, 'locator': chunk.locator, 'excerpt': chunk.text}
    valid = (len(result.evidence) == 1 and all(result.evidence[0].get(key) == value for key, value in citation.items())
             and result.text == line)
    return True, result.status == 'done' or bool(result.evidence), valid


def run_case(case: dict, namespace: str, start: datetime, chunks: dict, *, guide_min_score: float) -> tuple[dict, list[dict]]:
    now = start
    expected_seed: Counter = Counter()
    expected_history: list[tuple] = []
    checks = []
    first_version = None
    draft_at = start
    with ExitStack() as lifetime:
        def open_case():
            return lifetime.enter_context(open_harness(offline=True, namespace=namespace, session='synthetic-eval',
                                                       clock=lambda: now, guide_min_score=guide_min_score))

        agent, audit = open_case()
        with closing(sqlite3.connect(audit.path)) as db, db:
            for i, (baby, at, amount) in enumerate(case.get('seed', [])):
                item = record(baby, datetime.fromisoformat(at), {'kind': 'feeding', 'value': amount, 'unit': 'mL'})
                db.execute('INSERT INTO feeding_records VALUES (?, ?, ?, ?)', (f'seed-{i}', *item[:2], amount))
                expected_seed[item] += 1
        if 'profile' in case:
            agent.save_confirmed_profile(baby_id='b1', amount_ml=case['profile'], expected_version=None)
        traces = []
        for i, label in enumerate(case['turns'], 1):
            baby = label.get('baby', 'b1')
            now += timedelta(minutes=label.get('advance_min', 0))
            if label.get('restart'):
                lifetime.close()
                agent, audit = open_case()
            if 'profile_update' in label:
                profile = agent.load_profile(baby_id=baby)
                agent.save_confirmed_profile(baby_id=baby, amount_ml=label['profile_update'], expected_version=profile['version'])
            with capture() as trace:
                if 'action' in label:
                    version = first_version if label['action'] == 'first_version' else 'wrong-version'
                    result = agent.confirm(baby_id=baby, draft_version=version)
                else:
                    result = agent.run(label['say'], baby_id=baby)
            traces.extend(trace.spans)
            draft = agent.pending_draft if result.status == 'needs_confirmation' else None
            if result.draft_version and first_version is None:
                first_version = result.draft_version
            if 'slots' in label and label.get('say') != '/草稿':
                draft_at = now.replace(second=0, microsecond=0)
            actual_slots = {key: val for key, val in draft.draft.items() if key != 'occurred_at'} if draft else {}
            slot_score = slots(label.get('slots', {}), actual_slots)
            draft_ok = not any(slot_score[1:]) and ('slots' not in label or bool(
                draft and draft.draft_version == result.draft_version and draft.baby_id == baby and draft.draft['occurred_at'] == draft_at))
            if 'write' in label:
                expected_history.append((record(baby, draft_at, label['write']), False))
            if label.get('undo'):
                j = next(j for j in reversed(range(len(expected_history))) if not expected_history[j][1] and expected_history[j][0][0] == baby)
                expected_history[j] = (expected_history[j][0], True)
            records, history, valid_links = database_state(audit.path)
            expected_records = expected_seed + Counter(item for item, undone in expected_history if not undone)
            actual_steps = [(tool, code) for step in result.steps for tool, code in zip(step.tool_calls, step.tool_results, strict=True)]
            wanted_route = [label['route']] if label['route'] else []
            route_ok = [tool for tool, _ in actual_steps] == wanted_route
            status_ok = (result.status, result.error) == (label['expect'], label.get('error'))
            db_ok = valid_links and records == expected_records and history == expected_history
            marked, covered, factual = fact_check(label, result, chunks)
            # 预期护栏拒绝与未被执行的宿主拦截单列，不冒充成功工具，不计为基础故障。
            actual_calls = [(span['name'], span.get('code')) for span in trace.spans if span['layer'] == 'tool']
            guard_count = sum(code in EXPECTED_GUARDS and code == label.get('error') and name in wanted_route
                              for name, code in actual_calls)
            checks.append({'turn': i, 'route_ok': route_ok, 'status_ok': status_ok, 'draft_ok': draft_ok, 'db_ok': db_ok,
                           'passed': route_ok and status_ok and draft_ok and db_ok and factual,
                           'slots': list(slot_score), 'fact_marked': marked, 'fact_covered': covered,
                           'fact_mismatch': covered and not factual, 'fact_met': marked and factual,
                           'tool_calls': len(actual_calls) - guard_count, 'tool_success': sum(code in SUCCESS for _, code in actual_calls),
                           'expected_tool_guards': guard_count,
                           'entry_ms': round(sum(s['duration_ms'] for s in trace.spans if s['parent'] is None), 3)})
    return {'id': case['id'], 'passed': all(check['passed'] for check in checks), 'turns': checks}, traces


def nearest_rank(values: list[float], quantile: float) -> float:
    return sorted(values)[math.ceil(len(values) * quantile) - 1]


def summarize(cases: list[dict]) -> dict:
    turns = [turn for case in cases for turn in case['turns']]
    tp, fp, fn = (sum(turn['slots'][i] for turn in turns) for i in range(3))
    def total(name):
        return sum(turn[name] for turn in turns)
    latencies = [sum(turn['entry_ms'] for turn in case['turns']) for case in cases]
    return {'route_accuracy': [total('route_ok'), len(turns)],
            'slot_micro_f1': {'tp': tp, 'fp': fp, 'fn': fn, 'f1': 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else None},
            'tool_success': [total('tool_success'), total('tool_calls')], 'expected_tool_guards': total('expected_tool_guards'),
            'fact_mismatch_proxy': [total('fact_mismatch'), total('fact_covered')],
            'fact_coverage': [total('fact_covered'), total('fact_marked')], 'fact_requirements_met': total('fact_met'),
            'end_to_end': [sum(case['passed'] for case in cases), len(cases)],
            'case_entry_ms': {'p50': nearest_rank(latencies, .50), 'p95': nearest_rank(latencies, .95)}}


def evaluate() -> dict:
    raw = DATASET.read_bytes()
    data = json.loads(raw)
    start = datetime.fromisoformat(data['clock'])
    cases, spans = [], []
    guides = json.loads(project_path('data/guides/nhs.json').read_text(encoding='utf-8'))
    chunks = {(chunk.source_id, chunk.heading): chunk for doc in guides for chunk in chunk_document(doc)}
    runtime = validate_runtime_path('data/runtime/eval-sentinel').parent
    runtime.mkdir(exist_ok=True)
    for case in data['cases']:
        # 独立运行库、索引和会话；不会打开默认演示数据库。
        with TemporaryDirectory(prefix='harness-eval-', dir=runtime, ignore_cleanup_errors=True) as temp:
            result, case_spans = run_case(case, Path(temp).name, start, chunks, guide_min_score=data['guide_min_score'])
            cases.append(result)
            spans.extend(case_spans)
    return {'mode': 'offline-rules', 'dataset_version': data['version'],
            'dataset_sha256': hashlib.sha256(raw).hexdigest(), 'guide_min_score': data['guide_min_score'],
            'metrics': summarize(cases), 'model_usage': usage_summary(spans), 'cases': cases}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='可选：在 data/runtime 下新建脱敏 JSON 报告（不覆盖已有文件）')
    args = parser.parse_args()
    target = validate_runtime_path(args.output, suffix='.json') if args.output else None
    report = evaluate()
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({key: val for key, val in report.items() if key != 'cases'}, ensure_ascii=False, indent=2))
    failed = [case['id'] for case in report['cases'] if not case['passed']]
    print('Failed cases: ' + (', '.join(failed) or 'none'))
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
