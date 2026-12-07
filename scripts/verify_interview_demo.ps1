# Offline preflight; always uses a fresh runtime directory and a local source copy.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error '[setup] Missing project Python: .venv\Scripts\python.exe' -ErrorAction Continue
    exit 1
}
$previousEncoding = $OutputEncoding
try {
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4
from zoneinfo import ZoneInfo


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


stage = 'setup'
try:
    root = Path(sys.argv[1]).resolve()
    runtime = root / 'data' / 'runtime'
    check(runtime.resolve() == runtime, 'Runtime path must not be redirected')
    token = uuid4().hex[:12]
    run = runtime / f'demo-{token}'
    run.mkdir(parents=True, exist_ok=False)
    work = run / 'workspace'
    folders = ('app', 'context', 'harness', 'rag', 'src', 'tests', 'scripts', 'data/guides', 'data/mock')
    for folder in folders:
        shutil.copytree(root / folder, work / folder, ignore=lambda _, names: [
            n for n in names if n.startswith('.') or n == '__pycache__' or n.endswith(('.pyc', '.pyo'))])
    # 指纹基于真实执行的源码、测试和语料副本，以及本次脚本；不包含运行输出或密钥。
    fingerprint = hashlib.sha256()
    for path in sorted(path for folder in folders for path in (work / folder).rglob('*') if path.is_file()):
        fingerprint.update(path.relative_to(work).as_posix().encode() + b'\0')
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    fingerprint.update(hashlib.sha256((root / 'scripts/verify_interview_demo.ps1').read_bytes()).digest())
    scratch = run / 'temp'
    scratch.mkdir()
    # Also loaded by Python MCP children. MockTransport and MCP stdio need no sockets.
    (work / 'sitecustomize.py').write_text('''import sys

def block_network(event, args):
    # Windows asyncio uses a loopback socket pair internally, not an external service.
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] in {"127.0.0.1", "::1"}:
        return
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.getnameinfo"}:
        raise RuntimeError("Network blocked during offline demo verification")

sys.addaudithook(block_network)
''', encoding='utf-8')
    env = {key: val for key, val in os.environ.items() if key.upper() not in {
        'SLOWNOTE_RAG_LEXICAL_THRESHOLD', 'DEEPSEEK_API_KEY', 'TYPESAFE_API_KEY', 'OPENAI_API_KEY', 'PYTHONHOME',
        'LANGSMITH_API_KEY', 'LANGCHAIN_API_KEY', 'LANGSMITH_TRACING_V2', 'LANGCHAIN_TRACING'}}
    env.update(PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               ANONYMIZED_TELEMETRY='False', LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch))
    py = [sys.executable, '-B', '-X', 'utf8']
    options = dict(cwd=work, env=env, encoding='utf-8', stderr=subprocess.STDOUT)
    print(f'[setup] evidence: data/runtime/{run.name}/cli-checks.json', flush=True)
    print(f'[setup] snapshot SHA-256: {fingerprint.hexdigest()}', flush=True)

    def run_module(log, *args):
        result = subprocess.run(py + ['-m', *args], stdout=subprocess.PIPE, timeout=600, **options)
        with (run / log).open('x', encoding='utf-8') as stream:
            stream.write(result.stdout)
        check(result.returncode == 0, f'Exit {result.returncode}; see data/runtime/{run.name}/{log}')
        return result.stdout

    stage = 'unittest'
    tests = run_module('unittest.log', 'unittest', 'discover', '-s', 'tests', '-v')
    summary = re.search(r'^Ran \d+ tests in .+$', tests, re.M)
    check(summary and re.search(r'^OK$', tests, re.M), 'Missing unittest success summary')
    print(f'[unittest] {summary.group(0)}; OK', flush=True)

    stage = 'harness eval'
    evaluation = run_module('harness-eval.log', 'src.evals.harness_run', '--output', 'data/runtime/harness-eval.json')
    report = json.loads((work / 'data/runtime/harness-eval.json').read_text(encoding='utf-8'))
    check(report['metrics']['end_to_end'] == [40, 40] and report['model_usage']['requests'] == 0 and
          'Failed cases: none' in evaluation, 'Expected offline 40/40 and no failed cases')
    print('[harness eval] 40/40; Failed cases: none; model requests: 0', flush=True)

    stage = 'CLI startup'
    namespace, session, baby = f'demo-cli-{token}', f'demo-session-{token}', f'demo-baby-{token}'
    db_path = work / 'data' / 'runtime' / namespace / 'harness-offline-records.sqlite3'
    check(not db_path.exists(), 'CLI must start with a fresh database')
    counts_sql = '''SELECT
      (SELECT COUNT(*) FROM feeding_records) + (SELECT COUNT(*) FROM other_records),
      (SELECT COUNT(*) FROM harness_audit), (SELECT COUNT(*) FROM harness_pending),
      (SELECT COUNT(*) FROM harness_audit WHERE undone_at IS NOT NULL)'''

    def read_db(sql, params=()):
        with closing(sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)) as db:
            return db.execute(sql, params).fetchone()

    def snapshot(expected):
        counts = read_db(counts_sql)
        check(counts == expected, f'Unexpected SQLite counts: {counts}; expected {expected}')
        return counts

    def draft_header():
        return read_db('SELECT baby_id, version FROM harness_pending WHERE session_id=?', ('named:' + session,))

    cli = py + ['-m', 'app.agent_cli', '--offline', '--trace', '--namespace', namespace, '--session', session, '--baby', baby]
    with subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **options) as child:
        blocks = Queue()

        def read_cli():
            block = ''
            try:
                for char in iter(lambda: child.stdout.read(1), ''):
                    block += char
                    if block.endswith('你 > '):
                        blocks.put(block[:-4])
                        block = ''
            finally:
                blocks.put(None)

        Thread(target=read_cli, daemon=True).start()

        def next_block():
            try:
                block = blocks.get(timeout=90)
            except Empty:
                raise RuntimeError('Timed out waiting for CLI prompt') from None
            check(block is not None, 'CLI exited before its next prompt')
            return block

        try:
            check('离线规则替身' in next_block(), 'CLI offline banner missing')
            rows = [{'step': 'initial', 'counts': snapshot((0, 0, 0, 0))}]
            print('[CLI initial] 0/0/0/0', flush=True)
            cases = (
                ('proposal', '刚喝了120毫升', 'propose_record', 'ok', '草稿：', (0, 0, 1, 0)),
                ('preview', '/草稿', 'harness_turn', 'needs_confirmation', '尚未写入', (0, 0, 1, 0)),
                ('confirm', '确认', 'commit_record', 'ok', '写入审计', (1, 1, 0, 0)),
                ('query', '今天喝了多少奶', 'query_records', 'ok', '共 1 次喂养，合计 120 mL', (1, 1, 0, 0)),
                ('undo', '撤销', 'undo_last', 'ok', '已撤销本会话', (0, 1, 0, 1)),
                ('grounded', '什么时候添加辅食', 'read_guide_page', 'grounded', 'When to start introducing solid foods', (0, 1, 0, 1)),
                ('no_evidence', '火星上有水吗', 'harness_turn', 'refused', '没有足够依据', (0, 1, 0, 1)),
            )
            for label, utterance, event, code, keyword, expected in cases:
                stage = f'CLI {label}'
                child.stdin.write(utterance + '\n')
                child.stdin.flush()
                block = next_block()
                trace_line, = [line.removeprefix('trace > ') for line in block.splitlines() if line.startswith('trace > ')]
                trace = json.loads(trace_line)
                reply, = [line for line in block.splitlines() if line.startswith('agent > ')]
                check(keyword in reply, 'Expected CLI reply marker absent')
                check(utterance not in trace_line and baby not in trace_line and '120 mL' not in trace_line,
                      'Business payload appeared in trace')
                check(trace['usage']['requests'] == 0, 'Unexpected model request')
                if label == 'grounded':
                    check(re.search(r'^agent > \[1\] NHS .*：\S', reply), 'Missing citation locator or excerpt')
                    check(any(s['name'] == 'list_guide_pages' and s.get('code') == 'ok'
                              for s in trace['spans']), 'Grounded answer must first list the Wiki directory')
                elif label == 'no_evidence':
                    check('[1]' not in reply, 'Refusal unexpectedly includes a citation')
                    check(any(s['name'] == 'list_guide_pages' for s in trace['spans']),
                          'Refusal must follow the Wiki directory check')
                span, = [s for s in trace['spans'] if s['name'] == event and s.get('code') == code]
                counts = snapshot(expected)
                if label == 'proposal':
                    header = draft_header()
                    check(header and header[0] == baby and re.fullmatch('[0-9a-f]{64}', header[1]),
                          'Missing persisted draft version or wrong baby scope')
                elif label == 'preview':
                    check(draft_header() == header, 'Preview changed the pending draft or its baby scope')
                marker = '次喂养，合计' if label == 'query' else keyword
                rows.append({'step': label, 'counts': counts, 'cli_excerpt': reply[reply.index(marker):][:len(marker)],
                             'trace_excerpt': {k: span[k] for k in ('name', 'status', 'code')}})
                print(f'[CLI {label}] {event}/{code}; {"/".join(map(str, counts))}', flush=True)
            stage = 'CLI exit'
            child.stdin.write('/退出\n')
            child.stdin.flush()
            check(child.wait(timeout=15) == 0, 'CLI did not quit cleanly')
        finally:
            if child.poll() is None:
                child.kill()

    stage = 'evidence export'
    with (run / 'cli-checks.json').open('x', encoding='utf-8') as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    print(f'[evidence] generated: {datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")}', flush=True)
    print('[PASS] Offline interview preflight complete.', flush=True)
except Exception as error:
    print(f'[FAIL] {stage}: {error}', file=sys.stderr)
    sys.exit(1)
'@ | & $python -B -I -X utf8 - $repo
    $exitCode = $LASTEXITCODE
} finally {
    $OutputEncoding = $previousEncoding
}
exit $exitCode
