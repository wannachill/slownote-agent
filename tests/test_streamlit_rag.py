"""浏览器入口走 harness 主循环：三态标签、审批写入、上下文接线。

旧 Graph 的两条契约（单一检索路径、引用失败不算「无据」）留在这里做对照，
它们仍测 `src.runtime`，与页面已无耦合。
"""

import io
import json
import math
import multiprocessing
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from streamlit import cache_resource
from streamlit.testing.v1 import AppTest

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace

import harness
from rag.invoke import KnowledgeInvoker
from src.models.deepseek import ModelResponseError, OfflineTurnModel
from src.paths import ROOT, validate_runtime_path
from src.runtime import open_runtime


_FIRST_QUESTION = '什么时候添加辅食？'
_FIRST_EXCERPT = '本条合成指南只用于验证何时添加辅食的引用链路。'
_FIRST_URL = 'https://example.invalid/first-guide'


def _first_guide_turn(entry, root, index_dir, arrivals, constructor_guard) -> None:
    import chromadb

    from app.agent_cli import main
    from rag.store import RAGStore

    check = unittest.TestCase()
    open_client = RAGStore._get_client
    persistent_client = chromadb.PersistentClient

    def first_open(store):
        if store._client is None:
            check.assertEqual(store.chroma_dir, index_dir)
            arrivals.wait(timeout=50)  # 两个入口都到达真实首次打开，再一起放行。
        return open_client(store)

    def guarded_constructor(*args, **kwargs):
        # 放大迁移竞争窗口。去掉生产锁后，即使偶然没撞到 Chroma DDL，重叠构造也会失败。
        check.assertTrue(constructor_guard.acquire(False), '同路径的 PersistentClient 构造发生重叠')
        try:
            time.sleep(0.5)
            return persistent_client(*args, **kwargs)
        finally:
            constructor_guard.release()

    with patch('src.paths.ROOT', root), patch.object(RAGStore, '_get_client', first_open), \
            patch.object(chromadb, 'PersistentClient', guarded_constructor), \
            patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '0.68'}):
        if entry == 'cli':
            stdout = io.StringIO()
            with patch.object(sys, 'argv', ['app.agent_cli', '--offline']), \
                    patch('builtins.input', side_effect=[_FIRST_QUESTION, '/退出']), redirect_stdout(stdout):
                main()
            output = stdout.getvalue()
            check.assertIn(f'agent > [1] 合成指南 · {_FIRST_QUESTION}：{_FIRST_EXCERPT}', output)
            check.assertIn('工具: retrieve_guide', output)
        else:
            app = AppTest.from_file(ROOT / 'app/streamlit_app.py', default_timeout=70).run()
            check.assertFalse(app.exception)
            app.text_area[0].input(_FIRST_QUESTION)
            next(button for button in app.button if button.label == '提交').click().run()
            check.assertFalse(app.exception)
            result = app.session_state[f"result-local-{app.query_params['session']}"]
            check.assertEqual(result.status, 'done', result.text)
            evidence, = result.evidence
            check.assertEqual(evidence['source_id'], 'synthetic-first-guide')
            check.assertEqual(evidence['locator'], f'合成指南 · {_FIRST_QUESTION}')
            check.assertEqual(evidence['excerpt'], _FIRST_EXCERPT)
            check.assertEqual(app.get('link_button')[0].url, _FIRST_URL)


def _load_completed_index(corpus, index_dir) -> None:
    from rag.embedding import embed_chunks

    with KnowledgeInvoker(corpus_dir=corpus, chroma_dir=index_dir) as invoker:
        chunk, = invoker.chunks
        # 只读回，不调用 index()。load 会校验 ready、版本、ID 和维度。
        vector, = invoker.store.load([chunk], invoker.backend)
        expected, = embed_chunks([chunk], invoker.backend)
        check = unittest.TestCase()
        check.assertEqual(chunk.source_id, 'synthetic-first-guide')
        check.assertLess(math.dist(vector, expected), 1e-6)


class SharedChromaInitializationTests(unittest.TestCase):
    def run_processes(self, *processes) -> None:
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=90)
                self.assertEqual(process.exitcode, 0, f'{process.name} 失败或超时')
        finally:
            for process in processes:
                if process.pid is not None and process.is_alive():
                    process.kill()
                    process.join(timeout=10)
                process.close()

    def empty_guide_index(self) -> tuple[Path, Path]:
        namespace = self.enterContext(temp_namespace('slownote-first-chroma-', root=tempfile.gettempdir()))
        root = namespace.path.resolve()
        corpus = root / 'data/guides'
        index_dir = root / 'data/runtime/chroma-harness-offline'
        corpus.mkdir(parents=True)
        index_dir.mkdir(parents=True)
        (corpus / 'first-guide.json').write_text(json.dumps({
            'id': 'synthetic-first-guide', 'title': '合成指南', 'url': _FIRST_URL,
            'sections': [{'heading': _FIRST_QUESTION, 'summary': _FIRST_EXCERPT, 'queries': [_FIRST_QUESTION]}],
        }, ensure_ascii=False), encoding='utf-8')
        self.assertEqual(list(index_dir.iterdir()), [])
        return root, index_dir

    @unittest.skipUnless(os.name == 'nt', 'Windows 的文件锁有等待上限')
    def test_cli_retries_after_chroma_lock_timeout_and_reuses_successful_index(self) -> None:
        import msvcrt

        from app.agent_cli import main

        root, index_dir = self.empty_guide_index()
        # 用独立文件句柄持有真实字节锁，直到 CLI 首轮耗尽 Windows 等待。
        owner = self.enterContext((index_dir / '.init.lock').open('a+b'))
        owner.seek(0)
        msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
        stdout = io.StringIO()
        inputs = iter((_FIRST_QUESTION, _FIRST_QUESTION, _FIRST_QUESTION, '/退出'))

        def read_input(_prompt):
            text = next(inputs)
            if not owner.closed and 'trace > ' in stdout.getvalue():
                self.assertFalse((index_dir / 'chroma.sqlite3').exists())
                owner.close()
            return text

        with patch('src.paths.ROOT', root), \
                patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '0.68'}), \
                patch.object(KnowledgeInvoker, 'index', autospec=True, side_effect=KnowledgeInvoker.index) as index, \
                patch.object(sys, 'argv', ['app.agent_cli', '--offline', '--trace']), \
                patch('builtins.input', side_effect=read_input), redirect_stdout(stdout):
            main()

        lines = stdout.getvalue().splitlines()
        traces = [json.loads(line.removeprefix('trace > ')) for line in lines if line.startswith('trace > ')]
        codes = [[span.get('code') for span in trace['spans'] if span['name'] == 'retrieve_guide'] for trace in traces]
        self.assertEqual(codes, [['guides_unavailable'], ['grounded'], ['grounded']])
        replies = [line for line in lines if line.startswith('agent > ')]
        citation = f'agent > [1] 合成指南 · {_FIRST_QUESTION}：{_FIRST_EXCERPT}'
        self.assertEqual(replies, ['agent > 本地指南暂不可用。', citation, citation])
        self.assertEqual(index.call_count, 2, '仅首次超时和释放锁后的重试可以初始化')

    def test_cli_and_streamlit_share_first_open_and_index_is_readable_in_a_third_process(self) -> None:
        root, index_dir = self.empty_guide_index()
        corpus = root / 'data/guides'
        spawn = multiprocessing.get_context('spawn')
        arrivals, constructor_guard = spawn.Barrier(2), spawn.Lock()
        self.run_processes(*(spawn.Process(target=_first_guide_turn, name=entry,
                                           args=(entry, root, index_dir, arrivals, constructor_guard))
                             for entry in ('cli', 'streamlit')))
        self.run_processes(spawn.Process(target=_load_completed_index, name='independent-readback',
                                         args=(corpus, index_dir)))


class StreamlitHarnessTests(unittest.TestCase):
    def setUp(self):
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        isolated = self.enterContext(temp_namespace('web-harness-', root=runtime))
        self.root = Path(isolated)
        self.addCleanup(cache_resource.clear)  # 先关闭页面缓存的 MCP 子进程，再清理隔离库。
        self.enterContext(patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '0.68'}))
        real = harness.open_harness

        def isolated_harness(**options):
            self.assertTrue(options['offline'])
            return real(namespace=self.root.name, **options)

        self.enterContext(patch('harness.open_harness', side_effect=isolated_harness))

    def app(self):
        app = AppTest.from_file(ROOT / 'app/streamlit_app.py', default_timeout=60)
        app.query_params['session'] = uuid4().hex
        app.run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def button(app, label):
        return next(button for button in app.button if button.label == label)

    def submit(self, app, text):
        app.text_area[0].input(text)
        self.button(app, '提交').click().run()
        self.assertFalse(app.exception)

    def result(self, app):
        return app.session_state[f"result-local-{app.query_params['session']}"]

    def history_key(self, app):
        return f"history-local-{app.query_params['session']}"

    @staticmethod
    def captions(app):
        return [caption.value for caption in app.caption]

    def row_counts(self):
        db = self.root / 'harness-offline-records.sqlite3'
        with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
            return tuple(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                         for table in ('feeding_records', 'other_records'))

    def test_page_cache_release_closes_read_child(self):
        from mcp.client import stdio

        launch = stdio._create_platform_compatible_process
        children = []

        async def capture_child(**kwargs):
            child = await launch(**kwargs)
            children.append(child)
            return child

        with patch.object(stdio, '_create_platform_compatible_process', side_effect=capture_child):
            app = self.app()
            self.submit(app, '今天喝了多少奶')
            self.assertEqual(self.result(app).status, 'done')
            self.submit(app, '今天喝了多少奶')
            self.assertEqual(self.result(app).status, 'done')
        self.assertEqual(len(children), 1, '同库页面重跑应复用读子进程')
        self.assertIsNone(children[0].returncode, '清缓存前读进程应保持运行')
        cache_resource.clear()
        self.assertIsNotNone(children[0].returncode, '清缓存应回收读子进程')

    def test_guide_states_map_to_distinct_labels(self):
        app = self.app()
        self.submit(app, '什么时候添加辅食？')
        result = self.result(app)
        self.assertEqual((result.status, len(result.evidence)), ('done', 1))
        evidence, = result.evidence
        self.assertEqual(evidence['citation'], 'nhs-first-foods-1')
        self.assertIn(evidence['excerpt'], result.text)
        self.assertIn('有指南出处', self.captions(app))
        self.assertEqual(app.get('link_button')[0].url, evidence['url'])

        self.submit(app, '火星上有水吗？')
        result = self.result(app)
        self.assertEqual(result.status, 'refused')
        self.assertEqual(result.evidence, [])
        self.assertIn('缺少指南依据', self.captions(app))
        self.assertFalse(app.get('link_button'))

        with patch('rag.invoke.hybrid_search', side_effect=RuntimeError('private retrieval payload')):
            self.submit(app, '什么时候添加辅食？')
        result = self.result(app)
        self.assertEqual(result.error, 'guides_unavailable')
        self.assertIn('指南暂不可用', self.captions(app))
        self.assertNotIn('private retrieval payload', result.text)
        self.assertFalse(app.get('link_button'))

    def test_draft_waits_for_explicit_confirmation_and_discard_writes_nothing(self):
        app = self.app()
        self.submit(app, '刚喝了120毫升')
        self.assertEqual(self.result(app).status, 'needs_confirmation')
        self.assertIn('待确认 · 尚未写入', self.captions(app))
        self.assertEqual(self.row_counts(), (0, 0))

        self.button(app, '放弃草稿').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.result(app).status, 'cancelled')
        self.assertEqual(self.row_counts(), (0, 0))
        # 放弃后输入框重新出现，可以继续提交。
        self.submit(app, '刚喝了90毫升')
        self.assertEqual(self.result(app).status, 'needs_confirmation')

    def test_confirmation_writes_once_and_the_next_turn_keeps_the_fact(self):
        app = self.app()
        self.submit(app, '刚喝了120毫升')
        self.button(app, '确认写入').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.result(app).status, 'done')
        self.assertEqual(self.row_counts(), (1, 0))

        # 第二轮是独立请求：能查到说明历史真的带上了，不是同一次会话里的内存残留。
        self.submit(app, '今天喝了多少奶？')
        self.assertIn('120 mL', self.result(app).text)
        self.assertEqual(len(app.session_state[self.history_key(app)]), 4)

    def test_long_history_is_compressed_and_the_summary_is_persisted(self):
        app = self.app()
        history = []
        for day in range(1, 121):
            history.append({'role': 'user', 'content': f'第{day}天喂了{day % 7 * 20 + 100}ml奶粉，上午睡了2小时。'})
            history.append({'role': 'assistant', 'content': f'已记下第{day}天：奶粉{day % 7 * 20 + 100}ml。'})
        app.session_state[self.history_key(app)] = history

        self.submit(app, '今天喝了多少奶？')
        self.assertEqual(self.result(app).status, 'done')
        db = self.root / 'harness-offline-context.sqlite3'
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute('SELECT covered, tokens FROM context_summary').fetchall()
        (covered, tokens), = rows
        # 120 轮超出 4096 预算，摘要必须覆盖掉大部分轮次并落盘。
        self.assertGreater(covered, 100)
        self.assertGreater(tokens, 0)

    def test_refresh_resumes_the_conversation_from_the_dialog_log(self):
        first = self.app()
        self.submit(first, '刚喝了120毫升')
        self.button(first, '确认写入').click().run()
        self.assertFalse(first.exception)
        session = first.query_params['session']

        # 刷新＝同一个 session 参数 + 全新的浏览器会话（session_state 清零）。
        fresh = AppTest.from_file(ROOT / 'app/streamlit_app.py', default_timeout=60)
        fresh.query_params['session'] = session
        fresh.run()
        self.assertFalse(fresh.exception)
        self.assertIn('已接续此前 1 轮对话。', self.captions(fresh))

        # 第二轮仍记得第一轮的上下文：历史是从库里补回来的，不是内存残留。
        self.submit(fresh, '今天喝了多少奶？')
        self.assertIn('120 mL', self.result(fresh).text)
        self.assertEqual(len(fresh.session_state[self.history_key(fresh)]), 4)

    def test_control_commands_do_not_enter_the_dialog_log(self):
        app = self.app()
        self.submit(app, '刚喝了120毫升')
        self.button(app, '确认写入').click().run()
        with closing(sqlite3.connect(self.root / 'harness-offline-dialog.sqlite3')) as conn:
            rows = conn.execute('SELECT role, content FROM dialog_turn ORDER BY seq').fetchall()
        # 「确认写入」由页面直接调审批入口，不进历史；否则它会占掉最近 4 轮的原文额度。
        self.assertEqual([role for role, _ in rows], ['user', 'assistant'])
        self.assertEqual(rows[0][1], '刚喝了120毫升')

    def test_index_failure_is_sanitized_and_does_not_block_record_confirmation(self):
        with patch('harness.runtime.KnowledgeInvoker', wraps=KnowledgeInvoker) as create_invoker, \
                patch.object(KnowledgeInvoker, 'index', side_effect=OSError('private index payload')) as index:
            app = self.app()
            create_invoker.assert_not_called()
            with self.assertLogs('harness.runtime', level='WARNING') as logs:
                self.submit(app, '什么时候添加辅食？')
            self.assertEqual(logs.output, ['WARNING:harness.runtime:harness.guide_index_failed'])
            self.assertEqual(self.result(app).error, 'guides_unavailable')
            self.submit(app, '刚喝了120毫升')
            self.assertEqual(self.row_counts(), (0, 0))
            self.button(app, '确认写入').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(self.row_counts(), (1, 0))
            self.submit(app, '今天喝了多少奶？')
            self.assertIn('120 mL', self.result(app).text)
            # 指南轮报错后，记录、确认、查询以及页面刷新都不初始化索引。
            create_invoker.assert_called_once()
            index.assert_called_once_with()


class LegacyGraphTests(unittest.TestCase):
    """旧 Graph 保留为对照；它和页面共用同一套检索，但不共用会话状态。"""

    def setUp(self):
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        isolated = self.enterContext(temp_namespace('legacy-graph-', root=runtime))
        self.root = Path(isolated)
        self.enterContext(patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '0.68'}))

    def test_invalid_rag_threshold_is_not_treated_as_missing_evidence(self):
        for invalid in ('', 'nan', '-0.1', '1.1'):
            with self.subTest(invalid=invalid), patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': invalid}):
                with self.assertRaisesRegex(ValueError, 'SLOWNOTE_RAG_LEXICAL_THRESHOLD'):
                    with open_runtime(offline=True, namespace=self.root.name):
                        self.fail('invalid config should fail before entering runtime')
        self.assertFalse((self.root / 'offline-records.sqlite3').exists())

    def test_default_runtime_uses_the_single_retrieval_path(self):
        with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
            result = agent.handle_turn(thread_id='unified', turn={
                'baby_id': 'demo', 'turn_id': 'qa', 'source': 'text',
                'text': '什么时候添加辅食？', 'received_at': datetime.now(UTC),
            })
        self.assertEqual(result['status'], 'done')
        self.assertEqual(result.get('guide_status'), 'grounded')
        self.assertIn('chunk_id', result['evidence'][0])
        self.assertTrue((self.root / 'chroma').is_dir())

    def test_legacy_graph_routes_both_short_topics_to_grounded_evidence(self):
        with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
            for text, source in (('辅食', 'nhs-first-foods'), ('奶瓶', 'nhs-bottle')):
                with self.subTest(text=text):
                    result = agent.handle_turn(thread_id='short-guide', turn={
                        'baby_id': 'demo', 'turn_id': uuid4().hex, 'source': 'text',
                        'text': text, 'received_at': datetime.now(UTC),
                    })
                    self.assertEqual((result['status'], result.get('guide_status')), ('done', 'grounded'))
                    self.assertEqual(result['evidence'][0]['source_id'], source)
                    self.assertTrue(result['evidence'][0]['locator'])
            rejected = agent.handle_turn(thread_id='short-guide', turn={
                'baby_id': 'demo', 'turn_id': uuid4().hex, 'source': 'text',
                'text': '宝宝', 'received_at': datetime.now(UTC),
            })
            self.assertEqual(rejected['status'], 'needs_clarification')
            self.assertNotIn('evidence', rejected)

    def test_legacy_graph_citation_failure_falls_back_but_empty_selection_refuses(self):
        select = Mock(side_effect=[ModelResponseError('private provider response'), {'source_ids': []}])
        candidates = [
            {'source_id': f'guide-{i}', 'chunk_id': f'chunk-{i}', 'title': '合成指南',
             'locator': f'第{i}节', 'excerpt': f'合成证据{i}'}
            for i in range(1, 4)
        ]
        outcome = Mock(status='grounded', evidence=Mock(return_value=candidates))
        with patch('src.runtime._build_model', return_value=(OfflineTurnModel(), select)), \
                patch.object(KnowledgeInvoker, 'invoke', return_value=outcome):
            with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
                turn = {'baby_id': 'demo', 'turn_id': 'qa', 'source': 'text',
                        'text': '什么时候添加辅食？', 'received_at': datetime.now(UTC)}
                fallback = agent.handle_turn(thread_id='legacy-failed', turn=turn)
                rejected = agent.handle_turn(thread_id='legacy-reject', turn=turn)
        self.assertEqual(select.call_count, 2, '旧 Graph 必须实际执行两次筛选')
        self.assertEqual((fallback['status'], fallback['guide_status'], fallback['evidence']),
                         ('done', 'grounded', candidates), '筛选异常只回退到原有证据')
        self.assertNotIn('private provider response', fallback['text'], '不展示故障原文')
        self.assertEqual((rejected['status'], rejected['guide_status']),
                         ('refused', 'no_evidence'), '正常空选择仍然拒答')
        self.assertNotIn('evidence', rejected, '拒答不能附上被排除的候选')


if __name__ == '__main__':
    unittest.main()
