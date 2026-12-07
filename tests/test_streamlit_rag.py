"""浏览器入口走 harness 主循环：三态标签、审批写入、上下文接线。

旧 Graph 的两条契约（单一检索路径、引用失败不算「无据」）留在这里做对照，
它们仍测 `src.runtime`，与页面已无耦合。
"""

import sqlite3
import unittest
from contextlib import closing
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
from rag.wiki import WikiResult
from src.models.deepseek import ModelResponseError, OfflineTurnModel
from src.paths import ROOT, validate_runtime_path
from src.runtime import open_runtime


class StreamlitHarnessTests(unittest.TestCase):
    def setUp(self):
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        isolated = self.enterContext(temp_namespace('web-harness-', root=runtime))
        self.root = Path(isolated)
        self.addCleanup(cache_resource.clear)  # 先关闭页面缓存的 MCP 子进程，再清理隔离库。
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

        with patch('harness.runtime.WikiGuide.load', side_effect=RuntimeError('private retrieval payload')):
            unavailable = self.app()
            with self.assertLogs('harness.runtime', level='WARNING') as logs:
                self.submit(unavailable, '什么时候添加辅食？')
        self.assertEqual(logs.output, ['WARNING:harness.runtime:harness.guide_index_failed'])
        result = self.result(unavailable)
        self.assertEqual(result.error, 'guides_unavailable')
        self.assertIn('指南暂不可用', self.captions(unavailable))
        self.assertNotIn('private retrieval payload', result.text)
        self.assertFalse(unavailable.get('link_button'))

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
        with patch('rag.wiki.load_pages', side_effect=OSError('private index payload')) as load_pages:
            app = self.app()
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
            # 指南轮报错后，记录、确认与查询不再次加载指南。
            load_pages.assert_called_once()


class LegacyGraphTests(unittest.TestCase):
    """旧 Graph 保留为对照；指南数据与 harness 共用本地 Wiki 页面。"""

    def setUp(self):
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        isolated = self.enterContext(temp_namespace('legacy-graph-', root=runtime))
        self.root = Path(isolated)

    def test_default_runtime_uses_the_single_retrieval_path(self):
        with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
            result = agent.handle_turn(thread_id='unified', turn={
                'baby_id': 'demo', 'turn_id': 'qa', 'source': 'text',
                'text': '什么时候添加辅食？', 'received_at': datetime.now(UTC),
            })
        self.assertEqual(result['status'], 'done')
        self.assertEqual(result.get('guide_status'), 'grounded')
        self.assertIn('chunk_id', result['evidence'][0])
        self.assertFalse((self.root / 'chroma').exists(), 'Wiki 入口不再创建向量索引目录')

    def test_legacy_graph_routes_both_short_topics_to_grounded_evidence(self):
        with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
            for text, source in (('辅食', 'nhs-first-foods'), ('奶瓶', 'nhs-bottle'),
                                 ('喝剩的奶还能再喂吗', 'nhs-bottle')):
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
        outcome = WikiResult('grounded', tuple(candidates))
        with patch('src.runtime._build_model', return_value=(OfflineTurnModel(), select)), \
                patch('rag.wiki.WikiGuide.search', return_value=outcome):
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

    def test_legacy_graph_leftover_milk_question_retains_citation_and_original_text(self):
        with open_runtime(offline=True, namespace=self.root.name) as (agent, _):
            result = agent.handle_turn(thread_id='leftover-guide', turn={
                'baby_id': 'demo', 'turn_id': uuid4().hex, 'source': 'text',
                'text': '喝剩的奶还能留到下次吗？', 'received_at': datetime.now(UTC),
            })
        self.assertEqual((result['status'], result.get('guide_status')), ('done', 'grounded'),
                         'SN-35 必须通过真实 Graph 路径返回有据答案')
        self.assertEqual([item['citation'] for item in result['evidence']], ['nhs-bottle-1'],
                         '引用必须仍是原始剩奶处理节')
        self.assertEqual(result['text'],
                         'NHS 建议在本次奶瓶喂养结束后倒掉瓶中剩下的配方奶或母乳，并按次准备。 [1]\n\n'
                         '仅为一般指南信息，不作个体化健康判断。', '原有回答契约不变')


if __name__ == '__main__':
    unittest.main()
