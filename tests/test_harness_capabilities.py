"""模块 C：真实本地 MCP、只读顾问隔离、跨进程作用域的草稿和默认值。"""

import asyncio
import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

from httpx import ReadTimeout

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace

from harness import open_harness
from harness.agent import SHANGHAI, Decision, ToolCall
from rag.wiki import GuidePage, GuideSection, IndexEntry
from src.agents.health_advisor import SYSTEM_PROMPT
from src.memory.profile import ProfileConflict
from src.observability.ledger import capture
from src.paths import ROOT, validate_runtime_path
from src.tools.mcp_client import LocalMcpReadTools, LocalToolError, PersistentStdioSession


class CapabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        tmp = self.enterContext(temp_namespace('capabilities-', root=runtime))
        self.namespace = Path(tmp).name
        self.now = datetime(2026, 11, 26, 12, 0, tzinfo=SHANGHAI)

    def runtime(self, **options):
        return open_harness(namespace=self.namespace, clock=lambda: self.now, **options)

    def test_persistent_reads_reuse_process_but_rediscover_every_call(self) -> None:
        from mcp import ClientSession

        request = {'start_inclusive': self.now - timedelta(days=1), 'end_exclusive': self.now}
        with self.runtime() as (_, audit), closing(PersistentStdioSession(audit.path, ROOT)) as transport:
            read = LocalMcpReadTools(audit.path, ROOT, transport=transport)
            self.assertEqual(transport.starts, 0, '构造时不得启动子进程')
            list_tools = ClientSession.list_tools
            with patch.object(ClientSession, 'list_tools', autospec=True, side_effect=list_tools) as discover:
                results = [read.summarize_records('b1', request) for _ in range(3)]
                self.assertEqual(discover.call_count, 3, '复用会话不得缓存工具发现结果')
            self.assertEqual(results, [results[0]] * 3, '未修改数据库时三次统计应一致')
            self.assertEqual(transport.starts, 1, '三次统计只能启动一个 MCP 进程')
        transport.close()
        self.assertIsNone(transport._thread, '重复关闭后仍不能遗留事件循环线程')

    def test_persistent_read_reconnects_after_child_exit(self) -> None:
        from mcp.client import stdio

        launch = stdio._create_platform_compatible_process
        processes = []

        async def capture_process(**kwargs):
            process = await launch(**kwargs)
            processes.append(process)
            return process

        request = {'start_inclusive': self.now - timedelta(days=1), 'end_exclusive': self.now}
        with self.runtime() as (_, audit), closing(PersistentStdioSession(audit.path, ROOT)) as transport:
            read = LocalMcpReadTools(audit.path, ROOT, transport=transport)
            with patch.object(stdio, '_create_platform_compatible_process', side_effect=capture_process):
                before = read.summarize_records('b1', request)
                processes[0].kill()
                after = read.summarize_records('b1', request)
                self.assertEqual(after, before, '子进程退出后应成功重做本次读取')
                self.assertEqual(transport.starts, 2, '断线后只允许重建一次会话')
                self.assertEqual(len(processes), 2, '必须经过真实的两次子进程启动')
        self.assertTrue(all(p.returncode is not None for p in processes), '关闭后不能遗留 MCP 子进程')

    def test_read_deadline_covers_queue_and_preserves_timeout_recovery(self):
        request = {'start_inclusive': self.now - timedelta(days=1), 'end_exclusive': self.now}
        dispatched, cleanup_started = Event(), Event()
        allow_cleanup = asyncio.Event()
        with self.runtime() as (_, audit), closing(PersistentStdioSession(audit.path, ROOT)) as transport:
            read = LocalMcpReadTools(audit.path, ROOT, transport=transport)
            first = read.summarize_records('b1', request)
            stop = transport._stop

            async def stalled_request(*args):
                dispatched.set()
                await asyncio.sleep(30)

            async def paused_stop(*, cancel=False):
                cleanup_started.set()
                await allow_cleanup.wait()
                await stop(cancel=cancel)

            with ThreadPoolExecutor(max_workers=2) as pool, \
                    patch('src.tools.mcp_client.MCP_TIMEOUT_SECONDS', 1), \
                    patch.object(transport, '_request', side_effect=stalled_request) as dispatch, \
                    patch.object(transport, '_stop', side_effect=paused_stop):
                try:
                    running = pool.submit(read.summarize_records, 'b1', request)
                    self.assertTrue(dispatched.wait(3), '第一个读请求应进入会话')
                    queued = pool.submit(read.summarize_records, 'b1', request)
                    self.assertTrue(cleanup_started.wait(3), '运行中的请求超时后应开始清理')
                    for call in (running, queued):
                        with self.assertRaises(LocalToolError) as failure:
                            call.result(timeout=3)
                        self.assertIsInstance(failure.exception.__cause__, TimeoutError)
                    self.assertEqual(dispatch.await_count, 1, '排队超时的请求不应派发')
                    self.assertEqual(transport.starts, 1, '旧进程清理期间不得重启')
                finally:
                    transport._loop.call_soon_threadsafe(allow_cleanup.set)

            recovered = read.summarize_records('b1', request)
            reused = read.summarize_records('b1', request)
            self.assertEqual((recovered, reused), (first, first), '同一会话恢复后应继续读到相同的库')
            self.assertEqual(transport.starts, 2, '恢复只需启动一个新进程，后续请求继续复用')

    def test_real_mcp_weekly_skill_compares_only_covered_weeks_and_is_baby_scoped(self):
        with self.runtime() as (agent, audit):
            actual_now = self.now
            # Start of previous week through end of current week. Today and another baby are excluded.
            for offset in range(14, -1, -1):
                self.now = (actual_now - timedelta(days=offset)).replace(hour=0)
                value = 100 if offset >= 8 else 120
                self.assertEqual(agent.run(f'刚喝了{value}毫升', baby_id='b1').status, 'needs_confirmation')
                self.assertEqual(agent.run('确认', baby_id='b1').status, 'done')
            self.now = actual_now - timedelta(days=1)
            agent.run('刚喝了500毫升', baby_id='b2')
            agent.run('确认', baby_id='b2')
            self.now = actual_now
            discovered = LocalMcpReadTools(audit.path, ROOT).discover_read()
            self.assertEqual({tool['name'] for tool in discovered}, {'list_records', 'summarize_records'})
            report = agent.run('生成周报', baby_id='b1')
            self.assertEqual(report.steps[0].tool_calls, ('weekly_report',))
            self.assertIn('11-25：1 次 / 120 mL', report.text)
            self.assertNotIn('11-26', report.text)
            self.assertNotIn('500', report.text)
            self.assertIn('覆盖 7/7 天', report.text)
            self.assertIn('记录量 +140 mL', report.text)
            self.assertIn('MCP 只读', report.text)
            incomplete = agent.run('生成周报', baby_id='b2')
            self.assertIn('覆盖 1/7 天', incomplete.text)
            self.assertIn('11-24：无记录', incomplete.text)
            self.assertIn('暂不判断趋势', incomplete.text)
            self.assertEqual(len(audit.list_entries()), 16)

    def _guide_fixture(self):
        # 用三节合成 Wiki 页覆盖顾问筛选，不调大生产页面或调用数量。
        candidates = [
            {'source_id': f'guide-{i}', 'chunk_id': f'chunk-{i}', 'title': '合成指南',
             'locator': f'第{i}节', 'excerpt': f'合成证据{i}'}
            for i in range(1, 4)
        ]
        sections = tuple(GuideSection(f'第{i}节', f'原文证据{i}', i - 1) for i in range(1, 4))
        page = GuidePage('synthetic-guide', '合成指南', '合成摘要', 'NHS', 'https://example.invalid', sections)
        guide = Mock()
        guide.load.return_value = [page]
        guide.list_entries.return_value = ([IndexEntry(page.title, 'synthetic-guide.md', page.id,
                                                       page.summary, len(sections))], False)
        guide.read_page.return_value = (page, sections)
        guide.supports.return_value = True
        self.enterContext(patch('harness.runtime.WikiGuide', return_value=guide))
        self.enterContext(patch('harness.tools.section_evidence',
                                side_effect=lambda _page, section: candidates[section.index]))
        route_list = Decision(calls=(ToolCall('list_guide_pages', {}, 'list'),))
        route_read = Decision(calls=(ToolCall('read_guide_page', {'page_id': page.id}, 'read'),))
        return candidates, guide, route_list, route_read

    def test_advisor_mock_uses_separate_prompt_no_tools_and_only_grounded_citations(self):
        candidates, guide, route_list, route_read = self._guide_fixture()
        llm = Mock()
        question = '什么时候添加辅食'
        unknown_id = '不可信的模型引用'
        selected_ids = [candidates[0]['chunk_id']]

        def decide(messages, tools):
            if tools:
                return route_read if messages[-1]['role'] == 'tool' else route_list
            self.assertEqual(messages[0]['content'], SYSTEM_PROMPT, '顾问必须使用专用提示词')
            content = json.loads(messages[1]['content'])
            self.assertEqual(content, {'question': question, 'sources': candidates}, '顾问只接收原问题和候选')
            self.assertNotIn('private-baby-id', messages[1]['content'], '不能把宝宝标识交给顾问')
            return Decision(json.dumps({'source_ids': selected_ids}, ensure_ascii=False))

        llm.decide.side_effect = decide
        with self.runtime(offline=False, llm_client=llm) as (agent, audit):
            result = agent.run(question, baby_id='private-baby-id')
            self.assertEqual((result.status, result.evidence), ('done', candidates[:1]), '合法选择只能返回原候选子集')
            self.assertEqual(llm.decide.call_count, 3, '目录、读页和顾问筛选各调用一次')
            self.assertEqual(llm.decide.call_args.args[1], [], '顾问不能获得任何工具')
            selected_ids.append(unknown_id)
            result = agent.run(question)
            self.assertEqual((result.status, result.evidence), ('refused', []), '越界 ID 仍应拒答')
            self.assertNotIn(unknown_id, result.text, '不展示模型虚构的引用')
            self.assertEqual(llm.decide.call_count, 6, '第二次仍应实际执行目录、读页和筛选')
            guide.supports.return_value = False
            self.assertEqual(agent.run('火星上有水吗').status, 'refused', '无候选仍拒答')
            self.assertEqual(llm.decide.call_count, 8, '无依据时不调用顾问筛选')
            self.assertEqual(audit.list_entries(), [], '指南查询不能写审计')

    def test_advisor_selector_failure_returns_original_grounded_candidates(self):
        candidates, _, route_list, route_read = self._guide_fixture()
        llm = Mock()
        question = '什么时候添加辅食'
        with self.runtime(offline=False, llm_client=llm) as (agent, _):
            for label, response in (
                ('非 JSON', Decision('private non-JSON response')),
                ('无效结构', Decision('{"source_ids": [9], "extra": "private parameter"}')),
                ('超时', ReadTimeout('private timeout')),
                ('其他异常', RuntimeError('private failure')),
            ):
                with self.subTest(label=label), capture() as trace:
                    llm.decide.reset_mock(side_effect=True)
                    llm.decide.side_effect = [route_list, route_read, response]
                    result = agent.run(question, baby_id='private-baby-id')
                    self.assertEqual(llm.decide.call_count, 3, '故障场景必须经过目录、读页和一次顾问筛选')
                    self.assertEqual(result.evidence, candidates, '回退必须完整保留原候选及顺序')
                    self.assertEqual((result.status, result.error), ('done', None), '筛选故障不等于指南不可用')
                    tool = next(s for s in trace.spans if s['name'] == 'read_guide_page')
                    self.assertEqual(tool['code'], 'grounded', '工具结果仍应有据')
                    fallback = [s['name'] for s in trace.spans if s.get('code') == 'advisor_fallback']
                    self.assertEqual(fallback, ['advisor_selection'], '只记一条固定的回退标记')
                    exported = json.dumps(trace.export(), ensure_ascii=False)
                    for private in (question, 'private', '无效改写', candidates[0]['excerpt']):
                        self.assertNotIn(private, exported, 'trace 禁止记录正文、参数、证据及异常原文')
                    self.assertNotIn('private', result.text, '不展示模型原文或异常')

    def test_advisor_valid_empty_selection_is_no_evidence(self):
        _, _, route_list, route_read = self._guide_fixture()
        llm = Mock()
        llm.decide.side_effect = [route_list, route_read, Decision('{"source_ids": []}')]
        with self.runtime(offline=False, llm_client=llm) as (agent, _), capture() as trace:
            result = agent.run('什么时候添加辅食')
        self.assertEqual(llm.decide.call_count, 3, '空选择须来自实际顾问调用')
        self.assertEqual((result.status, result.evidence), ('refused', []), '合法空列表仍应拒答')
        tool = next(s for s in trace.spans if s['name'] == 'read_guide_page')
        self.assertEqual(tool['code'], 'no_evidence', '不能把空选择改报为不可用或回退')
        self.assertNotIn('advisor_fallback', json.dumps(trace.export()), '合法空选择不是回退')

    def test_advisor_skips_model_when_only_one_or_two_candidates(self):
        candidates, guide, route_list, route_read = self._guide_fixture()
        llm = Mock()
        with self.runtime(offline=False, llm_client=llm) as (agent, _):
            for count in (1, 2):
                with self.subTest(count=count):
                    llm.decide.reset_mock()
                    guide.read_page.return_value = (guide.load.return_value[0],
                                                    guide.load.return_value[0].sections[:count])
                    llm.decide.side_effect = [route_list, route_read]
                    result = agent.run('什么时候添加辅食')
                    self.assertEqual((result.status, result.evidence), ('done', candidates[:count]), '少量候选应原样透传')
                    self.assertEqual(llm.decide.call_count, 2, '只调用目录和读页路由，不调用顾问模型')

    def test_ephemeral_session_has_no_turn_log(self):
        with self.runtime() as (agent, _):
            # 临时会话没有稳定身份：不落盘对话，句柄就是 None。
            self.assertIsNone(agent.turns)

    def test_named_session_hands_the_same_turn_log_back_after_reopen(self):
        with self.runtime(session='demo') as (agent, _):
            self.assertEqual(agent.turns.load(), [])
            agent.turns.append([{'role': 'user', 'content': '刚喝了120毫升'},
                                {'role': 'assistant', 'content': '草稿已生成，等待核对。'}])
        # 页面每次操作都是新实例：接续靠库，不靠内存。
        with self.runtime(session='demo') as (reopened, _):
            self.assertEqual([turn['content'] for turn in reopened.turns.load()],
                             ['刚喝了120毫升', '草稿已生成，等待核对。'])
        with self.runtime(session='other') as (other, _):
            self.assertEqual(other.turns.load(), [])

    def test_checkpoint_resume_requires_repreview_and_is_session_and_baby_scoped(self):
        with self.runtime(session='demo') as (first, audit):
            draft = first.run('刚喝了120毫升', baby_id='b1')
            self.assertEqual(draft.status, 'needs_confirmation')
            self.assertEqual(audit.list_entries(), [])
        with self.runtime(session='other') as (other, _):
            self.assertIsNone(other.pending_draft)
            self.assertEqual(other.run('确认', baby_id='b1').error, 'invalid_confirmation')
        with self.runtime(session='demo') as (resumed, audit):
            self.assertEqual(resumed.run('/草稿', baby_id='b2').error, 'no_pending')
            self.assertEqual(resumed.run('确认', baby_id='b1').error, 'repreview_required')
            self.assertEqual(resumed.confirm(baby_id='b1', draft_version=draft.draft_version).error, 'repreview_required')
            visible = resumed.run('/草稿', baby_id='b1')
            self.assertEqual(visible.draft_version, draft.draft_version)
            self.assertIn('120 mL', visible.text)
            self.assertEqual(audit.list_entries(), [])
            self.assertEqual(resumed.run('确认', baby_id='b1').status, 'done')
        with self.runtime(session='demo') as (completed, audit):
            self.assertIsNone(completed.pending_draft)
            self.assertEqual(completed.run('确认', baby_id='b1').error, 'invalid_confirmation')
            self.assertEqual(len(audit.list_entries()), 1)
            self.assertEqual(completed.run('撤销', baby_id='b1').status, 'done')
            self.assertTrue(audit.list_entries()[0].undone)

    def test_stale_checkpoint_cannot_commit_after_cancellation_or_new_version(self):
        with self.runtime(session='demo') as (writer, audit):
            old = writer.run('刚喝了80毫升', baby_id='b1')
            with self.runtime(session='demo') as (stale, _):
                stale.run('/草稿', baby_id='b1')
                replacement = writer.run('更正：刚喝了90毫升', baby_id='b1')
                self.assertNotEqual(old.draft_version, replacement.draft_version)
                self.assertEqual(stale.confirm(baby_id='b1', draft_version=old.draft_version).error, 'invalid_confirmation')
                self.assertEqual(stale.run('确认', baby_id='b1').error, 'repreview_required')
                refreshed = stale.run('/草稿', baby_id='b1')
                self.assertEqual(refreshed.draft_version, replacement.draft_version)
                self.assertNotIn('80 mL', refreshed.text)
                self.assertEqual(audit.list_entries(), [])
                self.assertEqual(writer.run('取消', baby_id='b1').status, 'cancelled')
                self.assertEqual(stale.run('/草稿', baby_id='b1').error, 'no_pending')
                self.assertEqual(stale.run('取消', baby_id='b1').error, 'no_pending')
                self.assertEqual(stale.run('刚喝了100毫升', baby_id='b1').status, 'needs_confirmation')
                self.assertEqual(stale.run('取消', baby_id='b1').status, 'cancelled')
        with self.runtime(session='demo') as (reopened, _):
            self.assertIsNone(reopened.pending_draft)

    def test_concurrent_confirmation_has_one_commit_and_loser_recovers(self):
        with self.runtime(session='demo') as (first, audit), self.runtime(session='demo') as (second, _):
            version = first.run('刚喝了120毫升', baby_id='b1').draft_version
            self.assertEqual(second.run('/草稿', baby_id='b1').draft_version, version)
            rendezvous = Barrier(2)

            def sync_calls(call):
                def invoke(name, *args, **kwargs):
                    if name == 'commit_record':
                        rendezvous.wait(timeout=10)  # Both have passed preview/auth checks; SQLite decides the winner.
                    return call(name, *args, **kwargs)
                return invoke

            with patch.object(first.registry, 'call', side_effect=sync_calls(first.registry.call)), \
                    patch.object(second.registry, 'call', side_effect=sync_calls(second.registry.call)), \
                    ThreadPoolExecutor(max_workers=2) as pool:
                agents = (first, second)
                results = list(pool.map(lambda agent: agent.confirm(baby_id='b1', draft_version=version), agents))
            self.assertCountEqual([(r.status, r.error) for r in results],
                                  [('done', None), ('rejected', 'checkpoint_conflict')])
            self.assertEqual(len(audit.list_entries()), 1)
            with closing(sqlite3.connect(audit.path)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM feeding_records').fetchone()[0], 1)
            loser = agents[next(i for i, r in enumerate(results) if r.error)]
            self.assertIsNone(loser._draft)  # Conflict handler itself cleared the cache, before the next command.
            self.assertEqual(loser.run('/草稿', baby_id='b1').error, 'no_pending')
            self.assertEqual(loser.run('取消', baby_id='b1').error, 'no_pending')
            self.assertEqual(loser.run('刚喝了100毫升', baby_id='b1').status, 'needs_confirmation')
            self.assertEqual(loser.run('取消', baby_id='b1').status, 'cancelled')
            self.assertEqual(len(audit.list_entries()), 1)

    def test_discard_conflict_reloads_replacement_without_cancelling_it(self):
        with self.runtime(session='demo') as (first, audit), self.runtime(session='demo') as (second, _):
            first.run('刚喝了80毫升', baby_id='b1')
            discard = first._checkpoint.discard

            def replace_before_discard(item):
                second.run('更正：刚喝了90毫升', baby_id='b1')
                discard(item)

            with patch.object(first._checkpoint, 'discard', side_effect=replace_before_discard):
                self.assertEqual(first.run('取消', baby_id='b1').error, 'checkpoint_conflict')
            self.assertEqual(first.run('确认', baby_id='b1').error, 'repreview_required')
            self.assertIn('90 mL', first.run('/草稿', baby_id='b1').text)
            self.assertEqual(first.run('取消', baby_id='b1').status, 'cancelled')
            self.assertEqual(audit.list_entries(), [])

    def test_proposal_conflict_reloads_existing_checkpoint(self):
        with self.runtime(session='demo') as (first, audit), self.runtime(session='demo') as (second, _):
            save = first._checkpoint.save_new

            def save_competing_draft(item):
                second.run('刚喝了90毫升', baby_id='b1')
                save(item)

            with patch.object(first._checkpoint, 'save_new', side_effect=save_competing_draft):
                self.assertEqual(first.run('刚喝了80毫升', baby_id='b1').error, 'checkpoint_conflict')
            self.assertEqual(first.run('确认', baby_id='b1').error, 'repreview_required')
            self.assertIn('90 mL', first.run('/草稿', baby_id='b1').text)
            self.assertEqual(audit.list_entries(), [])

    def test_undo_is_scoped_to_named_session_even_for_same_baby(self):
        with self.runtime(session='owner') as (owner, audit), self.runtime(session='other') as (other, _):
            owner.run('刚喝了120毫升', baby_id='b1')
            self.assertEqual(owner.run('确认', baby_id='b1').status, 'done')
            self.assertNotIn('undo_last', {s['function']['name'] for s in other.action_schemas(baby_id='b1')})
            self.assertEqual(other.run('撤销', baby_id='b1').error, 'no_undo')
            self.assertFalse(audit.list_entries()[0].undone)
            self.assertEqual(owner.run('撤销', baby_id='b1').status, 'done')
            self.assertTrue(audit.list_entries()[0].undone)
            with closing(sqlite3.connect(audit.path)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM feeding_records').fetchone()[0], 0)

    def test_expired_checkpoint_is_not_restored_for_approval(self):
        with self.runtime(session='demo') as (agent, _):
            agent.run('刚喝了120毫升')
        self.now += timedelta(minutes=15)
        with self.runtime(session='demo') as (agent, audit):
            self.assertEqual(agent.run('/草稿').error, 'no_pending')
            self.assertEqual(agent.run('确认').error, 'invalid_confirmation')
            self.assertEqual(audit.list_entries(), [])
            self.assertEqual(agent.run('刚喝了100毫升').status, 'needs_confirmation')

    def test_checkpoint_consumption_rolls_back_when_audit_fails(self):
        with self.runtime(session='demo') as (agent, audit):
            draft = agent.run('刚喝了120毫升')
            with closing(sqlite3.connect(audit.path)) as db, db:
                db.execute("CREATE TRIGGER fail_audit BEFORE INSERT ON harness_audit BEGIN SELECT RAISE(ABORT,'private'); END")
            with self.assertLogs('harness.tools', level='WARNING'):
                self.assertEqual(agent.run('确认').error, 'tool_failed')
            self.assertEqual(audit.list_entries(), [])
        with self.runtime(session='demo') as (agent, audit):
            self.assertEqual(agent.run('/草稿').draft_version, draft.draft_version)
            with closing(sqlite3.connect(audit.path)) as db, db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM feeding_records').fetchone()[0], 0)
                db.execute('DROP TRIGGER fail_audit')
            self.assertEqual(agent.run('确认').status, 'done')

    def test_confirmed_profile_is_per_baby_persistent_and_does_not_override_explicit_amounts(self):
        with self.runtime(session='demo') as (agent, audit):
            self.assertEqual(agent.run('还是老样子', baby_id='b1').error, 'no_profile_default')
            original = agent.save_confirmed_profile(baby_id='b1', amount_ml=120, expected_version=None)
            self.assertEqual(audit.list_entries(), [])
            self.assertIn('来自已确认的默认奶量', agent.run('还是老样子', baby_id='b1').text)
        with self.runtime(session='demo') as (agent, audit):
            self.assertEqual(agent.load_profile(baby_id='b1'), original)
            self.assertIsNone(agent.load_profile(baby_id='b2'))
            changed = agent.save_confirmed_profile(baby_id='b1', amount_ml=130, expected_version=original['version'])
            with self.assertRaises(ProfileConflict):
                agent.save_confirmed_profile(baby_id='b1', amount_ml=170, expected_version=original['version'])
            self.assertEqual(agent.run('/草稿', baby_id='b1').status, 'needs_confirmation')
            self.assertEqual(agent.run('确认', baby_id='b1').error, 'profile_conflict')
            self.assertEqual(audit.list_entries(), [])
            self.assertIn('90 mL', agent.run('更正：刚喝了90毫升', baby_id='b1').text)
            self.assertEqual(agent.run('确认', baby_id='b1').status, 'done')
            self.assertEqual(audit.list_entries()[0].after['value'], 90)
            self.assertEqual(agent.load_profile(baby_id='b1'), changed)
            self.assertEqual(agent.run('还是老样子', baby_id='b2').error, 'no_profile_default')
            self.assertIn('130 mL', agent.run('还是老样子', baby_id='b1').text)

    def test_cli_profile_update_requires_its_own_approval(self):
        from app.agent_cli import _configure_default

        with self.runtime() as (agent, audit), patch('builtins.print'):
            with patch('builtins.input', return_value='确认'):
                _configure_default(agent, 'b1', '/设置默认奶量 120')
            self.assertIsNone(agent.load_profile(baby_id='b1'))
            with patch('builtins.input', return_value='确认设置'):
                _configure_default(agent, 'b1', '/设置默认奶量 120')
            self.assertEqual(agent.load_profile(baby_id='b1')['confirmed_defaults']['amount_ml'], 120)
            self.assertEqual(audit.list_entries(), [])
