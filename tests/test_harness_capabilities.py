"""模块 C：真实本地 MCP、只读顾问隔离、跨进程作用域的草稿和默认值。"""

import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace

from harness import open_harness
from harness.agent import SHANGHAI, Decision, ToolCall
from src.agents.health_advisor import SYSTEM_PROMPT
from src.memory.profile import ProfileConflict
from src.paths import ROOT, validate_runtime_path
from src.tools.mcp_client import LocalMcpReadTools


class CapabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        tmp = self.enterContext(temp_namespace('capabilities-', root=runtime))
        self.namespace = Path(tmp).name
        self.now = datetime(2026, 11, 26, 12, 0, tzinfo=SHANGHAI)

    def runtime(self, **options):
        return open_harness(namespace=self.namespace, clock=lambda: self.now, **options)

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

    def test_advisor_mock_uses_separate_prompt_no_tools_and_only_grounded_citations(self):
        llm = Mock()
        injected = '不可信的模型正文'
        route = Decision(calls=(ToolCall('retrieve_guide', {'question': '无效改写'}, 'g'),))

        def decide(messages, tools):
            if tools:
                return route
            self.assertEqual(messages[0]['content'], SYSTEM_PROMPT)
            content = json.loads(messages[1]['content'])
            self.assertEqual(set(content), {'question', 'sources'})
            self.assertEqual(content['question'], '什么时候添加辅食')
            self.assertNotIn('private-baby-id', messages[1]['content'])
            picked = [content['sources'][0]['chunk_id']]
            if reject_selection:
                picked.append(injected)
            return Decision(json.dumps({'source_ids': picked}, ensure_ascii=False))

        llm.decide.side_effect = decide
        reject_selection = False
        with self.runtime(offline=False, llm_client=llm) as (agent, audit):
            result = agent.run('什么时候添加辅食', baby_id='private-baby-id')
            self.assertEqual(result.status, 'done')
            self.assertIn('六个月', result.text)
            self.assertEqual(len(result.evidence), 1)
            self.assertEqual(llm.decide.call_count, 2)
            reject_selection = True
            self.assertEqual(agent.run('什么时候添加辅食').status, 'refused')
            self.assertEqual(llm.decide.call_count, 4)
            self.assertEqual(agent.run('火星上有水吗').status, 'refused')
            self.assertEqual(llm.decide.call_count, 5)  # 无证据，不调用顾问。
            self.assertEqual(audit.list_entries(), [])
            llm.decide.side_effect = [route, RuntimeError('private failure')]
            with self.assertLogs('harness.runtime', level='WARNING') as logs:
                unavailable = agent.run('什么时候添加辅食')
            self.assertEqual(unavailable.error, 'guide_advisor_unavailable')
            self.assertNotIn('private failure', str(logs.output))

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
