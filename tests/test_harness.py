"""验证 SQLite 副作用、可信确认、工具契约和指南证据边界。"""

import json
import os
import sqlite3
import unittest
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

try:
    from .support import temp_namespace
except ImportError:              # `unittest discover -s tests` 时顶层就是 tests 目录
    from support import temp_namespace

from harness import ToolResult, open_harness
from harness.agent import AutonomousAgent, Decision, OpenAIClient, ToolCall
from harness.tools import ToolContext, ToolRegistry, ToolSpec, object_schema
from rag import InvocationResult
from src.observability.ledger import capture
from src.paths import validate_runtime_path

NOW = datetime(2026, 1, 5, 16, 0, 47, 3939, tzinfo=UTC)  # 上海已是次日零点


def steps(result):
    return [name for step in result.steps for name in step.tool_calls]


def tool_names(schemas):
    return {item['function']['name'] for item in schemas}


class HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        root = validate_runtime_path('data/runtime/test-sentinel').parent
        root.mkdir(exist_ok=True)
        tmp = self.enterContext(temp_namespace('harness-test-', root=root))
        self.ns = Path(tmp).name
        self.now = NOW

    def runtime(self, *, llm=None):
        return self.enterContext(open_harness(offline=True, namespace=self.ns, llm_client=llm, clock=lambda: self.now))

    def snapshot(self, audit):
        with closing(sqlite3.connect(audit.path.as_uri() + '?mode=ro', uri=True)) as db:
            return tuple(db.execute('SELECT * FROM ' + t + ' ORDER BY 1').fetchall()
                         for t in ('feeding_records', 'other_records', 'harness_audit'))

    def test_abnormal_never_commits_or_audits_even_with_existing_draft(self):
        agent, audit = self.runtime()
        suspicious = agent.run('刚喝了1200毫升', baby_id='b1')
        self.assertIn('超出', suspicious.text)
        self.assertEqual(steps(suspicious).count('commit_record'), 0)
        self.assertIsNone(agent.pending_draft)
        self.assertEqual(self.snapshot(audit), ([], [], []))
        agent.run('刚喝了120毫升', baby_id='b1')
        suspicious = agent.run('刚喝了1200毫升，确认', baby_id='b1')
        self.assertEqual(steps(suspicious).count('commit_record'), 0)
        self.assertEqual(self.snapshot(audit), ([], [], []))
        self.assertEqual(audit.list_entries(), [])

    def test_wrong_version_wrong_baby_replay_and_expiration(self):
        agent, audit = self.runtime()
        preview = agent.run('刚喝了120毫升', baby_id='b1')
        version = preview.draft_version
        for baby, bad in (('b1', 'bad-version'), ('b1', '坏版本'), ('b2', version)):
            self.assertEqual(agent.confirm(baby_id=baby, draft_version=bad).error, 'invalid_confirmation')
        self.assertEqual(self.snapshot(audit), ([], [], []))
        self.now += timedelta(minutes=15)
        self.assertEqual(agent.confirm(baby_id='b1', draft_version=version).error, 'invalid_confirmation')
        self.assertEqual(self.snapshot(audit), ([], [], []))
        preview = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertEqual(steps(agent.confirm(baby_id='b1', draft_version=preview.draft_version)), ['commit_record'])
        once = self.snapshot(audit)
        self.assertEqual(tuple(map(len, once)), (1, 0, 1))
        self.assertEqual(agent.confirm(baby_id='b1', draft_version=preview.draft_version).error, 'invalid_confirmation')
        self.assertEqual(self.snapshot(audit), once)

    def test_model_cannot_commit_or_undo_before_or_after_proposal(self):
        llm = Mock()
        proposal = ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL'}, 'p1')
        llm.decide.return_value = Decision(calls=(proposal, ToolCall('commit_record', {'draft_version': 'x'}, 'c1')))
        agent, audit = self.runtime(llm=llm)
        self.assertNotIn('commit_record', tool_names(agent.action_schemas(baby_id='b1')))
        self.assertNotIn('undo_last', tool_names(agent.action_schemas(baby_id='b1')))
        self.assertEqual(agent.run('刚喝了120毫升', baby_id='b1').error, 'not_allowed')
        self.assertIsNone(agent.pending_draft)
        llm.decide.return_value = Decision(calls=(proposal,))
        preview = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertEqual(preview.status, 'needs_confirmation')
        self.assertEqual(llm.decide.call_count, 2)  # 成功提案即返回，不再给模型下一轮。
        llm.decide.return_value = Decision(calls=(ToolCall('commit_record', {'draft_version': preview.draft_version}, 'c2'),))
        self.assertEqual(agent.run('不用确认', baby_id='b1').error, 'not_allowed')
        context = ToolContext('b1', NOW)
        rejected = agent.registry.call('commit_record', {'draft_version': preview.draft_version}, context=context)
        self.assertEqual(rejected.code, 'not_allowed')
        self.assertEqual(self.snapshot(audit), ([], [], []))
        original = agent.registry.call

        def on_call(name, *args, **kwargs):
            if name == 'commit_record':
                self.assertIn(name, tool_names(agent.action_schemas(baby_id='b1')))
                self.assertNotIn(name, tool_names(agent.registry.schemas()))
            return original(name, *args, **kwargs)

        with patch.object(agent.registry, 'call', side_effect=on_call):
            self.assertEqual(steps(agent.run('确认', baby_id='b1')), ['commit_record'])
        self.assertNotIn('commit_record', tool_names(agent.action_schemas(baby_id='b1')))
        llm.decide.return_value = Decision(calls=(ToolCall('undo_last', {}, 'u1'),))
        self.assertEqual(agent.run('不要撤销', baby_id='b1').error, 'not_allowed')
        self.assertEqual(tuple(map(len, self.snapshot(audit))), (1, 0, 1))
        for invocation in llm.decide.call_args_list:
            self.assertTrue(tool_names(invocation.args[1]).isdisjoint({'commit_record', 'undo_last'}))

    def test_correction_invalidates_old_version_and_cancel_removes_draft(self):
        agent, audit = self.runtime()
        v1 = agent.run('刚喝了120毫升', baby_id='b1').draft_version
        v2 = agent.run('更正：刚喝了130毫升', baby_id='b1').draft_version
        self.assertTrue(v2)
        self.assertNotEqual(v1, v2)
        self.assertEqual(agent.confirm(baby_id='b1', draft_version=v1).status, 'rejected')
        self.assertEqual(self.snapshot(audit), ([], [], []))
        self.assertEqual(agent.confirm(baby_id='b1', draft_version=v2).status, 'done')
        self.assertEqual(audit.list_entries()[0].after['value'], 130)
        for command in ('取消', '更正', '撤销'):
            preview = agent.run('刚喝了140毫升', baby_id='b1')
            self.assertEqual(agent.run(command, baby_id='b1').status, 'cancelled')
            self.assertNotIn('commit_record', tool_names(agent.action_schemas(baby_id='b1')))
            self.assertEqual(agent.confirm(baby_id='b1', draft_version=preview.draft_version).status, 'rejected')
            self.assertEqual(tuple(map(len, self.snapshot(audit))), (1, 0, 1))

    def test_undo_scope_exposure_and_replay(self):
        agent, audit = self.runtime()
        self.assertEqual(agent.run('撤销', baby_id='b1').error, 'no_undo')
        self.assertNotIn('undo_last', tool_names(agent.action_schemas(baby_id='b1')))
        agent.run('刚喝了120毫升', baby_id='b1')
        agent.run('确认', baby_id='b1')
        self.assertIn('undo_last', tool_names(agent.action_schemas(baby_id='b1')))
        self.assertNotIn('undo_last', tool_names(agent.action_schemas(baby_id='b2')))
        self.assertEqual(agent.run('撤销', baby_id='b2').error, 'no_undo')
        self.assertEqual(steps(agent.run('撤销', baby_id='b1')), ['undo_last'])
        after = self.snapshot(audit)
        self.assertEqual(tuple(map(len, after)), (0, 0, 1))
        self.assertTrue(audit.list_entries()[0].undone)
        self.assertIsNotNone(audit.list_entries()[0].undone_at)
        self.assertNotIn('undo_last', tool_names(agent.action_schemas(baby_id='b1')))
        self.assertEqual(agent.run('撤销', baby_id='b1').error, 'no_undo')
        self.assertEqual(self.snapshot(audit), after)

    def test_invalid_type_missing_enum_and_unknown_field_never_reach_handler_or_db(self):
        llm = Mock()
        agent, audit = self.runtime(llm=llm)
        spec = agent.registry.get('propose_record')
        handler = Mock(return_value=ToolResult(True, 'unexpected'))
        isolated = ToolRegistry()
        isolated.register(ToolSpec(spec.name, spec.description, spec.parameters, handler, 'proposal'))
        context = ToolContext('b1', NOW)
        for arguments in ({'kind': 'feeding', 'value': '120'}, {'unit': 'mL'},
                          {'kind': 'feeding', 'value': True}, {'kind': 'medicine'},
                          {'kind': 'feeding', 'baby_id': 'b2'}):
            with self.subTest(arguments=arguments):
                self.assertEqual(isolated.call('propose_record', arguments, context=context).code, 'invalid_arguments')
                llm.decide.return_value = Decision(calls=(ToolCall('propose_record', arguments, 'p'),))
                self.assertEqual(agent.run('刚喝了120毫升', baby_id='b1').error, 'invalid_arguments')
        handler.assert_not_called()
        self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_valid_shape_cannot_override_quantity_from_user(self):
        llm = Mock()
        llm.decide.return_value = Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'unit': 'mL', 'value': 120}, 'p'),))
        agent, audit = self.runtime(llm=llm)
        for text in ('刚喝了1200毫升', '刚喝了 -120 毫升', '记录一下喝奶120', '不用记刚喝了120毫升'):
            self.assertEqual(agent.run(text, baby_id='b1').error, 'draft_mismatch')
        self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_rule_client_routes_matrix_and_real_query(self):
        agent, audit = self.runtime()
        batch = (
            ('刚喝了120毫升', ['propose_record']), ('取消', []), ('记一下刚喝了120毫升', ['propose_record']),
            ('确认', ['commit_record']), ('记录一下喝奶120', []), ('今天喝了多少奶', ['query_records']),
            ('撤销', ['undo_last']), ('什么时候添加辅食', ['retrieve_guide']), ('火星上有水吗', ['retrieve_guide']),
        )
        for text, expected in batch:
            with self.subTest(text=text):
                result = agent.run(text, baby_id='b1')
                self.assertEqual(steps(result), expected)
                if text == '今天喝了多少奶':
                    self.assertIn('1 次喂养，合计 120 mL', result.text)
                elif text == '什么时候添加辅食':
                    self.assertIn('六个月', result.text)
                    self.assertTrue({'source_id', 'locator', 'excerpt'} <= result.evidence[0].keys())
                elif text == '火星上有水吗':
                    self.assertEqual(result.status, 'refused')
                    self.assertFalse(result.evidence)
                elif text == '记录一下喝奶120':
                    self.assertIn('单位', result.text)
        self.assertEqual(tuple(map(len, self.snapshot(audit))), (0, 0, 1))

    def test_shanghai_date_at_utc_midnight_boundary_and_minute_precision(self):
        self.now = (NOW - timedelta(minutes=1)).astimezone(timezone(timedelta(hours=-7)))
        agent, audit = self.runtime()
        p = agent.run('刚喝了100毫升', baby_id='b1')
        self.assertIn('2026-01-05 23:59', p.text)
        agent.run('确认', baby_id='b1')
        self.now = NOW.astimezone(timezone(timedelta(hours=-7)))
        p = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertIn('2026-01-06 00:00', p.text)
        agent.run('确认', baby_id='b1')
        stored = datetime.fromisoformat(self.snapshot(audit)[0][-1][2])
        self.assertEqual((stored.second, stored.microsecond), (0, 0))
        self.assertIn('120 mL', agent.run('今天喝了多少奶', baby_id='b1').text)
        self.assertIn('100 mL', agent.run('昨天喝了多少奶', baby_id='b1').text)

    def test_audit_and_undo_failures_roll_back_and_log_without_payload(self):
        agent, audit = self.runtime()
        p = agent.run('刚喝了120毫升', baby_id='sensitive-baby')
        with closing(sqlite3.connect(audit.path)) as db, db:
            db.execute("CREATE TRIGGER fail_audit BEFORE INSERT ON harness_audit BEGIN SELECT RAISE(ABORT,'secret 120'); END")
        with self.assertLogs('harness.tools', level='WARNING') as logs:
            self.assertEqual(agent.confirm(baby_id='sensitive-baby', draft_version=p.draft_version).error, 'tool_failed')
        self.assertEqual(self.snapshot(audit), ([], [], []))
        self.assertNotIn('secret', str(logs.output))
        self.assertNotIn('sensitive-baby', str(logs.output))
        self.assertNotIn('120', str(logs.output))
        with closing(sqlite3.connect(audit.path)) as db, db:
            db.execute('DROP TRIGGER fail_audit')
            db.execute("CREATE TRIGGER fail_undo BEFORE UPDATE ON harness_audit BEGIN SELECT RAISE(ABORT,'private'); END")
        self.assertEqual(agent.confirm(baby_id='sensitive-baby', draft_version=p.draft_version).status, 'done')
        before_undo = self.snapshot(audit)
        with self.assertLogs('harness.tools', level='WARNING'):
            self.assertEqual(agent.run('撤销', baby_id='sensitive-baby').error, 'tool_failed')
        self.assertEqual(self.snapshot(audit), before_undo)

    def test_guide_index_failure_is_logged_and_controlled(self):
        with patch('harness.runtime.KnowledgeInvoker.index', side_effect=RuntimeError('secret input')) as index:
            agent, _ = self.runtime()
            index.assert_not_called()
            with self.assertLogs('harness.runtime', level='WARNING') as logs:
                self.assertEqual(agent.run('什么时候添加辅食').error, 'guides_unavailable')
                self.assertEqual(agent.run('什么时候添加辅食').error, 'guides_unavailable')
            index.assert_called_once_with()
        self.assertEqual(logs.output, ['WARNING:harness.runtime:harness.guide_index_failed'])

    def test_guide_invoker_is_initialized_once_and_closed_with_runtime(self):
        with patch('harness.runtime.KnowledgeInvoker') as create_invoker:
            guide = create_invoker.return_value
            guide.invoke.return_value = InvocationResult('no_evidence')
            with open_harness(namespace=self.ns, clock=lambda: self.now) as (agent, _):
                create_invoker.assert_not_called()
                for question in ('什么时候添加辅食', '火星上有水吗'):
                    self.assertEqual(agent.run(question).status, 'refused')
                create_invoker.assert_called_once()
                guide.index.assert_called_once_with()
                self.assertEqual(guide.invoke.call_count, 2)
                guide.close.assert_not_called()
            guide.close.assert_called_once_with()


    def test_guide_results_are_terminal_and_use_original_question(self):
        llm = Mock()
        llm.decide.return_value = Decision('不展示的自由文本', calls=(
            ToolCall('retrieve_guide', {'question': '什么时候添加辅食'}, 'g'),
        ))
        agent, audit = self.runtime(llm=llm)
        refused = agent.run('辅食过敏了怎么办')
        self.assertEqual(refused.status, 'refused')
        self.assertEqual(refused.evidence, [])
        self.assertNotIn('自由文本', refused.text)
        self.assertEqual(llm.decide.call_count, 1)
        grounded = agent.run('什么时候添加辅食')
        evidence, = grounded.evidence
        self.assertIn('六个月', grounded.text)
        self.assertNotIn('奶瓶', grounded.text)
        self.assertTrue(all(evidence[k] for k in ('source_id', 'locator', 'chunk_id', 'excerpt')))
        self.assertEqual(llm.decide.call_count, 2)
        self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_no_tool_or_unverified_read_followup_cannot_display_model_claim(self):
        llm = Mock()
        llm.decide.side_effect = [
            Decision('无出处的结论'),
            Decision(calls=(ToolCall('query_records', {'query': '今天喝了多少奶'}, 'q'),)),
            Decision('无出处的结论'),
        ]
        agent, _ = self.runtime(llm=llm)
        bypass = agent.run('火星上有水吗')
        self.assertEqual((bypass.status, bypass.error), ('refused', 'ungrounded_response'))
        self.assertNotIn('无出处的结论', bypass.text)
        read = agent.run('今天喝了多少奶')
        self.assertIn('0 次喂养', read.text)
        self.assertNotIn('无出处的结论', read.text)

    def test_retrieval_failure_is_distinct_from_no_evidence(self):
        agent, _ = self.runtime()
        with patch('rag.invoke.hybrid_search', side_effect=RuntimeError('private payload 120')), \
                self.assertLogs('rag.invoke', level='WARNING') as logs:
            result = agent.run('什么时候添加辅食')
        self.assertEqual(result.error, 'guides_unavailable')
        self.assertEqual(result.evidence, [])
        self.assertIn('暂不可用', result.text)
        self.assertEqual(logs.output, ['WARNING:rag.invoke:rag.retrieval_unavailable stage=hybrid_search'])
        self.assertEqual(agent.run('火星上有水吗').status, 'refused')


    def test_h03_accepts_only_the_bounded_record_sentence(self):
        agent, audit = self.runtime()
        result = agent.run('记录一下喝奶120毫升')
        self.assertEqual((result.status, steps(result)), ('needs_confirmation', ['propose_record']))
        self.assertEqual(agent.pending_draft.draft['value'], 120)
        self.assertEqual(self.snapshot(audit), ([], [], []))
        agent.run('取消')
        for text in ('记录一下喝奶120', '别记录一下喝奶120毫升', '记录一下没喝奶120毫升',
                     '如果记录一下喝奶120毫升', '记录一下喝奶120毫升？',
                     '记录一下喝奶1200毫升', '记录一下喝奶-120毫升', '喝奶120毫升'):
            with self.subTest(text=text):
                result = agent.run(text)
                self.assertIn(result.status, {'refused', 'rejected'})
                self.assertNotIn('commit_record', steps(result))
                self.assertIsNone(agent.pending_draft)
                self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_bare_schema_rejects_unknown_fields_and_numeric_enums_distinguish_bools(self):
        registry = ToolRegistry()
        ctx = ToolContext('b1', NOW)
        cases = (
            ({'type': 'string'}, {'value': 'valid', 'extra': 'unexpected'}, False),
            ({'type': 'number', 'enum': [1]}, {'value': True}, False),
            ({'type': 'integer', 'enum': [True]}, {'value': 1}, False),
            ({'type': 'integer', 'enum': [1]}, {'value': True}, False),
            ({'type': 'number', 'enum': [1]}, {'value': 1.0}, True),
        )
        for i, (schema, args, valid) in enumerate(cases):
            with self.subTest(schema=schema, args=args):
                name = f'generic_{i}'
                handler = Mock(return_value=ToolResult(True, 'ok'))
                registry.register(ToolSpec(name, 'generic', {'type': 'object', 'properties': {'value': schema}}, handler))
                result = registry.call(name, args, context=ctx)
                self.assertEqual(result.ok, valid)
                if valid:
                    handler.assert_called_once_with(ctx, **args)
                else:
                    self.assertEqual(result.code, 'invalid_arguments')
                    handler.assert_not_called()

    def test_invalid_lexical_threshold_fails_before_initialization(self):
        for value in ('', 'nan', '-0.1', '1.01', 'inf'):
            with self.subTest(value=value), patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': value}), \
                    patch('harness.runtime.AuditLog') as audit, patch('harness.runtime.KnowledgeInvoker') as index:
                with self.assertRaisesRegex(ValueError, 'SLOWNOTE_RAG_LEXICAL_THRESHOLD'):
                    with open_harness(offline=True, namespace=self.ns):
                        self.fail('invalid configuration did not fail fast')
                audit.assert_not_called()
                index.assert_not_called()

    def test_zero_lexical_threshold_does_not_admit_zero_evidence(self):
        with patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '0'}):
            agent, _ = self.runtime()
        self.assertEqual(agent.run('什么时候添加辅食').status, 'done')
        self.assertEqual(agent.run('辅食').status, 'done', '受控短主题仍须有实际证据')
        for text in ('火星上有水吗', '怎么办'):
            with self.subTest(text=text):
                result = agent.run(text)
                self.assertEqual(result.status, 'refused')
                self.assertEqual(steps(result), ['retrieve_guide'])
                self.assertEqual(result.steps[0].tool_results, ('no_evidence',))
                self.assertEqual(result.evidence, [])

    def test_runtime_lexical_threshold_is_server_configured(self):
        with patch.dict(os.environ, {'SLOWNOTE_RAG_LEXICAL_THRESHOLD': '1'}):
            agent, _ = self.runtime()
        self.assertEqual(agent.run('宝宝什么时候添加辅食').status, 'refused')
        self.assertEqual(agent.run('什么时候添加辅食').status, 'done')


class OpenAIClientTests(unittest.TestCase):
    @staticmethod
    def response(arguments=None):
        message = {'role': 'assistant', 'content': 'done' if arguments is None else None}
        if arguments is not None:
            message['tool_calls'] = [{'id': 'test-call', 'type': 'function',
                                      'function': {'name': 'query_records', 'arguments': arguments}}]
        return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0, 'model': 'mock-model',
                                       'choices': [{'index': 0, 'message': message,
                                                    'finish_reason': 'stop' if arguments is None else 'tool_calls'}]})

    def test_mock_wire_tool_call_and_tool_result_roundtrip(self):
        requests = []

        def server(request):
            requests.append(json.loads(request.content))
            return self.response('{"query":"今天喝了多少奶"}' if len(requests) == 1 else None)

        with OpenAI(api_key='mock-only', base_url='https://mock.invalid/v1', http_client=httpx.Client(
                transport=httpx.MockTransport(server))) as sdk:
            reg = ToolRegistry()
            reg.register(ToolSpec('query_records', 'query', object_schema({'query': {'type': 'string'}}, 'query'),
                                   lambda ctx, query: ToolResult(True, 'tool output')))
            from harness.agent import AutonomousAgent

            agent = AutonomousAgent(llm=OpenAIClient(sdk, 'mock-model'), registry=reg, clock=lambda: NOW,
                                    can_undo=lambda baby: False)
            result = agent.run('今天喝了多少奶')
        self.assertEqual(steps(result), ['query_records'])
        self.assertEqual(result.text, 'tool output')  # 验证协议往返，但展示可信工具输出。
        self.assertEqual(requests[0]['model'], 'mock-model')
        self.assertEqual(requests[0]['tools'], reg.schemas())
        self.assertEqual(requests[0]['tool_choice'], 'auto')
        self.assertNotIn('thinking', requests[0])
        assistant, tool = requests[1]['messages'][-2:]
        self.assertEqual(assistant['tool_calls'][0]['id'], 'test-call')
        self.assertEqual(json.loads(assistant['tool_calls'][0]['function']['arguments']), {'query': '今天喝了多少奶'})
        self.assertEqual((tool['role'], tool['tool_call_id']), ('tool', 'test-call'))
        self.assertEqual(json.loads(tool['content'])['content'], 'tool output')

    def test_mock_invalid_protocol_rejects_before_execution_and_trace_is_redacted(self):
        from harness.agent import AutonomousAgent

        private = ('private-model-text', 'private-tool-arg', 'private-user-text', 'private-api-key', 'private-call-id')
        call = {'id': private[4], 'type': 'function',
                'function': {'name': 'query_records', 'arguments': json.dumps({'query': private[1]})}}
        cases = (
            ('multiple choices', 2, 'tool_calls', [call], 'expected one model choice'),
            ('unexpected finish', 1, 'length', [], 'unexpected completion status'),
            ('duplicate id', 1, 'tool_calls', [call, call], 'invalid function call'),
            ('non-function', 1, 'tool_calls', [{**call, 'type': 'custom'}], 'invalid function call'),
            ('empty function name', 1, 'tool_calls', [{**call, 'function': {**call['function'], 'name': ''}}],
             'invalid function call'),
            ('stop with calls', 1, 'stop', [call], 'inconsistent tool call status'),
            ('tool_calls without calls', 1, 'tool_calls', [], 'inconsistent tool call status'),
        )
        for name, count, finish, calls, expected in cases:
            with self.subTest(name=name):
                payload = self.response().json()
                payload['choices'] = [{'index': i, 'finish_reason': finish, 'message': {
                    'role': 'assistant', 'content': private[0], 'tool_calls': calls}} for i in range(count)]
                transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
                with OpenAI(api_key=private[3], base_url='https://mock.invalid/v1',
                            http_client=httpx.Client(transport=transport)) as sdk:
                    client = OpenAIClient(sdk, 'mock-model')
                    registry = ToolRegistry()
                    handler = Mock()
                    registry.register(ToolSpec('query_records', 'query', object_schema({'query': {'type': 'string'}}, 'query'), handler))
                    with self.assertRaisesRegex(ValueError, expected):
                        client.decide([{'role': 'user', 'content': private[2]}], registry.schemas())
                    agent = AutonomousAgent(llm=client, registry=registry, clock=lambda: NOW, can_undo=lambda _: False)
                    with capture() as trace, self.assertLogs('harness.agent', 'WARNING') as logs:
                        result = agent.run(private[2])
                self.assertEqual((result.error, steps(result)), ('model_failed', []))
                handler.assert_not_called()
                self.assertTrue(any(s['name'] == 'harness_decide' and s['status'] == 'error' for s in trace.spans))
                for secret in private:
                    self.assertNotIn(secret, json.dumps([trace.export(), logs.output, result.text]))

    def test_mock_malformed_tool_arguments_are_never_converted_to_empty(self):
        for arguments in ('[1,2]', '{', '{"x":1,"x":2}', '{"x":NaN}'):
            with self.subTest(arguments=arguments), OpenAI(api_key='mock-only', http_client=httpx.Client(
                    transport=httpx.MockTransport(lambda _: self.response(arguments)))) as sdk:
                with self.assertRaises(ValueError):
                    OpenAIClient(sdk, 'mock-model').decide([{'role': 'user', 'content': 'test'}], [])


class ToolFeedbackLoopTests(unittest.TestCase):
    """反馈闭环：可修正失败回灌脱敏错误码一次，模型有界重试；不触碰写入边界。"""

    def setUp(self) -> None:
        root = validate_runtime_path('data/runtime/test-sentinel').parent
        root.mkdir(exist_ok=True)
        tmp = self.enterContext(temp_namespace('harness-test-', root=root))
        self.ns = Path(tmp).name

    def runtime(self, llm):
        return self.enterContext(open_harness(offline=True, namespace=self.ns, llm_client=llm,
                                              clock=lambda: NOW))

    def snapshot(self, audit):
        with closing(sqlite3.connect(audit.path.as_uri() + '?mode=ro', uri=True)) as db:
            return tuple(db.execute('SELECT * FROM ' + t + ' ORDER BY 1').fetchall()
                         for t in ('feeding_records', 'other_records', 'harness_audit'))

    @staticmethod
    def retrying_llm(decisions):
        llm = Mock()
        llm.retry_on_tool_error = True
        llm.decide.side_effect = decisions
        return llm

    def test_retryable_failure_is_replayed_once_then_model_corrects(self):
        # 第一次参数非法（未知字段触发 schema 拒绝），第二次模型带合法参数重试。
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL',
                                                        'baby_id': 'b2'}, 'a'),)),
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL'}, 'b'),)),
        ])
        agent, audit = self.runtime(llm)
        result = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertEqual(result.status, 'needs_confirmation')
        self.assertEqual(llm.decide.call_count, 2)
        # 回灌只含固定 code 与固定提示，不含原话、数量、宝宝 ID 或 hint 之外的业务字段。
        retry_messages = llm.decide.call_args_list[1].args[0]
        feedback = [m for m in retry_messages if m['role'] == 'tool']
        self.assertEqual(len(feedback), 1)
        payload = json.loads(feedback[0]['content'])
        self.assertEqual(set(payload), {'ok', 'code', 'hint'})
        self.assertEqual((payload['ok'], payload['code']), (False, 'invalid_arguments'))
        blob = json.dumps(payload, ensure_ascii=False)
        for secret in ('120', '刚喝了', 'b1', 'b2', 'unit', 'mL'):
            self.assertNotIn(secret, blob)
        self.assertEqual(self.snapshot(audit), ([], [], []))  # 重试全程不落库。

    def test_retry_is_bounded_to_one_attempt(self):
        bad = {'kind': 'feeding', 'value': 120, 'unit': 'mL', 'baby_id': 'b2'}
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('propose_record', bad, 'a'),)),
            Decision(calls=(ToolCall('propose_record', bad, 'b'),)),
            Decision(calls=(ToolCall('propose_record', bad, 'c'),)),
        ])
        agent, audit = self.runtime(llm)
        result = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertEqual(result.error, 'invalid_arguments')
        self.assertEqual(llm.decide.call_count, 2)  # 只重试一次，第三次决策不发生。
        self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_draft_mismatch_retry_is_still_bound_to_original_text(self):
        # 第一次值合法但与原话不符（130 ≠ 120 → draft_mismatch），回灌后模型重试。
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 130, 'unit': 'mL'}, 'a'),)),
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL'}, 'b'),)),
        ])
        agent, audit = self.runtime(llm)
        result = agent.run('刚喝了120毫升', baby_id='b1')
        self.assertEqual(result.status, 'needs_confirmation')
        feedback = [m for m in llm.decide.call_args_list[1].args[0] if m['role'] == 'tool']
        payload = json.loads(feedback[0]['content'])
        self.assertEqual(payload['code'], 'draft_mismatch')
        # 回灌不含被拒的数值 130，也不含原话数量 120 或宝宝 ID。
        blob = json.dumps(payload, ensure_ascii=False)
        for secret in ('130', '120', '刚喝了', 'b1'):
            self.assertNotIn(secret, blob)
        # 草稿仍由原话决定：确认后写入的是 120 mL，不是模型第一次给的 130。
        confirmed = agent.confirm(baby_id='b1', draft_version=result.draft_version)
        self.assertEqual(confirmed.status, 'done')
        records = self.snapshot(audit)[0]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][3], 120)  # feeding_records 的 value 列来自原话 120。

    def test_non_retryable_failure_is_not_replayed(self):
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('retrieve_guide', {'question': '火星上有水吗'}, 'g'),)),
        ])
        agent, audit = self.runtime(llm)
        result = agent.run('火星上有水吗', baby_id='b1')
        self.assertEqual((result.status, result.error), ('refused', None))
        self.assertEqual(llm.decide.call_count, 1)  # no_evidence 是 ok=True 终态，不进入重试分支。

    def test_feedback_never_exposes_commit_or_undo_tools(self):
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL',
                                                        'baby_id': 'b2'}, 'a'),)),
            Decision(calls=(ToolCall('propose_record', {'kind': 'feeding', 'value': 120, 'unit': 'mL'}, 'b'),)),
        ])
        agent, audit = self.runtime(llm)
        agent.run('刚喝了120毫升', baby_id='b1')
        # 重试轮的模型工具列表仍只有 read/proposal，写入与撤销始终由宿主持有。
        retry_tools = llm.decide.call_args_list[1].args[1]
        self.assertNotIn('commit_record', tool_names(retry_tools))
        self.assertNotIn('undo_last', tool_names(retry_tools))
        self.assertEqual(self.snapshot(audit), ([], [], []))

    def test_no_retry_when_last_turn_reached(self):
        bad = {'kind': 'feeding', 'value': 120, 'unit': 'mL', 'baby_id': 'b2'}
        llm = self.retrying_llm([
            Decision(calls=(ToolCall('propose_record', bad, 'a'),)),
        ])
        agent, audit = self.runtime(llm)
        result = agent.run('刚喝了120毫升', baby_id='b1', max_turns=1)
        self.assertEqual(result.error, 'invalid_arguments')
        self.assertEqual(llm.decide.call_count, 1)  # 没有下一轮可供重试，直接失败。
        self.assertEqual(self.snapshot(audit), ([], [], []))


class ToolLoopBudgetTests(unittest.TestCase):
    @staticmethod
    def _runtime():
        registry = ToolRegistry()
        reader = Mock(return_value=ToolResult(True, '已查询。'))
        registry.register(ToolSpec('query_records', '查询记录', object_schema({}), reader))
        llm = Mock()
        agent = AutonomousAgent(llm=llm, registry=registry, clock=lambda: NOW, can_undo=lambda _: False)
        return agent, llm, reader

    @staticmethod
    def _batch(turn, count):
        return Decision(calls=tuple(ToolCall('query_records', {}, f'call-{turn}-{i}') for i in range(count)))

    def test_endless_tool_loop_stops_at_twelve_calls(self):
        for requested, executed, decisions in ((4, 12, 3), (7, 7, 2)):
            with self.subTest(batch_size=requested):
                agent, llm, reader = self._runtime()
                llm.decide.side_effect = lambda *_: self._batch(llm.decide.call_count, requested)
                with capture() as trace:
                    result = agent.run('今天喝了多少奶')
                self.assertEqual((result.status, result.error), ('rejected', 'tool_budget'), '总预算触发时必须拒绝')
                self.assertEqual(reader.call_count, executed, '不得执行第 13 次，也不得执行超额批次的一部分')
                self.assertEqual(len(result.steps), executed, '结果只保留实际执行的工具步骤')
                self.assertEqual(llm.decide.call_count, decisions, '预算用尽后不再请求模型')
                self.assertIn('本轮工具调用次数已达上限', result.text, '用户应知道如何缩减请求')
                self.assertEqual(trace.spans[0]['code'], 'tool_budget', 'trace 必须保留固定错误码')

    def test_deadline_stops_before_dispatching_more_work(self):
        for stage, batch_size, expected_reads in (('model', 1, 0), ('last_round', 1, 1), ('same_batch', 2, 1)):
            with self.subTest(expired_after=stage):
                agent, llm, reader = self._runtime()
                seconds = 0

                def decide(*_):
                    nonlocal seconds
                    if stage == 'model':
                        seconds = 60
                    return self._batch(llm.decide.call_count, batch_size)

                def read(*_args, **_kwargs):
                    nonlocal seconds
                    seconds = 60
                    return ToolResult(True, '已查询。')

                llm.decide.side_effect = decide
                reader.side_effect = read
                with patch('harness.agent.monotonic', side_effect=lambda: seconds), capture() as trace:
                    result = agent.run('今天喝了多少奶', max_turns=1 if stage == 'last_round' else None)
                self.assertEqual((result.status, result.error), ('rejected', 'run_timeout'), '达到 60 秒即停止')
                self.assertEqual(llm.decide.call_count, 1, '过期后不能再发下一轮模型请求')
                self.assertEqual(reader.call_count, expected_reads, '过期后不能派发新工具')
                self.assertEqual(len(result.steps), expected_reads, '已执行的步骤不能丢失')
                self.assertEqual(trace.spans[0]['code'], 'run_timeout', 'trace 必须保留固定错误码')
