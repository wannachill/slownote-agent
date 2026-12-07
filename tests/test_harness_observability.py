"""模块 D：trace 结构、敏感字段隔离和 SDK 用量只用可控输入验收。"""

import json
import unittest
from datetime import datetime
from decimal import Decimal
from unittest.mock import Mock

import httpx
from langsmith import get_tracing_context, tracing_context
from openai import OpenAI

from harness.agent import AgentResult, AutonomousAgent, Decision, OpenAIClient, RuleClient, SHANGHAI, ToolCall
from harness.tools import ToolContext, ToolRegistry, ToolResult, ToolSpec, build_default_registry, object_schema
from rag.wiki import GuidePage, GuideSection, IndexEntry
from src.evals.harness_run import fact_check, summarize
from src.observability.ledger import PriceRates, capture, usage_summary

NOW = datetime(2026, 11, 26, 0, 5, tzinfo=SHANGHAI)
PRIVATE = 'SENSITIVE-D-DO-NOT-EXPORT'


class TraceTests(unittest.TestCase):
    def agent(self, client, reg=None):
        return AutonomousAgent(llm=client, registry=reg or ToolRegistry(), clock=lambda: NOW, can_undo=lambda _: False)

    def test_schema_failure_has_parent_round_and_no_arguments_or_identity(self):
        handler = Mock()
        reg = ToolRegistry()
        reg.register(ToolSpec('query_records', 'query', object_schema({'query': {'type': 'string'}}, 'query'), handler))
        client = Mock()
        client.decide.return_value = Decision(PRIVATE, (ToolCall('query_records', {'query': [PRIVATE, 123456789]}, PRIVATE),))
        with capture() as trace:
            result = self.agent(client, reg).run(PRIVATE, baby_id=PRIVATE)
        # 按名字取 span，不按位置：路由与压缩会往链路里加事件，位置断言一扩就碎。
        spans = {item['name']: item for item in trace.spans}
        root, decision, tool, validation = (spans['harness_turn'], spans['harness_decide'],
                                           spans['query_records'], spans['harness_tool_validate'])
        self.assertEqual(spans['harness_tool_scope']['code'], 'scope_open')
        self.assertEqual(result.error, 'invalid_arguments')
        handler.assert_not_called()
        self.assertEqual((root['name'], root['code'], root['parent']), ('harness_turn', 'invalid_arguments', None))
        self.assertEqual((decision['parent'], tool['parent'], validation['parent']), (root['id'], root['id'], tool['id']))
        self.assertEqual([s['round'] for s in (decision, tool, validation)], [1, 1, 1])
        self.assertEqual((validation['code'], validation['status']), ('invalid_arguments', 'error'))
        self.assertTrue(all(s['duration_ms'] >= 0 for s in trace.spans))
        self.assertNotIn(PRIVATE, json.dumps(trace.export()))
        self.assertNotIn('123456789', json.dumps(trace.export()))
        self.assertEqual(usage_summary(trace.spans)['requests'], 0)

    def test_unknown_tool_and_custom_result_code_never_export_model_controlled_strings(self):
        reg = ToolRegistry()
        reg.register(ToolSpec('query_records', '', object_schema({}), lambda _: ToolResult(True, PRIVATE, code=PRIVATE)))
        client = Mock()
        client.decide.return_value = Decision(calls=(ToolCall(PRIVATE, {}, PRIVATE),))
        with capture() as trace:
            self.assertEqual(self.agent(client, reg).run(PRIVATE).error, 'not_allowed')
            reg.call(PRIVATE, {}, context=ToolContext(PRIVATE, NOW))
            reg.call('query_records', {}, context=ToolContext(PRIVATE, NOW))
        self.assertIn('harness_tool_gate', [s['name'] for s in trace.spans])
        self.assertIn('unknown_tool', [s['name'] for s in trace.spans])
        self.assertEqual(next(s for s in trace.spans if s['name'] == 'query_records')['code'], 'unknown')
        self.assertNotIn(PRIVATE, json.dumps(trace.export()))

    def test_retry_feedback_is_traced_instead_of_crashing_the_run(self):
        # 回归：回灌 span 名漏注册时，开着 trace 的 run 会在一次参数错误后抛
        # ValueError('unknown trace event')——业务上表现为「带 --trace 演示就崩」。
        reg = ToolRegistry()
        reg.register(ToolSpec('query_records', 'query', object_schema({'query': {'type': 'string'}}, 'query'),
                              lambda context, query: ToolResult(True, 'ok')))
        client = Mock()
        client.retry_on_tool_error = True
        client.decide.side_effect = [
            Decision(calls=(ToolCall('query_records', {'query': 'x', 'extra': PRIVATE}, 'a'),)),
            Decision(calls=(ToolCall('query_records', {'query': 'x'}, 'b'),)),
            Decision('查到了。', ()),
        ]
        with capture() as trace:
            result = self.agent(client, reg).run(PRIVATE)
        feedback = next(s for s in trace.spans if s['name'] == 'harness_tool_feedback')
        self.assertEqual((feedback['status'], feedback['code'], feedback['round']), ('ok', 'invalid_arguments', 1))
        self.assertEqual(result.status, 'done')
        self.assertNotIn(PRIVATE, json.dumps(trace.export()))

    def test_confirmation_and_undo_refusals_do_not_emit_write_spans(self):
        agent = self.agent(RuleClient())
        with capture() as trace:
            agent.run('确认', baby_id=PRIVATE)
            agent.run('撤销', baby_id=PRIVATE)
        self.assertEqual([(s['name'], s.get('code')) for s in trace.spans], [
            ('harness_turn', 'invalid_confirmation'), ('harness_confirm', 'invalid_confirmation'),
            ('harness_turn', 'no_undo'), ('harness_undo', 'no_undo'),
        ])
        self.assertNotIn(PRIVATE, json.dumps(trace.export()))
        self.assertEqual(usage_summary(trace.spans)['estimated_model_cost_usd'], '0')

    def test_guide_advisor_disables_inherited_remote_trace(self):
        def answer(_text, _evidence):
            self.assertIs(get_tracing_context()['enabled'], False)
            return {'status': 'refused'}

        advisor, guide = Mock(), Mock()
        advisor.answer.side_effect = answer
        page = GuidePage('synthetic', '合成指南', PRIVATE, 'NHS', 'https://example.invalid',
                         (GuideSection('合成章节', PRIVATE, 0),))
        guide.list_entries.return_value = ([IndexEntry(page.title, 'synthetic.md', page.id, page.summary, 1)], False)
        guide.read_page.return_value = (page, page.sections)
        guide.supports.return_value = True
        registry = build_default_registry(reader=Mock(), weekly_report=Mock(), guide=guide, advisor=advisor,
                                          propose_fn=Mock(), commit_fn=Mock(), undo_fn=Mock())
        with tracing_context(enabled=True), capture() as trace:
            context = ToolContext(PRIVATE, NOW, PRIVATE, 'turn-1')
            registry.call('list_guide_pages', {}, context=context)
            result = registry.call('read_guide_page', {'page_id': 'synthetic'}, context=context)
            self.assertIs(get_tracing_context()['enabled'], True)
        self.assertEqual(result.code, 'no_evidence')
        self.assertEqual(next(s for s in trace.spans if s['name'] == 'guide_advisor')['status'], 'refused')
        self.assertNotIn(PRIVATE, json.dumps(trace.export()))

    def test_openai_transport_accounts_only_sdk_requests_and_sanitizes_failure(self):
        def server(request):
            self.assertIn(PRIVATE, request.headers['authorization'])
            body = json.loads(request.content)
            if body['messages'][-1]['content'] == 'broken':
                return httpx.Response(500, json={'error': {'message': PRIVATE}})
            return httpx.Response(200, json={'id': PRIVATE, 'object': 'chat.completion', 'created': 1, 'model': PRIVATE,
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': PRIVATE}}],
                'usage': {'prompt_tokens': 40, 'completion_tokens': 10, 'total_tokens': 50,
                          'prompt_cache_hit_tokens': 15, 'prompt_cache_miss_tokens': 25}})

        with OpenAI(api_key=PRIVATE, max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(server))) as sdk:
            agent = self.agent(OpenAIClient(sdk, PRIVATE))
            with capture() as successful:
                self.assertEqual(agent.run(PRIVATE).status, 'refused')
            with capture() as broken, self.assertLogs('harness.agent', 'WARNING') as logs:
                self.assertEqual(agent.run('broken').error, 'model_failed')
        rates = PriceRates(Decimal(1), Decimal(2), Decimal(3), 'synthetic-price-test')
        self.assertEqual(usage_summary(successful.spans, rates)['estimated_model_cost_usd'], '0.000095')
        self.assertIsNone(usage_summary(successful.spans)['estimated_model_cost_usd'])
        usage = usage_summary(successful.spans + broken.spans, rates)
        self.assertEqual((usage['requests'], usage['failed_requests'], usage['complete_billing_usage']), (2, 1, 1))
        self.assertIsNone(usage['estimated_model_cost_usd'])
        self.assertNotIn(PRIVATE, json.dumps([successful.export(), broken.export(), logs.output]))


class HarnessScoringTests(unittest.TestCase):
    def test_missing_factual_answer_does_not_dilute_mismatch_rate(self):
        self.assertEqual(fact_check({'cite': None}, AgentResult('unsupported claim'), {}), (True, True, False))
        self.assertEqual(fact_check({'query': [1, 120, 1]}, AgentResult('failure', status='rejected'), {}),
                         (True, False, False))
        row = {'route_ok': True, 'slots': [2, 1, 1], 'tool_success': 1, 'tool_calls': 1, 'expected_tool_guards': 1,
               'fact_mismatch': False, 'fact_covered': False, 'fact_marked': True, 'fact_met': False, 'entry_ms': 2.5}
        summary = summarize([{'passed': False, 'turns': [row]}])
        self.assertEqual(summary['fact_mismatch_proxy'], [0, 0])
        self.assertEqual(summary['fact_coverage'], [0, 1])
        self.assertEqual(summary['slot_micro_f1']['f1'], 2 / 3)
        self.assertEqual(summary['end_to_end'], [0, 1])
        self.assertEqual(summary['case_entry_ms'], {'p50': 2.5, 'p95': 2.5})
