"""Jev 只给指南路由意见；用 MockTransport 验证协议和回退，不发真实请求。"""

import json
import os
import sqlite3
import unittest
from contextlib import closing, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace

from app.agent_cli import main
from harness import open_harness
from harness.agent import Decision, RuleClient, ToolCall
from harness.fast_route import JEV_ENDPOINT, JevGuideRouter, RouteHint
from src.observability.ledger import capture
from src.paths import validate_runtime_path


QUESTION = '什么时候添加辅食?'
OUT_OF_DOMAIN = '火星上有水吗?'
KEY = 'not-a-real-key'


def choice(**fields):
    return {'answers': {'route': {'type': 'choice', 'choice': 'guide',
                                  'probabilities': {'guide': 0.9, 'other': 0.1}, 'confidence': 0.85, **fields}}}


def tool_names(result):
    return [name for step in result.steps for name in step.tool_calls]


class JevTransportTests(unittest.TestCase):
    def test_choice_request_contains_only_one_question_and_no_session_context(self):
        def handler(request):
            self.assertEqual((request.method, str(request.url)), ('POST', JEV_ENDPOINT))
            self.assertEqual(request.headers['Authorization'], f'Bearer {KEY}')
            payload = json.loads(request.content)
            self.assertEqual(set(payload), {'model', 'state', 'questions'})
            self.assertEqual((payload['model'], payload['state']), ('jev-latest', QUESTION))
            self.assertEqual(set(payload['questions']), {'route'})
            self.assertEqual(payload['questions']['route']['type'], 'choice')
            self.assertEqual(set(payload['questions']['route']['criteria']), {'guide', 'other'})
            return httpx.Response(200, json=choice())

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            self.assertEqual(JevGuideRouter(http, KEY).classify(QUESTION), RouteHint('guide', .9, .85))

    def test_adapter_blocks_nonliteral_text_before_http(self):
        handler = Mock()
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            for text in ('什么时候添加辅食？', '什么时候添加辅食? 姓名：合成小明', '宝宝能不能添加辅食?'):
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'approved synthetic questions'):
                    JevGuideRouter(http, KEY).classify(text)
        handler.assert_not_called()

    def test_rejects_unknown_label_invalid_probabilities_and_malformed_protocol(self):
        bad_bodies = (
            {}, {'answers': []}, choice(type='score'), choice(choice='commit_record'), choice(choice=[]),
            choice(confidence=True), choice(confidence=-.1), choice(confidence='0.85'), choice(confidence=1.1),
            choice(probabilities={'guide': .9}), choice(probabilities={'guide': 1, 'other': False}),
            choice(probabilities={'guide': .2, 'other': .8}),
        )
        for body in bad_bodies:
            with self.subTest(body=body), httpx.Client(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json=body)
            )) as http:
                with self.assertRaises(ValueError):
                    JevGuideRouter(http, KEY).classify(QUESTION)


class JevHarnessTests(unittest.TestCase):
    def setUp(self):
        runtime = validate_runtime_path('data/runtime/test-sentinel').parent
        runtime.mkdir(exist_ok=True)
        directory = self.enterContext(temp_namespace('jev-test-', root=runtime))
        self.name = Path(directory).name

    def agent(self, router, llm):
        return self.enterContext(open_harness(namespace=self.name, llm_client=llm, guide_router=router,
                                              session='test-session'))

    def counts(self, audit):
        with closing(sqlite3.connect(audit.path.as_uri() + '?mode=ro', uri=True)) as db:
            return tuple(db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0]
                         for table in ('feeding_records', 'other_records', 'harness_audit', 'harness_pending'))

    def test_accepted_hint_only_runs_retrieval_and_still_requires_evidence(self):
        mocked_http = Mock(return_value=httpx.Response(200, json=choice()))
        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(mocked_http)))
        llm = Mock()
        llm.decide.return_value = Decision(calls=(ToolCall(
            'read_guide_page', {'page_id': 'nhs-first-foods',
                                'section': 'When to start introducing solid foods'}, 'read'),))
        agent, audit = self.agent(JevGuideRouter(http, KEY), llm)
        with capture() as trace:
            result = agent.run(QUESTION, baby_id='test-baby')
        self.assertEqual(tool_names(result), ['list_guide_pages', 'read_guide_page'])
        self.assertEqual(result.evidence[0]['source_id'], 'nhs-first-foods')
        self.assertTrue({'chunk_id', 'locator', 'excerpt'} <= result.evidence[0].keys())
        refusal = agent.run('火星上有水吗？')  # Jev 即使错误地返回 guide，也不能绕过页面依据校验。
        self.assertEqual(tool_names(refusal), ['list_guide_pages', 'read_guide_page'])
        self.assertEqual((refusal.status, refusal.evidence), ('refused', []))
        self.assertEqual(mocked_http.call_count, 2)
        self.assertEqual(llm.decide.call_count, 2, '每轮目录读取后只允许一次页面选择')
        self.assertEqual(self.counts(audit), (0, 0, 0, 0))
        exported = json.dumps(trace.export(), ensure_ascii=False)
        self.assertIn('route_selected', exported)
        for private in (QUESTION, 'test-baby', KEY, 'nhs-first-foods'):
            self.assertNotIn(private, exported)

    def test_weak_hint_other_or_provider_error_uses_unchanged_fallback(self):
        def handler(_):
            if isinstance(response, Exception):
                raise response
            return httpx.Response(200, json=response) if isinstance(response, dict) else httpx.Response(response)

        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        llm = Mock()
        llm.decide.return_value = Decision('private model response')
        agent, audit = self.agent(JevGuideRouter(http, KEY), llm)
        for response, code in (
            (choice(confidence=.79), 'route_abstain'),
            (choice(probabilities={'guide': .84, 'other': .16}), 'route_abstain'),
            (choice(choice='other', probabilities={'guide': 0, 'other': 1}), 'route_abstain'),
            (429, 'route_unavailable'), ({'answer': 'private payload'}, 'route_unavailable'),
            (httpx.ReadTimeout('private provider failure'), 'route_unavailable'),
        ):
            with self.subTest(code=code, response=response), capture() as trace:
                llm.reset_mock()
                if code == 'route_unavailable':
                    with self.assertLogs('harness.agent', level='WARNING') as logs:
                        result = agent.run(QUESTION)
                    self.assertEqual(logs.output, ['WARNING:harness.agent:harness.guide_fast_route_unavailable'])
                else:
                    result = agent.run(QUESTION)
                self.assertEqual(llm.decide.call_count, 2, '窄工具视图空决策后应扩容再问一次')
                self.assertEqual((result.status, tool_names(result)), ('refused', []))
                exported = json.dumps(trace.export(), ensure_ascii=False)
                self.assertIn(code, exported)
                self.assertNotIn(QUESTION, exported)
                self.assertNotIn('private', exported)
        self.assertEqual(self.counts(audit), (0, 0, 0, 0))

    def test_pending_workflow_control_statements_and_exact_local_intents_skip_router(self):
        router = Mock()
        agent, audit = self.agent(router, RuleClient())
        self.assertEqual(tool_names(agent.run('刚喝了120毫升')), ['propose_record'])
        agent.run(QUESTION)  # 在待确认草稿存在时继续走原模型路径。
        agent.run('/草稿')
        self.assertEqual(tool_names(agent.run('确认')), ['commit_record'])
        self.assertEqual(tool_names(agent.run('今天喝了多少奶？')), ['query_records'])
        self.assertEqual(tool_names(agent.run('生成周报')), ['weekly_report'])
        self.assertEqual(tool_names(agent.run('撤销')), ['undo_last'])
        agent.run('确认？')
        self.assertEqual(tool_names(agent.run('日记：今天开心吗？')), ['propose_record'])
        self.assertEqual(agent.run('取消').status, 'cancelled')
        router.classify.assert_not_called()
        self.assertEqual(self.counts(audit), (0, 0, 1, 0))
        self.assertTrue(audit.list_entries()[0].undone)

    def test_real_online_assembly_with_mocked_jev_and_citation_transport(self):
        sent, selections = [], []

        def jev(request):
            payload = json.loads(request.content)
            sent.append(payload['state'])
            self.assertEqual(request.headers['Authorization'], f'Bearer {KEY}')
            return httpx.Response(200, json=choice())

        def citations(request):
            payload = json.loads(request.content)
            self.assertNotIn('tools', payload)  # 只允许顾问从已有证据中选 ID，不经过主模型规划。
            sources = json.loads(payload['messages'][-1]['content'])['sources']
            selections.append(sources)
            content = json.dumps({'source_ids': [sources[0]['chunk_id']]})
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                  'message': {'role': 'assistant', 'content': content}}]})

        def snapshot(audit):
            with closing(sqlite3.connect(audit.path.as_uri() + '?mode=ro', uri=True)) as db:
                return tuple(db.execute('SELECT * FROM ' + table + ' ORDER BY 1').fetchall() for table in (
                    'feeding_records', 'other_records', 'harness_audit', 'harness_pending', 'baby_defaults'))

        def model_transport(request):
            payload = json.loads(request.content)
            if 'tools' in payload:
                return httpx.Response(200, json={'id': 'mock-tool', 'object': 'chat.completion', 'created': 1,
                    'model': 'mock-deepseek', 'choices': [{'index': 0, 'finish_reason': 'tool_calls',
                    'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'read-guide', 'type': 'function', 'function': {
                            'name': 'read_guide_page', 'arguments': json.dumps({
                                'page_id': 'nhs-first-foods',
                                'section': 'When to start introducing solid foods'})}}]}}]})
            return citations(request)

        jev_client = httpx.Client(transport=httpx.MockTransport(jev))
        deepseek = OpenAI(api_key='mock-deepseek-key', http_client=httpx.Client(transport=httpx.MockTransport(model_transport)))
        with (patch.dict(os.environ, {'TYPESAFE_API_KEY': KEY}),
              patch('dotenv.dotenv_values', return_value={'DEEPSEEK_API_KEY': 'mock-deepseek-key'}),
              patch('harness.runtime.OpenAI', return_value=deepseek),
              patch('harness.runtime.httpx.Client', return_value=jev_client) as factory):
            with open_harness(offline=False, namespace=self.name, jev_synthetic=True,
                              session='test-session') as (agent, audit):
                agent.save_confirmed_profile(baby_id='synthetic-baby', amount_ml=120, expected_version=None)
                before = snapshot(audit)
                with capture() as trace:
                    grounded = agent.run('　什么时候添加辅食？　', baby_id='synthetic-baby')
                    refused = agent.run('火星上有水吗？', baby_id='synthetic-baby')
                self.assertEqual(tool_names(grounded), ['list_guide_pages', 'read_guide_page'])
                self.assertEqual((grounded.status, grounded.steps[-1].tool_results), ('done', ('grounded',)))
                evidence, = grounded.evidence
                self.assertEqual(evidence['source_id'], 'nhs-first-foods')
                self.assertIn('When to start introducing solid foods', evidence['locator'])
                self.assertIn(evidence['excerpt'], grounded.text)
                self.assertEqual(tool_names(refused), ['list_guide_pages', 'read_guide_page'])
                self.assertEqual((refused.status, refused.steps[-1].tool_results, refused.evidence),
                                 ('refused', ('no_evidence',), []))
                self.assertEqual(before, snapshot(audit))
            factory.assert_called_once_with(timeout=2.0, trust_env=False, follow_redirects=False)
        self.assertEqual(sent, [QUESTION, OUT_OF_DOMAIN])
        self.assertEqual(selections, [], '默认只有一条达标证据，不应发起顾问模型请求')
        route_spans = [s for s in trace.spans if s['name'] == 'harness_guide_fast_route']
        self.assertEqual([s['code'] for s in route_spans], ['route_selected', 'route_selected'])
        self.assertFalse({'commit_record', 'undo_last'} & {s['name'] for s in trace.spans})
        exported = json.dumps(trace.export(), ensure_ascii=False)
        for private in (QUESTION, '什么时候添加辅食？', OUT_OF_DOMAIN, '火星上有水吗？', KEY, 'mock-deepseek-key',
                        'synthetic-baby', 'probabilities', 'confidence'):
            self.assertNotIn(private, exported)

    def test_non_whitelisted_question_uses_original_path_without_jev(self):
        router = Mock()
        llm = Mock()
        llm.decide.return_value = Decision()
        agent, _ = self.agent(router, llm)
        for text in ('宝宝什么时候添加辅食？', '什么时候添加辅食？｜合成姓名小明', '什么时候添加辅食?\n火星上有水吗?'):
            with self.subTest(text=text):
                llm.reset_mock()
                agent.run(text)
                self.assertEqual(llm.decide.call_count, 2, '窄视图空决策后应扩容回退到原模型路径')
        router.classify.assert_not_called()

    def test_explicit_synthetic_flag_is_required_and_conflicts_with_offline(self):
        with patch.dict(os.environ, {'TYPESAFE_API_KEY': KEY}), patch('harness.runtime.httpx.Client') as http:
            with open_harness(namespace=self.name) as (agent, _), capture() as trace:
                self.assertEqual(tool_names(agent.run(QUESTION)), ['list_guide_pages', 'read_guide_page'])
            self.assertNotIn('harness_guide_fast_route', json.dumps(trace.export()))
            http.assert_not_called()
            with self.assertRaisesRegex(ValueError, '离线模式'):
                with open_harness(offline=True, jev_synthetic=True):
                    self.fail('invalid combination should not open runtime')
        with patch.dict(os.environ, {'TYPESAFE_API_KEY': ''}):
            with self.assertRaisesRegex(ValueError, 'TYPESAFE_API_KEY'):
                with open_harness(offline=False, jev_synthetic=True):
                    self.fail('missing key should fail before runtime')

    def test_cli_config_errors_are_single_line_exit_2(self):
        for args, hint in ((['--offline', '--jev-synthetic'], '--offline'),
                           (['--jev-synthetic'], 'TYPESAFE_API_KEY'),
                           (['--offline', '--namespace', 'bad path'], 'namespace')):
            with (self.subTest(args=args), patch.dict(os.environ, {'TYPESAFE_API_KEY': ''}),
                  patch('sys.argv', ['agent_cli', *args]), redirect_stderr(StringIO()) as stderr):
                with self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code, 2)
                lines = stderr.getvalue().splitlines()
                self.assertEqual(len(lines), 1)
                self.assertTrue(lines[0].startswith('配置错误：'))
                self.assertIn(hint, lines[0])
