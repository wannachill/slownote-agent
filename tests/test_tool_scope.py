"""工具子集路由：可见性收窄的规则边界，以及它在紧预算下的实际收益。"""

import json
import unittest
from datetime import UTC, datetime
from unittest.mock import MagicMock

from context.budget import Budget
from context.compact import compress
from context.estimate import estimate_messages, estimate_text
from harness.agent import SYSTEM_PROMPT, AutonomousAgent, Decision, ToolCall
from harness.tool_scope import ALL_TOOLS, scope_for
from harness.tools import ToolRegistry, ToolResult, build_default_registry

NOW = datetime(2026, 1, 5, 4, 0, tzinfo=UTC)
HISTORY_TURNS = 4


def schema_tokens(registry: ToolRegistry, *, only=None) -> int:
    return estimate_text(json.dumps(registry.schemas(only=only), ensure_ascii=False))


def build_registry() -> ToolRegistry:
    """用真实注册表量 schema，避免简化 stub 少算描述和参数结构。"""
    def stub(*args, **kwargs) -> ToolResult:
        return ToolResult(True, 'stub')

    return build_default_registry(reader=stub, weekly_report=stub, guide=None, advisor=MagicMock(),
                                  propose_fn=stub, commit_fn=stub, undo_fn=stub)


def four_turns() -> list[dict]:
    """典型的四轮历史：每轮 user + assistant，约 70 token/轮。"""
    history: list[dict] = []
    for day in range(1, HISTORY_TURNS + 1):
        history.append({'role': 'user', 'content': f'第{day}天喂了{day * 30}ml奶粉，上午睡了2小时。'})
        history.append({'role': 'assistant', 'content': f'已记下第{day}天：奶粉{day * 30}ml。'})
    return history


class RecordingLLM:
    """按剧本回答，并记下每轮模型实际看到的工具名。"""

    retry_on_tool_error = False

    def __init__(self, decisions: list[Decision]) -> None:
        self._decisions = list(decisions)
        self.seen: list[tuple[str, ...]] = []
        self.messages: list[list[dict]] = []

    def decide(self, messages, tools):
        self.seen.append(tuple(item['function']['name'] for item in tools))
        self.messages.append([dict(message) for message in messages])
        return self._decisions.pop(0) if self._decisions else Decision(calls=())


def make_agent(llm, budget=None) -> AutonomousAgent:
    return AutonomousAgent(llm=llm, registry=build_registry(), clock=lambda: NOW, can_undo=lambda baby: False,
                           context_budget=budget)


class ScopeRuleTests(unittest.TestCase):
    def test_record_phrasing_gets_only_the_proposal_tool(self):
        for text in ('帮我记一下，昨天喂了120ml', '记下来：今天睡了3小时', '宝宝刚吃了150毫升'):
            with self.subTest(text=text):
                scope = scope_for(text)
                self.assertEqual(scope.names, ('propose_record',))
                self.assertEqual(scope.code, 'scope_write')

    def test_lookup_phrasing_gets_only_the_query_tool(self):
        for text in ('今天喝了多少奶', '最近三天的记录统计一下', '上周喂了几次'):
            with self.subTest(text=text):
                scope = scope_for(text)
                self.assertEqual(scope.names, ('query_records',))
                self.assertEqual(scope.code, 'scope_read')

    def test_report_and_guide_phrasing(self):
        self.assertEqual(scope_for('生成周报').names, ('weekly_report',))
        self.assertEqual(scope_for('宝宝发烧怎么办').names, ('list_guide_pages', 'read_guide_page'))
        self.assertEqual(scope_for('辅食什么时候加').names, ('list_guide_pages', 'read_guide_page'))
        self.assertEqual(scope_for('疫苗要不要打').names, ('list_guide_pages', 'read_guide_page'))

    def test_quantity_in_a_question_is_not_a_record_statement(self):
        # 「120ml 够吗」是在问，不是在陈述；给了 propose_record 只会诱导模型去记。
        scope = scope_for('120ml 够吗')
        # 没判成记录意图：兜底到全量，而不是带着 propose_record 去诱导模型写库。
        self.assertNotEqual(scope.code, 'scope_write')
        self.assertEqual(scope.code, 'scope_open')

    def test_two_intents_keep_two_tools(self):
        scope = scope_for('最近喂得怎么样，要不要加辅食')
        self.assertEqual(scope.names, ('query_records', 'list_guide_pages', 'read_guide_page'))
        self.assertEqual(scope.code, 'scope_multi')
        self.assertTrue(scope.narrowed)

    def test_unclear_input_falls_back_to_everything(self):
        for text in ('', '好的', '嗯嗯', '再来一次'):
            with self.subTest(text=text):
                scope = scope_for(text)
                self.assertEqual(scope.names, ALL_TOOLS)
                self.assertEqual(scope.code, 'scope_open')
                self.assertFalse(scope.narrowed)

    def test_three_or_more_intents_fall_back_instead_of_guessing(self):
        scope = scope_for('上周喂了几次，帮我记一下今天120ml，顺便说说怎么加辅食，再出个周报')
        self.assertEqual(scope.names, ALL_TOOLS)
        self.assertEqual(scope.code, 'scope_open')

    def test_tool_order_is_stable(self):
        # 顺序固定，模型侧的前缀才可复用。
        self.assertEqual(scope_for('喂了120ml 和 多少 和 怎么办 和 周报').names, ALL_TOOLS)
        self.assertEqual(scope_for('今天喝了多少奶，怎么办').names,
                         ('query_records', 'list_guide_pages', 'read_guide_page'))


class ScopeInAgentTests(unittest.TestCase):
    def test_first_turn_sees_the_subset_and_later_turns_see_everything(self):
        llm = RecordingLLM([
            Decision(calls=(ToolCall('query_records', {'query': '今天喝了多少奶'}, 'c1'),)),
            Decision(calls=()),
        ])
        result = make_agent(llm).run('今天喝了多少奶')
        self.assertEqual(result.text, 'stub')
        self.assertEqual(llm.seen[0], ('query_records',))
        self.assertEqual(llm.seen[1], ALL_TOOLS)

    def test_empty_answer_under_narrow_view_expands_once(self):
        # 模型在窄视图下说不出话时，扩到全量再问一次，而不是直接判拒答。
        llm = RecordingLLM([
            Decision(calls=()),
            Decision(calls=(ToolCall('query_records', {'query': '发烧多久了'}, 'c2'),)),
            Decision(calls=()),
        ])
        result = make_agent(llm).run('宝宝发烧怎么办')
        self.assertEqual(result.text, 'stub')
        self.assertEqual(llm.seen[0], ('list_guide_pages', 'read_guide_page'))
        self.assertEqual(llm.seen[1], ALL_TOOLS)

    def test_open_scope_does_not_waste_an_extra_call(self):
        llm = RecordingLLM([Decision(calls=())])
        result = make_agent(llm).run('好的')
        self.assertEqual(result.status, 'refused')
        self.assertEqual(len(llm.seen), 1)

    def test_system_prompt_never_names_a_hidden_tool(self):
        # system 里点名一个看不见的工具，模型就会去调它，然后被预检整批拒绝。
        for name in ALL_TOOLS:
            self.assertNotIn(name, SYSTEM_PROMPT)


class NarrowViewPayoffTests(unittest.TestCase):
    def test_single_tool_subset_costs_a_fraction_of_the_full_list(self):
        registry = build_registry()
        full = schema_tokens(registry)
        self.assertGreater(full, 350)
        for name in ALL_TOOLS:
            with self.subTest(tool=name):
                self.assertLess(schema_tokens(registry, only=(name,)), full * 0.5)

    def test_unknown_names_cannot_widen_the_view(self):
        registry = build_registry()
        self.assertEqual(registry.schemas(only=frozenset({'commit_record'})), [])
        # 视图只能收窄，不能借名字放宽 kind 边界。
        self.assertEqual(registry.schemas(only=frozenset({'query_records'}), allowed=frozenset({'commit'})), [])

    def test_1152_budget_gets_the_recent_turns_back(self):
        registry = build_registry()
        system = estimate_text(SYSTEM_PROMPT)
        history = four_turns()
        history_tokens = estimate_messages(history)

        def level_for(fixed: int) -> tuple[str, int]:
            plan = Budget(total=1152).plan(fixed=fixed, current=30, history=history_tokens)
            return plan.level, compress(history, plan).kept_turns

        open_level, open_kept = level_for(system + schema_tokens(registry))
        guide_tools = ('list_guide_pages', 'read_guide_page')
        narrow_level, narrow_kept = level_for(system + schema_tokens(registry, only=guide_tools))
        self.assertEqual((open_level, open_kept), ('recent_only', 0))
        self.assertEqual((narrow_level, narrow_kept), ('full', HISTORY_TURNS))


class AgentContextTests(unittest.TestCase):
    """把路由与预算真正接进 agent 之后的形状：历史进来了、被压过，且不会静默超窗。"""

    def test_history_reaches_the_model_and_gets_compressed(self):
        llm = RecordingLLM([Decision(calls=())])
        history = four_turns() * 15      # 60 轮
        # 本用例验证首轮拼装。工具扩容后的预算复核由工具循环用例覆盖。
        result = make_agent(llm, Budget(total=1024)).run('今天喝了多少奶', history=history, max_turns=1)
        self.assertEqual(len(llm.messages), 1)
        sent = llm.messages[0]
        self.assertGreater(len(sent), 2)
        self.assertLess(len(sent), len(history) + 2)     # 历史被压过
        self.assertEqual(sent[0]['role'], 'system')
        self.assertEqual(sent[-1], {'role': 'user', 'content': '今天喝了多少奶'})
        self.assertEqual(result.status, 'refused')

    def test_without_history_the_request_stays_two_messages(self):
        llm = RecordingLLM([Decision(calls=())])
        make_agent(llm).run('今天喝了多少奶')
        self.assertEqual(len(llm.messages[0]), 2)

    def test_impossible_budget_is_rejected_before_any_model_call(self):
        llm = RecordingLLM([Decision(calls=())])
        result = make_agent(llm, Budget(total=512, reserve_output=511)).run('今天喝了多少奶')
        self.assertEqual((result.status, result.error), ('rejected', 'context_over_budget'))
        self.assertEqual(llm.seen, [])

    def test_cli_keeps_control_commands_out_of_history(self):
        # 控制命令不携带事实，进历史只会占掉最近 4 轮的名额；带内容的更正仍要进。
        from app.agent_cli import keep_in_history
        for text in ('确认', '/确认', '取消', '/取消', '撤销', '/草稿', '取消。'):
            with self.subTest(text=text):
                self.assertFalse(keep_in_history(text))
        for text in ('今天喝了多少奶', '/更正：喂了120毫升', '生成周报'):
            with self.subTest(text=text):
                self.assertTrue(keep_in_history(text))


if __name__ == '__main__':
    unittest.main()
