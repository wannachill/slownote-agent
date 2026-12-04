"""观察遮蔽与工具返回截断：结构不能坏、标量不能改、省不回来就如实报错。"""

import json
import unittest
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from context.budget import Budget
from context.estimate import estimate_messages, estimate_text
from context.observe import (KEEP_OBSERVATIONS, OBSERVATION_TOKENS, clip_payload, clip_text,
                             mask_observations)
from harness.agent import AutonomousAgent, Decision, ToolCall
from harness.tools import ToolRegistry, ToolResult, build_default_registry

NOW = datetime(2026, 1, 5, 4, 0, tzinfo=UTC)
QUESTION = '今天喝了多少奶'

CJK = '宝宝今天喝了一百二十毫升，上午睡了两个小时，下午出门晒太阳。'
ASCII = 'the quick brown fox jumps over the lazy dog and keeps running for a while. '


def fat_registry(scale: int = 60) -> ToolRegistry:
    """一个会返回长列表的读工具：现在的 query_records 只回一行统计，压不出这个形状。"""
    def reader(ctx, query, days=1) -> ToolResult:
        return ToolResult(True, CJK * scale,
                          {'count': scale, 'total_ml': 120,
                           'items': [{'id': index, 'note': CJK[:20]} for index in range(scale)]})

    def stub(*args, **kwargs) -> ToolResult:
        return ToolResult(True, 'stub')

    return build_default_registry(reader=reader, weekly_report=stub, invoker=None, advisor=MagicMock(),
                                  propose_fn=stub, commit_fn=stub, undo_fn=stub)


def small_registry() -> ToolRegistry:
    def stub(*args, **kwargs) -> ToolResult:
        return ToolResult(True, '共 3 次喂养，合计 360 mL（窗口 1 天）。', {'count': 3, 'total_ml': 360})

    return build_default_registry(reader=stub, weekly_report=stub, invoker=None, advisor=MagicMock(),
                                  propose_fn=stub, commit_fn=stub, undo_fn=stub)


class LoopLLM:
    """前 `calls` 轮都调读工具，之后空决策——模拟「查了又查」的工具循环。"""

    retry_on_tool_error = False

    def __init__(self, calls: int = 6) -> None:
        self.calls = calls
        self.used = 0
        self.messages: list[list[dict]] = []
        self.schema_tokens: list[int] = []

    def request_sizes(self) -> list[int]:
        return [estimate_messages(messages) + schema_tokens
                for messages, schema_tokens in zip(self.messages, self.schema_tokens, strict=True)]

    def decide(self, messages, tools):
        self.messages.append([dict(message) for message in messages])
        self.schema_tokens.append(estimate_text(json.dumps(tools, ensure_ascii=False)) if tools else 0)
        if self.used >= self.calls:
            return Decision(calls=())
        self.used += 1
        return Decision(calls=(ToolCall('query_records', {'query': QUESTION}, f'call-{self.used}'),))


def run_agent(*, registry: ToolRegistry, llm: LoopLLM, total: int, reserve: int, max_turns: int = 6):
    agent = AutonomousAgent(llm=llm, registry=registry, clock=lambda: NOW, can_undo=lambda baby: False,
                            context_budget=Budget(total=total, reserve_output=reserve))
    return agent.run(QUESTION, max_turns=max_turns)


def observations(messages) -> list[dict]:
    return [message for message in messages if message.get('role') == 'tool']


class ClipTextTests(unittest.TestCase):
    def test_short_text_is_untouched(self):
        text, omitted = clip_text('喂了120ml', max_tokens=64)
        self.assertEqual((text, omitted), ('喂了120ml', 0))

    def test_long_text_keeps_both_ends_and_says_how_much_is_missing(self):
        text = CJK * 20
        clipped, omitted = clip_text(text, max_tokens=64)
        marker = f'…[已省略 {omitted} 个字符]…'
        self.assertLessEqual(estimate_text(clipped), 64)
        self.assertTrue(clipped.startswith(text[:10]))
        self.assertTrue(clipped.endswith(text[-10:]))
        self.assertIn(marker, clipped)
        # 省略数与实际留下的一致：报告「少了多少」不能是拍脑袋的数字。
        self.assertEqual(len(clipped) - len(marker), len(text) - omitted)

    def test_result_never_exceeds_the_limit(self):
        text = CJK * 10 + ASCII * 10
        for limit in (16, 24, 32, 48, 64, 128, 320):
            with self.subTest(limit=limit):
                clipped, _ = clip_text(text, max_tokens=limit)
                self.assertLessEqual(estimate_text(clipped), limit)

    def test_empty_text(self):
        self.assertEqual(clip_text('', max_tokens=32), ('', 0))

    def test_invalid_limit_rejected(self):
        for limit in (0, -1, True, 12.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                clip_text(CJK, max_tokens=limit)

    def test_ascii_fits_in_far_more_characters_than_cjk(self):
        # 口径差异必须被尊重：同额度下 ASCII 能留下的字符数是 CJK 的四倍左右。
        ascii_kept = len(clip_text(ASCII * 20, max_tokens=64)[0])
        cjk_kept = len(clip_text(CJK * 20, max_tokens=64)[0])
        self.assertGreater(ascii_kept, cjk_kept)


class ClipPayloadTests(unittest.TestCase):
    def test_small_payload_is_not_marked(self):
        payload = {'ok': True, 'content': '共 3 次喂养。', 'count': 3}
        clip = clip_payload(payload)
        self.assertFalse(clip.clipped)
        self.assertEqual(clip.payload, payload)
        self.assertNotIn('truncated', clip.payload)

    def test_long_content_is_clipped_and_still_parses(self):
        clip = clip_payload({'ok': True, 'content': CJK * 60, 'count': 3})
        self.assertTrue(clip.clipped)
        self.assertTrue(clip.payload['truncated'])
        self.assertGreater(clip.payload['omitted_chars'], 0)
        self.assertLessEqual(clip.after, OBSERVATION_TOKENS)
        json.loads(json.dumps(clip.payload, ensure_ascii=False))    # 结构合法，模型能解析

    def test_scalars_survive_truncation(self):
        # 把 120 改写成别的数字，比丢掉更糟：模型会照着错数回答。
        clip = clip_payload({'ok': True, 'content': CJK * 60, 'count': 30, 'total_ml': 120})
        self.assertEqual(clip.payload['count'], 30)
        self.assertEqual(clip.payload['total_ml'], 120)
        self.assertIs(clip.payload['ok'], True)

    def test_long_list_drops_items_and_counts_them(self):
        payload = {'ok': True, 'content': 'x', 'items': [{'id': index, 'note': CJK} for index in range(40)]}
        clip = clip_payload(payload)
        self.assertTrue(clip.clipped)
        self.assertGreater(clip.payload['omitted_items'], 0)
        self.assertLess(len(clip.payload['items']), 40)
        self.assertEqual([item['id'] for item in clip.payload['items']],
                         list(range(len(clip.payload['items']))))    # 保的是前若干条，顺序不乱

    def test_every_shape_fits_the_limit(self):
        shapes = [
            {'ok': True, 'content': CJK * 80, 'count': 3},
            {'ok': True, 'content': 'x', 'items': [{'id': index, 'note': CJK} for index in range(30)]},
            {'ok': True, 'content': CJK * 40, 'items': [{'id': index, 'note': CJK} for index in range(30)]},
        ]
        for payload in shapes:
            with self.subTest(shape=len(payload)):
                clip = clip_payload(payload)
                self.assertLessEqual(clip.after, OBSERVATION_TOKENS)
                self.assertLess(clip.after, clip.before)
                json.loads(json.dumps(clip.payload, ensure_ascii=False))

    def test_wide_payload_falls_back_to_a_minimal_note(self):
        # 字段数过多（每个都不长）时不值得逐个削：只留 ok 与一句说明，并写明少了多少。
        payload = {'ok': True, **{f'k{index}': 'v' * 120 for index in range(30)}}
        clip = clip_payload(payload)
        self.assertLessEqual(clip.after, OBSERVATION_TOKENS)
        self.assertEqual(set(clip.payload), {'ok', 'truncated', 'omitted_chars', 'note'})
        self.assertEqual(clip.payload['omitted_chars'], clip.before)

    def test_invalid_limit_rejected(self):
        for limit in (0, -8, False):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                clip_payload({'ok': True}, max_tokens=limit)


def history(*sizes: int, fill: str = 'x') -> list[dict]:
    """构造一段带工具观测的消息序列；`sizes` 决定每条观测的长度。"""
    messages: list[dict] = [{'role': 'system', 'content': 'sys'}]
    for index, size in enumerate(sizes, 1):
        messages.append({'role': 'assistant', 'content': None,
                         'tool_calls': [{'id': f'c{index}', 'type': 'function',
                                         'function': {'name': 'query_records', 'arguments': '{}'}}]})
        messages.append({'role': 'tool', 'tool_call_id': f'c{index}', 'content': fill * size})
    return messages


class MaskTests(unittest.TestCase):
    def test_nothing_to_mask(self):
        result = mask_observations(history(200), keep=2)
        self.assertEqual(result.masked, 0)
        self.assertEqual(result.messages[-1]['content'], 'x' * 200)

    def test_only_stale_observations_are_masked(self):
        result = mask_observations(history(200, 200, 200), keep=2)
        self.assertEqual(result.masked, 1)
        contents = [message['content'] for message in observations(result.messages)]
        self.assertTrue(contents[0].startswith('【已省略 query_records 的返回：200 个字符】'))
        self.assertEqual(contents[1:], ['x' * 200, 'x' * 200])

    def test_structure_survives_masking(self):
        original = history(200, 200, 200)
        result = mask_observations(original, keep=2)
        self.assertEqual(len(result.messages), len(original))    # 一条都不删
        calls = {call['id'] for message in result.messages for call in message.get('tool_calls') or ()}
        answered = {message['tool_call_id'] for message in observations(result.messages)}
        self.assertEqual(calls, answered)    # 每个 tool 观测仍对应一条 assistant 调用

    def test_masking_is_idempotent(self):
        once = mask_observations(history(200, 200, 200), keep=2)
        twice = mask_observations(once.messages, keep=2)
        self.assertEqual(twice.masked, 0)
        self.assertEqual(twice.saved, 0)

    def test_keep_zero_masks_every_observation(self):
        result = mask_observations(history(80, 80, fill='宝'), keep=0)
        self.assertEqual(result.masked, 2)
        self.assertTrue(all(message['content'].startswith('【已省略 ') for message in observations(result.messages)))

    def test_keep_must_be_a_non_negative_integer(self):
        for keep in (-1, True, 1.5):
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                mask_observations(history(80), keep=keep)

    def test_saved_tokens_are_reported(self):
        result = mask_observations(history(300, 300, fill='宝'), keep=1)
        self.assertEqual(result.before - result.after, result.saved)
        self.assertGreater(result.saved, 200)

    def test_short_or_ascii_observation_is_left_alone(self):
        # 占位符本身要 30 来个 token：换掉一条 40 字符的观测只会更贵，那就不换。
        result = mask_observations(history(40, 200, 200), keep=2)
        self.assertEqual(result.masked, 0)
        self.assertEqual(result.saved, 0)


class AgentObservationTests(unittest.TestCase):
    def test_observation_is_clipped_before_it_reaches_the_model(self):
        llm = LoopLLM(calls=1)
        result = run_agent(registry=fat_registry(), llm=llm, total=4096, reserve=512)
        self.assertEqual(result.status, 'done')
        seen = observations(llm.messages[-1])[0]
        self.assertLessEqual(estimate_text(seen['content']), OBSERVATION_TOKENS)
        self.assertTrue(json.loads(seen['content'])['truncated'])
        # 截断只改模型看到的观测，不改回给用户的工具正文。
        self.assertGreater(len(result.text), OBSERVATION_TOKENS * 2)

    def test_requests_with_tool_schemas_are_sent_when_within_budget(self):
        ceiling = 600
        llm = LoopLLM(calls=2)
        result = run_agent(registry=small_registry(), llm=llm, total=ceiling + 100, reserve=100)
        self.assertEqual((result.status, len(llm.messages)), ('done', 3))
        self.assertGreater(llm.schema_tokens[1], llm.schema_tokens[0])
        for turn, used in enumerate(llm.request_sizes(), start=1):
            with self.subTest(turn=turn):
                self.assertLessEqual(used, ceiling)

    def test_stale_observations_are_masked_when_the_budget_runs_out(self):
        # 第四轮消息单独能放下，加上全量 schema 才需要遮蔽。
        ceiling = 1300
        llm = LoopLLM(calls=3)
        result = run_agent(registry=fat_registry(scale=30), llm=llm, total=ceiling + 100, reserve=100)
        self.assertEqual((result.status, len(llm.messages)), ('done', 4))
        last = observations(llm.messages[-1])
        self.assertEqual(len(last), KEEP_OBSERVATIONS + 1)
        self.assertTrue(last[0]['content'].startswith('【已省略 '))
        self.assertEqual(last[1], observations(llm.messages[-2])[1])
        self.assertLessEqual(max(llm.request_sizes()), ceiling)

    def test_over_budget_is_still_reported_when_masking_cannot_save_it(self):
        ceiling = 1200
        llm = LoopLLM(calls=3)
        with patch('harness.agent.mask_observations', wraps=mask_observations) as mask:
            result = run_agent(registry=fat_registry(scale=30), llm=llm, total=ceiling + 100, reserve=100)
        self.assertEqual((result.status, result.error), ('rejected', 'context_over_budget'))
        self.assertEqual(len(llm.messages), 3)
        self.assertLessEqual(max(llm.request_sizes()), ceiling)
        mask.assert_called_once()
        attempted = mask_observations(*mask.call_args.args, **mask.call_args.kwargs)
        self.assertGreater(attempted.saved, 0)
        used = estimate_messages(attempted.messages)
        self.assertLessEqual(used, ceiling)
        self.assertGreater(used + llm.schema_tokens[-1], ceiling)

    def test_small_observations_are_never_touched(self):
        llm = LoopLLM(calls=2)
        result = run_agent(registry=small_registry(), llm=llm, total=4096, reserve=512)
        self.assertEqual(result.status, 'done')
        for seen in llm.messages[1:]:
            payload = json.loads(observations(seen)[0]['content'])
            self.assertNotIn('truncated', payload)
            self.assertEqual(payload['total_ml'], 360)


if __name__ == '__main__':
    unittest.main()
