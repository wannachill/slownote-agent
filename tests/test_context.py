"""上下文工程：token 上界估算、关键事实抽取、预算分配与历史压缩的可断言边界。"""

import json
import re
import unittest

from context.budget import (
    DEFAULT_RESERVE_OUTPUT,
    DEFAULT_TOTAL,
    MIN_HISTORY_TOKENS,
    Budget,
    BudgetExceeded,
    Plan,
)
from context.compact import (
    KEEP_RECENT_TURNS,
    MIN_SUMMARY_TOKENS,
    SUMMARY_PREFIX,
    compress,
)
from context.estimate import MESSAGE_OVERHEAD, estimate_messages, estimate_text
from context.facts import (
    Fact,
    extract_facts,
    missing,
    retention,
    retention_ratio,
)
from context.pipeline import assemble

TOOLS = [{'type': 'function', 'function': {'name': 'query_records', 'description': '查询本地记录统计。',
                                           'parameters': {'type': 'object', 'properties': {}, 'required': []}}}]


class EstimateTextTests(unittest.TestCase):
    def test_empty_text_costs_nothing(self):
        self.assertEqual(estimate_text(""), 0)

    def test_cjk_counts_one_token_per_char(self):
        # 1 token/字是刻意高估，不是真实分词结果。
        self.assertEqual(estimate_text("喂奶"), 2)
        self.assertEqual(estimate_text("宝宝今天喝了奶粉"), 8)

    def test_ascii_rounds_up_per_four_chars(self):
        self.assertEqual(estimate_text("abcd"), 1)
        self.assertEqual(estimate_text("abcde"), 2)
        self.assertEqual(estimate_text("a"), 1)

    def test_mixed_text_sums_both_parts(self):
        # 「喂」「次」两个汉字 + 一个 ASCII 数字 → 2 + ceil(1/4)
        self.assertEqual(estimate_text("喂3次"), 3)

    def test_growth_never_reduces_estimate(self):
        text = "宝宝今天喝了120ml奶粉，睡眠3小时"
        previous = 0
        for end in range(len(text) + 1):
            current = estimate_text(text[:end])
            self.assertGreaterEqual(current, previous)
            previous = current

    def test_punctuation_is_charged_not_ignored(self):
        # 标点与空白也占 token；漏算会让预算在长对话里失真。
        self.assertGreater(estimate_text("。，、"), 0)


class EstimateMessagesTests(unittest.TestCase):
    def test_each_message_carries_structure_overhead(self):
        messages = [{"role": "system", "content": "喂奶"}, {"role": "user", "content": "abcd"}]
        self.assertEqual(estimate_messages(messages), 2 * MESSAGE_OVERHEAD + 2 + 1)

    def test_tool_call_arguments_are_counted(self):
        arguments = '{"baby_id":"demo"}'
        messages = [{
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "query_records", "arguments": arguments}}],
        }]
        expected = (MESSAGE_OVERHEAD + MESSAGE_OVERHEAD
                    + estimate_text("query_records") + estimate_text(arguments))
        self.assertEqual(estimate_messages(messages), expected)

    def test_empty_messages_is_zero(self):
        self.assertEqual(estimate_messages([]), 0)


class QuantityFactTests(unittest.TestCase):
    def test_arabic_quantity_with_unit(self):
        self.assertIn(Fact("quantity", "120ml"), extract_facts("喝了120ml"))

    def test_equivalent_unit_spellings_collapse(self):
        # 系统枚举用 mL；「毫升」必须归一到同一个值，否则等价事实会被判丢失。
        self.assertEqual(extract_facts("喝了120毫升"), extract_facts("喝了120mL"))

    def test_chinese_numerals_are_supported(self):
        self.assertIn(Fact("quantity", "2次"), extract_facts("喂了两次"))
        self.assertIn(Fact("quantity", "0.5h"), extract_facts("睡了半小时"))

    def test_multi_char_chinese_numeral_is_skipped_not_misread(self):
        # 「三十天」整段不抽：抽成「10天」比不抽更危险。
        self.assertNotIn(Fact("quantity", "10天"), extract_facts("已经三十天了"))

    def test_longest_unit_wins(self):
        self.assertIn(Fact("quantity", "3kg"), extract_facts("体重3公斤"))
        self.assertNotIn(Fact("quantity", "3斤"), extract_facts("体重3公斤"))


class TimeFactTests(unittest.TestCase):
    def test_relative_day_and_part_of_day(self):
        facts = extract_facts("昨天晚上睡得晚")
        self.assertIn(Fact("time", "昨天"), facts)
        self.assertIn(Fact("time", "晚上"), facts)

    def test_chinese_date_normalizes(self):
        self.assertIn(Fact("time", "11-29"), extract_facts("11月29日那天"))

    def test_iso_date_and_clock_are_kept_verbatim(self):
        facts = extract_facts("2026-11-29 08:30")
        self.assertIn(Fact("time", "2026-11-29"), facts)
        self.assertIn(Fact("time", "08:30"), facts)


class CategoryAndHedgeTests(unittest.TestCase):
    def test_record_category_is_detected(self):
        facts = extract_facts("换尿布之后又喂奶")
        self.assertIn(Fact("category", "换尿布"), facts)
        self.assertIn(Fact("category", "喂奶"), facts)

    def test_spoken_category_without_object_is_detected(self):
        # 真实语料是「喂了150ml」「睡了3小时」，不是「喂奶」「睡觉」。
        facts = extract_facts("刚才喂了150ml，后来睡了3小时")
        self.assertIn(Fact("category", "喂"), facts)
        self.assertIn(Fact("category", "睡"), facts)

    def test_longer_category_word_suppresses_shorter_one(self):
        facts = extract_facts("喂奶了")
        self.assertIn(Fact("category", "喂奶"), facts)
        self.assertNotIn(Fact("category", "喂"), facts)

    def test_hedge_is_a_fact_not_filler(self):
        # 丢掉「好像」等于把「可能 120ml」变成「120ml」，这是事实扭曲。
        facts = extract_facts("好像喝了120ml")
        self.assertIn(Fact("hedge", "好像"), facts)
        self.assertIn(Fact("quantity", "120ml"), facts)

    def test_hedge_variants_normalize_to_one_value(self):
        # 「不太确定」与「不确定」是同一种态度，不该因为多了个「太」被判丢失。
        self.assertEqual(extract_facts("不太确定"), extract_facts("不确定"))
        self.assertIn(Fact("hedge", "不确定"), extract_facts("不太确定要不要去医院"))

    def test_negation_is_separate_from_hedge(self):
        # 「好像 120ml」与「没有 120ml」语义相反，合并会掩盖其中一类的丢失。
        facts = extract_facts("好像没有喂奶")
        self.assertIn(Fact("hedge", "好像"), facts)
        self.assertIn(Fact("negation", "没有"), facts)
        self.assertNotIn(Fact("hedge", "没有"), facts)

    def test_negation_longest_match_does_not_double_count(self):
        facts = extract_facts("今天没有喂奶")
        self.assertIn(Fact("negation", "没有"), facts)
        self.assertNotIn(Fact("negation", "没"), facts)

    def test_plain_chat_yields_no_facts(self):
        self.assertEqual(extract_facts("你好呀"), [])
        self.assertEqual(extract_facts(""), [])

    def test_duplicate_facts_collapse(self):
        facts = extract_facts("喝了120ml，又喝了120ml")
        self.assertEqual([f for f in facts if f.kind == "quantity"], [Fact("quantity", "120ml")])


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.before = extract_facts("昨天喂奶120ml，好像睡了3小时")

    def test_full_retention(self):
        kept, total = retention(self.before, extract_facts("昨天喂奶120ml，好像睡了3小时"))
        self.assertEqual(kept, total)
        self.assertEqual(retention_ratio(self.before, extract_facts("昨天喂奶120ml，好像睡了3小时")), 1.0)

    def test_partial_retention_counts_exactly(self):
        after = extract_facts("昨天喂奶120ml")
        kept, total = retention(self.before, after)
        self.assertEqual(kept, 3)    # 昨天 / 喂奶 / 120ml
        self.assertEqual(total, len(self.before))
        self.assertAlmostEqual(retention_ratio(self.before, after), 3 / len(self.before))

    def test_missing_lists_lost_facts(self):
        lost = missing(self.before, extract_facts("昨天喂奶120ml"))
        self.assertIn(Fact("quantity", "3h"), lost)
        self.assertIn(Fact("hedge", "好像"), lost)

    def test_empty_before_is_full_score(self):
        # 压缩前没有事实可丢，不算失败。
        self.assertEqual(retention([], extract_facts("随便")), (0, 0))
        self.assertEqual(retention_ratio([], extract_facts("随便")), 1.0)

    def test_synonym_replacement_counts_as_loss(self):
        # 刻意保守：宁可误报丢失，也不放过真丢失。
        before = extract_facts("睡觉前换尿布")
        after = extract_facts("睡眠前换尿布")
        self.assertIn(Fact("category", "睡觉"), missing(before, after))


class BudgetTests(unittest.TestCase):
    def test_defaults_match_the_agreed_policy(self):
        budget = Budget()
        self.assertEqual((budget.total, budget.reserve_output), (DEFAULT_TOTAL, DEFAULT_RESERVE_OUTPUT))
        self.assertEqual(budget.input_ceiling, DEFAULT_TOTAL - DEFAULT_RESERVE_OUTPUT)

    def test_rejects_invalid_configuration(self):
        for kwargs in ({"total": 100}, {"total": 4096, "reserve_output": 0},
                       {"total": 4096, "reserve_output": 4096}, {"total": -1},
                       {"total": 4096.0}, {"total": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Budget(**kwargs)

    def test_full_when_history_fits(self):
        plan = Budget().plan(fixed=800, current=100, history=2000)
        self.assertEqual(plan.level, "full")
        self.assertEqual(plan.history_allowance, 2684)
        self.assertEqual(plan.headroom, 684)

    def test_compact_when_summary_is_still_worth_it(self):
        plan = Budget().plan(fixed=800, current=100, history=4000)
        self.assertEqual(plan.level, "compact")
        # 非 full 级别不假装有富余：额度已让给压缩。
        self.assertEqual(plan.headroom, 0)

    def test_recent_only_when_allowance_below_summary_floor(self):
        plan = Budget().plan(fixed=3550, current=0, history=100)
        self.assertLess(plan.history_allowance, MIN_HISTORY_TOKENS)
        self.assertEqual(plan.level, "recent_only")

    def test_minimal_when_no_allowance_left(self):
        plan = Budget().plan(fixed=3584, current=0, history=100)
        self.assertEqual(plan.level, "minimal")
        self.assertEqual(plan.history_allowance, 0)

    def test_zero_history_is_full_even_without_allowance(self):
        plan = Budget().plan(fixed=3584, current=0, history=0)
        self.assertEqual(plan.level, "full")
        self.assertEqual(plan.headroom, 0)

    def test_hard_constraints_overrun_raises_without_leaking_text(self):
        with self.assertRaises(BudgetExceeded) as caught:
            Budget().plan(fixed=3600, current=0, history=100)
        self.assertEqual(caught.exception.reason, "fixed_and_current")
        self.assertEqual((caught.exception.used, caught.exception.limit), (3600, 3584))
        # 诊断消息只含整数，供日志使用。
        self.assertIn("3600", str(caught.exception))
        self.assertNotIn("宝", str(caught.exception))

    def test_rejects_negative_segment_sizes(self):
        with self.assertRaises(ValueError):
            Budget().plan(fixed=-1, current=0, history=0)

    def test_enforce_returns_measured_usage(self):
        self.assertEqual(Budget().enforce([{"role": "user", "content": "宝" * 100}]), 104)

    def test_enforce_catches_what_plan_could_not_see(self):
        # plan 只约束历史额度；拼装若插入了额外内容，出口必须拦住。
        with self.assertRaises(BudgetExceeded) as caught:
            Budget().enforce([{"role": "user", "content": "宝" * 3600}])
        self.assertEqual(caught.exception.reason, "assembled")


def synthetic_session(turns: int = 60) -> list[dict]:
    """60 轮合成会话：真实 5 轮只有 136 token，触不到压缩线，只能用长会话验分级。

    每轮带独立数值（喂奶量随天数变化），这样「哪一轮的事实被留下」可以说清楚。
    """
    history: list[dict] = []
    for day in range(1, turns + 1):
        history.append({
            "role": "user",
            "content": (
                f"第{day}天记录：宝宝今天喂了{day * 10}ml奶粉，上午睡了2小时，"
                "下午换尿布3次，精神状态还可以，就是晚上有点哭闹。"
            ),
        })
        history.append({
            "role": "assistant",
            "content": f"已记下第{day}天：奶粉{day * 10}ml，睡眠2小时。",
        })
    return history


def history_text(messages: list[dict]) -> str:
    return "\n".join(str(message.get("content") or "") for message in messages)


def assert_tools_paired(case: unittest.TestCase, messages: list[dict]) -> None:
    """任何 tool 消息都必须有同 id 的前置 assistant tool_calls，否则请求会被打回。"""
    seen: set[str] = set()
    for message in messages:
        for call in message.get("tool_calls") or ():
            seen.add(call["id"])
        if message.get("role") == "tool":
            case.assertIn(message["tool_call_id"], seen)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.session = synthetic_session()
        self.budget = Budget()
        self.plan = self.budget.plan(
            fixed=461, current=30, history=estimate_messages(self.session)
        )
        self.result = compress(self.session, self.plan)

    def test_long_session_actually_reaches_compact(self):
        # 前提校验：如果这里不是 compact，后面的断言都在验证错误的分支。
        self.assertEqual(self.plan.level, "compact")
        self.assertGreater(estimate_messages(self.session), self.plan.history_allowance)
        self.assertEqual(self.result.level, "compact")

    def test_result_fits_the_allowance(self):
        self.assertLessEqual(self.result.after_tokens, self.plan.history_allowance)
        self.assertGreater(self.result.before_tokens, self.result.after_tokens)

    def test_recent_turns_stay_verbatim(self):
        # 摘要句与原句同构，所以不能拿子串判断「原文还在不在」，要逐条对齐。
        users = [message["content"] for message in self.result.messages if message.get("role") == "user"]
        expected = [
            message["content"]
            for message in self.session[-KEEP_RECENT_TURNS * 2:]
            if message.get("role") == "user"
        ]
        self.assertEqual(users, expected)

    def test_summary_only_quotes_original_sentences(self):
        # 抽取式的核心性质：摘要不引入原文没有的字。
        source = history_text(self.session)
        quoted = re.findall(r"[^。！？；]+[。！？；]?", self.result.summary)
        self.assertTrue(quoted)
        for sentence in quoted:
            self.assertIn(sentence.strip(), source)

    def test_summary_does_not_invent_facts(self):
        before = {fact.key for fact in self.result.facts_before}
        for fact in extract_facts(self.result.summary):
            self.assertIn(fact.key, before)

    def test_facts_survive_partially_and_losses_are_listed(self):
        ratio = self.result.retention
        self.assertGreater(ratio, 0.1)
        self.assertLess(ratio, 1.0)
        report = self.result.report()
        self.assertEqual(report["facts_kept"] + len(self.result.lost), len(self.result.facts_before))
        self.assertAlmostEqual(report["retention"], round(ratio, 3))

    def test_report_is_text_free(self):
        report = self.result.report()
        self.assertTrue(all(isinstance(value, (int, float, str)) for value in report.values()))
        self.assertNotIn("宝宝", str(report))

    def test_turn_accounting_adds_up(self):
        report = self.result.report()
        self.assertEqual(
            report["kept_turns"] + report["candidate_turns"] + report["dropped_turns"],
            len(self.session) // 2,
        )
        self.assertEqual(report["kept_turns"], KEEP_RECENT_TURNS)

    def test_summary_does_not_overclaim_how_many_turns_it_covers(self):
        # 「56 轮参与抽取」不等于「56 轮被保留」：实际只塞下几十句，必须能看出差距。
        report = self.result.report()
        self.assertEqual(report["candidate_turns"], len(self.session) // 2 - KEEP_RECENT_TURNS)
        self.assertGreater(report["summary_sentences"], 0)
        self.assertLess(report["summary_sentences"], report["candidate_turns"])
        self.assertEqual(self.result.summary_sentences, report["summary_sentences"])

    def test_tool_messages_never_become_orphans(self):
        def turn(day: int) -> list[dict]:
            return [
                {"role": "user", "content": f"第{day}天喂了多少，帮我查一下记录"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"c{day}", "type": "function",
                     "function": {"name": "query_records", "arguments": f'{{"days": {day}}}'}}
                ]},
                {"role": "tool", "tool_call_id": f"c{day}", "content": f'{{"records": [{day * 10}]}}'},
            ]
        history = [message for day in range(1, 41) for message in turn(day)]
        plan = self.budget.plan(fixed=461, current=30, history=estimate_messages(history))
        result = compress(history, plan)
        assert_tools_paired(self, result.messages)

    def test_verbatim_echo_does_not_take_extra_space(self):
        # 助手逐字复述用户的话时，同一句不该被选两次（去冗余按事实精确匹配，
        # 所以这里必须逐字相同，改写过的复述按 facts 的保守口径仍算新事实）。
        history = [
            message
            for day in range(1, 81)
            for message in (
                {"role": "user", "content": f"第{day}天喂了{day * 10}ml奶粉。"},
                {"role": "assistant", "content": f"第{day}天喂了{day * 10}ml奶粉。"},
            )
        ]
        plan = Budget(total=2048).plan(fixed=461, current=30, history=estimate_messages(history))
        self.assertEqual(plan.level, "compact")
        result = compress(history, plan)
        quoted = re.findall(r"[^。！？；]+[。！？；]?", result.summary)
        self.assertTrue(quoted)
        self.assertEqual(len(quoted), len(set(quoted)))

    def test_does_not_mutate_input(self):
        snapshot = [dict(message) for message in self.session]
        compress(self.session, self.plan)
        self.assertEqual(self.session, snapshot)

    def test_deterministic(self):
        again = compress(self.session, self.plan)
        self.assertEqual(again.messages, self.result.messages)
        self.assertEqual(again.summary, self.result.summary)


class CompressionLevelTests(unittest.TestCase):
    def setUp(self):
        self.budget = Budget()

    def test_full_returns_history_untouched(self):
        history = synthetic_session(3)
        plan = self.budget.plan(fixed=461, current=30, history=estimate_messages(history))
        self.assertEqual(plan.level, "full")
        result = compress(history, plan)
        self.assertEqual(result.messages, history)
        self.assertEqual((result.level, result.summary), ("full", ""))
        self.assertEqual(result.saved_tokens, 0)

    def test_empty_history_is_full(self):
        plan = self.budget.plan(fixed=461, current=30, history=0)
        result = compress([], plan)
        self.assertEqual((result.messages, result.level), ([], "full"))

    def test_minimal_drops_everything(self):
        plan = self.budget.plan(fixed=3584, current=0, history=100)
        result = compress(synthetic_session(5), plan)
        self.assertEqual((result.messages, result.level), ([], "minimal"))
        self.assertEqual(result.dropped_turns, 5)
        self.assertEqual(result.retention, 0.0)

    def test_recent_only_keeps_no_summary(self):
        history = [
            {"role": "user", "content": f"第{day}天喂了{day * 10}ml"}
            if day % 2
            else {"role": "assistant", "content": "好的，已记录。"}
            for day in range(1, 21)
        ]
        plan = self.budget.plan(fixed=3550, current=0, history=estimate_messages(history))
        self.assertEqual(plan.level, "recent_only")
        result = compress(history, plan)
        self.assertEqual((result.level, result.summary), ("recent_only", ""))
        self.assertLess(result.kept_turns, KEEP_RECENT_TURNS)
        self.assertLessEqual(result.after_tokens, plan.history_allowance)

    def test_compact_degrades_when_summary_room_is_too_small(self):
        # compact 是预算给的上限，不是承诺：中间段连一句摘要都放不下时如实降级。
        history = synthetic_session(20)
        plan = self.budget.plan(fixed=461, current=0, history=estimate_messages(history))
        tight = type(plan)(  # 同一份 Plan，把额度压到摘要门槛以下
            total=plan.total, reserved_output=plan.reserved_output, fixed=plan.fixed,
            current=plan.current, history=plan.history,
            history_allowance=KEEP_RECENT_TURNS * 10 + MIN_SUMMARY_TOKENS - 1,
            level="compact",
        )
        result = compress(history, tight)
        self.assertLessEqual(result.after_tokens, tight.history_allowance)
        self.assertEqual((result.level, result.summary), ("recent_only", ""))
        self.assertLess(result.kept_turns, KEEP_RECENT_TURNS)

    def test_tighter_budget_keeps_less(self):
        history = synthetic_session(60)
        default = compress(history, Budget().plan(fixed=461, current=30,
                                                 history=estimate_messages(history)))
        tight = compress(history, Budget(total=2048).plan(fixed=461, current=30,
                                                         history=estimate_messages(history)))
        self.assertLess(tight.after_tokens, default.after_tokens)
        self.assertGreater(tight.after_tokens, 0)

    def test_rejects_bad_keep_recent(self):
        history = synthetic_session(10)
        plan = self.budget.plan(fixed=461, current=30, history=estimate_messages(history))
        for value in (0, -1, 2.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compress(history, plan, keep_recent=value)


class CompressionInvariantTests(unittest.TestCase):
    def test_never_compresses_history_that_fits(self):
        # Plan 可能是外部构造的（级别说 compact 但额度够）：按实测走，多裁一刀是白丢信息。
        history = synthetic_session(5)
        tokens = estimate_messages(history)
        plan = Plan(total=DEFAULT_TOTAL, reserved_output=DEFAULT_RESERVE_OUTPUT, fixed=0,
                    current=0, history=tokens, history_allowance=tokens + 100, level="compact")
        result = compress(history, plan)
        self.assertEqual(result.messages, history)
        self.assertEqual((result.level, result.saved_tokens), ("full", 0))

    def test_facts_are_extracted_per_message_not_per_blob(self):
        # 拼成一整段抽事实时，「睡眠」会吞掉「睡」，让 before 少一条、摘要显得捏造。
        history = [
            {"role": "user", "content": "上午睡了2小时。"},
            {"role": "assistant", "content": "已记下：睡眠2小时。"},
        ] * 10
        plan = Budget().plan(fixed=461, current=0, history=estimate_messages(history))
        result = compress(history, plan)
        categories = {fact.value for fact in result.facts_before if fact.kind == "category"}
        self.assertIn("睡", categories)
        self.assertIn("睡眠", categories)

    def test_allowance_sweep_never_breaks_the_invariant(self):
        history = synthetic_session(30)
        tokens = estimate_messages(history)
        for fixed in range(0, 3600, 50):
            with self.subTest(fixed=fixed):
                try:
                    plan = Budget().plan(fixed=fixed, current=0, history=tokens)
                except BudgetExceeded:
                    continue
                result = compress(history, plan)
                self.assertLessEqual(result.after_tokens, plan.history_allowance)
                self.assertEqual(
                    result.kept_turns + result.candidate_turns + result.dropped_turns, 30
                )
                assert_tools_paired(self, result.messages)
                if result.level == "compact":
                    self.assertGreater(result.summary_sentences, 0)
                if result.level == "recent_only":
                    self.assertEqual(result.summary, "")


class PipelineTests(unittest.TestCase):
    SYSTEM = '你是本地育儿记录助手。'
    TEXT = '今天喝了多少奶'

    def assemble(self, history, *, budget=None, system=None, text=None):
        return assemble(system=system or self.SYSTEM, tools=TOOLS, history=history,
                        user_text=text or self.TEXT, budget=budget)

    def test_order_is_stable_then_recent_then_current(self):
        result = self.assemble(synthetic_session(30), budget=Budget(total=2048))
        self.assertEqual((result.messages[0]['role'], result.messages[0]['content']),
                         ('system', self.SYSTEM))
        self.assertEqual(result.messages[1]['role'], 'system')   # 摘要紧跟 system
        self.assertTrue(result.messages[1]['content'].startswith(SUMMARY_PREFIX))
        self.assertEqual(result.messages[-1], {'role': 'user', 'content': self.TEXT})
        self.assertEqual(result.level, 'compact')

    def test_empty_history_keeps_two_messages(self):
        result = self.assemble([])
        self.assertEqual(len(result.messages), 2)
        self.assertEqual((result.level, result.history), ('full', 0))

    def test_fixed_is_computed_from_system_and_tools(self):
        result = self.assemble([])
        expected = estimate_messages([result.messages[0]]) + estimate_text(json.dumps(TOOLS, ensure_ascii=False))
        self.assertEqual(result.fixed, expected)
        self.assertEqual(result.current, estimate_messages([{'role': 'user', 'content': self.TEXT}]))

    def test_assembled_request_fits_the_ceiling(self):
        budget = Budget(total=2048)
        result = self.assemble(synthetic_session(60), budget=budget)
        self.assertLessEqual(result.used, budget.input_ceiling)
        schema_tokens = estimate_text(json.dumps(TOOLS, ensure_ascii=False))
        self.assertEqual(result.used, estimate_messages(result.messages) + schema_tokens)
        self.assertLess(len(result.messages), len(synthetic_session(60)))

    def test_current_input_is_never_trimmed(self):
        result = self.assemble(synthetic_session(40), budget=Budget(total=1024), text='宝' * 80)
        self.assertEqual(result.messages[-1]['content'], '宝' * 80)

    def test_hard_constraints_that_do_not_fit_raise(self):
        with self.assertRaises(BudgetExceeded):
            self.assemble([], system='宝' * 4000)

    def test_report_is_integer_only(self):
        report = self.assemble(synthetic_session(30), budget=Budget(total=2048)).report()
        self.assertEqual(set(report), {'level', 'summary_source', 'fixed', 'current', 'history',
                                       'history_after', 'used', 'kept_turns', 'summary_sentences'})
        self.assertNotIn('宝', str(report))

    def test_deterministic(self):
        first = self.assemble(synthetic_session(30), budget=Budget(total=2048))
        second = self.assemble(synthetic_session(30), budget=Budget(total=2048))
        self.assertEqual(first.messages, second.messages)


if __name__ == "__main__":
    unittest.main()
