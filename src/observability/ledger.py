"""小型本地 span 账本；用固定事件名和数值白名单，禁止序列化 GraphState。"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from time import perf_counter_ns
from typing import Callable, Iterator
from uuid import uuid4

from langgraph.errors import GraphInterrupt

HARNESS_TOOLS = frozenset({'query_records', 'list_guide_pages', 'read_guide_page', 'weekly_report', 'propose_record', 'commit_record', 'undo_last'})
CODES = frozenset({
    'done', 'needs_confirmation', 'needs_clarification', 'refused', 'rejected', 'cancelled',
    'ok', 'not_allowed', 'invalid_arguments', 'tool_failed', 'invalid_window', 'draft_rejected', 'draft_mismatch',
    'not_approved', 'checkpoint_conflict', 'profile_conflict', 'no_undo', 'grounded', 'no_evidence', 'invalid_page',
    'guides_unavailable', 'guide_advisor_unavailable', 'draft_pending', 'profile_unavailable', 'no_profile_default',
    'invalid_profile', 'invalid_confirmation', 'repreview_required', 'no_pending', 'checkpoint_failed',
    'model_failed', 'ungrounded_response', 'tool_limit', 'max_turns', 'unknown', 'context_over_budget',
    'tool_budget', 'run_timeout',
    'route_selected', 'route_abstain', 'route_unavailable', 'advisor_fallback',
    'scope_write', 'scope_read', 'scope_report', 'scope_guide', 'scope_multi', 'scope_open',
    'empty_decision', 'full', 'compact', 'recent_only', 'minimal',
    # 摘要的来路：落盘命中后是延长、还是因为饱和/失效整段重算。只读 level 看不出区别，
    # 而「为什么这轮的摘要换了」正是排查上下文漂移时要回答的第一个问题。
    'compact_fresh', 'compact_extended', 'compact_reused',
    # 观测的体积处理：clipped 是产生时封顶，masked 是变旧后换占位符。两者都改模型看到的
    # 证据量，不记一笔就没法解释「模型为什么又调了一次同一个工具」。
    'obs_clipped', 'obs_masked',
})
NAMES = HARNESS_TOOLS | frozenset({
    'harness_turn', 'harness_confirm', 'harness_undo', 'harness_default', 'harness_rule', 'harness_decide',
    'harness_tool_gate', 'harness_tool_validate', 'harness_tool_feedback', 'unknown_tool', 'guide_advisor',
    'harness_completion',
    'harness_guide_fast_route', 'harness_tool_scope', 'harness_tool_scope_expand', 'harness_context',
    'harness_observation',
    "handle_turn", "resume_confirmation", "accept_input", "load_context", "classify_intent", "plan_route",
    "propose_record", "review_draft", "confirm_draft", "persist_record", "query_records", "generate_weekly_report",
    "retrieve_guidance", "consult_health_advisor", "advisor_selection", "refuse_without_evidence", "compose_reply", "emit_run_summary",
    "list_records", "summarize_records", "save_record", "discover_read", "deepseek_json", "deepseek_tool_proposal",
})
_CURRENT: ContextVar["RunTrace | None"] = ContextVar("run_trace", default=None)
_PARENT: ContextVar[int | None] = ContextVar("parent_span", default=None)
_ROUND: ContextVar[int | None] = ContextVar("decision_round", default=None)


@contextmanager
def decision_round(number: int) -> Iterator[None]:
    token = _ROUND.set(number if type(number) is int and 1 <= number <= 6 else None)
    try:
        yield
    finally:
        _ROUND.reset(token)


@dataclass
class RunTrace:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    spans: list[dict] = field(default_factory=list)
    # 仅在合成评估中注入：同步比较标签，回调数据永不进入日志导出。
    observe: Callable[[str, dict], None] | None = field(default=None, repr=False)

    def export(self) -> dict:
        return {"run_id": self.run_id, "spans": self.spans}


@contextmanager
def capture(*, observe: Callable[[str, dict], None] | None = None) -> Iterator[RunTrace]:
    trace = RunTrace(observe=observe)
    current = _CURRENT.set(trace)
    parent = _PARENT.set(None)
    round_token = _ROUND.set(None)
    try:
        yield trace
    finally:
        _ROUND.reset(round_token)
        _PARENT.reset(parent)
        _CURRENT.reset(current)


class Span:
    __slots__ = ("_event",)

    def __init__(self, event: dict | None = None):
        self._event = event

    def status(self, status: str) -> None:
        if self._event is not None and status in {"ok", "error", "clarify", "refused", "cancelled", "interrupted"}:
            self._event["status"] = status

    def code(self, code: str) -> None:
        if self._event is not None:
            self._event["code"] = code if code in CODES else "unknown"

    def usage(self, usage) -> None:
        if self._event is None or usage is None:
            return
        extra = getattr(usage, "model_extra", None) or {}
        tokens = {
            "input": getattr(usage, "prompt_tokens", None), "output": getattr(usage, "completion_tokens", None),
            "cached_input": extra.get("prompt_cache_hit_tokens"), "uncached_input": extra.get("prompt_cache_miss_tokens"),
        }
        self._event["tokens"] = {key: value for key, value in tokens.items() if type(value) is int and value >= 0}


@contextmanager
def span(name: str, layer: str) -> Iterator[Span]:
    trace = _CURRENT.get()
    if trace is None:
        yield Span()
        return
    if name not in NAMES or layer not in {"entry", "graph", "mcp", "model", "harness", "tool"}:
        raise ValueError("unknown trace event")
    event = {"id": len(trace.spans) + 1, "parent": _PARENT.get(), "layer": layer, "name": name, "status": "ok"}
    if (number := _ROUND.get()) is not None:
        event["round"] = number
    trace.spans.append(event)
    token = _PARENT.set(event["id"])
    start = perf_counter_ns()
    try:
        yield Span(event)
    except GraphInterrupt:
        event["status"] = "interrupted"
        raise
    except BaseException:
        event["status"] = "error"
        raise
    finally:
        event["duration_ms"] = round((perf_counter_ns() - start) / 1_000_000, 3)
        _PARENT.reset(token)


def observe_update(name: str, update: dict) -> None:
    trace = _CURRENT.get()
    if trace and trace.observe and name in {"classify_intent", "plan_route", "propose_record"}:
        trace.observe(name, update)


def status_from_result(result: dict) -> str:
    return {"needs_confirmation": "interrupted", "needs_clarification": "clarify", "refused": "refused",
            "cancelled": "cancelled", "error": "error", "rejected": "error"}.get(result.get("status"), "ok")


@dataclass(frozen=True)
class PriceRates:
    """显式输入 USD / 百万 token，并保留报价版本，不从代码猜实时价格。"""
    cached_input: Decimal
    uncached_input: Decimal
    output: Decimal
    version: str

    def __post_init__(self) -> None:
        if not self.version or any(not x.is_finite() or x < 0 for x in (self.cached_input, self.uncached_input, self.output)):
            raise ValueError("price rates require non-negative finite amounts and a version")


def usage_summary(spans: list[dict], rates: PriceRates | None = None) -> dict:
    calls = [item for item in spans if item["layer"] == "model"]
    keys = ("input", "output", "cached_input", "uncached_input")
    totals = {key: sum(call.get("tokens", {}).get(key, 0) for call in calls) for key in keys}
    complete = [call for call in calls if all(key in call.get("tokens", {}) for key in keys)
                and call["tokens"]["input"] == call["tokens"]["cached_input"] + call["tokens"]["uncached_input"]]
    cost = None
    if not calls:
        cost = "0"
    elif rates and len(complete) == len(calls):
        raw = sum((getattr(rates, key) * totals[key] for key in keys[1:]), Decimal(0))
        cost = format(raw / Decimal(1_000_000), "f")
    return {"requests": len(calls), "failed_requests": sum(call["status"] == "error" for call in calls),
            "complete_billing_usage": len(complete), "observed_tokens": totals,
            "estimated_model_cost_usd": cost, "price_version": rates.version if rates else None}
