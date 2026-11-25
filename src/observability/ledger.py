"""小型本地 span 账本；用固定事件名和数值白名单，禁止序列化 GraphState。"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from time import perf_counter_ns
from typing import Callable, Iterator
from uuid import uuid4

from langgraph.errors import GraphInterrupt

NAMES = frozenset({
    "handle_turn", "resume_confirmation", "accept_input", "load_context", "classify_intent", "plan_route",
    "propose_record", "review_draft", "confirm_draft", "persist_record", "query_records", "generate_weekly_report",
    "retrieve_guidance", "consult_health_advisor", "refuse_without_evidence", "compose_reply", "emit_run_summary",
    "list_records", "summarize_records", "save_record", "discover_read", "deepseek_json", "deepseek_tool_proposal",
})
_CURRENT: ContextVar["RunTrace | None"] = ContextVar("run_trace", default=None)
_PARENT: ContextVar[int | None] = ContextVar("parent_span", default=None)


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
    try:
        yield trace
    finally:
        _PARENT.reset(parent)
        _CURRENT.reset(current)


class Span:
    __slots__ = ("_event",)

    def __init__(self, event: dict | None = None):
        self._event = event

    def status(self, status: str) -> None:
        if self._event is not None and status in {"ok", "error", "clarify", "refused", "cancelled", "interrupted"}:
            self._event["status"] = status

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
    if name not in NAMES or layer not in {"entry", "graph", "mcp", "model"}:
        raise ValueError("unknown trace event")
    event = {"id": len(trace.spans) + 1, "parent": _PARENT.get(), "layer": layer, "name": name, "status": "ok"}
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
            "cancelled": "cancelled", "error": "error"}.get(result.get("status"), "ok")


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
