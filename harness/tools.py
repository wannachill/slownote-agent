"""模型负责选择能力；宿主身份及执行权限不进入模型的参数 schema。"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Literal

from langsmith import tracing_context

from rag import KnowledgeInvoker
from src.agents.health_advisor import HealthAdvisor
from src.graph.state import RecordDraft
from src.observability.ledger import HARNESS_TOOLS, span, status_from_result

LOGGER = logging.getLogger(__name__)
ToolKind = Literal['read', 'proposal', 'commit', 'undo']
MODEL_KINDS = frozenset({'read', 'proposal'})


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    code: str = 'ok'


@dataclass(frozen=True)
class ToolContext:
    baby_id: str
    now: datetime
    text: str = ''
    turn_id: str = ''
    approved_draft: RecordDraft | None = None
    profile_version: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., ToolResult]
    kind: ToolKind = 'read'


def _valid(value: Any, schema: dict) -> bool:
    """仅实现本项目工具使用的 schema 子集；bool 不算 JSON 数字。"""
    kind = schema['type']
    if kind == 'object':
        if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
            return False
        properties = schema.get('properties', {})
        return (set(schema.get('required', ())) <= value.keys()
                and (schema.get('additionalProperties', False) or value.keys() <= properties.keys())
                and all(_valid(v, properties[k]) for k, v in value.items() if k in properties))
    if kind == 'string':
        ok = isinstance(value, str)
    elif kind == 'integer':
        ok = type(value) is int
    elif kind == 'number':
        ok = type(value) is int or (type(value) is float and math.isfinite(value))
    else:
        return False
    if not ok:
        return False
    if 'enum' not in schema:
        return True
    if kind in {'integer', 'number'}:
        return any(type(option) in {int, float} and value == option for option in schema['enum'])
    return value in schema['enum']

class ToolRegistry:
    """同一权限既过滤展示，也检查实际执行；未知键不会静默消失。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError('duplicate tool')
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def schemas(self, *, allowed: frozenset[ToolKind] = MODEL_KINDS,
                only: frozenset[str] | None = None) -> list[dict[str, Any]]:
        """模型可见的工具 schema。

        `allowed` 是安全边界（按 kind），`only` 是本轮视图（按名字，来自路由）。
        两者是「并且」关系：视图只能在已授权范围内收窄，不能借视图放宽权限。
        """
        return [{'type': 'function', 'function': {'name': spec.name, 'description': spec.description,
                                                'parameters': spec.parameters}}
                for spec in self._tools.values()
                if spec.kind in allowed and (only is None or spec.name in only)]

    def call(self, name: str, arguments: Any, *, context: ToolContext,
             allowed: frozenset[ToolKind] = MODEL_KINDS) -> ToolResult:
        event_name = name if name in HARNESS_TOOLS and self.get(name) is not None else 'unknown_tool'
        with span(event_name, 'tool') as event:
            result = self._call(name, arguments, context=context, allowed=allowed)
            event.code(result.code)
            if not result.ok:
                event.status('error')
            elif result.code == 'no_evidence':
                event.status('refused')
            return result

    def _call(self, name: str, arguments: Any, *, context: ToolContext, allowed: frozenset[ToolKind]) -> ToolResult:
        spec = self.get(name)
        if spec is None or spec.kind not in allowed:
            return ToolResult(False, '本轮未授权调用该工具。', code='not_allowed')
        with span('harness_tool_validate', 'harness') as validation:
            if not _valid(arguments, spec.parameters):
                validation.status('error')
                validation.code('invalid_arguments')
                return ToolResult(False, '工具参数未通过 schema 校验（必填项、类型、枚举或未知字段）。',
                                  code='invalid_arguments')
            validation.code('ok')
        try:
            return spec.handler(context, **arguments)
        except Exception:
            # 不输出异常正文、参数、工具结果或宝宝身份。
            LOGGER.warning('harness.tool_failed tool=%s', spec.name if spec.name in HARNESS_TOOLS else 'unknown_tool')
            return ToolResult(False, '本地工具执行失败，未能完成操作。', code='tool_failed')


def object_schema(properties: dict, *required: str) -> dict:
    return {'type': 'object', 'additionalProperties': False, 'properties': properties, 'required': list(required)}


def draft_schema() -> dict[str, Any]:
    return object_schema({
        'kind': {'type': 'string', 'enum': ['feeding', 'growth', 'diary', 'custom']},
        'value': {'type': 'number', 'description': '原话中数量；喂养只接受明确的整数毫升'},
        'unit': {'type': 'string', 'enum': ['mL', 'kg', 'cm']},
        'note': {'type': 'string', 'description': '记录的原文内容'},
    }, 'kind')


def build_default_registry(*, reader: Callable[..., ToolResult], weekly_report: Callable[..., ToolResult],
                           invoker: KnowledgeInvoker | None = None, advisor: HealthAdvisor,
                           propose_fn: Callable[..., ToolResult], commit_fn: Callable[..., ToolResult],
                           undo_fn: Callable[..., ToolResult],
                           get_invoker: Callable[[], KnowledgeInvoker | None] | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    string, integer = {'type': 'string'}, {'type': 'integer'}

    def retrieve_guide(ctx: ToolContext, question: str) -> ToolResult:
        guide = get_invoker() if get_invoker is not None else invoker
        if guide is None:
            return ToolResult(False, '本地指南暂不可用。', code='guides_unavailable')
        # 以本轮原话检索：模型不能把无依据的问题改写成一条已知问法。
        outcome = guide.invoke(ctx.text)
        if outcome.status == 'unavailable':
            return ToolResult(False, '本地指南暂不可用。', code='guides_unavailable')
        # 顾问只拿候选证据；不注入主 Agent 工具、会话、画像或记录库。
        evidence = outcome.evidence()
        if evidence:
            # 顾问使用 LangGraph；显式关闭它的远程 tracing，避免继承外部开关。
            with span('guide_advisor', 'harness') as event, tracing_context(enabled=False):
                advice = advisor.answer(ctx.text, evidence)
                event.status(status_from_result(advice))
            if advice['status'] == 'error':
                return ToolResult(False, '指南顾问暂不可用。', code='guide_advisor_unavailable')
            evidence = advice.get('evidence', [])
        if not evidence:
            return ToolResult(True, '本地指南没有足够依据回答这个问题。', code='no_evidence')
        lines = [f"[{i}] {e['locator']}：{e['excerpt']}" for i, e in enumerate(evidence, 1)]
        return ToolResult(True, '\n'.join(lines) + '\n\n以上为本地整理的指南摘要，不作个体化健康判断。',
                          {'evidence': evidence}, code='grounded')

    for spec in (
        ToolSpec('query_records', '查询本地记录统计。', object_schema({'query': string, 'days': integer}, 'query'), reader),
        ToolSpec('retrieve_guide', '按用户本轮原话检索本地指南与出处；question 传用户原话。', object_schema({'question': string}, 'question'), retrieve_guide),
        ToolSpec('weekly_report', '生成最近七个已结束的北京时间自然日喂养周报。', object_schema({}), weekly_report),
        ToolSpec('propose_record', '提出草稿，不写库；数量、单位及文字必须来自原话。',
                 draft_schema(), propose_fn, 'proposal'),
        ToolSpec('commit_record', '执行已批准的草稿。', object_schema({'draft_version': string}, 'draft_version'),
                 commit_fn, 'commit'),
        ToolSpec('undo_last', '撤销本会话同一宝宝最近尚未撤销的写入。', object_schema({}), undo_fn, 'undo'),
    ):
        reg.register(spec)
    return reg
