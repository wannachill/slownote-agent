"""模型负责选择能力；宿主身份及执行权限不进入模型的参数 schema。"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Literal

from langsmith import tracing_context

from rag.wiki import WikiGuide, section_evidence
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
                           guide: WikiGuide | None = None, advisor: HealthAdvisor,
                           propose_fn: Callable[..., ToolResult], commit_fn: Callable[..., ToolResult],
                           undo_fn: Callable[..., ToolResult],
                           get_guide: Callable[[], WikiGuide | None] | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    string, integer = {'type': 'string'}, {'type': 'integer'}

    def list_guide_pages(ctx: ToolContext) -> ToolResult:
        current_guide = get_guide() if get_guide is not None else guide
        if current_guide is None:
            return ToolResult(False, '本地指南暂不可用。', code='guides_unavailable')
        entries, index_missing = current_guide.list_entries(turn_id=ctx.turn_id)
        if index_missing:
            LOGGER.warning('harness.guide_index_missing')
        if not entries:
            return ToolResult(True, '本地指南目录为空。', code='no_evidence')
        content = '\n'.join(
            f"- [{entry.title}]({entry.path}) · `{entry.page_id}`：{entry.summary}（{entry.section_count} 节）"
            for entry in entries
        )
        return ToolResult(True, content)

    def read_guide_page(ctx: ToolContext, page_id: str, section: str | None = None) -> ToolResult:
        current_guide = get_guide() if get_guide is not None else guide
        if current_guide is None:
            return ToolResult(False, '本地指南暂不可用。', code='guides_unavailable')
        selection = current_guide.read_page(page_id, section, turn_id=ctx.turn_id)
        if selection is None:
            return ToolResult(False, '没有这个页面。', code='invalid_page')
        page, sections = selection
        if not current_guide.supports(ctx.text, page, sections):
            return ToolResult(True, '本地指南没有足够依据回答这个问题。', code='no_evidence')
        evidence = [section_evidence(page, item) for item in sections]
        # 顾问只拿本次问题和已读取的 Wiki 原文；不注入主 Agent 工具、会话、画像或记录库。
        with span('guide_advisor', 'harness') as event, tracing_context(enabled=False):
            advice = advisor.answer(ctx.text, evidence)
            event.status(status_from_result(advice))
        if advice['status'] == 'error':
            return ToolResult(False, '指南顾问暂不可用。', code='guide_advisor_unavailable')
        selected = advice.get('evidence', [])
        if advice['status'] != 'done' or not selected:
            return ToolResult(True, '本地指南没有足够依据回答这个问题。', code='no_evidence')
        lines = [f"[{i}] {item['locator']}：{item['excerpt']}" for i, item in enumerate(selected, 1)]
        content = '\n\n'.join(lines + ['以上为本地整理的指南原文，不作个体化健康判断。'])
        return ToolResult(True, content, {'evidence': selected}, code='grounded')

    for spec in (
        ToolSpec('query_records', '查询本地记录统计。', object_schema({'query': string, 'days': integer}, 'query'), reader),
        ToolSpec('list_guide_pages', '列出本地育儿指南目录。', object_schema({}), list_guide_pages),
        ToolSpec('read_guide_page', '从目录读取指定指南页面或章节，page_id 与 section 使用目录原值。',
                 object_schema({'page_id': string, 'section': string}, 'page_id'), read_guide_page),
        ToolSpec('weekly_report', '生成最近七个已结束的北京时间自然日喂养周报。', object_schema({}), weekly_report),
        ToolSpec('propose_record', '提出草稿，不写库；数量、单位及文字必须来自原话。',
                 draft_schema(), propose_fn, 'proposal'),
        ToolSpec('commit_record', '执行已批准的草稿。', object_schema({'draft_version': string}, 'draft_version'),
                 commit_fn, 'commit'),
        ToolSpec('undo_last', '撤销本会话同一宝宝最近尚未撤销的写入。', object_schema({}), undo_fn, 'undo'),
    ):
        reg.register(spec)
    return reg
