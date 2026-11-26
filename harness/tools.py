"""工具注册表：把现有能力暴露为模型可调用的受限工具。

分级设计（关键安全边界）：
- 读工具（query_records / retrieve_guide / weekly_report / list_audit）：模型可自由调用。
- 写工具（propose_record）：模型只能产出「提案」，返回 draft_version 与预览；
  真正落库（commit_record）由 harness 在检测到用户确认意图后调用，并记审计。
模型永远拿不到 delete / 直接 save 工具。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from src.graph.state import RecordDraft


@dataclass(frozen=True)
class ToolResult:
    """工具执行结果：ok/error 显式区分，内容供模型继续推理。"""

    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., ToolResult]
    kind: str = "read"   # read | write | commit


class ToolRegistry:
    """按名称注册/发现工具；给模型生成 OpenAI function calling schema。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        spec = self.get(name)
        if spec is None:
            return ToolResult(False, f"未知工具：{name}")
        # 只保留该工具声明的参数：agent 会给所有工具统一注入 baby_id，
        # 不接受它的工具（如 retrieve_guide）应静默忽略而非报错。
        allowed = set(spec.parameters.get("properties", {}))
        filtered = {k: v for k, v in arguments.items() if k in allowed}
        try:
            return spec.handler(**filtered)
        except TypeError as exc:
            return ToolResult(False, f"工具 {name} 参数错误：{exc}")
        except Exception as exc:
            return ToolResult(False, f"工具 {name} 执行失败：{type(exc).__name__}")

    def schemas(self, *, include_commit: bool = False) -> list[dict[str, Any]]:
        """导出给模型的 tools 参数；commit 工具仅在需要时暴露。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
            if include_commit or spec.kind != "commit" or spec.name == "undo_last"
        ]

    def names(self) -> list[str]:
        return sorted(self._tools)


def draft_schema() -> dict[str, Any]:
    """记录提案的参数 schema；字段与 src.graph.state.RecordDraft 对齐。"""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "kind": {"type": "string", "enum": ["feeding", "growth", "diary", "custom"], "description": "记录类别"},
            "value": {"type": "number", "description": "数量值，如 120 毫升 / 3.5 公斤"},
            "unit": {"type": "string", "description": "单位，如 mL / kg / cm"},
            "note": {"type": "string", "description": "日记或自定义记录的原文内容"},
            "baby_id": {"type": "string", "description": "宝宝 ID，由 harness 自动注入"},
        },
        "required": ["kind"],
    }


def build_default_registry(
    *,
    reader: Any,
    invoker: Any,
    propose_fn: Callable[..., ToolResult],
    commit_fn: Callable[..., ToolResult],
) -> ToolRegistry:
    """构造默认工具集；依赖通过参数注入，便于测试替换。"""
    reg = ToolRegistry()

    def query_records(query: str, baby_id: str, days: int = 1) -> ToolResult:
        """只读聚合：从真实记录取数，不让模型代算。"""
        return reader(query=query, baby_id=baby_id, days=days)

    def retrieve_guide(question: str, min_score: float = 0.0) -> ToolResult:
        """RAG 知识召唤：返回带出处的证据；无证据时明确说明。"""
        result = invoker.invoke(question)
        evidence = result.evidence(min_score=min_score)
        if not evidence:
            return ToolResult(True, "本地指南没有足够依据回答这个问题。", {"evidence": []})
        lines = [f"[{i}] {e['locator']}：{e['excerpt']}" for i, e in enumerate(evidence, 1)]
        return ToolResult(True, "\n".join(lines), {"evidence": evidence})

    def weekly_report(baby_id: str, days: int = 7) -> ToolResult:
        """只读周报：按自然日聚合，标注漏记。"""
        return reader(query="生成周报", baby_id=baby_id, days=days)

    reg.register(ToolSpec(
        name="query_records",
        description="查询宝宝的喂养/成长记录统计。问「最近吃奶怎么样」时用这个。",
        parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "description": "用户的原始查询"},
                "baby_id": {"type": "string"},
                "days": {"type": "integer", "description": "查询天数，默认 1"},
            },
            "required": ["query", "baby_id"],
        },
        handler=query_records,
        kind="read",
    ))
    reg.register(ToolSpec(
        name="retrieve_guide",
        description="检索育儿指南并给出处。问育儿知识（如怎么加辅食）时用这个；回答必须基于返回证据。",
        parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "question": {"type": "string"},
                "min_score": {"type": "number", "description": "证据最低分，默认 0"},
            },
            "required": ["question"],
        },
        handler=retrieve_guide,
        kind="read",
    ))
    reg.register(ToolSpec(
        name="weekly_report",
        description="生成喂养周报，覆盖天数与漏记标注。",
        parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "baby_id": {"type": "string"},
                "days": {"type": "integer", "description": "默认 7"},
            },
            "required": ["baby_id"],
        },
        handler=weekly_report,
        kind="read",
    ))
    reg.register(ToolSpec(
        name="propose_record",
        description="提出一条记录草稿（不写库）。用户说要记喂养/成长/日记/自定义时用，返回预览和 draft_version。",
        parameters=draft_schema(),
        handler=lambda **kw: propose_fn(**kw),
        kind="write",
    ))
    reg.register(ToolSpec(
        name="commit_record",
        description="用已批准草稿的 draft_version 真正落库并记审计。仅在用户确认后调用。",
        parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "draft_version": {"type": "string"},
                "baby_id": {"type": "string"},
            },
            "required": ["draft_version", "baby_id"],
        },
        handler=lambda **kw: commit_fn(**kw),
        kind="commit",
    ))
    return reg
