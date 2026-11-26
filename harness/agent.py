"""自主 Agent Loop：模型决定调用哪些工具、传什么参数、何时停止。

与工作流的核心区别（面试必讲）：
- 工作流：plan_route 用 if-else 写死「查询→query_records」「问答→rag」。
- Agent：把工具清单交给模型，模型在每一轮自主决定 next action；
  harness 只负责执行工具、回填结果、限制轮次，不预设路径。

多轮循环：model(thought + tool_calls) → execute tools → append results → model 再决策，
直到模型给出最终回答或达到 max_turns（防死循环烧 token）。

安全边界：
- commit_record 不出现在首轮工具清单，只有 propose_record 产生草稿后才暴露；
- 每次写入记审计、可撤销；
- 模型输出的工具参数一律经 registry 校验，异常不落到业务层。
"""

import json
import json as _json
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI

from .audit import AuditLog
from .tools import ToolRegistry, ToolResult

SYSTEM_PROMPT = """你是育儿记录助手。你可以自主决定使用工具来完成用户请求：
- 用户想记录喂养/成长/日记/自定义 → 先调 propose_record 生成草稿，展示预览，等用户说「确认/好/记下」再调 commit_record 落库。
- 用户问最近吃奶/长高情况 → 调 query_records 取真实数据统计；没有记录时说明「没有记录不代表没有喂养」。
- 用户问育儿知识 → 调 retrieve_guide，必须基于返回证据作答并标出处；没有证据就明确拒答，不要用常识补。
- 用户要周报 → 调 weekly_report。
- 用户要撤销/撤回 → 用 undo_last。
规则：不要臆造工具结果里没有的数字；不要在没有用户确认时调用 commit_record；
一次可以调用多个只读工具；得到足够信息后直接给出简洁中文回答，不要继续调工具。"""


class LLMClient(Protocol):
    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]: ...


class OpenAIClient:
    """OpenAI 兼容接口（DeepSeek）；把 tool_calls 解析成统一结构。"""

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client, self.model = client, model

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools if tools else None,   # type: ignore[arg-type]
            tool_choice="auto" if tools else None,  # type: ignore[arg-type]
            temperature=0,
            max_tokens=512,
            extra_body={"thinking": {"type": "disabled"}},
        )
        choice = response.choices[0]
        msg = choice.message
        calls = []
        for call in msg.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": call.function.name, "arguments": args, "id": call.id})
        return {
            "text": msg.content or "",
            "tool_calls": calls,
            "finish_reason": choice.finish_reason,
            "usage": getattr(response, "usage", None),
        }


class RuleClient:
    """离线演示：不用模型，按关键词选工具，保证无 key 也能跑通真实 loop。

    明确不冒充 LLM：它是确定性替身，用于演示 harness 机制与离线回归。
    """

    CONFIRM = ("确认", "确定", "记下", "批准", "好的", "好", "yes", "ok")

    def __init__(self) -> None:
        self._last_draft_version: str | None = None

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = str(m.get("content") or "")
                break
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        available = {t["function"]["name"] for t in tools}

        # 记录上一轮草稿版本：跨 run 记忆，使「确认」能单独成句
        for msg in tool_msgs:
            content = str(msg.get("content") or "")
            if "draft_version" in content:
                try:
                    self._last_draft_version = str(_json.loads(content).get("draft_version") or "")
                except Exception:
                    pass

        # 已有工具结果：根据工具类型决定收尾文案或继续调用 commit
        if tool_msgs:
            last = tool_msgs[-1]
            content = str(last.get("content") or "")
            if "draft_version" in content and any(w in user_text for w in self.CONFIRM):
                # 用户已确认且拿到草稿版本 → 继续提交（真正体现多轮 loop）
                import json as _json
                try:
                    data = _json.loads(content)
                    version = data.get("draft_version")
                except Exception:
                    version = None
                if version and "commit_record" in available:
                    return {"text": "", "tool_calls": [{
                        "name": "commit_record", "id": "rule-commit",
                        "arguments": {"draft_version": version, "baby_id": "default"},
                    }], "finish_reason": "tool_calls", "usage": None}
            # 否则把工具结果整理成回答并结束
            return {"text": self._summarize(content), "tool_calls": [], "finish_reason": "stop", "usage": None}

        # 从 harness 注入的 system 上下文读取待确认草稿版本
        for msg in messages:
            if msg.get("role") == "system" and "draft_version=" in str(msg.get("content") or ""):
                self._last_draft_version = str(msg["content"]).split("draft_version=", 1)[1].strip()

        # 首轮：按意图选工具
        if any(w in user_text for w in self.CONFIRM) and self._last_draft_version and "commit_record" in available:
            name, args = "commit_record", {"draft_version": self._last_draft_version}
        elif any(w in user_text for w in ("撤销", "撤回", "undo")):
            name, args = "undo_last", {}
        elif any(w in user_text for w in ("周报", "一周", "七天")):
            name, args = "weekly_report", {"days": 7}
        elif any(w in user_text for w in ("怎么", "指南", "辅食", "多大", "能不能")):
            name, args = "retrieve_guide", {"question": user_text}
        elif any(w in user_text for w in ("多少", "几次", "查", "记录")):
            name, args = "query_records", {"query": user_text, "days": 1}
        else:
            import re as _re
            m = _re.search(r"(\d+(?:\.\d+)?)\s*(毫升|ml|公斤|kg|厘米|cm)", user_text, _re.I)
            if m:
                raw = m.group(1)
                unit = {"毫升": "mL", "ml": "mL", "公斤": "kg", "千克": "kg", "kg": "kg", "厘米": "cm", "cm": "cm"}[m.group(2).lower()]
                kind = "growth" if unit in ("kg", "cm") else "feeding"
                # feeding 要求整数毫升；成长测量允许小数
                value: int | float = int(raw) if kind == "feeding" else float(raw)
                args: dict[str, Any] = {"kind": kind, "value": value, "unit": unit}
            else:
                import re as _re2
                note = _re2.sub(r"^(日记|自定义记录?)\s*[:：]?\s*", "", user_text)
                kind = "diary" if user_text.startswith("日记") else "custom"
                args = {"kind": kind, "note": note}
            name = "propose_record"
        if name not in available:
            return {"text": "当前没有可用工具处理这个请求。", "tool_calls": [], "finish_reason": "stop", "usage": None}
        return {"text": "", "tool_calls": [{"name": name, "arguments": args, "id": "rule-1"}],
                "finish_reason": "tool_calls", "usage": None}

    @staticmethod
    def _summarize(content: str) -> str:
        """把工具 JSON 结果转成简洁中文，避免把原始 JSON 直接给用户。"""
        import json as _json
        try:
            data = _json.loads(content)
        except Exception:
            return content[:400]
        if "evidence" in data and data["evidence"]:
            items = data["evidence"]
            lines = [f"[{i}] {e.get('locator','')}：{e.get('excerpt','')}" for i, e in enumerate(items, 1)]
            return "\n".join(lines) + "\n\n仅为一般指南信息，不作个体化健康判断。"
        if data.get("content"):
            return str(data["content"])
        return content[:400]


@dataclass
class AgentStep:
    """一轮决策的可观测记录；只含工具名与状态，不含宝宝原文。"""

    turn: int
    thought: str
    tool_calls: list[str]
    tool_results: list[str]
    finish_reason: str | None


@dataclass
class AgentResult:
    text: str
    steps: list[AgentStep] = field(default_factory=list)
    error: str | None = None


class AutonomousAgent:
    """通用 ReAct harness：模型自主选工具，多轮执行直到收敛。"""

    MAX_TURNS = 6

    def __init__(self, *, llm: LLMClient, registry: ToolRegistry, audit: AuditLog) -> None:
        self.llm, self.registry, self.audit = llm, registry, audit
        # 跨 run 保留待确认草稿：用户可能隔一轮才说「确认」
        self.pending_draft: str | None = None

    def run(self, user_text: str, *, baby_id: str = "default", max_turns: int | None = None) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        # 待确认草稿版本作为系统上下文注入：真实模型据此判断能否 commit；
        # RuleClient 也据此跨 run 记住草稿，避免重复 propose 覆盖。
        if self.pending_draft:
            messages.insert(1, {"role": "system", "content": f"当前待确认草稿 draft_version={self.pending_draft}"})
        steps: list[AgentStep] = []
        pending_draft = self.pending_draft
        limit = max_turns or self.MAX_TURNS

        for turn in range(1, limit + 1):
            pending_draft = self.pending_draft
            tools = self.registry.schemas(include_commit=pending_draft is not None)
            try:
                decision = self.llm.decide(messages, tools)
            except Exception as exc:
                return AgentResult("模型调用失败，请重试。", steps, error=f"{type(exc).__name__}")

            calls = decision.get("tool_calls") or []
            results: list[str] = []
            names: list[str] = []
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": decision.get("text") or "",
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                    for c in calls
                ],
            }
            messages.append(assistant_msg)

            for call in calls:
                name = call["name"]
                names.append(name)
                args = dict(call.get("arguments") or {})
                if "baby_id" not in args:
                    args["baby_id"] = baby_id
                result = self.registry.call(name, args)
                results.append(f"{name}: {'ok' if result.ok else 'error'} {result.content[:400]}")
                if name == "propose_record" and result.ok and result.data.get("draft_version"):
                    self.pending_draft = result.data["draft_version"]
                if name == "commit_record" and result.ok:
                    self.pending_draft = None
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"ok": result.ok, "content": result.content, **result.data}, ensure_ascii=False),
                })
            steps.append(AgentStep(turn, decision.get("text") or "", names, results, decision.get("finish_reason")))

            if not calls:
                return AgentResult(decision.get("text") or "（无回答）", steps)
            if decision.get("finish_reason") == "stop" and results and not self._needs_more(messages):
                # 模型已给出最终文本且无新工具意图
                if decision.get("text"):
                    return AgentResult(decision["text"], steps)

        return AgentResult("已达到最大工具轮次，请缩小问题范围后重试。", steps, error="max_turns")

    @staticmethod
    def _needs_more(messages: list[dict[str, Any]]) -> bool:
        """判断模型是否仍需继续：刚拿到工具结果且尚未给出总结时需要再跑一轮。"""
        if not messages:
            return False
        last = messages[-1]
        return last.get("role") == "tool"
