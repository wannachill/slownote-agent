"""阶段 2 的文字闭环；周报、健康顾问、RAG 与 tracing 留在后续阶段。"""

import sqlite3
from typing import Literal

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from src.guardrails.policy import (
    QUESTION, build_preview, build_read_request, explicit_amount, normalize,
    read_window, should_clarify, validate_draft,
)
from src.models.deepseek import ModelResponseError
from src.tools.sqlite_feeding import RecordRejected

from .services import RuntimeServices
from .state import GraphState, Intent, RecordDraft, TurnResult

MIN_CONFIDENCE = 0.75
MAX_TEXT_LENGTH = 300
HELP_TEXT = "我还不能确定要记录还是查询。可试：‘刚喝了 120 毫升’或‘今天喝了多少奶？’。未写入。"


def _not_ready(node: str) -> GraphState:
    raise NotImplementedError(f"后续阶段实现：{node}")


def accept_input(state: GraphState) -> GraphState:
    """拒绝空串和过长输入后再访问模型；时间戳由本地运行入口提供。"""
    turn = state["turn"]
    if (
        turn["source"] != "text" or not turn["baby_id"] or not turn["turn_id"]
        or not 0 < len(turn["text"].strip()) <= MAX_TEXT_LENGTH
        or turn["received_at"].utcoffset() is None
    ):
        return {"result": {"status": "needs_clarification", "text": "请输入 1–300 字的记录或查询，不支持语音。未写入。"}}
    return {}


def load_context(state: GraphState) -> GraphState:
    """阶段 2 不从历史推断奶量；‘老样子’不会以空画像替代原话。"""
    return {}


def _rule_intent(text: str) -> Intent | None:
    if explicit_amount(text) is not None:
        return "record"
    if read_window(text) is not None:
        return "query"
    if QUESTION.fullmatch(normalize(text, query=True)):
        return "qa"
    return None


def classify_intent(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """LLM 分类不放行写入；服务不可用时只有完整白名单句式可兜底。"""
    if "result" in state:
        return {}
    text = state["turn"]["text"]
    rule = _rule_intent(text)
    try:
        decision = runtime.context.model.classify(text)
    except ModelResponseError:
        decision = None
    if decision is None:
        return {"intent": {"intent": rule, "confidence": 1.0 if rule else 0.0, "source": "fallback"}}
    if rule and rule != decision["intent"]:
        return {"intent": {**decision, "intent": None}}
    return {"intent": decision}


def plan_route(state: GraphState) -> GraphState:
    """阶段 2 只开放一种记录、一种查询；高分但没有明确信息时也反问。"""
    intent = state.get("intent")
    if not intent or should_clarify(intent, min_confidence=MIN_CONFIDENCE):
        return {"route": "clarify"}
    turn = state["turn"]
    if intent["intent"] == "record" and explicit_amount(turn["text"]) is not None:
        return {"route": "write_record"}
    if intent["intent"] == "query" and (window := read_window(turn["text"])):
        return {"route": "query_records", "read_request": build_read_request(turn, window)}
    if intent["intent"] == "qa":
        return {"route": "clarify", "result": {"status": "refused", "text": "本阶段只支持喂养记录与查询，育儿知识问答尚未开放。未写入。"}}
    return {"route": "clarify"}


def propose_record(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """Function calling 只提参数；服务端核对数量与原话，不信任模型生成的值。"""
    turn = state["turn"]
    try:
        proposal = runtime.context.model.propose_feeding(turn["text"])
    except ModelResponseError:
        return {"result": {"status": "error", "text": "没能获取有效的喂养参数。请重试；未写入。"}}
    amount = proposal.get("amount_ml")
    if set(proposal) != {"amount_ml"} or type(amount) is not int or amount != explicit_amount(turn["text"]):
        return {"result": {"status": "needs_clarification", "text": "提取的数量与原话无法核对。请重述整数毫升数；未写入。"}}
    draft: RecordDraft = {"kind": "feeding", "value": amount, "unit": "mL", "occurred_at": turn["received_at"]}
    return {"draft": draft}


def review_draft(state: GraphState) -> GraphState:
    """只在硬校验通过后生成回显，范围异常不会因输入‘确认’被放行。"""
    draft = state.get("draft")
    if draft is None:
        return {"review": {"status": "reject", "reasons": []}}
    review = validate_draft(draft)
    if review["status"] != "pass":
        return {"review": review, "result": {"status": "needs_clarification", "text": " ".join(review["reasons"])}}
    return {"review": review, "pending_confirmation": build_preview(state["turn"], draft)}


def confirm_draft(state: GraphState) -> GraphState:
    """interrupt 可重入；此前不做 I/O，恢复只接受应用层绑定过的用户动作。"""
    pending = state["pending_confirmation"]
    decision = interrupt(dict(pending))
    if not isinstance(decision, dict) or set(decision) != {"action", "draft_version"} or decision["draft_version"] != pending["draft_version"]:
        return {"result": {"status": "error", "text": "确认无效或草稿已更换；未写入。"}}
    action = decision["action"]
    if action == "approve":
        return {"confirmation": {"action": "approve", "draft_version": pending["draft_version"]}}
    if action == "revise":
        return {"result": {"status": "needs_clarification", "text": "已丢弃原草稿。请重新输入完整记录；未写入。"}}
    return {"result": {"status": "cancelled", "text": "已取消，未写入。"}}


def persist_record(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """唯一写入节点；与提参和中断分离，重放相同草稿也不会重复写入。"""
    turn = state["turn"]
    try:
        row = runtime.context.feeding.save_record(
            turn["baby_id"], state["draft"], turn_id=turn["turn_id"],
            confirmation_token=state["confirmation"]["draft_version"],
        )
    except (sqlite3.Error, RecordRejected):
        return {"result": {"status": "error", "text": "无法完成本地写入，请先查询核对后再重试。"}}
    return {"result": {"status": "done", "text": f"已记录：喂养 {row['draft']['value']} mL。", "record_id": row["record_id"]}}


def query_records(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """只读数据库，使用确定性加总，不把具体记录或结果发给模型。"""
    turn = state["turn"]
    window = read_window(turn["text"])
    try:
        rows = runtime.context.feeding.list_records(turn["baby_id"], state["read_request"])
    except (sqlite3.Error, RecordRejected):
        return {"result": {"status": "error", "text": "无法读取本地喂养记录。"}}
    if not rows:
        return {"result": {"status": "done", "text": f"{window}没有喂养记录，这不代表没有喂养。"}}
    total = sum(row["draft"]["value"] for row in rows)
    return {"result": {"status": "done", "text": f"{window}共记录 {len(rows)} 次喂养，合计 {total} mL。"}}


def generate_weekly_report(state: GraphState) -> GraphState:
    """周报把读取、聚合和撰写固化为只读技能；阶段 3 才开放。"""
    return _not_ready("generate_weekly_report")


def retrieve_guidance(state: GraphState) -> GraphState:
    """阶段 3：检索可引用指南，没有证据不跨入健康建议。"""
    return _not_ready("retrieve_guidance")


def consult_health_advisor(state: GraphState) -> GraphState:
    """阶段 3：独立提示词与只读白名单，不提供写工具。"""
    return _not_ready("consult_health_advisor")


def refuse_without_evidence(state: GraphState) -> GraphState:
    """不能用育儿记录或一般常识冒充指南证据。"""
    return {"result": {"status": "refused", "text": "本地指南没有可引用的证据，无法回答。"}}


def compose_reply(state: GraphState) -> GraphState:
    """保持确定性输出，不让生成模型把取消或失败改口成成功。"""
    if "result" in state:
        return {}
    result: TurnResult = {"status": "needs_clarification", "text": HELP_TEXT}
    return {"result": result}


def emit_run_summary(state: GraphState) -> GraphState:
    """阶段 4 接入脱敏账本；阶段 2 不启用远程追踪。"""
    return {}
