"""阶段 3：输入、分类、知识检索、写前复核与明确确认。"""
import json
import sqlite3

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from rag.rerank import is_short_guide_topic
from src.agents.health_advisor import REFUSAL
from src.guardrails.policy import (
    OLD_DEFAULT, QUESTION, WEEKLY, build_preview, build_read_request, draft_label,
    explicit_amount, explicit_other_draft, normalize, other_query, read_window, should_clarify, validate_draft,
)
from src.models.deepseek import ModelResponseError
from src.skills.weekly_report import generate_weekly_report as weekly_report
from src.tools.mcp_client import LocalToolError
from src.tools.sqlite_feeding import RecordRejected

from .services import RuntimeServices
from .state import GraphState, Intent, TurnInput

MIN_CONFIDENCE = 0.75
MAX_TEXT_LENGTH = 300
HELP_TEXT = "还不能确定你的意思。可试：刚喝了 120 毫升、今天喝了多少奶，或生成周报。未写入。"
TOOL_ERRORS = (sqlite3.Error, RecordRejected, LocalToolError)
REFLECTION_PROMPT = (
    '你只做写前核对，不执行写入。对照用户原话与提议的类型、数量、单位或原文笔记。'
    '歧义、否定、疑问、数量不符或多笔回复 JSON {"consistent":false}；一致回复 {"consistent":true}。'
    '日记和自定义前缀后的内容是原文笔记；老样子的默认值由服务端另查。不要判断医学范围，不要修改草稿。'
)


def accept_input(state: GraphState) -> GraphState:
    """文字或已校对的转写；不把原始音频传给图。"""
    turn = state["turn"]
    if (turn["source"] not in {"text", "voice"} or not turn["baby_id"] or not turn["turn_id"]
        or not 0 < len(turn["text"].strip()) <= MAX_TEXT_LENGTH or turn["received_at"].utcoffset() is None):
        return {"result": {"status": "needs_clarification", "text": "请输入 1–300 字（语音请先核对转写）。未写入。"}}
    return {}


def load_context(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """仅‘老样子’读取画像；单次喂量不会改变默认值。"""
    turn = state["turn"]
    if "result" not in state and runtime.context.profiles and normalize(turn["text"]) in OLD_DEFAULT:
        try:
            profile = runtime.context.profiles.load(turn["baby_id"])
        except sqlite3.Error:
            return {"result": {"status": "error", "text": "无法读取默认奶量。未写入。"}}
        if profile:
            return {"profile": profile}
    return {}


def _rule_intent(turn: TurnInput) -> Intent | None:
    text = turn["text"]
    if explicit_amount(text) is not None or explicit_other_draft(turn) or normalize(text) in OLD_DEFAULT:
        return "record"
    if read_window(text) or normalize(text, query=True) in WEEKLY or other_query(text):
        return "query"
    question = normalize(text, query=True)
    if is_short_guide_topic(text) or QUESTION.fullmatch(question) or question.startswith("指南:") or any(
        word in question for word in ("辅食", "固体食物", "剩的奶", "剩的配方奶", "没喝完的奶", "瓶喂", "奶瓶喂")
    ):
        return "qa"
    return None


def classify_intent(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """模型失效时只用规则兜底；模型意见与规则冲突时反问。"""
    if "result" in state:
        return {}
    turn = state["turn"]
    rule = _rule_intent(turn)
    try:
        decision = runtime.context.model.classify(turn["text"])
    except ModelResponseError:
        decision = None
    if decision is None:
        return {"intent": {"intent": rule, "confidence": 1.0 if rule else 0.0, "source": "fallback"}}
    if rule and rule != decision["intent"]:
        return {"intent": {**decision, "intent": None}}
    return {"intent": decision}


def plan_route(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """低置信度反问；周报、查询和指南分走不同支路。"""
    intent = state.get("intent")
    if not intent or should_clarify(intent, min_confidence=MIN_CONFIDENCE):
        return {"route": "clarify"}
    turn = state["turn"]
    text = turn["text"]
    if intent["intent"] == "record":
        if explicit_amount(text) is not None or explicit_other_draft(turn) or normalize(text) in OLD_DEFAULT:
            return {"route": "write_record"}
    if intent["intent"] == "query":
        if normalize(text, query=True) in WEEKLY and runtime.context.read:
            return {"route": "weekly_report", "read_request": build_read_request(turn, "最近7天")}
        if window := read_window(text):
            return {"route": "query_records", "read_request": build_read_request(turn, window)}
        if kind := other_query(text):
            return {"route": "query_records", "read_request": {**build_read_request(turn, "今天"), "kind": kind}}
    if intent["intent"] == "qa":
        return {"route": "health_advisor"}
    return {"route": "clarify"}


def propose_record(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """奶量用 Function calling 提案；明确笔记保留原文；默认值必须经过用户保存。"""
    turn = state["turn"]
    text = turn["text"]
    if normalize(text) in OLD_DEFAULT:
        profile = state.get("profile")
        if not profile:
            return {"result": {"status": "needs_clarification", "text": "没有已确认的默认奶量。请明确输入本次毫升数；未写入。"}}
        return {"draft": {"kind": "feeding", "value": profile["confirmed_defaults"]["amount_ml"],
                          "unit": "mL", "occurred_at": turn["received_at"]}, "used_profile_version": profile["version"]}
    if draft := explicit_other_draft(turn):
        return {"draft": draft}
    try:
        proposal = runtime.context.model.propose_feeding(text)
    except ModelResponseError:
        return {"result": {"status": "error", "text": "没能获取有效的喂养参数。请重试；未写入。"}}
    amount = proposal.get("amount_ml")
    if set(proposal) != {"amount_ml"} or type(amount) is not int or amount != explicit_amount(text):
        return {"result": {"status": "needs_clarification", "text": "提取的数量与原话无法核对。请重述整数毫升数；未写入。"}}
    return {"draft": {"kind": "feeding", "value": amount, "unit": "mL", "occurred_at": turn["received_at"]}}


def review_draft(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """硬校验先于 LLM；模型只能阻断，不能改字段或放行异常值。"""
    draft = state.get("draft")
    if draft is None:
        return {"review": {"status": "reject", "reasons": []}}
    review = validate_draft(draft)
    if review["status"] != "pass":
        return {"review": review, "result": {"status": "needs_clarification", "text": " ".join(review["reasons"])}}
    if runtime.context.reflect:
        payload = json.dumps({"original": state["turn"]["text"], "proposal": draft_label(draft)}, ensure_ascii=False)
        try:
            verdict = runtime.context.reflect(REFLECTION_PROMPT, payload)
        except ModelResponseError:
            verdict = {}
        if set(verdict) != {"consistent"} or verdict["consistent"] is not True:
            message = "写前自检未通过。请核对原话后再试；未写入。"
            return {"review": {"status": "clarify", "reasons": [message]},
                    "result": {"status": "needs_clarification", "text": message}}
    pending = build_preview(state["turn"], draft)
    if "used_profile_version" in state:
        pending["preview"] += " 数量来自你保存的默认奶量。"
    return {"review": review, "pending_confirmation": pending}


def confirm_draft(state: GraphState) -> GraphState:
    """中断可重入；用户动作在服务端绑定会话和草稿版本。"""
    pending = state["pending_confirmation"]
    decision = interrupt(dict(pending))
    if not isinstance(decision, dict) or set(decision) != {"action", "draft_version"} or decision["draft_version"] != pending["draft_version"]:
        return {"result": {"status": "error", "text": "确认无效或草稿已更换；未写入。"}}
    if decision["action"] == "approve":
        return {"confirmation": {"action": "approve", "draft_version": pending["draft_version"]}}
    if decision["action"] == "revise":
        return {"result": {"status": "needs_clarification", "text": "已丢弃原草稿。请重新输入完整记录；未写入。"}}
    return {"result": {"status": "cancelled", "text": "已取消，未写入。"}}


def persist_record(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """唯一写节点。默认值冲突要求重新核对；同一版本重复执行仍只写一次。"""
    turn = state["turn"]
    try:
        if "used_profile_version" in state:
            profile = runtime.context.profiles.load(turn["baby_id"]) if runtime.context.profiles else None
            if not profile or profile["version"] != state["used_profile_version"]:
                return {"result": {"status": "needs_clarification", "text": "默认奶量在确认前已变更。请重新输入并核对；未写入。"}}
        writer = runtime.context.write or runtime.context.feeding
        row = writer.save_record(turn["baby_id"], state["draft"], turn_id=turn["turn_id"],
                                 confirmation_token=state["confirmation"]["draft_version"])
    except TOOL_ERRORS:
        return {"result": {"status": "error", "text": "无法完成本地写入，请先查询核对后再重试。"}}
    return {"result": {"status": "done", "text": f"已记录：{draft_label(row['draft'])}。", "record_id": row["record_id"]}}


def query_records(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """通过 MCP 查询或聚合，不让 LLM 代算或接触记录内容。"""
    turn, request = state["turn"], state["read_request"]
    window = read_window(turn["text"]) or "今天"
    try:
        read = runtime.context.read or runtime.context.feeding
        if request.get("kind") == "feeding" and runtime.context.read:
            stats = runtime.context.read.summarize_records(turn["baby_id"], request)
            count, total = stats["count"], stats["totals_by_unit"].get("mL", 0)
        else:
            rows = read.list_records(turn["baby_id"], request)
            if request.get("kind") != "feeding":
                lines = "\n".join(f"{row['draft']['occurred_at'].astimezone(turn['received_at'].tzinfo):%H:%M} · {draft_label(row['draft'])}" for row in rows[-10:])
                text = f"今天共 {len(rows)} 条记录（最多展示最近 10 条）。\n{lines}" if rows else "今天没有此类记录。"
                return {"result": {"status": "done", "text": text}}
            count, total = len(rows), sum(row["draft"]["value"] for row in rows)
    except TOOL_ERRORS:
        return {"result": {"status": "error", "text": "无法读取本地记录，请重试。"}}
    if not count:
        return {"result": {"status": "done", "text": f"{window}没有喂养记录，这不代表没有喂养。"}}
    return {"result": {"status": "done", "text": f"{window}共记录 {count} 次喂养，合计 {total:g} mL。"}}


def generate_weekly_report(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """独立只读技能，无需 LLM 即可输出可核对的数字。"""
    try:
        return {"result": weekly_report(runtime.context.read, state["turn"]["baby_id"], state["read_request"])}
    except TOOL_ERRORS:
        return {"result": {"status": "error", "text": "无法读取周报数据。"}}


def retrieve_guidance(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """拒绝诊断、给药及个体化问题；其它问题仍须过证据相关性门。"""
    text = state["turn"]["text"]
    question = normalize(text, query=True).removeprefix("指南:")
    if any(word in question for word in (
        "药", "剂量", "诊断", "早产", "过敏", "发烧", "发热", "窒息", "呛住", "呼吸困难", "几度",
    )):
        return {"evidence": []}
    if runtime.context.guide_search is None:
        return {"evidence": []}
    # 检索三态：设施故障与正常检索无证据不能互相冒充。
    outcome = runtime.context.guide_search(question)
    if outcome.status == "unavailable":
        return {"result": {"status": "error", "guide_status": "unavailable", "text": "本地指南暂不可用，请稍后重试。"}}
    if evidence := outcome.evidence():
        return {"evidence": evidence}
    return {"result": {"status": "refused", "guide_status": "no_evidence", "text": REFUSAL}}


def consult_health_advisor(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
    """独立子图只获得证据，不持有记录工具。"""
    advisor = runtime.context.advisor
    if advisor is None:
        return refuse_without_evidence(state)
    result = advisor.answer(state["turn"]["text"], state["evidence"])
    if runtime.context.guide_search:
        if result["status"] == "done" and result.get("evidence"):
            result["guide_status"] = "grounded"
        elif result["status"] == "refused":
            result["guide_status"] = "no_evidence"
        elif result["status"] == "error":
            result["guide_status"] = "unavailable"
    return {"result": result}


def refuse_without_evidence(state: GraphState) -> GraphState:
    return {"result": {"status": "refused", "text": REFUSAL}}


def compose_reply(state: GraphState) -> GraphState:
    """保留真实结果，失败或取消不能被语言模型改口成成功。"""
    return {} if "result" in state else {"result": {"status": "needs_clarification", "text": HELP_TEXT}}


def emit_run_summary(state: GraphState) -> GraphState:
    """结束标记；span 由运行入口或评估器捕获，涵盖中断与恢复。"""
    return {}
