"""阶段 2 的确定性护栏：歧义时多问一句，不能把模型置信度当作写入许可。"""

import hashlib
import json
import math
import re
import unicodedata
from datetime import UTC, datetime, time, timedelta

from src.graph.state import DraftReview, IntentDecision, PendingConfirmation, ReadRequest, RecordDraft, TurnInput

# 阶段 2 只认少量完整句式。不用子串匹配，避免误录“不用记”“他没喝”“如果喝”。
FEEDING = re.compile(
    r"(?:(?:帮我)?记录[:：]?)?(?:宝宝)?(?:刚刚|刚才|刚)?(?:喝了|喂了)"
    r"(?P<amount>-?[0-9]{1,6})(?:毫升|ml)(?:的)?(?:奶)?"
)
# 阶段 4 的口语覆盖：限定已发生的「这顿」和明确记账命令，不做模糊子串匹配。
FEEDING_INVERTED = re.compile(r"把(?:宝宝)?这顿(?P<amount>-?[0-9]{1,6})(?:毫升|ml)奶记一下")
QUERY = re.compile(
    r"(?:帮我)?(?:查(?:一下)?)?(?P<window>今天|昨天|最近7天|最近七天)(?:宝宝)?"
    r"(?:记录了多少奶量|奶喝了多少|(?:一共|总共)?喝了多少(?:奶|毫升)?|(?:的)?(?:总)?奶量(?:是多少)?)"
)
QUESTION = re.compile(r"(?:宝宝)?喝奶(太少|太多|不够)怎么办")


def normalize(text: str, *, query: bool = False) -> str:
    """只裁剪首尾和常见排版空格，不去掉句中标点或否定词。"""
    cleaned = unicodedata.normalize("NFKC", text).lower().strip()
    cleaned = re.sub(r"[ \t]+", "", cleaned)
    return cleaned.rstrip("。.!?" if query else "。.!！")


def explicit_amount(text: str) -> int | None:
    cleaned = normalize(text)
    hit = FEEDING.fullmatch(cleaned) or FEEDING_INVERTED.fullmatch(cleaned)
    return int(hit["amount"]) if hit else None


def read_window(text: str) -> str | None:
    hit = QUERY.fullmatch(normalize(text, query=True))
    return hit["window"] if hit else None


def build_read_request(turn: TurnInput, window: str) -> ReadRequest:
    """半开区间：昨天不混入今天零点记录；最近 7 天含今天和前 6 个自然日。"""
    local = turn["received_at"]
    today = local.date()
    lag = {"今天": 0, "昨天": 1, "最近7天": 6, "最近七天": 6}[window]
    first = datetime.combine(today - timedelta(days=lag), time.min, tzinfo=local.tzinfo)
    end_day = today if window == "昨天" else today + timedelta(days=1)
    end = datetime.combine(end_day, time.min, tzinfo=local.tzinfo)
    return {"kind": "feeding", "start_inclusive": first, "end_exclusive": end}


def should_clarify(decision: IntentDecision, *, min_confidence: float) -> bool:
    """阈值只初筛；即使模型高分，执行分支仍要求确定性证据。"""
    score = decision["confidence"]
    return decision["intent"] is None or not math.isfinite(score) or not min_confidence <= score <= 1


GROWTH = re.compile(r"(?:(?:帮我)?记录[:：]?)?(?:宝宝)?(?P<label>体重|身高)(?P<number>[0-9]{1,3}(?:\.[0-9]{1,2})?)(?P<unit>公斤|千克|kg|厘米|cm)")
NOTE = re.compile(r"^\s*(?P<label>日记|自定义(?:记录)?)\s*[:：]\s*(?P<note>[^\r\n]{1,200})\s*$")
OLD_DEFAULT = frozenset({"还是老样子", "喂养还是老样子", "喂奶还是老样子", "这次也按老样子喂奶"})
WEEKLY = frozenset({"生成周报", "生成喂养周报", "最近7天喂养周报", "最近七天喂养周报"})


def explicit_other_draft(turn: TurnInput) -> RecordDraft | None:
    """固定格式不需要模型猜字：身高、体重与带前缀的原文笔记。"""
    text = turn["text"]
    when = turn["received_at"]
    if hit := GROWTH.fullmatch(normalize(text)):
        unit = "kg" if hit["unit"] in {"公斤", "千克", "kg"} else "cm"
        if (hit["label"] == "体重") == (unit == "kg"):
            return {"kind": "growth", "occurred_at": when, "value": float(hit["number"]), "unit": unit}
    if hit := NOTE.fullmatch(text):
        return {"kind": "diary" if hit["label"] == "日记" else "custom", "occurred_at": when, "note": hit["note"].strip()}
    return None


def other_query(text: str) -> str | None:
    text = normalize(text, query=True)
    return {"今天的成长记录": "growth", "查今天的成长记录": "growth", "今天的日记": "diary",
            "查今天的日记": "diary", "今天的自定义记录": "custom", "查今天的自定义记录": "custom"}.get(text)


def validate_draft(draft: RecordDraft) -> DraftReview:
    """按类型检查结构、单位与演示数据范围；范围不是医学判断。"""
    def fail(reason: str, *, rejected: bool = False) -> DraftReview:
        return {"status": "reject" if rejected else "clarify", "reasons": [reason]}

    when = draft.get("occurred_at")
    if not isinstance(when, datetime) or when.utcoffset() is None:
        return fail("记录时间须包含时区。未写入。", rejected=True)
    kind = draft.get("kind")
    amount, unit, note = draft.get("value"), draft.get("unit"), draft.get("note")
    if kind in {"feeding", "growth"}:
        if set(draft) != {"kind", "occurred_at", "value", "unit"}:
            return fail("缺少数量或单位。未写入。", rejected=True)
        if kind == "feeding":
            if unit != "mL" or type(amount) is not int:
                return fail("请明确提供整数毫升数。未写入。", rejected=True)
            if not 1 <= amount <= 500:
                return fail("这个数值超出本演示允许的单次记录范围（1–500 mL）。是否说错了数量或单位？未写入。")
        else:
            max_value = {"kg": 60, "cm": 200}.get(unit)
            if max_value is None or type(amount) not in {int, float} or not 0 < amount <= max_value:
                return fail("成长记录数值或单位超出演示范围，请核对。未写入。")
    elif kind in {"diary", "custom"}:
        if set(draft) != {"kind", "occurred_at", "note"} or not isinstance(note, str) or not 0 < len(note.strip()) <= 200:
            return fail("请输入 1–200 字的内容。未写入。")
    else:
        return fail("不支持此类记录。未写入。", rejected=True)
    return {"status": "pass", "reasons": []}


def draft_label(draft: RecordDraft) -> str:
    names = {"feeding": "喂养", "growth": "成长", "diary": "日记", "custom": "自定义"}
    detail = draft.get("note") if "note" in draft else f"{draft['value']:g} {draft['unit']}"
    return f"{names[draft['kind']]}｜{detail}"


def draft_version(baby_id: str, turn_id: str, draft: RecordDraft) -> str:
    """版本绑定宝宝、请求与完整草稿；UTC 规范化，避免序列化/时区差异。"""
    payload = [baby_id, turn_id, {**draft, "occurred_at": draft["occurred_at"].astimezone(UTC).isoformat()}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_preview(turn: TurnInput, draft: RecordDraft) -> PendingConfirmation:
    """显示最终将写入的宝宝、类别、时间和数量。版本由服务端生成。"""
    baby_id, turn_id = turn["baby_id"], turn["turn_id"]
    # 命令行使用秒精度，回显和写库使用同一个确定性时间，不由 LLM 编造。
    time_text = draft["occurred_at"].isoformat(sep=" ", timespec="seconds")
    return {
        "turn_id": turn_id, "baby_id": baby_id, "draft_version": draft_version(baby_id, turn_id, draft),
        "preview": f"宝宝：{baby_id}｜{draft_label(draft)}｜{time_text}（按本条输入时间）。尚未写入。",
    }
