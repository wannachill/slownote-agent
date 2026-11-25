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
QUERY = re.compile(
    r"(?:帮我)?(?:查(?:一下)?)?(?P<window>今天|昨天|最近7天|最近七天)(?:宝宝)?"
    r"(?:记录了多少奶量|(?:一共|总共)?喝了多少(?:奶|毫升)?|(?:的)?(?:总)?奶量(?:是多少)?)"
)
QUESTION = re.compile(r"(?:宝宝)?喝奶(太少|太多|不够)怎么办")


def normalize(text: str, *, query: bool = False) -> str:
    """只裁剪首尾和常见排版空格，不去掉句中标点或否定词。"""
    cleaned = unicodedata.normalize("NFKC", text).lower().strip()
    cleaned = re.sub(r"[ \t]+", "", cleaned)
    return cleaned.rstrip("。.!?" if query else "。.!！")


def explicit_amount(text: str) -> int | None:
    hit = FEEDING.fullmatch(normalize(text))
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


def validate_draft(draft: RecordDraft) -> DraftReview:
    """仅支持整数 mL 的立即喂养记录。1–500 是 demo 写入护栏，不是医学区间。"""
    if set(draft) != {"kind", "occurred_at", "value", "unit"} or draft.get("kind") != "feeding" or draft.get("unit") != "mL":
        return {"status": "reject", "reasons": ["阶段 2 只支持填写整数毫升的单次喂养。"]}
    time_value = draft["occurred_at"]
    if not isinstance(time_value, datetime) or time_value.utcoffset() is None:
        return {"status": "reject", "reasons": ["记录时间须包含时区。"]}
    amount = draft.get("value")
    if type(amount) is not int:
        return {"status": "reject", "reasons": ["请明确提供整数毫升数。"]}
    if not 1 <= amount <= 500:
        return {"status": "clarify", "reasons": ["这个数值超出本演示允许的单次记录范围（1–500 mL）。是否说错了数量或单位？未写入。"]}
    return {"status": "pass", "reasons": []}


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
        "preview": f"宝宝：{baby_id}｜喂养｜{draft['value']} mL｜{time_text}（按本条输入时间）。尚未写入。",
    }
