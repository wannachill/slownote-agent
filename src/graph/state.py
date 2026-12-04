"""五层通过共享状态交接；凭证、数据库连接和原始录音不进入状态。"""

from datetime import datetime
from typing import Literal, NotRequired, TypedDict

Intent = Literal["record", "query", "qa"]
Route = Literal["clarify", "write_record", "query_records", "weekly_report", "health_advisor"]
RecordKind = Literal["feeding", "growth", "diary", "custom"]


class TurnInput(TypedDict):
    """交互：语音仅将转写结果交给图，不把音频放进 checkpoint。"""

    turn_id: str
    baby_id: str
    text: str
    source: Literal["text", "voice"]
    received_at: datetime  # 携带时区，便于解释“刚才”和“昨晚”。


class IntentDecision(TypedDict):
    """认知：保留置信度和来源，便于区分模型误判与规则兜底。"""

    intent: Intent | None
    confidence: float
    source: Literal["rule", "llm", "fallback"]


class RecordDraft(TypedDict):
    """能力：记录提案不等于授权；服务端仍须校验类别、字段和单位。"""

    kind: RecordKind
    occurred_at: datetime
    value: NotRequired[float]
    unit: NotRequired[str]
    note: NotRequired[str]


class DraftReview(TypedDict):
    """认知：明确区分可确认、待澄清和禁止执行。"""

    status: Literal["pass", "clarify", "reject"]
    reasons: list[str]


class PendingConfirmation(TypedDict):
    """交互：确认必须绑定同会话、宝宝和确切草稿版本，禁止凭一句“好”直接授权。"""

    turn_id: str
    baby_id: str
    draft_version: str
    preview: str


class ConfirmationDecision(TypedDict):
    """交互：服务端将用户动作绑定到待确认草稿。"""

    action: Literal["approve", "revise", "cancel"]
    draft_version: str


class ReadRequest(TypedDict):
    """能力：时间窗口和类别作为受限参数，不允许模型生成 SQL。"""

    start_inclusive: datetime
    end_exclusive: datetime
    kind: NotRequired[RecordKind]


class RecordRow(TypedDict):
    """能力：业务记录与自然语言结论分开，方便核对。"""

    record_id: str
    draft: RecordDraft


class BabyProfile(TypedDict):
    """知识：仅使用用户明确保存且限定到当前宝宝的偏好。"""

    baby_id: str
    version: str
    confirmed_defaults: dict[str, str | float]


class Evidence(TypedDict):
    """知识：指南片段须带来源和定位，避免生成无法核对的引用。"""

    source_id: str
    title: str
    locator: str
    excerpt: str
    url: NotRequired[str]
    chunk_id: NotRequired[str]


class StageEvent(TypedDict):
    """评估：只记录运行元数据，不记录宝宝文本、记录值或密钥。"""

    node: str
    status: Literal["ok", "clarify", "error", "skipped"]
    duration_ms: float
    input_tokens: NotRequired[int]
    output_tokens: NotRequired[int]


class TurnResult(TypedDict):
    """交互：区分待确认与已完成，避免展示“已记录”却未落库。"""

    status: Literal["needs_clarification", "needs_confirmation", "cancelled", "done", "refused", "error"]
    text: str
    evidence: NotRequired[list[Evidence]]
    record_id: NotRequired[str]
    guide_status: NotRequired[Literal["grounded", "no_evidence", "unavailable"]]
    confirmation: NotRequired[PendingConfirmation]


class GraphState(TypedDict, total=False):
    """节点返回部分更新；运行时输入由 InputState 限制。"""

    # 交互层
    turn: TurnInput
    pending_confirmation: PendingConfirmation
    confirmation: ConfirmationDecision
    result: TurnResult
    # 认知层
    intent: IntentDecision
    route: Route
    review: DraftReview
    # 能力层
    draft: RecordDraft
    used_profile_version: str
    read_request: ReadRequest
    records: list[RecordRow]
    # 知识层
    profile: BabyProfile
    evidence: list[Evidence]
    # 评估层
    events: list[StageEvent]


class InputState(TypedDict):
    """公共输入不允许预填确认状态、执行结果或工具参数。"""

    turn: TurnInput
