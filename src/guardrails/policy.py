"""阶段 2/3：可独立测试的置信度、范围检查与确认回显接口。"""

from src.graph.state import DraftReview, IntentDecision, PendingConfirmation, RecordDraft, TurnInput


def should_clarify(decision: IntentDecision, *, min_confidence: float) -> bool:
    """置信度缺失、低于阈值或规则与模型冲突未解决时优先反问。"""
    raise NotImplementedError("置信度策略在阶段 2 实现")


def validate_draft(draft: RecordDraft) -> DraftReview:
    """区分字段非法与可解释异常；异常须反问，范围不是医学建议。"""
    raise NotImplementedError("写前校验接口在阶段 2 接入，反思自检在阶段 3 补齐")


def build_preview(turn: TurnInput, draft: RecordDraft) -> PendingConfirmation:
    """回显宝宝、类型、时间、数量及单位；绑定精确草稿版本再等待确认。"""
    raise NotImplementedError("确认回显在阶段 2 实现")
