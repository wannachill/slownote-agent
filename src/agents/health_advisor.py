"""阶段 3：独立角色约束；接口只能接收只读工具，不能执行写操作。"""

from src.graph.state import Evidence, TurnResult
from src.tools.contracts import ReadRecordTools

SYSTEM_PROMPT = "你是育儿信息整理助手。只根据可引用的证据回答，证据不足时说明，不做医学诊断。"


def advise(question: str, *, baby_id: str, evidence: list[Evidence], tools: ReadRecordTools) -> TurnResult:
    """仅在指南有依据时生成解释；只读数据可选，而且不能代替医学证据。"""
    raise NotImplementedError("健康顾问在阶段 3 实现")
