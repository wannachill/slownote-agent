"""阶段 3：封装每周的读取、聚合、缺失日期标记和摘要。"""

from src.graph.state import ReadRequest, TurnResult
from src.tools.contracts import ReadRecordTools


def generate_weekly_report(tools: ReadRecordTools, baby_id: str, period: ReadRequest) -> TurnResult:
    """周报复用可核对的本地统计；未记录不等于没有发生。"""
    raise NotImplementedError("周报技能在阶段 3 实现")
