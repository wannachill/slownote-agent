"""固定输入与期望副作用，衡量‘用户任务是否真的完成’，不是只看回答像不像。"""

from pathlib import Path
from typing import TypedDict


class Metrics(TypedDict):
    intent_accuracy: float | None
    slot_f1: float | None
    tool_success_rate: float | None
    hallucination_rate: float | None
    task_completion_rate: float | None


def evaluate(dataset: Path, output: Path) -> Metrics:
    """使用隔离的本地测试库；分母为零报告未测，不视作零错误或满分。"""
    raise NotImplementedError("40 条标注、评估与账本在阶段 4 实现")
