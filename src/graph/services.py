"""阶段 2 节点运行依赖；放在 LangGraph Runtime，不写入 checkpoint。"""

from dataclasses import dataclass
from typing import Protocol

from src.graph.state import ReadRequest, RecordRow
from src.models.deepseek import TurnModel
from src.tools.contracts import WriteRecordTools


class FeedingTools(WriteRecordTools, Protocol):
    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]: ...


@dataclass(frozen=True)
class RuntimeServices:
    model: TurnModel
    feeding: FeedingTools
