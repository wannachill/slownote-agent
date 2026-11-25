"""运行依赖不进入 checkpoint。健康顾问只获得读能力。"""
from dataclasses import dataclass
from typing import Callable, Protocol

from src.agents.health_advisor import HealthAdvisor
from src.graph.state import Evidence, ReadRequest, RecordRow
from src.memory.profile import ProfileStore
from src.models.deepseek import TurnModel
from src.tools.contracts import ReadRecordTools, WriteRecordTools


class FeedingTools(WriteRecordTools, Protocol):
    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]: ...


@dataclass(frozen=True)
class RuntimeServices:
    model: TurnModel
    feeding: FeedingTools | None = None  # stage-2 in-process test fixture
    read: ReadRecordTools | None = None
    write: WriteRecordTools | None = None
    profiles: ProfileStore | None = None
    search: Callable[[str], list[Evidence]] | None = None
    advisor: HealthAdvisor | None = None
    reflect: Callable[[str, str], dict] | None = None
