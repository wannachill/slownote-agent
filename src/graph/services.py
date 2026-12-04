"""运行依赖不进入 checkpoint；健康顾问只接收调用方提供的证据。"""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol

from src.agents.health_advisor import HealthAdvisor
from src.graph.state import ReadRequest, RecordRow
from src.memory.profile import ProfileStore
from src.models.deepseek import TurnModel
from src.tools.contracts import ReadRecordTools, WriteRecordTools


if TYPE_CHECKING:
    from rag.invoke import InvocationResult


class FeedingTools(WriteRecordTools, Protocol):
    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]: ...


@dataclass(frozen=True)
class RuntimeServices:
    model: TurnModel
    feeding: FeedingTools | None = None  # stage-2 in-process test fixture
    read: ReadRecordTools | None = None
    write: WriteRecordTools | None = None
    profiles: ProfileStore | None = None
    advisor: HealthAdvisor | None = None
    reflect: Callable[[str, str], dict] | None = None
    guide_search: Callable[[str], "InvocationResult"] | None = None
