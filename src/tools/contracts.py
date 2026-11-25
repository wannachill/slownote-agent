"""受限业务操作与 MCP 发现接口。查询权限和写入权限分开注入。"""

from typing import Literal, Protocol, TypedDict

from src.graph.state import ReadRequest, RecordDraft, RecordRow


class RecordStats(TypedDict):
    """统计返回可核对的样本数和按单位分组的合计，不混加不同单位。"""

    count: int
    totals_by_unit: dict[str, float]


class ReadRecordTools(Protocol):
    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]:
        """读取当前宝宝的指定时段；没数据时返回空列表，不捏造记录。"""
        ...

    def summarize_records(self, baby_id: str, request: ReadRequest) -> RecordStats:
        """用确定性聚合回答‘一共多少’，不让模型代算。"""
        ...


class WriteRecordTools(Protocol):
    def save_record(self, baby_id: str, draft: RecordDraft, *, turn_id: str, confirmation_token: str) -> RecordRow:
        """仅内部调用：确认授权在应用层验证；工具复核草稿版本并幂等落库。"""
        ...


class ToolDescriptor(TypedDict):
    name: str
    description: str
    input_schema: dict[str, object]


class ToolDiscovery(Protocol):
    async def discover(self, *, scope: Literal["read", "write"]) -> list[ToolDescriptor]:
        """MCP client 动态发现后按本地白名单过滤；发现不等于获得权限。"""
        ...

    async def call(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        """仅执行当前 client 有权调用的工具；server 仍独立校验。"""
        ...
