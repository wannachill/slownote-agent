"""LangGraph 使用 MCP client 逐次发现本地工具；MCP 不是模型 Function calling。"""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from secrets import token_bytes
from typing import Literal

from mcp import ClientSession, StdioServerParameters, stdio_client

from src.graph.state import ReadRequest, RecordDraft, RecordRow
from src.guardrails.policy import draft_version
from src.observability.ledger import span

from .contracts import RecordStats, ToolDescriptor
from .grants import write_grant


class LocalToolError(Exception):
    """MCP 发现、连接或调用失败，不把子进程明细透给演示 UI。"""


READ_TOOLS = frozenset({"list_records", "summarize_records"})


class LocalMcpReadTools:
    def __init__(self, db: Path, root: Path) -> None:
        self._db, self._root = db, root

    async def _exchange(self, scope: Literal["read", "write"], name: str | None,
                        arguments: dict[str, object] | None = None, *, secret: bytes | None = None):
        allowed = READ_TOOLS if scope == "read" else {"save_record"}
        if name is not None and name not in allowed:
            raise LocalToolError("tool not allowed")
        env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        if secret:
            env["SLOWNOTE_MCP_GRANT_SECRET"] = secret.hex()
        launch = StdioServerParameters(command=sys.executable, cwd=str(self._root), env=env,
                                       args=["-B", "-m", "src.tools.mcp_server", "--db", str(self._db), "--scope", scope])
        try:
            async with asyncio.timeout(20):
                async with stdio_client(launch) as (reader, writer), ClientSession(reader, writer) as session:
                    await session.initialize()
                    available: dict[str, ToolDescriptor] = {}
                    page = await session.list_tools()
                    for tool in page.tools:  # this single local server always returns one page
                        if tool.name in allowed:
                            available[tool.name] = {"name": tool.name, "description": tool.description or "", "input_schema": tool.inputSchema}
                    if name is None:
                        return list(available.values())
                    if name not in available:
                        raise LocalToolError("tool was not discovered")
                    result = await session.call_tool(name, arguments or {})
                    if result.isError or result.structuredContent is None:
                        raise LocalToolError("tool failed")
                    return result.structuredContent
        except Exception as error:
            raise LocalToolError("local MCP exchange failed") from error

    def _run(self, scope, name, arguments=None, *, secret=None):
        # SDK is async; graph and Streamlit are synchronous. One short-lived worker per call.
        with span(name or "discover_read", "mcp"), ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self._exchange(scope, name, arguments, secret=secret))).result()

    def discover_read(self) -> list[ToolDescriptor]:
        return self._run("read", None)

    @staticmethod
    def _read_args(baby_id: str, request: ReadRequest) -> dict[str, object]:
        return {"baby_id": baby_id, "start_iso": request["start_inclusive"].isoformat(),
                "end_iso": request["end_exclusive"].isoformat(), "kind": request.get("kind", "feeding")}

    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]:
        payload = self._run("read", "list_records", self._read_args(baby_id, request))
        return [_parse_row(row) for row in payload["records"]]

    def summarize_records(self, baby_id: str, request: ReadRequest) -> RecordStats:
        return self._run("read", "summarize_records", self._read_args(baby_id, request))


class LocalMcpWriteTools:
    """独立能力对象；读取工具没有此方法或密钥。仅在已批准的写节点注入。"""

    def __init__(self, transport: LocalMcpReadTools) -> None:
        self._transport = transport
        self._secret = token_bytes(32)

    def save_record(self, baby_id: str, draft: RecordDraft, *, turn_id: str, confirmation_token: str) -> RecordRow:
        if draft_version(baby_id, turn_id, draft) != confirmation_token:
            raise LocalToolError("draft version mismatch")
        payload = self._transport._run("write", "save_record", {
            **draft, "occurred_at": draft["occurred_at"].isoformat(), "baby_id": baby_id, "turn_id": turn_id,
            "version": confirmation_token, "grant": write_grant(self._secret, confirmation_token),
        }, secret=self._secret)
        return _parse_row(payload)


def _parse_row(row: dict) -> RecordRow:
    draft = dict(row["draft"])
    draft["occurred_at"] = datetime.fromisoformat(draft["occurred_at"])
    return {"record_id": row["record_id"], "draft": draft}
