"""LangGraph 使用 MCP client 逐次发现本地工具；MCP 不是模型 Function calling。"""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Thread
from datetime import datetime
from pathlib import Path
from secrets import token_bytes
from time import monotonic
from typing import Literal

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED
from mcp import ClientSession, StdioServerParameters, stdio_client

from src.graph.state import ReadRequest, RecordDraft, RecordRow
from src.guardrails.policy import draft_version
from src.observability.ledger import span

from .contracts import RecordStats, ToolDescriptor
from .grants import write_grant


class LocalToolError(Exception):
    """MCP 发现、连接或调用失败，不把子进程明细透给演示 UI。"""


READ_TOOLS = frozenset({"list_records", "summarize_records"})


MCP_TIMEOUT_SECONDS = 20


def _launch(db: Path, root: Path, scope: Literal["read", "write"], secret: bytes | None = None) -> StdioServerParameters:
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    if secret:
        env["SLOWNOTE_MCP_GRANT_SECRET"] = secret.hex()
    return StdioServerParameters(command=sys.executable, cwd=str(root), env=env,
                                 args=["-B", "-m", "src.tools.mcp_server", "--db", str(db), "--scope", scope])


async def _call_discovered(session: ClientSession, allowed: frozenset[str] | set[str],
                           name: str | None, arguments: dict[str, object] | None):
    # 每次重新发现，只复用 stdio 会话，不缓存工具可用性或查询结果。
    page = await session.list_tools()
    available: dict[str, ToolDescriptor] = {
        tool.name: {"name": tool.name, "description": tool.description or "", "input_schema": tool.inputSchema}
        for tool in page.tools if tool.name in allowed
    }
    if name is None:
        return list(available.values())
    if name not in available:
        raise LocalToolError("tool was not discovered")
    result = await session.call_tool(name, arguments or {})
    if result.isError or result.structuredContent is None:
        raise LocalToolError("tool failed")
    return result.structuredContent


def _connection_closed(error: BaseException) -> bool:
    if isinstance(error, BaseExceptionGroup):
        return any(_connection_closed(item) for item in error.exceptions)
    if isinstance(error, McpError):
        return error.error.code == CONNECTION_CLOSED or error.error.message == "Connection closed"
    return isinstance(error, (BrokenPipeError, BrokenResourceError, ClosedResourceError, EndOfStream))


class PersistentStdioSession:
    """只读 MCP：专用事件循环串行收发，不跨 task 退出 SDK 的 AnyIO 上下文。"""

    def __init__(self, db: Path, root: Path) -> None:
        self._launch = _launch(db, root, "read")
        self._lock = Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: Thread | None = None
        self._owner: asyncio.Task | None = None
        self._requests: asyncio.Queue | None = None
        self._closed = False
        self.starts = 0

    async def _serve(self, requests: asyncio.Queue) -> None:
        async with stdio_client(self._launch) as (reader, writer), ClientSession(reader, writer) as session:
            self.starts += 1
            await session.initialize()
            while (request := await requests.get()) is not None:
                name, arguments, reply = request
                try:
                    result = await _call_discovered(session, READ_TOOLS, name, arguments)
                except Exception as error:
                    if not reply.done():
                        reply.set_exception(error)
                else:
                    if not reply.done():
                        reply.set_result(result)

    async def _request(self, name: str | None, arguments: dict[str, object] | None):
        if self._owner is None:
            self._requests = asyncio.Queue()
            self._owner = asyncio.create_task(self._serve(self._requests))
        reply = asyncio.get_running_loop().create_future()
        self._requests.put_nowait((name, arguments, reply))
        try:
            # 子进程在初始化或两轮之间退出时，owner 可能先于本次 reply 完成。
            done, _ = await asyncio.wait((reply, self._owner), return_when=asyncio.FIRST_COMPLETED)
            if self._owner in done:
                self._owner.result()
                raise BrokenPipeError("MCP session exited")
            return reply.result()
        finally:
            if not reply.done():
                reply.cancel()
            elif not reply.cancelled():
                reply.exception()  # owner 和 reply 同时失败时也要消费 Future 的异常。

    async def _stop(self, *, cancel: bool = False) -> None:
        if self._owner is not None:
            if cancel:
                self._owner.cancel()
            else:
                self._requests.put_nowait(None)
            await asyncio.gather(self._owner, return_exceptions=True)
            self._owner = self._requests = None

    async def _exchange(self, name: str | None, arguments: dict[str, object] | None, deadline: float):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise LocalToolError("local MCP exchange failed") from TimeoutError()
        try:
            async with asyncio.timeout(remaining):
                for attempt in range(2):
                    try:
                        return await self._request(name, arguments)
                    except Exception as error:
                        if not _connection_closed(error):
                            raise
                        await self._stop()
                        if attempt:
                            raise
        except TimeoutError as error:
            await self._stop(cancel=True)
            raise LocalToolError("local MCP exchange failed") from error
        except Exception as error:
            # 初始化失败的 task 不能阻断后续独立请求；普通工具错误则继续复用会话。
            if self._owner is not None and self._owner.done():
                await self._stop()
            raise LocalToolError("local MCP exchange failed") from error

    def exchange(self, name: str | None, arguments: dict[str, object] | None = None):
        if name is not None and name not in READ_TOOLS:
            raise LocalToolError("tool not allowed")
        budget = MCP_TIMEOUT_SECONDS
        deadline = monotonic() + budget
        if not self._lock.acquire(timeout=budget):
            raise LocalToolError("local MCP exchange failed") from TimeoutError()
        try:
            if self._closed:
                raise LocalToolError("local MCP exchange failed")
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = Thread(target=self._loop.run_forever, name="slownote-mcp-read", daemon=True)
                self._thread.start()
            exchange = asyncio.run_coroutine_threadsafe(self._exchange(name, arguments, deadline), self._loop)
        except BaseException:
            self._lock.release()
            raise
        # 调用方可先收到超时，事件循环仍持锁，直到旧子进程清理完毕。
        exchange.add_done_callback(lambda _: self._lock.release())
        try:
            return exchange.result(timeout=max(0.0, deadline - monotonic()))
        except TimeoutError as error:
            raise LocalToolError("local MCP exchange failed") from error

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._loop is not None:
                try:
                    asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result()
                finally:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                    self._thread.join()
                    self._loop.close()
                    self._loop = self._thread = None


class LocalMcpReadTools:
    def __init__(self, db: Path, root: Path, *, transport: PersistentStdioSession | None = None) -> None:
        self._db, self._root = db, root
        self._transport = transport

    async def _exchange(self, scope: Literal["read", "write"], name: str | None,
                        arguments: dict[str, object] | None = None, *, secret: bytes | None = None):
        allowed = READ_TOOLS if scope == "read" else {"save_record"}
        if name is not None and name not in allowed:
            raise LocalToolError("tool not allowed")
        launch = _launch(self._db, self._root, scope, secret)
        try:
            async with asyncio.timeout(MCP_TIMEOUT_SECONDS):
                async with stdio_client(launch) as (reader, writer), ClientSession(reader, writer) as session:
                    await session.initialize()
                    return await _call_discovered(session, allowed, name, arguments)
        except Exception as error:
            raise LocalToolError("local MCP exchange failed") from error

    def _run(self, scope, name, arguments=None, *, secret=None):
        with span(name or "discover_read", "mcp"):
            if scope == "read" and self._transport is not None:
                return self._transport.exchange(name, arguments)
            # 写入仍以一次性进程传递 grant；不能走常驻的只读通道。
            with ThreadPoolExecutor(max_workers=1) as pool:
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
