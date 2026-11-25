"""MCP stdio server：发现工具不等于授权；健康顾问只连接 read scope。"""

import argparse
import hmac
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from src.graph.state import ReadRequest, RecordDraft
from src.guardrails.policy import draft_version, validate_draft

from .contracts import ReadRecordTools, RecordStats, WriteRecordTools
from .grants import write_grant
from .sqlite_feeding import open_feeding_tools


def build_mcp_server(read: ReadRecordTools, *, write: WriteRecordTools | None = None, secret: bytes | None = None) -> FastMCP:
    """共享同一个 SQLite 服务接口；read 实例根本不注册写工具。"""
    server = FastMCP("slownote-local", log_level="WARNING")

    @server.tool()
    def list_records(baby_id: str, start_iso: str, end_iso: str, kind: str = "feeding") -> dict[str, object]:
        """按宝宝和窗口读取记录。"""
        request = _window(start_iso, end_iso, kind)
        return {"records": read.list_records(baby_id, request)}

    @server.tool()
    def summarize_records(baby_id: str, start_iso: str, end_iso: str, kind: str = "feeding") -> RecordStats:
        """按单位分组统计，不混加 mL、cm 和 kg。"""
        return read.summarize_records(baby_id, _window(start_iso, end_iso, kind))

    if write is not None:
        if not secret:
            raise ValueError("write scope requires a grant secret")

        @server.tool()
        def save_record(baby_id: str, turn_id: str, kind: str, occurred_at: str,
                        version: str, grant: str, value: int | float | None = None,
                        unit: str | None = None, note: str | None = None) -> dict[str, object]:
            """只保存通过服务端批准并绑定完整参数的记录。"""
            draft: RecordDraft = {"kind": kind, "occurred_at": datetime.fromisoformat(occurred_at)}
            for key, field in (("value", value), ("unit", unit), ("note", note)):
                if field is not None:
                    draft[key] = field
            if validate_draft(draft)["status"] != "pass":
                raise ValueError("记录草稿不符合工具契约")
            if not hmac.compare_digest(draft_version(baby_id, turn_id, draft), version) or not hmac.compare_digest(write_grant(secret, version), grant):
                raise ValueError("未获得有效的写入授权")
            return dict(write.save_record(baby_id, draft, turn_id=turn_id, confirmation_token=version))
    return server


def _window(start_iso: str, end_iso: str, kind: str) -> ReadRequest:
    if kind not in {"feeding", "growth", "diary", "custom"}:
        raise ValueError("unknown record kind")
    return {"start_inclusive": datetime.fromisoformat(start_iso), "end_exclusive": datetime.fromisoformat(end_iso), "kind": kind}


def main() -> None:
    from src.paths import validate_runtime_path

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--scope", choices=("read", "write"), required=True)
    args = parser.parse_args()
    path = validate_runtime_path(Path(args.db), suffix=".sqlite3")
    with ExitStack() as stack:
        tools = stack.enter_context(open_feeding_tools(path, readonly=args.scope == "read"))
        secret = os.environ.pop("SLOWNOTE_MCP_GRANT_SECRET", "")
        server = build_mcp_server(tools, write=tools if args.scope == "write" else None,
                                  secret=bytes.fromhex(secret) if secret else None)
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
