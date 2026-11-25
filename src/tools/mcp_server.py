"""阶段 3：本地 stdio 服务，不监听网络。

单一 Streamlit 入口用本地函数即可；MCP 的价值是让其它本地入口复用相同工具。
"""

from mcp.server.fastmcp import FastMCP

from .contracts import ReadRecordTools, WriteRecordTools


def build_mcp_server(read: ReadRecordTools, *, write: WriteRecordTools | None = None) -> FastMCP:
    """可构建纯只读服务；健康顾问的实例不注册写工具。"""
    raise NotImplementedError("MCP server 在阶段 3 实现")
