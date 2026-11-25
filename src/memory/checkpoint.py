"""会话中断后恢复原草稿；checkpoint 和实际业务记录是两类本地数据。"""

from contextlib import AbstractContextManager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def open_checkpointer(db_path: Path) -> AbstractContextManager[SqliteSaver]:
    """由运行入口管理连接生命周期；按 thread_id 隔离，路径限制在 data/runtime。"""
    raise NotImplementedError("阶段 2 预留确认恢复；阶段 3 接入持久化 SQLite checkpointer")
