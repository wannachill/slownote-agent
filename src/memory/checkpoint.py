"""SQLite checkpoint：进程重启后仍可恢复已回显的同一份草稿。"""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langgraph.checkpoint.sqlite import SqliteSaver


@contextmanager
def open_checkpointer(db_path: Path) -> Iterator[SqliteSaver]:
    """运行入口限制路径；LangGraph 自有表与业务记录表分开。"""
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver
