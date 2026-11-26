"""可撤销审计日志：每次写入记录 before/after 与操作元数据。

业务锚点：选择「自主执行 + 可撤销审计」后，模型不再逐步弹确认，
必须有一条可追溯、可回滚的链路兜底。撤销不是删库跑路，而是按记录 ID 精确回滚，
并留证据说明是谁（哪个 run / 哪轮工具调用）写的。
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class AuditEntry:
    entry_id: str
    run_id: str
    tool: str
    baby_id: str
    record_id: str
    created_at: str
    before: dict[str, Any] | None
    after: dict[str, Any]
    undone: bool


@dataclass(frozen=True)
class UndoResult:
    ok: bool
    record_id: str
    message: str


class AuditLog:
    """SQLite 审计表；记录写入前后的快照，支持按 entry_id 精确撤销。"""

    def __init__(self, db_path: Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS agent_audit ("
                "entry_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, tool TEXT NOT NULL, "
                "baby_id TEXT NOT NULL, record_id TEXT NOT NULL, created_at TEXT NOT NULL, "
                "before_json TEXT, after_json TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0)"
            )

    def record(
        self,
        *,
        run_id: str,
        tool: str,
        baby_id: str,
        record_id: str,
        after: dict[str, Any],
        before: dict[str, Any] | None = None,
    ) -> AuditEntry:
        entry = AuditEntry(
            entry_id=uuid4().hex,
            run_id=run_id,
            tool=tool,
            baby_id=baby_id,
            record_id=record_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            before=before,
            after=after,
            undone=False,
        )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO agent_audit VALUES (?,?,?,?,?,?,?,?,?)",
                (entry.entry_id, entry.run_id, entry.tool, entry.baby_id, entry.record_id,
                 entry.created_at, self._dump(entry.before), self._dump(entry.after), 0),
            )
        return entry

    def undo(self, entry_id: str, *, deleter) -> UndoResult:
        """按条目撤销：调用 deleter(record_id) 删除业务记录，成功后标记 undone。"""
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT record_id, undone FROM agent_audit WHERE entry_id=?", (entry_id,)).fetchone()
        if row is None:
            return UndoResult(False, "", "找不到该审计条目。")
        record_id, undone = row
        if undone:
            return UndoResult(False, record_id, "该写入已撤销。")
        try:
            deleted = deleter(record_id)
        except Exception:
            return UndoResult(False, record_id, "撤销失败，业务记录未变更。")
        if not deleted:
            return UndoResult(False, record_id, "记录已不存在，无需撤销。")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE agent_audit SET undone=1 WHERE entry_id=?", (entry_id,))
        return UndoResult(True, record_id, f"已撤销记录 {record_id}。")

    def list_entries(self, *, run_id: str | None = None) -> list[AuditEntry]:
        sql = "SELECT * FROM agent_audit"
        args: tuple = ()
        if run_id:
            sql += " WHERE run_id=?"
            args = (run_id,)
        sql += " ORDER BY created_at DESC"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(sql, args).fetchall()
        return [
            AuditEntry(
                entry_id=r[0], run_id=r[1], tool=r[2], baby_id=r[3], record_id=r[4],
                created_at=r[5], before=self._load(r[6]), after=self._load(r[7]), undone=bool(r[8]),
            )
            for r in rows
        ]

    @staticmethod
    def _dump(value: dict[str, Any] | None) -> str | None:
        return None if value is None else json.dumps(value, ensure_ascii=False, default=str)

    @staticmethod
    def _load(value: str | None) -> dict[str, Any] | None:
        return None if value is None else json.loads(value)
