"""harness 专用审计：记录写入/删除与审计变更在同一个 SQLite 事务。"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.graph.state import RecordDraft
from src.memory.profile import ProfileConflict
from src.tools.sqlite_feeding import SQLiteFeedingTools

from .memory import DraftCheckpoint


@dataclass(frozen=True)
class AuditEntry:
    entry_id: str
    run_id: str
    tool: str
    baby_id: str
    record_id: str
    created_at: str
    before: dict | None
    after: dict
    undone: bool
    undone_at: str | None


@dataclass(frozen=True)
class UndoResult:
    ok: bool
    record_id: str
    message: str


class AuditLog:
    """在专用记录库内审计；撤销只针对同会话、同宝宝由 harness 新增的记录。"""

    def __init__(self, db_path: Path) -> None:
        self.path = db_path
        with closing(sqlite3.connect(self.path)) as db, db:
            SQLiteFeedingTools(db)
            db.execute('''CREATE TABLE IF NOT EXISTS harness_audit (
                entry_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, session_id TEXT NOT NULL,
                baby_id TEXT NOT NULL, record_id TEXT NOT NULL UNIQUE, draft_version TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL, after_json TEXT NOT NULL, undone_at TEXT
            )''')

    def commit(self, *, session_id: str, baby_id: str, turn_id: str, version: str, draft: RecordDraft,
               now: datetime, checkpoint: DraftCheckpoint | None = None, profile_version: str | None = None) -> str:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if checkpoint is not None:
                checkpoint.consume(db, baby_id, version)
            if profile_version is not None:
                profile = db.execute('SELECT version, amount_ml FROM baby_defaults WHERE baby=?', (baby_id,)).fetchone()
                if profile != (profile_version, draft.get('value')):
                    raise ProfileConflict('default changed before commit')
            store = SQLiteFeedingTools(db, readonly=True)  # schema 已初始化，不开启嵌套事务
            row = store.save_record(baby_id, draft, turn_id=turn_id, confirmation_token=version, in_transaction=True)
            db.execute('''INSERT INTO harness_audit
                (run_id, session_id, baby_id, record_id, draft_version, created_at, after_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)''',
                       (turn_id, session_id, baby_id, row['record_id'], version, now.astimezone(UTC).isoformat(),
                        json.dumps({**draft, 'occurred_at': draft['occurred_at'].isoformat()}, ensure_ascii=False)))
            return row['record_id']

    @staticmethod
    def _latest(db: sqlite3.Connection, session_id: str, baby_id: str) -> tuple | None:
        return db.execute('''SELECT entry_id, record_id FROM harness_audit
            WHERE session_id=? AND baby_id=? AND undone_at IS NULL ORDER BY entry_id DESC LIMIT 1''',
                          (session_id, baby_id)).fetchone()

    def can_undo(self, *, session_id: str, baby_id: str) -> bool:
        with closing(sqlite3.connect(self.path)) as db:
            return self._latest(db, session_id, baby_id) is not None

    def undo(self, *, session_id: str, baby_id: str, now: datetime) -> UndoResult:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = self._latest(db, session_id, baby_id)
            if row is None:
                return UndoResult(False, '', '本会话没有可撤销的写入。')
            entry_id, record_id = row
            store = SQLiteFeedingTools(db, readonly=True)
            if not store.delete_record(record_id, baby_id=baby_id, in_transaction=True):
                return UndoResult(False, '', '目标记录已不存在，未更改审计状态。')
            db.execute('UPDATE harness_audit SET undone_at=? WHERE entry_id=?', (now.astimezone(UTC).isoformat(), entry_id))
            return UndoResult(True, record_id, '已撤销本会话最近一次写入。')

    def list_entries(self, *, run_id: str | None = None) -> list[AuditEntry]:
        sql = 'SELECT entry_id, run_id, baby_id, record_id, created_at, after_json, undone_at FROM harness_audit'
        args: tuple = ()
        if run_id is not None:
            sql += ' WHERE run_id=?'
            args = (run_id,)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(sql + ' ORDER BY entry_id DESC', args).fetchall()
        return [AuditEntry(str(i), run, 'commit_record', baby, record, at, None, json.loads(after), undone is not None,
                           undone) for i, run, baby, record, at, after, undone in rows]
