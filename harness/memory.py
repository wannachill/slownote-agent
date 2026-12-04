"""短期记忆：只 checkpoint 待确认草稿，不保存聊天历史、授权或模型上下文。"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from src.graph.state import RecordDraft
from src.guardrails.policy import draft_version, validate_draft

DraftStatus = Literal['pending', 'approved', 'committed', 'cancelled', 'superseded', 'expired']


@dataclass(frozen=True)
class PendingDraft:
    baby_id: str
    draft_version: str
    created_at: datetime
    state: DraftStatus
    turn_id: str
    draft: RecordDraft = field(repr=False)
    profile_version: str | None = None


class CheckpointConflict(ValueError):
    """另一个窗口已变更该会话；旧回显不能继续写。"""


class DraftCheckpoint:
    def __init__(self, path: Path, session_id: str) -> None:
        self.path, self.session_id = path, session_id
        # 和审计同库，提交必须和消费 checkpoint 在一个事务内发生。
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS harness_pending (
                session_id TEXT PRIMARY KEY, baby_id TEXT NOT NULL, version TEXT NOT NULL,
                turn_id TEXT NOT NULL, created_at TEXT NOT NULL, draft_json TEXT NOT NULL, profile_version TEXT
            )''')

    def load(self) -> PendingDraft | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('''SELECT baby_id, version, turn_id, created_at, draft_json, profile_version
                                FROM harness_pending WHERE session_id=?''', (self.session_id,)).fetchone()
        if row is None:
            return None
        baby, version, turn, created, payload, profile = row
        when = datetime.fromisoformat(created)
        parsed = json.loads(payload)
        parsed['occurred_at'] = datetime.fromisoformat(parsed['occurred_at'])
        if (when.utcoffset() is None or validate_draft(parsed)['status'] != 'pass'
                or draft_version(baby, turn, parsed) != version):
            raise ValueError('invalid pending checkpoint')
        return PendingDraft(baby, version, when, 'pending', turn, parsed, profile)

    def save_new(self, item: PendingDraft) -> None:
        if item.state != 'pending':
            raise ValueError('only pending drafts may be saved')
        serialized = json.dumps({**item.draft, 'occurred_at': item.draft['occurred_at'].isoformat()}, ensure_ascii=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            saved = db.execute('''INSERT INTO harness_pending VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO NOTHING''', (self.session_id, item.baby_id, item.draft_version,
                item.turn_id, item.created_at.isoformat(), serialized, item.profile_version))
            if saved.rowcount != 1:
                raise CheckpointConflict('checkpoint already changed')

    def consume(self, db: sqlite3.Connection, baby_id: str, version: str) -> None:
        """在调用方事务里 CAS 删除同宝宝、同版本的草稿；后续失败会一并回滚。"""
        if not db.in_transaction:
            raise RuntimeError('checkpoint consumption requires a transaction')
        removed = db.execute('DELETE FROM harness_pending WHERE session_id=? AND baby_id=? AND version=?',
                             (self.session_id, baby_id, version))
        if removed.rowcount != 1:
            raise CheckpointConflict('checkpoint already changed')

    def discard(self, item: PendingDraft) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            self.consume(db, item.baby_id, item.draft_version)
