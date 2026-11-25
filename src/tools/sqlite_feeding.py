"""SQLite 喂养写/读工具：只接受结构化参数，SQL 固定且参数化，不暴露给模型。"""

import hmac
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterator

from src.graph.state import ReadRequest, RecordDraft, RecordRow
from src.guardrails.policy import draft_version, validate_draft


class RecordRejected(ValueError):
    """工具层发现未通过校验的草稿或查询参数。"""


def _utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


class SQLiteFeedingTools:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection
        with self._db:
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS feeding_records (
                    record_id TEXT PRIMARY KEY NOT NULL,
                    baby_id TEXT NOT NULL,
                    occurred_at_utc TEXT NOT NULL,
                    amount_ml INTEGER NOT NULL CHECK(typeof(amount_ml) = 'integer' AND amount_ml BETWEEN 1 AND 500)
                )
            """)
            self._db.execute("""
                CREATE INDEX IF NOT EXISTS feeding_by_baby_time
                ON feeding_records (baby_id, occurred_at_utc)
            """)

    def save_record(self, baby_id: str, draft: RecordDraft, *, turn_id: str, confirmation_token: str) -> RecordRow:
        """内部写工具：确认授权由图验证。这里复核草稿版本，并用该版本做幂等键。"""
        if not baby_id or not turn_id or validate_draft(draft)["status"] != "pass":
            raise RecordRejected("invalid draft")
        version = draft_version(baby_id, turn_id, draft)
        if not hmac.compare_digest(version, confirmation_token):
            raise RecordRejected("draft version mismatch")
        record_id = f"feed-{version}"
        with self._db:
            self._db.execute("""
                INSERT INTO feeding_records (record_id, baby_id, occurred_at_utc, amount_ml)
                VALUES (?, ?, ?, ?) ON CONFLICT(record_id) DO NOTHING
            """, (record_id, baby_id, _utc(draft["occurred_at"]), draft["value"]))
        return {"record_id": record_id, "draft": draft}

    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]:
        """只读：宝宝限定和半开时间窗在 SQL 内生效，不从其它宝宝借数据。"""
        start = request["start_inclusive"]
        end = request["end_exclusive"]
        if (
            not baby_id or request.get("kind") != "feeding"
            or start.utcoffset() is None or end.utcoffset() is None
            or not timedelta(0) < end.astimezone(UTC) - start.astimezone(UTC) <= timedelta(days=8)
        ):
            raise RecordRejected("invalid read window")
        rows = self._db.execute("""
            SELECT record_id, occurred_at_utc, amount_ml FROM feeding_records
            WHERE baby_id = ? AND occurred_at_utc >= ? AND occurred_at_utc < ?
            ORDER BY occurred_at_utc, record_id
        """, (baby_id, _utc(start), _utc(end)))
        return [
            {"record_id": record_id, "draft": {
                "kind": "feeding", "occurred_at": datetime.fromisoformat(timestamp), "unit": "mL", "value": amount,
            }} for record_id, timestamp, amount in rows
        ]


@contextmanager
def open_feeding_tools(path: Path) -> Iterator[SQLiteFeedingTools]:
    """调用方将路径限制在项目 runtime；不使用 SQLite URI 或云连接。"""
    connection = sqlite3.connect(path)
    try:
        yield SQLiteFeedingTools(connection)
    finally:
        connection.close()
