"""SQLite 育儿记录写/读工具：只接受结构化参数，SQL 固定且参数化，不暴露给模型。"""

import hmac
import sqlite3
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterator

from src.graph.state import ReadRequest, RecordDraft, RecordRow
from src.guardrails.policy import draft_version, validate_draft

from .contracts import RecordStats


class RecordRejected(ValueError):
    """工具层发现未通过校验的草稿或查询参数。"""


def _utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


class SQLiteFeedingTools:
    def __init__(self, connection: sqlite3.Connection, *, readonly: bool = False) -> None:
        self._db = connection
        if readonly:
            return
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

            self._db.execute("""
                CREATE TABLE IF NOT EXISTS other_records (
                    record_id TEXT PRIMARY KEY NOT NULL, baby_id TEXT NOT NULL,
                    occurred_at_utc TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('growth', 'diary', 'custom')),
                    value REAL, unit TEXT, note TEXT
                )
            """)
            self._db.execute("CREATE INDEX IF NOT EXISTS other_by_baby_time ON other_records (baby_id, kind, occurred_at_utc)")

    def save_record(self, baby_id: str, draft: RecordDraft, *, turn_id: str, confirmation_token: str,
                    in_transaction: bool = False) -> RecordRow:
        """内部写工具：确认授权由图验证。这里复核草稿版本，并用该版本做幂等键。"""
        if not baby_id or not turn_id or validate_draft(draft)["status"] != "pass":
            raise RecordRejected("invalid draft")
        version = draft_version(baby_id, turn_id, draft)
        if not hmac.compare_digest(version, confirmation_token):
            raise RecordRejected("draft version mismatch")
        record_id = f"{'feed' if draft['kind'] == 'feeding' else draft['kind']}-{version}"
        if in_transaction and not self._db.in_transaction:
            raise RuntimeError("external transaction required")
        transaction = nullcontext() if in_transaction else self._db
        if draft["kind"] != "feeding":
            with transaction:
                self._db.execute("INSERT INTO other_records VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(record_id) DO NOTHING",
                                 (record_id, baby_id, _utc(draft["occurred_at"]), draft["kind"], draft.get("value"), draft.get("unit"), draft.get("note")))
            return {"record_id": record_id, "draft": draft}
        with transaction:
            self._db.execute("""
                INSERT INTO feeding_records (record_id, baby_id, occurred_at_utc, amount_ml)
                VALUES (?, ?, ?, ?) ON CONFLICT(record_id) DO NOTHING
            """, (record_id, baby_id, _utc(draft["occurred_at"]), draft["value"]))
        return {"record_id": record_id, "draft": draft}

    def list_records(self, baby_id: str, request: ReadRequest) -> list[RecordRow]:
        """只读：宝宝限定和半开时间窗在 SQL 内生效，不从其它宝宝借数据。"""
        start = request["start_inclusive"]
        end = request["end_exclusive"]
        kind = request.get("kind", "feeding")
        if (
            not baby_id or kind not in {"feeding", "growth", "diary", "custom"}
            or start.utcoffset() is None or end.utcoffset() is None
            or not timedelta(0) < end.astimezone(UTC) - start.astimezone(UTC) <= timedelta(days=8)
        ):
            raise RecordRejected("invalid read window")
        if kind != "feeding":
            rows = self._db.execute("""SELECT record_id, occurred_at_utc, value, unit, note FROM other_records
                WHERE baby_id=? AND kind=? AND occurred_at_utc>=? AND occurred_at_utc<? ORDER BY occurred_at_utc, record_id""",
                                     (baby_id, kind, _utc(start), _utc(end)))
            result = []
            for key, timestamp, value, unit, note in rows:
                draft: RecordDraft = {"kind": kind, "occurred_at": datetime.fromisoformat(timestamp)}
                if kind == "growth":
                    draft.update(value=value, unit=unit)
                else:
                    draft["note"] = note
                result.append({"record_id": key, "draft": draft})
            return result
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

    def delete_record(self, record_id: str, *, baby_id: str | None = None, in_transaction: bool = False) -> bool:
        """撤销：仅按精确 record_id 删除，不接受自然语言或模糊条件。

        调用方（审计层）负责先定位条目并确认，这里只做确定性删除。
        """
        if not record_id:
            return False
        if in_transaction and not self._db.in_transaction:
            raise RuntimeError("external transaction required")
        where = "record_id=? AND baby_id=?" if baby_id is not None else "record_id=?"
        args = (record_id, baby_id) if baby_id is not None else (record_id,)
        with (nullcontext() if in_transaction else self._db):
            a = self._db.execute(f"DELETE FROM feeding_records WHERE {where}", args).rowcount
            b = self._db.execute(f"DELETE FROM other_records WHERE {where}", args).rowcount
        return (a + b) > 0

    def summarize_records(self, baby_id: str, request: ReadRequest) -> RecordStats:
        """只累计喂养量；体重和身高没有可解释的合计。"""
        rows = self.list_records(baby_id, request)
        totals = {"mL": sum(row["draft"]["value"] for row in rows)} if rows and request.get("kind", "feeding") == "feeding" else {}
        return {"count": len(rows), "totals_by_unit": totals}


@contextmanager
def open_feeding_tools(path: Path, *, readonly: bool = False) -> Iterator[SQLiteFeedingTools]:
    """调用方将路径限制在项目 runtime；不使用 SQLite URI 或云连接。"""
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
    try:
        yield SQLiteFeedingTools(connection, readonly=readonly)
    finally:
        connection.close()
