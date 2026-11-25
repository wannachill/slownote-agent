"""长期记忆：只保存用户主动设置的喂养默认量，不从单次记录反向学习。"""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from src.graph.state import BabyProfile


class ProfileConflict(ValueError):
    """用户正在修改旧版本，需重新查看当前值再确认。"""


class ProfileStore(Protocol):
    def load(self, baby_id: str) -> BabyProfile | None: ...
    def save_confirmed(self, profile: BabyProfile, *, expected_version: str | None) -> BabyProfile: ...


class SQLiteProfileStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS baby_defaults (baby TEXT PRIMARY KEY, version TEXT NOT NULL, amount_ml INTEGER NOT NULL CHECK(amount_ml BETWEEN 1 AND 500))")

    def load(self, baby_id: str) -> BabyProfile | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT version, amount_ml FROM baby_defaults WHERE baby = ?", (baby_id,)).fetchone()
        if row is None:
            return None
        return {"baby_id": baby_id, "version": row[0], "confirmed_defaults": {"amount_ml": row[1]}}

    def save_confirmed(self, profile: BabyProfile, *, expected_version: str | None) -> BabyProfile:
        """比较版本后写入：双窗口不能静默覆盖；读取到的‘老样子’也绑定此版本。"""
        defaults = profile["confirmed_defaults"]
        amount = defaults.get("amount_ml")
        if set(defaults) != {"amount_ml"} or type(amount) is not int or not 1 <= amount <= 500 or not profile["baby_id"]:
            raise ValueError("默认奶量必须是 1–500 的整数毫升数。")
        baby = profile["baby_id"]
        version = uuid4().hex
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version FROM baby_defaults WHERE baby = ?", (baby,)).fetchone()
            if (row[0] if row else None) != expected_version:
                raise ProfileConflict("默认奶量已变更，请重新核对后再保存。")
            db.execute("INSERT INTO baby_defaults VALUES (?, ?, ?) ON CONFLICT(baby) DO UPDATE SET version=excluded.version, amount_ml=excluded.amount_ml", (baby, version, amount))
        return {"baby_id": baby, "version": version, "confirmed_defaults": {"amount_ml": amount}}
