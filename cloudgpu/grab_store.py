from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_PATH = Path.home() / ".cloudgpu" / "grab.db"

_COLUMNS = (
    "target",
    "phase",
    "instance_name",
    "order_id",
    "image_id",
    "count",
    "max_hourly",
    "attempts",
    "consecutive_errors",
    "last_machine",
    "last_price",
    "message",
    "created_at",
    "updated_at",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS grab_runs (
    target TEXT PRIMARY KEY,
    phase TEXT,
    instance_name TEXT,
    order_id INTEGER,
    image_id TEXT,
    count INTEGER,
    max_hourly REAL,
    attempts INTEGER,
    consecutive_errors INTEGER,
    last_machine TEXT,
    last_price REAL,
    message TEXT,
    created_at TEXT,
    updated_at TEXT
)
"""

_SELECT = (
    "SELECT "
    + ", ".join(_COLUMNS)
    + " FROM grab_runs WHERE target = ?"
)
_INSERT = (
    "INSERT OR REPLACE INTO grab_runs ("
    + ", ".join(_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in _COLUMNS)
    + ")"
)


class GrabStoreError(ValueError):
    """抢卡状态库损坏或读写失败。"""


@dataclass(frozen=True)
class GrabRun:
    target: str
    phase: str
    instance_name: Optional[str]
    order_id: Optional[int]
    image_id: Optional[str]
    count: int
    max_hourly: Optional[float]
    attempts: int
    consecutive_errors: int
    last_machine: Optional[str]
    last_price: Optional[float]
    message: str
    created_at: str
    updated_at: str


class GrabStore:
    def __init__(self, path=None, clock=None) -> None:
        self.path = (
            Path(path).expanduser() if path else DEFAULT_PATH
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (
            lambda: datetime.now(timezone.utc)
        )
        self._initialize()

    def load(self, target: str) -> Optional[GrabRun]:
        rows = self._query(
            _SELECT, (target,), "读取抢卡状态失败"
        )
        if not rows:
            return None
        return GrabRun(**rows[0])

    def save(self, run: GrabRun) -> None:
        values = tuple(getattr(run, name) for name in _COLUMNS)
        self._write(_INSERT, values, "保存抢卡状态失败")

    def delete(self, target: str) -> None:
        self._write(
            "DELETE FROM grab_runs WHERE target = ?",
            (target,),
            "删除抢卡状态失败",
        )

    def _initialize(self) -> None:
        self._write(_SCHEMA, (), "打开抢卡状态库失败")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, sql, params, action):
        conn = None
        try:
            conn = self._connect()
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise GrabStoreError(
                f"{action}: {self.path}: {exc}"
            ) from None
        finally:
            if conn is not None:
                conn.close()
        return [dict(row) for row in rows]

    def _write(self, sql, params, action):
        conn = None
        try:
            conn = self._connect()
            conn.execute(sql, params)
            conn.commit()
        except sqlite3.Error as exc:
            raise GrabStoreError(
                f"{action}: {self.path}: {exc}"
            ) from None
        finally:
            if conn is not None:
                conn.close()
