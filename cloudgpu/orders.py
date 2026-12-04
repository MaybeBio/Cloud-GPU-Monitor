from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path.home() / ".cloudgpu" / "orders.db"


class OrderConflictError(RuntimeError):
    """存在未解决订单，不能创建新订单。"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    instance_name TEXT NOT NULL UNIQUE,
    machine_id TEXT NOT NULL,
    gpu_model TEXT NOT NULL,
    gpu_count INTEGER NOT NULL,
    image_id TEXT NOT NULL,
    hourly_total REAL,
    status TEXT NOT NULL,
    instance_uuid TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    response TEXT
)
"""


def read_blocking_orders(path):
    path = Path(path)
    if not path.exists():
        return []
    conn = sqlite3.connect(
        f"file:{path}?mode=ro", uri=True
    )
    try:
        rows = conn.execute(
            """
            SELECT * FROM orders
            WHERE status IN ('submitting', 'unknown')
            ORDER BY id
            """
        ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(
            f"读取订单台账失败: {exc}"
        ) from None
    finally:
        conn.close()
    return [dict(row) for row in rows]


class OrderStore:
    def __init__(self, path=None, clock=None) -> None:
        self.path = (
            Path(path).expanduser() if path else DEFAULT_DB
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (
            lambda: datetime.now(timezone.utc)
        )
        self._init()

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(_SCHEMA)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _connect(self):
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        return conn

    def _now(self) -> str:
        value = self._clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    def create_intent(
        self,
        *,
        instance_name: str,
        machine_id: str,
        gpu_model: str,
        gpu_count: int,
        image_id: str,
        hourly_total,
    ) -> int:
        now = self._now()
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO orders (
                        platform, instance_name, machine_id,
                        gpu_model, gpu_count, image_id,
                        hourly_total, status, created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "autodl",
                        instance_name,
                        machine_id,
                        gpu_model,
                        gpu_count,
                        image_id,
                        hourly_total,
                        "submitting",
                        now,
                        now,
                    ),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError:
            raise ValueError(
                f"实例名已存在: {instance_name}"
            ) from None

    def create_intent_if_clear(
        self,
        *,
        instance_name: str,
        machine_id: str,
        gpu_model: str,
        gpu_count: int,
        image_id: str,
        hourly_total,
    ) -> int:
        now = self._now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            blocking = conn.execute(
                """
                SELECT 1 FROM orders
                WHERE status IN ('submitting', 'unknown')
                LIMIT 1
                """
            ).fetchone()
            if blocking is not None:
                conn.rollback()
                raise OrderConflictError(
                    "存在未解决的订单，请先对账"
                )
            cursor = conn.execute(
                """
                INSERT INTO orders (
                    platform, instance_name, machine_id,
                    gpu_model, gpu_count, image_id,
                    hourly_total, status, created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "autodl",
                    instance_name,
                    machine_id,
                    gpu_model,
                    gpu_count,
                    image_id,
                    hourly_total,
                    "submitting",
                    now,
                    now,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
        except OrderConflictError:
            raise
        except sqlite3.IntegrityError:
            conn.rollback()
            raise ValueError(
                f"实例名已存在: {instance_name}"
            ) from None
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def mark_created(
        self, order_id: int, instance_uuid: str
    ) -> None:
        if not isinstance(instance_uuid, str) or not instance_uuid:
            raise ValueError("instance_uuid 不能为空")
        self._transition(
            order_id,
            {"submitting", "unknown"},
            "created",
            instance_uuid=instance_uuid,
        )

    def mark_status(
        self, order_id: int, status: str, error=None
    ) -> None:
        allowed = {
            "submitting": {"sold_out", "rejected", "unknown"},
            "unknown": {"not_created"},
        }
        row = self.get(order_id)
        if row is None:
            raise ValueError(f"订单不存在: {order_id}")
        if status not in allowed.get(row["status"], set()):
            raise ValueError(
                f"订单 {order_id} 不能从 {row['status']} "
                f"转为 {status}"
            )
        self._update(
            order_id, status=status, error=error
        )

    def resolve_not_created(self, order_id: int) -> None:
        row = self.get(order_id)
        if row is None:
            raise ValueError(f"订单不存在: {order_id}")
        if row["status"] not in ("submitting", "unknown"):
            raise ValueError(
                f"订单 {order_id} 当前状态不可解决: "
                f"{row['status']}"
            )
        self._update(
            order_id,
            status="not_created",
            error=row["error"],
        )

    def blocking(self) -> list:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE status IN ('submitting', 'unknown')
                ORDER BY id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def all(self) -> list:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, order_id: int):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE id = ?",
                (order_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def has_name(self, instance_name: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM orders WHERE instance_name = ?",
                (instance_name,),
            ).fetchone()
        return row is not None

    def _transition(
        self,
        order_id: int,
        from_statuses: set,
        status: str,
        *,
        instance_uuid=None,
    ) -> None:
        row = self.get(order_id)
        if row is None:
            raise ValueError(f"订单不存在: {order_id}")
        if row["status"] not in from_statuses:
            raise ValueError(
                f"订单 {order_id} 不能从 {row['status']} "
                f"转为 {status}"
            )
        self._update(
            order_id,
            status=status,
            instance_uuid=instance_uuid,
        )

    def _update(
        self,
        order_id: int,
        *,
        status: str,
        error=None,
        instance_uuid=None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE orders
                SET status = ?, error = ?,
                    instance_uuid = COALESCE(?, instance_uuid),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    error,
                    instance_uuid,
                    self._now(),
                    order_id,
                ),
            )
