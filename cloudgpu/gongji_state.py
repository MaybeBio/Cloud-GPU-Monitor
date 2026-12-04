from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.lock import FileLock

DEFAULT_PENDING = Path.home() / ".cloudgpu" / "gongji_pending.json"
DEFAULT_TTL = Path.home() / ".cloudgpu" / "gongji_ttl.json"

_BLOCKING = {"submitting", "unknown"}


class GongjiStateError(RuntimeError):
    """pending/TTL 台账损坏或结构非法。"""


class GongjiPendingStore:
    def __init__(self, path=None, clock=None) -> None:
        self.path = (
            Path(path).expanduser() if path else DEFAULT_PENDING
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (
            lambda: datetime.now(timezone.utc)
        )

    def all(self) -> list:
        return list(self._load()["entries"])

    def blocking(self) -> list:
        return [
            entry
            for entry in self._load()["entries"]
            if entry.get("status") in _BLOCKING
        ]

    def has_name(self, name: str) -> bool:
        return any(
            entry.get("name") == name
            for entry in self._load()["entries"]
        )

    def add_submitting(
        self,
        *,
        name: str,
        image: str,
        mark: str,
        resource: dict,
        ttl_seconds=None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("name 不能为空")
        with self._lock():
            data = self._load()
            if any(
                entry.get("status") in _BLOCKING
                for entry in data["entries"]
            ):
                raise ValueError(
                    "存在未解决的共绩任务，请先 reconcile"
                )
            if any(
                entry.get("name") == name
                for entry in data["entries"]
            ):
                raise ValueError(f"任务名已存在: {name}")
            now = self._now()
            data["entries"].append(
                {
                    "name": name,
                    "status": "submitting",
                    "task_id": None,
                    "image": image,
                    "mark": mark,
                    "resource": dict(resource),
                    "ttl_seconds": ttl_seconds,
                    "created_at": now,
                    "updated_at": now,
                    "error": None,
                }
            )
            self._save(data)

    def mark_created(self, name: str, task_id: int) -> None:
        self._update(
            name,
            {"submitting", "unknown"},
            "created",
            task_id=task_id,
        )

    def mark_rejected(self, name: str, error: str) -> None:
        self._update(
            name, {"submitting"}, "rejected", error=error
        )

    def mark_unknown(self, name: str, error: str) -> None:
        self._update(
            name, {"submitting"}, "unknown", error=error
        )

    def resolve_not_created(self, name: str) -> None:
        self._update(
            name, {"submitting", "unknown"}, "not_created"
        )

    def _update(
        self,
        name: str,
        allowed,
        status: str,
        *,
        task_id=None,
        error=None,
    ) -> None:
        with self._lock():
            data = self._load()
            for entry in data["entries"]:
                if entry.get("name") != name:
                    continue
                if entry.get("status") not in allowed:
                    raise ValueError(
                        f"任务 {name} 不能从 "
                        f"{entry.get('status')} 转为 {status}"
                    )
                entry["status"] = status
                if task_id is not None:
                    entry["task_id"] = task_id
                if error is not None:
                    entry["error"] = error
                entry["updated_at"] = self._now()
                self._save(data)
                return
            raise ValueError(f"任务不存在: {name}")

    def _lock(self):
        return FileLock(str(self.path) + ".lock")

    def _load(self) -> dict:
        if not self.path.exists():
            return {"entries": []}
        try:
            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise GongjiStateError(
                f"共绩 pending 台账损坏: {self.path}: {exc}"
            ) from None
        if not isinstance(data, dict) or not isinstance(
            data.get("entries"), list
        ):
            raise GongjiStateError(
                f"共绩 pending 台账结构非法: {self.path}"
            )
        names = set()
        for entry in data["entries"]:
            if not isinstance(entry, dict):
                raise GongjiStateError(
                    "共绩 pending 台账条目不是对象"
                )
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                raise GongjiStateError(
                    "共绩 pending 台账任务名非法"
                )
            if name in names:
                raise GongjiStateError(
                    f"共绩 pending 台账任务名重复: {name}"
                )
            names.add(name)
        return data

    def _save(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _now(self) -> str:
        value = self._clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )


class GongjiTtlStore:
    def __init__(self, path=None, clock=None) -> None:
        self.path = (
            Path(path).expanduser() if path else DEFAULT_TTL
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (
            lambda: datetime.now(timezone.utc)
        )

    def all(self) -> list:
        data = self._load()
        rows = []
        for key, entry in data["entries"].items():
            item = dict(entry)
            item["task_id"] = int(key)
            rows.append(item)
        rows.sort(key=lambda item: item["expire_at"])
        return rows

    def register(
        self,
        task_id: int,
        ttl_seconds: int,
        name: str,
        auto_release: bool = True,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        with self._lock():
            data = self._load()
            data["entries"][str(task_id)] = {
                "expire_at": self._now_epoch()
                + int(ttl_seconds),
                "ttl_seconds": int(ttl_seconds),
                "name": name,
                "auto_release": bool(auto_release),
            }
            self._save(data)

    def unregister(self, task_id: int) -> None:
        with self._lock():
            data = self._load()
            data["entries"].pop(str(task_id), None)
            self._save(data)

    def list_expiring(self) -> list:
        now = self._now_epoch()
        rows = self.all()
        for row in rows:
            row["expires_in"] = round(
                row["expire_at"] - now, 1
            )
            row["expired"] = row["expire_at"] <= now
        return rows

    def _lock(self):
        return FileLock(str(self.path) + ".lock")

    def _load(self) -> dict:
        if not self.path.exists():
            return {"entries": {}}
        try:
            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise GongjiStateError(
                f"共绩 TTL 台账损坏: {self.path}: {exc}"
            ) from None
        if not isinstance(data, dict) or not isinstance(
            data.get("entries"), dict
        ):
            raise GongjiStateError(
                f"共绩 TTL 台账结构非法: {self.path}"
            )
        clean = {}
        for key, entry in data["entries"].items():
            if not str(key).isdigit():
                raise GongjiStateError(
                    f"共绩 TTL 台账 task_id 非法: {key}"
                )
            if (
                not isinstance(entry, dict)
                or not isinstance(
                    entry.get("expire_at"), (int, float)
                )
            ):
                raise GongjiStateError(
                    f"共绩 TTL 台账条目非法: {key}"
                )
            clean[str(key)] = entry
        return {"entries": clean}

    def _save(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value

    def _now_epoch(self) -> float:
        return self._now().timestamp()
