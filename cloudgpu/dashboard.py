from __future__ import annotations

import random
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from cloudgpu.snapshot import collect_snapshot


@dataclass(frozen=True)
class DashboardState:
    snapshot: object = None
    last_error: object = None
    last_started_at: object = None
    last_finished_at: object = None
    refreshing: bool = False
    paused: bool = False
    last_success_at: object = None
    stale: bool = False


class DashboardService:
    def __init__(
        self,
        config,
        *,
        adapters=None,
        env=None,
        clock=None,
        sleeper=None,
        random_func=None,
    ) -> None:
        self.config = config
        self.adapters = adapters
        self.env = env
        self._clock = clock or (
            lambda: datetime.now(timezone.utc)
        )
        self._random = random_func or random.random
        self._lock = threading.Lock()
        self._state = DashboardState()
        self._stop_event = threading.Event()
        self._paused_event = threading.Event()
        self._refresh_lock = threading.Lock()
        self._thread = None

    def refresh(self):
        if not self._refresh_lock.acquire(blocking=False):
            return None
        try:
            started = _now_text(self._clock())
            with self._lock:
                previous = self._state.snapshot
                previous_success = self._state.last_success_at
                self._state = DashboardState(
                    snapshot=previous,
                    last_error=self._state.last_error,
                    last_started_at=started,
                    last_finished_at=self._state.last_finished_at,
                    refreshing=True,
                    paused=self._state.paused,
                    last_success_at=self._state.last_success_at,
                )
            try:
                snapshot = collect_snapshot(
                    self.config,
                    adapters=self.adapters,
                    env=self.env,
                )
            except Exception as exc:
                with self._lock:
                    self._state = DashboardState(
                        snapshot=previous,
                        last_error=str(exc),
                        last_started_at=started,
                        last_finished_at=_now_text(self._clock()),
                        refreshing=False,
                        paused=self._state.paused,
                        last_success_at=(
                            self._state.last_success_at
                        ),
                    )
                return None
            finished_at = self._clock()
            finished = _now_text(finished_at)
            snapshot = _merge_target_statuses(
                previous, snapshot, self.config, finished, finished_at
            )
            all_failed = (
                snapshot.targets_total > 0
                and snapshot.targets_ok == 0
            )
            with self._lock:
                self._state = DashboardState(
                    snapshot=snapshot,
                    last_error=(
                        "所有 target 查询失败"
                        if all_failed else None
                    ),
                    last_started_at=started,
                    last_finished_at=finished,
                    refreshing=False,
                    paused=self._state.paused,
                    last_success_at=(
                        previous_success
                        if all_failed else finished
                    ),
                    stale=False,
                )
            if all_failed:
                return None
            return snapshot
        finally:
            self._refresh_lock.release()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._state = replace(
                self._state, paused=bool(paused)
            )
        if paused:
            self._paused_event.set()
        else:
            self._paused_event.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if (
            thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)
        self._thread = None

    def state(self) -> DashboardState:
        with self._lock:
            state = self._state
        return replace(
            state,
            stale=_is_stale(
                state, self.config, self._clock()
            ),
        )

    def next_delay(self) -> float:
        return max(
            0.0,
            float(self.config.interval)
            + self._random() * float(self.config.jitter),
        )

    def _run(self) -> None:
        self.refresh()
        while not self._stop_event.wait(self.next_delay()):
            if not self._paused_event.is_set():
                self.refresh()


def _merge_target_statuses(
    previous, snapshot, config, finished, now
):
    previous_statuses = {}
    if previous is not None:
        for status in getattr(previous, "target_statuses", ()) or ():
            previous_statuses[status.target] = status
    threshold = max(2.0 * float(config.interval), 30.0)
    merged = []
    for status in getattr(snapshot, "target_statuses", ()) or ():
        previous_status = previous_statuses.get(status.target)
        if status.ok:
            merged.append(
                replace(
                    status,
                    last_success_at=finished,
                    error_count=0,
                    last_error=None,
                    stale=_status_stale(
                        True, finished, now, threshold
                    ),
                )
            )
        else:
            last_success = (
                previous_status.last_success_at
                if previous_status is not None
                else status.last_success_at
            )
            previous_errors = (
                previous_status.error_count
                if previous_status is not None
                else 0
            )
            merged.append(
                replace(
                    status,
                    last_success_at=last_success,
                    error_count=previous_errors + 1,
                    stale=_status_stale(
                        False, last_success, now, threshold
                    ),
                )
            )
    return replace(snapshot, target_statuses=tuple(merged))


def _status_stale(ok, last_success_at, now, threshold) -> bool:
    if not ok:
        return True
    if not last_success_at:
        return True
    try:
        success = datetime.fromisoformat(
            str(last_success_at).replace("Z", "+00:00")
        )
    except ValueError:
        return True
    if success.tzinfo is None:
        success = success.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age = (now - success.astimezone(timezone.utc)).total_seconds()
    return age > threshold


def _status_dict(status):
    if status is None:
        return None
    return {
        "target": status.target,
        "platform": status.platform,
        "ok": status.ok,
        "checked_at": status.checked_at,
        "last_success_at": status.last_success_at,
        "error_count": status.error_count,
        "last_error": status.last_error,
        "stale": status.stale,
    }


def _statuses_by_target(snapshot):
    return {
        status.target: status
        for status in (
            getattr(snapshot, "target_statuses", ()) or ()
        )
    }


def snapshot_rows(snapshot) -> list:
    if snapshot is None:
        return []
    statuses = _statuses_by_target(snapshot)
    rows = []
    for item in snapshot.items:
        offer = item.offer
        rows.append(
            {
                "target": item.target,
                "platform": offer.platform,
                "service_kind": offer.service_kind,
                "gpu_model": offer.gpu_model,
                "region": offer.region,
                "free": offer.free,
                "total": offer.total,
                "price_per_hour": offer.price_per_hour,
                "gpu_memory_gb": offer.gpu_memory_gb,
                "machine_id": offer.machine_id,
                "description": offer.description,
                "url": offer.url,
                "charge_type": offer.charge_type,
                "extra": offer.extra or {},
                "target_status": _status_dict(
                    statuses.get(item.target)
                ),
            }
        )
    return rows


def snapshot_payload(state: DashboardState) -> dict:
    snapshot = state.snapshot
    if snapshot is None:
        offers = []
        errors = []
        checked_at = None
        targets_ok = 0
        targets_total = 0
        target_statuses = []
    else:
        statuses = _statuses_by_target(snapshot)
        offers = [
            {
                **item.offer.to_dict(),
                "target": item.target,
                "target_status": _status_dict(
                    statuses.get(item.target)
                ),
            }
            for item in snapshot.items
        ]
        errors = [
            {
                "target": error.target,
                "platform": error.platform,
                "error": error.error,
            }
            for error in snapshot.errors
        ]
        checked_at = snapshot.checked_at
        targets_ok = snapshot.targets_ok
        targets_total = snapshot.targets_total
        target_statuses = [
            _status_dict(status)
            for status in (
                getattr(snapshot, "target_statuses", ()) or ()
            )
        ]
    return {
        "checked_at": checked_at,
        "targets_ok": targets_ok,
        "targets_total": targets_total,
        "offers": offers,
        "errors": errors,
        "target_statuses": target_statuses,
        "last_error": state.last_error,
        "last_started_at": state.last_started_at,
        "last_finished_at": state.last_finished_at,
        "refreshing": state.refreshing,
        "paused": state.paused,
        "last_success_at": state.last_success_at,
        "stale": state.stale,
    }


def format_price(value) -> str:
    if value is None:
        return "-"
    return f"¥{value:.2f}"


def format_free(free, total) -> str:
    return f"{free}/{total if total is not None else '?'}"


def _is_stale(state, config, now: datetime) -> bool:
    if state.snapshot is None:
        return False
    if not state.last_success_at:
        return False
    try:
        success = datetime.fromisoformat(
            str(state.last_success_at).replace("Z", "+00:00")
        )
    except ValueError:
        return True
    if success.tzinfo is None:
        success = success.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age = (now - success.astimezone(timezone.utc)).total_seconds()
    threshold = max(2.0 * float(config.interval), 30.0)
    return age > threshold


def _now_text(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
