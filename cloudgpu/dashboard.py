from __future__ import annotations

import random
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from cloudgpu.errors import safe_error_text
from cloudgpu.fields import extra_fields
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
    autodl_balance: object = None
    autodl_expiry: tuple = ()
    autodl_error: object = None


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
        self._autodl_lock = threading.Lock()
        self._autodl_cache = (None, (), None)
        self._autodl_cache_at = None
        self._autodl_worker = None
        self._machine_lock = threading.Lock()
        self._machine_cache = {}
        self._machine_cache_at = {}
        self._thread = None

    def refresh(self):
        if not self._refresh_lock.acquire(blocking=False):
            return None
        try:
            started = _now_text(self._clock())
            with self._lock:
                previous = self._state.snapshot
                previous_success = self._state.last_success_at
                previous_balance = self._state.autodl_balance
                previous_expiry = self._state.autodl_expiry
                previous_autodl_error = self._state.autodl_error
                self._state = DashboardState(
                    snapshot=previous,
                    last_error=self._state.last_error,
                    last_started_at=started,
                    last_finished_at=self._state.last_finished_at,
                    refreshing=True,
                    paused=self._state.paused,
                    last_success_at=self._state.last_success_at,
                    autodl_balance=previous_balance,
                    autodl_expiry=previous_expiry,
                    autodl_error=previous_autodl_error,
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
                        autodl_balance=previous_balance,
                        autodl_expiry=previous_expiry,
                        autodl_error=previous_autodl_error,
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
                    autodl_balance=previous_balance,
                    autodl_expiry=previous_expiry,
                    autodl_error=previous_autodl_error,
                )
            self._start_autodl_refresh(finished_at)
            if all_failed:
                return None
            return snapshot
        finally:
            self._refresh_lock.release()

    def autodl_machines(
        self, region, gpu_model, *, min_idle: int = 0
    ):
        """按需查询 AutoDL 某地区某型号的机器明细。"""
        if not isinstance(region, str) or not region:
            raise ValueError("region 不能为空")
        if not isinstance(gpu_model, str) or not gpu_model:
            raise ValueError("gpu_model 不能为空")
        if (
            isinstance(min_idle, bool)
            or not isinstance(min_idle, int)
            or min_idle < 0
        ):
            raise ValueError("min_idle 必须是非负整数")
        now = self._clock()
        key = (region, gpu_model, min_idle)
        with self._machine_lock:
            cached_at = self._machine_cache_at.get(key)
            if (
                cached_at is not None
                and (now - cached_at).total_seconds() < 30
            ):
                return self._machine_cache[key]
        settings = (
            getattr(self.config, "platforms", {}) or {}
        ).get("autodl") or {}
        adapter = (self.adapters or {}).get("autodl")
        if adapter is None:
            from cloudgpu.adapters.autodl import AutoDLAdapter
            adapter = AutoDLAdapter(
                token_file=settings.get("token_file"),
                env=self.env,
            )
        rows = adapter.list_machines(
            region=region,
            gpu_model=gpu_model,
            min_idle=min_idle,
        )
        with self._machine_lock:
            self._machine_cache[key] = rows
            self._machine_cache_at[key] = now
        return rows

    def _start_autodl_refresh(self, now) -> None:
        settings = (
            getattr(self.config, "platforms", {}) or {}
        ).get("autodl") or {}
        if not settings.get("show_balance"):
            return
        worker = self._autodl_worker
        if worker is not None and worker.is_alive():
            return
        worker = threading.Thread(
            target=self._autodl_background,
            args=(now,),
            daemon=True,
        )
        self._autodl_worker = worker
        worker.start()

    def _autodl_background(self, now) -> None:
        try:
            balance, expiry, error = self._refresh_autodl(now)
        except Exception as exc:
            balance, expiry = None, ()
            error = f"余额查询失败: {safe_error_text(exc)}"
        with self._lock:
            self._state = replace(
                self._state,
                autodl_balance=balance,
                autodl_expiry=expiry,
                autodl_error=error,
            )

    def _refresh_autodl(self, now):
        settings = (
            getattr(self.config, "platforms", {}) or {}
        ).get("autodl") or {}
        if not settings.get("show_balance"):
            return None, (), None
        cached_at = self._autodl_cache_at
        if (
            cached_at is not None
            and (now - cached_at).total_seconds() < 300
        ):
            return self._autodl_cache
        with self._autodl_lock:
            cached_at = self._autodl_cache_at
            if (
                cached_at is not None
                and (now - cached_at).total_seconds() < 300
            ):
                return self._autodl_cache
            result = self._fetch_autodl(settings, now)
            self._autodl_cache = result
            self._autodl_cache_at = now
            return result

    def _fetch_autodl(self, settings, now):
        adapter = (self.adapters or {}).get("autodl")
        try:
            if adapter is None:
                from cloudgpu.adapters.autodl import AutoDLAdapter
                adapter = AutoDLAdapter(
                    token_file=settings.get("token_file"),
                    env=self.env,
                )
            rows = adapter.list_instances()
        except Exception as exc:
            return (
                None, (),
                f"实例查询失败: {safe_error_text(exc)}",
            )
        if not rows:
            return None, (), None
        days = float(settings.get("expiry_days", 3))
        expiring = tuple(
            row for row in rows
            if _deadline_within(row.deadline, days, now)
        )
        try:
            wallet = adapter.wallet_balance()
        except Exception as exc:
            return (
                None, expiring,
                f"余额查询失败: {safe_error_text(exc)}",
            )
        assets = float(wallet["assets"]) / 1000
        voucher = float(wallet["voucher_balance"]) / 1000
        minimum = settings.get("min_balance")
        return (
            {
                "assets": assets,
                "voucher": voucher,
                "min": minimum,
                "low": (
                    minimum is not None
                    and assets < float(minimum)
                ),
            },
            expiring,
            None,
        )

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
                        finished, now, threshold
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
                        last_success, now, threshold
                    ),
                )
            )
    return replace(snapshot, target_statuses=tuple(merged))


def _status_stale(last_success_at, now, threshold) -> bool:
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


def snapshot_payload(
    state: DashboardState,
    *,
    include_account: bool = True,
    include_detail_fields: bool = False,
) -> dict:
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
                **(
                    {"detail_fields": extra_fields(item.offer)}
                    if include_detail_fields else {}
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
        "autodl_balance": (
            state.autodl_balance if include_account else None
        ),
        "autodl_expiry": (
            [
                {
                    "uuid": row.uuid,
                    "name": row.name,
                    "deadline": row.deadline,
                }
                for row in (state.autodl_expiry or ())
            ]
            if include_account else []
        ),
        "autodl_error": (
            state.autodl_error if include_account else None
        ),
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


def _deadline_within(value, days: float, now) -> bool:
    if not value:
        return False
    try:
        deadline = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    remaining = (deadline - now).total_seconds()
    return 0 <= remaining <= days * 86400


def _now_text(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
