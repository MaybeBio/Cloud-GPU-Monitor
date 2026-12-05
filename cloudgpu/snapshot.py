from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Optional

from cloudgpu.errors import AdapterError
from cloudgpu.jobs import build_jobs
from cloudgpu.models import GpuOffer, filter_offers


@dataclass(frozen=True)
class SnapshotItem:
    target: str
    offer: GpuOffer


@dataclass(frozen=True)
class SnapshotError:
    target: str
    platform: str
    error: str


@dataclass(frozen=True)
class TargetStatus:
    target: str
    platform: str
    ok: bool
    checked_at: str
    last_success_at: Optional[str] = None
    error_count: int = 0
    last_error: Optional[str] = None
    stale: bool = False


@dataclass(frozen=True)
class Snapshot:
    items: tuple
    errors: tuple
    checked_at: str
    targets_ok: int
    targets_total: int
    target_statuses: tuple = ()


class _NullNotifier:
    def send(self, event) -> None:
        pass


def _null_builder(names):
    return _NullNotifier()


def collect_snapshot(
    config,
    *,
    adapters=None,
    env=None,
    clock=None,
    platforms=None,
) -> Snapshot:
    targets = tuple(
        target
        for target in config.targets
        if not platforms or target.platform in platforms
    )
    now = (
        clock()
        if clock is not None
        else datetime.now(timezone.utc)
    )
    checked_at = _format_time(now)

    items = []
    errors = []
    statuses = []
    seen = set()
    targets_ok = 0

    for target in targets:
        single = replace(config, targets=(target,))
        try:
            jobs = build_jobs(
                single,
                adapters=adapters,
                notifier_builder=_null_builder,
                env=env,
            )
            job = jobs[0]
            target_offers = []
            for kind in job.kinds:
                fetched = job.fetch_offers(kind)
                target_offers.extend(
                    filter_offers(
                        fetched,
                        job.gpu_patterns,
                        job.min_free,
                    )
                )
        except (AdapterError, ValueError) as exc:
            errors.append(
                SnapshotError(
                    target=target.name,
                    platform=target.platform,
                    error=str(exc),
                )
            )
            statuses.append(
                TargetStatus(
                    target=target.name,
                    platform=target.platform,
                    ok=False,
                    checked_at=checked_at,
                    last_success_at=None,
                    error_count=1,
                    last_error=str(exc),
                    stale=True,
                )
            )
            continue

        targets_ok += 1
        statuses.append(
            TargetStatus(
                target=target.name,
                platform=target.platform,
                ok=True,
                checked_at=checked_at,
                last_success_at=None,
                error_count=0,
                last_error=None,
                stale=False,
            )
        )
        for offer in target_offers:
            key = (
                target.name,
                offer.platform,
                offer.service_kind,
                offer.region,
                offer.gpu_model,
                offer.machine_id,
            )
            if key in seen:
                continue
            seen.add(key)
            items.append(SnapshotItem(target.name, offer))

    items.sort(
        key=lambda item: (
            item.offer.price_per_hour is None,
            item.offer.price_per_hour or 0,
            -item.offer.free,
            item.offer.platform,
            item.offer.gpu_model,
            item.offer.region or "",
            item.offer.machine_id or "",
        )
    )
    return Snapshot(
        items=tuple(items),
        errors=tuple(errors),
        checked_at=checked_at,
        targets_ok=targets_ok,
        targets_total=len(targets),
        target_statuses=tuple(statuses),
    )


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
