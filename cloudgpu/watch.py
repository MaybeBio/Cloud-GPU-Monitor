from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer, filter_offers
from cloudgpu.notify import AlertEvent, Notifier


def _default_warn(message: str) -> None:
    print(message, file=sys.stderr)


@dataclass
class WatchState:
    inventory: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)

    @staticmethod
    def inventory_key(platform: str, kind: str, model: str) -> str:
        return f"{platform}|{kind}|{model}"

    @staticmethod
    def failure_key(platform: str, kind: str) -> str:
        return f"{platform}|{kind}"

    @classmethod
    def load(cls, path, warn=None) -> "WatchState":
        warn = warn or _default_warn
        path = Path(path)
        if not path.exists():
            return cls()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warn(f"状态文件损坏，按空状态继续: {exc}")
            return cls()

        if not isinstance(payload, dict):
            warn("状态文件损坏，按空状态继续: 顶层不是对象")
            return cls()

        inventory = payload.get("inventory", {})
        failures = payload.get("failures", {})
        if not isinstance(inventory, dict) or not isinstance(failures, dict):
            warn("状态文件损坏，按空状态继续: inventory/failures 类型非法")
            return cls()

        clean_inventory = {}
        for key, value in inventory.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                warn("状态文件损坏，按空状态继续: inventory 条目非法")
                return cls()
            free = value.get("free")
            if isinstance(free, bool) or not isinstance(free, int) or free < 0:
                warn("状态文件损坏，按空状态继续: free 非法")
                return cls()
            checked_at = value.get("checked_at", "")
            if not isinstance(checked_at, str):
                warn("状态文件损坏，按空状态继续: checked_at 非法")
                return cls()
            clean_inventory[key] = {"free": free, "checked_at": checked_at}

        clean_failures = {}
        for key, value in failures.items():
            if not isinstance(key, str) or not isinstance(value, bool):
                warn("状态文件损坏，按空状态继续: failures 条目非法")
                return cls()
            clean_failures[key] = value

        return cls(clean_inventory, clean_failures)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "inventory": self.inventory,
            "failures": self.failures,
        }
        descriptor, temporary = tempfile.mkstemp(
            prefix=f"{path.name}.",
            dir=str(path.parent),
            text=True,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


def evaluate_success(
    offers: Sequence[GpuOffer],
    state: WatchState,
    *,
    platform: str,
    kinds: Sequence[str],
    gpu_patterns: Sequence[str],
    min_free: int,
    checked_at: str,
) -> list[AlertEvent]:
    events = []

    for kind in kinds:
        key = state.failure_key(platform, kind)
        if state.failures.get(key):
            state.failures[key] = False
            events.append(
                AlertEvent(
                    "recovery",
                    f"{platform} {kind} 监控恢复",
                    f"检查时间 {checked_at}",
                )
            )

    current_keys = set()
    for offer in offers:
        if offer.platform != platform or offer.service_kind not in kinds:
            continue
        key = state.inventory_key(platform, offer.service_kind, offer.gpu_model)
        current_keys.add(key)

        previous = state.inventory.get(key, {}).get("free")
        if isinstance(previous, bool) or not isinstance(previous, int):
            previous = None

        state.inventory[key] = {
            "free": offer.free,
            "checked_at": offer.checked_at or checked_at,
        }

        matches = bool(
            filter_offers([offer], gpu_patterns, min_free=0)
        )
        if matches and offer.free >= min_free:
            if previous is None or previous < min_free:
                events.append(
                    AlertEvent(
                        "available",
                        f"{platform} {offer.service_kind} "
                        f"{offer.display_name} 有卡",
                        _available_body(offer, checked_at),
                    )
                )

    for key, value in list(state.inventory.items()):
        parts = key.split("|", 2)
        if len(parts) != 3 or not isinstance(value, dict):
            continue
        key_platform, key_kind, _model = parts
        if (
            key_platform == platform
            and key_kind in kinds
            and key not in current_keys
        ):
            value["free"] = 0
            value["checked_at"] = checked_at

    return events


def evaluate_failure(
    platform: str,
    kind: str,
    error: Exception,
    state: WatchState,
    checked_at: str,
) -> list[AlertEvent]:
    key = state.failure_key(platform, kind)
    if state.failures.get(key):
        return []
    state.failures[key] = True
    return [
        AlertEvent(
            "failure",
            f"{platform} {kind} 监控失效",
            f"查询失败 {error}\n检查时间 {checked_at}",
        )
    ]


def _available_body(offer: GpuOffer, checked_at: str) -> str:
    memory = (
        f"{offer.gpu_memory_gb}G"
        if offer.gpu_memory_gb is not None
        else "未知"
    )
    lines = [
        f"空闲 {offer.free} 张",
        f"显存 {memory}",
        f"检查时间 {offer.checked_at or checked_at}",
    ]
    if offer.url:
        lines.append(offer.url)
    if offer.platform == "mornai":
        lines.append("晨涧云仅提供全平台空闲计数，非同机卡数")
    return "\n".join(lines)


@dataclass
class WatchOptions:
    platform: str
    kinds: tuple
    gpu_patterns: tuple
    min_free: int
    interval: float
    jitter: float
    once: bool
    quiet: bool
    state_path: Path
    json_output: bool = False


def run_watch(
    adapter,
    notifier: Notifier,
    state: WatchState,
    options: WatchOptions,
    *,
    sleeper=None,
    clock=None,
    random_func=None,
    max_cycles=None,
    stream=None,
) -> int:
    if options.interval < 5:
        raise ValueError("interval 不能小于 5 秒")
    if options.jitter < 0:
        raise ValueError("jitter 不能为负数")
    if options.min_free < 1:
        raise ValueError("min_free 不能小于 1")

    sleeper = sleeper or time.sleep
    clock = clock or (lambda: datetime.now(timezone.utc))
    random_func = random_func or random.uniform
    output = stream or sys.stdout
    cycles = 0

    try:
        while True:
            cycles += 1
            now = clock()
            checked_at = _format_time(now)
            events = []
            offers = []
            ok_kinds = []
            failed_kinds = []

            for kind in options.kinds:
                try:
                    offers.extend(adapter.list_offers(kind=kind))
                    ok_kinds.append(kind)
                except AdapterError as exc:
                    failed_kinds.append(kind)
                    events.extend(
                        evaluate_failure(
                            options.platform,
                            kind,
                            exc,
                            state,
                            checked_at,
                        )
                    )

            if ok_kinds:
                events.extend(
                    evaluate_success(
                        offers,
                        state,
                        platform=options.platform,
                        kinds=tuple(ok_kinds),
                        gpu_patterns=options.gpu_patterns,
                        min_free=options.min_free,
                        checked_at=checked_at,
                    )
                )

            try:
                state.save(options.state_path)
            except OSError as exc:
                print(f"状态保存失败: {exc}", file=sys.stderr)

            for event in events:
                try:
                    notifier.send(event)
                except Exception as exc:
                    print(f"通知失败: {exc}", file=sys.stderr)

            if not options.quiet:
                matched = filter_offers(
                    offers,
                    options.gpu_patterns,
                    min_free=options.min_free,
                )
                line = (
                    f"[{now.strftime('%H:%M:%S')}] "
                    f"检查完成，有卡 {len(matched)} 个"
                )
                if failed_kinds:
                    line += f"，失败 {','.join(failed_kinds)}"
                print(line, file=output)

            if options.once:
                if options.json_output:
                    print(
                        json.dumps(
                            {
                                "events": [
                                    asdict(event) for event in events
                                ],
                                "inventory": state.inventory,
                                "failures": state.failures,
                            },
                            ensure_ascii=False,
                        ),
                        file=output,
                    )
                return 0 if ok_kinds else 3

            if max_cycles is not None and cycles >= max_cycles:
                return 0

            sleeper(options.interval + random_func(0, options.jitter))
    except KeyboardInterrupt:
        return 0


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
