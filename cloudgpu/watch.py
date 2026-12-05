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
from typing import Callable, Optional, Sequence

from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
)
from cloudgpu.models import GpuOffer, filter_offers
from cloudgpu.notify import AlertEvent, Notifier
from cloudgpu.timefmt import format_cst


def _default_warn(message: str) -> None:
    print(message, file=sys.stderr)


@dataclass
class WatchState:
    inventory: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)

    @staticmethod
    def inventory_key(
        platform: str,
        kind: str,
        model: str,
        region=None,
        machine_id=None,
        target: str = "",
    ) -> str:
        if not region and not machine_id:
            key = f"{platform}|{kind}|{model}"
        else:
            machine = (machine_id or "").replace("|", "%7C")
            key = (
                f"{platform}|{kind}|{region or ''}|{model}|"
                f"{machine}"
            )
        if target:
            key = f"{key}|{target.replace('|', '%7C')}"
        return key

    @staticmethod
    def failure_key(platform: str, kind: str, scope=None) -> str:
        if scope is None:
            return f"{platform}|{kind}"
        return f"{platform}|{kind}|{scope}"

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

        version = payload.get("version", 1)
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version not in (1, 2)
        ):
            warn(f"状态文件版本不支持，按空状态继续: {version}")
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
            "version": 2,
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
    reset_prefixes: Sequence[str] = (),
    failure_scope=None,
    target: str = "",
    machine_ids: Sequence[str] = (),
) -> list[AlertEvent]:
    events = []

    for kind in kinds:
        key = state.failure_key(platform, kind, failure_scope)
        if state.failures.get(key):
            state.failures[key] = False
            events.append(
                AlertEvent(
                    "recovery",
                    f"{platform} {kind} 监控恢复",
                    f"检查时间 {format_cst(checked_at)}",
                )
            )

    current_keys = set()
    escaped_target = target.replace("|", "%7C")
    for offer in offers:
        if offer.platform != platform or offer.service_kind not in kinds:
            continue
        key = state.inventory_key(
            platform,
            offer.service_kind,
            offer.gpu_model,
            offer.region,
            offer.machine_id,
            target=target,
        )
        current_keys.add(key)

        previous = state.inventory.get(key, {}).get("free")
        if isinstance(previous, bool) or not isinstance(previous, int):
            previous = None

        state.inventory[key] = {
            "free": offer.free,
            "checked_at": offer.checked_at or checked_at,
        }

        matches = bool(
            filter_offers(
                [offer],
                gpu_patterns,
                min_free=0,
                machine_ids=machine_ids,
            )
        )
        if matches and offer.free >= min_free:
            if previous is None or previous < min_free:
                events.append(
                    AlertEvent(
                        "available",
                        _available_title(offer),
                        _available_body(offer, checked_at),
                    )
                )

    for key, value in list(state.inventory.items()):
        parts = _inventory_parts(key)
        if parts is None or not isinstance(value, dict):
            continue
        key_platform, key_kind, _region, _model, _machine, key_target = parts
        if (key_target or "") != escaped_target:
            continue
        if reset_prefixes and not any(
            key.startswith(prefix) for prefix in reset_prefixes
        ):
            continue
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
    credential_hint=None,
    scope=None,
) -> list[AlertEvent]:
    key = state.failure_key(platform, kind, scope)
    if state.failures.get(key):
        return []
    state.failures[key] = True
    if isinstance(error, (AuthFailedError, AuthRequiredError)):
        hint = credential_hint or _credential_hint(platform)
        return [
            AlertEvent(
                "failure",
                f"{platform} {kind} 凭据失效",
                f"查询失败 {error}\n{hint}\n检查时间 {format_cst(checked_at)}",
            )
        ]
    return [
        AlertEvent(
            "failure",
            f"{platform} {kind} 监控失效",
            f"查询失败 {error}\n检查时间 {format_cst(checked_at)}",
        )
    ]


def _credential_hint(platform: str, token_file=None) -> str:
    if platform == "gpushare":
        path = (
            str(token_file)
            if token_file
            else "~/.cloudgpu/gpushare.token"
        )
        return (
            f"gpu_share_token 可能已过期，请重新复制到 {path}，"
            "或更新 CLOUDGPU_GPUSHARE_TOKEN"
        )
    if platform == "autodl":
        path = (
            str(token_file)
            if token_file
            else "~/.cloudgpu/autodl.token"
        )
        return (
            f"AutoDL token 可能已过期，请重新复制 Authorization 到 "
            f"{path}，或更新 CLOUDGPU_AUTODL_TOKEN"
        )
    if platform == "gongji":
        path = (
            str(token_file)
            if token_file
            else "~/.cloudgpu/gongji.token"
        )
        return (
            f"共绩 token 可能已过期，请重新复制到 {path}，"
            "或更新 CLOUDGPU_GONGJI_TOKEN"
        )
    return "平台凭据可能已过期，请重新获取 token"


def _available_title(offer: GpuOffer) -> str:
    parts = [offer.platform]
    if offer.region:
        parts.append(offer.region)
    elif offer.service_kind:
        parts.append(offer.service_kind)
    if offer.service_kind == "machine" and offer.machine_id:
        parts.append(offer.machine_id)
    parts.append(offer.display_name)
    parts.append("有卡")
    return " ".join(parts)


def _available_body(offer: GpuOffer, checked_at: str) -> str:
    memory = (
        f"{offer.gpu_memory_gb}G"
        if offer.gpu_memory_gb is not None
        else "未知"
    )
    lines = [
        f"空闲 {offer.free} 张",
        f"显存 {memory}",
        f"检查时间 {format_cst(offer.checked_at or checked_at)}",
    ]
    if offer.url:
        lines.append(offer.url)
    if offer.service_kind == "region":
        lines.append("地区级空闲数，非同机卡数")
    if offer.service_kind == "machine":
        if offer.price_per_hour is not None:
            lines.append(
                f"价格 ¥{offer.price_per_hour:.2f}/时/卡"
            )
        extra = offer.extra or {}
        if extra.get("highest_cuda_version"):
            lines.append(f"CUDA {extra['highest_cuda_version']}")
        if extra.get("cpu_name"):
            lines.append(f"CPU {extra['cpu_name']}")
    if offer.platform == "gpugeek":
        lines.append("GPUGeek 云端为规格级空闲数，非同机卡数")
        if offer.price_per_hour is not None:
            lines.append(
                f"价格 ¥{offer.price_per_hour:.2f}/时/卡"
            )
        extra = offer.extra or {}
        if extra.get("cpu_name"):
            lines.append(f"CPU {extra['cpu_name']}")
    if offer.platform == "mornai":
        lines.append("晨涧云仅提供全平台空闲计数，非同机卡数")
    return "\n".join(lines)


def _inventory_parts(key: str):
    parts = key.split("|")
    if len(parts) == 3:
        return parts[0], parts[1], None, parts[2], None, None
    if len(parts) == 4:
        return parts[0], parts[1], None, parts[2], None, parts[3]
    if len(parts) == 5:
        return (
            parts[0],
            parts[1],
            parts[2] or None,
            parts[3],
            parts[4] or None,
            None,
        )
    if len(parts) == 6:
        return (
            parts[0],
            parts[1],
            parts[2] or None,
            parts[3],
            parts[4] or None,
            parts[5],
        )
    return None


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
    reset_prefixes: tuple = ()
    credential_hint: str = ""


@dataclass
class WatchJob:
    name: str
    platform: str
    kinds: tuple
    gpu_patterns: tuple
    min_free: int
    fetch_offers: Callable
    machine_ids: tuple = ()
    reset_prefixes: tuple = ()
    credential_hint: str = ""
    notifier: object = None


@dataclass
class SchedulerOptions:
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
    fetch_offers=None,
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
    fetch = fetch_offers or (
        lambda kind: adapter.list_offers(kind=kind)
    )
    cycles = 0
    auth_hints = set()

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
                    offers.extend(fetch(kind))
                    ok_kinds.append(kind)
                except (AdapterError, ValueError) as exc:
                    failed_kinds.append(kind)
                    events.extend(
                        evaluate_failure(
                            options.platform,
                            kind,
                            exc,
                            state,
                            checked_at,
                            credential_hint=(
                                options.credential_hint or None
                            ),
                        )
                    )
                    if isinstance(
                        exc, (AuthFailedError, AuthRequiredError)
                    ) and kind not in auth_hints:
                        hint = (
                            options.credential_hint
                            or _credential_hint(options.platform)
                        )
                        print(f"提醒: {hint}", file=sys.stderr)
                        auth_hints.add(kind)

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
                        reset_prefixes=options.reset_prefixes,
                    )
                )
                for kind in ok_kinds:
                    auth_hints.discard(kind)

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
                                "kind": (
                                    options.kinds[0]
                                    if len(options.kinds) == 1
                                    else "both"
                                ),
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


def run_watch_jobs(
    jobs,
    state: WatchState,
    options: SchedulerOptions,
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

    sleeper = sleeper or time.sleep
    clock = clock or (lambda: datetime.now(timezone.utc))
    random_func = random_func or random.uniform
    output = stream or sys.stdout
    auth_hints = set()
    cycles = 0

    try:
        while True:
            cycles += 1
            now = clock()
            checked_at = _format_time(now)
            job_results = []
            any_ok = False

            for job in jobs:
                offers = []
                ok_kinds = []
                failed_kinds = []
                events = []

                for kind in job.kinds:
                    try:
                        offers.extend(job.fetch_offers(kind))
                        ok_kinds.append(kind)
                    except Exception as exc:
                        # 单个 target 的任意查询异常都不能中断整批监控
                        failed_kinds.append(kind)
                        events.extend(
                            evaluate_failure(
                                job.platform,
                                kind,
                                exc,
                                state,
                                checked_at,
                                credential_hint=(
                                    job.credential_hint or None
                                ),
                                scope=job.name,
                            )
                        )
                        hint_key = (job.name, kind)
                        if isinstance(
                            exc, (AuthFailedError, AuthRequiredError)
                        ) and hint_key not in auth_hints:
                            hint = (
                                job.credential_hint
                                or _credential_hint(job.platform)
                            )
                            print(f"提醒: {hint}", file=sys.stderr)
                            auth_hints.add(hint_key)

                if ok_kinds:
                    events.extend(
                        evaluate_success(
                            offers,
                            state,
                            platform=job.platform,
                            kinds=tuple(ok_kinds),
                            gpu_patterns=job.gpu_patterns,
                            min_free=job.min_free,
                            checked_at=checked_at,
                            reset_prefixes=job.reset_prefixes,
                            failure_scope=job.name,
                            target=job.name,
                            machine_ids=job.machine_ids,
                        )
                    )
                    for kind in ok_kinds:
                        auth_hints.discard((job.name, kind))
                    any_ok = True

                for event in events:
                    if job.notifier is None:
                        continue
                    try:
                        job.notifier.send(event)
                    except Exception as exc:
                        print(
                            f"通知失败: {exc}", file=sys.stderr
                        )

                matched = filter_offers(
                    offers,
                    job.gpu_patterns,
                    job.min_free,
                    machine_ids=job.machine_ids,
                )
                job_results.append(
                    {
                        "name": job.name,
                        "platform": job.platform,
                        "events": [
                            asdict(event) for event in events
                        ],
                        "matched": len(matched),
                    }
                )
                if not options.quiet:
                    line = (
                        f"[{now.strftime('%H:%M:%S')}] {job.name} "
                        f"检查完成，有卡 {len(matched)} 个"
                    )
                    if failed_kinds:
                        line += f"，失败 {','.join(failed_kinds)}"
                    print(line, file=output)

            try:
                state.save(options.state_path)
            except OSError as exc:
                print(f"状态保存失败: {exc}", file=sys.stderr)

            if options.once:
                if options.json_output:
                    print(
                        json.dumps(
                            {
                                "jobs": job_results,
                                "inventory": state.inventory,
                                "failures": state.failures,
                            },
                            ensure_ascii=False,
                        ),
                        file=output,
                    )
                return 0 if any_ok else 3

            if max_cycles is not None and cycles >= max_cycles:
                return 0

            sleeper(options.interval + random_func(0, options.jitter))
    except KeyboardInterrupt:
        return 0
