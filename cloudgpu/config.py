from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cloudgpu.adapters.gpushare import is_valid_cuda_version
from cloudgpu.notify import CHANNEL_ENV


class ConfigError(ValueError):
    """配置文件缺失、语法错误或字段非法。"""


KNOWN_PLATFORMS = {
    "mornai",
    "autodl",
    "gpushare",
    "gongji",
    "matpool",
    "gpugeek",
}
TOP_LEVEL_KEYS = {
    "interval",
    "jitter",
    "state_file",
    "notify",
    "platforms",
    "targets",
}
COMMON_TARGET_KEYS = {
    "name", "platform", "notify", "min_free", "machine", "alert"
}
CREDENTIAL_KEYS = {
    "token",
    "password",
    "secret",
    "api_key",
    "authorization",
}
NOTIFY_CHANNELS = set(CHANNEL_ENV) | {"terminal", "desktop"}
GRAB_KEYS = {
    "image",
    "count",
    "max_hourly",
    "max_attempts",
    "deadline",
    "interval",
    "reject_review_seconds",
    "name_prefix",
}
NAME_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class TargetConfig:
    name: str
    platform: str
    options: dict
    notify: Optional[tuple] = None


@dataclass(frozen=True)
class AppConfig:
    interval: float
    jitter: float
    state_file: str
    notify: tuple
    platforms: dict
    targets: tuple


def load_config(path) -> AppConfig:
    path = Path(path).expanduser()
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"读取配置失败: {exc}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置不是合法 JSON: {exc}") from None
    return _parse_config(data)


def _parse_config(data) -> AppConfig:
    if not isinstance(data, dict):
        raise ConfigError("配置顶层必须是对象")
    _check_keys(data, TOP_LEVEL_KEYS, "配置")

    interval = _number(
        data.get("interval", 30), "interval", minimum=5
    )
    jitter = _number(
        data.get("jitter", 5), "jitter", minimum=0
    )
    state_file = data.get("state_file", "~/.cloudgpu/state.json")
    if not isinstance(state_file, str) or not state_file.strip():
        raise ConfigError("state_file 必须是非空字符串")
    notify = _notify(data.get("notify", ["terminal"]), "notify")
    platforms = _parse_platforms(data.get("platforms", {}))

    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ConfigError("targets 必须是非空数组")

    targets = []
    names = set()
    for index, item in enumerate(raw_targets):
        target = _parse_target(item, index, platforms)
        if target.name in names:
            raise ConfigError(f"target 名称重复: {target.name}")
        names.add(target.name)
        targets.append(target)

    return AppConfig(
        interval=interval,
        jitter=jitter,
        state_file=state_file,
        notify=notify,
        platforms=platforms,
        targets=tuple(targets),
    )


def _parse_platforms(value) -> dict:
    if not isinstance(value, dict):
        raise ConfigError("platforms 必须是对象")
    platforms = {}
    for name, item in value.items():
        if name not in KNOWN_PLATFORMS:
            raise ConfigError(f"未知平台: {name}")
        if not isinstance(item, dict):
            raise ConfigError(f"platforms.{name} 必须是对象")
        allowed = {"token_file"}
        if name == "autodl":
            allowed |= {
                "show_balance", "min_balance", "expiry_days"
            }
        _check_keys(item, allowed, f"platforms.{name}")
        token_file = item.get("token_file")
        if token_file is not None and (
            not isinstance(token_file, str) or not token_file.strip()
        ):
            raise ConfigError(
                f"platforms.{name}.token_file 必须是非空字符串"
            )
        entry = {
            "token_file": (
                token_file.strip() if token_file else None
            )
        }
        if name == "autodl":
            show_balance = item.get("show_balance", False)
            if not isinstance(show_balance, bool):
                raise ConfigError(
                    "platforms.autodl.show_balance 必须是布尔值"
                )
            entry["show_balance"] = show_balance
            entry["min_balance"] = _optional_number(
                item.get("min_balance"),
                "platforms.autodl.min_balance",
            )
            entry["expiry_days"] = _number(
                item.get("expiry_days", 3),
                "platforms.autodl.expiry_days",
                minimum=0,
            )
        platforms[name] = entry
    return platforms


def _parse_target(item, index: int, platforms: dict) -> TargetConfig:
    label = f"targets[{index}]"
    if not isinstance(item, dict):
        raise ConfigError(f"{label} 必须是对象")

    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"{label}.name 必须是非空字符串")
    name = name.strip()

    platform = item.get("platform")
    if platform not in KNOWN_PLATFORMS:
        raise ConfigError(f"{label}.platform 非法: {platform!r}")

    min_free = item.get("min_free", 1)
    if (
        isinstance(min_free, bool)
        or not isinstance(min_free, int)
        or min_free < 1
    ):
        raise ConfigError(f"{label}.min_free 必须是 >=1 的整数")

    notify = None
    if "notify" in item:
        notify = _notify(item["notify"], f"{label}.notify")
    alert = item.get("alert", True)
    if not isinstance(alert, bool):
        raise ConfigError(f"{label}.alert 必须是布尔值")

    machine = _str_list(item.get("machine"), f"{label}.machine")

    if platform == "mornai":
        allowed = COMMON_TARGET_KEYS | {"kind", "gpu"}
        _check_keys(item, allowed, label)
        kind = item.get("kind", "cloud")
        if kind not in ("cloud", "container", "both"):
            raise ConfigError(f"{label}.kind 非法: {kind!r}")
        options = {
            "kind": kind,
            "gpu": _str_list(item.get("gpu", []), f"{label}.gpu"),
            "min_free": min_free,
            "machine": machine,
        }
    elif platform == "autodl":
        allowed = COMMON_TARGET_KEYS | {
            "scope",
            "regions",
            "region",
            "gpu",
            "max_price",
            "min_vram",
            "min_ram",
            "min_cuda",
            "grab",
        }
        _check_keys(item, allowed, label)
        scope = item.get("scope", "region")
        if scope not in ("region", "machine"):
            raise ConfigError(f"{label}.scope 非法: {scope!r}")
        if "regions" in item and "region" in item:
            raise ConfigError(
                f"{label} 不能同时设置 regions 和 region"
            )
        if "regions" in item:
            regions = _str_list(item["regions"], f"{label}.regions")
        elif "region" in item:
            regions = _str_list(item["region"], f"{label}.region")
        else:
            regions = ()
        gpu = _str_list(item.get("gpu", []), f"{label}.gpu")
        max_price = _optional_number(
            item.get("max_price"), f"{label}.max_price"
        )
        min_vram = _optional_number(
            item.get("min_vram"), f"{label}.min_vram"
        )
        min_ram = _optional_number(
            item.get("min_ram"), f"{label}.min_ram"
        )
        min_cuda = item.get("min_cuda")
        if min_cuda is not None and not is_valid_cuda_version(min_cuda):
            raise ConfigError(f"{label}.min_cuda 非法: {min_cuda!r}")
        if scope == "region" and machine:
            raise ConfigError(
                f"{label} 地区级不支持指定机器：region 级数据没有 machine_id"
            )
        if scope == "region" and any(
            value is not None
            for value in (max_price, min_vram, min_ram, min_cuda)
        ):
            raise ConfigError(
                f"{label} max_price/min_vram/min_ram/min_cuda "
                "仅适用于机器级"
            )
        if scope == "machine" and (
            len(regions) != 1 or not gpu
        ):
            raise ConfigError(
                f"{label} 机器级需要恰好一个 region 和至少一个 gpu"
            )
        grab = None
        if "grab" in item:
            if scope != "machine":
                raise ConfigError(
                    f"{label}.grab 仅适用于机器级 target"
                )
            if len(gpu) != 1:
                raise ConfigError(
                    f"{label}.grab 要求恰好一个 gpu 型号"
                )
            grab = _parse_grab(item["grab"], f"{label}.grab")
        options = {
            "scope": scope,
            "regions": regions,
            "gpu": gpu,
            "min_free": min_free,
            "machine": machine,
            "max_price": max_price,
            "min_vram": min_vram,
            "min_ram": min_ram,
            "min_cuda": min_cuda,
        }
        if grab is not None:
            options["grab"] = grab
    elif platform in ("gongji", "matpool", "gpugeek"):
        allowed = COMMON_TARGET_KEYS | {
            "gpu",
            "region",
            "max_price",
            "min_vram",
            "min_ram",
        }
        if platform == "gpugeek":
            allowed.add("kind")
        _check_keys(item, allowed, label)
        kind = "cloud"
        if platform == "gpugeek":
            kind = item.get("kind", "cloud")
            if kind not in ("cloud", "bms", "both"):
                raise ConfigError(
                    f"{label}.kind 非法: {kind!r}"
                )
        options = {
            "gpu": _str_list(
                item.get("gpu"), f"{label}.gpu"
            ),
            "region": _single_optional_str(
                item.get("region"), f"{label}.region"
            ),
            "min_free": min_free,
            "machine": machine,
            "max_price": _optional_number(
                item.get("max_price"), f"{label}.max_price"
            ),
            "min_vram": _optional_number(
                item.get("min_vram"), f"{label}.min_vram"
            ),
            "min_ram": _optional_number(
                item.get("min_ram"), f"{label}.min_ram"
            ),
        }
        if platform == "gpugeek":
            options["kind"] = kind
    else:
        allowed = COMMON_TARGET_KEYS | {
            "gpu",
            "region",
            "max_price",
            "min_vram",
            "min_ram",
            "min_cuda",
        }
        _check_keys(item, allowed, label)
        gpu = _str_list(item.get("gpu"), f"{label}.gpu")
        region = _single_optional_str(
            item.get("region"), f"{label}.region"
        )
        max_price = _optional_number(
            item.get("max_price"), f"{label}.max_price"
        )
        min_vram = _optional_number(
            item.get("min_vram"), f"{label}.min_vram"
        )
        min_ram = _optional_number(
            item.get("min_ram"), f"{label}.min_ram"
        )
        min_cuda = item.get("min_cuda")
        if min_cuda is not None and not is_valid_cuda_version(min_cuda):
            raise ConfigError(f"{label}.min_cuda 非法: {min_cuda!r}")
        options = {
            "gpu": gpu,
            "region": region,
            "min_free": min_free,
            "machine": machine,
            "max_price": max_price,
            "min_vram": min_vram,
            "min_ram": min_ram,
            "min_cuda": min_cuda,
        }

    options["alert"] = alert
    return TargetConfig(
        name=name,
        platform=platform,
        options=options,
        notify=notify,
    )


def _check_keys(mapping: dict, allowed: set, label: str) -> None:
    for key in mapping:
        if key in CREDENTIAL_KEYS or key.lower() in CREDENTIAL_KEYS:
            raise ConfigError(
                f"{label} 不允许凭据字段: {key}"
            )
        if key not in allowed:
            raise ConfigError(f"{label} 未知字段: {key}")


def _parse_grab(value, field: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{field} 必须是对象")
    _check_keys(value, GRAB_KEYS, field)

    image = value.get("image")
    if not isinstance(image, str) or not image.strip():
        raise ConfigError(f"{field}.image 必须是非空字符串")

    if "max_hourly" not in value:
        raise ConfigError(f"{field}.max_hourly 必填")
    max_hourly = _positive_number(
        value["max_hourly"], f"{field}.max_hourly"
    )

    count = _int_at_least(
        value.get("count", 1), f"{field}.count", 1
    )

    max_attempts = None
    if "max_attempts" in value:
        max_attempts = _int_at_least(
            value["max_attempts"], f"{field}.max_attempts", 1
        )

    deadline = None
    if "deadline" in value:
        deadline = _parse_deadline(
            value["deadline"], f"{field}.deadline"
        )

    interval = _number(
        value.get("interval", 15), f"{field}.interval", minimum=5
    )
    reject_review_seconds = _number(
        value.get("reject_review_seconds", 300),
        f"{field}.reject_review_seconds",
        minimum=30,
    )

    name_prefix = value.get("name_prefix", "cloudgpu")
    if not isinstance(name_prefix, str) or not NAME_PREFIX_PATTERN.fullmatch(
        name_prefix
    ):
        raise ConfigError(
            f"{field}.name_prefix 只允许字母、数字、- 和 _"
        )

    return {
        "image": image.strip(),
        "count": count,
        "max_hourly": max_hourly,
        "max_attempts": max_attempts,
        "deadline": deadline,
        "interval": interval,
        "reject_review_seconds": reject_review_seconds,
        "name_prefix": name_prefix,
    }


def _positive_number(value, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value <= 0
    ):
        raise ConfigError(f"{field} 必须是正数")
    return float(value)


def _int_at_least(value, field: str, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ConfigError(f"{field} 必须是 >={minimum} 的整数")
    return value


def _parse_deadline(value, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} 必须是 ISO8601 字符串")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ConfigError(
            f"{field} 不是合法的 ISO8601 时间"
        ) from None
    if parsed.tzinfo is None:
        raise ConfigError(f"{field} 必须带时区（建议 UTC）")
    return parsed.astimezone(timezone.utc)


def _number(value, field: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} 必须是数字")
    if value < minimum:
        raise ConfigError(f"{field} 不能小于 {minimum}")
    return float(value)


def _optional_number(value, field: str):
    if value is None:
        return None
    return _number(value, field, minimum=0)


def _str_list(value, field: str) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ConfigError(f"{field} 必须是字符串或字符串数组")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{field} 包含非空字符串")
        text = item.strip()
        if text not in result:
            result.append(text)
    return tuple(result)


def _single_optional_str(value, field: str):
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ConfigError(f"{field} 不能为空")
        return value.strip()
    if isinstance(value, list):
        if len(value) != 1:
            raise ConfigError(f"{field} 最多只能有一个值")
        return _single_optional_str(value[0], field)
    raise ConfigError(f"{field} 必须是字符串")


def _notify(value, field: str) -> tuple:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{field} 必须是非空数组")
    result = []
    for item in value:
        if not isinstance(item, str) or item not in NOTIFY_CHANNELS:
            raise ConfigError(f"{field} 包含未知渠道: {item!r}")
        if item not in result:
            result.append(item)
    return tuple(result)
