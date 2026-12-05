from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from cloudgpu.autodl_buy import BuyConstraints, prepare_buy


@dataclass(frozen=True)
class GrabOptions:
    target: str
    gpu_model: str
    region: str
    image_id: str
    count: int
    max_hourly: Optional[float]
    max_attempts: Optional[int]
    deadline: Optional[datetime]
    interval: float
    reject_review_seconds: float
    name_prefix: str
    constraints: BuyConstraints


def load_grab_options(
    config, target_name: str, **overrides
) -> GrabOptions:
    target = _find_target(config, target_name)
    if target.platform != "autodl":
        raise ValueError(
            f"抢卡仅支持 AutoDL，target {target_name} 是 "
            f"{target.platform}"
        )

    options = target.options or {}
    if options.get("scope") != "machine":
        raise ValueError(
            f"抢卡需要机器级 target，{target_name} 是地区级"
        )
    regions = tuple(options.get("regions") or ())
    gpu_models = tuple(options.get("gpu") or ())
    if len(regions) != 1 or len(gpu_models) != 1:
        raise ValueError(
            f"抢卡需要恰好一个 region 和一个 gpu，"
            f"target {target_name} 不满足"
        )

    grab = options.get("grab") or {}
    image_id = _pick(overrides, "image", grab.get("image"))
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError(
            f"抢卡需要镜像，请设置 target {target_name}.grab.image "
            "或传 --image"
        )
    image_id = image_id.strip()

    count = _pick(overrides, "count", grab.get("count", 1))
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
    ):
        raise ValueError("count 必须是 >=1 的整数")

    max_hourly = _pick(
        overrides, "max_hourly", grab.get("max_hourly")
    )
    if max_hourly is not None and (
        isinstance(max_hourly, bool)
        or not isinstance(max_hourly, (int, float))
        or max_hourly <= 0
    ):
        raise ValueError("max_hourly 必须是正数")

    max_attempts = _pick(
        overrides, "max_attempts", grab.get("max_attempts")
    )
    if max_attempts is not None and (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
        raise ValueError("max_attempts 必须是 >=1 的整数")

    deadline = _pick(
        overrides, "deadline", grab.get("deadline")
    )
    deadline = _parse_deadline(deadline)

    interval = _pick(
        overrides, "interval", grab.get("interval", 15)
    )
    if (
        isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or interval < 5
    ):
        raise ValueError("interval 不能小于 5 秒")

    reject_review_seconds = _pick(
        overrides,
        "reject_review_seconds",
        grab.get("reject_review_seconds", 300),
    )
    if (
        isinstance(reject_review_seconds, bool)
        or not isinstance(reject_review_seconds, (int, float))
        or reject_review_seconds < 30
    ):
        raise ValueError(
            "reject_review_seconds 不能小于 30 秒"
        )

    name_prefix = _pick(
        overrides, "name_prefix", grab.get("name_prefix", "cloudgpu")
    )
    if not isinstance(name_prefix, str) or not name_prefix.strip():
        raise ValueError("name_prefix 不能为空")

    constraints = BuyConstraints(
        machine_ids=tuple(options.get("machine") or ()),
        min_vram_gb=options.get("min_vram"),
        min_ram_gb=options.get("min_ram"),
        min_cuda=options.get("min_cuda"),
        max_card_price=options.get("max_price"),
    )

    return GrabOptions(
        target=target_name,
        gpu_model=gpu_models[0],
        region=regions[0],
        image_id=image_id,
        count=count,
        max_hourly=(
            float(max_hourly) if max_hourly is not None else None
        ),
        max_attempts=max_attempts,
        deadline=deadline,
        interval=float(interval),
        reject_review_seconds=float(reject_review_seconds),
        name_prefix=name_prefix.strip(),
        constraints=constraints,
    )


def plan_grab(adapter, order_store, options: GrabOptions):
    return prepare_buy(
        adapter,
        order_store,
        gpu_model=options.gpu_model,
        count=options.count,
        image_id=options.image_id,
        region=options.region,
        max_hourly=options.max_hourly,
        name_prefix=options.name_prefix,
        constraints=options.constraints,
    )


def _find_target(config, target_name: str):
    for target in config.targets:
        if target.name == target_name:
            return target
    raise ValueError(f"未找到 target: {target_name}")


def _pick(overrides: dict, key: str, default):
    value = overrides.get(key)
    return default if value is None else value


def _parse_deadline(value) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(
                value.strip().replace("Z", "+00:00")
            )
        except ValueError:
            raise ValueError(
                "deadline 不是合法的 ISO8601 时间"
            ) from None
    else:
        raise ValueError("deadline 必须是 ISO8601 字符串")
    if parsed.tzinfo is None:
        raise ValueError("deadline 必须带时区（建议 UTC）")
    return parsed.astimezone(timezone.utc)
