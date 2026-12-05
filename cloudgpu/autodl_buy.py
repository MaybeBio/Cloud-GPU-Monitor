from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone

from cloudgpu.errors import (
    AuthFailedError,
    OrderRejectedError,
    OrderUncertainError,
)
from cloudgpu.orders import OrderConflictError


@dataclass(frozen=True)
class BuyConstraints:
    machine_ids: tuple = ()
    min_vram_gb: object = None
    min_ram_gb: object = None
    min_cuda: object = None
    max_card_price: object = None


@dataclass(frozen=True)
class BuyPlan:
    gpu_model: str
    count: int
    image: object
    offer: object
    quote: object
    instance_name: str
    region: object = None
    constraints: BuyConstraints = BuyConstraints()


@dataclass(frozen=True)
class BuyResult:
    plan: BuyPlan
    quote: object
    order_id: int
    status: str
    instance_uuid: str


class BuyBlockedError(RuntimeError):
    """存在结果不明的订单，必须先对账。"""


class NoCandidateError(RuntimeError):
    """没有满足条件的候选机器。"""


def prepare_buy(
    adapter,
    store,
    *,
    gpu_model,
    count,
    image_id,
    region=None,
    max_hourly=None,
    name_prefix="cloudgpu",
    constraints=None,
    clock=None,
):
    if not isinstance(gpu_model, str) or not gpu_model:
        raise ValueError("gpu_model 不能为空")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
    ):
        raise ValueError("count 必须是 >=1 的整数")
    if max_hourly is not None and max_hourly <= 0:
        raise ValueError("max_hourly 必须大于 0")
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("image_id 不能为空")
    if constraints is None:
        constraints = BuyConstraints()

    blocking = store.blocking()
    if blocking:
        ids = ", ".join(str(row["id"]) for row in blocking)
        raise BuyBlockedError(
            f"存在未解决的订单 {ids}，请先运行 "
            "autodl orders --reconcile"
        )

    images = adapter.list_images(gpu_model=gpu_model)
    image = next(
        (item for item in images if item.id == image_id), None
    )
    if image is None:
        raise ValueError(
            f"镜像不存在或不兼容: {image_id}"
        )

    candidates = adapter.search_candidates(
        gpu_model=gpu_model,
        count=count,
        region=region,
        **_constraint_filters(constraints),
    )
    if not candidates:
        raise NoCandidateError("没有满足条件的候选机器")

    for candidate in candidates[:5]:
        if not _card_price_ok(
            candidate, constraints.max_card_price
        ):
            continue
        if not _cuda_ok(image, candidate):
            continue
        quote = adapter.preview_order(
            machine_id=candidate.machine_id,
            count=count,
        )
        if (
            max_hourly is not None
            and quote.hourly_total > max_hourly
        ):
            continue
        name = _unique_name(store, name_prefix, clock)
        return BuyPlan(
            gpu_model=gpu_model,
            count=count,
            image=image,
            offer=candidate,
            quote=quote,
            instance_name=name,
            region=region,
            constraints=constraints,
        )

    raise NoCandidateError(
        "没有满足价格、镜像 CUDA 和库存条件的候选机器"
    )


def execute_buy(
    adapter,
    store,
    plan,
    *,
    max_hourly,
    constraints=None,
    clock=None,
    hold_for_review=False,
):
    if max_hourly is None or max_hourly <= 0:
        raise ValueError("--execute 必须提供 --max-hourly")
    if constraints is None:
        constraints = getattr(plan, "constraints", None)
    if constraints is None:
        constraints = BuyConstraints()
    blocking = store.blocking()
    if blocking:
        ids = ", ".join(str(row["id"]) for row in blocking)
        raise BuyBlockedError(
            f"存在未解决的订单 {ids}，请先运行 "
            "autodl orders --reconcile"
        )

    candidates = adapter.search_candidates(
        gpu_model=plan.gpu_model,
        count=plan.count,
        region=plan.region,
        **_constraint_filters(constraints),
    )
    offer = next(
        (
            item
            for item in candidates
            if item.machine_id == plan.offer.machine_id
            and item.free >= plan.count
        ),
        None,
    )
    if offer is None:
        raise NoCandidateError(
            "提交前复核失败: 机器已无足够空闲"
        )
    if not _card_price_ok(offer, constraints.max_card_price):
        raise NoCandidateError(
            "提交前复核失败: 单卡价格超过约束"
        )
    if not _cuda_ok(plan.image, offer):
        raise NoCandidateError(
            "提交前复核失败: 镜像与主机 CUDA 不兼容"
        )
    quote = adapter.preview_order(
        machine_id=offer.machine_id,
        count=plan.count,
    )
    if quote.hourly_total > max_hourly:
        raise NoCandidateError(
            "提交前复核失败: 报价超过 --max-hourly"
        )

    try:
        order_id = store.create_intent_if_clear(
            instance_name=plan.instance_name,
            machine_id=offer.machine_id,
            gpu_model=plan.gpu_model,
            gpu_count=plan.count,
            image_id=plan.image.id,
            hourly_total=quote.hourly_total,
        )
    except OrderConflictError as exc:
        raise BuyBlockedError(str(exc)) from None

    try:
        instance_uuid = adapter.create_payg_order(
            machine_id=offer.machine_id,
            count=plan.count,
            image=plan.image,
            instance_name=plan.instance_name,
            price_info=quote.price_info,
        )
    except OrderRejectedError as exc:
        if hold_for_review:
            store.mark_status(
                order_id,
                "unknown",
                _ledger_error_text(exc),
            )
            exc.order_id = order_id
            raise
        status = (
            "sold_out" if exc.kind == "sold_out" else "rejected"
        )
        store.mark_status(
            order_id, status, _ledger_error_text(exc)
        )
        raise
    except AuthFailedError as exc:
        # 台账可能被日志/备份带走，绝不写入适配器返回的原文。
        store.mark_status(
            order_id,
            "rejected",
            "鉴权失败，订单未提交",
        )
        raise
    except OrderUncertainError as exc:
        store.mark_status(
            order_id,
            "unknown",
            _ledger_error_text(exc),
        )
        if hold_for_review:
            exc.order_id = order_id
        raise

    store.mark_created(order_id, instance_uuid)
    return BuyResult(
        plan=plan,
        quote=quote,
        order_id=order_id,
        status="created",
        instance_uuid=instance_uuid,
    )


def reconcile_orders(adapter, store) -> list:
    for order in store.blocking():
        rows = adapter.list_instances(
            name=order["instance_name"]
        )
        match = next(
            (
                row
                for row in rows
                if getattr(row, "name", None)
                == order["instance_name"]
                and getattr(row, "uuid", None)
            ),
            None,
        )
        if match is not None:
            store.mark_created(order["id"], match.uuid)
    return store.all()


def _ledger_error_text(exc) -> str:
    """生成可安全落盘的错误文本。

    只使用异常自带的 kind/code 等非敏感字段，绝不复用异常
    消息原文，避免平台响应把 token/Cookie 带进订单台账。
    """
    if isinstance(exc, AuthFailedError):
        return "鉴权失败，订单未提交"
    if isinstance(exc, OrderUncertainError):
        return "下单结果不明，订单待核对"
    if isinstance(exc, OrderRejectedError):
        kind = getattr(exc, "kind", None) or "rejected"
        code = getattr(exc, "code", None)
        label = "库存不足" if kind == "sold_out" else "平台拒绝"
        text = f"下单被拒绝（{label}）"
        if code:
            text = f"下单被拒绝（{label}，{code}）"
        return text
    return "下单失败"


def _constraint_filters(constraints) -> dict:
    filters = {}
    if constraints.machine_ids:
        filters["machine_ids"] = constraints.machine_ids
    for name in (
        "min_vram_gb",
        "min_ram_gb",
        "min_cuda",
        "max_card_price",
    ):
        value = getattr(constraints, name)
        if value is not None:
            filters[name] = value
    return filters


def _card_price_ok(offer, max_card_price) -> bool:
    if max_card_price is None:
        return True
    return (
        offer.price_per_hour is not None
        and offer.price_per_hour <= max_card_price
    )


def _cuda_ok(image, offer) -> bool:
    if not image.cuda:
        return True
    host = (offer.extra or {}).get("highest_cuda_version")
    image_version = _cuda_version(image.cuda)
    host_version = _cuda_version(host)
    if image_version is None or host_version is None:
        return False
    return image_version <= host_version


def _cuda_version(value):
    if value is None:
        return None
    parts = str(value).strip().split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None
    return major, minor


def _unique_name(store, prefix: str, clock) -> str:
    now = clock() if clock is not None else datetime.now(
        timezone.utc
    )
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    stamp = now.astimezone(timezone.utc).strftime(
        "%Y%m%d%H%M%S"
    )
    for _ in range(50):
        name = (
            f"{prefix}-{stamp}-{secrets.token_hex(2)}"
        )
        if not store.has_name(name):
            return name
    raise RuntimeError("无法生成唯一实例名")
