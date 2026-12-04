from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone

from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    TaskNotFoundError,
    TaskRejectedError,
    TaskUncertainError,
)


@dataclass(frozen=True)
class DeployPlan:
    task_name: str
    image: str
    ports: tuple
    offer: object
    mark: str
    resource: dict
    hourly_total: float
    ttl_seconds: object
    gpu_model: str
    count: int
    region: object


class DeployBlockedError(RuntimeError):
    """存在未解决的共绩任务，不能创建新任务。"""


class NoResourceError(RuntimeError):
    """没有满足条件的资源。"""


def prepare_deploy(
    adapter,
    pending,
    *,
    gpu_model,
    count,
    image,
    ports,
    region=None,
    max_hourly=None,
    ttl_seconds=None,
    name_prefix="cloudgpu",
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
    if not isinstance(image, str) or not image:
        raise ValueError("image 不能为空")
    port_list = tuple(int(port) for port in ports)
    if not port_list or any(
        port <= 0 or port > 65535 for port in port_list
    ):
        raise ValueError("ports 非法")
    if ttl_seconds is not None and ttl_seconds <= 0:
        raise ValueError("ttl_seconds 必须大于 0")
    if max_hourly is not None and max_hourly <= 0:
        raise ValueError("max_hourly 必须大于 0")

    if pending.blocking():
        raise DeployBlockedError(
            "存在未解决的共绩任务，请先运行 "
            "gongji tasks --reconcile"
        )

    offers = adapter.list_resources(
        gpu_model=gpu_model,
        region=region,
        min_free=1,
    )
    for candidate in offers[:5]:
        price = candidate.price_per_hour
        if price is None:
            continue
        mark_info = (candidate.extra or {}).get("mark")
        if not isinstance(mark_info, dict):
            continue
        mark = mark_info.get("mark")
        resource = mark_info.get("resource")
        if (
            not isinstance(mark, str)
            or not mark
            or not isinstance(resource, dict)
        ):
            continue
        resource_count = _resource_gpu_count(resource)
        if resource_count is None or resource_count != count:
            continue
        hourly_total = price * resource_count
        if (
            max_hourly is not None
            and hourly_total > max_hourly
        ):
            continue
        name = _unique_name(pending, name_prefix, clock)
        return DeployPlan(
            task_name=name,
            image=image,
            ports=port_list,
            offer=candidate,
            mark=mark,
            resource=dict(resource),
            hourly_total=hourly_total,
            ttl_seconds=ttl_seconds,
            gpu_model=gpu_model,
            count=count,
            region=region,
        )
    raise NoResourceError(
        "没有满足库存、价格和 mark 条件的共绩资源"
    )


def execute_deploy(
    adapter, pending, ttl, plan, *, max_hourly, clock=None
):
    if max_hourly is None or max_hourly <= 0:
        raise ValueError("--execute 必须提供 --max-hourly")
    if pending.blocking():
        raise DeployBlockedError(
            "存在未解决的共绩任务，请先运行 "
            "gongji tasks --reconcile"
        )

    offers = adapter.list_resources(
        gpu_model=plan.gpu_model,
        region=plan.region,
        min_free=1,
    )
    offer = next(
        (
            item
            for item in offers
            if _mark_id(item) == plan.mark
        ),
        None,
    )
    if offer is None:
        raise NoResourceError(
            "提交前复核失败: mark 已无可用资源"
        )
    if (
        offer.price_per_hour is None
        or offer.price_per_hour * plan.count > max_hourly
    ):
        raise NoResourceError(
            "提交前复核失败: 报价超过 --max-hourly"
        )
    hourly_total = offer.price_per_hour * plan.count

    pending.add_submitting(
        name=plan.task_name,
        image=plan.image,
        mark=plan.mark,
        resource=plan.resource,
        ttl_seconds=plan.ttl_seconds,
    )
    try:
        task_id = adapter.create_task(
            task_name=plan.task_name,
            image=plan.image,
            ports=list(plan.ports),
            mark=plan.mark,
            resource=plan.resource,
        )
    except TaskRejectedError as exc:
        pending.mark_rejected(plan.task_name, str(exc))
        raise
    except AuthFailedError as exc:
        pending.mark_rejected(plan.task_name, str(exc))
        raise
    except TaskUncertainError as exc:
        pending.mark_unknown(plan.task_name, str(exc))
        raise

    pending.mark_created(plan.task_name, task_id)
    if plan.ttl_seconds:
        ttl.register(
            task_id,
            plan.ttl_seconds,
            plan.task_name,
        )
    return {
        "task_id": task_id,
        "task_name": plan.task_name,
        "status": "created",
        "hourly_total": hourly_total,
    }


def reconcile_pending(adapter, pending, ttl) -> list:
    tasks = None
    for entry in pending.blocking():
        if tasks is None:
            tasks = adapter.list_tasks()
        match = next(
            (
                row
                for row in tasks
                if row.get("task_name") == entry["name"]
            ),
            None,
        )
        if match is None:
            continue
        task_id = match.get("task_id")
        if not isinstance(task_id, int) or task_id <= 0:
            continue
        pending.mark_created(entry["name"], task_id)
        if entry.get("ttl_seconds"):
            ttl.register(
                task_id,
                entry["ttl_seconds"],
                entry["name"],
            )
    return pending.all()


def sweep_ttl(adapter, ttl, *, execute=False) -> dict:
    rows = [
        row
        for row in ttl.list_expiring()
        if row.get("expired")
        and row.get("auto_release", True)
    ]
    stats = {
        "expired": len(rows),
        "stopped": 0,
        "ended": 0,
        "failed": 0,
        "items": rows,
    }
    if not execute:
        return stats

    for row in rows:
        task_id = row["task_id"]
        try:
            detail = adapter.task_detail(task_id)
            status = detail.get("status", "")
            if status in ("End", "Other"):
                ttl.unregister(task_id)
                stats["ended"] += 1
                continue
            adapter.stop_task(task_id)
            ttl.unregister(task_id)
            stats["stopped"] += 1
        except TaskNotFoundError:
            ttl.unregister(task_id)
            stats["ended"] += 1
        except Exception:
            stats["failed"] += 1
    return stats


def lazy_sweep(adapter, ttl):
    try:
        rows = ttl.list_expiring()
        if any(
            row.get("expired")
            and row.get("auto_release", True)
            for row in rows
        ):
            return sweep_ttl(adapter, ttl, execute=True)
    except Exception:
        return None
    return None


def _mark_id(offer):
    mark_info = (offer.extra or {}).get("mark")
    if not isinstance(mark_info, dict):
        return None
    return mark_info.get("mark")


def _resource_gpu_count(resource):
    value = resource.get("gpu_count")
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        return None
    return value


def _unique_name(pending, prefix: str, clock) -> str:
    now = clock() if clock is not None else datetime.now(
        timezone.utc
    )
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    stamp = now.astimezone(timezone.utc).strftime(
        "%Y%m%d%H%M%S"
    )
    for _ in range(50):
        name = f"{prefix}-{stamp}-{secrets.token_hex(2)}"
        if not pending.has_name(name):
            return name
    raise RuntimeError("无法生成唯一共绩任务名")
