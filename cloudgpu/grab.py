from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cloudgpu.autodl_buy import (
    BuyBlockedError,
    BuyConstraints,
    NoCandidateError,
    execute_buy,
    prepare_buy,
)
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    OrderRejectedError,
    OrderUncertainError,
    safe_error_text,
)
from cloudgpu.grab_store import GrabRun
from cloudgpu.lock import FileLock, LockError
from cloudgpu.notify import AlertEvent
from cloudgpu.watch import _credential_hint

RECONCILE_INTERVAL = 30.0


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
    config, target_name: str, *, now=None, **overrides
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
    if deadline is not None:
        current = _as_utc(now()) if now is not None else _utcnow()
        if deadline <= current:
            raise ValueError(
                "deadline 已过期，必须在启动时晚于当前时间: "
                f"{deadline.isoformat()}"
            )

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


def run_shadow(
    adapter,
    order_store,
    grab_store,
    options: GrabOptions,
    *,
    notifier=None,
    sleeper=time.sleep,
    clock=None,
    random_func=random.random,
    max_cycles=None,
    lock_path=None,
) -> int:
    """只读演练：每轮规划候选并记录看到的状态，绝不下单。

    影子模式不能覆盖已经进入提交/待核对/完成/暂停的记录，也
    不能消耗 execute 的尝试预算。phase 只会在允许进入时写回
    waiting；拒绝时不改动现有记录。
    """
    clock = clock or _utcnow
    if lock_path is None:
        lock_path = Path("~/.cloudgpu/grab.lock").expanduser()
    else:
        lock_path = Path(lock_path).expanduser()
    lock = FileLock(lock_path)
    try:
        lock.acquire()
    except LockError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 4
    try:
        existing = grab_store.load(options.target)
        if existing is not None and (
            existing.phase
            in ("success", "review", "submitting", "paused")
            or existing.attempts > 0
        ):
            print(
                "错误: 当前抢卡状态为 "
                f"{existing.phase}（attempts={existing.attempts}），"
                "不能进入 shadow；请先处理或 reset",
                file=sys.stderr,
            )
            return 4
        cycles = 0
        try:
            while (
                max_cycles is None or cycles < max_cycles
            ):
                cycles += 1
                _shadow_cycle(
                    adapter,
                    order_store,
                    grab_store,
                    options,
                    clock=clock,
                )
                if (
                    max_cycles is not None
                    and cycles >= max_cycles
                ):
                    break
                sleeper(
                    options.interval + _jitter(random_func)
                )
        except KeyboardInterrupt:
            print("shadow: 已停止")
        return 0
    finally:
        lock.release()


def _shadow_cycle(
    adapter, order_store, grab_store, options, *, clock
) -> None:
    now = _iso_now(clock)
    existing = grab_store.load(options.target)
    created_at = existing.created_at if existing else now
    instance_name = existing.instance_name if existing else None
    order_id = existing.order_id if existing else None
    last_machine = existing.last_machine if existing else None
    last_price = existing.last_price if existing else None
    # 影子模式保留 attempts，绝不清零 execute 的尝试预算。
    attempts = existing.attempts if existing else 0
    consecutive_errors = (
        existing.consecutive_errors if existing else 0
    )
    try:
        plan = plan_grab(adapter, order_store, options)
    except (AuthRequiredError, AuthFailedError):
        # 缺少/失效凭据必须立即停止，绝不能当作可重试的
        # 普通查询错误在 shadow 循环里无限重试。
        raise
    except AdapterError as exc:
        consecutive_errors += 1
        detail = safe_error_text(exc)
        message = (
            f"shadow: 查询失败({consecutive_errors}): {detail}"
        )
        print(
            f"shadow {now} target={options.target} "
            f"查询失败({consecutive_errors}): {detail}",
            file=sys.stderr,
        )
    except NoCandidateError:
        consecutive_errors = 0
        message = "shadow: 暂无候选机器"
        print(
            f"shadow {now} target={options.target} 无候选"
        )
    else:
        consecutive_errors = 0
        last_machine = plan.offer.machine_id
        last_price = plan.quote.hourly_total
        message = (
            f"shadow: 候选 {last_machine} "
            f"¥{last_price:.2f}/小时"
        )
        print(
            f"shadow {now} target={options.target} "
            f"机器={plan.offer.machine_id} "
            f"GPU={plan.gpu_model}×{plan.count} "
            f"地区={plan.offer.region or options.region} "
            f"空闲={plan.offer.free} "
            f"小时价=¥{last_price:.2f} "
            f"实例名={plan.instance_name}"
        )

    grab_store.save(
        GrabRun(
            target=options.target,
            phase="waiting",
            instance_name=instance_name,
            order_id=order_id,
            image_id=options.image_id,
            count=options.count,
            max_hourly=options.max_hourly,
            attempts=attempts,
            consecutive_errors=consecutive_errors,
            last_machine=last_machine,
            last_price=last_price,
            message=message,
            created_at=created_at,
            updated_at=now,
        )
    )


def run_execute(
    adapter,
    order_store,
    grab_store,
    options: GrabOptions,
    *,
    notifier=None,
    sleeper=time.sleep,
    clock=None,
    random_func=random.random,
    max_cycles=None,
    lock_path=None,
) -> int:
    """受控真实抢卡：加锁、失败关闭，结果不明即转入待核对。"""
    clock = clock or _utcnow
    if options.deadline is not None and (
        _as_utc(clock()) >= options.deadline
    ):
        print(
            "错误: deadline 已过期，必须在启动时晚于当前时间",
            file=sys.stderr,
        )
        return 2
    if options.max_hourly is None or (
        options.max_attempts is None
        and options.deadline is None
    ):
        print(
            "错误: --execute 需要 --max-hourly 以及 "
            "--max-attempts 或 --deadline",
            file=sys.stderr,
        )
        return 2
    capabilities = getattr(adapter, "capabilities", None)
    if capabilities is None or not getattr(
        capabilities, "purchase", False
    ):
        print(
            "错误: 平台适配器未声明 purchase 能力，不能下单",
            file=sys.stderr,
        )
        return 2

    if lock_path is None:
        lock_path = Path("~/.cloudgpu/grab.lock").expanduser()
    else:
        lock_path = Path(lock_path).expanduser()
    lock = FileLock(lock_path)
    try:
        lock.acquire()
    except LockError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 4
    try:
        return _execute_loop(
            adapter,
            order_store,
            grab_store,
            options,
            notifier=notifier,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
            max_cycles=max_cycles,
        )
    finally:
        lock.release()


def _execute_loop(
    adapter,
    order_store,
    grab_store,
    options,
    *,
    notifier=None,
    sleeper,
    clock,
    random_func,
    max_cycles,
) -> int:
    existing = grab_store.load(options.target)
    blocking = order_store.blocking()

    resume_run = None
    if existing is not None and existing.phase in (
        "submitting",
        "review",
    ):
        resume_run = existing
    elif (
        existing is not None
        and existing.phase == "paused"
        and (
            existing.order_id is not None
            or existing.instance_name
        )
        and _paused_has_open_order(order_store, existing)
    ):
        # 崩溃恢复：paused 记录若仍对应台账中的未决/已创建
        # 订单，必须先对账，不能直接重新规划新订单。
        resume_run = existing
    elif blocking:
        resume_run = _blocking_resume_run(
            blocking[0], options, clock
        )
    if resume_run is not None:
        code = resume_from_ledger(
            adapter,
            order_store,
            resume_run,
            grab_store,
            clock=clock,
        )
        if code is not None:
            _notify_resume(
                notifier,
                order_store,
                grab_store,
                options,
                code,
            )
            return code
        existing = grab_store.load(options.target)
        blocking = order_store.blocking()

    # success 是终态：已经创建过订单，绝不重复下单；
    # 保持原记录不变，也不重置为 waiting。
    # 当前设计没有 stopped 阶段，无需额外处理。
    if existing is not None and existing.phase == "success":
        print(
            "抢卡已完成，不重复提交；如需重新抢卡请先清理状态",
            file=sys.stderr,
        )
        return 0

    attempts = existing.attempts if existing else 0
    consecutive_errors = (
        existing.consecutive_errors if existing else 0
    )
    created_at = existing.created_at if existing else None
    instance_name = existing.instance_name if existing else None
    order_id = existing.order_id if existing else None
    last_machine = existing.last_machine if existing else None
    last_price = existing.last_price if existing else None

    def save(
        phase,
        message,
        *,
        attempts_value=None,
        consecutive_errors_value=None,
        **fields,
    ):
        values = dict(
            attempts=attempts,
            consecutive_errors=consecutive_errors,
            instance_name=instance_name,
            order_id=order_id,
            last_machine=last_machine,
            last_price=last_price,
        )
        values.update(fields)
        if attempts_value is not None:
            values["attempts"] = attempts_value
        if consecutive_errors_value is not None:
            values["consecutive_errors"] = (
                consecutive_errors_value
            )
        _save_run(
            grab_store,
            options,
            phase=phase,
            message=message,
            created_at=created_at,
            clock=clock,
            **values,
        )

    if blocking:
        ids = ", ".join(str(row["id"]) for row in blocking)
        save(
            "review",
            f"存在未解决订单 {ids}，需要先对账",
        )
        print(
            f"错误: 存在未解决订单 {ids}，请先运行 "
            "autodl orders --reconcile",
            file=sys.stderr,
        )
        _notify(
            notifier,
            _review_event(options, instance_name),
        )
        return 4

    cycles = 0
    stop_reason = None
    while max_cycles is None or cycles < max_cycles:
        cycles += 1
        now_dt = _as_utc(clock())
        if (
            options.deadline is not None
            and now_dt >= options.deadline
        ):
            stop_reason = (
                "已到截止时间 "
                f"{options.deadline.isoformat()}"
            )
            break
        if (
            options.max_attempts is not None
            and attempts >= options.max_attempts
        ):
            stop_reason = (
                "已达到最大尝试次数 "
                f"{options.max_attempts}"
            )
            break
        now = _iso(now_dt)
        if created_at is None:
            created_at = now

        try:
            plan = plan_grab(adapter, order_store, options)
        except NoCandidateError:
            consecutive_errors = 0
            save("waiting", "暂无候选机器")
            if max_cycles is not None and cycles >= max_cycles:
                break
            sleeper(options.interval + _jitter(random_func))
            continue
        except BuyBlockedError as exc:
            save("review", f"存在未解决订单: {exc}")
            print(f"错误: {exc}", file=sys.stderr)
            _notify(
                notifier,
                _review_event(options, instance_name),
            )
            return 4
        except AuthFailedError:
            save("paused", _auth_failure_text())
            print(f"错误: {_auth_failure_text()}", file=sys.stderr)
            _notify(notifier, _paused_event())
            return 5
        except AdapterError as exc:
            consecutive_errors += 1
            detail = safe_error_text(exc)
            message = (
                "查询失败 "
                f"({consecutive_errors}/3): {detail}"
            )
            if consecutive_errors >= 3:
                save(
                    "paused",
                    "查询连续失败 3 次，已暂停: "
                    f"{detail}",
                    consecutive_errors_value=(
                        consecutive_errors
                    ),
                )
                print(
                    "错误: 查询连续失败 3 次，已暂停: "
                    f"{detail}",
                    file=sys.stderr,
                )
                _notify(
                    notifier,
                    _query_paused_event(
                        "查询连续失败 3 次，已暂停"
                    ),
                )
                return 3
            save(
                "waiting",
                message,
                consecutive_errors_value=consecutive_errors,
            )
            print(f"错误: {message}", file=sys.stderr)
            if max_cycles is not None and cycles >= max_cycles:
                break
            backoff = options.interval * (
                2 ** (consecutive_errors - 1)
            )
            sleeper(backoff + _jitter(random_func))
            continue
        except ValueError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2

        # 规划成功即清零连续查询错误计数。
        consecutive_errors = 0
        attempts += 1
        instance_name = plan.instance_name
        last_machine = plan.offer.machine_id
        last_price = plan.quote.hourly_total
        save(
            "submitting",
            f"提交 {last_machine} ¥{last_price:.2f}/小时",
            attempts_value=attempts,
        )

        try:
            result = execute_buy(
                adapter,
                order_store,
                plan,
                max_hourly=options.max_hourly,
                constraints=options.constraints,
                clock=clock,
                hold_for_review=True,
            )
        except OrderRejectedError as exc:
            order_id = getattr(exc, "order_id", None)
            detail = safe_error_text(exc)
            save(
                "review",
                f"下单被拒绝，结果待核对: {detail}",
                order_id=order_id,
                attempts_value=attempts,
            )
            print(
                "错误: 下单被拒绝，已记录为待核对订单: "
                f"{detail}",
                file=sys.stderr,
            )
            outcome = reconcile_delayed(
                adapter,
                order_store,
                grab_store.load(options.target),
                seconds=options.reject_review_seconds,
                sleeper=sleeper,
                clock=clock,
                allow_not_created=True,
            )
            if outcome == "created":
                save(
                    "success",
                    f"下单被拒绝但延迟创建了订单 {order_id}",
                    order_id=order_id,
                    attempts_value=attempts,
                )
                print(
                    f"已确认延迟创建订单 {order_id}",
                    file=sys.stderr,
                )
                _notify(
                    notifier,
                    _created_event(
                        options,
                        instance_name,
                        last_machine,
                        last_price,
                        _order_uuid(order_store, order_id),
                    ),
                )
                return 0
            if outcome == "not_created":
                order_id = None
                instance_name = None
                save(
                    "waiting",
                    "下单被拒绝且未创建实例，允许重新抢卡",
                    order_id=None,
                    instance_name=None,
                    attempts_value=attempts,
                )
                if (
                    max_cycles is not None
                    and cycles >= max_cycles
                ):
                    break
                sleeper(
                    options.interval + _jitter(random_func)
                )
                continue
            save(
                "review",
                f"下单被拒绝，延迟创建待核对: {detail}",
                order_id=order_id,
                attempts_value=attempts,
            )
            _notify(
                notifier,
                _review_event(options, instance_name),
            )
            return 4
        except OrderUncertainError as exc:
            order_id = getattr(exc, "order_id", None)
            detail = safe_error_text(exc)
            save(
                "review",
                f"下单结果不明，等待对账: {detail}",
                order_id=order_id,
                attempts_value=attempts,
            )
            print(
                "错误: 下单结果不明，已记录为待核对订单: "
                f"{detail}",
                file=sys.stderr,
            )
            outcome = reconcile_delayed(
                adapter,
                order_store,
                grab_store.load(options.target),
                seconds=options.reject_review_seconds,
                sleeper=sleeper,
                clock=clock,
                allow_not_created=False,
            )
            if outcome == "created":
                save(
                    "success",
                    f"结果不明但已确认创建订单 {order_id}",
                    order_id=order_id,
                    attempts_value=attempts,
                )
                print(
                    f"已确认创建订单 {order_id}",
                    file=sys.stderr,
                )
                _notify(
                    notifier,
                    _created_event(
                        options,
                        instance_name,
                        last_machine,
                        last_price,
                        _order_uuid(order_store, order_id),
                    ),
                )
                return 0
            # 结果不明时绝不自动判定未创建，保持 review。
            _notify(
                notifier,
                _review_event(options, instance_name),
            )
            return 4
        except BuyBlockedError as exc:
            save(
                "review",
                f"存在未解决订单: {exc}",
                attempts_value=attempts,
            )
            print(f"错误: {exc}", file=sys.stderr)
            _notify(
                notifier,
                _review_event(options, instance_name),
            )
            return 4
        except AuthFailedError:
            save(
                "paused",
                _auth_failure_text(),
                attempts_value=attempts,
            )
            print(f"错误: {_auth_failure_text()}", file=sys.stderr)
            _notify(notifier, _paused_event())
            return 5
        except NoCandidateError as exc:
            save(
                "waiting",
                f"提交前复核失败: {exc}",
                attempts_value=attempts,
            )
            if max_cycles is not None and cycles >= max_cycles:
                break
            sleeper(options.interval + _jitter(random_func))
            continue
        except AdapterError as exc:
            detail = safe_error_text(exc)
            save(
                "paused",
                f"下单失败: {detail}",
                attempts_value=attempts,
            )
            print(f"错误: {detail}", file=sys.stderr)
            return 3

        order_id = result.order_id
        instance_name = result.plan.instance_name
        save(
            "success",
            f"已创建订单 {order_id}，实例 {instance_name}",
            order_id=order_id,
            attempts_value=attempts,
        )
        print(
            f"已创建订单 {order_id}，实例 {instance_name}",
            file=sys.stderr,
        )
        _notify(
            notifier,
            _created_event(
                options,
                instance_name,
                last_machine,
                last_price,
                result.instance_uuid,
            ),
        )
        return 0

    if stop_reason is not None:
        _notify(
            notifier,
            _stopped_event(options, stop_reason),
        )
    return 0


def reconcile_delayed(
    adapter,
    order_store,
    run,
    *,
    seconds,
    sleeper=time.sleep,
    clock=None,
    allow_not_created=True,
) -> str:
    """在延迟创建窗口内按实例名对账。

    返回 "created" / "not_created" / "review"。适配器或台账
    出错时一律保持 review，绝不判定为未创建。
    """
    clock = clock or _utcnow
    instance_name = getattr(run, "instance_name", None)
    if not instance_name:
        return "review"
    try:
        order = _find_order_for_run(order_store, run)
    except Exception as exc:
        print(
            f"错误: 读取订单台账失败: {exc}",
            file=sys.stderr,
        )
        return "review"
    order_id = (
        order["id"]
        if order is not None
        else getattr(run, "order_id", None)
    )

    if seconds is None or seconds <= 0:
        raise ValueError("seconds 必须大于 0")

    start = clock()
    expected_sleeps = int(
        (seconds + RECONCILE_INTERVAL - 1)
        // RECONCILE_INTERVAL
    )
    # 多允许一次迭代，处理真实 sleep 略微提前返回的情况。
    max_iterations = expected_sleeps + 1
    sleeps = 0
    window_elapsed = False
    while True:
        try:
            rows = adapter.list_instances(name=instance_name)
        except AuthFailedError:
            print(
                "错误: 延迟创建核对鉴权失败，需要重新获取凭据。"
                f"{_credential_hint('autodl')}",
                file=sys.stderr,
            )
            return "review"
        except Exception as exc:
            print(
                "错误: 延迟创建核对失败: "
                f"{safe_error_text(exc)}",
                file=sys.stderr,
            )
            return "review"
        match = next(
            (
                row
                for row in rows
                if getattr(row, "name", None)
                == instance_name
                and getattr(row, "uuid", None)
            ),
            None,
        )
        if match is not None:
            if order_id is None:
                return "review"
            if (
                order is not None
                and order["status"] == "created"
            ):
                return "created"
            try:
                order_store.mark_created(
                    order_id, match.uuid
                )
            except Exception as exc:
                print(
                    f"错误: 记录延迟创建订单失败: {exc}",
                    file=sys.stderr,
                )
                return "review"
            return "created"

        elapsed = (clock() - start).total_seconds()
        if elapsed >= seconds:
            # 墙钟到达窗口末端时，还必须完成预期次数的等待，
            # 否则可能是 VM 恢复/NTP 造成的时钟跳变，保持 review。
            if sleeps >= expected_sleeps:
                window_elapsed = True
            break
        if sleeps >= max_iterations:
            # 时钟没有前进（例如 no-op sleeper），
            # 不能凭猜测认定窗口已结束，保持 review。
            break
        sleeper(min(RECONCILE_INTERVAL, seconds - elapsed))
        sleeps += 1

    if not allow_not_created:
        return "review"
    if not window_elapsed:
        return "review"
    if order is None or order_id is None:
        return "review"
    if order["status"] == "not_created":
        return "not_created"
    try:
        order_store.resolve_not_created(order_id)
    except Exception as exc:
        print(
            f"错误: 标记订单未创建失败: {exc}",
            file=sys.stderr,
        )
        return "review"
    return "not_created"


def _find_order_for_run(order_store, run):
    order_id = getattr(run, "order_id", None)
    if order_id is not None:
        row = order_store.get(order_id)
        if row is not None:
            return row
    instance_name = getattr(run, "instance_name", None)
    if instance_name:
        return next(
            (
                row
                for row in order_store.all()
                if row["instance_name"] == instance_name
            ),
            None,
        )
    return None


def _paused_has_open_order(order_store, run) -> bool:
    try:
        order = _find_order_for_run(order_store, run)
    except Exception:
        # 台账读取失败时交给 resume_from_ledger 记录为 review。
        return True
    return (
        order is not None
        and order["status"]
        in ("created", "submitting", "unknown")
    )


def resume_from_ledger(
    adapter,
    order_store,
    run,
    grab_store,
    *,
    clock=None,
) -> Optional[int]:
    """按订单台账/实例名恢复中断的抢卡状态。

    返回 None 表示旧订单确认未创建，可以继续正常抢卡；
    返回 0/4 表示本次运行应以该退出码结束。
    """
    clock = clock or _utcnow
    order_id = getattr(run, "order_id", None)
    instance_name = getattr(run, "instance_name", None)

    order = None
    try:
        order = order_store.get(order_id) if order_id else None
        if order is None and instance_name:
            order = next(
                (
                    row
                    for row in order_store.all()
                    if row["instance_name"] == instance_name
                ),
                None,
            )
    except Exception as exc:
        _replace_run_phase(
            run,
            grab_store,
            "review",
            f"读取订单台账失败: {exc}",
            clock,
        )
        print(
            f"错误: 读取订单台账失败: {exc}",
            file=sys.stderr,
        )
        return 3

    if order is not None:
        status = order["status"]
        if status == "created":
            _replace_run_phase(
                run,
                grab_store,
                "success",
                f"订单 {order['id']} 已创建，无需重新提交",
                clock,
                order_id=order["id"],
                instance_name=order["instance_name"],
            )
            return 0
        if status == "not_created":
            _replace_run_phase(
                run,
                grab_store,
                "waiting",
                "上次订单确认未创建，允许重新抢卡",
                clock,
                order_id=None,
                instance_name=None,
            )
            return None
        _replace_run_phase(
            run,
            grab_store,
            "review",
            f"订单 {order['id']} 状态为 {status}，需先对账",
            clock,
            order_id=order["id"],
            instance_name=order["instance_name"],
        )
        return 4

    if not instance_name:
        _replace_run_phase(
            run,
            grab_store,
            "review",
            "无订单记录且无实例名，需人工核对",
            clock,
        )
        return 4

    try:
        rows = adapter.list_instances(name=instance_name)
    except AuthFailedError:
        _replace_run_phase(
            run,
            grab_store,
            "review",
            _auth_failure_text(),
            clock,
            instance_name=instance_name,
        )
        print(f"错误: {_auth_failure_text()}", file=sys.stderr)
        return 5
    except AdapterError as exc:
        detail = safe_error_text(exc)
        _replace_run_phase(
            run,
            grab_store,
            "review",
            f"按实例名核对失败: {detail}",
            clock,
            instance_name=instance_name,
        )
        print(f"错误: {detail}", file=sys.stderr)
        return 3
    except Exception as exc:
        detail = safe_error_text(exc)
        _replace_run_phase(
            run,
            grab_store,
            "review",
            f"按实例名核对失败: {detail}",
            clock,
            instance_name=instance_name,
        )
        print(f"错误: {detail}", file=sys.stderr)
        return 3
    match = next(
        (
            row
            for row in rows
            if getattr(row, "name", None) == instance_name
            and getattr(row, "uuid", None)
        ),
        None,
    )
    if match is not None:
        _replace_run_phase(
            run,
            grab_store,
            "success",
            f"按实例名找到已创建实例 {instance_name}",
            clock,
            instance_name=instance_name,
        )
        return 0

    _replace_run_phase(
        run,
        grab_store,
        "review",
        f"未找到订单或实例 {instance_name}，需人工核对",
        clock,
        instance_name=instance_name,
    )
    return 4


def _blocking_resume_run(row, options, clock):
    now = _iso_now(clock)
    return GrabRun(
        target=options.target,
        phase="review",
        instance_name=row["instance_name"],
        order_id=row["id"],
        image_id=options.image_id,
        count=options.count,
        max_hourly=options.max_hourly,
        attempts=0,
        consecutive_errors=0,
        last_machine=row["machine_id"],
        last_price=row["hourly_total"],
        message="",
        created_at=now,
        updated_at=now,
    )


def _replace_run_phase(
    run, grab_store, phase, message, clock, **fields
) -> None:
    updated = replace(
        run,
        phase=phase,
        message=message,
        updated_at=_iso_now(clock),
        **fields,
    )
    grab_store.save(updated)


def _save_run(
    grab_store,
    options,
    *,
    phase,
    message,
    attempts,
    instance_name,
    order_id,
    last_machine,
    last_price,
    created_at,
    clock,
    consecutive_errors=0,
) -> None:
    now = _iso_now(clock)
    if created_at is None:
        created_at = now
    grab_store.save(
        GrabRun(
            target=options.target,
            phase=phase,
            instance_name=instance_name,
            order_id=order_id,
            image_id=options.image_id,
            count=options.count,
            max_hourly=options.max_hourly,
            attempts=attempts,
            consecutive_errors=consecutive_errors,
            last_machine=last_machine,
            last_price=last_price,
            message=message,
            created_at=created_at,
            updated_at=now,
        )
    )


def _notify(notifier, event) -> None:
    """通知失败只告警，绝不影响抢卡或改变退出码。"""
    if notifier is None:
        return
    try:
        notifier.send(event)
    except Exception as exc:
        print(f"通知失败: {exc}", file=sys.stderr)


def _notify_resume(
    notifier, order_store, grab_store, options, code
) -> None:
    try:
        run = grab_store.load(options.target)
    except Exception:
        run = None
    if code == 0:
        if run is not None and run.phase == "success":
            _notify(
                notifier,
                _created_event(
                    options,
                    run.instance_name,
                    run.last_machine,
                    run.last_price,
                    _order_uuid(order_store, run.order_id),
                ),
            )
        return
    name = run.instance_name if run is not None else None
    reason = run.message if run is not None else None
    if code == 3:
        _notify(
            notifier,
            _review_event(options, name, reason),
        )
    elif code == 4:
        _notify(
            notifier,
            _review_event(options, name, reason),
        )
    elif code == 5:
        _notify(notifier, _auth_review_event(options, name))


def _auth_failure_text() -> str:
    return (
        "鉴权失败，需要重新获取凭据。"
        f"{_credential_hint('autodl')}"
    )


def _created_event(
    options, instance_name, machine, price, instance_uuid
) -> AlertEvent:
    price_text = (
        f"¥{price:.2f}/小时"
        if isinstance(price, (int, float))
        else "未知"
    )
    body = (
        f"实例 {instance_name}\n"
        f"机器 {machine}\n"
        f"GPU {options.gpu_model} × {options.count}\n"
        f"小时价 {price_text}\n"
        f"实例 UUID {instance_uuid or '未知'}"
    )
    return AlertEvent(
        "created",
        f"AutoDL 抢卡成功 {instance_name}",
        body,
    )


def _review_event(options, instance_name, reason=None) -> AlertEvent:
    name = instance_name or "未知"
    body = f"实例 {name} 需要人工核对"
    if reason:
        body += f"\n原因 {reason}"
    body += (
        "\n下一步: cloudgpu autodl orders --reconcile"
    )
    return AlertEvent(
        "review",
        f"AutoDL 抢卡待核对 {name}",
        body,
    )


def _auth_review_event(options, instance_name) -> AlertEvent:
    name = instance_name or "未知"
    body = (
        f"实例 {name} 鉴权失败，需要人工核对\n"
        f"{_credential_hint('autodl')}\n"
        "下一步: cloudgpu autodl orders --reconcile"
    )
    return AlertEvent(
        "review",
        f"AutoDL 抢卡待核对 {name}",
        body,
    )


def _paused_event() -> AlertEvent:
    body = (
        "鉴权失败，抢卡已暂停\n"
        f"{_credential_hint('autodl')}"
    )
    return AlertEvent("paused", "AutoDL 抢卡已暂停", body)


def _query_paused_event(reason) -> AlertEvent:
    return AlertEvent("paused", "AutoDL 抢卡已暂停", reason)


def _stopped_event(options, reason) -> AlertEvent:
    return AlertEvent(
        "stopped",
        f"AutoDL 抢卡停止 {options.target}",
        reason,
    )


def _order_uuid(order_store, order_id):
    if order_id is None:
        return None
    try:
        row = order_store.get(order_id)
    except Exception:
        return None
    return row.get("instance_uuid") if row else None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jitter(random_func) -> float:
    return max(0.0, float(random_func()) * 10.0)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now(clock) -> str:
    now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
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
