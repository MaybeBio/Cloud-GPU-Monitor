from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import (
    DEFAULT_TOKEN_FILE as AUTODL_TOKEN,
)
from cloudgpu.adapters.autodl import AutoDLAdapter
from cloudgpu.adapters.autodl import jwt_expiry as autodl_jwt
from cloudgpu.adapters.gongji import (
    DEFAULT_TOKEN_FILE as GONGJI_TOKEN,
)
from cloudgpu.adapters.gongji import GongjiAdapter
from cloudgpu.adapters.gpushare import (
    DEFAULT_TOKEN_FILE as GPUSHARE_TOKEN,
)
from cloudgpu.adapters.gpushare import GpuShareAdapter
from cloudgpu.adapters.gpushare import _jwt_expiry as gpushare_jwt
from cloudgpu.errors import AdapterError, AuthRequiredError
from cloudgpu.gongji_state import (
    GongjiPendingStore,
    GongjiStateError,
    GongjiTtlStore,
)
from cloudgpu.orders import read_blocking_orders
from cloudgpu.snapshot import collect_snapshot


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def run_doctor(
    config,
    *,
    env=None,
    check_api=False,
    adapters=None,
) -> list:
    env = os.environ if env is None else env
    checks = [
        Check(
            "config",
            "ok",
            f"{len(config.targets)} targets, platforms="
            + ",".join(
                sorted({t.platform for t in config.targets})
            ),
        )
    ]

    platforms = {target.platform for target in config.targets}
    if "autodl" in platforms:
        _check_autodl(config, env, checks)
    if "gpushare" in platforms:
        _check_gpushare(config, env, checks)
    if "gongji" in platforms:
        _check_gongji(config, env, checks)

    _check_state_file(config, checks)
    _check_orders(env, checks)
    _check_gongji_pending(env, checks)
    _check_gongji_ttl(env, checks)
    checks.append(
        Check(
            "web",
            "warn",
            "Web 默认 loopback；--allow-lan 无鉴权，"
            "请仅在可信局域网使用",
        )
    )

    if check_api:
        _check_api(config, env, adapters, checks)
    return checks


def _check_autodl(config, env, checks):
    path = _token_path(config, "autodl", AUTODL_TOKEN)
    _mode_check("autodl.token", path, checks)
    adapter = AutoDLAdapter(token_file=path, env=env)
    try:
        token = adapter.require_token()
    except AdapterError as exc:
        checks.append(Check("autodl.token", "fail", str(exc)))
        return
    _jwt_check("autodl.token", token, autodl_jwt, checks)


def _check_gpushare(config, env, checks):
    path = _token_path(
        config, "gpushare", GPUSHARE_TOKEN
    )
    _mode_check("gpushare.token", path, checks)
    adapter = GpuShareAdapter(token_file=path, env=env)
    try:
        token = adapter.require_token()
    except AdapterError as exc:
        checks.append(
            Check("gpushare.token", "fail", str(exc))
        )
        return
    _jwt_check(
        "gpushare.token", token, gpushare_jwt, checks
    )


def _check_gongji(config, env, checks):
    path = _token_path(config, "gongji", GONGJI_TOKEN)
    _mode_check("gongji.token", path, checks)
    key_path = env.get("CLOUDGPU_GONGJI_KEY_FILE")
    key = (
        Path(key_path).expanduser()
        if key_path
        else Path.home() / ".cloudgpu" / "gongji.key"
    )
    if key.exists():
        _mode_check("gongji.key", key, checks)
    try:
        GongjiAdapter(
            token_file=path,
            env=env,
            private_key_file=key if key.exists() else None,
        ).require_token()
    except AdapterError as exc:
        checks.append(Check("gongji.token", "fail", str(exc)))


def _jwt_check(name, token, parser, checks):
    expiry = parser(token)
    if expiry is None:
        checks.append(
            Check(name, "ok", "token 存在（无法解析过期时间）")
        )
        return
    now = datetime.now(timezone.utc)
    if expiry <= now:
        checks.append(Check(name, "fail", "token 已过期"))
    elif expiry <= now + timedelta(days=7):
        checks.append(
            Check(
                name,
                "warn",
                f"token 将于 {expiry.isoformat()} 过期",
            )
        )
    else:
        checks.append(
            Check(name, "ok", f"token 有效至 {expiry.isoformat()}")
        )


def _token_path(config, platform, default):
    value = (
        config.platforms.get(platform, {}).get("token_file")
    )
    return Path(value).expanduser() if value else default


def _mode_check(name, path, checks):
    if not path or not path.exists():
        return
    try:
        mode = path.stat().st_mode & 0o777
    except OSError as exc:
        checks.append(Check(name, "warn", f"无法读取权限: {exc}"))
        return
    if mode & 0o077:
        checks.append(
            Check(
                name,
                "warn",
                f"权限过宽 {oct(mode)}，建议 chmod 600",
            )
        )


def _check_state_file(config, checks):
    path = Path(config.state_file).expanduser()
    if not path.exists():
        return
    _mode_check("state_file", path, checks)


def _check_orders(env, checks):
    default = Path.home() / ".cloudgpu" / "orders.db"
    path = Path(env.get("CLOUDGPU_ORDERS_DB", default))
    if not path.exists():
        return
    _mode_check("autodl.orders", path, checks)
    try:
        blocking = read_blocking_orders(path)
    except Exception as exc:
        checks.append(
            Check("autodl.orders", "fail", f"读取失败: {exc}")
        )
        return
    if blocking:
        checks.append(
            Check(
                "autodl.orders",
                "warn",
                f"存在 {len(blocking)} 个未解决订单",
            )
        )


def _check_gongji_pending(env, checks):
    default = Path.home() / ".cloudgpu" / "gongji_pending.json"
    path = Path(
        env.get("CLOUDGPU_GONGJI_PENDING_DB", default)
    )
    if not path.exists():
        return
    _mode_check("gongji.pending", path, checks)
    try:
        blocking = GongjiPendingStore(path).blocking()
    except GongjiStateError as exc:
        checks.append(
            Check("gongji.pending", "fail", str(exc))
        )
        return
    if blocking:
        checks.append(
            Check(
                "gongji.pending",
                "warn",
                f"存在 {len(blocking)} 个未解决任务",
            )
        )


def _check_gongji_ttl(env, checks):
    default = Path.home() / ".cloudgpu" / "gongji_ttl.json"
    path = Path(env.get("CLOUDGPU_GONGJI_TTL_DB", default))
    if not path.exists():
        return
    _mode_check("gongji.ttl", path, checks)
    try:
        GongjiTtlStore(path).all()
    except GongjiStateError as exc:
        checks.append(Check("gongji.ttl", "fail", str(exc)))


def _check_api(config, env, adapters, checks):
    try:
        snapshot = collect_snapshot(
            config, adapters=adapters, env=env
        )
    except Exception as exc:
        checks.append(
            Check("api", "fail", f"检查失败: {exc}")
        )
        return
    if snapshot.targets_ok == 0 and snapshot.targets_total:
        checks.append(
            Check("api", "fail", "所有 target 查询失败")
        )
    else:
        checks.append(
            Check(
                "api",
                "ok",
                f"{snapshot.targets_ok}/"
                f"{snapshot.targets_total} target 成功",
            )
        )
    for error in snapshot.errors:
        checks.append(
            Check(
                f"api.{error.target}",
                "fail",
                f"{error.platform}: {error.error}",
            )
        )


def checks_payload(checks) -> dict:
    failures = sum(1 for check in checks if check.status == "fail")
    warnings = sum(
        1 for check in checks if check.status == "warn"
    )
    return {
        "checks": [asdict(check) for check in checks],
        "ok": failures == 0,
        "warnings": warnings,
        "failures": failures,
    }
