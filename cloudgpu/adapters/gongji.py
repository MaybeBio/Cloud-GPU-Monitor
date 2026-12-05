from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional

from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    TaskNotFoundError,
    TaskRejectedError,
    TaskUncertainError,
)
from cloudgpu.gongji_auth import build_headers, load_private_key
from cloudgpu.models import AdapterCapabilities, GpuOffer

Fetch = Callable[[str, str, dict, Optional[dict], float], object]

BASE_URL = "https://openapi.suanli.cn"
PATH = "/api/deployment/resource/search"
MARKET_URL = "https://www.gongjiyun.com"
DEFAULT_TOKEN_FILE = Path.home() / ".cloudgpu" / "gongji.token"
VERSION = "1.0.0"


class GongjiAdapter:
    platform = "gongji"
    BASE_URL = BASE_URL
    PATH = PATH
    MARKET_URL = MARKET_URL
    capabilities = AdapterCapabilities(
        read_only=False,
        purchase=True,
        instances=True,
        stop=True,
        ttl=True,
        region=True,
        price=True,
        total=False,
    )

    def __init__(
        self,
        token: Optional[str] = None,
        token_env: str = "CLOUDGPU_GONGJI_TOKEN",
        token_file=None,
        timeout: float = 15.0,
        fetch: Optional[Fetch] = None,
        env: Optional[Mapping[str, str]] = None,
        clock=None,
        private_key=None,
        private_key_file=None,
        version: str = VERSION,
    ) -> None:
        self._explicit_token = (token or "").strip()
        self._token_env = token_env
        self._token_file = (
            Path(token_file).expanduser()
            if token_file
            else DEFAULT_TOKEN_FILE
        )
        self.timeout = timeout
        self._fetch = fetch or _http_json
        self._env = os.environ if env is None else env
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.version = version
        self._private_key = private_key
        key_path = private_key_file
        if key_path is None:
            key_path = self._env.get(
                "CLOUDGPU_GONGJI_KEY_FILE"
            )
        if key_path is None:
            default_key = Path.home() / ".cloudgpu" / "gongji.key"
            if default_key.exists():
                key_path = default_key
        if self._private_key is None and key_path:
            self._private_key = load_private_key(key_path)

    def _resolve_token(self) -> str:
        if self._explicit_token:
            return self._explicit_token

        for name in (self._token_env, "GONGJI_TOKEN"):
            value = (self._env.get(name) or "").strip()
            if value:
                return value

        path = self._token_file
        if path and path.exists():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    value = line.strip()
                    if value:
                        return value
            except OSError:
                raise AuthRequiredError(
                    f"读取 token 文件失败: {path}"
                ) from None
        return ""

    def require_token(self) -> str:
        token = self._resolve_token()
        if not token:
            raise AuthRequiredError(
                "缺少共绩算力 token。浏览器登录 gongjiyun.com → "
                "头像 → API 密钥 → 简易模式 → 新建，复制 token 后写入 "
                f"{self._token_file}（chmod 600）或设置 "
                f"{self._token_env}"
            )
        return token

    def _headers(self, path: str, body: str = "{}") -> dict:
        token = self.require_token()
        timestamp = int(self._clock().timestamp() * 1000)
        return build_headers(
            path=path,
            token=token,
            version=self.version,
            timestamp=timestamp,
            body=body,
            private_key=self._private_key,
        )

    def _request(
        self,
        method: str,
        path: str,
        params=None,
        payload=None,
    ):
        body = (
            "{}"
            if payload is None
            else json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        sign_path = path
        if method == "GET" and params:
            sign_path = (
                path + "?" + urllib.parse.urlencode(params)
            )
            url = self.BASE_URL + sign_path
        else:
            url = self.BASE_URL + path
        try:
            response = self._fetch(
                method,
                url,
                self._headers(sign_path, body),
                payload,
                self.timeout,
            )
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"请求共绩失败: {type(exc).__name__}"
            ) from None
        return response

    def _fetch_resources(self) -> list:
        params = {
            "task_type": "Deployment",
            "device_type": "GpuDevice",
        }
        return _validate_response(
            self._request("GET", self.PATH, params=params)
        )

    def list_resources(
        self,
        *,
        gpu_model=None,
        region=None,
        min_free: int = 1,
        max_price=None,
        min_vram_gb=None,
        min_ram_gb=None,
    ) -> list:
        if min_free < 0:
            raise ValueError("min_free 不能为负数")
        for name, value in (
            ("max_price", max_price),
            ("min_vram_gb", min_vram_gb),
            ("min_ram_gb", min_ram_gb),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} 不能为负数")

        checked_at = _format_time(self._clock())
        offers = []
        for device in _merge_devices(self._fetch_resources()):
            gpu_name = device.get("gpu_name")
            if not isinstance(gpu_name, str) or not gpu_name:
                raise AdapterError("共绩响应格式异常: gpu_name 非法")
            gpu_count = _as_int(
                device.get("gpu_count"), "gpu_count", gpu_name
            )
            if gpu_count <= 0:
                raise AdapterError(
                    f"共绩响应格式异常: {gpu_name}.gpu_count 非法"
                )
            gpu_memory = _as_int(
                device.get("gpu_memory"), "gpu_memory", gpu_name
            )
            cpu_cores = _as_int(
                device.get("cpu_cores", 0), "cpu_cores", gpu_name
            )
            memory = _as_int(
                device.get("memory", 0), "memory", gpu_name
            )
            if gpu_memory < 0 or cpu_cores < 0 or memory < 0:
                raise AdapterError(
                    f"共绩响应格式异常: {gpu_name} 资源字段为负"
                )

            gpu_memory_gb = round(gpu_memory / 1024)
            memory_gb = round(memory / 1024, 1)
            ram_per_gpu_gb = round(memory / 1024 / gpu_count, 1)
            label = (
                f"{gpu_name} x{gpu_count} "
                f"({gpu_memory_gb}G/{cpu_cores}C/{memory_gb:g}G)"
            )

            regions = device.get("regions")
            if not isinstance(regions, list):
                raise AdapterError(
                    f"共绩响应格式异常: {gpu_name}.regions 不是数组"
                )

            for item in regions:
                if not isinstance(item, dict):
                    raise AdapterError(
                        f"共绩响应格式异常: {gpu_name} 地区不是对象"
                    )
                region_name = item.get("region_name") or item.get(
                    "region"
                )
                if not isinstance(region_name, str) or not region_name:
                    raise AdapterError(
                        f"共绩响应格式异常: {gpu_name} 地区名缺失"
                    )
                inventory = _as_int(
                    item.get("inventory"), "inventory", region_name
                )
                if inventory < 0:
                    raise AdapterError(
                        f"共绩响应格式异常: {region_name}.inventory 为负"
                    )
                raw_price = item.get("price")
                raw_discount = item.get("discount_price")
                price_value = (
                    None
                    if raw_price in (None, "")
                    else _as_float(
                        raw_price, "price", region_name
                    )
                )
                discount_value = (
                    None
                    if raw_discount in (None, "", 0)
                    else _as_float(
                        raw_discount,
                        "discount_price",
                        region_name,
                    )
                )
                price_raw = (
                    discount_value
                    if discount_value is not None
                    else price_value
                )
                price_per_hour = (
                    None
                    if price_raw is None
                    else price_raw * 3600 / 1000000
                )
                mark = item.get("mark")
                if mark is not None and not isinstance(mark, dict):
                    raise AdapterError(
                        f"共绩响应格式异常: {region_name}.mark 非法"
                    )

                offer = GpuOffer(
                    platform=self.platform,
                    service_kind="region",
                    gpu_model=label,
                    display_name=label,
                    description=device.get("device_name") or "",
                    gpu_memory_gb=gpu_memory_gb,
                    free=inventory,
                    total=None,
                    region=region_name,
                    machine_id=None,
                    price_per_hour=price_per_hour,
                    charge_type=None,
                    url=self.MARKET_URL,
                    checked_at=checked_at,
                    extra={
                        "gpu_count": gpu_count,
                        "gpu_memory_mb": gpu_memory,
                        "cpu_cores": cpu_cores,
                        "memory_mb": memory,
                        "memory_gb": memory_gb,
                        "ram_per_gpu_gb": ram_per_gpu_gb,
                        "region_code": item.get("region"),
                        "mark": mark,
                        "price_raw": item.get("price"),
                        "discount_price_raw": item.get(
                            "discount_price"
                        ),
                        "price_plans": (
                            [
                                {
                                    "unit": "hour",
                                    "price": round(
                                        price_per_hour, 2
                                    ),
                                    "original": round(
                                        price_per_hour, 2
                                    ),
                                    "member": None,
                                    "scope": "gpu",
                                    "raw": {},
                                }
                            ]
                            if price_per_hour is not None
                            else []
                        ),
                        "raw": dict(item),
                    },
                )
                if not _matches_filters(
                    offer,
                    gpu_model=gpu_model,
                    region=region,
                    min_free=min_free,
                    max_price=max_price,
                    min_vram_gb=min_vram_gb,
                    min_ram_gb=min_ram_gb,
                ):
                    continue
                offers.append(offer)

        offers.sort(
            key=lambda offer: (
                offer.price_per_hour is None,
                offer.price_per_hour or 0,
                offer.gpu_model,
                offer.region or "",
            )
        )
        return offers

    def list_models(self) -> list:
        offers = self.list_resources(min_free=0)
        models = {}
        for offer in offers:
            entry = models.setdefault(
                offer.gpu_model,
                {"name": offer.gpu_model, "count": 0, "min_price": None},
            )
            entry["count"] += 1
            if offer.price_per_hour is not None and (
                entry["min_price"] is None
                or offer.price_per_hour < entry["min_price"]
            ):
                entry["min_price"] = offer.price_per_hour
        return sorted(models.values(), key=lambda item: item["name"])

    def list_regions(self) -> list:
        offers = self.list_resources(min_free=0)
        counts = {}
        for offer in offers:
            name = offer.region or "未知"
            counts[name] = counts.get(name, 0) + 1
        return [
            {"name": name, "count": count}
            for name, count in sorted(counts.items())
        ]

    def list_tasks(
        self,
        *,
        status: str = "Running,Pending,Paused",
        page_size: int = 20,
        max_pages: int = 20,
    ) -> list:
        if not isinstance(status, str) or not status:
            raise ValueError("status 不能为空")
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size/max_pages 必须大于 0")
        page = 1
        rows = []
        seen = set()
        while True:
            data = _validate_task_data(
                self._request(
                    "GET",
                    "/api/deployment/task/search",
                    params={
                        "type": "Deployment",
                        "status": status,
                        "page": page,
                        "page_size": page_size,
                    },
                )
            )
            items = data.get("results")
            if not isinstance(items, list):
                raise AdapterError(
                    "共绩任务响应异常: results 不是数组"
                )
            for index, item in enumerate(items):
                if not isinstance(item, dict):
                    raise AdapterError(
                        f"共绩任务响应异常: results[{index}] 不是对象"
                    )
                task_id = item.get("task_id")
                if (
                    isinstance(task_id, bool)
                    or not isinstance(task_id, int)
                    or task_id <= 0
                ):
                    raise AdapterError(
                        f"共绩任务响应异常: task_id 非法"
                    )
                if task_id in seen:
                    continue
                seen.add(task_id)
                rows.append(dict(item))
            if not items or len(items) < page_size:
                break
            if page >= max_pages:
                raise AdapterError(
                    "共绩任务列表分页超过 max_pages"
                )
            page += 1
        return rows

    def task_detail(self, task_id: int) -> dict:
        _validate_task_id(task_id)
        data = _validate_task_data(
            self._request(
                "GET",
                "/api/deployment/task/detail",
                params={"task_id": task_id},
            )
        )
        if not data:
            raise TaskNotFoundError(
                f"共绩任务不存在: {task_id}"
            )
        return data

    def create_task(
        self,
        *,
        task_name: str,
        image: str,
        ports,
        mark: str,
        resource: dict,
        env=None,
        command=None,
        args=None,
    ) -> int:
        if not isinstance(task_name, str) or not task_name:
            raise ValueError("task_name 不能为空")
        if not isinstance(image, str) or not image:
            raise ValueError("image 不能为空")
        if not isinstance(mark, str) or not mark:
            raise ValueError("mark 不能为空")
        if not isinstance(resource, dict):
            raise ValueError("resource 必须是对象")
        port_list = [int(port) for port in ports]
        if not port_list or any(
            port <= 0 or port > 65535 for port in port_list
        ):
            raise ValueError("ports 非法")

        service = {
            "service_name": task_name,
            "service_image": image,
            "remote_ports": [
                {"service_port": port} for port in port_list
            ],
        }
        if env:
            service["env"] = env
        if command is not None or args is not None:
            service["start_script_v2"] = {
                "command": command,
                "args": args or [],
            }
        body = {
            "task_type": "Deployment",
            "task_name": task_name,
            "points": 1,
            "resources": [
                {"mark": mark, "resource": dict(resource)}
            ],
            "services": [service],
        }
        try:
            response = self._request(
                "POST",
                "/api/deployment/task/create",
                payload=body,
            )
        except AdapterError as exc:
            raise TaskUncertainError(str(exc)) from None
        data = _validate_task_data(response, uncertain=True)
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if (
            isinstance(task_id, bool)
            or not isinstance(task_id, int)
            or task_id <= 0
        ):
            raise TaskUncertainError(
                "共绩创建任务响应缺少 task_id"
            )
        return task_id

    def pause_task(self, task_id: int) -> dict:
        return self._task_action(
            "/api/deployment/task/pause", task_id
        )

    def recover_task(self, task_id: int) -> dict:
        return self._task_action(
            "/api/deployment/task/recover", task_id
        )

    def stop_task(self, task_id: int) -> dict:
        return self._task_action(
            "/api/deployment/task/stop", task_id
        )

    def _task_action(self, path: str, task_id: int) -> dict:
        _validate_task_id(task_id)
        return _validate_task_data(
            self._request(
                "POST", path, payload={"task_id": task_id}
            )
        )


def _validate_task_id(task_id: int) -> None:
    if (
        isinstance(task_id, bool)
        or not isinstance(task_id, int)
        or task_id <= 0
    ):
        raise ValueError("task_id 必须是正整数")


def _validate_task_data(response, uncertain: bool = False) -> dict:
    if not isinstance(response, dict):
        if uncertain:
            raise TaskUncertainError(
                "共绩任务响应不是对象"
            )
        raise AdapterError("共绩任务响应格式异常: 顶层不是对象")
    code = response.get("code")
    code_text = "" if code is None else str(code)
    if code_text not in ("0000", "200"):
        message = str(
            response.get("message") or response.get("msg") or ""
        )
        lower = message.lower()
        if any(
            word in lower
            for word in ("token", "expired", "invalid", "sign", "auth")
        ):
            raise AuthFailedError(
                f"共绩鉴权失败: {message}"
                if message
                else "共绩鉴权失败"
            )
        raise TaskRejectedError(
            f"共绩返回错误 code={code_text}: {message}",
            code=code_text,
        )
    data = response.get("data")
    if data is None:
        return {}
    if not isinstance(data, dict):
        if uncertain:
            raise TaskUncertainError(
                "共绩任务响应 data 不是对象"
            )
        raise AdapterError(
            "共绩任务响应格式异常: data 不是对象"
        )
    return data


def _merge_devices(results) -> list:
    merged = {}
    order = []
    for device in results:
        if not isinstance(device, dict):
            raise AdapterError(
                "共绩响应格式异常: results 条目不是对象"
            )
        regions = device.get("regions")
        if not isinstance(regions, list):
            raise AdapterError(
                "共绩响应格式异常: results.regions 不是数组"
            )
        key = (
            device.get("gpu_name"),
            device.get("gpu_count"),
            device.get("gpu_memory"),
            device.get("cpu_cores", 0),
            device.get("memory", 0),
        )
        if key not in merged:
            copy_device = dict(device)
            copy_device["regions"] = []
            merged[key] = copy_device
            order.append(key)

        target = merged[key]
        seen = {
            _region_key(region) for region in target["regions"]
        }
        for region in regions:
            if not isinstance(region, dict):
                raise AdapterError(
                    "共绩响应格式异常: 地区条目不是对象"
                )
            region_key = _region_key(region)
            if region_key in seen:
                continue
            target["regions"].append(dict(region))
            seen.add(region_key)
    return [merged[key] for key in order]


def _region_key(region: dict):
    mark = region.get("mark")
    mark_value = mark.get("mark") if isinstance(mark, dict) else mark
    return (region.get("region"), mark_value)


def _validate_response(response) -> list:
    if not isinstance(response, dict):
        raise AdapterError("共绩响应格式异常: 顶层不是对象")
    code = response.get("code")
    code_text = "" if code is None else str(code)
    if code_text not in ("0000", "200"):
        message = str(
            response.get("message") or response.get("msg") or ""
        )
        lower = message.lower()
        if any(
            word in lower
            for word in ("token", "expired", "invalid", "sign", "auth")
        ):
            raise AuthFailedError(
                f"共绩鉴权失败: {message}" if message else "共绩鉴权失败"
            )
        raise AdapterError(
            f"共绩返回错误 code={code_text}: {message}"
        )
    data = response.get("data")
    if not isinstance(data, dict):
        raise AdapterError("共绩响应格式异常: data 不是对象")
    results = data.get("results")
    if not isinstance(results, list):
        raise AdapterError("共绩响应格式异常: results 不是数组")
    return results


def _matches_filters(
    offer,
    *,
    gpu_model,
    region,
    min_free,
    max_price,
    min_vram_gb,
    min_ram_gb,
) -> bool:
    if gpu_model:
        haystack = f"{offer.gpu_model} {offer.display_name}".casefold()
        if gpu_model.casefold() not in haystack:
            return False
    if region:
        region_code = (offer.extra or {}).get("region_code") or ""
        haystack = f"{offer.region or ''} {region_code}".casefold()
        if region.casefold() not in haystack:
            return False
    if offer.free < min_free:
        return False
    if max_price is not None:
        if (
            offer.price_per_hour is None
            or offer.price_per_hour > max_price
        ):
            return False
    if min_vram_gb is not None:
        if (
            offer.gpu_memory_gb is None
            or offer.gpu_memory_gb < min_vram_gb
        ):
            return False
    if min_ram_gb is not None:
        ram = (offer.extra or {}).get("ram_per_gpu_gb")
        if ram is None or ram < min_ram_gb:
            return False
    return True


def _as_int(value, field: str, context: str) -> int:
    if isinstance(value, bool):
        raise AdapterError(
            f"共绩响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise AdapterError(
                f"共绩响应格式异常: {context}.{field} 非法"
            ) from None
        if not number.is_integer():
            raise AdapterError(
                f"共绩响应格式异常: {context}.{field} 非法"
            )
        return int(number)
    raise AdapterError(
        f"共绩响应格式异常: {context}.{field} 非法"
    )


def _as_float(value, field: str, context: str) -> float:
    if isinstance(value, bool):
        raise AdapterError(
            f"共绩响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise AdapterError(
                f"共绩响应格式异常: {context}.{field} 非法"
            ) from None
    else:
        raise AdapterError(
            f"共绩响应格式异常: {context}.{field} 非法"
        )
    if not math.isfinite(number):
        raise AdapterError(
            f"共绩响应格式异常: {context}.{field} 非法"
        )
    return number


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AdapterError(
            f"共绩返回重定向 HTTP {code}，已拒绝跟随"
        )


def _http_json(
    method: str,
    url: str,
    headers: dict,
    payload: Optional[dict],
    timeout: float,
) -> object:
    body = None
    if payload is not None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise AuthFailedError("共绩登录态失效或无权访问") from None
        if exc.code == 429:
            raise AdapterError("共绩请求被限流") from None
        raise AdapterError(
            f"请求共绩失败: HTTP {exc.code}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise AdapterError(f"请求共绩失败: {reason}") from None

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("共绩响应不是合法 JSON") from None
