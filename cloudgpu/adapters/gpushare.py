from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional

from cloudgpu.errors import AdapterError, AuthFailedError, AuthRequiredError
from cloudgpu.models import AdapterCapabilities, GpuOffer

Fetch = Callable[[str, str, dict, Optional[dict], float], object]

BASE_URL = "https://api.gpushare.com/app/api/market/machine/list"
MARKET_URL = "https://www.gpushare.com/store"
DEFAULT_TOKEN_FILE = Path.home() / ".cloudgpu" / "gpushare.token"
class GpuShareAdapter:
    platform = "gpushare"
    BASE_URL = BASE_URL
    MARKET_URL = MARKET_URL
    HEADERS = {
        "Accept": "application/json",
        "Referer": "https://www.gpushare.com/store",
        "User-Agent": "cloudgpu/0.1",
    }
    capabilities = AdapterCapabilities(
        read_only=True,
        machine_level=True,
        region=True,
        price=True,
        total=True,
    )

    def __init__(
        self,
        token: Optional[str] = None,
        token_env: str = "CLOUDGPU_GPUSHARE_TOKEN",
        token_file=None,
        timeout: float = 15.0,
        fetch: Optional[Fetch] = None,
        env: Optional[Mapping[str, str]] = None,
        clock=None,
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

    def _resolve_token(self) -> str:
        if self._explicit_token:
            return self._explicit_token

        for name in (self._token_env, "GPUSHARE_TOKEN"):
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
                f"缺少恒源云 token。请设置 {self._token_env}，"
                "或从 Cookie gpu_share_token 获取后写入 "
                f"{self._token_file}（chmod 600）"
            )
        expiry = _jwt_expiry(token)
        if expiry is not None and expiry <= self._clock():
            raise AuthRequiredError(
                "恒源云 token 已过期，请重新从 Cookie 获取 "
                f"gpu_share_token 并写入 {self._token_file}"
            )
        return token

    def _auth_value(self) -> str:
        token = self.require_token()
        if token.lower().startswith("bearer "):
            return token
        return f"Bearer {token}"

    def list_machines(
        self,
        *,
        gpu_model=None,
        region=None,
        min_free: int = 1,
        max_price=None,
        min_vram_gb=None,
        min_ram_gb=None,
        min_cuda=None,
        page_size: int = 50,
        max_pages: int = 200,
    ) -> list:
        if page_size < 1:
            raise ValueError("page_size 必须大于 0")
        if max_pages < 1:
            raise ValueError("max_pages 必须大于 0")
        if min_free < 0:
            raise ValueError("min_free 不能为负数")
        for name, value in (
            ("max_price", max_price),
            ("min_vram_gb", min_vram_gb),
            ("min_ram_gb", min_ram_gb),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} 不能为负数")
        if min_cuda is not None and _version_tuple(min_cuda) is None:
            raise ValueError("min_cuda 不是合法版本号")

        self.require_token()
        items, total = self._fetch_page(1, page_size)
        pages = math.ceil(total / page_size) if total else 0
        if pages > max_pages:
            raise AdapterError(
                f"恒源云市场共 {total} 条，超出分页上限 {max_pages}"
            )

        all_items = list(items)
        for page in range(2, pages + 1):
            next_items, next_total = self._fetch_page(page, page_size)
            if next_total != total:
                raise AdapterError("恒源云分页期间总数发生变化")
            all_items.extend(next_items)

        if len(all_items) != total:
            raise AdapterError(
                f"恒源云分页结果不完整：预期 {total} 条，实得 "
                f"{len(all_items)} 条"
            )

        seen = set()
        for item in all_items:
            if not isinstance(item, dict):
                raise AdapterError("恒源云响应格式异常: 机器条目不是对象")
            machine_id = item.get("machineId")
            if not isinstance(machine_id, str) or not machine_id:
                raise AdapterError("恒源云响应格式异常: machineId 缺失")
            if machine_id in seen:
                raise AdapterError(
                    f"恒源云分页出现重复机器 {machine_id}"
                )
            seen.add(machine_id)

        offers = []
        for item in all_items:
            offer = self._machine_offer(item)
            if offer is None:
                continue
            if not _matches_filters(
                offer,
                gpu_model=gpu_model,
                region=region,
                min_free=min_free,
                max_price=max_price,
                min_vram_gb=min_vram_gb,
                min_ram_gb=min_ram_gb,
                min_cuda=min_cuda,
            ):
                continue
            offers.append(offer)

        offers.sort(
            key=lambda offer: (
                offer.price_per_hour is None,
                offer.price_per_hour or 0,
                offer.machine_id or "",
            )
        )
        return offers

    def list_models(self) -> list:
        offers = self.list_machines(min_free=0)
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
        offers = self.list_machines(min_free=0)
        counts = {}
        for offer in offers:
            name = offer.region or "未知"
            counts[name] = counts.get(name, 0) + 1
        return [
            {"name": name, "count": count}
            for name, count in sorted(counts.items())
        ]

    def _fetch_page(self, page: int, page_size: int):
        params = {
            "pn": page,
            "ps": page_size,
            "minGpuNum": 1,
            "priceOrder": "asc",
            "skuName": "payg",
        }
        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
        headers = dict(self.HEADERS)
        headers["Authorization"] = self._auth_value()

        try:
            response = self._fetch(
                "GET", url, headers, None, self.timeout
            )
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"请求恒源云失败: {type(exc).__name__}"
            ) from None

        return _validate_page(response)

    def _machine_offer(self, item):
        machine_id = item.get("machineId")
        info = item.get("baseInfo") or {}
        if not isinstance(info, dict):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.baseInfo 非法"
            )

        gpu_name = info.get("gpuName") or item.get("gpuName")
        if not isinstance(gpu_name, str) or not gpu_name:
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.gpuName 非法"
            )

        status = _as_int(item.get("status"), "status", machine_id)
        is_online = item.get("isOnline")
        if not isinstance(is_online, bool):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.isOnline 非法"
            )
        if status != 1 or not is_online:
            return None

        gpu_num = _as_int(item.get("gpuNum"), "gpuNum", machine_id)
        gpu_used = _as_int(
            item.get("gpuUsed"), "gpuUsed", machine_id
        )
        if gpu_num < 0 or gpu_used < 0 or gpu_used > gpu_num:
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.gpuNum/gpuUsed 非法"
            )

        skus = item.get("skuList")
        if not isinstance(skus, list):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.skuList 非法"
            )
        payg = [
            sku
            for sku in skus
            if isinstance(sku, dict) and sku.get("skuName") == "payg"
        ]
        if not payg:
            return None
        if len(payg) != 1:
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id} 有多个 payg SKU"
            )
        sku = payg[0]
        sku_status = _as_int(
            sku.get("status"), "payg.status", machine_id
        )
        sku_enable = _as_int(
            sku.get("enable"), "payg.enable", machine_id
        )
        if sku_status != 1 or sku_enable != 1:
            return None

        price_raw = sku.get("price")
        price = (
            None
            if price_raw is None
            else _as_float(
                price_raw, "payg.price", machine_id
            )
        )

        price_plans = _gpushare_price_plans(skus, machine_id)

        memory = _size_gb(info.get("gpuMemory"), raw_bytes=False)
        memory_total = _size_gb(
            info.get("memoryTotal"), raw_bytes=True
        )
        ram_per_gpu = (
            memory_total / gpu_num
            if memory_total is not None and gpu_num > 0
            else None
        )

        region = item.get("regionName")
        if region is not None and not isinstance(region, str):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.regionName 非法"
            )
        cuda = info.get("gpuToolkitVersion")
        if cuda is not None and not isinstance(cuda, str):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.gpuToolkitVersion 非法"
            )
        vm_type = info.get("vmType")
        if vm_type is not None and not isinstance(vm_type, str):
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.vmType 非法"
            )

        url = (
            f"{MARKET_URL}/hire/create?"
            + urllib.parse.urlencode(
                {
                    "id": machine_id,
                    "skuName": "payg",
                    "regionName": region or "",
                    "system": vm_type or "docker",
                }
            )
        )

        return GpuOffer(
            platform=self.platform,
            service_kind="machine",
            gpu_model=gpu_name,
            display_name=gpu_name,
            description=machine_id,
            gpu_memory_gb=(
                round(memory) if memory is not None else None
            ),
            free=gpu_num - gpu_used,
            total=gpu_num,
            region=region,
            machine_id=machine_id,
            price_per_hour=price,
            charge_type="payg",
            url=url,
            checked_at=_format_time(datetime.now(timezone.utc)),
            extra={
                "gpu_used": gpu_used,
                "gpu_toolkit_version": cuda,
                "vm_type": vm_type,
                "memory_total_gb": (
                    round(memory_total, 1)
                    if memory_total is not None
                    else None
                ),
                "ram_per_gpu_gb": (
                    round(ram_per_gpu, 1)
                    if ram_per_gpu is not None
                    else None
                ),
                "cpu_cores": _optional_int(
                    info.get("cpuCoreNum"), "cpuCoreNum",
                    machine_id,
                ),
                "cpu_per_gpu": _cpu_per_gpu(
                    info.get("cpuCoreNum"), gpu_num, machine_id
                ),
                "rent_deadline": _optional_str_field(
                    item.get("rentEndTime"),
                    "rentEndTime",
                    machine_id,
                ),
                "physical_cpu_num": _optional_int(
                    info.get("physicalCpuNum"), "physicalCpuNum",
                    machine_id,
                ),
                "disk_gb": (
                    round(_size_gb(info.get("diskSize"), True), 1)
                    if _size_gb(info.get("diskSize"), True)
                    is not None
                    else None
                ),
                "disk_type": _optional_str_field(
                    info.get("diskType"), "diskType",
                    machine_id,
                ),
                "driver_version": _optional_str_field(
                    info.get("gpuDriverVersion"),
                    "gpuDriverVersion",
                    machine_id,
                ),
                "os_name": _optional_str_field(
                    info.get("osName"), "osName", machine_id
                ),
                "net_upload_mbps": _net_mbps(
                    info.get("netUploadSpeed"),
                    "netUploadSpeed",
                    machine_id,
                ),
                "net_download_mbps": _net_mbps(
                    info.get("netDownloadSpeed"),
                    "netDownloadSpeed",
                    machine_id,
                ),
                "min_cuda_version": _optional_str_field(
                    info.get("minCudaVersion"),
                    "minCudaVersion",
                    machine_id,
                ),
                "status": status,
                "is_online": is_online,
                "system": vm_type,
                "payg_status": sku_status,
                "payg_enable": sku_enable,
                "sku_price": price,
                "price_plans": price_plans,
                "skus": skus,
                "raw": dict(item),
            },
        )


_GPUSHARE_PLAN_UNITS = {
    "payg": "hour",
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "yearly": "year",
}


def _gpushare_price_plans(skus, machine_id: str) -> list:
    plans = []
    for item in skus:
        if not isinstance(item, dict):
            continue
        unit = _GPUSHARE_PLAN_UNITS.get(item.get("skuName"))
        if unit is None:
            continue
        status = _as_int(
            item.get("status"), "status", machine_id
        )
        enable = _as_int(
            item.get("enable"), "enable", machine_id
        )
        if status != 1 or enable != 1:
            continue
        raw_price = item.get("price")
        if raw_price in (None, ""):
            continue
        price = _as_float(
            raw_price, "price", machine_id
        )
        if price < 0:
            raise AdapterError(
                f"恒源云响应格式异常: {machine_id}.price 为负"
            )
        plans.append(
            {
                "unit": unit,
                "price": round(price, 2),
                "original": round(price, 2),
                "member": None,
                "scope": "gpu",
                "raw": dict(item),
            }
        )
    return plans


def _jwt_expiry(token: str):
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(payload))
        return datetime.fromtimestamp(int(data["exp"]), tz=timezone.utc)
    except Exception:
        return None


def _validate_page(response):
    if not isinstance(response, dict):
        raise AdapterError("恒源云响应格式异常: 顶层不是对象")
    status = _normalize_status(response.get("status"))
    if status != 0:
        raise AdapterError(f"恒源云返回错误 status={status}")

    payload = (
        response
        if isinstance(response.get("list"), list)
        else response.get("data")
    )
    if not isinstance(payload, dict):
        raise AdapterError("恒源云响应格式异常: 缺少 list/data")
    items = payload.get("list")
    total = _as_int(payload.get("total"), "total", "data")
    if not isinstance(items, list):
        raise AdapterError("恒源云响应格式异常: list 不是数组")
    if total < 0 or total > 1000000:
        raise AdapterError("恒源云响应格式异常: total 非法")
    return items, total


def _normalize_status(value) -> int:
    if isinstance(value, bool):
        raise AdapterError("恒源云响应格式异常: status 非法")
    if isinstance(value, int):
        status = value
    elif isinstance(value, float) and value.is_integer():
        status = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if text in ("401", "403", "20013"):
            raise AuthFailedError("恒源云登录态失效或无权访问")
        try:
            status = int(text)
        except ValueError:
            raise AdapterError(
                "恒源云响应格式异常: status 非法"
            ) from None
    else:
        raise AdapterError("恒源云响应格式异常: status 非法")

    if status in (401, 403, 20013):
        raise AuthFailedError("恒源云登录态失效或无权访问")
    return status


def _as_int(value, field: str, context: str) -> int:
    if isinstance(value, bool):
        raise AdapterError(
            f"恒源云响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            number = float(text)
        except ValueError:
            raise AdapterError(
                f"恒源云响应格式异常: {context}.{field} 非法"
            ) from None
        if not number.is_integer():
            raise AdapterError(
                f"恒源云响应格式异常: {context}.{field} 非法"
            )
        return int(number)
    raise AdapterError(
        f"恒源云响应格式异常: {context}.{field} 非法"
    )


def _as_float(value, field: str, context: str) -> float:
    if isinstance(value, bool):
        raise AdapterError(
            f"恒源云响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            raise AdapterError(
                f"恒源云响应格式异常: {context}.{field} 非法"
            ) from None
    raise AdapterError(
        f"恒源云响应格式异常: {context}.{field} 非法"
    )


def _matches_filters(
    offer,
    *,
    gpu_model,
    region,
    min_free,
    max_price,
    min_vram_gb,
    min_ram_gb,
    min_cuda,
) -> bool:
    if gpu_model and gpu_model.casefold() not in offer.gpu_model.casefold():
        return False
    if region:
        if not offer.region or region.casefold() not in offer.region.casefold():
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
    extra = offer.extra or {}
    if min_ram_gb is not None:
        ram = extra.get("ram_per_gpu_gb")
        if ram is None or ram < min_ram_gb:
            return False
    if min_cuda is not None:
        required = _version_tuple(min_cuda)
        supported = _version_tuple(extra.get("gpu_toolkit_version"))
        if supported is None or supported < required:
            return False
    return True


def is_valid_cuda_version(value) -> bool:
    return _version_tuple(value) is not None


def _version_tuple(text):
    if not isinstance(text, str):
        return None
    match = re.fullmatch(r"\d+(?:\.\d+){0,3}", text.strip())
    if not match:
        return None
    parts = [int(part) for part in match.group(0).split(".")]
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts[:4])


def _cpu_per_gpu(value, gpu_num, context):
    cores = _optional_int(value, "cpuCoreNum", context)
    if cores is None or gpu_num <= 0:
        return None
    return round(cores / gpu_num, 1)


def _optional_int(value, field, context):
    if value in (None, ""):
        return None
    return _as_int(value, field, context)


def _optional_str_field(value, field, context):
    if value is None:
        return None
    if not isinstance(value, str):
        raise AdapterError(
            f"恒源云响应格式异常: {context}.{field} 非法"
        )
    return value


def _net_mbps(value, field, context):
    if value in (None, ""):
        return None
    number = _as_float(value, field, context)
    if number < 0:
        raise AdapterError(
            f"恒源云响应格式异常: {context}.{field} 为负"
        )
    return round(number * 8 / 1_000_000, 1)


def _size_gb(value, raw_bytes: bool):
    if value is None:
        return None
    if isinstance(value, bool):
        raise AdapterError("恒源云响应格式异常: 内存字段非法")

    if isinstance(value, (int, float)):
        number = float(value)
        return number / 1024 ** 3 if raw_bytes else number

    if not isinstance(value, str):
        raise AdapterError("恒源云响应格式异常: 内存字段非法")

    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*(TiB|TB|GiB|GB|MiB|MB|KiB|KB|B)?\s*",
        value,
        re.IGNORECASE,
    )
    if not match:
        return None

    number = float(match.group(1))
    unit = (match.group(2) or "").upper()
    if unit in ("TIB", "TB"):
        return number * 1024
    if unit in ("GIB", "GB"):
        return number
    if unit in ("MIB", "MB"):
        return number / 1024
    if unit in ("KIB", "KB"):
        return number / 1048576
    if unit == "B":
        return number / 1073741824
    return number / 1024 ** 3 if raw_bytes else number


def _is_non_negative_int(value) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AdapterError(
            f"恒源云返回重定向 HTTP {code}，已拒绝跟随"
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
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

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
            raise AuthFailedError(
                "恒源云登录态失效或无权访问"
            ) from None
        if exc.code == 429:
            raise AdapterError("恒源云请求被限流") from None
        raise AdapterError(
            f"请求恒源云失败: HTTP {exc.code}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise AdapterError(f"请求恒源云失败: {reason}") from None

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("恒源云响应不是合法 JSON") from None
