from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Optional

from cloudgpu.errors import AdapterError
from cloudgpu.models import AdapterCapabilities, GpuOffer

Fetch = Callable[[str, str, dict, Optional[dict], float], object]

BASE_URL = "https://matpool.com/api/machines"
MARKET_URL = "https://matpool.com/host-market/gpu"
DOMAIN_NAMES = {
    0: "1区",
    11: "亚太2区",
    13: "13区",
    16: "16区",
    17: "17区",
}


class MatpoolAdapter:
    platform = "matpool"
    BASE_URL = BASE_URL
    MARKET_URL = MARKET_URL
    capabilities = AdapterCapabilities(
        read_only=True,
        machine_level=True,
        region=True,
        price=True,
        total=True,
    )

    def __init__(
        self,
        timeout: float = 15.0,
        fetch: Optional[Fetch] = None,
        clock=None,
    ) -> None:
        self.timeout = timeout
        self._fetch = fetch or _http_json
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def list_machines(
        self,
        *,
        gpu_model=None,
        region=None,
        min_free: int = 1,
        max_price=None,
        min_vram_gb=None,
        min_ram_gb=None,
        page_size: int = 100,
        max_pages: int = 20,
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

        items, total, num_pages = self._fetch_page(1, page_size)
        if num_pages > max_pages:
            raise AdapterError(
                f"矩池云共 {total} 台，分页 {num_pages} 超过上限 {max_pages}"
            )

        all_items = list(items)
        for page_number in range(2, num_pages + 1):
            next_items, next_total, _ = self._fetch_page(
                page_number, page_size
            )
            if next_total != total:
                raise AdapterError("矩池云分页期间总数发生变化")
            all_items.extend(next_items)

        if len(all_items) != total:
            raise AdapterError(
                f"矩池云分页结果不完整：预期 {total} 台，实得 "
                f"{len(all_items)} 台"
            )

        seen = set()
        for item in all_items:
            if not isinstance(item, dict):
                raise AdapterError("矩池云响应格式异常: 机器不是对象")
            agent_id = item.get("agentId")
            if isinstance(agent_id, bool) or not isinstance(
                agent_id, (int, str)
            ):
                raise AdapterError("矩池云响应格式异常: agentId 非法")
            key = str(agent_id)
            if not key:
                raise AdapterError("矩池云响应格式异常: agentId 为空")
            if key in seen:
                raise AdapterError(
                    f"矩池云分页出现重复机器 {key}"
                )
            seen.add(key)

        checked_at = _format_time(self._clock())
        offers = []
        for item in all_items:
            offer = self._machine_offer(item, checked_at)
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
                offer.machine_id or "",
            )
        )
        return offers

    def _fetch_page(self, page_number: int, page_size: int):
        params = {"page": page_number, "per_page": page_size}
        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
        headers = {
            "User-Agent": "cloudgpu/0.1",
            "Referer": "https://matpool.com/host-market/gpu",
            "Accept": "application/json",
        }
        try:
            response = self._fetch(
                "GET", url, headers, None, self.timeout
            )
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"请求矩池云失败: {type(exc).__name__}"
            ) from None
        return _validate_page(response)

    def _machine_offer(self, item, checked_at: str) -> GpuOffer:
        agent_id = _as_int(item.get("agentId"), "agentId", "machine")
        if "domain" not in item:
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.domain 缺失"
            )
        domain = _as_int(
            item.get("domain"), "domain", str(agent_id)
        )
        gpu = item.get("gpu") or {}
        if not isinstance(gpu, dict):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.gpu 非法"
            )
        available = _as_int(
            gpu.get("available"), "gpu.available", str(agent_id)
        )
        total = _as_int(
            gpu.get("total"), "gpu.total", str(agent_id)
        )
        if available < 0 or total < 0 or available > total:
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.gpu 数量非法"
            )

        hardware = item.get("hardware") or {}
        if not isinstance(hardware, dict):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.hardware 非法"
            )
        gpu_info = hardware.get("gpu") or {}
        machine_info = hardware.get("machine") or {}
        if not isinstance(gpu_info, dict) or not isinstance(
            machine_info, dict
        ):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.hardware 子字段非法"
            )

        gpu_name = gpu_info.get("gpuName")
        if not isinstance(gpu_name, str) or not gpu_name:
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.gpuName 非法"
            )
        gpu_ram = _as_int(
            gpu_info.get("gpuRamMB"), "gpuRamMB", gpu_name
        )
        if gpu_ram < 0:
            raise AdapterError(
                f"矩池云响应格式异常: {gpu_name}.gpuRamMB 为负"
            )

        cpu_name = machine_info.get("cpuName")
        if cpu_name is not None and not isinstance(cpu_name, str):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.cpuName 非法"
            )
        cpu_cores = _as_int(
            machine_info.get("totalCPUCores", 0),
            "totalCPUCores",
            str(agent_id),
        )
        ram_mb = _as_int(
            machine_info.get("ramMB", 0), "ramMB", str(agent_id)
        )
        total_ram = _as_int(
            machine_info.get("totalRAMMB", 0),
            "totalRAMMB",
            str(agent_id),
        )
        disk_gb = _as_int(
            machine_info.get("diskGB", 0), "diskGB", str(agent_id)
        )
        if min(cpu_cores, ram_mb, total_ram, disk_gb) < 0:
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id} 资源字段为负"
            )

        raw_price = hardware.get("priceMillicent")
        raw_discount = hardware.get("discountPriceMillicent")
        price_value = (
            None
            if raw_price in (None, "")
            else _as_float(raw_price, "priceMillicent", str(agent_id))
        )
        discount_value = (
            None
            if raw_discount in (None, "")
            else _as_float(
                raw_discount,
                "discountPriceMillicent",
                str(agent_id),
            )
        )
        if price_value is not None and price_value < 0:
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.priceMillicent 为负"
            )
        if discount_value is not None and discount_value < 0:
            raise AdapterError(
                "矩池云响应格式异常: "
                f"{agent_id}.discountPriceMillicent 为负"
            )
        chosen = (
            discount_value
            if discount_value is not None and discount_value > 0
            else price_value
        )
        price_per_hour = (
            None if chosen is None else chosen / 100000
        )

        driver = gpu_info.get("driver")
        if driver is not None and not isinstance(driver, str):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.driver 非法"
            )
        max_cuda = gpu_info.get("maxCUDAVer")
        if max_cuda is not None and not isinstance(max_cuda, str):
            raise AdapterError(
                f"矩池云响应格式异常: {agent_id}.maxCUDAVer 非法"
            )
        tflops = gpu_info.get("tflops")
        tflops_value = (
            None
            if tflops is None
            else _as_float(tflops, "tflops", str(agent_id))
        )

        region = DOMAIN_NAMES.get(domain, f"domain-{domain}")
        ram_per_gpu = round(ram_mb / 1024, 1)
        price_plans = _matpool_price_plans(
            item, price_per_hour, str(agent_id)
        )

        return GpuOffer(
            platform=self.platform,
            service_kind="machine",
            gpu_model=gpu_name,
            display_name=gpu_name,
            description=machine_info.get("cpuName") or "",
            gpu_memory_gb=round(gpu_ram / 1024),
            free=available,
            total=total,
            region=region,
            machine_id=str(agent_id),
            price_per_hour=price_per_hour,
            charge_type="payg",
            url=self.MARKET_URL,
            checked_at=checked_at,
            extra={
                "domain": domain,
                "region_code": domain,
                "cpu_name": cpu_name,
                "cpu_cores": cpu_cores,
                "ram_mb": ram_mb,
                "ram_per_gpu_gb": ram_per_gpu,
                "total_ram_mb": total_ram,
                "disk_gb": disk_gb,
                "pcie_ver": machine_info.get("pcieVer"),
                "motherboard": machine_info.get("motherboardName"),
                "driver": driver,
                "max_cuda": max_cuda,
                "tflops": tflops_value,
                "is_proprietary": item.get("isProprietary"),
                "resource_id": item.get("resourceID"),
                "items": item.get("items"),
                "price_millicent": raw_price,
                "discount_price_millicent": raw_discount,
                "price_plans": price_plans,
                "raw": dict(item),
            },
        )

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


_MATPOOL_PLAN_UNITS = {
    5: "day",
    3: "week",
    1: "month",
}


def _matpool_price_plans(item, hourly, context: str) -> list:
    plans = []
    if hourly is not None:
        plans.append(
            {
                "unit": "hour",
                "price": round(hourly, 2),
                "original": round(hourly, 2),
                "member": None,
                "scope": "gpu",
                "raw": {},
            }
        )
    hardware = item.get("hardware") or {}
    if not isinstance(hardware, dict):
        raise AdapterError(
            f"矩池云响应格式异常: {context}.hardware 非法"
        )
    # 机器列表把预付费套餐放在顶层 items；机器池接口则放在
    # hardware.items 内。两处都兼容。
    items = item.get("items")
    if items is None:
        items = hardware.get("items")
    if items is None:
        return plans
    if not isinstance(items, list):
        raise AdapterError(
            f"矩池云响应格式异常: {context}.items 非法"
        )
    for item in items:
        if not isinstance(item, dict):
            continue
        unit = _MATPOOL_PLAN_UNITS.get(item.get("paymentType"))
        if unit is None:
            continue
        prices = item.get("prices")
        if not isinstance(prices, list) or not prices:
            continue
        first = prices[0]
        if not isinstance(first, dict):
            continue
        cents = _as_float(
            first.get("priceCent"), "priceCent", context
        )
        if cents < 0:
            raise AdapterError(
                f"矩池云响应格式异常: {context}.priceCent 为负"
            )
        plans.append(
            {
                "unit": unit,
                "price": round(cents / 100, 2),
                "original": round(cents / 100, 2),
                "member": None,
                "scope": "gpu",
                "raw": dict(item),
            }
        )
    return plans


def _validate_page(response):
    if not isinstance(response, dict):
        raise AdapterError("矩池云响应格式异常: 顶层不是对象")
    code = response.get("code")
    if isinstance(code, bool) or code != 0:
        raise AdapterError(
            f"矩池云返回错误 code={code!r}: "
            f"{response.get('msg') or ''}"
        )
    pagination = response.get("pagination")
    if not isinstance(pagination, dict):
        raise AdapterError("矩池云响应格式异常: 缺少 pagination")
    total = _as_int(pagination.get("total"), "total", "pagination")
    num_pages = _as_int(
        pagination.get("numPages"), "numPages", "pagination"
    )
    if total < 0 or num_pages < 0:
        raise AdapterError("矩池云响应格式异常: 分页数值为负")
    machines = response.get("machines")
    if not isinstance(machines, list):
        raise AdapterError("矩池云响应格式异常: machines 不是数组")
    return machines, total, num_pages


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
    if gpu_model and gpu_model.casefold() not in offer.gpu_model.casefold():
        return False
    if region:
        extra = offer.extra or {}
        haystack = (
            f"{offer.region or ''} domain-{extra.get('domain')} "
            f"{extra.get('domain')}"
        ).casefold()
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
            f"矩池云响应格式异常: {context}.{field} 非法"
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
                f"矩池云响应格式异常: {context}.{field} 非法"
            ) from None
        if not number.is_integer():
            raise AdapterError(
                f"矩池云响应格式异常: {context}.{field} 非法"
            )
        return int(number)
    raise AdapterError(
        f"矩池云响应格式异常: {context}.{field} 非法"
    )


def _as_float(value, field: str, context: str) -> float:
    if isinstance(value, bool):
        raise AdapterError(
            f"矩池云响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise AdapterError(
                f"矩池云响应格式异常: {context}.{field} 非法"
            ) from None
    else:
        raise AdapterError(
            f"矩池云响应格式异常: {context}.{field} 非法"
        )
    if not math.isfinite(number):
        raise AdapterError(
            f"矩池云响应格式异常: {context}.{field} 非法"
        )
    return number


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AdapterError(
            f"矩池云返回重定向 HTTP {code}，已拒绝跟随"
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
        if exc.code == 429:
            raise AdapterError("矩池云请求被限流") from None
        raise AdapterError(
            f"请求矩池云失败: HTTP {exc.code}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise AdapterError(f"请求矩池云失败: {reason}") from None

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("矩池云响应不是合法 JSON") from None
