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

BASE_URL = "https://api-cloud.gpugeek.com"
MARKET_URL = "https://gpugeek.com/computing-power-list"
MARKET_PATH = "/api/v1/compute/market"


class GPUGeekAdapter:
    platform = "gpugeek"
    BASE_URL = BASE_URL
    MARKET_URL = MARKET_URL
    MARKET_PATH = MARKET_PATH
    BMS_PATH = "/api/v1/compute/market/bms"
    MARKET_TAGS_PATH = "/api/v1/compute/market/tags"
    BMS_TAGS_PATH = "/api/v1/compute/market/bms/tags"
    capabilities = AdapterCapabilities(
        read_only=True,
        machine_level=False,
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

    def list_offers(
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

        items, total, discount = self._fetch_all(
            self.MARKET_PATH, page_size, max_pages
        )
        checked_at = _format_time(self._clock())
        offers = []
        seen = set()
        for item in items:
            offer = self._cloud_offer(item, discount, checked_at)
            if offer.machine_id in seen:
                raise AdapterError(
                    f"GPUGeek 分页出现重复规格 {offer.machine_id}"
                )
            seen.add(offer.machine_id)
            if not _matches_cloud(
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

    def list_bms(
        self,
        *,
        gpu_model=None,
        region=None,
        min_available: int = 1,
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
        if min_available < 0:
            raise ValueError("min_available 不能为负数")
        for name, value in (
            ("max_price", max_price),
            ("min_vram_gb", min_vram_gb),
            ("min_ram_gb", min_ram_gb),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} 不能为负数")

        items, total, _ = self._fetch_all(
            self.BMS_PATH, page_size, max_pages
        )
        rows = []
        for item in items:
            row = _bms_row(item)
            if not _matches_bms(
                row,
                gpu_model=gpu_model,
                region=region,
                min_available=min_available,
                max_price=max_price,
                min_vram_gb=min_vram_gb,
                min_ram_gb=min_ram_gb,
            ):
                continue
            rows.append(row)

        rows.sort(
            key=lambda row: (
                row["price_per_month"] is None,
                row["price_per_month"] or 0,
                row["gpu_name"],
                row["region"],
                row["dc_id"],
                row["disk"] or "",
            )
        )
        return rows

    def list_bms_offers(
        self,
        *,
        gpu_model=None,
        region=None,
        min_available: int = 1,
        max_price=None,
        min_vram_gb=None,
        min_ram_gb=None,
        page_size: int = 100,
        max_pages: int = 20,
    ) -> list:
        """BMS 整机月租库存，映射为统一 GpuOffer。"""
        rows = self.list_bms(
            gpu_model=gpu_model,
            region=region,
            min_available=min_available,
            max_price=max_price,
            min_vram_gb=min_vram_gb,
            min_ram_gb=min_ram_gb,
            page_size=page_size,
            max_pages=max_pages,
        )
        checked_at = _format_time(self._clock())
        offers = []
        seen = set()
        for row in rows:
            monthly = row["price_per_month"]
            plans = []
            if monthly is not None:
                plans.append(
                    {
                        "unit": "month",
                        "price": round(monthly, 2),
                        "original": round(monthly, 2),
                        "member": None,
                        "scope": "machine",
                        "raw": {},
                    }
                )
            vram = row["vram_gb"]
            machine_id = (
                f"bms:{row['dc_id']}:"
                f"{row['label_name'] or row['gpu_name']}:"
                f"{row['disk'] or ''}"
            )
            if machine_id in seen:
                raise AdapterError(
                    f"GPUGeek BMS 出现重复机器: {machine_id}"
                )
            seen.add(machine_id)
            offers.append(
                GpuOffer(
                    platform=self.platform,
                    service_kind="bms",
                    gpu_model=row["gpu_name"],
                    display_name=row["gpu_name"],
                    description=row["cpu_name"] or "",
                    gpu_memory_gb=(
                        round(vram) if vram is not None else None
                    ),
                    free=row["available"],
                    total=None,
                    region=row["region"],
                    machine_id=machine_id,
                    price_per_hour=None,
                    charge_type="monthly",
                    url=(
                        "https://gpugeek.com/gpuBms/create-bms?"
                        + urllib.parse.urlencode(
                            {
                                "gpuName": row["gpu_name"],
                                "dcId": row["dc_id"],
                            }
                        )
                    ),
                    checked_at=checked_at,
                    extra={
                        "price_per_month": monthly,
                        "gpu_num": row["gpu_num"],
                        "cpu_name": row["cpu_name"],
                        "cpu_cores": row["cpu_cores"],
                        "memory_gb": row["memory_gb"],
                        "disk": row["disk"],
                        "nic": row["nic"],
                        "channel": row["channel"],
                        "label_name": row["label_name"],
                        "dc_id": row["dc_id"],
                        "price_plans": plans,
                        "raw": row["raw"],
                    },
                )
            )
        return offers

    def list_models(self, *, kind: str = "cloud") -> list:
        if kind not in ("cloud", "bms"):
            raise ValueError(f"未知 GPUGeek 市场类型: {kind}")
        entries = {}
        if kind == "cloud":
            offers = self.list_offers(min_free=0)
            for offer in offers:
                entry = entries.setdefault(
                    offer.gpu_model,
                    {
                        "name": offer.gpu_model,
                        "count": 0,
                        "min_price": None,
                    },
                )
                entry["count"] += 1
                if offer.price_per_hour is not None and (
                    entry["min_price"] is None
                    or offer.price_per_hour < entry["min_price"]
                ):
                    entry["min_price"] = offer.price_per_hour
            tags = self._fetch_tags(self.MARKET_TAGS_PATH)
        else:
            rows = self.list_bms(min_available=0)
            for row in rows:
                entry = entries.setdefault(
                    row["gpu_name"],
                    {
                        "name": row["gpu_name"],
                        "count": 0,
                        "min_price": None,
                    },
                )
                entry["count"] += 1
                if row["price_per_month"] is not None and (
                    entry["min_price"] is None
                    or row["price_per_month"] < entry["min_price"]
                ):
                    entry["min_price"] = row["price_per_month"]
            tags = self._fetch_tags(self.BMS_TAGS_PATH)

        for name in tags["models"]:
            entries.setdefault(
                name,
                {"name": name, "count": 0, "min_price": None},
            )
        return sorted(entries.values(), key=lambda item: item["name"])

    def list_regions(self, *, kind: str = "cloud") -> list:
        if kind not in ("cloud", "bms"):
            raise ValueError(f"未知 GPUGeek 市场类型: {kind}")
        counts = {}
        if kind == "cloud":
            offers = self.list_offers(min_free=0)
            for offer in offers:
                name = offer.region or "未知"
                counts[name] = counts.get(name, 0) + 1
            tags = self._fetch_tags(self.MARKET_TAGS_PATH)
        else:
            rows = self.list_bms(min_available=0)
            for row in rows:
                name = row["region"] or "未知"
                counts[name] = counts.get(name, 0) + 1
            tags = self._fetch_tags(self.BMS_TAGS_PATH)

        for name in tags["regions"]:
            counts.setdefault(name, 0)
        return [
            {"name": name, "count": count}
            for name, count in sorted(counts.items())
        ]

    def _fetch_tags(self, path: str) -> dict:
        url = f"{self.BASE_URL}{path}"
        headers = {
            "User-Agent": "cloudgpu/0.1",
            "Referer": self.MARKET_URL,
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
                f"请求 GPUGeek 失败: {type(exc).__name__}"
            ) from None
        return _parse_tags(response)

    def _fetch_all(self, path, page_size: int, max_pages: int):
        items, total, discount = self._fetch_page(
            path, 1, page_size
        )
        if total > page_size * max_pages:
            raise AdapterError(
                f"GPUGeek 共 {total} 条，分页 {max_pages} 页上限不足"
            )

        all_items = list(items)
        seen_pages = {_page_fingerprint(items)}
        page_number = 1
        while len(all_items) < total:
            page_number += 1
            if page_number > max_pages:
                raise AdapterError(
                    f"GPUGeek 分页超过上限 {max_pages}"
                )
            next_items, next_total, next_discount = (
                self._fetch_page(path, page_number, page_size)
            )
            fingerprint = _page_fingerprint(next_items)
            if fingerprint in seen_pages:
                raise AdapterError(
                    "GPUGeek 分页出现重复页"
                )
            seen_pages.add(fingerprint)
            if next_total != total:
                raise AdapterError(
                    "GPUGeek 分页期间总数发生变化"
                )
            if next_discount != discount:
                raise AdapterError(
                    "GPUGeek 分页期间折扣发生变化"
                )
            all_items.extend(next_items)

        if len(all_items) != total:
            raise AdapterError(
                f"GPUGeek 分页结果不完整：预期 {total} 条，"
                f"实得 {len(all_items)} 条"
            )
        return all_items, total, discount

    def _fetch_page(self, path, page_number: int, page_size: int):
        params = {
            "pn": page_number,
            "ps": page_size,
            "sort": "0",
        }
        url = (
            f"{self.BASE_URL}{path}?"
            f"{urllib.parse.urlencode(params)}"
        )
        headers = {
            "User-Agent": "cloudgpu/0.1",
            "Referer": self.MARKET_URL,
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
                f"请求 GPUGeek 失败: {type(exc).__name__}"
            ) from None
        return _validate_page(
            response, path, page_number, page_size
        )

    def _cloud_offer(self, item, discount, checked_at: str) -> GpuOffer:
        if not isinstance(item, dict):
            raise AdapterError(
                "GPUGeek 响应格式异常: 列表项不是对象"
            )
        gpu_name = item.get("gpuName")
        if not isinstance(gpu_name, str) or not gpu_name.strip():
            raise AdapterError(
                "GPUGeek 响应格式异常: gpuName 非法"
            )
        dc_id = item.get("dcId")
        if not isinstance(dc_id, str) or not dc_id.strip():
            raise AdapterError(
                "GPUGeek 响应格式异常: dcId 非法"
            )
        gpu_num = _as_int(item.get("gpuNum"), "gpuNum", gpu_name)
        used = _as_int(
            item.get("gpuUsedNum"), "gpuUsedNum", gpu_name
        )
        if gpu_num < 0 or used < 0 or used > gpu_num:
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name} 卡数非法"
            )
        free = gpu_num - used

        region = (
            item.get("dcName")
            or item.get("regionName")
            or dc_id
        )
        if not isinstance(region, str) or not region.strip():
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name} 地区为空"
            )
        cpu_name = item.get("cpuName")
        if cpu_name is not None and not isinstance(cpu_name, str):
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name}.cpuName 非法"
            )
        cpu_cores = item.get("cpuCoreNum")
        if cpu_cores is not None:
            cpu_cores = _as_int(
                cpu_cores, "cpuCoreNum", gpu_name
            )
            if cpu_cores < 0:
                raise AdapterError(
                    f"GPUGeek 响应格式异常: {gpu_name}.cpuCoreNum 为负"
                )

        memory_bytes = item.get("memorySize")
        if memory_bytes is not None:
            memory_bytes = _as_optional_float(
                memory_bytes, "memorySize", gpu_name
            )
            if memory_bytes is not None and memory_bytes < 0:
                raise AdapterError(
                    f"GPUGeek 响应格式异常: {gpu_name}.memorySize 为负"
                )
        memory_gb = (
            round(memory_bytes / 1024**3, 1)
            if memory_bytes is not None
            else None
        )

        vram_gb = _as_optional_float(
            item.get("vRam"), "vRam", gpu_name
        )
        if vram_gb is not None and vram_gb < 0:
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name}.vRam 为负"
            )
        price = _as_optional_float(
            item.get("price"), "price", gpu_name
        )
        if price is not None and price < 0:
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name}.price 为负"
            )
        price_per_hour = (
            None
            if price is None
            else round(price * discount, 2)
        )

        spec_id = (
            f"{dc_id}|{gpu_name}|{cpu_name or ''}|"
            f"{cpu_cores or 0}c|{_num(memory_gb)}g|"
            f"{_num(vram_gb)}g"
        )

        return GpuOffer(
            platform=self.platform,
            service_kind="cloud",
            gpu_model=gpu_name,
            display_name=gpu_name,
            description=cpu_name or "",
            gpu_memory_gb=(
                round(vram_gb) if vram_gb is not None else None
            ),
            free=free,
            total=gpu_num,
            region=region,
            machine_id=spec_id,
            price_per_hour=price_per_hour,
            charge_type="payg",
            url=self.MARKET_URL,
            checked_at=checked_at,
            extra={
                "dc_id": dc_id,
                "region_name": item.get("regionName"),
                "cpu_name": cpu_name,
                "cpu_core_num": cpu_cores,
                "memory_bytes": memory_bytes,
                "memory_gb": memory_gb,
                "vram_gb": vram_gb,
                "instance_discount": discount,
                "original_price": price,
                "discounted_price": price_per_hour,
                "price_plans": (
                    [
                        {
                            "unit": "hour",
                            "price": price_per_hour,
                            "original": price,
                            "member": (
                                price_per_hour
                                if discount != 1.0
                                else None
                            ),
                            "scope": "gpu",
                            "raw": {},
                        }
                    ]
                    if price_per_hour is not None
                    else []
                ),
                "label_id": item.get("labelId"),
                "label_name": item.get("labelName"),
                "icon_url": item.get("iconUrl"),
                "created_at": item.get("createdAt"),
                "raw": dict(item),
            },
        )


def _page_fingerprint(items) -> str:
    return json.dumps(items, sort_keys=True, ensure_ascii=False)


def _parse_tags(response) -> dict:
    if not isinstance(response, dict):
        raise AdapterError("GPUGeek 标签响应异常: 顶层不是对象")
    code = response.get("code")
    if isinstance(code, bool) or code != 0:
        raise AdapterError(
            f"GPUGeek 返回错误 code={code!r}: "
            f"{response.get('message') or ''}"
        )
    data = response.get("data")
    if not isinstance(data, dict):
        raise AdapterError("GPUGeek 标签响应异常: 缺少 data")
    tags = data.get("tags")
    if not isinstance(tags, dict):
        raise AdapterError("GPUGeek 标签响应异常: 缺少 tags")

    gpu_types = tags.get("GpuType")
    if not isinstance(gpu_types, list):
        raise AdapterError(
            "GPUGeek 标签响应异常: GpuType 不是数组"
        )
    models = []
    for item in gpu_types:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("name"), str)
            or not item["name"].strip()
        ):
            raise AdapterError(
                "GPUGeek 标签响应异常: GpuType 名称非法"
            )
        models.append(item["name"])

    dc_info = tags.get("dcInfo")
    if not isinstance(dc_info, list):
        raise AdapterError(
            "GPUGeek 标签响应异常: dcInfo 不是数组"
        )
    regions = []
    for item in dc_info:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("dcName"), str)
            or not item["dcName"].strip()
        ):
            raise AdapterError(
                "GPUGeek 标签响应异常: dcInfo 名称非法"
            )
        if item["dcName"] not in regions:
            regions.append(item["dcName"])

    groups = tags.get("dcGroups")
    if groups is not None:
        if not isinstance(groups, list):
            raise AdapterError(
                "GPUGeek 标签响应异常: dcGroups 不是数组"
            )
        for group in groups:
            if not isinstance(group, dict):
                raise AdapterError(
                    "GPUGeek 标签响应异常: dcGroups 项非法"
                )
            datacenters = group.get("datacenters")
            if not isinstance(datacenters, list):
                raise AdapterError(
                    "GPUGeek 标签响应异常: datacenters 不是数组"
                )
            for dc in datacenters:
                if (
                    not isinstance(dc, dict)
                    or not isinstance(dc.get("dcName"), str)
                    or not dc["dcName"].strip()
                ):
                    raise AdapterError(
                        "GPUGeek 标签响应异常: 数据中心名称非法"
                    )
                if dc["dcName"] not in regions:
                    regions.append(dc["dcName"])

    return {"models": models, "regions": regions}


def _bms_row(item) -> dict:
    if not isinstance(item, dict):
        raise AdapterError(
            "GPUGeek 响应格式异常: BMS 列表项不是对象"
        )
    gpu_name = item.get("gpuName")
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        raise AdapterError(
            "GPUGeek 响应格式异常: BMS gpuName 非法"
        )
    dc_id = item.get("dcId")
    if not isinstance(dc_id, str) or not dc_id.strip():
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.dcId 非法"
        )
    region = (
        item.get("dcName")
        or item.get("regionName")
        or dc_id
    )
    if not isinstance(region, str) or not region.strip():
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name} 地区为空"
        )

    gpu_num = _as_int(item.get("gpuNum"), "gpuNum", gpu_name)
    if gpu_num < 0:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.gpuNum 为负"
        )
    if "count" not in item:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.count 缺失"
        )
    available = _as_int(item.get("count"), "count", gpu_name)
    if available < 0:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.count 为负"
        )

    cpu_name = _optional_str(
        item.get("cpuName"), "cpuName", gpu_name
    )
    cpu_cores = item.get("cpuCoreNum")
    if cpu_cores is not None:
        cpu_cores = _as_int(
            cpu_cores, "cpuCoreNum", gpu_name
        )
        if cpu_cores < 0:
            raise AdapterError(
                f"GPUGeek 响应格式异常: {gpu_name}.cpuCoreNum 为负"
            )

    memory_gb = _as_optional_float(
        item.get("memorySize"), "memorySize", gpu_name
    )
    if memory_gb is not None and memory_gb < 0:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.memorySize 为负"
        )
    vram_gb = _as_optional_float(
        item.get("vRam"), "vRam", gpu_name
    )
    if vram_gb is not None and vram_gb < 0:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.vRam 为负"
        )
    price = _as_optional_float(
        item.get("price"), "price", gpu_name
    )
    if price is not None and price < 0:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {gpu_name}.price 为负"
        )

    return {
        "gpu_name": gpu_name,
        "gpu_num": gpu_num,
        "available": available,
        "price_per_month": price,
        "cpu_name": cpu_name,
        "cpu_cores": cpu_cores,
        "memory_gb": memory_gb,
        "vram_gb": vram_gb,
        "disk": _optional_str(
            item.get("diskDesc"), "diskDesc", gpu_name
        ),
        "nic": _optional_str(
            item.get("nicDesc"), "nicDesc", gpu_name
        ),
        "region": region,
        "dc_id": dc_id,
        "channel": _optional_str(
            item.get("channel"), "channel", gpu_name
        ),
        "label_name": _optional_str(
            item.get("labelName"), "labelName", gpu_name
        ),
        "raw": dict(item),
    }


def _matches_bms(
    row,
    *,
    gpu_model,
    region,
    min_available,
    max_price,
    min_vram_gb,
    min_ram_gb,
) -> bool:
    if (
        gpu_model
        and gpu_model.casefold() not in row["gpu_name"].casefold()
    ):
        return False
    if region:
        haystack = (
            f"{row['region']} "
            f"{row['raw'].get('regionName') or ''} "
            f"{row['dc_id']}"
        ).casefold()
        if region.casefold() not in haystack:
            return False
    if row["available"] < min_available:
        return False
    if max_price is not None:
        if (
            row["price_per_month"] is None
            or row["price_per_month"] > max_price
        ):
            return False
    if min_vram_gb is not None:
        if (
            row["vram_gb"] is None
            or row["vram_gb"] < min_vram_gb
        ):
            return False
    if min_ram_gb is not None:
        gpu_num = row["gpu_num"]
        memory_gb = row["memory_gb"]
        if (
            memory_gb is None
            or not gpu_num
            or gpu_num <= 0
            or memory_gb / gpu_num < min_ram_gb
        ):
            return False
    return True


def _matches_cloud(
    offer,
    *,
    gpu_model,
    region,
    min_free,
    max_price,
    min_vram_gb,
    min_ram_gb,
) -> bool:
    if (
        gpu_model
        and gpu_model.casefold() not in offer.gpu_model.casefold()
    ):
        return False
    if region:
        extra = offer.extra or {}
        haystack = (
            f"{offer.region or ''} "
            f"{extra.get('region_name') or ''} "
            f"{extra.get('dc_id') or ''}"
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
        memory_gb = (offer.extra or {}).get("memory_gb")
        if (
            memory_gb is None
            or not offer.total
            or offer.total <= 0
            or memory_gb / offer.total < min_ram_gb
        ):
            return False
    return True


def _validate_page(response, path, page_number, page_size):
    if not isinstance(response, dict):
        raise AdapterError("GPUGeek 响应格式异常: 顶层不是对象")
    code = response.get("code")
    if isinstance(code, bool) or code != 0:
        raise AdapterError(
            f"GPUGeek 返回错误 code={code!r}: "
            f"{response.get('message') or ''}"
        )
    data = response.get("data")
    if not isinstance(data, dict):
        raise AdapterError("GPUGeek 响应格式异常: 缺少 data")
    total = _as_int(data.get("total"), "total", "data")
    if total < 0:
        raise AdapterError("GPUGeek 响应格式异常: total 为负")
    pn = _as_int(data.get("pn"), "pn", "data")
    ps = _as_int(data.get("ps"), "ps", "data")
    if pn != page_number:
        raise AdapterError(
            f"GPUGeek 分页异常: 请求第 {page_number} 页，返回第 {pn} 页"
        )
    if ps != page_size:
        raise AdapterError(
            f"GPUGeek 分页异常: 请求每页 {page_size} 条，返回 {ps} 条"
        )
    items = data.get("list")
    if not isinstance(items, list):
        raise AdapterError("GPUGeek 响应格式异常: list 不是数组")
    if total == 0 and items:
        raise AdapterError(
            "GPUGeek 响应格式异常: total 为 0 但仍有列表项"
        )
    if total > 0 and not items:
        raise AdapterError(
            "GPUGeek 响应格式异常: total 大于 0 但列表为空"
        )
    discount = _discount(data.get("instanceDiscount"))
    return items, total, discount


def _discount(value) -> float:
    if value in (None, ""):
        return 1.0
    number = _as_optional_float(
        value, "instanceDiscount", "data"
    )
    if number is None:
        return 1.0
    if number < 0:
        raise AdapterError(
            "GPUGeek 响应格式异常: instanceDiscount 为负"
        )
    return 1.0 if number == 0 else number


def _as_int(value, field: str, context: str) -> int:
    if isinstance(value, bool):
        raise AdapterError(
            f"GPUGeek 响应格式异常: {context}.{field} 非法"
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
                f"GPUGeek 响应格式异常: {context}.{field} 非法"
            ) from None
        if not number.is_integer():
            raise AdapterError(
                f"GPUGeek 响应格式异常: {context}.{field} 非法"
            )
        return int(number)
    raise AdapterError(
        f"GPUGeek 响应格式异常: {context}.{field} 非法"
    )


def _as_optional_float(value, field: str, context: str):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise AdapterError(
            f"GPUGeek 响应格式异常: {context}.{field} 非法"
        )
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise AdapterError(
                f"GPUGeek 响应格式异常: {context}.{field} 非法"
            ) from None
    else:
        raise AdapterError(
            f"GPUGeek 响应格式异常: {context}.{field} 非法"
        )
    if not math.isfinite(number):
        raise AdapterError(
            f"GPUGeek 响应格式异常: {context}.{field} 非法"
        )
    return number


def _optional_str(value, field: str, context: str):
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise AdapterError(
            f"GPUGeek 响应格式异常: {context}.{field} 非法"
        )
    return value


def _num(value) -> str:
    if value is None:
        return ""
    return f"{value:g}"


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AdapterError(
            f"GPUGeek 返回重定向 HTTP {code}，已拒绝跟随"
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
        body = json.dumps(payload, ensure_ascii=False).encode(
            "utf-8"
        )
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
            raise AdapterError("GPUGeek 请求被限流") from None
        raise AdapterError(
            f"请求 GPUGeek 失败: HTTP {exc.code}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(
            exc
        ).__name__
        raise AdapterError(
            f"请求 GPUGeek 失败: {reason}"
        ) from None

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError(
            "GPUGeek 响应不是合法 JSON"
        ) from None
