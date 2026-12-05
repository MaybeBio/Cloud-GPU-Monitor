from __future__ import annotations

import base64
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional

from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    OrderRejectedError,
    OrderUncertainError,
)
from cloudgpu.models import AdapterCapabilities, GpuOffer, filter_offers

Fetch = Callable[[str, str, dict, Optional[dict], float], object]

BASE_URL = "https://www.autodl.com/api/v1"
MARKET_URL = "https://www.autodl.com/market/list"
DEFAULT_TOKEN_FILE = Path.home() / ".cloudgpu" / "autodl.token"
@dataclass(frozen=True)
class AutoDLGpu:
    name: str
    memory_gb: Optional[int]
    series: Optional[str]
    chip_corp: Optional[str]
    cpu_arch: Optional[str]
    extra: Optional[dict] = None


@dataclass(frozen=True)
class AutoDLRegion:
    region_sign: str
    region_name: str
    data_center: str
    visible: str
    used_for: str
    extra: Optional[dict] = None


@dataclass(frozen=True)
class AutoDLRegionGroup:
    data_center: str
    region_name: str
    region_signs: tuple


@dataclass(frozen=True)
class AutoDLImage:
    id: str
    label: str
    kind: str
    uuid: str
    cuda: Optional[str]
    cpu_arch: Optional[str]
    chip_corp: Optional[str]
    raw: dict


@dataclass(frozen=True)
class AutoDLQuote:
    price_info: dict
    hourly_total: float


@dataclass(frozen=True)
class AutoDLInstance:
    uuid: str
    name: str
    status: str
    gpu_name: Optional[str]
    gpu_count: Optional[int]
    region: Optional[str]
    machine_id: Optional[str]
    raw: dict
    deadline: Optional[str] = None


class AutoDLAdapter:
    platform = "autodl"
    BASE_URL = BASE_URL
    MARKET_URL = MARKET_URL
    HEADERS = {
        "Content-Type": "application/json",
        "Referer": "https://www.autodl.com/create",
        "AppVersion": "0.0.0",
        "User-Agent": "cloudgpu/0.1",
    }
    capabilities = AdapterCapabilities(
        read_only=False,
        purchase=True,
        instances=True,
        stop=True,
        machine_level=True,
        region=True,
        price=True,
        total=True,
    )

    def __init__(
        self,
        token: Optional[str] = None,
        token_env: str = "CLOUDGPU_AUTODL_TOKEN",
        token_file=None,
        timeout: float = 15.0,
        fetch: Optional[Fetch] = None,
        clock=None,
        env: Optional[Mapping[str, str]] = None,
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
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._env = os.environ if env is None else env

    def _resolve_token(self) -> str:
        if self._explicit_token:
            return self._explicit_token

        for name in (self._token_env, "AUTODL_TOKEN"):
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

    def _require_token(self) -> str:
        token = self._resolve_token()
        if not token:
            raise AuthRequiredError(
                "缺少 AutoDL token。浏览器登录 autodl.com，F12 Network "
                "复制任意 /api/v1/ 请求的 Authorization，写入 "
                f"{self._token_file}（chmod 600）或设置 "
                f"{self._token_env}"
            )
        expiry = jwt_expiry(token)
        if expiry is not None and expiry <= self._clock():
            raise AuthRequiredError(
                f"AutoDL token 已过期，请重新获取并写入 "
                f"{self._token_file}"
            )
        return token

    def require_token(self) -> str:
        return self._require_token()

    def _call(
        self,
        method: str,
        path: str,
        payload: Optional[dict] = None,
        require_auth: bool = True,
    ):
        headers = dict(self.HEADERS)
        if require_auth:
            headers["Authorization"] = self._require_token()

        try:
            response = self._fetch(
                method,
                self.BASE_URL + path,
                headers,
                payload,
                self.timeout,
            )
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"请求 AutoDL 失败: {type(exc).__name__}"
            ) from None

        if not isinstance(response, dict):
            raise AdapterError("AutoDL 响应格式异常: 顶层不是对象")

        code = response.get("code")
        if code == "Success":
            return response.get("data")
        if code == "AuthorizeFailed":
            raise AuthFailedError(response.get("msg") or "登录态失效")
        raise AdapterError(
            f"AutoDL 返回错误 {code}: {response.get('msg') or ''}"
        )

    def list_models(self) -> list:
        data = self._call(
            "GET", "/machine/gpu_type", require_auth=False
        )
        if not isinstance(data, list):
            raise AdapterError("AutoDL 响应格式异常: gpu_type 不是列表")

        models = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise AdapterError(
                    f"AutoDL 响应格式异常: gpu_type[{index}] 不是对象"
                )
            name = item.get("gpu_name")
            if not isinstance(name, str) or not name:
                raise AdapterError(
                    f"AutoDL 响应格式异常: gpu_type[{index}].gpu_name 非法"
                )
            memory = item.get("gpu_memory")
            if memory is not None and (
                isinstance(memory, bool)
                or not isinstance(memory, int)
                or memory < 0
            ):
                raise AdapterError(
                    f"AutoDL 响应格式异常: {name}.gpu_memory 非法"
                )
            models.append(
                AutoDLGpu(
                    name=name,
                    memory_gb=(
                        round(memory / 1024 ** 3)
                        if memory is not None
                        else None
                    ),
                    series=_optional_str(
                        item.get("gpu_series_type"), name, "gpu_series_type"
                    ),
                    chip_corp=_optional_str(
                        item.get("chip_corp"), name, "chip_corp"
                    ),
                    cpu_arch=_optional_str(
                        item.get("cpu_arch"), name, "cpu_arch"
                    ),
                    extra=dict(item),
                )
            )
        return models

    def list_regions(self, include_hidden: bool = False) -> list:
        data = self._call(
            "GET", "/region/list", require_auth=False
        )
        if not isinstance(data, list):
            raise AdapterError("AutoDL 响应格式异常: region/list 不是列表")

        regions = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise AdapterError(
                    f"AutoDL 响应格式异常: region[{index}] 不是对象"
                )
            region_sign = item.get("region_sign")
            region_name = item.get("region_name")
            data_center = item.get("data_center")
            for field, value in (
                ("region_sign", region_sign),
                ("region_name", region_name),
                ("data_center", data_center),
            ):
                if not isinstance(value, str) or not value:
                    raise AdapterError(
                        f"AutoDL 响应格式异常: region[{index}].{field} 非法"
                    )
            visible = item.get("visible")
            used_for = item.get("used_for")
            if not isinstance(visible, str) or not isinstance(used_for, str):
                raise AdapterError(
                    f"AutoDL 响应格式异常: region[{index}] 可见性字段非法"
                )
            if not include_hidden and (
                visible != "all" or used_for != "all"
            ):
                continue
            regions.append(
                AutoDLRegion(
                    region_sign=region_sign,
                    region_name=region_name,
                    data_center=data_center,
                    visible=visible,
                    used_for=used_for,
                    extra=dict(item),
                )
            )
        return regions

    def region_groups(self, include_hidden: bool = False) -> list:
        order = []
        grouped = {}
        for region in self.list_regions(include_hidden):
            if region.data_center not in grouped:
                grouped[region.data_center] = {
                    "region_name": region.region_name,
                    "region_signs": [],
                }
                order.append(region.data_center)
            grouped[region.data_center]["region_signs"].append(
                region.region_sign
            )

        groups = []
        for data_center in order:
            item = grouped[data_center]
            signs = tuple(dict.fromkeys(item["region_signs"]))
            groups.append(
                AutoDLRegionGroup(
                    data_center=data_center,
                    region_name=item["region_name"],
                    region_signs=signs,
                )
            )
        return groups

    def list_offers(
        self,
        *,
        kind: Optional[str] = None,
        regions=None,
        models=None,
    ) -> list:
        self._require_token()
        if kind is None:
            kind = "region"
        if kind != "region":
            raise ValueError(f"不支持的 kind: {kind}")

        region_patterns = _as_list(regions)
        groups = self.region_groups()
        if region_patterns:
            groups = [
                group
                for group in groups
                if any(
                    pattern in (group.region_name, group.data_center)
                    or pattern in group.region_signs
                    for pattern in region_patterns
                )
            ]
            if not groups:
                raise ValueError(
                    f"未找到匹配地区: {', '.join(region_patterns)}"
                )

        catalog = {gpu.name: gpu for gpu in self.list_models()}
        checked_at = _format_time(self._clock())
        offers = []

        for group in groups:
            data = self._call(
                "POST",
                "/machine/region/gpu_type",
                {"region_sign_list": list(group.region_signs)},
            )
            if not isinstance(data, list):
                raise AdapterError(
                    "AutoDL 响应格式异常: region/gpu_type 不是列表"
                )

            parsed = {}
            for index, item in enumerate(data):
                if not isinstance(item, dict):
                    raise AdapterError(
                        f"AutoDL 响应格式异常: region/gpu_type[{index}] 不是对象"
                    )
                for model, info in item.items():
                    if not isinstance(model, str) or not model:
                        raise AdapterError(
                            f"AutoDL 响应格式异常: region/gpu_type[{index}] 型号非法"
                        )
                    if not isinstance(info, dict):
                        raise AdapterError(
                            f"AutoDL 响应格式异常: {model} 计数不是对象"
                        )
                    idle = info.get("idle_gpu_num")
                    total = info.get("total_gpu_num")
                    if not _is_non_negative_int(idle):
                        raise AdapterError(
                            f"AutoDL 响应格式异常: {model}.idle_gpu_num 非法"
                        )
                    if not _is_non_negative_int(total):
                        raise AdapterError(
                            f"AutoDL 响应格式异常: {model}.total_gpu_num 非法"
                        )
                    parsed[model] = (idle, total, dict(info))

            for model, (idle, total, info) in parsed.items():
                meta = catalog.get(model)
                offers.append(
                    GpuOffer(
                        platform=self.platform,
                        service_kind="region",
                        gpu_model=model,
                        display_name=model,
                        description="",
                        gpu_memory_gb=(
                            meta.memory_gb if meta is not None else None
                        ),
                        free=idle,
                        total=total,
                        region=group.region_name,
                        machine_id=None,
                        price_per_hour=None,
                        charge_type="payg",
                        url=self.MARKET_URL,
                        checked_at=checked_at,
                        extra={
                            "data_center": group.data_center,
                            "region_signs": list(group.region_signs),
                            "series": (
                                meta.series if meta is not None else None
                            ),
                            "chip_corp": (
                                meta.chip_corp
                                if meta is not None
                                else None
                            ),
                            "cpu_arch": (
                                meta.cpu_arch
                                if meta is not None
                                else None
                            ),
                            "raw": info,
                        },
                    )
                )

        return filter_offers(offers, _as_list(models), min_free=0)

    def list_machines(
        self,
        *,
        region: str,
        gpu_model: str,
        min_idle: int = 1,
        max_price=None,
        min_vram_gb=None,
        min_ram_gb=None,
        min_cuda=None,
        page_size: int = 90,
        max_pages: int = 20,
    ) -> list:
        self._require_token()
        if not isinstance(region, str) or not region:
            raise ValueError("region 不能为空")
        if not isinstance(gpu_model, str) or not gpu_model:
            raise ValueError("gpu_model 不能为空")
        if min_idle < 0:
            raise ValueError("min_idle 不能为负数")
        for name, value in (
            ("max_price", max_price),
            ("min_vram_gb", min_vram_gb),
            ("min_ram_gb", min_ram_gb),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} 不能为负数")
        if min_cuda is not None and _cuda_version(min_cuda) is None:
            raise ValueError("min_cuda 不是合法版本号")
        if page_size < 1:
            raise ValueError("page_size 必须大于 0")
        if max_pages < 1:
            raise ValueError("max_pages 必须大于 0")

        matches = [
            item
            for item in self.list_regions()
            if region
            in (item.region_name, item.data_center, item.region_sign)
        ]
        if not matches:
            raise ValueError(f"未知地区: {region}")

        signs = tuple(
            dict.fromkeys(item.region_sign for item in matches)
        )
        region_name = matches[0].region_name
        catalog = {gpu.name: gpu for gpu in self.list_models()}
        meta = catalog.get(gpu_model)
        checked_at = _format_time(self._clock())
        offers = []
        page = 1

        while True:
            data = self._call(
                "POST",
                "/user/machine/list",
                {
                    "charge_type": "payg",
                    "region_sign": "",
                    "region_sign_list": list(signs),
                    "gpu_type_name": [gpu_model],
                    "machine_tag_name": [],
                    "gpu_idle_num": min_idle,
                    "mount_net_disk": False,
                    "cpu_arch": [],
                    "chip_corp": [],
                    "default_order": True,
                    "page_index": page,
                    "page_size": page_size,
                },
            )
            if not isinstance(data, dict):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list 不是对象"
                )
            items = data.get("list")
            if not isinstance(items, list):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list.list 不是列表"
                )
            result_total = data.get("result_total")
            if not _is_non_negative_int(result_total):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list.result_total 非法"
                )

            for index, item in enumerate(items):
                offer = self._machine_offer(
                    item,
                    index,
                    region_name,
                    meta,
                    checked_at,
                    min_idle,
                )
                if offer is not None:
                    offers.append(offer)

            if not items or page * page_size >= result_total:
                break
            if page >= max_pages:
                raise AdapterError(
                    "AutoDL 机器列表分页不完整，已超过 max_pages"
                )
            page += 1

        offers = [
            offer
            for offer in offers
            if _machine_matches_filters(
                offer,
                max_price=max_price,
                min_vram_gb=min_vram_gb,
                min_ram_gb=min_ram_gb,
                min_cuda=min_cuda,
            )
        ]
        offers.sort(
            key=lambda offer: (
                offer.price_per_hour is None,
                offer.price_per_hour or 0,
                offer.machine_id or "",
            )
        )
        return offers

    def _machine_offer(
        self,
        item,
        index: int,
        region_name: str,
        meta,
        checked_at: str,
        min_idle: int,
    ):
        if not isinstance(item, dict):
            raise AdapterError(
                f"AutoDL 响应格式异常: machine/list[{index}] 不是对象"
            )
        machine_id = item.get("machine_id")
        gpu_name = item.get("gpu_name")
        if not isinstance(machine_id, str) or not machine_id:
            raise AdapterError(
                f"AutoDL 响应格式异常: machine/list[{index}].machine_id 非法"
            )
        if not isinstance(gpu_name, str) or not gpu_name:
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.gpu_name 非法"
            )

        if item.get("on_line") in (0, 3, 4, 5, 6):
            return None

        max_instances = item.get("max_instance_num")
        bound = item.get("binding_instance_num")
        if (
            isinstance(max_instances, int)
            and not isinstance(max_instances, bool)
            and isinstance(bound, int)
            and not isinstance(bound, bool)
            and max_instances <= bound
        ):
            return None

        idle = item.get("gpu_idle_num")
        total = item.get("gpu_number")
        if not _is_non_negative_int(idle):
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.gpu_idle_num 非法"
            )
        if not _is_non_negative_int(total):
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.gpu_number 非法"
            )

        if idle < min_idle:
            return None

        price_raw = item.get("payg_price")
        if price_raw is None:
            price = None
        elif isinstance(price_raw, bool) or not isinstance(
            price_raw, (int, float)
        ):
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.payg_price 非法"
            )
        else:
            price = float(price_raw) / 1000

        price_plans = _autodl_price_plans(item, machine_id)
        hour_plan = next(
            (
                plan
                for plan in price_plans
                if plan["unit"] == "hour"
            ),
            None,
        )
        if hour_plan is not None:
            price = hour_plan["price"]

        base = item.get("machine_base_info") or {}
        if not isinstance(base, dict):
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.machine_base_info 非法"
            )
        cpu_name = base.get("cpu_name")
        if cpu_name is not None and not isinstance(cpu_name, str):
            raise AdapterError(
                f"AutoDL 响应格式异常: {machine_id}.cpu_name 非法"
            )

        host_region = item.get("region_name")
        if not isinstance(host_region, str) or not host_region:
            host_region = region_name

        return GpuOffer(
            platform=self.platform,
            service_kind="machine",
            gpu_model=gpu_name,
            display_name=gpu_name,
            description=item.get("machine_alias") or "",
            gpu_memory_gb=meta.memory_gb if meta is not None else None,
            free=idle,
            total=total,
            region=host_region,
            machine_id=machine_id,
            price_per_hour=price,
            charge_type="payg",
            url=_machine_create_url(item, machine_id),
            checked_at=checked_at,
            extra={
                "machine_alias": item.get("machine_alias"),
                "machine_name": item.get("machine_name"),
                "description": item.get("description"),
                "gpu_used": item.get("gpu_used"),
                "gpu_order_num": item.get("gpu_order_num"),
                "binding_instance_num": item.get(
                    "binding_instance_num"
                ),
                "max_instance_num": item.get("max_instance_num"),
                "health_status": item.get("health_status"),
                "heart_status": item.get("heart_status"),
                "machine_source": item.get("machine_source"),
                "created_at": item.get("created_at"),
                "update_at": item.get("update_at"),
                "enable_container_pro": item.get(
                    "enable_container_pro"
                ),
                "machine_tags": item.get("machine_tag_info"),
                "rent_deadline": item.get("rent_deadline"),
                "machine_sku_info": item.get("machine_sku_info"),
                "price_plans": price_plans,
                "disk_expand_price": item.get(
                    "data_disk_expand_price"
                ),
                "max_instance_disk_size": item.get(
                    "max_instance_disk_size"
                ),
                "max_data_disk_expand_size": item.get(
                    "max_data_disk_expand_size"
                ),
                "disk_type": item.get("disk_type"),
                "driver_version": item.get("driver_version"),
                "floating_point_hash_rate": item.get(
                    "floating_point_hash_rate"
                ),
                "cpu_per_gpu": item.get("cpu_per_gpu"),
                "mem_per_gpu": item.get("mem_per_gpu"),
                "highest_cuda_version": item.get(
                    "highest_cuda_version"
                ),
                "cpu_name": cpu_name,
                "machine_base_info": base,
                "on_line": item.get("on_line"),
                "region_sign": item.get("region_sign"),
                "raw": dict(item),
            },
        )


    def power_off(self, instance_uuid: str):
        if not isinstance(instance_uuid, str) or not instance_uuid:
            raise ValueError("instance_uuid 不能为空")
        data = self._call(
            "POST",
            "/instance/power_off",
            {"instance_uuid": instance_uuid},
        )
        return data if isinstance(data, dict) else {}

    def power_on(self, instance_uuid: str):
        if not isinstance(instance_uuid, str) or not instance_uuid:
            raise ValueError("instance_uuid 不能为空")
        data = self._call(
            "POST",
            "/instance/power_on",
            {"instance_uuid": instance_uuid},
        )
        return data if isinstance(data, dict) else {}

    def wallet_balance(self) -> dict:
        data = self._call("GET", "/wallet/balance")
        if not isinstance(data, dict):
            raise AdapterError(
                "AutoDL 响应格式异常: wallet/balance 不是对象"
            )
        for key in ("assets", "voucher_balance"):
            value = data.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise AdapterError(
                    f"AutoDL 响应格式异常: wallet/balance.{key} 非法"
                )
        return data

    def list_images(self, *, gpu_model: str) -> list:
        if not isinstance(gpu_model, str) or not gpu_model:
            raise ValueError("gpu_model 不能为空")
        models = {item.name: item for item in self.list_models()}
        model = models.get(gpu_model)
        if model is None:
            raise ValueError(f"未知 AutoDL 型号: {gpu_model}")
        if not model.cpu_arch or not model.chip_corp:
            raise AdapterError(
                f"AutoDL 型号缺少架构信息: {gpu_model}"
            )

        filters = {
            "cpu_arch": [model.cpu_arch],
            "chip_corp": [model.chip_corp],
        }
        base = self._call("POST", "/image/all", filters)
        private = self._call(
            "POST", "/image/private/get", filters
        )
        if not isinstance(base, list):
            raise AdapterError(
                "AutoDL 响应格式异常: image/all 不是列表"
            )
        if not isinstance(private, list):
            raise AdapterError(
                "AutoDL 响应格式异常: image/private/get 不是列表"
            )

        images = []
        for image in _flatten_base_images(base):
            if (
                image.cpu_arch != model.cpu_arch
                or image.chip_corp != model.chip_corp
            ):
                continue
            if not _image_cuda_ok(image, model.series):
                continue
            images.append(image)

        for index, item in enumerate(private):
            if not isinstance(item, dict):
                raise AdapterError(
                    f"AutoDL 响应格式异常: 私有镜像[{index}] 不是对象"
                )
            uuid = item.get("image_uuid")
            name = item.get("name")
            if not isinstance(uuid, str) or not uuid:
                raise AdapterError(
                    f"AutoDL 响应格式异常: 私有镜像[{index}].image_uuid 非法"
                )
            if not isinstance(name, str):
                name = ""
            image = AutoDLImage(
                id="private:" + uuid,
                label="我的镜像 / " + name,
                kind="private",
                uuid=uuid,
                cuda=_optional_str(
                    item.get("cuda_v"), str(uuid), "cuda_v"
                ),
                cpu_arch=_optional_str(
                    item.get("cpu_arch"), str(uuid), "cpu_arch"
                ),
                chip_corp=_optional_str(
                    item.get("chip_corp"), str(uuid), "chip_corp"
                ),
                raw=dict(item),
            )
            if (
                image.cpu_arch != model.cpu_arch
                or image.chip_corp != model.chip_corp
            ):
                continue
            if not _image_cuda_ok(image, model.series):
                continue
            images.append(image)

        images.sort(
            key=lambda image: (image.kind, image.label, image.id)
        )
        return images

    def search_candidates(
        self,
        *,
        gpu_model: str,
        count: int,
        region=None,
        machine_ids=(),
        min_vram_gb=None,
        min_ram_gb=None,
        min_cuda=None,
        max_card_price=None,
        page_size: int = 90,
        max_pages: int = 20,
    ) -> list:
        if not isinstance(gpu_model, str) or not gpu_model:
            raise ValueError("gpu_model 不能为空")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):
            raise ValueError("count 必须是 >=1 的整数")
        for name, value in (
            ("max_card_price", max_card_price),
            ("min_vram_gb", min_vram_gb),
            ("min_ram_gb", min_ram_gb),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} 不能为负数")
        if min_cuda is not None and _cuda_version(min_cuda) is None:
            raise ValueError("min_cuda 不是合法版本号")
        if isinstance(machine_ids, str):
            machine_ids = (machine_ids,)
        machine_ids = tuple(machine_ids or ())
        if page_size < 1:
            raise ValueError("page_size 必须大于 0")
        if max_pages < 1:
            raise ValueError("max_pages 必须大于 0")

        signs = ()
        if region:
            matches = [
                item
                for item in self.list_regions()
                if region
                in (
                    item.region_name,
                    item.data_center,
                    item.region_sign,
                )
            ]
            if not matches:
                raise ValueError(f"未知 AutoDL 地区: {region}")
            signs = tuple(
                dict.fromkeys(
                    item.region_sign for item in matches
                )
            )

        catalog = {
            item.name: item for item in self.list_models()
        }
        meta = catalog.get(gpu_model)
        checked_at = _format_time(self._clock())
        offers = []
        page = 1

        while True:
            data = self._call(
                "POST",
                "/user/machine/list",
                {
                    "charge_type": "payg",
                    "region_sign": "",
                    "region_sign_list": list(signs),
                    "gpu_type_name": [gpu_model],
                    "machine_tag_name": [],
                    "gpu_idle_num": count,
                    "mount_net_disk": False,
                    "cpu_arch": [],
                    "chip_corp": [],
                    "default_order": True,
                    "page_index": page,
                    "page_size": page_size,
                },
            )
            if not isinstance(data, dict):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list 不是对象"
                )
            items = data.get("list")
            if not isinstance(items, list):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list.list 不是列表"
                )
            result_total = data.get("result_total")
            if not _is_non_negative_int(result_total):
                raise AdapterError(
                    "AutoDL 响应格式异常: machine/list.result_total 非法"
                )

            for index, item in enumerate(items):
                offer = self._machine_offer(
                    item,
                    index,
                    "",
                    meta,
                    checked_at,
                    count,
                )
                if offer is not None:
                    offers.append(offer)

            if not items or page * page_size >= result_total:
                break
            if page >= max_pages:
                raise AdapterError(
                    "AutoDL 机器列表分页不完整，已超过 max_pages"
                )
            page += 1

        offers = [
            offer
            for offer in offers
            if _machine_matches_filters(
                offer,
                max_price=max_card_price,
                min_vram_gb=min_vram_gb,
                min_ram_gb=min_ram_gb,
                min_cuda=min_cuda,
                machine_ids=machine_ids,
            )
        ]
        offers.sort(
            key=lambda offer: (
                offer.price_per_hour is None,
                offer.price_per_hour or 0,
                offer.machine_id or "",
            )
        )
        return offers

    def preview_order(
        self, *, machine_id: str, count: int
    ) -> AutoDLQuote:
        if not isinstance(machine_id, str) or not machine_id:
            raise ValueError("machine_id 不能为空")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):
            raise ValueError("count 必须是 >=1 的整数")

        data = self._call(
            "POST",
            "/order/price/preview",
            {
                "machine_id": machine_id,
                "charge_type": "payg",
                "duration": 1,
                "num": count,
                "coupon_id_list": [],
                "expand_data_disk": 0,
            },
        )
        if not isinstance(data, dict):
            raise AdapterError(
                "AutoDL 响应格式异常: 报价不是对象"
            )
        raw = data.get("origin_price")
        if isinstance(raw, bool):
            raise AdapterError(
                "AutoDL 响应格式异常: origin_price 非法"
            )
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise AdapterError(
                "AutoDL 响应格式异常: origin_price 非法"
            ) from None
        if not math.isfinite(value) or value <= 0:
            raise AdapterError(
                "AutoDL 响应格式异常: origin_price 非法"
            )
        return AutoDLQuote(
            price_info=dict(data),
            hourly_total=value / 1000,
        )

    def create_payg_order(
        self,
        *,
        machine_id: str,
        count: int,
        image: AutoDLImage,
        instance_name: str,
        price_info: dict,
    ) -> str:
        if not isinstance(machine_id, str) or not machine_id:
            raise ValueError("machine_id 不能为空")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):
            raise ValueError("count 必须是 >=1 的整数")
        if not isinstance(instance_name, str) or not instance_name:
            raise ValueError("instance_name 不能为空")
        if image.kind not in ("base", "private"):
            raise ValueError(f"未知镜像类型: {image.kind}")
        if not isinstance(price_info, dict):
            raise ValueError("price_info 必须是对象")

        instance = {
            "machine_id": machine_id,
            "charge_type": "payg",
            "req_gpu_amount": count,
            "instance_name": instance_name,
            "base_image_uuid": (
                image.uuid if image.kind == "base" else ""
            ),
            "private_image_uuid": (
                image.uuid if image.kind == "private" else ""
            ),
            "reproduction_uuid": "",
            "cg_application_uuid": "",
            "reproduction_id": 0,
            "cg_application_info": {
                "image_name": "",
                "current_version_id": 0,
                "current_version": "",
                "image_id": 0,
            },
            "expand_data_disk": 0,
        }
        payload = {
            "instance_info": instance,
            "price_info": price_info,
        }
        headers = dict(self.HEADERS)
        headers["Authorization"] = self._require_token()

        try:
            response = self._fetch(
                "POST",
                self.BASE_URL + "/order/instance/create/payg",
                headers,
                payload,
                self.timeout,
            )
        except Exception as exc:
            raise OrderUncertainError(
                f"AutoDL 下单结果未知: {type(exc).__name__}"
            ) from None

        if not isinstance(response, dict):
            raise OrderUncertainError(
                "AutoDL 下单响应不是对象"
            )
        code = response.get("code")
        message = response.get("msg")
        if not isinstance(code, str) or not code:
            raise OrderUncertainError(
                "AutoDL 下单响应缺少 code"
            )
        if code == "Success":
            data = response.get("data")
            if not isinstance(data, str) or not data.strip():
                raise OrderUncertainError(
                    "AutoDL 下单响应缺少实例 ID"
                )
            return data
        if code == "AuthorizeFailed":
            raise AuthFailedError(message or "登录态失效")
        if code == "MachineGpuNumUpdateFailed":
            raise OrderRejectedError(
                message or "库存已变化",
                kind="sold_out",
                code=code,
            )
        raise OrderRejectedError(
            f"AutoDL 拒绝下单 {code}: {message or ''}",
            kind="rejected",
            code=code,
        )

    def list_instances(
        self,
        *,
        name: str = "",
        page_size: int = 50,
        max_pages: int = 20,
    ) -> list:
        if not isinstance(name, str):
            raise ValueError("name 必须是字符串")
        if page_size < 1:
            raise ValueError("page_size 必须大于 0")
        if max_pages < 1:
            raise ValueError("max_pages 必须大于 0")

        page = 1
        rows = []
        seen = set()
        while True:
            data = self._call(
                "POST",
                "/instance",
                {
                    "page_index": page,
                    "page_size": page_size,
                    "name": name,
                    "status": [],
                    "charge_type": [],
                },
            )
            if not isinstance(data, dict):
                raise AdapterError(
                    "AutoDL 响应格式异常: instance 不是对象"
                )
            items = data.get("list")
            if not isinstance(items, list):
                raise AdapterError(
                    "AutoDL 响应格式异常: instance.list 不是列表"
                )
            total = data.get("result_total")
            if not _is_non_negative_int(total):
                raise AdapterError(
                    "AutoDL 响应格式异常: instance.result_total 非法"
                )

            for index, item in enumerate(items):
                row = _instance(item, index)
                if row.uuid in seen:
                    raise AdapterError(
                        f"AutoDL 实例分页出现重复 uuid {row.uuid}"
                    )
                seen.add(row.uuid)
                rows.append(row)

            if not items or page * page_size >= total:
                break
            if page >= max_pages:
                raise AdapterError(
                    "AutoDL 实例列表分页不完整，已超过 max_pages"
                )
            page += 1

        if len(rows) != total:
            raise AdapterError(
                f"AutoDL 实例列表不完整：预期 {total} 条，"
                f"实得 {len(rows)} 条"
            )
        return rows


_AUTODL_PLAN_UNITS = {
    "payg": "hour",
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "yearly": "year",
}


def _machine_create_url(item, machine_id: str) -> str:
    region_sign = item.get("region_sign")
    if (
        isinstance(region_sign, str)
        and region_sign
        and isinstance(machine_id, str)
        and machine_id
    ):
        return (
            "https://www.autodl.com/create/"
            f"{urllib.parse.quote(region_sign, safe='')}/"
            f"{urllib.parse.quote(machine_id, safe='')}/"
            "1/payg"
        )
    return MARKET_URL


def _autodl_price_plans(item, machine_id: str) -> list:
    skus = item.get("machine_sku_info")
    if skus is None:
        return []
    if not isinstance(skus, list):
        raise AdapterError(
            f"AutoDL 响应格式异常: {machine_id}.machine_sku_info 非法"
        )
    plans = []
    for sku in skus:
        if not isinstance(sku, dict):
            raise AdapterError(
                "AutoDL 响应格式异常: machine_sku_info 条目非法"
            )
        unit = _AUTODL_PLAN_UNITS.get(sku.get("type"))
        if unit is None:
            continue
        current = _positive_price(
            sku.get("current_price"), machine_id
        )
        if current is None:
            continue
        normal = current
        member = None
        levels = sku.get("level_config")
        if levels is not None:
            if not isinstance(levels, list):
                raise AdapterError(
                    "AutoDL 响应格式异常: level_config 非法"
                )
            for level in levels:
                if not isinstance(level, dict):
                    continue
                price = _positive_price(
                    level.get("discounted_price"), machine_id
                )
                if price is None:
                    continue
                if level.get("level_name") == "normal_user":
                    normal = price
                elif level.get("level_name") == "member_user":
                    member = price
        chosen = member if member is not None else normal
        plans.append(
            {
                "unit": unit,
                "price": round(chosen, 2),
                "original": round(normal, 2),
                "member": (
                    round(member, 2)
                    if member is not None
                    else None
                ),
                "scope": "gpu",
                "raw": dict(sku),
            }
        )
    return plans


def _positive_price(value, context: str):
    if value in (None, ""):
        return None
    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise AdapterError(
            f"AutoDL 响应格式异常: {context}.price 非法"
        )
    number = float(value) / 1000
    if not math.isfinite(number) or number <= 0:
        raise AdapterError(
            f"AutoDL 响应格式异常: {context}.price 非法"
        )
    return number


def _flatten_base_images(nodes, path=()):
    if not isinstance(nodes, list):
        raise AdapterError(
            "AutoDL 响应格式异常: 镜像树不是列表"
        )
    for node in nodes:
        if not isinstance(node, dict):
            raise AdapterError(
                "AutoDL 响应格式异常: 镜像节点不是对象"
            )
        label = node.get("label_name")
        if isinstance(label, str):
            yield from _flatten_base_images(
                node.get("children", []), (*path, label)
            )
        elif isinstance(label, dict):
            uuid = label.get("uuid")
            if not isinstance(uuid, str) or not uuid:
                continue
            cuda = label.get("v")
            yield AutoDLImage(
                id="base:" + uuid,
                label=" / ".join(
                    (*path, str(cuda) if cuda is not None else "")
                ).strip(" /"),
                kind="base",
                uuid=uuid,
                cuda=(
                    str(cuda) if cuda is not None else None
                ),
                cpu_arch=_optional_str(
                    label.get("cpu_arch"), uuid, "cpu_arch"
                ),
                chip_corp=_optional_str(
                    label.get("chip_corp"), uuid, "chip_corp"
                ),
                raw=dict(node),
            )
        else:
            raise AdapterError(
                "AutoDL 响应格式异常: 镜像标签非法"
            )


_CUDA_FLOORS = {
    "NVIDIA-Ampere": (11, 0),
    "NVIDIA-Ada": (11, 3),
    "NVIDIA-Blackwell": (12, 8),
}


def _machine_matches_filters(
    offer: GpuOffer,
    *,
    max_price,
    min_vram_gb,
    min_ram_gb,
    min_cuda,
    machine_ids=(),
) -> bool:
    if machine_ids and offer.machine_id not in machine_ids:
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
        ram_bytes = extra.get("mem_per_gpu")
        if not _is_non_negative_int(ram_bytes):
            return False
        if ram_bytes / 1024 ** 3 < min_ram_gb:
            return False
    if min_cuda is not None:
        required = _cuda_version(min_cuda)
        supported = _cuda_version(extra.get("highest_cuda_version"))
        if supported is None or supported < required:
            return False
    return True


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


def _image_cuda_ok(image, series) -> bool:
    if not image.cuda:
        return image.chip_corp != "nvidia"
    version = _cuda_version(image.cuda)
    if version is None:
        return image.chip_corp != "nvidia"
    floor = _CUDA_FLOORS.get(series or "", (0, 0))
    return version >= floor


def _instance(item, index: int) -> AutoDLInstance:
    if not isinstance(item, dict):
        raise AdapterError(
            f"AutoDL 响应格式异常: instance[{index}] 不是对象"
        )
    uuid = item.get("uuid")
    if not isinstance(uuid, str) or not uuid:
        raise AdapterError(
            f"AutoDL 响应格式异常: instance[{index}].uuid 非法"
        )
    name = item.get("name")
    status = item.get("status")
    gpu_name = item.get("gpu_name")
    region = item.get("region_name") or item.get("region_sign")
    machine_id = item.get("machine_id")
    deadline = (
        item.get("deadline")
        or item.get("deadline_time")
        or item.get("rent_deadline")
    )
    count = item.get("req_gpu_amount")
    return AutoDLInstance(
        uuid=uuid,
        name=name if isinstance(name, str) else "",
        status=status if isinstance(status, str) else "",
        gpu_name=gpu_name if isinstance(gpu_name, str) else None,
        gpu_count=(
            count
            if _is_non_negative_int(count)
            else None
        ),
        region=region if isinstance(region, str) else None,
        machine_id=(
            machine_id if isinstance(machine_id, str) else None
        ),
        deadline=(
            str(deadline)
            if deadline not in (None, "")
            else None
        ),
        raw=dict(item),
    )


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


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


def _optional_str(value, name: str, field: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AdapterError(
            f"AutoDL 响应格式异常: {name}.{field} 不是字符串"
        )
    return value


def jwt_expiry(token: str) -> Optional[datetime]:
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(payload))
        return datetime.fromtimestamp(int(data["exp"]), tz=timezone.utc)
    except Exception:
        return None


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
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise AdapterError(f"请求 AutoDL 失败: {reason}") from None

    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("AutoDL 响应不是合法 JSON") from None
