from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Optional

from cloudgpu.errors import AdapterError
from cloudgpu.models import AdapterCapabilities, GpuOffer

Fetch = Callable[[str, dict, float], object]
Clock = Callable[[], datetime]

KNOWN_FIELDS = frozenset({"name", "shortName", "description", "gpuMemory", "count"})


class MornAIAdapter:
    """晨涧云（mornai.cn）只读适配器。

    接口只提供全平台各型号空闲卡数，没有地区、价格、机器 ID 或总卡数。
    """

    platform = "mornai"
    BASE_URL = "https://api.mornai.cn/app-api"
    MARKET_URL = "https://www.mornai.cn/store/list"
    DETAIL_URL = "https://www.mornai.cn/store/detail"
    KINDS = ("cloud", "container")
    HEADERS = {
        "tenant-id": "1",
        "Referer": "https://www.mornai.cn/",
        "Accept": "application/json",
        "User-Agent": "cloudgpu/0.1",
    }
    capabilities = AdapterCapabilities(read_only=True)

    def __init__(
        self,
        timeout: float = 15.0,
        fetch: Optional[Fetch] = None,
        clock: Optional[Clock] = None,
    ) -> None:
        self.timeout = timeout
        self._fetch = fetch or _http_get_json
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def list_offers(self, *, kind: Optional[str] = None) -> list[GpuOffer]:
        if kind is None:
            kind = "cloud"
        if kind not in self.KINDS:
            raise ValueError(f"不支持的 kind: {kind}")
        url = f"{self.BASE_URL}/{kind}/resource/gpu/count"
        try:
            payload = self._fetch(url, dict(self.HEADERS), self.timeout)
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"请求晨涧云失败: {exc}") from exc

        checked_at = _format_time(self._clock())
        return self._parse(payload, kind, checked_at)

    def _parse(self, payload: object, kind: str, checked_at: str) -> list[GpuOffer]:
        if not isinstance(payload, dict):
            raise AdapterError("晨涧云响应格式异常: 顶层不是对象")

        code = payload.get("code")
        if code != 0:
            message = payload.get("msg") or ""
            raise AdapterError(f"晨涧云返回错误 code={code}: {message}")

        data = payload.get("data")
        if not isinstance(data, list):
            raise AdapterError("晨涧云响应格式异常: data 不是列表")

        offers = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise AdapterError(f"晨涧云响应格式异常: data[{index}] 不是对象")

            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise AdapterError(
                    f"晨涧云响应格式异常: data[{index}].name 缺失或非法"
                )

            count = item.get("count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise AdapterError(
                    f"晨涧云响应格式异常: {name}.count={count!r} 非法"
                )

            memory = item.get("gpuMemory")
            if memory is not None and (
                isinstance(memory, bool) or not isinstance(memory, int)
            ):
                raise AdapterError(
                    f"晨涧云响应格式异常: {name}.gpuMemory={memory!r} 非法"
                )

            short_name = item.get("shortName")
            if short_name is not None and not isinstance(short_name, str):
                raise AdapterError(
                    f"晨涧云响应格式异常: {name}.shortName 不是字符串"
                )

            description = item.get("description")
            if description is not None and not isinstance(description, str):
                raise AdapterError(
                    f"晨涧云响应格式异常: {name}.description 不是字符串"
                )

            extra = {
                key: value for key, value in item.items() if key not in KNOWN_FIELDS
            } or None

            offers.append(
                GpuOffer(
                    platform=self.platform,
                    service_kind=kind,
                    gpu_model=name,
                    display_name=short_name or name,
                    description=description or "",
                    gpu_memory_gb=memory,
                    free=count,
                    total=None,
                    region=None,
                    machine_id=None,
                    price_per_hour=None,
                    charge_type=None,
                    url=(
                        f"{self.DETAIL_URL}?"
                        + urllib.parse.urlencode({"name": name})
                    ),
                    checked_at=checked_at,
                    extra=extra,
                )
            )
        return offers


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_get_json(url: str, headers: dict, timeout: float) -> object:
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AdapterError(f"请求晨涧云失败: {exc}") from exc

    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError(f"晨涧云响应不是合法 JSON: {exc}") from exc
