from __future__ import annotations

from typing import Optional, Protocol

from cloudgpu.models import AdapterCapabilities, GpuOffer


class InventoryAdapter(Protocol):
    """调度核心只依赖这个入口；平台特有方法可按需额外提供。"""

    platform: str
    capabilities: AdapterCapabilities

    def list_offers(self, *, kind: Optional[str] = None) -> list[GpuOffer]:
        ...
