from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class AdapterCapabilities:
    """平台适配器显式声明的能力，调度层据此决定可调用的操作。"""

    read_only: bool = True
    purchase: bool = False
    instances: bool = False
    stop: bool = False
    ttl: bool = False
    machine_level: bool = False
    region: bool = False
    price: bool = False
    total: bool = False


@dataclass(frozen=True)
class GpuOffer:
    """调度层统一视图。平台特有字段放 extra，不要求各平台同构。"""

    platform: str
    service_kind: Optional[str]
    gpu_model: str
    display_name: str
    description: str
    gpu_memory_gb: Optional[int]
    free: int
    total: Optional[int] = None
    region: Optional[str] = None
    machine_id: Optional[str] = None
    price_per_hour: Optional[float] = None
    charge_type: Optional[str] = None
    url: Optional[str] = None
    checked_at: str = ""
    extra: Optional[dict] = None

    @property
    def available(self) -> bool:
        return self.free > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def filter_offers(
    offers: Sequence[GpuOffer],
    gpu_patterns: Sequence[str] = (),
    min_free: int = 1,
    machine_ids: Sequence[str] = (),
) -> list[GpuOffer]:
    """按型号子串、最少空闲数和指定机器筛选，保持输入顺序。"""
    patterns = [pattern.lower() for pattern in gpu_patterns if pattern]
    selected = {machine_id for machine_id in machine_ids if machine_id}
    result = []
    for offer in offers:
        if offer.free < min_free:
            continue
        if selected and offer.machine_id not in selected:
            continue
        if patterns:
            haystack = (
                f"{offer.gpu_model} {offer.display_name} {offer.description}".lower()
            )
            if not any(pattern in haystack for pattern in patterns):
                continue
        result.append(offer)
    return result
