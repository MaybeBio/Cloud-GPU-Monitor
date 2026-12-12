from __future__ import annotations

import json

from cloudgpu.timefmt import format_cst

_LABELS = {
    "machine_alias": "机器别名",
    "machine_name": "机器名",
    "gpu_used": "已用 GPU",
    "gpu_order_num": "已订卡数",
    "binding_instance_num": "绑定实例数",
    "max_instance_num": "实例上限",
    "health_status": "健康状态",
    "heart_status": "心跳状态",
    "machine_source": "机器来源代码",
    "created_at": "创建时间",
    "update_at": "更新时间",
    "enable_container_pro": "容器 Pro",
    "machine_tags": "机器标签",
    "rent_deadline": "可租至",
    "disk_expand_price": "扩容存储价格",
    "max_instance_disk_size": "数据盘",
    "max_data_disk_expand_size": "可扩容空间",
    "disk_type": "磁盘类型",
    "driver_version": "驱动版本",
    "floating_point_hash_rate": "算力",
    "cpu_name": "CPU 型号",
    "cpu_per_gpu": "每卡 CPU",
    "mem_per_gpu": "每卡内存",
    "highest_cuda_version": "最高 CUDA",
    "price_per_month": "整机月价",
    "gpu_num": "整机 GPU",
    "memory_gb": "内存",
    "disk": "磁盘",
    "nic": "网卡",
    "channel": "渠道",
    "os_name": "操作系统",
    "min_cuda_version": "最低 CUDA",
    "net_upload_mbps": "上行带宽",
    "net_download_mbps": "下行带宽",
    "cpu_cores": "CPU 核数",
    "physical_cpu_num": "物理 CPU 核数",
    "gpu_toolkit_version": "CUDA Toolkit",
    "vm_type": "容器类型",
    "memory_total_gb": "总内存",
    "ram_per_gpu_gb": "每卡内存",
    "disk_gb": "磁盘容量",
    "status": "机器状态",
    "is_online": "在线状态",
    "system": "系统类型",
    "payg_status": "按量状态",
    "payg_enable": "按量可用",
    "total_ram_mb": "总内存",
    "ram_mb": "每卡内存",
    "domain": "区域代码",
    "region_code": "区域代码",
    "region_name": "区域",
    "pcie_ver": "PCIe 版本",
    "motherboard": "主板",
    "driver": "驱动版本",
    "max_cuda": "最高 CUDA",
    "tflops": "FP32 算力",
    "is_proprietary": "专有资源",
    "resource_id": "资源 ID",
    "memory_bytes": "内存字节",
    "vram_gb": "显存",
    "instance_discount": "实例折扣",
    "original_price": "原价",
    "discounted_price": "折后价",
    "label_id": "规格 ID",
    "label_name": "规格名称",
    "created_at_alt": "创建时间",
    "gpu_count": "整机 GPU",
    "gpu_memory_mb": "单卡显存",
    "memory_mb": "总内存",
    "region_sign": "区域标识",
    "region_signs": "区域标识",
    "series": "系列",
    "chip_corp": "芯片厂商",
    "cpu_arch": "CPU 架构",
    "data_center": "数据中心",
    "on_line": "在线状态",
    "cpu_core_num": "CPU 核数",
    "dc_id": "数据中心 ID",
    "disk_expand_price_alt": "扩容存储价格",
}

# 原始响应、已解析价格方案和重复字段不再逐条展示。
_SKIP = {
    "raw",
    "description",
    "machine_sku_info",
    "price_plans",
    "skus",
    "items",
    "mark",
    "icon_url",
    "price_raw",
    "discount_price_raw",
    "price_millicent",
    "discount_price_millicent",
    "sku_price",
    "memory_bytes",
    "memory_mb",
    "gpu_memory_mb",
    "vram_gb",
}

_GB_KEYS = {
    "mem_per_gpu",
    "memory_gb",
    "memory_total_gb",
    "ram_per_gpu_gb",
    "disk_gb",
    "max_instance_disk_size",
    "max_data_disk_expand_size",
}
_MB_KEYS = {"total_ram_mb", "ram_mb"}
_CORE_KEYS = {
    "cpu_cores",
    "physical_cpu_num",
    "cpu_per_gpu",
    "cpu_core_num",
}
_CARD_KEYS = {
    "gpu_used",
    "gpu_order_num",
    "gpu_num",
    "gpu_count",
}
_INSTANCE_KEYS = {
    "binding_instance_num",
    "max_instance_num",
}
_MBPS_KEYS = {"net_upload_mbps", "net_download_mbps"}

_STATUS_MAPS = {
    "status": {1: "正常", 0: "异常"},
    "payg_status": {1: "可用", 0: "不可用"},
    "health_status": {1: "正常", 0: "异常"},
    "heart_status": {1: "正常", 0: "异常"},
    "on_line": {1: "在线", 2: "在线", 0: "离线"},
    "payg_enable": {1: "是", 0: "否"},
    "is_online": {1: "在线", 0: "离线"},
    "enable_container_pro": {1: "是", 0: "否"},
    "is_proprietary": {1: "是", 0: "否"},
}
_BOOL_LABELS = {
    "is_online": ("在线", "离线"),
    "payg_enable": ("是", "否"),
    "enable_container_pro": ("是", "否"),
    "is_proprietary": ("是", "否"),
}
_BASE_LABELS = (
    ("docker_version", "Docker 版本"),
    ("kernel_version", "内核版本"),
    ("machine_feature", "机器特性"),
    ("container_mem_cache_optimized", "缓存优化"),
)
_EXPAND_LABELS = (
    ("daily_price", "日"),
    ("weekly_price", "周"),
    ("monthly_price", "月"),
)


def _price(value) -> str:
    try:
        return f"¥{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _number(value) -> str:
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _format_value(key, value) -> str:
    if isinstance(value, bool):
        yes, no = _BOOL_LABELS.get(key, ("是", "否"))
        return yes if value else no
    if key in _STATUS_MAPS:
        return _STATUS_MAPS[key].get(value, f"{value}（未知代码）")
    if key == "is_online":
        yes, no = _BOOL_LABELS["is_online"]
        return yes if value else no
    if key in _GB_KEYS:
        return f"{_number(value)} GB"
    if key in _MB_KEYS:
        try:
            return f"{_number(float(value) / 1024)} GB"
        except (TypeError, ValueError):
            return str(value)
    if key in _CORE_KEYS:
        return f"{_number(value)} 核"
    if key in _CARD_KEYS:
        return f"{_number(value)} 张"
    if key in _INSTANCE_KEYS:
        return f"{_number(value)} 个"
    if key in _MBPS_KEYS:
        return f"{_number(value)} Mbps"
    if key == "price_per_month":
        return f"{_price(value)}/月"
    if key in ("original_price", "discounted_price"):
        return f"{_price(value)}/时"
    if key == "instance_discount":
        try:
            return f"{_number(float(value) * 100)}%"
        except (TypeError, ValueError):
            return str(value)
    if key == "tflops":
        return f"{_number(value)} TFLOPS"
    if key == "vm_type":
        labels = {"docker": "Docker", "vm": "虚拟机"}
        return labels.get(str(value).lower(), str(value))
    if key == "system":
        labels = {"docker": "Docker", "vm": "虚拟机"}
        return labels.get(str(value).lower(), str(value))
    if key in ("rent_deadline", "created_at", "update_at"):
        return format_cst(value)
    if key in ("machine_tags", "region_signs"):
        if isinstance(value, (list, tuple)):
            return "、".join(str(item) for item in value)
        return str(value)
    if isinstance(value, (list, tuple)):
        return "、".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def extra_fields(offer) -> list:
    """把平台 extra 转成人类可读的标签/值，桌面和 Web 共用。"""
    extra = offer.extra or {}
    skip = set(_SKIP)
    if extra.get("ram_per_gpu_gb") is not None:
        skip.add("ram_mb")
    if extra.get("memory_gb") is not None:
        skip.add("memory_mb")
    if extra.get("vm_type"):
        skip.add("system")
    if extra.get("label_name"):
        skip.add("label_id")
    if extra.get("created_at") is not None:
        skip.add("created_at_alt")
    if extra.get("disk_expand_price") is not None:
        skip.add("disk_expand_price_alt")

    fields = []
    for key, value in extra.items():
        if key in skip or value is None or value == "":
            continue
        lowered = str(key).lower()
        if any(
            word in lowered
            for word in (
                "token", "secret", "password",
                "cookie", "authorization",
            )
        ):
            continue
        if key == "machine_base_info" and isinstance(value, dict):
            for subkey, label in _BASE_LABELS:
                subvalue = value.get(subkey)
                if subvalue in (None, ""):
                    continue
                if subkey == "container_mem_cache_optimized":
                    subvalue = "是" if subvalue else "否"
                fields.append((label, str(subvalue)))
            continue
        if key == "disk_expand_price" and isinstance(value, dict):
            parts = []
            for subkey, label in _EXPAND_LABELS:
                subvalue = value.get(subkey)
                if subvalue in (None, ""):
                    continue
                parts.append(f"{label} {_price(subvalue)}")
            if parts:
                fields.append(("扩容存储价格", " / ".join(parts)))
            continue
        label = _LABELS.get(key, key)
        fields.append((label, _format_value(key, value)))
    return fields
