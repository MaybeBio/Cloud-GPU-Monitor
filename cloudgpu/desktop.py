from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from cloudgpu.config import ConfigError, load_config
from cloudgpu.dashboard import (
    DashboardService,
    format_free,
    format_price,
    snapshot_rows,
)
from cloudgpu.models import GpuOffer
from cloudgpu.timefmt import format_cst

_ALL = "全部"
_PREFS_NAME = "desktop.json"
_GEOMETRY_RE = re.compile(r"^\d{3,5}x\d{3,5}$")
_COLUMNS = (
    ("target", "Target", 130),
    ("platform", "平台", 80),
    ("gpu", "型号", 190),
    ("region", "地区", 90),
    ("free", "空闲", 60),
    ("hour", "按量/时", 75),
    ("day", "包日", 70),
    ("week", "包周", 70),
    ("month", "包月", 80),
    ("state", "状态", 55),
    ("vram", "显存", 55),
)
_PLAN_LABELS = {
    "hour": "按量/时",
    "day": "包日",
    "week": "包周",
    "month": "包月",
    "year": "包年",
}
_SORT_KEYS = {
    "target", "platform", "gpu", "region", "free",
    "hour", "day", "week", "month", "state", "vram",
}
_EXTRA_LABELS = {
    "machine_alias": "机器别名",
    "machine_name": "机器名",
    "description": "机器描述",
    "gpu_used": "已用 GPU",
    "gpu_order_num": "已订卡数",
    "binding_instance_num": "绑定实例数",
    "max_instance_num": "实例上限",
    "health_status": "健康状态",
    "heart_status": "心跳状态",
    "machine_source": "机器来源",
    "created_at": "上架时间",
    "update_at": "更新时间",
    "enable_container_pro": "容器 Pro",
    "machine_tags": "机器标签",
    "rent_deadline": "可租至",
    "disk_expand_price": "扩容价格",
    "max_instance_disk_size": "数据盘",
    "max_data_disk_expand_size": "可扩容空间",
    "disk_type": "磁盘类型",
    "driver_version": "驱动版本",
    "floating_point_hash_rate": "算力",
    "cpu_name": "CPU 型号",
    "cpu_per_gpu": "每卡 CPU 核",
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
    "physical_cpu_num": "物理 CPU 核",
}
_SKIP_EXTRA = {"raw", "machine_sku_info", "price_plans"}


@dataclass(frozen=True)
class DesktopRecord:
    """一行桌面表格数据，保留原始 offer 供详情和机器下钻使用。"""

    target: str
    offer: GpuOffer
    row: dict

    def status_text(self) -> str:
        status = self.row.get("target_status") or {}
        if status.get("stale"):
            return "过期"
        if status.get("error_count"):
            return "错误"
        return "正常"

    def cells(self) -> tuple:
        extra = self.offer.extra or {}
        return (
            self.target,
            self.offer.platform,
            self.offer.gpu_model,
            self.offer.region or "-",
            format_free(self.offer.free, self.offer.total),
            format_price(self.offer.price_per_hour),
            format_price(_plan_price(extra, "day")),
            format_price(_plan_price(extra, "week")),
            format_price(_plan_price(extra, "month")),
            self.status_text(),
            (
                f"{self.offer.gpu_memory_gb}G"
                if self.offer.gpu_memory_gb is not None
                else "-"
            ),
        )


def _plan_price(extra, unit):
    for plan in extra.get("price_plans") or ():
        if isinstance(plan, dict) and plan.get("unit") == unit:
            return plan.get("price")
    return None


def desktop_status(state) -> str:
    snapshot = state.snapshot
    if snapshot is None:
        return (
            f"尚未成功刷新  {state.last_error or ''}"
        ).strip()
    text = (
        f"检查时间 {format_cst(snapshot.checked_at)}  "
        f"target {snapshot.targets_ok}/"
        f"{snapshot.targets_total}  "
        f"错误 {len(snapshot.errors)}  "
        f"{'刷新中' if state.refreshing else ''}"
    ).strip()
    if state.stale:
        text += "  数据已过期"
    return text


def desktop_account_text(state) -> str:
    parts = []
    balance = state.autodl_balance
    if isinstance(balance, dict):
        assets = balance.get("assets")
        if isinstance(assets, (int, float)):
            text = f"余额 ¥{assets:.2f}"
        else:
            text = "余额未知"
        minimum = balance.get("min")
        if balance.get("low"):
            if isinstance(minimum, (int, float)):
                text += f"（低于阈值 {minimum:g}）"
            else:
                text += "（低于阈值）"
        parts.append(text)
    expiry = state.autodl_expiry or ()
    if expiry:
        deadlines = [
            row.deadline
            for row in expiry
            if getattr(row, "deadline", None)
        ]
        text = f"到期实例 {len(expiry)} 台"
        if deadlines:
            text += f"，最近 {format_cst(min(deadlines))}"
        parts.append(text)
    if state.autodl_error:
        parts.append(f"账户查询失败: {state.autodl_error}")
    return "  ".join(parts)


def desktop_error_lines(state) -> list:
    snapshot = state.snapshot
    lines = [
        f"{error.target} ({error.platform}): {error.error}"
        for error in (snapshot.errors if snapshot else ())
    ]
    if state.last_error:
        lines.append(f"刷新失败: {state.last_error}")
    return lines


def desktop_health_lines(state) -> list:
    snapshot = state.snapshot
    lines = []
    for status in (
        getattr(snapshot, "target_statuses", ()) or ()
        if snapshot else ()
    ):
        if not (status.stale or status.error_count):
            continue
        parts = [f"{status.target} ({status.platform})"]
        if status.stale:
            parts.append("数据已过期")
        if status.error_count:
            parts.append(f"错误 {status.error_count} 次")
        if status.last_success_at:
            parts.append(
                f"最后成功 {format_cst(status.last_success_at)}"
            )
        if status.last_error:
            parts.append(f"最近错误 {status.last_error}")
        lines.append("  ".join(parts))
    return lines


def desktop_health_rows(state) -> list:
    snapshot = state.snapshot
    rows = []
    for status in (
        getattr(snapshot, "target_statuses", ()) or ()
        if snapshot else ()
    ):
        if status.stale:
            text = "过期"
        elif status.error_count:
            text = "错误"
        elif status.ok:
            text = "正常"
        else:
            text = "未知"
        rows.append(
            (
                status.target,
                status.platform,
                text,
                format_cst(status.last_success_at),
                status.error_count,
                status.last_error or "-",
            )
        )
    return rows


def desktop_records(state) -> list:
    snapshot = state.snapshot
    if snapshot is None:
        return []
    rows = snapshot_rows(snapshot)
    return [
        DesktopRecord(item.target, item.offer, row)
        for item, row in zip(snapshot.items, rows)
    ]


def desktop_rows(state) -> list:
    return [record.cells() for record in desktop_records(state)]


def filter_desktop_records(
    records,
    *,
    platform=_ALL,
    model=_ALL,
    platforms=(),
    models=(),
    query="",
    max_price=None,
):
    text = (query or "").strip().lower()
    platform_set = {
        value for value in platforms
        if value and value != _ALL
    }
    model_set = {
        value for value in models
        if value and value != _ALL
    }
    result = []
    for record in records:
        offer = record.offer
        if platform_set:
            if offer.platform not in platform_set:
                continue
        elif platform and platform != _ALL:
            if offer.platform != platform:
                continue
        if model_set:
            if offer.gpu_model not in model_set:
                continue
        elif model and model != _ALL:
            if offer.gpu_model != model:
                continue
        if text:
            haystack = " ".join(
                str(value or "")
                for value in (
                    record.target,
                    offer.platform,
                    offer.gpu_model,
                    offer.display_name,
                    offer.description,
                    offer.region,
                )
            ).lower()
            if text not in haystack:
                continue
        if max_price is not None:
            price = offer.price_per_hour
            if price is None or price > max_price:
                continue
        result.append(record)
    return result


def _sort_value(record, key):
    offer = record.offer
    if key == "target":
        return record.target.lower()
    if key == "platform":
        return offer.platform.lower()
    if key == "gpu":
        return offer.gpu_model.lower()
    if key == "region":
        return (offer.region or "").lower()
    if key == "free":
        return offer.free
    if key == "hour":
        return offer.price_per_hour
    if key == "vram":
        return offer.gpu_memory_gb
    if key == "state":
        return record.status_text()
    return _plan_price(offer.extra or {}, key)


def sort_desktop_records(records, key, reverse=False) -> list:
    if key not in _SORT_KEYS:
        return list(records)
    present = []
    missing = []
    for record in records:
        value = _sort_value(record, key)
        if value is None:
            missing.append(record)
        else:
            present.append(record)
    present.sort(
        key=lambda record: _sort_value(record, key),
        reverse=reverse,
    )
    return present + missing


def _detail_value(key, value):
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (list, tuple)):
        if key == "machine_tags":
            return "、".join(str(item) for item in value)
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if key in ("rent_deadline", "deadline", "created_at", "update_at"):
        return format_cst(value)
    if key in ("memory_gb", "mem_per_gpu"):
        return f"{value}G"
    if key in (
        "max_instance_disk_size",
        "max_data_disk_expand_size",
    ):
        return f"{value}G"
    if key == "gpu_num":
        return f"{value} 张"
    if key.startswith("price"):
        return format_price(value)
    return str(value)


def desktop_detail_lines(item=None, row=None, *, offer=None, target=None):
    if offer is None:
        offer = item.offer
    if target is None:
        target = item.target
    extra = offer.extra or {}
    status = (row or {}).get("target_status") or {}
    lines = [
        f"{offer.gpu_model}  {format_free(offer.free, offer.total)}",
        "",
        "── 基本信息 ──",
        f"Target: {target}",
        f"平台: {offer.platform}",
        f"类型: {offer.service_kind or '-'}",
        f"型号: {offer.gpu_model}",
        f"显示名称: {offer.display_name or '-'}",
        f"描述: {offer.description or '-'}",
        f"地区: {offer.region or '-'}",
        f"显存: {_detail_value('gpu_memory_gb', offer.gpu_memory_gb) if offer.gpu_memory_gb is not None else '-'}",
        f"空闲/总量: {format_free(offer.free, offer.total)}",
        f"机器 ID: {offer.machine_id or '-'}",
        f"计费方式: {offer.charge_type or '-'}",
        f"按量/时: {format_price(offer.price_per_hour)}",
        f"检查时间: {format_cst(offer.checked_at)}",
        "",
        "── 价格方案 ──",
    ]
    plans = [
        plan for plan in (extra.get("price_plans") or ())
        if isinstance(plan, dict)
    ]
    if plans:
        for plan in plans:
            unit = _PLAN_LABELS.get(
                plan.get("unit"), plan.get("unit", "")
            )
            text = (
                f"{unit}: {format_price(plan.get('price'))}"
            )
            original = plan.get("original")
            member = plan.get("member")
            if (
                original is not None
                and original != plan.get("price")
            ):
                text += f"  原价 {format_price(original)}"
            if member is not None and member != plan.get("price"):
                text += f"  会员 {format_price(member)}"
            lines.append(text)
    else:
        lines.append("暂无价格方案")

    lines.extend(["", "── 机器规格与平台字段 ──"])
    found = False
    for key, value in extra.items():
        if key in _SKIP_EXTRA or value is None or value == "":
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
        label = _EXTRA_LABELS.get(key, key)
        lines.append(f"{label}: {_detail_value(key, value)}")
        found = True
    if not found:
        lines.append("暂无更多机器字段")

    lines.extend(
        [
            "",
            "── 监控状态 ──",
            f"最后成功: {format_cst(status.get('last_success_at'))}",
            f"错误次数: {status.get('error_count', 0)}",
            f"数据过期: {'是' if status.get('stale') else '否'}",
        ]
    )
    if status.get("last_error"):
        lines.append(f"最近错误: {status['last_error']}")
    if offer.url:
        lines.extend(["", f"链接: {offer.url}"])
    if offer.platform == "autodl" and offer.service_kind == "region":
        lines.append(
            "提示: 地区汇总行没有单机链接，请用“查询机器明细”选择具体机器"
        )
    return lines


def desktop_machine_rows(offers) -> list:
    rows = []
    for offer in offers:
        extra = offer.extra or {}
        display = (
            extra.get("machine_alias")
            or offer.machine_id
            or "-"
        )
        rows.append(
            (
                display,
                format_free(offer.free, offer.total),
                format_price(offer.price_per_hour),
                format_price(_plan_price(extra, "day")),
                format_price(_plan_price(extra, "week")),
                format_price(_plan_price(extra, "month")),
                (
                    f"{offer.gpu_memory_gb}G"
                    if offer.gpu_memory_gb is not None
                    else "-"
                ),
            )
        )
    return rows


def machine_query_for(record) -> Optional[tuple]:
    offer = record.offer
    if offer.platform != "autodl":
        return None
    if offer.service_kind != "region":
        return None
    if not offer.region or not offer.gpu_model:
        return None
    return offer.region, offer.gpu_model


def desktop_prefs_path() -> Path:
    return Path.home() / ".cloudgpu" / _PREFS_NAME


def load_desktop_prefs(path=None) -> dict:
    target = Path(path) if path else desktop_prefs_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    result = {}
    geometry = data.get("geometry")
    if isinstance(geometry, str) and _GEOMETRY_RE.match(geometry):
        result["geometry"] = geometry
    columns = data.get("columns")
    if isinstance(columns, dict):
        widths = {}
        for key, value in columns.items():
            if (
                isinstance(key, str)
                and isinstance(value, int)
                and 20 <= value <= 2000
            ):
                widths[key] = value
        if widths:
            result["columns"] = widths
    return result


def save_desktop_prefs(prefs, path=None) -> None:
    target = Path(path) if path else desktop_prefs_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(prefs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="cloudgpu-desktop",
        description="cloudgpu 桌面监控",
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except ImportError:
        print(
            "错误: 缺少 tkinter，请安装 python3-tk 或使用"
            "官方 Python",
            file=sys.stderr,
        )
        return 2

    path = _config_path(args.config)
    if not path.exists():
        path = _pick_config()
        if path is None:
            return 2

    try:
        config = load_config(path)
    except ConfigError as exc:
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("配置错误", str(exc))
            root.destroy()
        except Exception:
            print(f"错误: {exc}", file=sys.stderr)
        return 2

    try:
        root = tk.Tk()
    except Exception as exc:
        print(f"错误: 无法打开桌面窗口: {exc}", file=sys.stderr)
        return 2

    service = DashboardService(config)
    app = DesktopApp(root, service, str(path), tk, ttk)
    try:
        root.mainloop()
    finally:
        service.stop()
    return 0


class _MultiSelect:
    """按钮 + 弹出复选列表，模拟 Web 端的多选下拉。"""

    def __init__(
        self, parent, title, tk, ttk, on_change, width=18
    ) -> None:
        self.parent = parent
        self.title = title
        self.tk = tk
        self.ttk = ttk
        self.on_change = on_change
        self.values = []
        self.selected = set()
        self.text = tk.StringVar(value=title)
        self.button = tk.Button(
            parent,
            textvariable=self.text,
            command=self.open,
            width=width,
            anchor="w",
            bg="#ffffff",
            fg="#172033",
            activebackground="#eef4ff",
            relief="flat",
            bd=0,
            padx=8,
            pady=5,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground="#dbe2ea",
        )

    def set_options(self, values) -> None:
        self.values = list(values)
        allowed = set(self.values)
        self.selected &= allowed
        self._update_text()

    def get(self):
        return tuple(sorted(self.selected))

    def _update_text(self) -> None:
        if self.selected:
            self.text.set(
                f"{self.title} {len(self.selected)} 项"
            )
        else:
            self.text.set(f"全部{self.title}")

    def open(self) -> None:
        tk = self.tk
        top = tk.Toplevel(self.parent)
        top.title(f"选择{self.title}")
        top.configure(bg="#ffffff")
        top.transient(self.parent.winfo_toplevel())
        top.geometry("340x460")
        top.minsize(280, 320)

        header = tk.Frame(top, bg="#ffffff", padx=12, pady=10)
        header.pack(fill="x")
        tk.Label(
            header,
            text=f"选择{self.title}（可多选）",
            bg="#ffffff",
            fg="#172033",
            anchor="w",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        body = tk.Frame(top, bg="#ffffff", padx=12)
        body.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            body, bg="#ffffff", highlightthickness=0
        )
        scroll = self.ttk.Scrollbar(
            body, orient="vertical", command=canvas.yview
        )
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        inner = tk.Frame(canvas, bg="#ffffff")
        window = canvas.create_window(
            (0, 0), window=inner, anchor="nw"
        )

        def resize(event):
            canvas.itemconfigure(window, width=event.width)

        canvas.bind("<Configure>", resize)
        inner.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            ),
        )

        variables = {}
        if not self.values:
            tk.Label(
                inner,
                text="暂无可选项",
                bg="#ffffff",
                fg="#64748b",
                anchor="w",
            ).pack(fill="x", pady=8)
        for value in self.values:
            var = tk.BooleanVar(value=value in self.selected)
            variables[value] = var
            check = tk.Checkbutton(
                inner,
                text=value,
                variable=var,
                anchor="w",
                bg="#ffffff",
                fg="#172033",
                activebackground="#ffffff",
                activeforeground="#172033",
                selectcolor="#e8f0fe",
                relief="flat",
                bd=0,
                padx=4,
                pady=2,
                font=("Segoe UI", 9),
            )
            check.pack(fill="x")

        footer = tk.Frame(top, bg="#ffffff", padx=12, pady=10)
        footer.pack(fill="x")
        tk.Button(
            footer,
            text="全选",
            command=lambda: [v.set(True) for v in variables.values()],
            relief="flat",
            bg="#eef2f7",
            fg="#172033",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            footer,
            text="清空",
            command=lambda: [v.set(False) for v in variables.values()],
            relief="flat",
            bg="#eef2f7",
            fg="#172033",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(6, 0))

        def cancel():
            top.destroy()

        def confirm():
            self.selected = {
                value for value, variable in variables.items()
                if variable.get()
            }
            self._update_text()
            top.destroy()
            self.on_change()

        tk.Button(
            footer,
            text="取消",
            command=cancel,
            relief="flat",
            bg="#ffffff",
            fg="#64748b",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right")
        tk.Button(
            footer,
            text="确定",
            command=confirm,
            relief="flat",
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(0, 6))

        top.bind("<Escape>", lambda event: cancel())
        top.grab_set()
        top.focus_set()


class DesktopApp:
    BG = "#f3f5f9"
    PANEL = "#ffffff"
    LINE = "#dbe2ea"
    TEXT = "#172033"
    MUTED = "#64748b"
    ACCENT = "#2563eb"
    ACCENT_SOFT = "#e8f0fe"
    RED = "#dc2626"
    AMBER = "#b45309"

    def __init__(self, root, service, config_path, tk, ttk) -> None:
        self.root = root
        self.service = service
        self.config_path = config_path
        self.tk = tk
        self.ttk = ttk
        self.after_id = None
        self.refresh_thread = None
        self.machine_thread = None
        self.machine_results = queue.Queue()
        self.closed = False
        self._state = None
        self._records = []
        self.sort_key = None
        self.sort_reverse = False
        self.drawer_open = False
        self._last_record_key = None
        self.prefs = load_desktop_prefs()
        self.font = (
            "Segoe UI" if sys.platform == "win32" else "Helvetica"
        )

        root.title("cloudgpu 空闲监控")
        root.geometry(self.prefs.get("geometry", "1280x800"))
        root.minsize(980, 680)
        root.configure(bg=self.BG)
        root.option_add("*Font", (self.font, 9))
        self._setup_style()

        self._build_header()
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(
            fill="both", expand=True, padx=12, pady=(0, 10)
        )
        self.inventory = tk.Frame(self.notebook, bg=self.BG)
        self.health_page = tk.Frame(self.notebook, bg=self.BG)
        self.notebook.add(self.inventory, text="库存监控")
        self.notebook.add(self.health_page, text="健康状态")
        self._build_inventory()
        self._build_health_page()
        self._build_drawer()

        self._update_actions()
        self.service.start()
        self._poll()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _setup_style(self) -> None:
        style = self.ttk.Style()
        themes = style.theme_names()
        if sys.platform == "win32" and "vista" in themes:
            style.theme_use("vista")
        elif "clam" in themes:
            style.theme_use("clam")
        style.configure(
            "Treeview",
            rowheight=28,
            font=(self.font, 9),
            background=self.PANEL,
            fieldbackground=self.PANEL,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            font=(self.font, 9, "bold"),
            background="#eef2f7",
            foreground=self.TEXT,
            relief="flat",
            padding=(6, 6),
        )
        style.map(
            "Treeview",
            background=[("selected", "#dbeafe")],
            foreground=[("selected", self.TEXT)],
        )
        style.configure(
            "TNotebook",
            background=self.BG,
            borderwidth=0,
            tabmargins=(0, 0, 0, 0),
        )
        style.configure(
            "TNotebook.Tab",
            padding=(18, 8),
            font=(self.font, 9),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.PANEL)],
            foreground=[("selected", self.ACCENT)],
        )

    def _button(
        self, parent, text, command, *, accent=False, width=None
    ):
        if accent:
            bg = self.ACCENT
            fg = "#ffffff"
            active_bg = "#1d4ed8"
            active_fg = "#ffffff"
            border = self.ACCENT
        else:
            bg = self.PANEL
            fg = self.TEXT
            active_bg = self.ACCENT_SOFT
            active_fg = self.TEXT
            border = self.LINE
        return self.tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=active_fg,
            relief="flat",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=border,
            font=(self.font, 9),
        )

    def _build_header(self) -> None:
        header = self.tk.Frame(
            self.root, bg=self.PANEL, padx=16, pady=10
        )
        header.pack(fill="x")
        left = self.tk.Frame(header, bg=self.PANEL)
        left.pack(side="left", fill="x", expand=True)
        self.tk.Label(
            left,
            text="cloudgpu 空闲监控",
            bg=self.PANEL,
            fg=self.TEXT,
            font=(self.font, 15, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.tk.Label(
            left,
            text=self.config_path,
            bg=self.PANEL,
            fg=self.MUTED,
            font=(self.font, 8),
            anchor="w",
        ).pack(fill="x")
        self.status = self.tk.StringVar(value="等待第一次刷新…")
        self.tk.Label(
            left,
            textvariable=self.status,
            bg=self.PANEL,
            fg=self.MUTED,
            anchor="w",
        ).pack(fill="x", pady=(4, 0))
        self.account = self.tk.StringVar()
        self.account_label = self.tk.Label(
            left,
            textvariable=self.account,
            bg=self.PANEL,
            fg=self.MUTED,
            anchor="w",
        )
        self.account_label.pack(fill="x")

        actions = self.tk.Frame(header, bg=self.PANEL)
        actions.pack(side="right", anchor="n")
        self._button(
            actions, "立即刷新", self.refresh, accent=True
        ).pack(side="left", padx=(0, 6))
        self.machine_button = self._button(
            actions, "查询机器明细", self._open_machines
        )
        self.machine_button.pack(side="left", padx=(0, 6))
        self.open_button = self._button(
            actions, "打开链接", self._open_link
        )
        self.open_button.pack(side="left", padx=(0, 6))
        self.copy_button = self._button(
            actions, "复制链接", self._copy_link
        )
        self.copy_button.pack(side="left")

    def _build_inventory(self) -> None:
        filters = self.tk.Frame(
            self.inventory,
            bg=self.PANEL,
            padx=12,
            pady=10,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        filters.pack(fill="x", padx=8, pady=(8, 6))
        self.tk.Label(
            filters, text="平台", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.platform_select = _MultiSelect(
            filters, "平台", self.tk, self.ttk, self._render,
            width=14,
        )
        self.platform_select.button.pack(
            side="left", padx=(6, 12)
        )
        self.tk.Label(
            filters, text="型号", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.model_select = _MultiSelect(
            filters, "型号", self.tk, self.ttk, self._render,
            width=20,
        )
        self.model_select.button.pack(
            side="left", padx=(6, 12)
        )
        self.tk.Label(
            filters, text="搜索", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.search_var = self.tk.StringVar()
        search = self.tk.Entry(
            filters,
            textvariable=self.search_var,
            width=18,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            highlightcolor=self.ACCENT,
        )
        search.pack(side="left", padx=(6, 12))
        search.bind("<KeyRelease>", lambda event: self._render())
        self.tk.Label(
            filters, text="最高时价", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.max_price_var = self.tk.StringVar()
        price = self.tk.Entry(
            filters,
            textvariable=self.max_price_var,
            width=8,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            highlightcolor=self.ACCENT,
        )
        price.pack(side="left", padx=(6, 12))
        price.bind("<KeyRelease>", lambda event: self._render())
        self._button(
            filters, "清除筛选", self._clear_filters
        ).pack(side="left")

        card = self.tk.Frame(
            self.inventory,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        card.pack(
            fill="both", expand=True, padx=8, pady=(0, 8)
        )
        self.card = card
        self.tree = self.ttk.Treeview(
            card,
            columns=tuple(key for key, _, _ in _COLUMNS),
            show="headings",
            selectmode="browse",
        )
        widths = self.prefs.get("columns", {})
        for key, label, width in _COLUMNS:
            self.tree.heading(
                key,
                text=label,
                command=lambda key=key: self._sort_by(key),
            )
            self.tree.column(
                key,
                width=widths.get(key, width),
                anchor="w",
            )
        self.tree.tag_configure(
            "odd", background="#fbfcfe"
        )
        self.tree.tag_configure(
            "even", background=self.PANEL
        )
        self.tree.tag_configure(
            "error", foreground=self.RED
        )
        self.tree.tag_configure(
            "stale", foreground=self.AMBER
        )
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll = self.ttk.Scrollbar(
            card, orient="vertical", command=self.tree.yview
        )
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll = self.ttk.Scrollbar(
            card, orient="horizontal", command=self.tree.xview
        )
        xscroll.grid(row=1, column=0, sticky="ew")
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)
        self.tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set,
        )
        self.tree.bind(
            "<<TreeviewSelect>>", self._show_detail
        )
        self.tree.bind(
            "<Button-1>",
            lambda event: self.root.after_idle(
                self._show_detail
            ),
        )
        self.tree.bind(
            "<Double-1>", lambda event: self._activate_record()
        )

    def _build_health_page(self) -> None:
        summary = self.tk.Frame(
            self.health_page,
            bg=self.PANEL,
            padx=14,
            pady=12,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        summary.pack(fill="x", padx=8, pady=(8, 6))
        self.health_summary = self.tk.StringVar(
            value="等待第一次刷新"
        )
        self.tk.Label(
            summary,
            textvariable=self.health_summary,
            bg=self.PANEL,
            fg=self.TEXT,
            anchor="w",
            font=(self.font, 10, "bold"),
        ).pack(fill="x")
        self.health_hint = self.tk.StringVar(value="")
        self.tk.Label(
            summary,
            textvariable=self.health_hint,
            bg=self.PANEL,
            fg=self.MUTED,
            anchor="w",
        ).pack(fill="x")

        card = self.tk.Frame(
            self.health_page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        card.pack(
            fill="both", expand=True, padx=8, pady=(0, 6)
        )
        columns = (
            ("target", "Target", 170),
            ("platform", "平台", 90),
            ("state", "状态", 70),
            ("last_success", "最后成功", 190),
            ("errors", "错误次数", 80),
            ("last_error", "最近错误", 460),
        )
        self.health_tree = self.ttk.Treeview(
            card,
            columns=tuple(key for key, _, _ in columns),
            show="headings",
        )
        for key, label, width in columns:
            self.health_tree.heading(key, text=label)
            self.health_tree.column(
                key, width=width, anchor="w"
            )
        self.health_tree.tag_configure(
            "error", foreground=self.RED
        )
        self.health_tree.tag_configure(
            "stale", foreground=self.AMBER
        )
        self.health_tree.grid(row=0, column=0, sticky="nsew")
        yscroll = self.ttk.Scrollbar(
            card,
            orient="vertical",
            command=self.health_tree.yview,
        )
        yscroll.grid(row=0, column=1, sticky="ns")
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)
        self.health_tree.configure(yscrollcommand=yscroll.set)

        self.tk.Label(
            self.health_page,
            text="错误详情",
            bg=self.BG,
            fg=self.MUTED,
            anchor="w",
        ).pack(fill="x", padx=10)
        self.errors = self.tk.Text(
            self.health_page,
            height=7,
            wrap="word",
            state="disabled",
            bg=self.PANEL,
            fg=self.TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            padx=10,
            pady=8,
        )
        self.errors.pack(
            fill="x", padx=8, pady=(2, 8)
        )

    def _build_drawer(self) -> None:
        self.drawer = self.tk.Frame(
            self.card,
            bg=self.PANEL,
            width=500,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        head = self.tk.Frame(
            self.drawer, bg=self.PANEL, padx=14, pady=10
        )
        head.pack(fill="x")
        self.drawer_title = self.tk.StringVar(
            value="机器详情"
        )
        self.tk.Label(
            head,
            textvariable=self.drawer_title,
            bg=self.PANEL,
            fg=self.TEXT,
            font=(self.font, 12, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self.tk.Button(
            head,
            text="关闭",
            command=self._hide_drawer,
            bg=self.PANEL,
            fg=self.MUTED,
            activebackground=self.PANEL,
            relief="flat",
            bd=0,
            cursor="hand2",
        ).pack(side="right")

        footer = self.tk.Frame(
            self.drawer, bg=self.PANEL, padx=10, pady=10
        )
        footer.pack(side="bottom", fill="x")
        self._button(
            footer, "打开链接", self._open_link
        ).pack(side="left")
        self._button(
            footer, "复制链接", self._copy_link
        ).pack(side="left", padx=(6, 0))

        body = self.tk.Frame(self.drawer, bg=self.PANEL)
        body.pack(fill="both", expand=True, padx=10)
        self.detail = self.tk.Text(
            body,
            wrap="word",
            state="disabled",
            bg=self.PANEL,
            fg=self.TEXT,
            relief="flat",
            bd=0,
            padx=4,
            pady=4,
            cursor="arrow",
            font=(self.font, 10),
            spacing1=1,
            spacing3=2,
        )
        scroll = self.ttk.Scrollbar(
            body, orient="vertical", command=self.detail.yview
        )
        self.detail.configure(yscrollcommand=scroll.set)
        self.detail.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.detail.tag_configure(
            "title", font=(self.font, 14, "bold"),
            foreground=self.TEXT, spacing3=4,
        )
        self.detail.tag_configure(
            "section", font=(self.font, 9, "bold"),
            foreground=self.ACCENT, spacing1=8, spacing3=3,
        )
        self.detail.tag_configure(
            "label", foreground=self.MUTED
        )
        self.detail.tag_configure(
            "link", foreground=self.ACCENT, underline=True
        )
        self.detail.tag_bind(
            "link", "<Button-1>", lambda event: self._open_link()
        )


    def refresh(self) -> None:
        if (
            self.refresh_thread is not None
            and self.refresh_thread.is_alive()
        ):
            return
        self.refresh_thread = threading.Thread(
            target=self.service.refresh, daemon=True
        )
        self.refresh_thread.start()

    def _poll(self) -> None:
        if self.closed:
            return
        while True:
            try:
                result = self.machine_results.get_nowait()
            except queue.Empty:
                break
            self._machines_done(*result)
        self._render(self.service.state())
        self.after_id = self.root.after(1000, self._poll)

    def _max_price(self):
        text = self.max_price_var.get().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if value >= 0 else None

    def _sync_filter_values(self, records) -> None:
        platforms = sorted(
            {record.offer.platform for record in records}
        )
        models = sorted(
            {
                record.offer.gpu_model
                for record in records
                if record.offer.gpu_model
            }
        )
        self.platform_select.set_options(platforms)
        self.model_select.set_options(models)

    def _sort_by(self, key) -> None:
        if self.sort_key == key:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_key = key
            self.sort_reverse = False
        self._update_headings()
        self._render()

    def _update_headings(self) -> None:
        for key, label, _ in _COLUMNS:
            text = label
            if key == self.sort_key:
                text += " ▼" if self.sort_reverse else " ▲"
            self.tree.heading(key, text=text)

    def _clear_filters(self) -> None:
        self.platform_select.selected.clear()
        self.platform_select._update_text()
        self.model_select.selected.clear()
        self.model_select._update_text()
        self.search_var.set("")
        self.max_price_var.set("")
        self._render()

    def _selected_record(self):
        selection = self.tree.selection()
        if not selection:
            return None
        try:
            index = int(selection[0])
        except ValueError:
            return None
        if 0 <= index < len(self._records):
            return self._records[index]
        return None

    def _record_key(self, record):
        offer = record.offer
        return (
            record.target,
            offer.platform,
            offer.gpu_model,
            offer.region,
            offer.machine_id,
            offer.service_kind,
        )

    def _render(self, state=None) -> None:
        if self.closed:
            return
        if state is None:
            state = self._state
        if state is None:
            return
        self._state = state
        records = desktop_records(state)
        self._sync_filter_values(records)

        selected = self.tree.selection()
        selected_key = None
        if selected:
            try:
                index = int(selected[0])
            except ValueError:
                index = -1
            if 0 <= index < len(self._records):
                selected_key = self._record_key(
                    self._records[index]
                )

        filtered = filter_desktop_records(
            records,
            platforms=self.platform_select.get(),
            models=self.model_select.get(),
            query=self.search_var.get(),
            max_price=self._max_price(),
        )
        if self.sort_key:
            filtered = sort_desktop_records(
                filtered,
                self.sort_key,
                reverse=self.sort_reverse,
            )
        self._records = filtered

        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, record in enumerate(filtered):
            status = record.row.get("target_status") or {}
            tags = ["odd" if index % 2 else "even"]
            if status.get("stale"):
                tags.append("stale")
            elif status.get("error_count"):
                tags.append("error")
            self.tree.insert(
                "",
                "end",
                values=record.cells(),
                iid=str(index),
                tags=tuple(tags),
            )
        if selected_key is not None:
            for index, record in enumerate(filtered):
                if self._record_key(record) == selected_key:
                    self.tree.selection_set(str(index))
                    self.tree.focus(str(index))
                    self.tree.see(str(index))
                    break

        self.status.set(desktop_status(state))
        account = desktop_account_text(state)
        self.account.set(account)
        balance = state.autodl_balance
        low = isinstance(balance, dict) and balance.get("low")
        self.account_label.configure(
            fg=self.RED if low else self.MUTED
        )
        self._render_health(state)
        self._show_detail()

    def _render_health(self, state) -> None:
        rows = desktop_health_rows(state)
        for item in self.health_tree.get_children():
            self.health_tree.delete(item)
        abnormal = 0
        for index, row in enumerate(rows):
            tag = ()
            if row[2] == "过期":
                tag = ("stale",)
                abnormal += 1
            elif row[2] == "错误":
                tag = ("error",)
                abnormal += 1
            elif row[2] == "未知":
                abnormal += 1
            self.health_tree.insert(
                "",
                "end",
                values=row,
                iid=str(index),
                tags=tag,
            )
        snapshot = state.snapshot
        if snapshot is None:
            self.health_summary.set("尚未成功刷新")
        else:
            self.health_summary.set(
                f"target {snapshot.targets_ok}/"
                f"{snapshot.targets_total} 正常"
                f" · {abnormal} 个异常"
                f" · {len(snapshot.errors)} 条查询错误"
            )
        self.health_hint.set(
            f"检查时间 {format_cst(getattr(snapshot, 'checked_at', None))}"
            if snapshot is not None else (state.last_error or "")
        )
        self.notebook.tab(
            self.health_page,
            text=(
                f"健康状态 ({abnormal})"
                if abnormal else "健康状态"
            ),
        )

        lines = desktop_health_lines(state)
        lines.extend(desktop_error_lines(state))
        self.errors.configure(state="normal")
        self.errors.delete("1.0", "end")
        self.errors.insert(
            "1.0", "\n".join(lines) if lines else "全部正常"
        )
        self.errors.configure(state="disabled")

    def _show_detail(self, event=None) -> None:
        record = self._selected_record()
        if record is None:
            self._hide_drawer()
            return
        key = self._record_key(record)
        lines = desktop_detail_lines(
            offer=record.offer,
            target=record.target,
            row=record.row,
        )
        self.drawer_title.set("机器详情")
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        for index, line in enumerate(lines):
            if index == 0:
                self.detail.insert("end", line + "\n", "title")
                continue
            if line.startswith("──"):
                self.detail.insert(
                    "end", line + "\n", "section"
                )
                continue
            if line.startswith("链接: "):
                self.detail.insert("end", "链接: ")
                prefix_end = self.detail.index("end-1c")
                self.detail.insert("end", line[4:] + "\n", "link")
                self.detail.tag_add(
                    "link", prefix_end, "end-1c"
                )
                continue
            if ": " in line:
                label, _, value = line.partition(": ")
                self.detail.insert("end", label + ": ", "label")
                self.detail.insert("end", value + "\n")
            else:
                self.detail.insert("end", line + "\n")
        self.detail.configure(state="disabled")
        if key != self._last_record_key:
            self._last_record_key = key
            self._show_drawer()
        self._update_actions(record)

    def _show_drawer(self) -> None:
        self.drawer.place(
            relx=1.0, rely=0.0, anchor="ne",
            relheight=1.0, width=500,
        )
        self.drawer.lift()
        self.drawer_open = True

    def _hide_drawer(self) -> None:
        self.drawer.place_forget()
        self.drawer_open = False

    def _update_actions(self, record=None) -> None:
        if record is None:
            record = self._selected_record()
        has_link = bool(
            record is not None and record.offer.url
        )
        state = "normal" if has_link else "disabled"
        self.open_button.configure(state=state)
        self.copy_button.configure(state=state)
        machine = (
            "normal"
            if record is not None
            and machine_query_for(record) is not None
            else "disabled"
        )
        self.machine_button.configure(state=machine)

    def _activate_record(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        if machine_query_for(record) is not None:
            self._open_machines()
        else:
            self._open_link()

    def _open_link(self) -> None:
        record = self._selected_record()
        if record is None or not record.offer.url:
            return
        if machine_query_for(record) is not None:
            self._open_machines()
            return
        try:
            webbrowser.open(record.offer.url)
        except Exception:
            pass

    def _copy_link(self) -> None:
        record = self._selected_record()
        if record is None or not record.offer.url:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(record.offer.url)

    def _open_machines(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        query = machine_query_for(record)
        if query is None:
            return
        if (
            self.machine_thread is not None
            and self.machine_thread.is_alive()
        ):
            return
        region, gpu_model = query
        self.machine_button.configure(
            state="disabled", text="查询中…"
        )

        def worker():
            rows = None
            error = None
            try:
                rows = self.service.autodl_machines(
                    region, gpu_model, min_idle=0
                )
            except Exception as exc:
                error = exc
            self.machine_results.put(
                (region, gpu_model, rows, error)
            )

        self.machine_thread = threading.Thread(
            target=worker, daemon=True
        )
        self.machine_thread.start()

    def _machines_done(
        self, region, gpu_model, offers, error
    ) -> None:
        if self.closed:
            return
        self.machine_button.configure(
            text="查询机器明细", state="normal"
        )
        self._update_actions()
        if error is not None:
            from tkinter import messagebox

            messagebox.showerror(
                "机器明细查询失败", str(error)
            )
            return
        if not offers:
            from tkinter import messagebox

            messagebox.showinfo(
                "机器明细",
                f"{region} {gpu_model} 当前没有可租机器",
            )
            return
        self._show_machine_dialog(region, gpu_model, offers)

    def _show_machine_dialog(self, region, gpu_model, offers):
        top = self.tk.Toplevel(self.root)
        top.title(f"AutoDL 机器明细 - {region} {gpu_model}")
        top.geometry("1040x480")
        top.configure(bg=self.BG)

        columns = (
            ("machine", "机器", 160),
            ("free", "空闲", 70),
            ("hour", "按量/时", 80),
            ("day", "包日", 80),
            ("week", "包周", 80),
            ("month", "包月", 90),
            ("vram", "显存", 60),
        )
        tree = self.ttk.Treeview(
            top,
            columns=tuple(key for key, _, _ in columns),
            show="headings",
            selectmode="browse",
        )
        for key, label, width in columns:
            tree.heading(key, text=label)
            tree.column(key, width=width, anchor="w")
        for index, row in enumerate(
            desktop_machine_rows(offers)
        ):
            tree.insert(
                "", "end", values=row, iid=str(index)
            )
        tree.pack(fill="both", expand=True, padx=10, pady=10)

        bottom = self.tk.Frame(top, bg=self.BG, padx=10, pady=(0, 10))
        bottom.pack(fill="x")
        self.tk.Label(
            bottom,
            text="双击机器打开具体租用页",
            bg=self.BG,
            fg=self.MUTED,
            anchor="w",
        ).pack(side="left")

        def selected_offer():
            selection = tree.selection()
            if not selection:
                return None
            try:
                return offers[int(selection[0])]
            except (ValueError, IndexError):
                return None

        def open_selected(event=None):
            offer = selected_offer()
            if offer is not None and offer.url:
                webbrowser.open(offer.url)

        def copy_selected():
            offer = selected_offer()
            if offer is None or not offer.url:
                return
            top.clipboard_clear()
            top.clipboard_append(offer.url)

        tree.bind("<Double-1>", open_selected)
        self._button(
            bottom, "复制链接", copy_selected
        ).pack(side="right", padx=(6, 0))
        self._button(
            bottom, "打开租用页", open_selected, accent=True
        ).pack(side="right")

    def close(self) -> None:
        self.closed = True
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
        try:
            match = re.match(
                r"^(\d+x\d+)", self.root.geometry()
            )
            geometry = match.group(1) if match else None
            widths = {
                key: int(self.tree.column(key, "width"))
                for key, _, _ in _COLUMNS
            }
            save_desktop_prefs(
                {"geometry": geometry, "columns": widths}
            )
        except Exception:
            pass
        self.service.stop()
        self.root.destroy()


def _config_path(value):
    if value:
        return Path(value).expanduser()
    return Path.home() / ".cloudgpu" / "config.json"


def _pick_config():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
    except Exception:
        return None
    try:
        selected = filedialog.askopenfilename(
            title="选择 cloudgpu 配置文件",
            filetypes=[
                ("JSON", "*.json"),
                ("All files", "*.*"),
            ],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


if __name__ == "__main__":
    raise SystemExit(main())
