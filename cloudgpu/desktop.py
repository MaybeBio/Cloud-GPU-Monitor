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
from cloudgpu.fields import extra_fields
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
    ("family", "归一化", 150),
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
_KIND_LABELS = {
    "machine": "单机",
    "region": "地区汇总",
    "cloud": "云实例",
    "container": "容器",
    "bms": "裸金属",
}
_CHARGE_LABELS = {
    "payg": "按量",
    "monthly": "包月",
    "daily": "包日",
    "weekly": "包周",
}
_PLAN_ORDER = {
    "hour": 0, "day": 1, "week": 2, "month": 3, "year": 4,
}
_SORT_KEYS = {
    "target", "platform", "gpu", "family", "region", "free",
    "hour", "day", "week", "month", "state", "vram",
}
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
            model_family(self.offer),
            self.offer.region or "-",
            format_free(self.offer.free, self.offer.total),
            format_price(self.offer.price_per_hour),
            format_price(_plan_price(extra, "day")),
            format_price(_plan_price(extra, "week")),
            format_price(_plan_price(extra, "month")),
            self.status_text(),
            (
                f"{self.offer.gpu_memory_gb} GB"
                if self.offer.gpu_memory_gb is not None
                else "-"
            ),
        )


_FAMILY_PATTERNS = (
    (re.compile(r"4090\s*D|4090D", re.I), "RTX 4090D"),
    (re.compile(r"4090", re.I), "RTX 4090"),
    (re.compile(r"5090\s*D|5090D", re.I), "RTX 5090D"),
    (re.compile(r"5090", re.I), "RTX 5090"),
    (re.compile(r"3090\s*TI|3090TI", re.I), "RTX 3090Ti"),
    (re.compile(r"3090", re.I), "RTX 3090"),
    (re.compile(r"4080\s*S|4080S|4080\s*SUPER", re.I), "RTX 4080S"),
    (re.compile(r"A6000", re.I), "RTX A6000"),
    (re.compile(r"A5000", re.I), "RTX A5000"),
    (re.compile(r"A4000", re.I), "RTX A4000"),
    (re.compile(r"A100", re.I), "A100"),
    (re.compile(r"A800", re.I), "A800"),
    (re.compile(r"A40", re.I), "A40"),
)


def model_family(offer) -> str:
    raw = (
        f"{offer.gpu_model or ''} {offer.display_name or ''}"
    ).upper()
    model = None
    for pattern, name in _FAMILY_PATTERNS:
        if pattern.search(raw):
            model = name
            break
    if model is None:
        return (offer.gpu_model or "未知").strip()
    if offer.gpu_memory_gb is None:
        return model
    return f"{model} {offer.gpu_memory_gb}G"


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
    families=(),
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
    family_set = {
        value for value in families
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
            if model not in (
                offer.gpu_model, model_family(offer)
            ):
                continue
        if family_set:
            if model_family(offer) not in family_set:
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
    if key == "family":
        return model_family(offer).lower()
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
        f"类型: {_KIND_LABELS.get(offer.service_kind, offer.service_kind or '-')}",
        f"型号: {offer.gpu_model}",
    ]
    if (
        offer.display_name
        and offer.display_name != offer.gpu_model
    ):
        lines.append(f"显示名称: {offer.display_name}")
    description = offer.description
    raw_description = extra.get("description")
    if (
        raw_description
        and raw_description != description
        and raw_description not in (
            offer.machine_id,
            extra.get("cpu_name"),
            extra.get("machine_alias"),
        )
    ):
        description = raw_description
    if (
        description
        and description not in (
            offer.machine_id,
            extra.get("cpu_name"),
            extra.get("machine_alias"),
        )
    ):
        lines.append(f"描述: {description}")
    lines.extend(
        [
            f"地区: {offer.region or '-'}",
            (
                f"显存: {offer.gpu_memory_gb} GB"
                if offer.gpu_memory_gb is not None
                else "显存: -"
            ),
            f"空闲/总量: {format_free(offer.free, offer.total)}",
            f"机器 ID: {offer.machine_id or '-'}",
            f"计费方式: {_CHARGE_LABELS.get(offer.charge_type, offer.charge_type or '-')}",
            f"按量/时: {format_price(offer.price_per_hour)}",
            f"检查时间: {format_cst(offer.checked_at)}",
            "",
            "── 价格方案 ──",
        ]
    )
    plans = [
        plan for plan in (extra.get("price_plans") or ())
        if isinstance(plan, dict)
    ]
    plans.sort(
        key=lambda plan: _PLAN_ORDER.get(
            plan.get("unit"), 99
        )
    )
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
    fields = extra_fields(offer)
    for label, value in fields:
        lines.append(f"{label}: {value}")
    if not fields:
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
                    f"{offer.gpu_memory_gb} GB"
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
    last = data.get("last_config")
    if isinstance(last, str) and last:
        result["last_config"] = last
    recent = data.get("recent_configs")
    if isinstance(recent, list):
        paths = [
            item for item in recent
            if isinstance(item, str) and item
        ]
        if paths:
            result["recent_configs"] = paths[:8]
    return result


def remember_config(path) -> None:
    text = str(Path(path).expanduser())
    prefs = load_desktop_prefs()
    prefs["last_config"] = text
    recent = [
        item for item in prefs.get("recent_configs", ())
        if item != text
    ]
    prefs["recent_configs"] = [text] + recent[:7]
    save_desktop_prefs(prefs)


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

    try:
        root = tk.Tk()
    except Exception as exc:
        print(f"错误: 无法打开桌面窗口: {exc}", file=sys.stderr)
        return 2

    path = _config_path(args.config)
    config = None
    while config is None:
        if path is None or not path.exists():
            path = _welcome_choose(root, tk, ttk)
            if path is None:
                root.destroy()
                return 0
        try:
            config = load_config(path)
        except ConfigError as exc:
            messagebox.showerror(
                "配置错误",
                f"{path}\n\n{exc}",
                parent=root,
            )
            path = None
            continue

    remember_config(path)
    for child in root.winfo_children():
        child.destroy()

    service = DashboardService(config)
    app = DesktopApp(root, service, str(path), tk, ttk)
    try:
        root.mainloop()
    finally:
        service.stop()
    return 0


def _welcome_choose(root, tk, ttk):
    """没有可用配置时的启动页：选择 config.json 后进入主界面。"""
    for child in root.winfo_children():
        child.destroy()
    root.title("cloudgpu 空闲监控")
    root.configure(bg=DesktopApp.BG)
    root.geometry("700x540")
    root.update_idletasks()
    width, height = 700, 540
    x = max(0, (root.winfo_screenwidth() - width) // 2)
    y = max(0, (root.winfo_screenheight() - height) // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")

    selected = tk.StringVar()
    root.protocol(
        "WM_DELETE_WINDOW",
        lambda: selected.set("__exit__"),
    )

    header = tk.Frame(root, bg=DesktopApp.PANEL, padx=28, pady=22)
    header.pack(fill="x")
    tk.Label(
        header,
        text="cloudgpu 空闲监控",
        bg=DesktopApp.PANEL,
        fg=DesktopApp.TEXT,
        font=("Microsoft YaHei UI" if sys.platform == "win32"
              else "Helvetica", 20, "bold"),
        anchor="w",
    ).pack(fill="x")
    tk.Label(
        header,
        text="选择配置文件开始监控，之后启动会自动打开上次的文件",
        bg=DesktopApp.PANEL,
        fg=DesktopApp.MUTED,
        font=("Microsoft YaHei UI" if sys.platform == "win32"
              else "Helvetica", 10),
        anchor="w",
    ).pack(fill="x", pady=(8, 0))
    tk.Frame(
        root, bg=DesktopApp.ACCENT, height=3
    ).pack(fill="x")

    body = tk.Frame(root, bg=DesktopApp.BG, padx=28, pady=22)
    body.pack(fill="both", expand=True)
    tk.Label(
        body,
        text="最近的配置文件",
        bg=DesktopApp.BG,
        fg=DesktopApp.MUTED,
        anchor="w",
        font=("Microsoft YaHei UI" if sys.platform == "win32"
              else "Helvetica", 10, "bold"),
    ).pack(fill="x")

    prefs = load_desktop_prefs()
    candidates = []
    default = Path.home() / ".cloudgpu" / "config.json"
    for item in [default] + list(
        prefs.get("recent_configs", ())
    ):
        candidate = Path(item).expanduser()
        if candidate.exists() and candidate not in candidates:
            candidates.append(candidate)

    if candidates:
        for candidate in candidates[:6]:
            row = tk.Frame(
                body, bg=DesktopApp.PANEL, padx=12, pady=8,
                highlightthickness=1,
                highlightbackground=DesktopApp.LINE,
            )
            row.pack(fill="x", pady=(8, 0))
            tk.Button(
                row,
                text=candidate.name,
                command=lambda p=candidate: selected.set(str(p)),
                bg=DesktopApp.PANEL,
                fg=DesktopApp.ACCENT,
                activebackground=DesktopApp.ACCENT_SOFT,
                relief="flat",
                bd=0,
                anchor="w",
                cursor="hand2",
                font=("Microsoft YaHei UI"
                      if sys.platform == "win32"
                      else "Helvetica", 11, "bold"),
            ).pack(fill="x")
            tk.Label(
                row,
                text=str(candidate),
                bg=DesktopApp.PANEL,
                fg=DesktopApp.MUTED,
                anchor="w",
            ).pack(fill="x")
    else:
        tk.Label(
            body,
            text="还没有可用的配置文件，请先选择 config.json",
            bg=DesktopApp.BG,
            fg=DesktopApp.MUTED,
            anchor="w",
        ).pack(fill="x", pady=(10, 0))

    footer = tk.Frame(root, bg=DesktopApp.BG, padx=28, pady=18)
    footer.pack(fill="x")

    def choose_file():
        from tkinter import filedialog

        picked = filedialog.askopenfilename(
            parent=root,
            title="选择 cloudgpu 配置文件",
            filetypes=[
                ("JSON", "*.json"),
                ("All files", "*.*"),
            ],
        )
        if picked:
            selected.set(picked)

    _RoundedButton(
        footer,
        "打开配置文件…",
        choose_file,
        tk,
        "Microsoft YaHei UI" if sys.platform == "win32"
        else "Helvetica",
        accent=True,
        panel=DesktopApp.PANEL,
        line=DesktopApp.LINE,
        text_color=DesktopApp.TEXT,
        muted=DesktopApp.MUTED,
        accent_color=DesktopApp.ACCENT,
        width=150,
    ).pack(side="left")
    _RoundedButton(
        footer,
        "退出",
        lambda: selected.set("__exit__"),
        tk,
        "Microsoft YaHei UI" if sys.platform == "win32"
        else "Helvetica",
        panel=DesktopApp.PANEL,
        line=DesktopApp.LINE,
        text_color=DesktopApp.TEXT,
        muted=DesktopApp.MUTED,
        accent_color=DesktopApp.ACCENT,
        width=80,
    ).pack(side="left", padx=(10, 0))

    root.deiconify()
    root.lift()
    root.wait_variable(selected)
    value = selected.get()
    if not value or value == "__exit__":
        return None
    return Path(value)


class _RoundedButton:
    """用 Canvas 画的圆角按钮，保持 tkinter 零依赖。"""

    def __init__(
        self,
        parent,
        text,
        command,
        tk,
        font,
        *,
        accent=False,
        panel="#ffffff",
        line="#dbe2ea",
        text_color="#172033",
        muted="#64748b",
        accent_color="#2563eb",
        width=None,
        height=34,
        padx=14,
    ) -> None:
        self.tk = tk
        self.font = font
        self.accent = accent
        self.panel = panel
        self.line = line
        self.text_color = text_color
        self.muted = muted
        self.accent_color = accent_color
        self.command = command
        self.text = text
        self.state = "normal"
        self.padx = padx
        self.height = height
        self._fixed_width = width
        self.width = width or 80
        self._measure()
        self.canvas = tk.Canvas(
            parent,
            width=self.width,
            height=height,
            bg=parent.cget("bg"),
            highlightthickness=0,
            cursor="hand2",
        )
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Enter>", lambda event: self._hover(True))
        self.canvas.bind("<Leave>", lambda event: self._hover(False))
        self._hovered = False
        self._draw()

    def _measure(self) -> None:
        if self._fixed_width is not None:
            self.width = self._fixed_width
            return
        import tkinter.font as tkfont

        weight = "bold" if self.accent else "normal"
        measure = tkfont.Font(
            family=self.font, size=10, weight=weight
        )
        self.width = measure.measure(self.text) + self.padx * 2

    def _draw(self) -> None:
        self.canvas.delete("all")
        if self.state == "disabled":
            fill = "#e7ece8"
            outline = "#d8e2da"
            fg = "#9aa8a0"
        elif self.accent:
            fill = "#24633e" if self._hovered else self.accent_color
            outline = fill
            fg = "#ffffff"
        else:
            fill = "#f2f8f3" if self._hovered else self.panel
            outline = self.line
            fg = self.text_color
        self._rounded(
            2, 2, self.width - 2, self.height - 2,
            10, fill, outline,
        )
        self.canvas.create_text(
            self.width / 2,
            self.height / 2,
            text=self.text,
            fill=fg,
            font=(
                self.font, 10,
                "bold" if self.accent else "normal",
            ),
        )

    def _rounded(self, x1, y1, x2, y2, radius, fill, outline):
        points = [
            x1 + radius, y1,
            x2 - radius, y1,
            x2, y1,
            x2, y1 + radius,
            x2, y2 - radius,
            x2, y2,
            x2 - radius, y2,
            x1 + radius, y2,
            x1, y2,
            x1, y2 - radius,
            x1, y1 + radius,
            x1, y1,
        ]
        self.canvas.create_polygon(
            points,
            smooth=True,
            splinesteps=24,
            fill=fill,
            outline=outline,
            width=1,
        )

    def _hover(self, value) -> None:
        if self.state == "disabled":
            return
        self._hovered = value
        self._draw()

    def _click(self, event=None) -> None:
        if self.state == "disabled":
            return
        self.command()

    def configure(self, cnf=None, **kwargs) -> None:
        if cnf:
            kwargs.update(cnf)
        text = kwargs.pop("text", None)
        state = kwargs.pop("state", None)
        if text is not None and text != self.text:
            self.text = text
            self._measure()
            self.canvas.configure(width=self.width)
        if state is not None:
            self.state = state
            self.canvas.configure(
                cursor=(
                    "arrow" if state == "disabled" else "hand2"
                )
            )
        if kwargs:
            self.canvas.configure(**kwargs)
        self._draw()

    def pack(self, *args, **kwargs):
        return self.canvas.pack(*args, **kwargs)

    def grid(self, *args, **kwargs):
        return self.canvas.grid(*args, **kwargs)

    def place(self, *args, **kwargs):
        return self.canvas.place(*args, **kwargs)

    def bind(self, *args, **kwargs):
        return self.canvas.bind(*args, **kwargs)

    def winfo_rootx(self):
        return self.canvas.winfo_rootx()

    def winfo_rooty(self):
        return self.canvas.winfo_rooty()

    def winfo_width(self):
        return self.canvas.winfo_width()

    def winfo_height(self):
        return self.canvas.winfo_height()

    def destroy(self):
        return self.canvas.destroy()


class _MultiSelect:
    """按钮 + 锚定下拉复选面板，和 Web 端多选下拉类似。"""

    def __init__(
        self,
        parent,
        title,
        tk,
        ttk,
        on_change,
        *,
        width=18,
        panel="#ffffff",
        line="#dbe2ea",
        text_color="#172033",
        muted="#64748b",
        accent_color="#2563eb",
        font="Segoe UI",
    ) -> None:
        self.parent = parent
        self.title = title
        self.tk = tk
        self.ttk = ttk
        self.on_change = on_change
        self._panel = panel
        self._line = line
        self._text = text_color
        self._muted = muted
        self._accent = accent_color
        self._font = font
        self.values = []
        self.selected = set()
        self._popup = None
        self.button = _RoundedButton(
            parent,
            f"全部{title} ▾",
            self.open,
            tk,
            font,
            panel=panel,
            line=line,
            text_color=text_color,
            muted=muted,
            accent_color=accent_color,
            width=width * 9,
        )

    def set_options(self, values) -> None:
        self.values = list(values)
        self.selected &= set(self.values)
        self._update_text()

    def get(self):
        return tuple(sorted(self.selected))

    def _update_text(self) -> None:
        if self.selected:
            text = f"{self.title} {len(self.selected)} 项 ▾"
        else:
            text = f"全部{self.title} ▾"
        self.button.configure(text=text)

    def open(self) -> None:
        if self._popup is not None:
            self._close()
            return
        tk = self.tk
        top = tk.Toplevel(self.parent)
        top.overrideredirect(True)
        top.configure(bg=self._line)
        top.attributes("-topmost", True)
        self._popup = top
        self._root_bind = self.parent.winfo_toplevel().bind(
            "<Button-1>", self._root_click, add="+"
        )

        shell = tk.Frame(
            top, bg=self._panel, padx=1, pady=1
        )
        shell.pack(fill="both", expand=True)
        header = tk.Frame(
            shell, bg=self._panel, padx=8, pady=6
        )
        header.pack(fill="x")
        tk.Label(
            header,
            text=f"选择{self.title}",
            bg=self._panel,
            fg=self._text,
            font=(self._font, 9, "bold"),
        ).pack(side="left")

        search_var = tk.StringVar()
        search = tk.Entry(
            shell,
            textvariable=search_var,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self._line,
            highlightcolor=self._accent,
            bg="#ffffff",
            fg=self._text,
        )
        search.pack(fill="x", padx=8, pady=(0, 6))

        body = tk.Frame(
            shell, bg=self._panel, padx=8, pady=0
        )
        body.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            body, bg=self._panel, highlightthickness=0
        )
        scroll = self.ttk.Scrollbar(
            body, orient="vertical", command=canvas.yview
        )
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        inner = tk.Frame(canvas, bg=self._panel)
        window = canvas.create_window(
            (0, 0), window=inner, anchor="nw"
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                window, width=event.width
            ),
        )
        inner.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            ),
        )

        variables = {}
        rows = []
        if not self.values:
            tk.Label(
                inner, text="暂无可选项", bg=self._panel,
                fg=self._muted, anchor="w",
            ).pack(fill="x", pady=6)
        for value in self.values:
            var = tk.BooleanVar(value=value in self.selected)
            variables[value] = var
            check = tk.Checkbutton(
                inner,
                text=value,
                variable=var,
                anchor="w",
                bg=self._panel,
                fg=self._text,
                activebackground=self._panel,
                activeforeground=self._text,
                selectcolor="#e3f2e6",
                relief="flat",
                bd=0,
                padx=4,
                pady=2,
                font=(self._font, 9),
                command=lambda: self._apply(variables),
            )
            check.pack(fill="x")
            rows.append((value, check))

        def filter_rows(event=None):
            needle = search_var.get().strip().lower()
            for value, check in rows:
                check.pack_forget()
            for value, check in rows:
                if not needle or needle in value.lower():
                    check.pack(fill="x")

        search.bind("<KeyRelease>", filter_rows)

        footer = tk.Frame(
            shell, bg=self._panel, padx=8, pady=6
        )
        footer.pack(side="bottom", fill="x")
        body.pack_forget()
        tk.Button(
            footer, text="全选",
            command=lambda: self._set_all(variables, True),
            relief="flat", bg="#eef5ef", fg=self._text,
            padx=8, pady=2, cursor="hand2",
        ).pack(side="left")
        tk.Button(
            footer, text="清空",
            command=lambda: self._set_all(variables, False),
            relief="flat", bg="#eef5ef", fg=self._text,
            padx=8, pady=2, cursor="hand2",
        ).pack(side="left", padx=(6, 0))
        tk.Button(
            footer, text="关闭", command=self._close,
            relief="flat", bg=self._panel, fg=self._muted,
            padx=8, pady=2, cursor="hand2",
        ).pack(side="right")
        body.pack(fill="both", expand=True)

        def on_wheel(event):
            if getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")
            elif getattr(event, "delta", 0):
                step = -1 if event.delta > 0 else 1
                canvas.yview_scroll(step, "units")

        top.bind("<MouseWheel>", on_wheel)
        top.bind("<Button-4>", on_wheel)
        top.bind("<Button-5>", on_wheel)

        top.update_idletasks()
        x = self.button.winfo_rootx()
        y = (
            self.button.winfo_rooty()
            + self.button.winfo_height() + 3
        )
        import tkinter.font as tkfont

        measure = tkfont.Font(
            family=self._font, size=9
        )
        longest = max(
            (measure.measure(value) for value in self.values),
            default=0,
        )
        width = max(
            300,
            self.button.winfo_width(),
            min(560, longest + 72),
        )
        height = min(460, 132 + len(self.values) * 27)
        screen_w = top.winfo_screenwidth()
        screen_h = top.winfo_screenheight()
        if x + width > screen_w:
            x = max(0, screen_w - width - 8)
        if y + height > screen_h:
            y = max(0, self.button.winfo_rooty() - height - 3)
        top.geometry(f"{width}x{height}+{x}+{y}")
        top.bind("<Escape>", lambda event: self._close())
        top.bind("<FocusOut>", lambda event: self._maybe_close(top))
        top.focus_force()
        search.focus_set()

    def _set_all(self, variables, value) -> None:
        for var in variables.values():
            var.set(value)
        self._apply(variables)

    def _apply(self, variables) -> None:
        self.selected = {
            value for value, var in variables.items()
            if var.get()
        }
        self._update_text()
        self.on_change()

    def _root_click(self, event) -> None:
        if self._popup is None:
            return
        if event.widget is self.button.canvas:
            return
        widget = str(event.widget)
        if widget.startswith(str(self._popup)):
            return
        self._close()

    def _maybe_close(self, top) -> None:
        if self._popup is not top:
            return
        try:
            focus = top.focus_get()
        except Exception:
            focus = None
        if focus is None or not str(focus).startswith(str(top)):
            self._close()

    def _close(self) -> None:
        top = self._popup
        self._popup = None
        bind_id = getattr(self, "_root_bind", None)
        if bind_id:
            try:
                self.parent.winfo_toplevel().unbind(
                    "<Button-1>", bind_id
                )
            except Exception:
                pass
        if top is not None:
            try:
                top.destroy()
            except Exception:
                pass


class DesktopApp:
    BG = "#e9f4ea"
    PANEL = "#fbfdfb"
    LINE = "#cfe1d2"
    TEXT = "#1e2f24"
    MUTED = "#5f7466"
    ACCENT = "#2f7d4f"
    ACCENT_SOFT = "#e3f2e6"
    RED = "#b42318"
    AMBER = "#a15c00"

    def __init__(self, root, service, config_path, tk, ttk) -> None:
        self.root = root
        self.service = service
        self.config_path = config_path
        self.config_var = tk.StringVar(value=config_path)
        self._config_epoch = 0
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
        self._detail_lines = None
        self._rebuilding = False
        self._force_open = False
        self.prefs = load_desktop_prefs()
        self.font = (
            "Microsoft YaHei UI"
            if sys.platform == "win32" else "Helvetica"
        )

        root.title("cloudgpu 空闲监控")
        root.geometry(self.prefs.get("geometry", "1320x820"))
        root.minsize(1100, 680)
        root.configure(bg=self.BG)
        root.option_add("*Font", (self.font, 10))
        self._setup_style()

        self._build_header()
        self._build_menu()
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
            rowheight=30,
            font=(self.font, 10),
            background=self.PANEL,
            fieldbackground=self.PANEL,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            font=(self.font, 10, "bold"),
            background="#e4f1e6",
            foreground=self.ACCENT,
            relief="flat",
            padding=(6, 6),
        )
        style.map(
            "Treeview",
            background=[("selected", "#d9efdc")],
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
            padding=(18, 9),
            font=(self.font, 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.PANEL)],
            foreground=[("selected", self.ACCENT)],
        )

    def _button(
        self, parent, text, command, *, accent=False, width=None
    ):
        return _RoundedButton(
            parent,
            text,
            command,
            self.tk,
            self.font,
            accent=accent,
            panel=self.PANEL,
            line=self.LINE,
            text_color=self.TEXT,
            muted=self.MUTED,
            accent_color=self.ACCENT,
        )

    def _build_menu(self) -> None:
        menubar = self.tk.Menu(self.root)
        file_menu = self.tk.Menu(menubar, tearoff=0)
        file_menu.add_command(
            label="打开配置文件…", command=self.open_config
        )
        file_menu.add_command(
            label="重新加载配置", command=self.reload_config
        )
        file_menu.add_separator()
        file_menu.add_command(
            label="退出", command=self.close
        )
        menubar.add_cascade(label="文件", menu=file_menu)
        help_menu = self.tk.Menu(menubar, tearoff=0)
        help_menu.add_command(
            label="关于", command=self._show_about
        )
        menubar.add_cascade(label="帮助", menu=help_menu)
        self.root.config(menu=menubar)

    def _show_about(self) -> None:
        from tkinter import messagebox

        try:
            from cloudgpu import __version__
        except Exception:
            __version__ = ""
        messagebox.showinfo(
            "关于 cloudgpu",
            "cloudgpu 空闲监控\n"
            + (f"版本 {__version__}\n" if __version__ else "")
            + "只读监控，写操作必须显式 --execute",
            parent=self.root,
        )

    def open_config(self) -> None:
        from tkinter import filedialog

        picked = filedialog.askopenfilename(
            parent=self.root,
            title="选择 cloudgpu 配置文件",
            filetypes=[
                ("JSON", "*.json"),
                ("All files", "*.*"),
            ],
        )
        if picked:
            self.switch_config(picked)

    def reload_config(self) -> None:
        self.switch_config(self.config_path)

    def switch_config(self, path) -> bool:
        from tkinter import messagebox

        target = Path(path).expanduser()
        try:
            config = load_config(target)
        except ConfigError as exc:
            messagebox.showerror(
                "配置错误",
                f"{target}\n\n{exc}",
                parent=self.root,
            )
            return False
        old = self.service
        old.stop()
        self._config_epoch += 1
        while True:
            try:
                self.machine_results.get_nowait()
            except queue.Empty:
                break
        self.service = DashboardService(config)
        self.config_path = str(target)
        self.config_var.set(str(target))
        self._state = None
        self._records = []
        self._last_record_key = None
        self._detail_lines = None
        self.drawer_open = False
        self._hide_drawer()
        self.refresh_thread = None
        self.machine_thread = None
        self.service.start()
        remember_config(target)
        self.status.set("正在加载新配置…")
        self.refresh()
        return True

    def _build_header(self) -> None:
        header = self.tk.Frame(
            self.root, bg=self.PANEL, padx=16, pady=10
        )
        header.pack(fill="x")
        self.tk.Frame(
            self.root, bg=self.ACCENT, height=3
        ).pack(fill="x")
        left = self.tk.Frame(header, bg=self.PANEL)
        left.pack(side="left", fill="x", expand=True)
        self.tk.Label(
            left,
            text="cloudgpu 空闲监控",
            bg=self.PANEL,
            fg=self.TEXT,
            font=(self.font, 17, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.tk.Label(
            left,
            textvariable=self.config_var,
            bg=self.PANEL,
            fg=self.MUTED,
            font=(self.font, 9),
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
        row1 = self.tk.Frame(filters, bg=self.PANEL)
        row1.pack(fill="x")
        self.tk.Label(
            row1, text="平台", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.platform_select = _MultiSelect(
            row1, "平台", self.tk, self.ttk, self._render,
            width=14, panel=self.PANEL, line=self.LINE,
            text_color=self.TEXT, muted=self.MUTED,
            accent_color=self.ACCENT, font=self.font,
        )
        self.platform_select.button.pack(
            side="left", padx=(6, 14)
        )
        self.tk.Label(
            row1, text="型号", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.model_select = _MultiSelect(
            row1, "型号", self.tk, self.ttk, self._render,
            width=22, panel=self.PANEL, line=self.LINE,
            text_color=self.TEXT, muted=self.MUTED,
            accent_color=self.ACCENT, font=self.font,
        )
        self.model_select.button.pack(
            side="left", padx=(6, 14)
        )
        self.tk.Label(
            row1, text="归一化", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.family_select = _MultiSelect(
            row1, "归一化", self.tk, self.ttk, self._render,
            width=22, panel=self.PANEL, line=self.LINE,
            text_color=self.TEXT, muted=self.MUTED,
            accent_color=self.ACCENT, font=self.font,
        )
        self.family_select.button.pack(
            side="left", padx=(6, 14)
        )

        row2 = row1
        self.tk.Label(
            row2, text="搜索", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.search_var = self.tk.StringVar()
        search = self.tk.Entry(
            row2,
            textvariable=self.search_var,
            width=18,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            highlightcolor=self.ACCENT,
        )
        search.pack(side="left", padx=(6, 14))
        search.bind("<KeyRelease>", lambda event: self._render())
        self.tk.Label(
            row2, text="最高时价", bg=self.PANEL, fg=self.MUTED
        ).pack(side="left")
        self.max_price_var = self.tk.StringVar()
        price = self.tk.Entry(
            row2,
            textvariable=self.max_price_var,
            width=7,
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            highlightcolor=self.ACCENT,
        )
        price.pack(side="left", padx=(6, 14))
        price.bind("<KeyRelease>", lambda event: self._render())
        self._button(
            row2, "清除筛选", self._clear_filters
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
            "odd", background="#f7fbf7"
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
        self.tree.bind("<Button-1>", self._on_row_click)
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
            ("last_error", "最近错误", 1100),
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
        xscroll = self.ttk.Scrollbar(
            card,
            orient="horizontal",
            command=self.health_tree.xview,
        )
        xscroll.grid(row=1, column=0, sticky="ew")
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)
        self.health_tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set,
        )
        self.health_tree.bind(
            "<Double-1>", self._show_health_error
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
            font=(self.font, 13, "bold"),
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
        self._configure_detail_tags(self.detail, self._open_link)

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
        families = sorted(
            {model_family(record.offer) for record in records}
        )
        self.platform_select.set_options(platforms)
        self.model_select.set_options(models)
        self.family_select.set_options(families)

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
        self.family_select.selected.clear()
        self.family_select._update_text()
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
            families=self.family_select.get(),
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

        yview = self.tree.yview()
        self._rebuilding = True
        try:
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
                        break
        finally:
            self._rebuilding = False
        if yview[0] > 0 or yview[1] < 1:
            self.tree.yview_moveto(yview[0])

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

    def _show_health_error(self, event=None) -> None:
        selection = self.health_tree.selection()
        if not selection:
            return
        values = self.health_tree.item(
            selection[0], "values"
        )
        if not values:
            return
        from tkinter import messagebox

        messagebox.showinfo(
            "最近错误",
            f"{values[0]} ({values[1]})\n\n{values[5]}",
        )

    def _render_health(self, state) -> None:
        rows = desktop_health_rows(state)
        yview = self.health_tree.yview()
        xview = self.health_tree.xview()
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
        if yview[0] > 0 or yview[1] < 1:
            self.health_tree.yview_moveto(yview[0])
        if xview[0] > 0 or xview[1] < 1:
            self.health_tree.xview_moveto(xview[0])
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


    def _on_row_click(self, event=None) -> None:
        if event is None:
            return
        try:
            row = self.tree.identify_row(event.y)
        except Exception:
            row = ""
        if not row:
            return
        self._force_open = True
        self.root.after_idle(self._show_detail)

    def _configure_detail_tags(self, widget, link_command=None) -> None:
        widget.tag_configure(
            "title", font=(self.font, 14, "bold"),
            foreground=self.TEXT, spacing3=4,
        )
        widget.tag_configure(
            "section", font=(self.font, 10, "bold"),
            foreground=self.ACCENT, spacing1=8, spacing3=3,
        )
        widget.tag_configure("label", foreground=self.MUTED)
        widget.tag_configure(
            "link", foreground=self.ACCENT, underline=True
        )
        if link_command is not None:
            widget.tag_bind(
                "link", "<Button-1>",
                lambda event: link_command(),
            )

    def _fill_detail(self, widget, lines) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        for index, line in enumerate(lines):
            if index == 0:
                widget.insert("end", line + "\n", "title")
                continue
            if line.startswith("──"):
                widget.insert("end", line + "\n", "section")
                continue
            if line.startswith("链接: "):
                widget.insert("end", "链接: ")
                prefix_end = widget.index("end-1c")
                widget.insert("end", line[4:] + "\n", "link")
                widget.tag_add("link", prefix_end, "end-1c")
                continue
            if ": " in line:
                label, _, value = line.partition(": ")
                widget.insert("end", label + ": ", "label")
                widget.insert("end", value + "\n")
            else:
                widget.insert("end", line + "\n")
        widget.configure(state="disabled")

    def _show_detail(self, event=None) -> None:
        record = self._selected_record()
        if record is None:
            if not self._rebuilding:
                self._hide_drawer()
            return
        key = self._record_key(record)
        lines = desktop_detail_lines(
            offer=record.offer,
            target=record.target,
            row=record.row,
        )
        same = key == self._last_record_key
        if (
            same
            and self._detail_lines == lines
            and self.drawer_open
        ):
            self._update_actions(record)
            return
        yview = self.detail.yview() if same else (0.0, 1.0)
        self._detail_lines = lines
        self.drawer_title.set("机器详情")
        self._fill_detail(self.detail, lines)
        if same and (yview[0] > 0 or yview[1] < 1):
            self.detail.yview_moveto(yview[0])
        if self._force_open:
            self._force_open = False
            self._last_record_key = key
            self._show_drawer()
        elif not same:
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
        epoch = self._config_epoch
        service = self.service
        self.machine_button.configure(
            state="disabled", text="查询中…"
        )

        def worker():
            rows = None
            error = None
            try:
                rows = service.autodl_machines(
                    region, gpu_model, min_idle=0
                )
            except Exception as exc:
                error = exc
            self.machine_results.put(
                (epoch, region, gpu_model, rows, error)
            )

        self.machine_thread = threading.Thread(
            target=worker, daemon=True
        )
        self.machine_thread.start()

    def _machines_done(
        self, epoch, region, gpu_model, offers, error
    ) -> None:
        if self.closed or epoch != self._config_epoch:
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
        top.geometry("1180x560")
        top.configure(bg=self.BG)

        paned = self.ttk.PanedWindow(
            top, orient="horizontal"
        )
        paned.pack(
            fill="both", expand=True, padx=10, pady=(10, 0)
        )
        left = self.tk.Frame(
            paned, bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        right = self.tk.Frame(
            paned, bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.LINE,
        )
        paned.add(left, weight=3)
        paned.add(right, weight=2)

        columns = (
            ("machine", "机器", 150),
            ("free", "空闲", 60),
            ("hour", "按量/时", 75),
            ("day", "包日", 75),
            ("week", "包周", 75),
            ("month", "包月", 85),
            ("vram", "显存", 55),
        )
        tree = self.ttk.Treeview(
            left,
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
        tree.grid(row=0, column=0, sticky="nsew")
        yscroll = self.ttk.Scrollbar(
            left, orient="vertical", command=tree.yview
        )
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll = self.ttk.Scrollbar(
            left, orient="horizontal", command=tree.xview
        )
        xscroll.grid(row=1, column=0, sticky="ew")
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set,
        )

        head = self.tk.Frame(
            right, bg=self.PANEL, padx=12, pady=8
        )
        head.pack(fill="x")
        self.tk.Label(
            head,
            text="机器属性",
            bg=self.PANEL,
            fg=self.TEXT,
            font=(self.font, 12, "bold"),
            anchor="w",
        ).pack(side="left")
        body = self.tk.Frame(right, bg=self.PANEL)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        detail = self.tk.Text(
            body,
            wrap="word",
            state="disabled",
            bg=self.PANEL,
            fg=self.TEXT,
            relief="flat",
            bd=0,
            padx=4,
            pady=4,
            font=(self.font, 10),
            spacing1=1,
            spacing3=2,
        )
        dscroll = self.ttk.Scrollbar(
            body, orient="vertical", command=detail.yview
        )
        detail.configure(yscrollcommand=dscroll.set)
        detail.pack(side="left", fill="both", expand=True)
        dscroll.pack(side="right", fill="y")

        bottom = self.tk.Frame(top, bg=self.BG, padx=10, pady=0)
        bottom.pack(fill="x", pady=(0, 10))
        self.tk.Label(
            bottom,
            text="选中机器查看完整属性，双击打开具体租用页",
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

        selected_record = self._selected_record()
        status_row = (
            selected_record.row
            if selected_record is not None else None
        )

        def show_machine_detail(event=None):
            offer = selected_offer()
            if offer is None:
                self._fill_detail(detail, [])
                return
            self._fill_detail(
                detail,
                desktop_detail_lines(
                    offer=offer, target=region,
                    row=status_row,
                ),
            )

        self._configure_detail_tags(detail, open_selected)
        tree.bind(
            "<<TreeviewSelect>>", show_machine_detail
        )
        tree.bind("<Double-1>", open_selected)
        if offers:
            tree.selection_set("0")
            tree.focus("0")
            show_machine_detail()

        self._button(
            bottom, "关闭", top.destroy
        ).pack(side="right", padx=(6, 0))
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
            prefs = load_desktop_prefs()
            prefs["geometry"] = geometry
            prefs["columns"] = widths
            save_desktop_prefs(prefs)
        except Exception:
            pass
        self.service.stop()
        self.root.destroy()


def _config_path(value):
    if value:
        return Path(value).expanduser()
    last = load_desktop_prefs().get("last_config")
    if last:
        return Path(last).expanduser()
    return Path.home() / ".cloudgpu" / "config.json"


if __name__ == "__main__":
    raise SystemExit(main())
