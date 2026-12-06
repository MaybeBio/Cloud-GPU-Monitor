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
    query="",
    max_price=None,
):
    text = (query or "").strip().lower()
    result = []
    for record in records:
        offer = record.offer
        if platform and platform != _ALL and offer.platform != platform:
            continue
        if model and model != _ALL and offer.gpu_model != model:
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


def desktop_detail_lines(item=None, row=None, *, offer=None, target=None):
    if offer is None:
        offer = item.offer
    if target is None:
        target = item.target
    extra = offer.extra or {}
    status = (row or {}).get("target_status") or {}
    lines = [
        f"Target: {target}",
        f"平台: {offer.platform}",
        f"类型: {offer.service_kind or '-'}",
        f"型号: {offer.gpu_model}",
        f"地区: {offer.region or '-'}",
        f"空闲/总量: {format_free(offer.free, offer.total)}",
        f"机器: {offer.machine_id or '-'}",
        f"最后成功: {format_cst(status.get('last_success_at'))}",
        f"错误次数: {status.get('error_count', 0)}",
    ]
    if status.get("last_error"):
        lines.append(f"最近错误: {status['last_error']}")
    for plan in extra.get("price_plans") or ():
        if not isinstance(plan, dict):
            continue
        unit = _PLAN_LABELS.get(
            plan.get("unit"), plan.get("unit", "")
        )
        lines.append(f"{unit}: {format_price(plan.get('price'))}")
    for key, label in (
        ("price_per_month", "整机月价"),
        ("gpu_num", "整机 GPU"),
        ("gpu_used", "已用 GPU"),
        ("cpu_name", "CPU"),
        ("cpu_per_gpu", "每卡 CPU 核"),
        ("mem_per_gpu", "每卡内存"),
        ("memory_gb", "内存"),
        ("disk", "磁盘"),
        ("disk_type", "磁盘类型"),
        ("nic", "网卡"),
        ("channel", "渠道"),
        ("driver_version", "驱动"),
        ("highest_cuda_version", "CUDA"),
        ("rent_deadline", "可租至"),
    ):
        value = extra.get(key)
        if value is None:
            continue
        if key == "price_per_month":
            value = format_price(value)
        elif key in ("memory_gb", "mem_per_gpu"):
            value = f"{value}G"
        elif key == "gpu_num":
            value = f"{value} 张"
        elif key == "rent_deadline":
            value = format_cst(value)
        lines.append(f"{label}: {value}")
    if offer.url:
        lines.append(f"链接: {offer.url}")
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


class DesktopApp:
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
        self.prefs = load_desktop_prefs()

        root.title("cloudgpu 空闲监控")
        root.geometry(self.prefs.get("geometry", "1280x760"))
        root.minsize(900, 600)

        toolbar = tk.Frame(root, padx=10, pady=8)
        toolbar.pack(fill="x")
        tk.Label(toolbar, text=config_path).pack(side="left")
        self.copy_button = tk.Button(
            toolbar, text="复制链接", command=self._copy_link
        )
        self.copy_button.pack(side="right")
        self.open_button = tk.Button(
            toolbar, text="打开链接", command=self._open_link
        )
        self.open_button.pack(side="right")
        self.machine_button = tk.Button(
            toolbar,
            text="查询机器明细",
            command=self._open_machines,
        )
        self.machine_button.pack(side="right")
        tk.Button(
            toolbar, text="立即刷新", command=self.refresh
        ).pack(side="right")

        filters = tk.Frame(root, padx=10)
        filters.pack(fill="x", pady=(0, 6))
        tk.Label(filters, text="平台").pack(side="left")
        self.platform_var = tk.StringVar(value=_ALL)
        self.platform_box = ttk.Combobox(
            filters,
            textvariable=self.platform_var,
            values=[_ALL],
            state="readonly",
            width=12,
        )
        self.platform_box.pack(side="left", padx=(4, 10))
        self.platform_box.bind(
            "<<ComboboxSelected>>", lambda event: self._render()
        )

        tk.Label(filters, text="型号").pack(side="left")
        self.model_var = tk.StringVar(value=_ALL)
        self.model_box = ttk.Combobox(
            filters,
            textvariable=self.model_var,
            values=[_ALL],
            state="readonly",
            width=22,
        )
        self.model_box.pack(side="left", padx=(4, 10))
        self.model_box.bind(
            "<<ComboboxSelected>>", lambda event: self._render()
        )

        tk.Label(filters, text="搜索").pack(side="left")
        self.search_var = tk.StringVar()
        search = tk.Entry(
            filters, textvariable=self.search_var, width=18
        )
        search.pack(side="left", padx=(4, 10))
        search.bind(
            "<KeyRelease>", lambda event: self._render()
        )

        tk.Label(filters, text="最高时价").pack(side="left")
        self.max_price_var = tk.StringVar()
        price = tk.Entry(
            filters, textvariable=self.max_price_var, width=8
        )
        price.pack(side="left", padx=(4, 10))
        price.bind(
            "<KeyRelease>", lambda event: self._render()
        )
        tk.Button(
            filters, text="清除筛选", command=self._clear_filters
        ).pack(side="left")

        table_frame = tk.Frame(root)
        table_frame.pack(fill="both", expand=True, padx=10)
        self.tree = ttk.Treeview(
            table_frame,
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
        self.tree.tag_configure("error", foreground="#c0392b")
        self.tree.tag_configure("stale", foreground="#b8860b")
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.tree.yview
        )
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll = ttk.Scrollbar(
            table_frame, orient="horizontal", command=self.tree.xview
        )
        xscroll.grid(row=1, column=0, sticky="ew")
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        self.tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set,
        )
        self.tree.bind(
            "<<TreeviewSelect>>", self._show_detail
        )
        self.tree.bind(
            "<Double-1>", lambda event: self._open_link()
        )

        self.status = tk.StringVar(value="等待第一次刷新…")
        tk.Label(
            root, textvariable=self.status, anchor="w"
        ).pack(fill="x", padx=10, pady=(6, 0))
        self.account = tk.StringVar()
        self.account_label = tk.Label(
            root, textvariable=self.account, anchor="w"
        )
        self.account_label.pack(fill="x", padx=10)
        self._account_fg = self.account_label.cget("foreground")

        tk.Label(
            root, text="健康状态与错误", anchor="w"
        ).pack(fill="x", padx=10, pady=(4, 0))
        self.errors = tk.Text(
            root, height=4, wrap="word", state="disabled"
        )
        self.errors.pack(fill="x", padx=10)

        tk.Label(
            root, text="选中详情", anchor="w"
        ).pack(fill="x", padx=10, pady=(4, 0))
        self.detail = tk.Text(
            root, height=8, wrap="word", state="disabled"
        )
        self.detail.pack(fill="x", padx=10, pady=(0, 8))
        self.detail.tag_configure(
            "link", foreground="#2f6fdb", underline=True
        )
        self.detail.tag_bind(
            "link", "<Button-1>", lambda event: self._open_link()
        )

        self._update_actions()
        self.service.start()
        self._poll()
        root.protocol("WM_DELETE_WINDOW", self.close)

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

    def _filter_platform(self):
        return self.platform_var.get() or _ALL

    def _filter_model(self):
        return self.model_var.get() or _ALL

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
        self._set_options(
            self.platform_box, self.platform_var, platforms
        )
        self._set_options(self.model_box, self.model_var, models)

    def _set_options(self, box, variable, values) -> None:
        options = tuple([_ALL] + values)
        if tuple(box["values"]) != options:
            box["values"] = options
        if variable.get() not in options:
            variable.set(_ALL)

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
        self.platform_var.set(_ALL)
        self.model_var.set(_ALL)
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
            platform=self._filter_platform(),
            model=self._filter_model(),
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
            tags = ()
            if status.get("stale"):
                tags = ("stale",)
            elif status.get("error_count"):
                tags = ("error",)
            self.tree.insert(
                "",
                "end",
                values=record.cells(),
                iid=str(index),
                tags=tags,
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
            foreground="#c0392b" if low else self._account_fg
        )

        lines = desktop_health_lines(state)
        lines.extend(desktop_error_lines(state))
        self.errors.configure(state="normal")
        self.errors.delete("1.0", "end")
        self.errors.insert(
            "1.0", "\n".join(lines) if lines else "全部正常"
        )
        self.errors.configure(state="disabled")
        self._show_detail()

    def _show_detail(self, event=None) -> None:
        record = self._selected_record()
        lines = []
        if record is not None:
            lines = desktop_detail_lines(
                offer=record.offer,
                target=record.target,
                row=record.row,
            )
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", "\n".join(lines))
        if record is not None and record.offer.url and lines:
            line = len(lines)
            self.detail.tag_add(
                "link", f"{line}.0", f"{line}.end"
            )
        self.detail.configure(state="disabled")
        self._update_actions(record)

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

    def _open_link(self) -> None:
        record = self._selected_record()
        if record is None or not record.offer.url:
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
        top.geometry("980x420")

        columns = (
            ("machine", "机器", 150),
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

        def open_selected(event=None):
            selection = tree.selection()
            if not selection:
                return
            try:
                offer = offers[int(selection[0])]
            except (ValueError, IndexError):
                return
            if offer.url:
                webbrowser.open(offer.url)

        tree.bind("<Double-1>", open_selected)

        bottom = self.tk.Frame(top, padx=10, pady=(0, 10))
        bottom.pack(fill="x")
        self.tk.Label(
            bottom,
            text="双击机器打开租用页",
            anchor="w",
        ).pack(side="left")
        self.tk.Button(
            bottom, text="打开租用页", command=open_selected
        ).pack(side="right")
        self.tk.Button(
            bottom,
            text="关闭",
            command=top.destroy,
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
