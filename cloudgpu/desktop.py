from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from cloudgpu.config import ConfigError, load_config
from cloudgpu.dashboard import (
    DashboardService,
    format_free,
    format_price,
    snapshot_rows,
)
from cloudgpu.timefmt import format_cst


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


def desktop_error_lines(state) -> list:
    snapshot = state.snapshot
    lines = [
        f"{error.target} ({error.platform}): {error.error}"
        for error in (snapshot.errors if snapshot else ())
    ]
    if state.last_error:
        lines.append(f"刷新失败: {state.last_error}")
    return lines


def desktop_rows(state) -> list:
    rows = []
    for row in snapshot_rows(state.snapshot):
        extra = row.get("extra") or {}
        plans = extra.get("price_plans") or []
        month = next(
            (
                plan.get("price")
                for plan in plans
                if plan.get("unit") == "month"
            ),
            None,
        )
        status = row.get("target_status") or {}
        if status.get("stale"):
            status_text = "过期"
        elif status.get("error_count"):
            status_text = "错误"
        else:
            status_text = "正常"
        rows.append(
            (
                row["target"],
                row["platform"],
                row["gpu_model"],
                row["region"] or "-",
                format_free(row["free"], row["total"]),
                format_price(row["price_per_hour"]),
                format_price(month),
                status_text,
                (
                    f"{row['gpu_memory_gb']}G"
                    if row["gpu_memory_gb"] is not None
                    else "-"
                ),
            )
        )
    return rows


def desktop_detail_lines(item, row=None) -> list:
    offer = item.offer
    extra = offer.extra or {}
    status = (row or {}).get("target_status") or {}
    lines = [
        f"Target: {item.target}",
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
    plans = extra.get("price_plans") or []
    for plan in plans:
        unit = {
            "hour": "按量/时", "day": "包日", "week": "包周",
            "month": "包月", "year": "包年",
        }.get(plan.get("unit"), plan.get("unit", ""))
        lines.append(f"{unit}: {format_price(plan.get('price'))}")
    for key, label in (
        ("price_per_month", "整机月价"),
        ("gpu_num", "整机 GPU"),
        ("cpu_name", "CPU"),
        ("memory_gb", "内存"),
        ("disk", "磁盘"),
        ("nic", "网卡"),
        ("channel", "渠道"),
        ("driver_version", "驱动"),
        ("highest_cuda_version", "CUDA"),
    ):
        value = extra.get(key)
        if value is None:
            continue
        if key == "price_per_month":
            value = format_price(value)
        elif key == "memory_gb":
            value = f"{value}G"
        elif key == "gpu_num":
            value = f"{value} 张"
        lines.append(f"{label}: {value}")
    if offer.url:
        lines.append(f"链接: {offer.url}")
    return lines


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
        self.after_id = None
        self.refresh_thread = None
        self.closed = False

        root.title("cloudgpu 空闲监控")
        root.geometry("1180x640")

        toolbar = tk.Frame(root, padx=10, pady=8)
        toolbar.pack(fill="x")
        tk.Label(toolbar, text=config_path).pack(
            side="left"
        )
        tk.Button(
            toolbar, text="立即刷新", command=self.refresh
        ).pack(side="right")

        columns = (
            "target", "platform", "gpu", "region",
            "free", "price", "month", "state", "vram",
        )
        headings = (
            ("target", "Target", 140),
            ("platform", "平台", 90),
            ("gpu", "型号", 220),
            ("region", "地区", 100),
            ("free", "空闲", 70),
            ("price", "按量/时", 80),
            ("month", "包月", 90),
            ("state", "状态", 60),
            ("vram", "显存", 60),
        )
        self.tree = ttk.Treeview(
            root, columns=columns, show="headings"
        )
        for key, label, width in headings:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=10)
        self.tree.bind(
            "<<TreeviewSelect>>", self._show_detail
        )

        self.status = tk.StringVar(value="等待第一次刷新…")
        tk.Label(
            root, textvariable=self.status, anchor="w"
        ).pack(fill="x", padx=10, pady=(6, 2))

        tk.Label(
            root, text="查询错误", anchor="w"
        ).pack(fill="x", padx=10)
        self.errors = tk.Text(
            root, height=6, wrap="word", state="disabled"
        )
        self.errors.pack(fill="x", padx=10, pady=(0, 8))

        tk.Label(
            root, text="选中详情", anchor="w"
        ).pack(fill="x", padx=10)
        self.detail = tk.Text(
            root, height=8, wrap="word", state="disabled"
        )
        self.detail.pack(fill="x", padx=10, pady=(0, 8))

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
        self._render(self.service.state())
        self.after_id = self.root.after(1000, self._poll)

    def _render(self, state) -> None:
        selected = self.tree.selection()
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._items = list(
            state.snapshot.items if state.snapshot else ()
        )
        for index, row in enumerate(desktop_rows(state)):
            self.tree.insert("", "end", values=row, iid=str(index))
        if selected:
            iid = selected[0]
            if self.tree.exists(iid):
                self.tree.selection_set(iid)
                self.tree.focus(iid)

        self.status.set(desktop_status(state))
        self._show_detail()

        lines = desktop_error_lines(state)
        self.errors.configure(state="normal")
        self.errors.delete("1.0", "end")
        self.errors.insert("1.0", "\n".join(lines))
        self.errors.configure(state="disabled")

    def _show_detail(self, event=None) -> None:
        lines = []
        selection = self.tree.selection()
        if selection:
            index = int(selection[0])
            if 0 <= index < len(self._items):
                rows = snapshot_rows(
                    self.service.state().snapshot
                )
                row = rows[index] if index < len(rows) else None
                lines = desktop_detail_lines(
                    self._items[index], row
                )
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", "\n".join(lines))
        self.detail.configure(state="disabled")

    def close(self) -> None:
        self.closed = True
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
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
