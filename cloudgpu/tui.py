from __future__ import annotations

import threading
import unicodedata
import webbrowser
from dataclasses import dataclass

from cloudgpu.dashboard import (
    DashboardService,
    format_free,
    format_price,
    snapshot_rows,
)
from cloudgpu.timefmt import format_cst

SORTS = (
    "hour-asc", "hour-desc", "day-asc", "day-desc",
    "week-asc", "week-desc", "month-asc", "month-desc",
    "free-desc", "target",
)
TWO_PANE_MIN_WIDTH = 150
LEFT_PANE_WIDTH = 120
HEADER_HEIGHT = 4
TABLE_HEADER_HEIGHT = 2
FOOTER_HEIGHT = 2


@dataclass
class TuiView:
    platform: object = None
    target: object = None
    search: str = ""
    min_free: int = 0
    max_price: object = None
    sort: str = "hour-asc"
    scroll: int = 0
    selected: int = 0
    help: bool = False


@dataclass
class Screen:
    lines: list
    styles: list
    table_top: int = 0
    visible_start: int = 0
    visible_count: int = 0
    selected_line: object = None


def cell_width(char: str) -> int:
    if unicodedata.combining(char):
        return 0
    if unicodedata.category(char) in ("Mn", "Me", "Cf"):
        return 0
    if unicodedata.east_asian_width(char) in ("W", "F"):
        return 2
    return 1


def display_width(text: str) -> int:
    return sum(cell_width(char) for char in text)


def truncate_cells(text: str, width: int) -> str:
    if width <= 0:
        return ""
    result = []
    used = 0
    for char in text:
        size = cell_width(char)
        if used + size > width:
            break
        result.append(char)
        used += size
    return "".join(result)


def pad_cells(text: str, width: int, align: str = "left") -> str:
    text = truncate_cells(text, width)
    padding = max(0, width - display_width(text))
    if align == "right":
        return " " * padding + text
    if align == "center":
        left = padding // 2
        return " " * left + text + " " * (padding - left)
    return text + " " * padding


def filter_rows(rows, view: TuiView) -> list:
    search = view.search.strip().casefold()
    result = []
    for row in rows:
        if view.platform and row["platform"] != view.platform:
            continue
        if view.target and row["target"] != view.target:
            continue
        if search:
            haystack = (
                f"{row['gpu_model']} {row['region'] or ''}"
            ).casefold()
            if search not in haystack:
                continue
        if row["free"] < view.min_free:
            continue
        if view.max_price is not None:
            if (
                row["price_per_hour"] is None
                or row["price_per_hour"] > view.max_price
            ):
                continue
        result.append(row)
    return result


def plan_price(row, unit: str):
    plans = (row.get("extra") or {}).get("price_plans") or []
    for plan in plans:
        if plan.get("unit") == unit:
            return plan.get("price")
    if unit == "hour":
        return row.get("price_per_hour")
    return None


def sort_rows(rows, key: str) -> list:
    result = list(rows)
    aliases = {
        "price-asc": "hour-asc",
        "price-desc": "hour-desc",
    }
    key = aliases.get(key, key)
    if key in ("free-desc", "target"):
        if key == "free-desc":
            result.sort(
                key=lambda row: (
                    -row["free"],
                    row["target"],
                    row["gpu_model"],
                )
            )
        else:
            result.sort(
                key=lambda row: (
                    row["target"],
                    row["platform"],
                    row["gpu_model"],
                )
            )
        return result
    unit, _, direction = key.partition("-")
    if unit not in ("hour", "day", "week", "month"):
        unit, direction = "hour", "asc"

    def price_key(row):
        value = plan_price(row, unit)
        ordered = (
            value if value is not None else 0
        )
        if direction == "desc":
            ordered = -ordered
        return (
            value is None,
            ordered,
            row["target"],
            row["gpu_model"],
        )

    result.sort(key=price_key)
    return result


def current_rows(state, view: TuiView) -> list:
    if state.snapshot is None:
        return []
    return sort_rows(
        filter_rows(snapshot_rows(state.snapshot), view),
        view.sort,
    )


def visible_rows(rows, view: TuiView, height: int):
    total = len(rows)
    height = max(1, height)
    if total:
        view.selected = min(
            max(0, view.selected), total - 1
        )
    else:
        view.selected = 0
    if view.selected < view.scroll:
        view.scroll = view.selected
    elif view.selected >= view.scroll + height:
        view.scroll = view.selected - height + 1
    max_scroll = max(0, total - height)
    view.scroll = min(max(0, view.scroll), max_scroll)
    return (
        rows[view.scroll : view.scroll + height],
        view.scroll,
        total,
    )


def table_height(height: int, state) -> int:
    snapshot = state.snapshot
    errors = len(snapshot.errors) if snapshot else 0
    reserved = (
        HEADER_HEIGHT
        + TABLE_HEADER_HEIGHT
        + FOOTER_HEIGHT
    )
    if errors:
        reserved += 2 + min(3, errors)
    if state.last_error:
        reserved += 2
    return max(1, height - reserved)


def move_selection(rows, view: TuiView, delta: int, height: int) -> None:
    total = len(rows)
    if not total:
        view.selected = 0
        view.scroll = 0
        return
    view.selected = min(
        max(0, view.selected + delta), total - 1
    )
    visible_rows(rows, view, height)


def selected_row(rows, view: TuiView):
    if not rows:
        return None
    index = min(max(0, view.selected), len(rows) - 1)
    return rows[index]


def render_screen(
    state, view=None, *, width, height, config_path
) -> Screen:
    view = view or TuiView()
    width = max(20, width)
    snapshot = state.snapshot
    rows = current_rows(state, view)
    header = _header_lines(state, view, config_path)
    data_height = table_height(height, state)

    if view.help:
        footer = _footer_lines(
            state, view, rows, data_height, width
        )
        body = [
            (line, "help") for line in _help_lines()
        ]
        lines = [
            (text, style) for text, style in header
        ] + [("", "blank")] + body + [
            (line, "footer") for line in footer
        ]
        return _screen(lines, width, height)

    two_pane = (
        width >= TWO_PANE_MIN_WIDTH
        and height >= HEADER_HEIGHT + 8
    )
    left_width = LEFT_PANE_WIDTH if two_pane else width
    right_width = (
        width - left_width - 3 if two_pane else 0
    )

    window, start, total = visible_rows(
        rows, view, data_height
    )
    footer = _footer_lines(state, view, rows, data_height, width)
    table = [
        (_table_header(left_width), "table_header"),
        ("─" * min(left_width, 120), "border"),
    ]
    if snapshot is None:
        table.append(("等待第一次刷新...", "muted"))
    elif not rows:
        table.append(("没有符合条件的空闲资源", "muted"))
    else:
        for offset, row in enumerate(window):
            index = start + offset
            table.append(
                (
                    _row_line(
                        row,
                        left_width,
                        selected=index == view.selected,
                    ),
                    "selected"
                    if index == view.selected
                    else "row",
                )
            )

    selected = selected_row(rows, view)
    if two_pane:
        detail = _detail_lines(selected, right_width)
        body = []
        for index in range(max(len(table), len(detail))):
            left = (
                table[index]
                if index < len(table)
                else ("", "row")
            )
            right = (
                detail[index]
                if index < len(detail)
                else ("", "detail")
            )
            style = (
                "selected"
                if left[1] == "selected"
                else (
                    "detail_title"
                    if right[1] == "detail_title"
                    else right[1]
                    if right[1] in ("help", "error")
                    else left[1]
                )
            )
            body.append(
                (
                    pad_cells(left[0], left_width)
                    + " │ "
                    + pad_cells(right[0], right_width),
                    style,
                )
            )
    else:
        body = table

    # 详情可能比表格长；截断到表格高度，保证底部按键栏始终可见。
    body = body[: data_height + TABLE_HEADER_HEIGHT]

    lines = (
        [(text, style) for text, style in header]
        + body
        + [(line, "footer") for line in footer]
        + _error_lines(state)
    )
    selected_line = None
    if window and not two_pane:
        selected_line = (
            len(header)
            + TABLE_HEADER_HEIGHT
            + (view.selected - start)
        )
    return _screen(
        lines,
        width,
        height,
        table_top=len(header) + TABLE_HEADER_HEIGHT,
        visible_start=start,
        visible_count=len(window),
        selected_line=selected_line,
    )


def render_tui(
    state, view=None, *, width, height, config_path
) -> list:
    return render_screen(
        state,
        view,
        width=width,
        height=height,
        config_path=config_path,
    ).lines


def _header_lines(state, view, config_path):
    snapshot = state.snapshot
    ok = snapshot.targets_ok if snapshot else 0
    total = snapshot.targets_total if snapshot else 0
    errors = len(snapshot.errors) if snapshot else 0
    finished = format_cst(state.last_finished_at)
    if state.paused:
        status, style = "已暂停", "status_stale"
    elif state.stale:
        status, style = "数据已过期", "status_error"
    elif state.refreshing:
        status, style = "刷新中", "status"
    elif not snapshot:
        status, style = "等待数据", "status"
    elif ok == 0 and total:
        status, style = "监控失败", "status_error"
    else:
        status, style = "正常", "status"
    extra = ""
    balance = state.autodl_balance
    if balance:
        extra += f"   AutoDL ¥{balance['assets']:.2f}"
        if balance.get("low"):
            extra += " ⚠"
    expiry = state.autodl_expiry or ()
    if expiry:
        extra += f"   到期 {len(expiry)}"
    if state.autodl_error:
        extra += "   余额未知"
    return [
        (f" cloudgpu  {config_path}", "title"),
        (
            f" 更新 {finished}   target {ok}/{total}   "
            f"错误 {errors}   {status}{extra}",
            style,
        ),
        (
            " 筛选 "
            f"平台={view.platform or '全部'}  "
            f"target={view.target or '全部'}  "
            f"搜索={view.search or '无'}  "
            f"min={view.min_free}  "
            f"max={view.max_price if view.max_price is not None else '-'}  "
            f"排序={view.sort}",
            "filter",
        ),
        ("", "blank"),
    ]


def _table_header(width: int) -> str:
    gpu_width = _gpu_width(width)
    return (
        "  "
        f"{pad_cells('TARGET', 14)} "
        f"{pad_cells('PLATFORM', 10)} "
        f"{pad_cells('GPU', gpu_width)} "
        f"{pad_cells('REGION', 10)} "
        f"{pad_cells('FREE', 7, 'right')} "
        f"{pad_cells('HOUR', 8, 'right')} "
        f"{pad_cells('DAY', 8, 'right')} "
        f"{pad_cells('WEEK', 8, 'right')} "
        f"{pad_cells('MONTH', 8, 'right')} "
        f"{pad_cells('VRAM', 5, 'right')}"
    )


def _gpu_width(width: int) -> int:
    return max(10, width - 90)


def _target_text(row) -> str:
    target = row["target"]
    status = row.get("target_status") or {}
    if status and (
        status.get("stale")
        or (status.get("error_count") or 0) > 0
    ):
        return f"{target}!"
    return target


def _row_line(row, width: int, *, selected: bool) -> str:
    vram = (
        f"{row['gpu_memory_gb']}G"
        if row["gpu_memory_gb"] is not None
        else "-"
    )
    marker = "> " if selected else "  "
    return (
        marker
        + f"{pad_cells(_target_text(row), 14)} "
        f"{pad_cells(row['platform'], 10)} "
        f"{pad_cells(row['gpu_model'], _gpu_width(width))} "
        f"{pad_cells(row['region'] or '-', 10)} "
        f"{pad_cells(format_free(row['free'], row['total']), 7, 'right')} "
        f"{pad_cells(format_price(plan_price(row, 'hour')), 8, 'right')} "
        f"{pad_cells(format_price(plan_price(row, 'day')), 8, 'right')} "
        f"{pad_cells(format_price(plan_price(row, 'week')), 8, 'right')} "
        f"{pad_cells(format_price(plan_price(row, 'month')), 8, 'right')} "
        f"{pad_cells(vram, 5, 'right')}"
    )


def _detail_lines(row, width: int) -> list:
    lines = [("选中详情", "detail_title")]
    if row is None:
        lines.append(("没有选中项", "muted"))
        return lines
    extra = row.get("extra") or {}
    pairs = [
        ("Target", row["target"]),
        ("平台", row["platform"]),
        ("类型", row.get("service_kind") or "-"),
        ("型号", row["gpu_model"]),
        ("地区", row["region"] or "-"),
        ("空闲", format_free(row["free"], row["total"])),
        ("价格/时", format_price(row["price_per_hour"])),
        (
            "显存",
            f"{row['gpu_memory_gb']}G"
            if row["gpu_memory_gb"] is not None
            else "-",
        ),
        ("机器", row["machine_id"] or "-"),
    ]
    status = row.get("target_status")
    if status:
        pairs.extend(
            [
                (
                    "最后成功",
                    format_cst(status.get("last_success_at")),
                ),
                (
                    "错误次数",
                    str(status.get("error_count") or 0),
                ),
                (
                    "最近错误",
                    status.get("last_error") or "-",
                ),
            ]
        )
    if extra.get("machine_alias"):
        pairs.append(("机器别名", str(extra["machine_alias"])))
    if extra.get("rent_deadline"):
        pairs.append(
            (
                "可租至",
                format_cst(extra["rent_deadline"]),
            )
        )
    tags = _tag_text(extra.get("machine_tags"))
    if tags:
        pairs.append(("标签", tags))
    if extra.get("cpu_name"):
        pairs.append(("CPU", str(extra["cpu_name"])))
    for key, label in (
        ("cpu_per_gpu", "每卡 CPU"),
        ("cpu_core_num", "CPU 核数"),
        ("cpu_cores", "CPU 核数"),
    ):
        if extra.get(key) is not None:
            pairs.append((label, f"{extra[key]} 核"))
            break
    if extra.get("mem_per_gpu") is not None:
        pairs.append(
            ("每卡内存", _gb_from_bytes(extra["mem_per_gpu"]))
        )
    if extra.get("memory_gb") is not None:
        pairs.append(("内存", f"{extra['memory_gb']}G"))
    if extra.get("ram_per_gpu_gb") is not None:
        pairs.append(
            ("每卡内存", f"{extra['ram_per_gpu_gb']}G")
        )
    if extra.get("memory_total_gb") is not None:
        pairs.append(("总内存", f"{extra['memory_total_gb']}G"))
    if extra.get("physical_cpu_num") is not None:
        pairs.append(("物理核", f"{extra['physical_cpu_num']} 核"))
    if extra.get("os_name"):
        pairs.append(("系统", str(extra["os_name"])))
    if extra.get("net_upload_mbps") is not None or extra.get(
        "net_download_mbps"
    ) is not None:
        up = extra.get("net_upload_mbps")
        down = extra.get("net_download_mbps")
        pairs.append(
            (
                "网络",
                f"上行 {up if up is not None else '-'} Mbps / "
                f"下行 {down if down is not None else '-'} Mbps",
            )
        )
    if extra.get("min_cuda_version"):
        pairs.append(
            ("最低 CUDA", str(extra["min_cuda_version"]))
        )
    base = extra.get("machine_base_info")
    if isinstance(base, dict):
        if base.get("memory") is not None:
            pairs.append(
                ("总内存", _gb_from_bytes(base["memory"]))
            )
        if base.get("disk_size") is not None:
            pairs.append(
                ("磁盘", _gb_from_bytes(base["disk_size"]))
            )
        if base.get("os_name"):
            pairs.append(("系统", str(base["os_name"])))
    if extra.get("max_instance_disk_size") is not None:
        pairs.append(
            (
                "数据盘",
                _gb_from_bytes(extra["max_instance_disk_size"]),
            )
        )
    if extra.get("max_data_disk_expand_size") is not None:
        pairs.append(
            (
                "可扩容",
                _gb_from_bytes(
                    extra["max_data_disk_expand_size"]
                ),
            )
        )
    if extra.get("disk_gb") is not None:
        pairs.append(("磁盘", f"{extra['disk_gb']}G"))
    if extra.get("price_per_month") is not None:
        pairs.append(
            (
                "整机月价",
                format_price(extra["price_per_month"]),
            )
        )
    if extra.get("gpu_num") is not None:
        pairs.append(("整机 GPU", f"{extra['gpu_num']} 张"))
    if extra.get("disk"):
        pairs.append(("磁盘", str(extra["disk"])))
    if extra.get("nic"):
        pairs.append(("网卡", str(extra["nic"])))
    if extra.get("channel"):
        pairs.append(("渠道", str(extra["channel"])))
    if extra.get("label_name"):
        pairs.append(("规格", str(extra["label_name"])))
    if extra.get("disk_type"):
        pairs.append(("磁盘类型", str(extra["disk_type"])))
    if extra.get("driver_version") or extra.get("driver"):
        pairs.append(
            (
                "驱动",
                str(
                    extra.get("driver_version")
                    or extra.get("driver")
                ),
            )
        )
    if extra.get("highest_cuda_version") or extra.get("max_cuda"):
        cuda = str(
            extra.get("highest_cuda_version")
            or extra.get("max_cuda")
        )
        pairs.append(("CUDA", f"≤ {cuda}"))
    if extra.get("gpu_toolkit_version"):
        pairs.append(
            ("CUDA", str(extra["gpu_toolkit_version"]))
        )
    if extra.get("floating_point_hash_rate"):
        pairs.append(
            (
                "算力",
                str(extra["floating_point_hash_rate"]),
            )
        )
    for key, label in (
        ("gpu_used", "已用卡"),
        ("gpu_order_num", "已订卡"),
        ("binding_instance_num", "绑定实例"),
        ("max_instance_num", "实例上限"),
        ("health_status", "健康状态"),
        ("machine_source", "机器来源"),
        ("created_at", "创建时间"),
    ):
        if extra.get(key) is not None:
            value = str(extra[key])
            if key in ("created_at",):
                value = format_cst(value)
            pairs.append((label, value))
    updated = extra.get("update_at")
    if updated and not str(updated).startswith("0001-"):
        pairs.append(("更新时间", format_cst(updated)))
    if extra.get("on_line") is not None:
        online = {
            1: "在线",
            2: "在线",
            0: "离线",
        }.get(extra["on_line"], f"状态 {extra['on_line']}")
        pairs.append(("在线状态", online))
    expand = extra.get("disk_expand_price")
    if isinstance(expand, dict):
        parts = []
        for key, label in (
            ("daily_price", "日"),
            ("weekly_price", "周"),
            ("monthly_price", "月"),
        ):
            if expand.get(key) is not None:
                parts.append(
                    f"{label} ¥{expand[key]:.2f}"
                )
        if parts:
            pairs.append(("扩容存储", " / ".join(parts)))
    base = extra.get("machine_base_info")
    if isinstance(base, dict):
        if base.get("docker_version"):
            pairs.append(
                ("Docker", str(base["docker_version"]))
            )
        if base.get("kernel_version"):
            pairs.append(
                ("内核", str(base["kernel_version"]))
            )
        if base.get("nvidia_docker") is not None:
            pairs.append(
                ("NVIDIA-D", str(base["nvidia_docker"]))
            )
        if base.get("machine_feature"):
            pairs.append(
                ("机器特性", str(base["machine_feature"]))
            )
        if base.get("container_mem_cache_optimized") is not None:
            pairs.append(
                (
                    "缓存优化",
                    "是"
                    if base["container_mem_cache_optimized"]
                    else "否",
                )
            )
    if extra.get("tflops") is not None:
        pairs.append(("TFLOPS", str(extra["tflops"])))
    if extra.get("vm_type"):
        pairs.append(("虚拟化", str(extra["vm_type"])))
    if row.get("description"):
        pairs.append(("说明", str(row["description"])))
    for label, value in pairs:
        lines.append(
            (
                f"{pad_cells(label, 12)} {pad_cells(value, width - 13)}",
                "detail",
            )
        )
    plans = extra.get("price_plans") or []
    if plans:
        lines.append(("", "detail"))
        lines.append(("价格方案", "detail_title"))
        for plan in plans:
            unit = {
                "hour": "按量/时",
                "day": "包日",
                "week": "包周",
                "month": "包月",
                "year": "包年",
            }.get(plan.get("unit"), plan.get("unit", ""))
            text = f"{unit} ¥{plan.get('price', 0):.2f}"
            original = plan.get("original")
            if (
                original is not None
                and abs(original - plan.get("price", 0)) > 0.005
            ):
                text += f"（原价 ¥{original:.2f}）"
            member = plan.get("member")
            if (
                member is not None
                and abs(member - plan.get("price", 0)) > 0.005
            ):
                text += f"（会员 ¥{member:.2f}）"
            lines.append(
                (truncate_cells(text, width), "detail")
            )
    if row.get("url"):
        lines.append(("", "detail"))
        lines.append(("链接", "detail_title"))
        lines.append(
            (truncate_cells(row["url"], width), "detail")
        )
    return lines


def _gb_from_bytes(value) -> str:
    try:
        number = float(value) / 1024**3
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.0f}G"


def _tag_text(tags) -> str:
    if not isinstance(tags, list):
        return ""
    names = []
    for tag in tags:
        if isinstance(tag, dict):
            name = (
                tag.get("name")
                or tag.get("tag_name")
                or tag.get("label")
            )
            if name:
                names.append(str(name))
        elif isinstance(tag, str) and tag:
            names.append(tag)
    return " / ".join(names)


def _footer_lines(state, view, rows, data_height, width=999) -> list:
    snapshot = state.snapshot
    ok = snapshot.targets_ok if snapshot else 0
    total = snapshot.targets_total if snapshot else 0
    errors = len(snapshot.errors) if snapshot else 0
    start = view.scroll + 1 if rows else 0
    end = min(len(rows), view.scroll + data_height)
    status = (
        f" 行 {start}-{end} / {len(rows)}   "
        f"target {ok}/{total}   错误 {errors}   "
        f"排序 {view.sort}"
    )
    if width >= 120:
        keys = (
            " ↑↓ 选择  Enter 打开  / 搜索  "
            "1按量 2包日 3包周 4包月  s 排序  "
            "f 平台  t target  c 清除  p 暂停  r 刷新  "
            "? 帮助  q 退出"
        )
    else:
        keys = (
            " ↑↓ 选择  Enter 打开  / 搜索  1-4 价格排序  "
            "f/t 筛选  p 暂停  ? 帮助  q 退出"
        )
    return [status, keys]


def _error_lines(state) -> list:
    snapshot = state.snapshot
    lines = []
    if snapshot and snapshot.errors:
        lines.append(("", "blank"))
        lines.append(("错误:", "error"))
        lines.extend(
            (
                f"  {error.target} ({error.platform}): "
                f"{error.error}",
                "error",
            )
            for error in snapshot.errors[:3]
        )
    if state.last_error:
        lines.append(("", "blank"))
        lines.append(
            (f"刷新失败: {state.last_error}", "error")
        )
    return lines


def _help_lines() -> list:
    return [
        "按键帮助",
        "",
        "  q 退出                 r 立即刷新        p 暂停/恢复",
        "  ↑/↓ 选择               PgUp/PgDn 翻页     Home/End 顶部/底部",
        "  g/G 顶部/底部          Enter/o 打开链接",
        "  s 切换排序             1 按量 2 包日 3 包周 4 包月",
        "  / 搜索型号/地区",
        "  f 平台筛选             t target 筛选      c 清空筛选",
        "  ? 关闭帮助",
    ]


def _screen(
    lines,
    width,
    height,
    *,
    table_top=0,
    visible_start=0,
    visible_count=0,
    selected_line=None,
) -> Screen:
    output = []
    styles = []
    for text, style in lines:
        output.append(truncate_cells(text, width))
        styles.append(style)
    if len(output) > height:
        keep = max(0, height - 1)
        output = output[:keep] + [
            truncate_cells(
                f"... 还有 {len(output) - keep} 行", width
            )
        ]
        styles = styles[:keep] + ["muted"]
        if selected_line is not None and selected_line >= keep:
            selected_line = None
    return Screen(
        output,
        styles,
        table_top=table_top,
        visible_start=visible_start,
        visible_count=visible_count,
        selected_line=selected_line,
    )


def should_dismiss_help(
    help_open, key, resize_key
) -> bool:
    return (
        help_open
        and key != -1
        and key != resize_key
    )


def run_tui(
    config,
    *,
    config_path=None,
    adapters=None,
    env=None,
    view=None,
) -> int:
    try:
        import curses
    except ImportError:
        import sys

        print(
            "错误: 当前平台没有 curses，请使用 "
            "cloudgpu web 或桌面程序",
            file=sys.stderr,
        )
        return 2

    service = DashboardService(
        config, adapters=adapters, env=env
    )
    service.start()
    label = str(config_path) if config_path else "config"
    active_view = view or TuiView()
    try:
        curses.wrapper(_loop, service, label, active_view)
    except curses.error as exc:
        import sys

        print(
            f"错误: 无法启动终端界面: {exc}；"
            "请使用 cloudgpu web 或桌面程序",
            file=sys.stderr,
        )
        return 2
    finally:
        service.stop()
    return 0


def _loop(stdscr, service, label, view) -> None:
    import curses

    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.nodelay(True)
    stdscr.timeout(500)
    try:
        curses.mousemask(
            curses.ALL_MOUSE_EVENTS | curses.REPORT_MOUSE_POSITION
        )
        curses.mouseinterval(0)
    except curses.error:
        pass
    colors = _init_colors(curses)
    while True:
        height, width = stdscr.getmaxyx()
        state = service.state()
        screen = render_screen(
            state,
            view,
            width=width,
            height=height,
            config_path=label,
        )
        _draw_screen(stdscr, screen, colors)
        try:
            key = stdscr.getch()
        except curses.error:
            key = -1
        if should_dismiss_help(
            view.help, key, curses.KEY_RESIZE
        ):
            view.help = False
            continue
        if key in (ord("q"), ord("Q")):
            break
        rows = current_rows(state, view)
        visible = table_height(height, state)
        if key in (curses.KEY_UP, ord("k")):
            move_selection(rows, view, -1, visible)
        elif key in (curses.KEY_DOWN, ord("j")):
            move_selection(rows, view, 1, visible)
        elif key == curses.KEY_PPAGE:
            move_selection(rows, view, -visible, visible)
        elif key == curses.KEY_NPAGE:
            move_selection(rows, view, visible, visible)
        elif key in (curses.KEY_HOME, ord("g")):
            move_selection(rows, view, -len(rows), visible)
        elif key in (curses.KEY_END, ord("G")):
            move_selection(rows, view, len(rows), visible)
        elif key in (ord("r"), ord("R")):
            threading.Thread(
                target=service.refresh, daemon=True
            ).start()
        elif key in (ord("p"), ord("P")):
            service.set_paused(
                not service.state().paused
            )
        elif key in (ord("s"), ord("S")):
            index = (
                SORTS.index(view.sort)
                if view.sort in SORTS else 0
            )
            view.sort = SORTS[(index + 1) % len(SORTS)]
            view.selected = 0
            view.scroll = 0
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            view.sort = {
                ord("1"): "hour-asc",
                ord("2"): "day-asc",
                ord("3"): "week-asc",
                ord("4"): "month-asc",
            }[key]
            view.selected = 0
            view.scroll = 0
        elif key in (ord("c"), ord("C")):
            view.platform = None
            view.target = None
            view.search = ""
            view.min_free = 0
            view.max_price = None
            view.selected = 0
            view.scroll = 0
        elif key in (ord("f"), ord("F")):
            _cycle_choice(
                view, "platform", _platforms(state)
            )
        elif key in (ord("t"), ord("T")):
            _cycle_choice(
                view, "target", _targets(state)
            )
        elif key in (ord("/"),):
            result = _prompt(
                stdscr, "搜索: ", view.search
            )
            if result is not None:
                view.search = result
                view.selected = 0
                view.scroll = 0
        elif key in (ord("?"),):
            view.help = True
        elif key in (curses.KEY_ENTER, 10, 13, ord("o"), ord("O")):
            row = selected_row(rows, view)
            if row and row.get("url"):
                try:
                    webbrowser.open(row["url"])
                except Exception:
                    pass
        elif key == curses.KEY_MOUSE:
            _handle_mouse(
                stdscr, screen, view, rows, state
            )


def _draw_screen(stdscr, screen, colors) -> None:
    import curses

    height, width = stdscr.getmaxyx()
    stdscr.erase()
    for index, (line, style) in enumerate(
        zip(screen.lines, screen.styles)
    ):
        if index >= height:
            break
        attr = colors.get(
            style,
            curses.A_REVERSE
            if style == "selected"
            else curses.A_NORMAL,
        )
        try:
            stdscr.addstr(
                index, 0, line[: max(0, width - 1)], attr
            )
        except curses.error:
            pass
    stdscr.refresh()


def _init_colors(curses):
    colors = {}
    if not curses.has_colors():
        return colors
    try:
        curses.start_color()
        curses.use_default_colors()
        specs = {
            1: (curses.COLOR_CYAN, -1),
            2: (curses.COLOR_YELLOW, -1),
            3: (curses.COLOR_RED, -1),
            4: (curses.COLOR_BLUE, -1),
            5: (curses.COLOR_BLACK, curses.COLOR_CYAN),
            6: (curses.COLOR_MAGENTA, -1),
            7: (curses.COLOR_BLACK, curses.COLOR_BLUE),
        }
        for index, (fg, bg) in specs.items():
            curses.init_pair(index, fg, bg)
        colors = {
            "title": curses.color_pair(1) | curses.A_BOLD,
            "status": curses.color_pair(1),
            "status_stale": curses.color_pair(2) | curses.A_BOLD,
            "status_error": curses.color_pair(3) | curses.A_BOLD,
            "filter": curses.color_pair(4),
            "table_header": curses.color_pair(2) | curses.A_BOLD,
            "border": curses.color_pair(4),
            "selected": curses.color_pair(5) | curses.A_BOLD,
            "detail_title": curses.color_pair(2) | curses.A_BOLD,
            "detail": curses.A_NORMAL,
            "muted": curses.A_DIM,
            "footer": curses.color_pair(7),
            "error": curses.color_pair(3),
            "help": curses.A_NORMAL,
        }
    except curses.error:
        pass
    return colors


def _handle_mouse(stdscr, screen, view, rows, state):
    import curses

    try:
        _, mouse_x, mouse_y, _, bstate = curses.getmouse()
    except curses.error:
        return
    if not (
        bstate
        & (curses.BUTTON1_CLICKED | curses.BUTTON1_PRESSED)
    ):
        return
    offset = mouse_y - screen.table_top
    if not 0 <= offset < screen.visible_count:
        return
    index = screen.visible_start + offset
    if 0 <= index < len(rows):
        view.selected = index


def _platforms(state) -> list:
    snapshot = state.snapshot
    if snapshot is None:
        return []
    return sorted(
        {
            item.offer.platform
            for item in snapshot.items
        }
    )


def _targets(state) -> list:
    snapshot = state.snapshot
    if snapshot is None:
        return []
    return sorted({item.target for item in snapshot.items})


def _cycle_choice(view, field, values) -> None:
    choices = [None] + list(values)
    current = getattr(view, field)
    try:
        index = choices.index(current)
    except ValueError:
        index = 0
    setattr(view, field, choices[(index + 1) % len(choices)])
    view.selected = 0
    view.scroll = 0


def _prompt(stdscr, label, initial="") -> str:
    import curses

    text = list(initial)
    stdscr.nodelay(False)
    stdscr.timeout(-1)
    try:
        while True:
            height, width = stdscr.getmaxyx()
            prompt = label + "".join(text)
            stdscr.move(height - 1, 0)
            stdscr.clrtoeol()
            stdscr.addstr(
                height - 1,
                0,
                truncate_cells(prompt, max(0, width - 1)),
            )
            stdscr.refresh()
            try:
                key = stdscr.get_wch()
            except curses.error:
                continue
            if key in ("\n", "\r"):
                return "".join(text)
            if key == "\x1b":
                return None
            if key in ("\b", "\x7f", curses.KEY_BACKSPACE):
                if text:
                    text.pop()
            elif isinstance(key, str) and key.isprintable():
                text.append(key)
    finally:
        stdscr.nodelay(True)
        stdscr.timeout(500)
