from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass

from cloudgpu.dashboard import (
    DashboardService,
    format_free,
    format_price,
    snapshot_rows,
)

SORTS = ("price-asc", "price-desc", "free-desc", "target")


@dataclass
class TuiView:
    platform: object = None
    target: object = None
    search: str = ""
    min_free: int = 0
    max_price: object = None
    sort: str = "price-asc"
    scroll: int = 0
    help: bool = False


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


def sort_rows(rows, key: str) -> list:
    result = list(rows)

    def price_asc(row):
        value = row["price_per_hour"]
        return (
            value is None,
            value if value is not None else 0,
            row["target"],
            row["gpu_model"],
        )

    def price_desc(row):
        value = row["price_per_hour"]
        return (
            value is None,
            -(value if value is not None else 0),
            row["target"],
            row["gpu_model"],
        )

    if key == "price-desc":
        result.sort(key=price_desc)
    elif key == "free-desc":
        result.sort(
            key=lambda row: (
                -row["free"],
                row["target"],
                row["gpu_model"],
            )
        )
    elif key == "target":
        result.sort(
            key=lambda row: (
                row["target"],
                row["platform"],
                row["gpu_model"],
            )
        )
    else:
        result.sort(key=price_asc)
    return result


def visible_rows(rows, view: TuiView, height: int):
    total = len(rows)
    height = max(1, height)
    max_scroll = max(0, total - height)
    scroll = min(max(0, view.scroll), max_scroll)
    view.scroll = scroll
    return rows[scroll : scroll + height], scroll, total


def table_height(height: int, state) -> int:
    snapshot = state.snapshot
    errors = len(snapshot.errors) if snapshot else 0
    reserved = 4 + 2 + 1
    if errors:
        reserved += 2 + min(3, errors)
    if state.last_error:
        reserved += 2
    return max(1, height - reserved)


def render_tui(
    state, view=None, *, width, height, config_path
) -> list:
    view = view or TuiView()
    if width < 20:
        width = 20
    snapshot = state.snapshot
    error_count = len(snapshot.errors) if snapshot else 0
    ok = snapshot.targets_ok if snapshot else 0
    total = snapshot.targets_total if snapshot else 0
    finished = state.last_finished_at or "-"
    status = (
        "已暂停" if state.paused
        else "数据已过期" if state.stale
        else ("刷新中" if state.refreshing else "")
    )
    lines = [
        f"cloudgpu  {config_path}",
        f"更新 {finished}  target {ok}/{total}  "
        f"错误 {error_count}  {status}".rstrip(),
        f"筛选 平台={view.platform or '-'} "
        f"target={view.target or '-'} "
        f"搜索={view.search or '-'} "
        f"min={view.min_free} "
        f"max={view.max_price if view.max_price is not None else '-'} "
        f"排序={view.sort}",
        "",
    ]

    if view.help:
        lines.extend(_help_lines())
        return _finish(lines, width, height)

    lines.extend(
        [
            _header_line(),
            "-" * min(width, 90),
        ]
    )

    if not snapshot:
        lines.append("等待第一次刷新...")
        lines.append("行 0/0")
    else:
        rows = sort_rows(
            filter_rows(snapshot_rows(snapshot), view),
            view.sort,
        )
        window, start, count = visible_rows(
            rows, view, table_height(height, state)
        )
        if not rows:
            lines.append("没有符合条件的空闲资源")
        else:
            lines.extend(_row_line(row) for row in window)
        lines.append(
            f"行 {start + 1 if window else 0}-"
            f"{start + len(window)} / {count}"
        )

    if snapshot and snapshot.errors:
        lines.append("")
        lines.append("错误:")
        lines.extend(
            f"  {pad_cells(error.target, 16)} "
            f"({error.platform}): {error.error}"
            for error in snapshot.errors[:3]
        )
    if state.last_error:
        lines.append("")
        lines.append(f"刷新失败: {state.last_error}")
    return _finish(lines, width, height)


def _header_line() -> str:
    return (
        f"{pad_cells('TARGET', 16)} "
        f"{pad_cells('PLATFORM', 10)} "
        f"{pad_cells('GPU', 24)} "
        f"{pad_cells('REGION', 12)} "
        f"{pad_cells('FREE', 7, 'right')} "
        f"{pad_cells('PRICE', 8, 'right')} "
        f"{pad_cells('VRAM', 6, 'right')}"
    )


def _row_line(row) -> str:
    vram = (
        f"{row['gpu_memory_gb']}G"
        if row["gpu_memory_gb"] is not None
        else "-"
    )
    return (
        f"{pad_cells(row['target'], 16)} "
        f"{pad_cells(row['platform'], 10)} "
        f"{pad_cells(row['gpu_model'], 24)} "
        f"{pad_cells(row['region'] or '-', 12)} "
        f"{pad_cells(format_free(row['free'], row['total']), 7, 'right')} "
        f"{pad_cells(format_price(row['price_per_hour']), 8, 'right')} "
        f"{pad_cells(vram, 6, 'right')}"
    )


def _help_lines() -> list:
    return [
        "按键帮助",
        "  q 退出        r 立即刷新      p 暂停/恢复",
        "  s 切换排序    / 搜索型号/地区   c 清空筛选",
        "  f 平台筛选    t target 筛选",
        "  ↑/↓ 滚动      PgUp/PgDn 翻页   Home/End 顶部/底部",
        "  ? 关闭帮助",
    ]


def _finish(lines, width, height) -> list:
    lines = [truncate_cells(line, width) for line in lines]
    if len(lines) > height:
        visible = max(0, height - 1)
        lines = lines[:visible] + [
            f"... 还有 {len(lines) - visible} 行"
        ]
    return lines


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
    while True:
        height, width = stdscr.getmaxyx()
        lines = render_tui(
            service.state(),
            view,
            width=width,
            height=height,
            config_path=label,
        )
        stdscr.erase()
        for index, line in enumerate(lines[:height]):
            try:
                stdscr.addstr(
                    index, 0, line[: max(0, width - 1)]
                )
            except curses.error:
                pass
        stdscr.refresh()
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
        if key in (ord("r"), ord("R")):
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
            view.scroll = 0
        elif key in (ord("c"), ord("C")):
            view.platform = None
            view.target = None
            view.search = ""
            view.min_free = 0
            view.max_price = None
            view.scroll = 0
        elif key in (ord("f"), ord("F")):
            _cycle_choice(
                view, "platform", _platforms(service)
            )
        elif key in (ord("t"), ord("T")):
            _cycle_choice(
                view, "target", _targets(service)
            )
        elif key in (ord("/"),):
            result = _prompt(
                stdscr, "搜索: ", view.search
            )
            if result is not None:
                view.search = result
                view.scroll = 0
        elif key in (ord("?"),):
            view.help = True
        elif key in (
            curses.KEY_UP,
            curses.KEY_DOWN,
            curses.KEY_PPAGE,
            curses.KEY_NPAGE,
            curses.KEY_HOME,
            curses.KEY_END,
        ):
            _scroll(service, view, key, height)


def should_dismiss_help(
    help_open, key, resize_key
) -> bool:
    return (
        help_open
        and key != -1
        and key != resize_key
    )


def _platforms(service) -> list:
    snapshot = service.state().snapshot
    if snapshot is None:
        return []
    return sorted(
        {
            item.offer.platform
            for item in snapshot.items
        }
    )


def _targets(service) -> list:
    snapshot = service.state().snapshot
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
    view.scroll = 0


def _scroll(service, view, key, height) -> None:
    import curses

    state = service.state()
    snapshot = state.snapshot
    rows = []
    if snapshot is not None:
        rows = sort_rows(
            filter_rows(snapshot_rows(snapshot), view),
            view.sort,
        )
    visible = table_height(height, state)
    max_scroll = max(0, len(rows) - visible)
    if key == curses.KEY_UP:
        view.scroll -= 1
    elif key == curses.KEY_DOWN:
        view.scroll += 1
    elif key == curses.KEY_PPAGE:
        view.scroll -= visible
    elif key == curses.KEY_NPAGE:
        view.scroll += visible
    elif key == curses.KEY_HOME:
        view.scroll = 0
    elif key == curses.KEY_END:
        view.scroll = max_scroll
    view.scroll = min(max(0, view.scroll), max_scroll)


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
