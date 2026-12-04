from __future__ import annotations

import threading

from cloudgpu.dashboard import (
    DashboardService,
    format_free,
    format_price,
    snapshot_rows,
)


def render_tui(state, *, width, height, config_path) -> list:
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
        "",
        f"{'TARGET':<16} {'PLATFORM':<10} {'GPU':<24} "
        f"{'REGION':<12} {'FREE':>7} {'PRICE':>8} {'VRAM':>6}",
        "-" * min(width, 90),
    ]

    rows = snapshot_rows(snapshot)
    if not snapshot:
        lines.append("等待第一次刷新...")
    elif not rows:
        lines.append("没有符合条件的空闲资源")
    else:
        lines.extend(_row_line(row) for row in rows)

    if snapshot and snapshot.errors:
        lines.append("")
        lines.append("错误:")
        lines.extend(
            f"  {error.target} ({error.platform}): {error.error}"
            for error in snapshot.errors[:3]
        )

    if state.last_error:
        lines.append("")
        lines.append(f"刷新失败: {state.last_error}")

    if len(lines) > height:
        visible = max(0, height - 1)
        lines = lines[:visible] + [
            f"... 还有 {len(lines) - visible} 行"
        ]
    return [line[:width] for line in lines]


def _row_line(row) -> str:
    vram = (
        f"{row['gpu_memory_gb']}G"
        if row["gpu_memory_gb"] is not None
        else "-"
    )
    return (
        f"{row['target']:<16} {row['platform']:<10} "
        f"{row['gpu_model']:<24} "
        f"{(row['region'] or '-'):<12} "
        f"{format_free(row['free'], row['total']):>7} "
        f"{format_price(row['price_per_hour']):>8} "
        f"{vram:>6}"
    )


def run_tui(
    config,
    *,
    config_path=None,
    adapters=None,
    env=None,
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
    try:
        curses.wrapper(_loop, service, label)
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


def _loop(stdscr, service, label) -> None:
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
            width=width,
            height=height,
            config_path=label,
        )
        stdscr.erase()
        for index, line in enumerate(lines[:height]):
            try:
                stdscr.addstr(index, 0, line[: max(0, width - 1)])
            except curses.error:
                pass
        stdscr.refresh()
        try:
            key = stdscr.getch()
        except curses.error:
            key = -1
        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("r"), ord("R")):
            threading.Thread(
                target=service.refresh, daemon=True
            ).start()
        if key in (ord("p"), ord("P")):
            service.set_paused(
                not service.state().paused
            )
