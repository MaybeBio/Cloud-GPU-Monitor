import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cloudgpu.cli import main
from cloudgpu.dashboard import DashboardState
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import Snapshot, SnapshotError, SnapshotItem
from cloudgpu.tui import (
    TuiView,
    display_width,
    move_selection,
    pad_cells,
    render_screen,
    render_tui,
    run_tui,
    should_dismiss_help,
    truncate_cells,
)


def offer(price=2.5):
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=24,
        free=1,
        total=8,
        region="西北B区",
        machine_id="m-1",
        price_per_hour=price,
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


def state():
    snap = Snapshot(
        items=(SnapshotItem("a", offer()),),
        errors=(SnapshotError("b", "autodl", "缺少 token"),),
        checked_at="t",
        targets_ok=1,
        targets_total=2,
    )
    return DashboardState(
        snap, None, "a", "b", False
    )


def state_with_stale_target():
    from cloudgpu.snapshot import TargetStatus

    status = TargetStatus(
        "a",
        "autodl",
        False,
        "2026-12-04T12:00:00Z",
        last_success_at="2026-12-04T11:00:00Z",
        error_count=3,
        last_error="缺少 token",
        stale=True,
    )
    snap = Snapshot(
        items=(SnapshotItem("a", offer()),),
        errors=(),
        checked_at="t",
        targets_ok=0,
        targets_total=1,
        target_statuses=(status,),
    )
    return DashboardState(snap, None, "a", "b", False)


class RenderTests(unittest.TestCase):
    def test_normal(self):
        lines = render_tui(
            state(), width=120, height=30, config_path="/x"
        )
        text = "\n".join(lines)
        self.assertIn("RTX 4090", text)
        self.assertIn("1/8", text)
        self.assertIn("¥2.50", text)
        self.assertIn("缺少 token", text)

    def test_empty(self):
        lines = render_tui(
            DashboardState(), width=80, height=20, config_path="x"
        )
        self.assertIn("等待第一次刷新", "\n".join(lines))

    def test_narrow_and_short(self):
        lines = render_tui(
            state(), width=30, height=3, config_path="x"
        )
        self.assertLessEqual(len(lines), 3)
        self.assertTrue(all(len(line) <= 30 for line in lines))

    def test_paused_and_error_cap(self):
        snap = Snapshot(
            items=(SnapshotItem("a", offer()),),
            errors=tuple(
                SnapshotError(f"t{i}", "autodl", f"e{i}")
                for i in range(5)
            ),
            checked_at="t",
            targets_ok=0,
            targets_total=5,
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False, True),
            width=120,
            height=40,
            config_path="x",
        )
        text = "\n".join(lines)
        self.assertIn("已暂停", text)
        self.assertEqual(
            len(
                [
                    line for line in lines
                    if line.startswith("  t")
                ]
            ),
            3,
        )

    def test_tui_marks_stale_target_and_shows_health(self):
        lines = render_tui(
            state_with_stale_target(),
            width=150,
            height=30,
            config_path="x",
        )
        text = "\n".join(lines)
        self.assertIn("a!", text)
        self.assertIn("最后成功", text)
        self.assertIn("错误次数", text)
        self.assertIn("最近错误", text)

    def test_stale_text(self):
        snap = Snapshot(
            items=(SnapshotItem("a", offer()),),
            errors=(),
            checked_at="t",
            targets_ok=1,
            targets_total=1,
        )
        lines = render_tui(
            DashboardState(
                snap, None, "a", "b", False, False, "x", True
            ),
            width=100,
            height=20,
            config_path="x",
        )
        self.assertIn("数据已过期", "\n".join(lines))

    def test_total_none(self):
        item_offer = offer()
        item_offer = type(item_offer)(
            **{**item_offer.__dict__, "total": None}
        )
        snap = Snapshot(
            items=(SnapshotItem("a", item_offer),),
            errors=(),
            checked_at="t",
            targets_ok=1,
            targets_total=1,
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=100,
            height=20,
            config_path="x",
        )
        self.assertIn("1/?", "\n".join(lines))

    def test_price_none(self):
        snap = Snapshot(
            items=(SnapshotItem("a", offer(price=None)),),
            errors=(),
            checked_at="t",
            targets_ok=1,
            targets_total=1,
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=100,
            height=20,
            config_path="x",
        )
        self.assertIn("-", "\n".join(lines))


class TuiCliTests(unittest.TestCase):
    def test_missing_config_exit_two(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                ["tui", "--config", "/definitely/missing.json"]
            )
        self.assertEqual(code, 2)
        self.assertIn("错误", err.getvalue())

    def test_without_curses_exit_two(self):
        config = SimpleNamespace(
            interval=30, jitter=5, targets=()
        )
        with patch.dict(sys.modules, {"curses": None}):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = run_tui(config, config_path="x")
        self.assertEqual(code, 2)
        self.assertIn("curses", err.getvalue())


def make_offer(platform="autodl", model="RTX 4090", price=2.5,
               free=1, region="西北B区"):
    return GpuOffer(
        platform=platform,
        service_kind="machine",
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=24,
        free=free,
        total=8,
        region=region,
        machine_id="m-1",
        price_per_hour=price,
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


def rows():
    items = (
        SnapshotItem("a", make_offer(price=3.0, free=1)),
        SnapshotItem(
            "b",
            make_offer(
                platform="matpool",
                model="NVIDIA A100",
                price=1.0,
                free=5,
                region="13区",
            ),
        ),
        SnapshotItem(
            "c",
            make_offer(price=None, free=2, region="北京B区"),
        ),
    )
    snap = Snapshot(items, (), "t", 1, 1)
    from cloudgpu.dashboard import snapshot_rows

    return snapshot_rows(snap)


class ViewTests(unittest.TestCase):
    def test_display_width_and_truncate(self):
        self.assertEqual(display_width("西北B区"), 7)
        self.assertEqual(display_width("ABC"), 3)
        self.assertEqual(
            display_width(pad_cells("西北B区", 9)), 9
        )
        self.assertEqual(truncate_cells("西北B区", 5), "西北B")

    def test_filter(self):
        from cloudgpu.tui import filter_rows

        result = filter_rows(
            rows(),
            TuiView(
                platform="autodl", search="4090",
                min_free=1, max_price=4,
            ),
        )
        self.assertEqual([r["target"] for r in result], ["a"])

    def test_sort(self):
        from cloudgpu.tui import sort_rows

        asc = sort_rows(rows(), "price-asc")
        self.assertEqual(
            [r["price_per_hour"] for r in asc],
            [1.0, 3.0, None],
        )
        desc = sort_rows(rows(), "price-desc")
        self.assertEqual(
            [r["price_per_hour"] for r in desc],
            [3.0, 1.0, None],
        )
        free = sort_rows(rows(), "free-desc")
        self.assertEqual([r["free"] for r in free], [5, 2, 1])
        target = sort_rows(rows(), "target")
        self.assertEqual(
            [r["target"] for r in target], ["a", "b", "c"]
        )

    def test_sort_by_day_and_month(self):
        from cloudgpu.dashboard import snapshot_rows
        from cloudgpu.models import GpuOffer
        from cloudgpu.snapshot import Snapshot, SnapshotItem
        from dataclasses import replace

        def make(day, month):
            offer = replace(
                make_offer(),
                extra={
                    "price_plans": [
                        {"unit": "hour", "price": 2.0},
                        {"unit": "day", "price": day},
                        {"unit": "month", "price": month},
                    ]
                },
            )
            return SnapshotItem("a", offer)

        snap = Snapshot(
            (make(50, 1200), make(30, 900)),
            (),
            "t",
            1,
            1,
        )
        rows = snapshot_rows(snap)
        from cloudgpu.tui import sort_rows

        self.assertEqual(
            [r["extra"]["price_plans"][1]["price"]
             for r in sort_rows(rows, "day-asc")],
            [30, 50],
        )
        self.assertEqual(
            [r["extra"]["price_plans"][2]["price"]
             for r in sort_rows(rows, "month-desc")],
            [1200, 900],
        )

    def test_target_filter(self):
        from cloudgpu.tui import filter_rows

        result = filter_rows(rows(), TuiView(target="b"))
        self.assertEqual([r["target"] for r in result], ["b"])

    def test_help_dismiss_only_on_key(self):
        self.assertFalse(should_dismiss_help(True, -1, 999))
        self.assertTrue(should_dismiss_help(True, ord("x"), 999))
        self.assertFalse(should_dismiss_help(False, ord("x"), 999))

    def test_all_errors_visible(self):
        from cloudgpu.snapshot import SnapshotError

        snap = Snapshot(
            (),
            tuple(
                SnapshotError(f"t{i}", "autodl", f"e{i}")
                for i in range(3)
            ),
            "t",
            0,
            3,
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=120,
            height=24,
            config_path="x",
        )
        text = "\n".join(lines)
        for index in range(3):
            self.assertIn(f"e{index}", text)
        self.assertNotIn("还有", text)

    def test_visible_rows_clamps(self):
        from cloudgpu.tui import visible_rows

        view = TuiView(scroll=10, selected=2)
        window, start, total = visible_rows(rows(), view, 2)
        self.assertEqual(total, 3)
        self.assertEqual(start, 1)
        self.assertEqual(len(window), 2)
        self.assertEqual(view.scroll, 1)

    def test_two_pane_detail(self):
        from dataclasses import replace

        raw = state()
        item = raw.snapshot.items[0]
        offer = replace(
            item.offer,
            extra={
                "machine_alias": "288机",
                "rent_deadline": "2027-10-01",
                "price_plans": [
                    {"unit": "hour", "price": 1.98,
                     "original": 2.08, "member": 1.98},
                    {"unit": "month", "price": 1100.1,
                     "original": 1158.0, "member": 1100.1},
                ],
            },
        )
        snap = Snapshot(
            (SnapshotItem("a", offer),),
            (),
            "t",
            1,
            1,
        )
        lines = render_screen(
            DashboardState(snap, None, "a", "b", False),
            width=150,
            height=24,
            config_path="x",
        )
        text = "\n".join(lines.lines)
        self.assertIn("选中详情", text)
        self.assertIn("Target", text)
        self.assertIn("价格/时", text)
        self.assertIn("包月", text)
        self.assertIn("机器别名", text)

    def test_move_selection_scrolls(self):
        items = tuple(
            SnapshotItem(
                f"t{i}",
                make_offer(price=float(i + 1), free=1),
            )
            for i in range(10)
        )
        snap = Snapshot(items, (), "t", 1, 1)
        view = TuiView()
        from cloudgpu.dashboard import snapshot_rows

        rows = snapshot_rows(snap)
        move_selection(rows, view, 6, 5)
        self.assertEqual(view.selected, 6)
        self.assertEqual(view.scroll, 2)
        move_selection(rows, view, 100, 5)
        self.assertEqual(view.selected, 9)
        self.assertEqual(view.scroll, 5)

    def test_footer_lists_sort_keys(self):
        lines = render_tui(
            state(), width=150, height=30, config_path="x"
        )
        text = "\n".join(lines)
        for hint in (
            "1按量", "2包日", "3包周", "4包月",
            "s 排序", "? 帮助", "q 退出",
        ):
            self.assertIn(hint, text)

    def test_detail_disk_and_cuda_labels(self):
        item = replace(
            offer(),
            extra={
                "max_instance_disk_size": 50 * 1024**3,
                "max_data_disk_expand_size": 2881 * 1024**3,
                "highest_cuda_version": "13.2",
            },
        )
        snap = Snapshot(
            (SnapshotItem("a", item),), (), "t", 1, 1
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=150,
            height=30,
            config_path="x",
        )
        text = "\n".join(lines)
        self.assertIn("数据盘", text)
        self.assertIn("可扩容", text)
        self.assertIn("≤ 13.2", text)
        self.assertNotIn("系统盘", text)

    def test_price_columns_in_header(self):
        lines = render_tui(
            state(), width=120, height=20, config_path="x"
        )
        header = "\n".join(lines)
        for column in ("HOUR", "DAY", "WEEK", "MONTH"):
            self.assertIn(column, header)

    def test_help_overlay(self):
        lines = render_tui(
            state(),
            TuiView(help=True),
            width=80,
            height=20,
            config_path="x",
        )
        self.assertIn("按键帮助", "\n".join(lines))

    def test_render_scrolled_rows(self):
        items = tuple(
            SnapshotItem(
                f"t{i}",
                make_offer(price=float(i + 1), free=1),
            )
            for i in range(10)
        )
        snap = Snapshot(items, (), "t", 1, 1)
        view = TuiView(sort="price-asc", selected=6)
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            view,
            width=100,
            height=12,
            config_path="x",
        )
        self.assertIn("行 4-7 / 10", "\n".join(lines))


class TuiArgsTests(unittest.TestCase):
    def test_bad_sort_exits(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["tui", "--sort", "bad"])
        self.assertEqual(ctx.exception.code, 2)

    def test_negative_args_exit_two(self):
        import tempfile, json
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {"name": "m", "platform": "mornai"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for flag, value in (
                ("--min-free", "-1"),
                ("--max-price", "-1"),
            ):
                with self.subTest(flag=flag):
                    code = main(
                        [
                            "tui", "--config", str(path),
                            flag, value,
                        ]
                    )
                    self.assertEqual(code, 2)

    def test_initial_view(self):
        import tempfile, json
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {"name": "m", "platform": "mornai"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch(
                "cloudgpu.tui.run_tui", return_value=0
            ) as mocked:
                code = main(
                    [
                        "tui", "--config", str(path),
                        "--platform", "autodl",
                        "--target", "t1",
                        "--gpu", "4090",
                        "--min-free", "2",
                        "--max-price", "3",
                        "--sort", "free-desc",
                    ]
                )
        self.assertEqual(code, 0)
        view = mocked.call_args.kwargs["view"]
        self.assertEqual(view.platform, "autodl")
        self.assertEqual(view.target, "t1")
        self.assertEqual(view.search, "4090")
        self.assertEqual(view.min_free, 2)
        self.assertEqual(view.max_price, 3)
        self.assertEqual(view.sort, "free-desc")


class BmsDisplayTests(unittest.TestCase):
    def test_bms_month_price_and_fields(self):
        item = replace(
            offer(),
            service_kind="bms",
            price_per_hour=None,
            charge_type="monthly",
            total=None,
            extra={
                "price_per_month": 3999.0,
                "gpu_num": 8,
                "disk": "SSD 960G",
                "nic": "25G *2",
                "channel": "gic",
                "price_plans": [{
                    "unit": "month",
                    "price": 3999.0,
                    "original": 3999.0,
                    "member": None,
                    "scope": "machine",
                    "raw": {},
                }],
            },
        )
        snap = Snapshot(
            (SnapshotItem("a", item),), (), "t", 1, 1
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=150,
            height=30,
            config_path="x",
        )
        text = "\n".join(lines)
        self.assertIn("¥3999.00", text)
        self.assertIn("整机月价", text)
        self.assertIn("整机 GPU", text)
        self.assertIn("网卡", text)
        self.assertIn("渠道", text)


class AutoDLBalanceTuiTests(unittest.TestCase):
    def test_header_shows_balance_warning(self):
        current = state()
        with_balance = DashboardState(
            current.snapshot,
            current.last_error,
            current.last_started_at,
            current.last_finished_at,
            current.refreshing,
            current.paused,
            current.last_success_at,
            current.stale,
            {"assets": 12.345, "voucher": 0, "min": 20, "low": True},
            (object(), object()),
            None,
        )
        lines = render_tui(
            with_balance, width=150, height=30, config_path="x"
        )
        text = "\n".join(lines)
        self.assertIn("AutoDL ¥12.35", text)
        self.assertIn("⚠", text)
        self.assertIn("到期 2", text)


class GpuShareDetailTests(unittest.TestCase):
    def test_hardware_fields_are_shown(self):
        item = replace(
            offer(),
            platform="gpushare",
            extra={
                "cpu_cores": 72,
                "physical_cpu_num": 36,
                "memory_total_gb": 251.5,
                "ram_per_gpu_gb": 31.4,
                "disk_gb": 7148.0,
                "disk_type": "nvme",
                "driver_version": "550.163.01",
                "gpu_toolkit_version": "12.4",
                "os_name": "ubuntu 22.04",
                "net_upload_mbps": 200.0,
                "net_download_mbps": 600.0,
                "min_cuda_version": "8.0",
            },
        )
        snap = Snapshot(
            (SnapshotItem("a", item),), (), "t", 1, 1
        )
        lines = render_tui(
            DashboardState(snap, None, "a", "b", False),
            width=150,
            height=30,
            config_path="x",
        )
        text = "\n".join(lines)
        for label in ("总内存", "物理核", "系统", "网络", "最低 CUDA"):
            self.assertIn(label, text)
