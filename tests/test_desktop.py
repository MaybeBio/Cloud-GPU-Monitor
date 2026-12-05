import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cloudgpu.cli import main
from cloudgpu.dashboard import DashboardState
from cloudgpu.desktop import (
    desktop_detail_lines,
    desktop_error_lines,
    desktop_rows,
    desktop_status,
    main as desktop_main,
)
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import Snapshot, SnapshotItem
from cloudgpu.dashboard import snapshot_rows


def state(price=2.5):
    offer = GpuOffer(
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
    snap = Snapshot(
        (SnapshotItem("a", offer),),
        (),
        "t",
        1,
        1,
    )
    return DashboardState(snap, None, "a", "b", False)


class DesktopRowsTests(unittest.TestCase):
    def test_rows(self):
        rows = desktop_rows(state())
        self.assertEqual(
            rows[0],
            (
                "a",
                "autodl",
                "RTX 4090",
                "西北B区",
                "1/8",
                "¥2.50",
                "-",
                "正常",
                "24G",
            ),
        )

    def test_empty(self):
        self.assertEqual(desktop_rows(DashboardState()), [])

    def test_price_none(self):
        rows = desktop_rows(state(price=None))
        self.assertEqual(rows[0][5], "-")

    def test_bms_month_price_and_detail(self):
        from dataclasses import replace

        current = state()
        offer = replace(
            current.snapshot.items[0].offer,
            service_kind="bms",
            price_per_hour=None,
            charge_type="monthly",
            extra={
                "price_per_month": 3999.0,
                "gpu_num": 8,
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
            (SnapshotItem("a", offer),), (), "t", 1, 1
        )
        rows = desktop_rows(DashboardState(snap, None, "a", "b", False))
        self.assertEqual(rows[0][5], "-")
        self.assertEqual(rows[0][6], "¥3999.00")
        text = "\n".join(
            desktop_detail_lines(
                snap.items[0], snapshot_rows(snap)[0]
            )
        )
        self.assertIn("整机月价", text)
        self.assertIn("网卡", text)

    def test_error_lines(self):
        current = state()
        lines = desktop_error_lines(
            DashboardState(
                current.snapshot, "boom", "a", "b", False
            )
        )
        self.assertEqual(lines, ["刷新失败: boom"])

    def test_stale_status(self):
        current = state()
        stale = DashboardState(
            current.snapshot,
            current.last_error,
            current.last_started_at,
            current.last_finished_at,
            current.refreshing,
            current.paused,
            current.last_success_at,
            True,
        )
        self.assertIn("数据已过期", desktop_status(stale))


class DesktopMainTests(unittest.TestCase):
    def test_without_tkinter_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("{}", encoding="utf-8")
            with patch.dict(sys.modules, {"tkinter": None}):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = desktop_main(
                        ["--config", str(path)]
                    )
        self.assertEqual(code, 2)
        self.assertIn("tkinter", err.getvalue())

    def test_missing_config_no_picker(self):
        with patch(
            "cloudgpu.desktop._pick_config", return_value=None
        ):
            code = desktop_main(
                ["--config", "/definitely/missing.json"]
            )
        self.assertEqual(code, 2)

    def test_cli_dispatch(self):
        with patch(
            "cloudgpu.desktop.main", return_value=0
        ) as mocked:
            code = main(
                ["desktop", "--config", "x.json"]
            )
        self.assertEqual(code, 0)
        mocked.assert_called_once_with(
            ["--config", "x.json"]
        )
