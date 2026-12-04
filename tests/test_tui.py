import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cloudgpu.cli import main
from cloudgpu.dashboard import DashboardState
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import Snapshot, SnapshotError, SnapshotItem
from cloudgpu.tui import render_tui, run_tui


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
