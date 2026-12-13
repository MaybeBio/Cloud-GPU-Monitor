import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cloudgpu.cli import main
from cloudgpu.dashboard import DashboardState
from dataclasses import replace

from cloudgpu.desktop import (
    desktop_account_text,
    desktop_detail_lines,
    desktop_error_lines,
    desktop_health_lines,
    desktop_health_rows,
    desktop_machine_rows,
    desktop_records,
    desktop_rows,
    desktop_status,
    filter_desktop_records,
    load_desktop_prefs,
    machine_query_for,
    model_family,
    save_desktop_prefs,
    sort_desktop_records,
    main as desktop_main,
)
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import Snapshot, SnapshotItem, TargetStatus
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
                "RTX 4090 24G",
                "西北B区",
                "1/8",
                "¥2.50",
                "-",
                "-",
                "-",
                "正常",
                "24 GB",
            ),
        )

    def test_empty(self):
        self.assertEqual(desktop_rows(DashboardState()), [])

    def test_price_none(self):
        rows = desktop_rows(state(price=None))
        self.assertEqual(rows[0][6], "-")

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
        self.assertEqual(rows[0][6], "-")
        self.assertEqual(rows[0][9], "¥3999.00")
        text = "\n".join(
            desktop_detail_lines(
                snap.items[0], snapshot_rows(snap)[0]
            )
        )
        self.assertIn("整机月价", text)
        self.assertIn("网卡", text)

    def test_detail_lists_extra_fields_and_skips_secrets(self):
        current = state()
        offer = replace(
            current.snapshot.items[0].offer,
            extra={
                "cpu_name": "Xeon 8255C",
                "machine_alias": "4090-01",
                "rent_deadline": "2026-12-20T00:00:00Z",
                "raw": {"token": "secret"},
                "api_token": "secret",
            },
        )
        snap = Snapshot(
            (SnapshotItem("a", offer),), (), "t", 1, 1
        )
        text = "\n".join(
            desktop_detail_lines(
                snap.items[0], snapshot_rows(snap)[0]
            )
        )
        self.assertIn("CPU 型号: Xeon 8255C", text)
        self.assertIn("机器别名: 4090-01", text)
        self.assertIn("可租至: 2026-12-20 08:00:00 CST", text)
        self.assertNotIn("secret", text)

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


def make_offer(**changes):
    base = state().snapshot.items[0].offer
    if "gpu_model" in changes and "display_name" not in changes:
        changes["display_name"] = changes["gpu_model"]
    return replace(base, **changes)


def plans(**prices):
    return [
        {
            "unit": unit,
            "price": price,
            "original": price,
            "member": None,
            "scope": "gpu",
            "raw": {},
        }
        for unit, price in prices.items()
    ]


def multi_state():
    offers = (
        make_offer(
            platform="autodl",
            service_kind="region",
            gpu_model="RTX 4090",
            free=2,
            price_per_hour=3.0,
            machine_id="m1",
            extra={
                "price_plans": plans(
                    hour=3.0, day=60.0, week=380.0, month=1200.0
                )
            },
        ),
        make_offer(
            platform="gpushare",
            gpu_model="NVIDIA RTX 4090",
            display_name="NVIDIA RTX 4090",
            free=0,
            price_per_hour=2.0,
            region="北京",
            machine_id="m2",
        ),
        make_offer(
            platform="mornai",
            service_kind="cloud",
            gpu_model="A100_40",
            display_name="A100_40",
            free=1,
            price_per_hour=None,
            region=None,
            machine_id=None,
        ),
    )
    snap = Snapshot(
        tuple(
            SnapshotItem(target, offer)
            for target, offer in zip("abc", offers)
        ),
        (),
        "t",
        3,
        3,
    )
    return DashboardState(snap, None, "a", "b", False)


class DesktopRecordsTests(unittest.TestCase):
    def test_cells_include_day_week_month(self):
        record = desktop_records(multi_state())[0]
        self.assertEqual(
            record.cells(),
            (
                "a",
                "autodl",
                "RTX 4090",
                "RTX 4090 24G",
                "西北B区",
                "2/8",
                "¥3.00",
                "¥60.00",
                "¥380.00",
                "¥1200.00",
                "正常",
                "24 GB",
            ),
        )

    def test_filter_platform_and_model(self):
        records = desktop_records(multi_state())
        self.assertEqual(
            [r.offer.machine_id for r in filter_desktop_records(
                records, platform="autodl"
            )],
            ["m1"],
        )
        self.assertEqual(
            [r.offer.machine_id for r in filter_desktop_records(
                records, model="A100_40"
            )],
            [None],
        )

    def test_filter_query(self):
        records = desktop_records(multi_state())
        self.assertEqual(
            [r.offer.machine_id for r in filter_desktop_records(
                records, query="4090"
            )],
            ["m1", "m2"],
        )

    def test_filter_max_price_skips_unknown(self):
        records = desktop_records(multi_state())
        self.assertEqual(
            [r.offer.machine_id for r in filter_desktop_records(
                records, max_price=2.5
            )],
            ["m2"],
        )

    def test_filter_multiple_platforms_and_models(self):
        records = desktop_records(multi_state())
        selected = filter_desktop_records(
            records,
            platforms={"autodl", "gpushare"},
            families={"RTX 4090 24G"},
        )
        self.assertEqual(
            [r.offer.machine_id for r in selected],
            ["m1", "m2"],
        )

    def test_filter_raw_model(self):
        records = desktop_records(multi_state())
        self.assertEqual(
            [
                r.offer.machine_id
                for r in filter_desktop_records(
                    records,
                    models={"NVIDIA RTX 4090"},
                )
            ],
            ["m2"],
        )

    def test_sort_price_none_last_both_ways(self):
        records = desktop_records(multi_state())
        asc = sort_desktop_records(records, "hour")
        self.assertEqual(
            [r.offer.machine_id for r in asc],
            ["m2", "m1", None],
        )
        desc = sort_desktop_records(records, "hour", reverse=True)
        self.assertEqual(
            [r.offer.machine_id for r in desc],
            ["m1", "m2", None],
        )


class ModelFamilyTests(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(
            model_family(make_offer(
                gpu_model="NVIDIA GeForce RTX 4090",
                gpu_memory_gb=24,
            )),
            "RTX 4090 24G",
        )
        self.assertEqual(
            model_family(make_offer(
                gpu_model="RTX 4090D",
                gpu_memory_gb=24,
            )),
            "RTX 4090D 24G",
        )
        self.assertEqual(
            model_family(make_offer(
                gpu_model="4090-48G",
                gpu_memory_gb=48,
            )),
            "RTX 4090 48G",
        )
        self.assertEqual(
            model_family(make_offer(
                gpu_model="A100_40",
                gpu_memory_gb=40,
            )),
            "A100 40G",
        )
        self.assertEqual(
            model_family(make_offer(
                gpu_model="RTX 5090 D",
                gpu_memory_gb=32,
            )),
            "RTX 5090D 32G",
        )


class DesktopAccountTests(unittest.TestCase):
    def test_balance_and_expiry(self):
        from types import SimpleNamespace

        current = state()
        state_with_account = DashboardState(
            current.snapshot,
            None,
            "a",
            "b",
            False,
            False,
            "a",
            False,
            {"assets": 12.345, "low": True, "min": 20},
            (
                SimpleNamespace(
                    uuid="u1",
                    name="box",
                    deadline="2026-12-08T04:00:00Z",
                ),
            ),
        )
        text = desktop_account_text(state_with_account)
        self.assertIn("余额 ¥12.35", text)
        self.assertIn("低于阈值", text)
        self.assertIn("到期实例 1 台", text)
        self.assertIn("2026-12-08 12:00:00 CST", text)

    def test_account_error(self):
        current = state()
        text = desktop_account_text(
            DashboardState(
                current.snapshot, None, "a", "b", False,
                False, "a", False, None, (), "token 失效",
            )
        )
        self.assertIn("账户查询失败", text)
        self.assertIn("token 失效", text)


class DesktopHealthTests(unittest.TestCase):
    def test_abnormal_target_lines(self):
        current = state()
        status = TargetStatus(
            "a",
            "autodl",
            False,
            "t",
            last_success_at="2026-12-06T00:00:00Z",
            error_count=2,
            last_error="boom",
            stale=True,
        )
        snap = Snapshot(
            current.snapshot.items,
            (),
            "t",
            0,
            1,
            (status,),
        )
        lines = desktop_health_lines(
            DashboardState(snap, None, "a", "b", False)
        )
        text = "\n".join(lines)
        self.assertIn("a (autodl)", text)
        self.assertIn("数据已过期", text)
        self.assertIn("错误 2 次", text)
        self.assertIn("最后成功", text)
        self.assertIn("boom", text)

    def test_health_rows(self):
        current = state()
        ok = TargetStatus(
            "a", "autodl", True, "t",
            last_success_at="2026-12-06T00:00:00Z",
        )
        bad = TargetStatus(
            "b", "gpushare", False, "t",
            error_count=3, last_error="boom",
        )
        snap = Snapshot(
            current.snapshot.items,
            (),
            "t",
            1,
            2,
            (ok, bad),
        )
        rows = desktop_health_rows(
            DashboardState(snap, None, "a", "b", False)
        )
        self.assertEqual(rows[0][2], "正常")
        self.assertEqual(rows[1][2], "错误")
        self.assertEqual(rows[1][4], 3)
        self.assertEqual(rows[1][5], "boom")

    def test_healthy_target_hidden(self):
        current = state()
        ok = TargetStatus("a", "autodl", True, "t")
        snap = Snapshot(
            current.snapshot.items,
            (),
            "t",
            1,
            1,
            (ok,),
        )
        self.assertEqual(
            desktop_health_lines(
                DashboardState(snap, None, "a", "b", False)
            ),
            [],
        )


class DesktopMachineTests(unittest.TestCase):
    def test_machine_rows(self):
        offer = make_offer(
            free=3,
            price_per_hour=2.5,
            extra={
                "machine_alias": "4090-01",
                "price_plans": plans(
                    hour=2.5, day=50.0, week=300.0, month=900.0
                ),
            },
        )
        rows = desktop_machine_rows([offer])
        self.assertEqual(
            rows[0],
            (
                "4090-01",
                "3/8",
                "¥2.50",
                "¥50.00",
                "¥300.00",
                "¥900.00",
                "24 GB",
            ),
        )

    def test_machine_query_only_for_region_scope(self):
        region = desktop_records(multi_state())[0]
        self.assertEqual(
            machine_query_for(region),
            ("西北B区", "RTX 4090"),
        )
        machine = desktop_records(
            DashboardState(
                Snapshot(
                    (
                        SnapshotItem(
                            "a",
                            make_offer(
                                service_kind="machine",
                                machine_id="m1",
                            ),
                        ),
                    ),
                    (),
                    "t",
                    1,
                    1,
                ),
                None,
                "a",
                "b",
                False,
            )
        )[0]
        self.assertIsNone(machine_query_for(machine))


class DesktopPrefsTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop.json"
            prefs = {
                "geometry": "1200x700",
                "columns": {"gpu": 220, "region": 90},
                "last_config": "/tmp/a.json",
                "recent_configs": ["/tmp/a.json", "/tmp/b.json"],
            }
            save_desktop_prefs(prefs, path)
            self.assertEqual(load_desktop_prefs(path), prefs)

    def test_invalid_or_missing_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop.json"
            self.assertEqual(load_desktop_prefs(path), {})
            path.write_text("{broken", encoding="utf-8")
            self.assertEqual(load_desktop_prefs(path), {})
            path.write_text(
                '{"geometry": "bad", "columns": []}',
                encoding="utf-8",
            )
            self.assertEqual(load_desktop_prefs(path), {})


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

    def test_missing_config_opens_welcome(self):
        with patch(
            "cloudgpu.desktop._welcome_choose",
            return_value=None,
        ), patch("tkinter.Tk") as tk_class:
            code = desktop_main(
                ["--config", "/definitely/missing.json"]
            )
        self.assertEqual(code, 0)
        tk_class.return_value.destroy.assert_called_once()

    def test_config_path_uses_last_config(self):
        from cloudgpu.desktop import _config_path

        with patch(
            "cloudgpu.desktop.load_desktop_prefs",
            return_value={"last_config": "/tmp/last.json"},
        ):
            self.assertEqual(
                _config_path(None), Path("/tmp/last.json")
            )
        self.assertEqual(
            _config_path("/tmp/given.json"),
            Path("/tmp/given.json"),
        )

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
