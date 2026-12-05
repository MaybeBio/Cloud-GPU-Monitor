import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from cloudgpu.cli import main
from cloudgpu.dashboard import DashboardState, snapshot_payload
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import Snapshot, SnapshotError, SnapshotItem
from cloudgpu.web import (
    _browser_host,
    _lan_notice,
    create_web_server,
)


def offer():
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
        price_per_hour=2.5,
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


class FakeService:
    def __init__(self, state):
        self._state = state
        self.started = False
        self.stopped = False

    def state(self):
        return self._state

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


def state():
    snap = Snapshot(
        items=(SnapshotItem("a", offer()),),
        errors=(SnapshotError("b", "autodl", "缺少 token"),),
        checked_at="t",
        targets_ok=1,
        targets_total=2,
    )
    return DashboardState(snap, None, "a", "b", False)


class MachineService(FakeService):
    def autodl_machines(self, region, gpu_model, *, min_idle=0):
        if not region or not gpu_model:
            raise ValueError("region/gpu_model 不能为空")
        return [offer()]


class WebServerTests(unittest.TestCase):
    def serve(self, service):
        server = create_web_server(service, port=0)
        thread = threading.Thread(
            target=server.serve_forever, daemon=True
        )
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 1)
        return server.server_address[1]

    def get(self, port, path):
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        with opener.open(
            f"http://127.0.0.1:{port}{path}", timeout=4
        ) as response:
            return response.status, response.read()

    def test_snapshot_json(self):
        port = self.serve(FakeService(state()))
        status, body = self.get(port, "/api/snapshot")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["offers"][0]["target"], "a")
        self.assertEqual(payload["errors"][0]["target"], "b")
        self.assertEqual(payload["targets_ok"], 1)
        self.assertFalse(payload["stale"])
        self.assertIn("last_success_at", payload)

    def test_index_html(self):
        port = self.serve(FakeService(state()))
        status, body = self.get(port, "/")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("offers-body", text)
        self.assertIn("cloudgpu 空闲监控", text)
        for element in (
            "platform-filter", "model-filter",
            "platform-toggle", "model-toggle",
            "target-filter", "search-input",
            "min-free", "max-price", "sort-select",
            "interval-select", "stale-banner", "cards",
            "数据状态", "等待第一次刷新", "detail", "价格方案",
            "AutoDL 余额", "balance-banner", "归一化",
            "detail-backdrop", "localTime", "autodl-machines-button",
            "包日", "包周", "包月", "数据盘", "可扩容", "≤ ",
            "整机月价", "整机 GPU", "网卡", "渠道",
            "machine-plans", "machine-specs", "按量/时", "会员",
        ):
            self.assertIn(element, text)

    def test_web_html_has_target_health_fields(self):
        text = Path("cloudgpu/webui.html").read_text(
            encoding="utf-8"
        )
        for label in (
            "最后成功",
            "错误次数",
            "最近错误",
            "target_statuses",
        ):
            self.assertIn(label, text)

    def test_balance_payload(self):
        current = state()
        state_with_balance = DashboardState(
            current.snapshot,
            current.last_error,
            current.last_started_at,
            current.last_finished_at,
            current.refreshing,
            current.paused,
            current.last_success_at,
            current.stale,
            {"assets": 12.345, "voucher": 0, "min": 20, "low": True},
            (),
            None,
        )
        payload = snapshot_payload(state_with_balance)
        self.assertTrue(payload["autodl_balance"]["low"])
        self.assertAlmostEqual(
            payload["autodl_balance"]["assets"], 12.345
        )
        self.assertIn("autodl_expiry", payload)
        hidden = snapshot_payload(
            state_with_balance, include_account=False
        )
        self.assertIsNone(hidden["autodl_balance"])
        self.assertEqual(hidden["autodl_expiry"], [])

    def test_autodl_machines_api(self):
        port = self.serve(MachineService(state()))
        status, body = self.get(
            port,
            "/api/autodl/machines?region=%E8%A5%BF%E5%8C%97B%E5%8C%BA&gpu_model=RTX%204090",
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(len(payload["machines"]), 1)
        self.assertEqual(payload["machines"][0]["machine_id"], "m-1")

    def test_autodl_machines_requires_params(self):
        port = self.serve(MachineService(state()))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get(port, "/api/autodl/machines")
        self.assertEqual(ctx.exception.code, 400)

    def test_404(self):
        port = self.serve(FakeService(state()))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get(port, "/missing")
        self.assertEqual(ctx.exception.code, 404)

    def test_no_snapshot_json(self):
        port = self.serve(FakeService(DashboardState()))
        status, body = self.get(port, "/api/snapshot")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["offers"], [])
        self.assertEqual(payload["errors"], [])
        self.assertFalse(payload["stale"])


class WebCliTests(unittest.TestCase):
    def test_non_loopback_requires_allow_lan(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                [
                    "web", "--config", "/missing.json",
                    "--host", "0.0.0.0",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("allow-lan", err.getvalue())

    def test_missing_config_exit_two(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                ["web", "--config", "/missing.json"]
            )
        self.assertEqual(code, 2)
        self.assertIn("错误", err.getvalue())


class WebHelpersTests(unittest.TestCase):
    def test_browser_host(self):
        self.assertEqual(_browser_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(_browser_host("192.168.1.5"), "192.168.1.5")
        self.assertEqual(_browser_host("::1"), "[::1]")

    def test_lan_notice(self):
        self.assertIn(
            "未鉴权", _lan_notice("192.168.1.5", True)
        )
        self.assertIsNone(_lan_notice("127.0.0.1", True))
        self.assertIsNone(_lan_notice("192.168.1.5", False))
