import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.adapters.autodl import (
    AutoDLImage,
    AutoDLInstance,
    AutoDLQuote,
)
from cloudgpu.cli import main
from cloudgpu.errors import OrderUncertainError
from cloudgpu.models import GpuOffer
from cloudgpu.orders import OrderStore


def make_offer():
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=24,
        free=2,
        total=8,
        region="西北B区",
        machine_id="m-1",
        price_per_hour=2.5,
        charge_type="payg",
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-04T12:00:00Z",
        extra={"highest_cuda_version": "12.8"},
    )


class FakeAutoDL:
    platform = "autodl"

    def __init__(self):
        self.images = [
            AutoDLImage(
                "base:img",
                "PyTorch / 12.4",
                "base",
                "img",
                "12.4",
                "x86",
                "nvidia",
                {},
            )
        ]
        self.candidates = [make_offer()]
        self.quote = AutoDLQuote(
            {"origin_price": 4200}, 4.2
        )
        self.create_error = None
        self.created = []
        self.instances = [
            AutoDLInstance(
                "u-1",
                "cloudgpu-1",
                "running",
                "RTX 4090",
                1,
                "西北B区",
                "m-1",
                {},
            )
        ]

    def list_images(self, *, gpu_model):
        return list(self.images)

    def search_candidates(self, *, gpu_model, count, region=None):
        return [
            item for item in self.candidates if item.free >= count
        ]

    def preview_order(self, *, machine_id, count):
        return self.quote

    def create_payg_order(self, **kwargs):
        if self.create_error:
            raise self.create_error
        self.created.append(kwargs)
        return "u-1"

    def list_instances(self, *, name=""):
        if not self.instances:
            return []
        row = self.instances[0]
        return [
            AutoDLInstance(
                row.uuid,
                name or row.name,
                row.status,
                row.gpu_name,
                row.gpu_count,
                row.region,
                row.machine_id,
                row.raw,
            )
        ]


def run_cli(argv, adapter, env):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter, env=env)
    return code, out.getvalue(), err.getvalue()


class AutoDLOrderCliTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "orders.db"
        self.env = {"CLOUDGPU_ORDERS_DB": str(self.db)}
        return FakeAutoDL()

    def buy_args(self, *extra):
        return [
            "autodl", "buy",
            "--gpu", "RTX 4090",
            "--image", "base:img",
            *extra,
        ]

    def test_images_json(self):
        fake = self.make()
        code, out, _ = run_cli(
            ["autodl", "images", "--gpu", "RTX 4090", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["images"][0]["id"], "base:img")

    def test_buy_dry_run_does_not_create(self):
        fake = self.make()
        code, out, _ = run_cli(
            self.buy_args("--max-hourly", "5"),
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        self.assertIn("dry-run", out)
        self.assertEqual(fake.created, [])
        self.assertEqual(OrderStore(self.db).all(), [])

    def test_buy_execute_success_json(self):
        fake = self.make()
        code, out, _ = run_cli(
            self.buy_args(
                "--max-hourly", "5", "--execute", "--json"
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "created")
        self.assertEqual(payload["instance_uuid"], "u-1")
        self.assertEqual(len(fake.created), 1)
        self.assertEqual(
            OrderStore(self.db).all()[0]["status"], "created"
        )

    def test_buy_execute_requires_max_hourly(self):
        fake = self.make()
        code, _, err = run_cli(
            self.buy_args("--execute"),
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("--max-hourly", err)
        self.assertEqual(fake.created, [])
        self.assertEqual(OrderStore(self.db).all(), [])

    def test_buy_unknown_exit_four(self):
        fake = self.make()
        fake.create_error = OrderUncertainError("timeout")
        code, _, err = run_cli(
            self.buy_args(
                "--max-hourly", "5", "--execute"
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 4)
        self.assertIn("结果未知", err)
        self.assertEqual(
            OrderStore(self.db).all()[0]["status"], "unknown"
        )

    def test_instances_json(self):
        fake = self.make()
        code, out, _ = run_cli(
            ["autodl", "instances", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["instances"][0]["uuid"], "u-1")

    def test_orders_reconcile(self):
        fake = self.make()
        fake.create_error = OrderUncertainError("timeout")
        code, _, _ = run_cli(
            self.buy_args(
                "--max-hourly", "5", "--execute"
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 4)

        code, out, _ = run_cli(
            ["autodl", "orders", "--reconcile", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["orders"][0]["status"], "created")

    def test_orders_resolve_not_created(self):
        fake = self.make()
        fake.create_error = OrderUncertainError("timeout")
        run_cli(
            self.buy_args(
                "--max-hourly", "5", "--execute"
            ),
            fake,
            self.env,
        )
        code, _, _ = run_cli(
            [
                "autodl", "orders",
                "--resolve", "1", "--not-created",
            ],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            OrderStore(self.db).get(1)["status"],
            "not_created",
        )

    def test_orders_resolve_requires_flag(self):
        fake = self.make()
        code, _, err = run_cli(
            ["autodl", "orders", "--resolve", "1"],
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("--not-created", err)
