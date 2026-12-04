import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.cli import main
from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer


def make_offer():
    return GpuOffer(
        platform="matpool",
        service_kind="machine",
        gpu_model="NVIDIA A16",
        display_name="NVIDIA A16",
        description="Intel Xeon Gold 5318Y",
        gpu_memory_gb=15,
        free=7,
        total=32,
        region="1区",
        machine_id="117",
        price_per_hour=0.55,
        charge_type="payg",
        url="https://matpool.com/host-market/gpu",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "cpu_cores": 96,
            "ram_per_gpu_gb": 14.0,
            "domain": 0,
        },
    )


class FakeMatpool:
    platform = "matpool"

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def list_machines(self, **kwargs):
        self.calls.append(("machines", kwargs))
        if self.error:
            raise AdapterError("upstream down")
        return [make_offer()]

    def list_models(self):
        self.calls.append(("models",))
        return [{"name": "NVIDIA A16", "count": 1, "min_price": 0.55}]

    def list_regions(self):
        self.calls.append(("regions",))
        return [{"name": "1区", "count": 1}]


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter)
    return code, out.getvalue(), err.getvalue()


class MatpoolCliTests(unittest.TestCase):
    def test_machines_json_and_filters(self):
        fake = FakeMatpool()
        code, out, _ = run_cli(
            [
                "matpool", "machines", "--json",
                "--gpu", "A16", "--region", "1区",
                "--min-free", "1", "--max-price", "1",
                "--min-vram", "15", "--min-ram", "14",
            ],
            fake,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "machine")
        self.assertEqual(payload["offers"][0]["machine_id"], "117")
        call = [item for item in fake.calls if item[0] == "machines"][0][1]
        self.assertEqual(call["gpu_model"], "A16")
        self.assertEqual(call["region"], "1区")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 1.0)
        self.assertEqual(call["min_vram_gb"], 15.0)
        self.assertEqual(call["min_ram_gb"], 14.0)

    def test_machines_text(self):
        code, out, _ = run_cli(
            ["matpool", "machines"], FakeMatpool()
        )
        self.assertEqual(code, 0)
        self.assertIn("117", out)
        self.assertIn("NVIDIA A16", out)
        self.assertIn("1区", out)
        self.assertIn("0.55", out)

    def test_models_json(self):
        code, out, _ = run_cli(
            ["matpool", "models", "--json"], FakeMatpool()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["models"][0]["name"], "NVIDIA A16")

    def test_regions_json(self):
        code, out, _ = run_cli(
            ["matpool", "regions", "--json"], FakeMatpool()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["regions"][0]["name"], "1区")

    def test_invalid_min_free_exit_two(self):
        code, _, err = run_cli(
            ["matpool", "machines", "--min-free", "-1"],
            FakeMatpool(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-free", err)

    def test_invalid_max_price_exit_two(self):
        code, _, err = run_cli(
            ["matpool", "machines", "--max-price", "-1"],
            FakeMatpool(),
        )
        self.assertEqual(code, 2)
        self.assertIn("max-price", err)

    def test_invalid_min_vram_exit_two(self):
        code, _, err = run_cli(
            ["matpool", "machines", "--min-vram", "-1"],
            FakeMatpool(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-vram", err)

    def test_adapter_error_exit_three(self):
        code, _, err = run_cli(
            ["matpool", "machines", "--json"],
            FakeMatpool(error=True),
        )
        self.assertEqual(code, 3)
        self.assertIn("upstream down", err)
