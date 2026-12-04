import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.cli import main
from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer


def make_offer():
    return GpuOffer(
        platform="gpugeek",
        service_kind="cloud",
        gpu_model="A100-SXM4-80G",
        display_name="A100-SXM4-80G",
        description="AMD EPYC 7763 64-Core Processor",
        gpu_memory_gb=80,
        free=0,
        total=8,
        region="西北一区",
        machine_id="qingyang-a|A100-SXM4-80G|cpu|31c|127g|80g",
        price_per_hour=6.01,
        charge_type="payg",
        url="https://gpugeek.com/computing-power-list",
        checked_at="2026-12-04T12:00:00Z",
        extra={"memory_gb": 127.0, "cpu_core_num": 31},
    )


def make_bms():
    return {
        "gpu_name": "RTX-4090-24G",
        "gpu_num": 8,
        "available": 2,
        "price_per_month": 8250.0,
        "cpu_name": "AMD EPYC 7542",
        "cpu_cores": 128,
        "memory_gb": 1024.0,
        "vram_gb": 24.0,
        "disk": "SSD 480G",
        "nic": "25G *2",
        "region": "西北一区",
        "dc_id": "qingyang-a",
        "channel": "gic",
        "label_name": None,
        "raw": {},
    }


class FakeGPUGeek:
    platform = "gpugeek"

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def list_offers(self, **kwargs):
        self.calls.append(("offers", kwargs))
        if self.error:
            raise AdapterError("upstream down")
        return [make_offer()]

    def list_bms(self, **kwargs):
        self.calls.append(("bms", kwargs))
        if self.error:
            raise AdapterError("upstream down")
        return [make_bms()]

    def list_models(self, *, kind="cloud"):
        self.calls.append(("models", kind))
        return [{"name": "A100-SXM4-80G", "count": 1, "min_price": 6.01}]

    def list_regions(self, *, kind="cloud"):
        self.calls.append(("regions", kind))
        return [{"name": "西北一区", "count": 1}]


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter)
    return code, out.getvalue(), err.getvalue()


class GPUGeekCliTests(unittest.TestCase):
    def test_offers_json_and_filters(self):
        fake = FakeGPUGeek()
        code, out, _ = run_cli(
            [
                "gpugeek", "offers", "--json",
                "--gpu", "A100", "--region", "西北",
                "--min-free", "0", "--max-price", "7",
                "--min-vram", "80", "--min-ram", "15",
            ],
            fake,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["platform"], "gpugeek")
        self.assertEqual(payload["kind"], "cloud")
        self.assertEqual(len(payload["offers"]), 1)
        call = fake.calls[0][1]
        self.assertEqual(call["gpu_model"], "A100")
        self.assertEqual(call["region"], "西北")
        self.assertEqual(call["min_free"], 0)
        self.assertEqual(call["max_price"], 7.0)
        self.assertEqual(call["min_vram_gb"], 80.0)
        self.assertEqual(call["min_ram_gb"], 15.0)

    def test_bms_json_and_filters(self):
        fake = FakeGPUGeek()
        code, out, _ = run_cli(
            [
                "gpugeek", "bms", "--json",
                "--gpu", "4090", "--region", "西北",
                "--min-available", "2", "--max-price", "9000",
                "--min-vram", "24", "--min-ram", "100",
            ],
            fake,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "bms")
        self.assertEqual(payload["machines"][0]["gpu_name"], "RTX-4090-24G")
        call = fake.calls[0][1]
        self.assertEqual(call["gpu_model"], "4090")
        self.assertEqual(call["min_available"], 2)
        self.assertEqual(call["max_price"], 9000.0)
        self.assertEqual(call["min_ram_gb"], 100.0)

    def test_models_and_regions_kind(self):
        fake = FakeGPUGeek()
        code, out, _ = run_cli(
            ["gpugeek", "models", "--json"], fake
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["kind"], "cloud")

        code, out, _ = run_cli(
            ["gpugeek", "models", "--kind", "bms", "--json"], fake
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["kind"], "bms")
        self.assertEqual(fake.calls[-1], ("models", "bms"))

        code, out, _ = run_cli(
            ["gpugeek", "regions", "--kind", "bms", "--json"], fake
        )
        self.assertEqual(code, 0)
        self.assertEqual(fake.calls[-1], ("regions", "bms"))

    def test_text_output(self):
        fake = FakeGPUGeek()
        code, out, _ = run_cli(
            ["gpugeek", "offers", "--min-free", "0"], fake
        )
        self.assertEqual(code, 0)
        self.assertIn("FREE/TOTAL", out)
        self.assertIn("A100-SXM4-80G", out)
        self.assertIn("西北一区", out)

        code, out, _ = run_cli(
            ["gpugeek", "bms"], fake
        )
        self.assertEqual(code, 0)
        self.assertIn("PRICE/MONTH", out)
        self.assertIn("RTX-4090-24G x8", out)

    def test_negative_arguments_exit_two(self):
        cases = [
            ("offers", "--min-free", "-1"),
            ("offers", "--max-price", "-1"),
            ("offers", "--min-vram", "-1"),
            ("offers", "--min-ram", "-1"),
            ("bms", "--min-available", "-1"),
            ("bms", "--max-price", "-1"),
        ]
        for command, flag, value in cases:
            with self.subTest(command=command, flag=flag):
                code, _, err = run_cli(
                    ["gpugeek", command, flag, value],
                    FakeGPUGeek(),
                )
                self.assertEqual(code, 2)
                self.assertIn("不能为负数", err)

    def test_adapter_error_exit_three(self):
        code, _, err = run_cli(
            ["gpugeek", "offers"], FakeGPUGeek(error=True)
        )
        self.assertEqual(code, 3)
        self.assertIn("upstream down", err)
