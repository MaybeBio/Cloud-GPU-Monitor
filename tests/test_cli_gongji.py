import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.cli import main
from cloudgpu.errors import AuthFailedError, AuthRequiredError
from cloudgpu.models import GpuOffer


def make_offer():
    return GpuOffer(
        platform="gongji",
        service_kind="region",
        gpu_model="4090 x1 (24G/16C/64G)",
        display_name="4090 x1 (24G/16C/64G)",
        description="RTX 4090",
        gpu_memory_gb=24,
        free=3,
        total=None,
        region="广东",
        machine_id=None,
        price_per_hour=2.52,
        charge_type=None,
        url="https://www.gongjiyun.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "gpu_count": 1,
            "cpu_cores": 16,
            "ram_per_gpu_gb": 64,
            "region_code": "gd",
        },
    )


class FakeGongji:
    platform = "gongji"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.required = False

    def require_token(self):
        self.required = True
        if self.error == "token":
            raise AuthRequiredError(
                "缺少共绩算力 token。请设置 CLOUDGPU_GONGJI_TOKEN "
                "或写入 gongji.token"
            )
        return "tok"

    def list_resources(self, **kwargs):
        self.calls.append(("resources", kwargs))
        if self.error == "auth":
            raise AuthFailedError("共绩登录态失效")
        return [make_offer()]

    def list_models(self):
        self.calls.append(("models",))
        return [{"name": "4090 x1 (24G/16C/64G)", "count": 1, "min_price": 2.52}]

    def list_regions(self):
        self.calls.append(("regions",))
        return [{"name": "广东", "count": 1}]


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter, env={})
    return code, out.getvalue(), err.getvalue()


class GongjiCliTests(unittest.TestCase):
    def test_resources_json_and_filters(self):
        fake = FakeGongji()
        code, out, _ = run_cli(
            [
                "gongji", "resources", "--json",
                "--gpu", "4090", "--region", "广东",
                "--min-free", "1", "--max-price", "3",
                "--min-vram", "24", "--min-ram", "16",
            ],
            fake,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "region")
        self.assertEqual(payload["offers"][0]["gpu_model"], "4090 x1 (24G/16C/64G)")
        call = [item for item in fake.calls if item[0] == "resources"][0][1]
        self.assertEqual(call["gpu_model"], "4090")
        self.assertEqual(call["region"], "广东")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 3.0)
        self.assertEqual(call["min_vram_gb"], 24.0)
        self.assertEqual(call["min_ram_gb"], 16.0)
        self.assertTrue(fake.required)

    def test_resources_text(self):
        code, out, _ = run_cli(
            ["gongji", "resources"], FakeGongji()
        )
        self.assertEqual(code, 0)
        self.assertIn("4090 x1 (24G/16C/64G)", out)
        self.assertIn("广东", out)
        self.assertIn("2.52", out)

    def test_models_json(self):
        code, out, _ = run_cli(
            ["gongji", "models", "--json"], FakeGongji()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["models"][0]["name"], "4090 x1 (24G/16C/64G)")

    def test_regions_json(self):
        code, out, _ = run_cli(
            ["gongji", "regions", "--json"], FakeGongji()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["regions"][0]["name"], "广东")

    def test_missing_token_exit_two(self):
        code, _, err = run_cli(
            ["gongji", "resources", "--json"],
            FakeGongji(error="token"),
        )
        self.assertEqual(code, 2)
        self.assertIn("gongji.token", err)

    def test_auth_failed_exit_three(self):
        code, _, err = run_cli(
            ["gongji", "resources", "--json"],
            FakeGongji(error="auth"),
        )
        self.assertEqual(code, 3)
        self.assertIn("登录态失效", err)

    def test_invalid_min_free_exit_two(self):
        code, _, err = run_cli(
            ["gongji", "resources", "--min-free", "-1"],
            FakeGongji(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-free", err)

    def test_invalid_max_price_exit_two(self):
        code, _, err = run_cli(
            ["gongji", "resources", "--max-price", "-1"],
            FakeGongji(),
        )
        self.assertEqual(code, 2)
        self.assertIn("max-price", err)
