import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.cli import main
from cloudgpu.errors import AuthFailedError, AuthRequiredError
from cloudgpu.models import GpuOffer


def make_offer(machine_id="m-1", price=2.5):
    return GpuOffer(
        platform="gpushare",
        service_kind="machine",
        gpu_model="4090-48G",
        display_name="4090-48G",
        description=machine_id,
        gpu_memory_gb=48,
        free=3,
        total=4,
        region="北京A区",
        machine_id=machine_id,
        price_per_hour=price,
        charge_type="payg",
        url="https://www.gpushare.com/store/hire/create?id=m-1",
        checked_at="2026-12-03T12:00:00Z",
        extra={
            "ram_per_gpu_gb": 60.0,
            "gpu_toolkit_version": "12.4",
            "vm_type": "docker",
        },
    )


class FakeGpuShare:
    platform = "gpushare"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.required = False

    def require_token(self):
        self.required = True
        if self.error == "token":
            raise AuthRequiredError(
                "缺少恒源云 token。请设置 CLOUDGPU_GPUSHARE_TOKEN "
                "或读取 gpu_share_token"
            )
        return "tok"

    def list_machines(self, **kwargs):
        self.calls.append(("machines", kwargs))
        if self.error == "auth":
            raise AuthFailedError("登录态失效")
        return [make_offer()]

    def list_models(self):
        self.calls.append(("models",))
        return [{"name": "4090-48G", "count": 2, "min_price": 2.5}]

    def list_regions(self):
        self.calls.append(("regions",))
        return [{"name": "北京A区", "count": 2}]


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter, env={})
    return code, out.getvalue(), err.getvalue()


class GpuShareCliTests(unittest.TestCase):
    def test_machines_json_and_filters(self):
        fake = FakeGpuShare()
        code, out, _ = run_cli(
            [
                "gpushare", "machines", "--json",
                "--gpu", "4090", "--region", "北京A区",
                "--min-free", "1", "--max-price", "3",
                "--min-vram", "40", "--min-ram", "16",
                "--min-cuda", "12.4",
            ],
            fake,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "machine")
        self.assertEqual(payload["offers"][0]["machine_id"], "m-1")
        call = [
            item for item in fake.calls if item[0] == "machines"
        ][0][1]
        self.assertEqual(call["gpu_model"], "4090")
        self.assertEqual(call["region"], "北京A区")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 3.0)
        self.assertEqual(call["min_vram_gb"], 40.0)
        self.assertEqual(call["min_ram_gb"], 16.0)
        self.assertEqual(call["min_cuda"], "12.4")

    def test_machines_text(self):
        code, out, _ = run_cli(
            ["gpushare", "machines", "--gpu", "4090"],
            FakeGpuShare(),
        )
        self.assertEqual(code, 0)
        self.assertIn("m-1", out)
        self.assertIn("4090-48G", out)
        self.assertIn("2.50", out)

    def test_models_json(self):
        code, out, _ = run_cli(
            ["gpushare", "models", "--json"], FakeGpuShare()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["models"][0]["name"], "4090-48G")

    def test_regions_json(self):
        code, out, _ = run_cli(
            ["gpushare", "regions", "--json"], FakeGpuShare()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["regions"][0]["name"], "北京A区")

    def test_missing_token_exit_two(self):
        code, _, err = run_cli(
            ["gpushare", "machines", "--json"],
            FakeGpuShare(error="token"),
        )
        self.assertEqual(code, 2)
        self.assertIn("gpu_share_token", err)

    def test_auth_failed_exit_three(self):
        code, _, err = run_cli(
            ["gpushare", "machines", "--json"],
            FakeGpuShare(error="auth"),
        )
        self.assertEqual(code, 3)
        self.assertIn("登录态失效", err)
        self.assertIn("gpu_share_token", err)

    def test_invalid_min_free_exit_two(self):
        code, _, err = run_cli(
            ["gpushare", "machines", "--min-free", "-1"],
            FakeGpuShare(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-free", err)

    def test_invalid_max_price_exit_two(self):
        code, _, err = run_cli(
            ["gpushare", "machines", "--max-price", "-1"],
            FakeGpuShare(),
        )
        self.assertEqual(code, 2)
        self.assertIn("max-price", err)
