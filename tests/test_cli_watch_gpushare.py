import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.cli import main
from cloudgpu.errors import AuthFailedError, AuthRequiredError
from cloudgpu.models import GpuOffer


def make_offer():
    return GpuOffer(
        platform="gpushare",
        service_kind="machine",
        gpu_model="NVIDIA RTX 4090",
        display_name="NVIDIA RTX 4090",
        description="m-1",
        gpu_memory_gb=48,
        free=1,
        total=4,
        region="西北",
        machine_id="m-1",
        price_per_hour=2.5,
        charge_type="payg",
        url="https://www.gpushare.com/store/hire/create?id=m-1",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "ram_per_gpu_gb": 60.0,
            "gpu_toolkit_version": "12.4",
            "vm_type": "docker",
        },
    )


class FakeGpuShareWatch:
    platform = "gpushare"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.required = False

    def require_token(self):
        self.required = True
        if self.error == "missing":
            raise AuthRequiredError(
                "缺少恒源云 token。请设置 gpu_share_token"
            )
        if self.error == "expired":
            raise AuthRequiredError(
                "恒源云 token 已过期，请重新从 Cookie 获取 "
                "gpu_share_token"
            )
        return "tok"

    def list_models(self):
        self.calls.append(("models",))
        return [
            {"name": "NVIDIA RTX 4090", "count": 1, "min_price": 2.5}
        ]

    def list_regions(self):
        self.calls.append(("regions",))
        return [{"name": "西北", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(("machines", kwargs))
        return [make_offer()]


class StartupAuthFailed(FakeGpuShareWatch):
    def list_models(self):
        raise AuthFailedError("登录态失效")


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(
            argv,
            adapter=adapter,
            notifiers=[],
            sleeper=lambda seconds: None,
        )
    return code, out.getvalue(), err.getvalue()


class GpuShareWatchCliTests(unittest.TestCase):
    def test_once_json_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeGpuShareWatch()
            code, out, _ = run_cli(
                [
                    "watch", "--platform", "gpushare",
                    "--gpu", "4090", "--region", "西北",
                    "--min-free", "1", "--max-price", "3",
                    "--min-vram", "40", "--min-ram", "16",
                    "--min-cuda", "12.4",
                    "--once", "--json", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["kind"], "machine")
            self.assertEqual(len(payload["events"]), 1)
            self.assertEqual(payload["events"][0]["kind"], "available")
            self.assertIn(
                "gpushare|machine|西北|NVIDIA RTX 4090|m-1",
                payload["inventory"],
            )
            call = [
                item for item in fake.calls if item[0] == "machines"
            ][0][1]
            self.assertEqual(call["gpu_model"], "4090")
            self.assertEqual(call["region"], "西北")
            self.assertEqual(call["min_free"], 1)
            self.assertEqual(call["max_price"], 3.0)
            self.assertEqual(call["min_vram_gb"], 40.0)
            self.assertEqual(call["min_ram_gb"], 16.0)
            self.assertEqual(call["min_cuda"], "12.4")
            self.assertTrue(fake.required)

    def test_missing_token_exit_two(self):
        code, _, err = run_cli(
            ["watch", "--platform", "gpushare", "--once"],
            FakeGpuShareWatch(error="missing"),
        )
        self.assertEqual(code, 2)
        self.assertIn("gpu_share_token", err)

    def test_expired_token_exit_two(self):
        code, _, err = run_cli(
            ["watch", "--platform", "gpushare", "--once"],
            FakeGpuShareWatch(error="expired"),
        )
        self.assertEqual(code, 2)
        self.assertIn("过期", err)

    def test_startup_auth_failure_prints_hint(self):
        code, _, err = run_cli(
            ["watch", "--platform", "gpushare", "--once"],
            StartupAuthFailed(),
        )
        self.assertEqual(code, 3)
        self.assertIn("gpu_share_token", err)

    def test_invalid_min_cuda_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--min-cuda", "abc", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-cuda", err)

    def test_custom_token_file_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = str(Path(tmp) / "custom.token")
            code, _, err = run_cli(
                [
                    "watch", "--platform", "gpushare",
                    "--token-file", custom, "--once",
                ],
                FakeGpuShareWatch(error="missing"),
            )
            self.assertEqual(code, 2)
            self.assertIn(custom, err)

    def test_scope_machine_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, _ = run_cli(
                [
                    "watch", "--platform", "gpushare",
                    "--scope", "machine",
                    "--once", "--json", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                FakeGpuShareWatch(),
            )
            self.assertEqual(code, 0)

    def test_kind_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--kind", "cloud", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("kind", err)

    def test_scope_region_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--scope", "region", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("scope", err)

    def test_multiple_gpus_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--gpu", "4090", "--gpu", "A100", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("gpu", err)

    def test_multiple_regions_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--region", "西北", "--region", "华东", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("region", err)

    def test_unknown_model_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--gpu", "A100", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("型号", err)

    def test_unknown_region_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "gpushare",
                "--region", "华东", "--once",
            ],
            FakeGpuShareWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("地区", err)
