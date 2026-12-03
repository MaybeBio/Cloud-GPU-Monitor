import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.adapters.autodl import AutoDLGpu, AutoDLRegion
from cloudgpu.cli import main
from cloudgpu.errors import AuthFailedError, AuthRequiredError
from cloudgpu.models import GpuOffer


def make_offer(model, free, total, kind, machine_id=None, price=None):
    return GpuOffer(
        platform="autodl",
        service_kind=kind,
        gpu_model=model,
        display_name=model,
        description="" if kind == "region" else "西北B区 / 727机",
        gpu_memory_gb=24,
        free=free,
        total=total,
        region="西北B区",
        machine_id=machine_id,
        price_per_hour=price,
        charge_type="payg",
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-03T12:00:00Z",
        extra={
            "highest_cuda_version": "12.8",
            "cpu_name": "Intel Xeon Gold 6248R",
        },
    )


class FakeAutoDL:
    platform = "autodl"

    def list_models(self):
        return [
            AutoDLGpu(
                "RTX 4090", 24, "NVIDIA-Ada", "nvidia", "x86", None
            )
        ]

    def list_regions(self):
        return [
            AutoDLRegion("west-B", "西北B区", "westDC3", "all", "all", None)
        ]

    def list_offers(self, *, kind=None, regions=None, models=None):
        return [
            make_offer("RTX 4090", 3, 10, "region"),
            make_offer("A100", 0, 2, "region"),
        ]

    def list_machines(self, *, region, gpu_model, min_idle=1, **kwargs):
        return [
            make_offer(
                "RTX 4090", 2, 4, "machine",
                machine_id="m-1", price=2.5,
            )
        ]


class MissingTokenAdapter(FakeAutoDL):
    def list_offers(self, **kwargs):
        raise AuthRequiredError(
            "缺少 AutoDL token。请设置 CLOUDGPU_AUTODL_TOKEN "
            "或写入 ~/.cloudgpu/autodl.token"
        )


class AuthFailedAdapter(FakeAutoDL):
    def list_offers(self, **kwargs):
        raise AuthFailedError("登录态失效")


class ExpiredTokenAdapter(FakeAutoDL):
    def list_offers(self, **kwargs):
        raise AuthRequiredError(
            "AutoDL token 已过期，请重新获取"
        )


def run_cli(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter)
    return code, out.getvalue(), err.getvalue()


class AutoDLCliTests(unittest.TestCase):
    def test_models_json(self):
        code, out, _ = run_cli(
            ["autodl", "models", "--json"], FakeAutoDL()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["platform"], "autodl")
        self.assertEqual(payload["models"][0]["name"], "RTX 4090")

    def test_models_text(self):
        code, out, _ = run_cli(["autodl", "models"], FakeAutoDL())
        self.assertEqual(code, 0)
        self.assertIn("RTX 4090", out)
        self.assertIn("NVIDIA-Ada", out)

    def test_regions_json(self):
        code, out, _ = run_cli(
            ["autodl", "regions", "--json"], FakeAutoDL()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["regions"][0]["region_sign"], "west-B")

    def test_offers_json_and_filters(self):
        code, out, _ = run_cli(
            ["autodl", "offers", "--json", "--gpu", "4090", "--min-free", "1"],
            FakeAutoDL(),
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(
            [offer["gpu_model"] for offer in payload["offers"]],
            ["RTX 4090"],
        )

    def test_offers_all_includes_zero(self):
        code, out, _ = run_cli(
            ["autodl", "offers", "--json", "--all"], FakeAutoDL()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(len(payload["offers"]), 2)

    def test_machines_json(self):
        code, out, _ = run_cli(
            [
                "autodl", "machines", "--json",
                "--region", "西北B区", "--gpu", "RTX 4090",
            ],
            FakeAutoDL(),
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "machine")
        self.assertEqual(payload["offers"][0]["machine_id"], "m-1")

    def test_missing_token_exit_two(self):
        code, _, err = run_cli(
            ["autodl", "offers", "--json"], MissingTokenAdapter()
        )
        self.assertEqual(code, 2)
        self.assertIn("CLOUDGPU_AUTODL_TOKEN", err)

    def test_expired_token_prints_hint(self):
        code, _, err = run_cli(
            ["autodl", "offers", "--json"], ExpiredTokenAdapter()
        )
        self.assertEqual(code, 2)
        self.assertIn("过期", err)
        self.assertIn("autodl.token", err)

    def test_auth_failed_exit_three(self):
        code, _, err = run_cli(
            ["autodl", "offers", "--json"], AuthFailedAdapter()
        )
        self.assertEqual(code, 3)
        self.assertIn("登录态失效", err)

    def test_invalid_min_free_exit_two(self):
        code, _, err = run_cli(
            ["autodl", "offers", "--min-free", "-1"], FakeAutoDL()
        )
        self.assertEqual(code, 2)
        self.assertIn("min-free", err)
