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


class LifecycleFakeAutoDL(FakeAutoDL):
    def __init__(self):
        self.calls = []

    def list_instances(self, **kwargs):
        from types import SimpleNamespace
        return [
            SimpleNamespace(
                uuid="inst-1", name="a", status="running",
                gpu_name="RTX 4090", gpu_count=1,
                region="西北B区", machine_id="m-1", raw={},
            )
        ]

    def power_off(self, uuid):
        self.calls.append(("off", uuid))
        return {}

    def power_on(self, uuid):
        self.calls.append(("on", uuid))
        return {}

    def wallet_balance(self):
        return {"assets": 12345, "voucher_balance": 5000}


class LifecycleCliTests(unittest.TestCase):
    def run_cli(self, argv, adapter):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, adapter=adapter)
        return code, out.getvalue(), err.getvalue()

    def test_stop_dry_run_does_not_call(self):
        adapter = LifecycleFakeAutoDL()
        code, out, _ = self.run_cli(
            ["autodl", "stop", "inst-1"], adapter
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.calls, [])
        self.assertIn("dry-run", out)

    def test_stop_execute_calls_adapter(self):
        adapter = LifecycleFakeAutoDL()
        code, out, _ = self.run_cli(
            ["autodl", "stop", "inst-1", "--execute"], adapter
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.calls, [("off", "inst-1")])
        self.assertIn("关机", out)

    def test_stop_dry_run_json(self):
        adapter = LifecycleFakeAutoDL()
        code, out, _ = self.run_cli(
            ["autodl", "stop", "inst-1", "--json"], adapter
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "dry-run")
        self.assertEqual(adapter.calls, [])

    def test_balance_query_failure_message(self):
        class BadBalance(LifecycleFakeAutoDL):
            def wallet_balance(self):
                raise AuthFailedError("登录态失效")

        code, _, err = self.run_cli(
            ["autodl", "balance"], BadBalance()
        )
        self.assertEqual(code, 3)
        self.assertNotIn("结果可能未知", err)

    def test_start_execute_calls_adapter(self):
        adapter = LifecycleFakeAutoDL()
        code, _, _ = self.run_cli(
            ["autodl", "start", "inst-1", "--execute"], adapter
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.calls, [("on", "inst-1")])

    def test_unknown_uuid_exit_two(self):
        adapter = LifecycleFakeAutoDL()
        code, _, err = self.run_cli(
            ["autodl", "stop", "nope", "--execute"], adapter
        )
        self.assertEqual(code, 2)
        self.assertIn("实例不存在", err)
        self.assertEqual(adapter.calls, [])

    def test_expiring_helper(self):
        from datetime import datetime, timezone
        from cloudgpu.cli import _expires_within

        now = datetime(2026, 12, 5, tzinfo=timezone.utc)
        self.assertTrue(_expires_within(
            "2026-12-07T00:00:00Z", 3, now
        ))
        self.assertFalse(_expires_within(
            "2026-12-20T00:00:00Z", 3, now
        ))
        self.assertFalse(_expires_within(None, 3, now))

    def test_balance(self):
        code, out, _ = self.run_cli(
            ["autodl", "balance", "--json"], LifecycleFakeAutoDL()
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertAlmostEqual(payload["assets"], 12.345)
        self.assertAlmostEqual(payload["voucher_balance"], 5.0)

    def test_balance_below_min_returns_three(self):
        code, _, err = self.run_cli(
            ["autodl", "balance", "--min", "20"],
            LifecycleFakeAutoDL(),
        )
        self.assertEqual(code, 3)
        self.assertIn("低于阈值", err)
