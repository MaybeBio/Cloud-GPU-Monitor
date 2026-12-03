import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLGpu, AutoDLRegion
from cloudgpu.cli import main
from cloudgpu.errors import AuthRequiredError
from cloudgpu.models import GpuOffer


def autodl_offer(model, free, kind, region, machine_id=None, price=None):
    return GpuOffer(
        platform="autodl",
        service_kind=kind,
        gpu_model=model,
        display_name=model,
        description="m-1",
        gpu_memory_gb=24,
        free=free,
        total=4,
        region=region,
        machine_id=machine_id,
        price_per_hour=price,
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-03T12:00:00Z",
        extra={"highest_cuda_version": "12.8", "cpu_name": "Xeon"},
    )


class FakeAutoDLWatch:
    platform = "autodl"

    def __init__(self, offers=None, machines=None, models=None):
        self.offers = offers or [
            autodl_offer("RTX 4090", 1, "region", "西北B区")
        ]
        self.machines = machines or [
            autodl_offer(
                "RTX 4090", 1, "machine", "西北B区", "m-1", 2.5
            )
        ]
        self.models = models or [
            AutoDLGpu("RTX 4090", 24, None, None, None, None)
        ]
        self.calls = []
        self.required = False

    def require_token(self):
        self.required = True
        return "tok"

    def list_models(self):
        self.calls.append(("models",))
        return self.models

    def list_regions(self):
        self.calls.append(("regions",))
        return [
            AutoDLRegion(
                "west-B", "西北B区", "westDC3", "all", "all", None
            ),
            AutoDLRegion(
                "bj-B1", "北京B区", "beijingDC2", "all", "all", None
            ),
        ]

    def list_offers(self, *, kind=None, regions=None, models=None):
        self.calls.append(
            ("offers", kind, tuple(regions or ()), tuple(models or ()))
        )
        return self.offers

    def list_machines(self, *, region, gpu_model, min_idle=1, **kwargs):
        self.calls.append(("machines", region, gpu_model, min_idle))
        return self.machines


class MissingTokenAutoDL(FakeAutoDLWatch):
    def require_token(self):
        raise AuthRequiredError(
            "缺少 AutoDL token。请设置 CLOUDGPU_AUTODL_TOKEN"
        )


class ExpiredTokenAutoDL(FakeAutoDLWatch):
    def require_token(self):
        raise AuthRequiredError(
            "AutoDL token 已过期，请重新获取"
        )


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


class AutoDLWatchCliTests(unittest.TestCase):
    def test_region_once_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAutoDLWatch()
            code, out, _ = run_cli(
                [
                    "watch", "--platform", "autodl", "--scope", "region",
                    "--region", "西北B区", "--gpu", "4090",
                    "--once", "--json", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["kind"], "region")
            self.assertIn(
                ("offers", "region", ("西北B区",), ("4090",)),
                fake.calls,
            )
            self.assertTrue(fake.required)

    def test_machine_once_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAutoDLWatch()
            code, out, _ = run_cli(
                [
                    "watch", "--platform", "autodl", "--scope", "machine",
                    "--region", "西北B区", "--gpu", "RTX 4090",
                    "--once", "--json", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["kind"], "machine")
            self.assertIn(
                ("machines", "西北B区", "RTX 4090", 1),
                fake.calls,
            )

    def test_missing_token_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "autodl", "--scope", "region",
                "--once",
            ],
            MissingTokenAutoDL(),
        )
        self.assertEqual(code, 2)
        self.assertIn("CLOUDGPU_AUTODL_TOKEN", err)

    def test_expired_token_prints_hint(self):
        code, _, err = run_cli(
            ["watch", "--platform", "autodl", "--once"],
            ExpiredTokenAutoDL(),
        )
        self.assertEqual(code, 2)
        self.assertIn("过期", err)
        self.assertIn("autodl.token", err)

    def test_autodl_with_kind_exit_two(self):
        code, _, err = run_cli(
            ["watch", "--platform", "autodl", "--kind", "cloud", "--once"],
            FakeAutoDLWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("kind", err)

    def test_mornai_with_scope_exit_two(self):
        code, _, err = run_cli(
            ["watch", "--scope", "region", "--once"],
            FakeAutoDLWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("scope", err)

    def test_machine_multiple_regions_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "autodl", "--scope", "machine",
                "--region", "西北B区", "--region", "北京B区",
                "--gpu", "RTX 4090", "--once",
            ],
            FakeAutoDLWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("region", err)

    def test_machine_multiple_gpus_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "autodl", "--scope", "machine",
                "--region", "西北B区",
                "--gpu", "RTX 4090", "--gpu", "A100",
                "--once",
            ],
            FakeAutoDLWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("gpu", err)

    def test_machine_unknown_model_exit_two(self):
        code, _, err = run_cli(
            [
                "watch", "--platform", "autodl", "--scope", "machine",
                "--region", "西北B区", "--gpu", "不存在",
                "--once",
            ],
            FakeAutoDLWatch(),
        )
        self.assertEqual(code, 2)
        self.assertIn("型号", err)

    def test_region_unknown_region_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAutoDLWatch()
            code, _, err = run_cli(
                [
                    "watch", "--platform", "autodl", "--scope", "region",
                    "--region", "不存在", "--once",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 2)
            self.assertIn("地区", err)
            self.assertFalse(
                any(call[0] == "offers" for call in fake.calls)
            )

    def test_machine_unknown_region_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAutoDLWatch()
            code, _, err = run_cli(
                [
                    "watch", "--platform", "autodl", "--scope", "machine",
                    "--region", "不存在", "--gpu", "RTX 4090", "--once",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 2)
            self.assertIn("地区", err)
            self.assertFalse(
                any(call[0] == "machines" for call in fake.calls)
            )

    def test_region_multiple_regions_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAutoDLWatch()
            code, _, _ = run_cli(
                [
                    "watch", "--platform", "autodl", "--scope", "region",
                    "--region", "西北B区", "--region", "北京B区",
                    "--gpu", "4090", "--once", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                fake,
            )
            self.assertEqual(code, 0)
            self.assertIn(
                ("offers", "region", ("西北B区", "北京B区"), ("4090",)),
                fake.calls,
            )
