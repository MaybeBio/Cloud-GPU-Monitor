import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cloudgpu.cli import main
from cloudgpu.config import AppConfig, TargetConfig
from cloudgpu.doctor import checks_payload, run_doctor
from cloudgpu.errors import AdapterError
from cloudgpu.gongji_state import GongjiPendingStore
from cloudgpu.models import GpuOffer


def config(
    targets,
    state_file="/tmp/cloudgpu-doctor-state.json",
    platforms=None,
):
    return AppConfig(
        interval=30,
        jitter=5,
        state_file=state_file,
        notify=("terminal",),
        platforms=platforms or {},
        targets=tuple(targets),
    )


def target(name, platform, **options):
    options.setdefault("min_free", 1)
    return TargetConfig(name, platform, options)


def env_for(tmp):
    return {
        "CLOUDGPU_ORDERS_DB": str(Path(tmp) / "orders.db"),
        "CLOUDGPU_GONGJI_PENDING_DB": str(
            Path(tmp) / "pending.json"
        ),
        "CLOUDGPU_GONGJI_TTL_DB": str(Path(tmp) / "ttl.json"),
    }


def make_offer():
    return GpuOffer(
        platform="mornai",
        service_kind="cloud",
        gpu_model="RTX4090",
        display_name="RTX4090",
        description="",
        gpu_memory_gb=24,
        free=1,
        total=1,
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


class FakeMornAI:
    platform = "mornai"

    def __init__(self, error=None):
        self.error = error

    def list_offers(self, *, kind=None):
        if self.error:
            raise self.error
        return [make_offer()]


class DoctorTests(unittest.TestCase):
    def test_anonymous_config_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = run_doctor(
                config([target("m", "mornai")]),
                env=env_for(tmp),
            )
        self.assertFalse(
            [c for c in checks if c.status == "fail"]
        )

    def test_missing_autodl_token_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = run_doctor(
                config(
                    [
                        target(
                            "a", "autodl",
                            scope="region", gpu=("4090",),
                        )
                    ],
                    platforms={
                        "autodl": {
                            "token_file": str(
                                Path(tmp) / "missing.token"
                            )
                        }
                    },
                ),
                env=env_for(tmp),
            )
        self.assertTrue(
            any(
                c.name == "autodl.token"
                and c.status == "fail"
                for c in checks
            )
        )

    def test_token_file_permissions_warn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "autodl.token"
            path.write_text("not-a-jwt\n", encoding="utf-8")
            path.chmod(0o644)
            checks = run_doctor(
                config(
                    [
                        target(
                            "a", "autodl",
                            scope="region", gpu=("4090",),
                        )
                    ],
                    platforms={
                        "autodl": {
                            "token_file": str(path)
                        }
                    },
                ),
                env=env_for(tmp),
            )
        self.assertTrue(
            any(
                c.name == "autodl.token"
                and c.status == "warn"
                for c in checks
            )
        )

    def test_pending_warn(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = env_for(tmp)
            store = GongjiPendingStore(
                env["CLOUDGPU_GONGJI_PENDING_DB"]
            )
            store.add_submitting(
                name="x", image="i", mark="m",
                resource={}, ttl_seconds=60,
            )
            checks = run_doctor(
                config([target("m", "mornai")]), env=env
            )
        self.assertTrue(
            any(
                c.name == "gongji.pending"
                and c.status == "warn"
                for c in checks
            )
        )

    def test_corrupt_ttl_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = env_for(tmp)
            Path(env["CLOUDGPU_GONGJI_TTL_DB"]).write_text(
                "{bad", encoding="utf-8"
            )
            checks = run_doctor(
                config([target("m", "mornai")]), env=env
            )
        self.assertTrue(
            any(
                c.name == "gongji.ttl"
                and c.status == "fail"
                for c in checks
            )
        )

    def test_env_only_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ,
                {"CLOUDGPU_AUTODL_TOKEN": "tok"},
                clear=False,
            ):
                checks = run_doctor(
                    config(
                        [
                            target(
                                "a", "autodl",
                                scope="region", gpu=("4090",),
                            )
                        ],
                        platforms={
                            "autodl": {
                                "token_file": str(
                                    Path(tmp) / "missing.token"
                                )
                            }
                        },
                    )
                )
        self.assertFalse(
            any(
                c.name == "autodl.token"
                and c.status == "fail"
                for c in checks
            )
        )

    def test_orders_db_mode_unchanged(self):
        from cloudgpu.orders import OrderStore

        with tempfile.TemporaryDirectory() as tmp:
            env = env_for(tmp)
            store = OrderStore(env["CLOUDGPU_ORDERS_DB"])
            store.path.chmod(0o644)
            run_doctor(
                config([target("m", "mornai")]), env=env
            )
            mode = store.path.stat().st_mode & 0o777
        self.assertEqual(oct(mode), "0o644")

    def test_check_api_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = run_doctor(
                config([target("m", "mornai")]),
                env=env_for(tmp),
                check_api=True,
                adapters={"mornai": FakeMornAI()},
            )
        self.assertTrue(
            any(
                c.name == "api" and c.status == "ok"
                for c in checks
            )
        )

    def test_check_api_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = run_doctor(
                config([target("m", "mornai")]),
                env=env_for(tmp),
                check_api=True,
                adapters={
                    "mornai": FakeMornAI(
                        AdapterError("down")
                    )
                },
            )
        self.assertTrue(
            any(
                c.name == "api" and c.status == "fail"
                for c in checks
            )
        )


class DoctorCliTests(unittest.TestCase):
    def write_config(self, tmp, target_data):
        path = Path(tmp) / "config.json"
        data = {"targets": [target_data]}
        if target_data["platform"] == "autodl":
            data["platforms"] = {
                "autodl": {
                    "token_file": str(
                        Path(tmp) / "missing.token"
                    )
                }
            }
        path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    def run_cli(self, argv, env):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, env=env)
        return code, out.getvalue(), err.getvalue()

    def test_missing_config_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = self.run_cli(
                ["doctor", "--config", "/missing.json"],
                env_for(tmp),
            )
        self.assertEqual(code, 2)
        self.assertIn("错误", err)

    def test_failure_exit_three_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_config(
                tmp,
                {
                    "name": "a",
                    "platform": "autodl",
                    "scope": "region",
                    "gpu": ["4090"],
                },
            )
            code, out, _ = self.run_cli(
                ["doctor", "--config", str(path), "--json"],
                env_for(tmp),
            )
        self.assertEqual(code, 3)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertGreaterEqual(payload["failures"], 1)
        self.assertTrue(
            any(c["name"] == "autodl.token" for c in payload["checks"])
        )
