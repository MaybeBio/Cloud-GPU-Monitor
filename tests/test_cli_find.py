import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.cli import main
from cloudgpu.errors import AuthRequiredError
from cloudgpu.models import GpuOffer


def make_offer(model="RTX4090", price=None):
    return GpuOffer(
        platform="mornai",
        service_kind="cloud",
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=24,
        free=1,
        total=1,
        price_per_hour=price,
        charge_type="payg",
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


class FakeMornAI:
    platform = "mornai"

    def __init__(self, offers=None, error=None):
        self.offers = list(offers or [])
        self.error = error
        self.calls = []

    def list_offers(self, *, kind=None):
        self.calls.append(kind)
        if self.error:
            raise self.error
        return list(self.offers)


class FakeAutoDL:
    platform = "autodl"

    def require_token(self):
        raise AuthRequiredError("缺少 AutoDL token。autodl.token")


class FakeMatpool:
    platform = "matpool"

    def __init__(self, machines=None):
        self.machines = list(machines or [])
        self.calls = []

    def list_models(self):
        return [{"name": "NVIDIA RTX 4090", "count": 1, "min_price": 3}]

    def list_regions(self):
        return [{"name": "13区", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.machines)


def write_config(directory):
    path = Path(directory) / "config.json"
    path.write_text(
        json.dumps(
            {
                "interval": 30,
                "jitter": 5,
                "state_file": str(Path(directory) / "state.json"),
                "notify": ["terminal"],
                "targets": [
                    {
                        "name": "mornai",
                        "platform": "mornai",
                        "gpu": ["4090"],
                    },
                    {
                        "name": "autodl",
                        "platform": "autodl",
                        "scope": "region",
                        "gpu": ["4090"],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def run_cli(argv, adapters):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapters=adapters)
    return code, out.getvalue(), err.getvalue()


class FindCliTests(unittest.TestCase):
    def test_json_partial_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(tmp)
            code, out, err = run_cli(
                ["find", "--config", str(config), "--json"],
                {
                    "mornai": FakeMornAI([make_offer()]),
                    "autodl": FakeAutoDL(),
                },
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["targets_ok"], 1)
            self.assertEqual(payload["targets_total"], 2)
            self.assertEqual(len(payload["offers"]), 1)
            self.assertEqual(payload["offers"][0]["target"], "mornai")
            self.assertEqual(len(payload["errors"]), 1)
            self.assertEqual(payload["errors"][0]["target"], "autodl")

    def test_all_fail_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {
                                "name": "autodl",
                                "platform": "autodl",
                                "scope": "region",
                                "gpu": ["4090"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            code, out, _ = run_cli(
                ["find", "--config", str(path), "--json"],
                {"autodl": FakeAutoDL()},
            )
            self.assertEqual(code, 3)
            payload = json.loads(out)
            self.assertEqual(payload["targets_ok"], 0)
            self.assertEqual(len(payload["errors"]), 1)

    def test_text_output_with_error_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(tmp)
            code, out, err = run_cli(
                ["find", "--config", str(config)],
                {
                    "mornai": FakeMornAI([make_offer()]),
                    "autodl": FakeAutoDL(),
                },
            )
            self.assertEqual(code, 0)
            self.assertIn("FREE/TOTAL", out)
            self.assertIn("RTX4090", out)
            self.assertIn("错误", err)
            self.assertIn("autodl", err)
            self.assertIn("target", err)

    def test_platform_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {
                                "name": "mornai",
                                "platform": "mornai",
                                "gpu": ["4090"],
                            },
                            {
                                "name": "matpool",
                                "platform": "matpool",
                                "gpu": "4090",
                                "region": "13区",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            matpool = FakeMatpool()
            code, out, _ = run_cli(
                [
                    "find", "--config", str(path),
                    "--platform", "mornai", "--json",
                ],
                {
                    "mornai": FakeMornAI([make_offer()]),
                    "matpool": matpool,
                },
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["targets_total"], 1)
            self.assertEqual(matpool.calls, [])

    def test_platform_filter_no_match_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(tmp)
            code, _, err = run_cli(
                [
                    "find", "--config", str(config),
                    "--platform", "gpugeek",
                ],
                {"mornai": FakeMornAI(), "autodl": FakeAutoDL()},
            )
            self.assertEqual(code, 2)
            self.assertIn("没有匹配的 target", err)

    def test_gpu_filter_narrows_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {
                                "name": "mornai",
                                "platform": "mornai",
                            },
                            {
                                "name": "autodl",
                                "platform": "autodl",
                                "scope": "region",
                                "gpu": ["4090"],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            code, out, _ = run_cli(
                [
                    "find", "--config", str(path),
                    "--gpu", "4090", "--json",
                ],
                {
                    "mornai": FakeMornAI(
                        [make_offer("RTX4090"), make_offer("A100")]
                    ),
                    "autodl": FakeAutoDL(),
                },
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(
                [item["gpu_model"] for item in payload["offers"]],
                ["RTX4090"],
            )

    def test_config_error_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run_cli(
                ["find", "--config", str(Path(tmp) / "missing.json")],
                {},
            )
            self.assertEqual(code, 2)
            self.assertIn("错误", err)

    def test_invalid_utf8_config_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_bytes(b"\xff\xfe\x00")
            code, _, err = run_cli(
                ["find", "--config", str(path)],
                {},
            )
            self.assertEqual(code, 2)
            self.assertIn("错误", err)

    def test_empty_result_prints_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "targets": [
                            {
                                "name": "mornai",
                                "platform": "mornai",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            code, out, err = run_cli(
                ["find", "--config", str(path)],
                {"mornai": FakeMornAI([])},
            )
            self.assertEqual(code, 0)
            self.assertIn("FREE/TOTAL", out)
            self.assertIn("没有符合条件的空闲资源", out)
