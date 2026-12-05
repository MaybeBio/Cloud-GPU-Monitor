import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.cli import main
from cloudgpu.errors import AdapterError, AuthRequiredError
from cloudgpu.lock import FileLock
from cloudgpu.models import GpuOffer
from cloudgpu.watch import WatchState


class FakeMornAI:
    platform = "mornai"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def list_offers(self, *, kind=None):
        self.calls.append(kind)
        if self.fail:
            raise AdapterError("down")
        return [
            GpuOffer(
                platform="mornai",
                service_kind=kind,
                gpu_model="RTX4090",
                display_name="RTX4090",
                description="",
                gpu_memory_gb=24,
                free=1,
                total=1,
                url="https://www.mornai.cn/store/list",
                checked_at="2026-12-04T12:00:00Z",
            )
        ]


class FakeGongji:
    platform = "gongji"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.token_calls = 0

    def require_token(self):
        self.token_calls += 1
        if self.error == "token":
            raise AuthRequiredError("缺少共绩 token。gongji.token")
        return "tok"

    def list_models(self):
        return [
            {
                "name": "4090 x1 (24G/16C/64G)",
                "count": 1,
                "min_price": 2.52,
            }
        ]

    def list_regions(self):
        return [{"name": "广东", "count": 1}]

    def list_resources(self, **kwargs):
        self.calls.append(kwargs)
        if self.error == "token":
            raise AuthRequiredError("缺少共绩 token。gongji.token")
        return [
            GpuOffer(
                platform="gongji",
                service_kind="region",
                gpu_model="4090 x1 (24G/16C/64G)",
                display_name="4090 x1 (24G/16C/64G)",
                description="RTX 4090",
                gpu_memory_gb=24,
                free=3,
                total=None,
                region="广东",
                price_per_hour=2.52,
                url="https://www.gongjiyun.com",
                checked_at="2026-12-04T12:00:00Z",
            )
        ]


class FakeMatpool:
    platform = "matpool"

    def __init__(self):
        self.calls = []

    def list_models(self):
        return [
            {
                "name": "NVIDIA GeForce RTX 4090",
                "count": 1,
                "min_price": 2.2,
            }
        ]

    def list_regions(self):
        return [{"name": "13区", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(kwargs)
        return [
            GpuOffer(
                platform="matpool",
                service_kind="machine",
                gpu_model="NVIDIA GeForce RTX 4090",
                display_name="NVIDIA GeForce RTX 4090",
                description="Xeon",
                gpu_memory_gb=24,
                free=1,
                total=8,
                region="13区",
                machine_id="2794",
                price_per_hour=2.2,
                url="https://matpool.com/host-market/gpu",
                checked_at="2026-12-04T12:00:00Z",
            )
        ]


class FakeGPUGeek:
    platform = "gpugeek"

    def __init__(self):
        self.calls = []
        self.scan_calls = []

    def list_models(self):
        return [
            {"name": "A100-SXM4-80G", "count": 1, "min_price": 6.01}
        ]

    def list_regions(self):
        return [{"name": "西北一区", "count": 1}]

    def _offer(self):
        return GpuOffer(
            platform="gpugeek",
            service_kind="cloud",
            gpu_model="A100-SXM4-80G",
            display_name="A100-SXM4-80G",
            description="AMD EPYC 7763",
            gpu_memory_gb=80,
            free=1,
            total=8,
            region="西北一区",
            machine_id="qingyang-a|A100-SXM4-80G|AMD EPYC 7763|31c|127g|80g",
            price_per_hour=6.01,
            charge_type="payg",
            url="https://gpugeek.com/computing-power-list",
            checked_at="2026-12-04T12:00:00Z",
            extra={"cpu_name": "AMD EPYC 7763"},
        )

    def list_offers(self, **kwargs):
        if (
            kwargs.get("min_free") == 0
            and kwargs.get("gpu_model") is None
            and kwargs.get("region") is None
        ):
            self.scan_calls.append(kwargs)
            return [self._offer()]
        self.calls.append(kwargs)
        return [self._offer()]


def write_gpugeek_config(directory, state_file):
    path = Path(directory) / "gpugeek-config.json"
    path.write_text(
        json.dumps(
            {
                "interval": 30,
                "jitter": 5,
                "state_file": str(state_file),
                "notify": ["terminal"],
                "targets": [
                    {
                        "name": "gpugeek-a100",
                        "platform": "gpugeek",
                        "gpu": "A100",
                        "region": "西北",
                        "min_free": 1,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def write_matpool_config(directory, state_file):
    path = Path(directory) / "matpool-config.json"
    path.write_text(
        json.dumps(
            {
                "interval": 30,
                "jitter": 5,
                "state_file": str(state_file),
                "notify": ["terminal"],
                "targets": [
                    {
                        "name": "matpool-4090",
                        "platform": "matpool",
                        "gpu": "4090",
                        "region": "13区",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def write_gongji_config(directory, state_file):
    path = Path(directory) / "gongji-config.json"
    path.write_text(
        json.dumps(
            {
                "interval": 30,
                "jitter": 5,
                "state_file": str(state_file),
                "notify": ["terminal"],
                "platforms": {
                    "gongji": {
                        "token_file": "~/.cloudgpu/gongji.token"
                    }
                },
                "targets": [
                    {
                        "name": "gongji-4090",
                        "platform": "gongji",
                        "gpu": "4090",
                        "region": "广东",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def write_config(directory, state_file):
    path = Path(directory) / "config.json"
    path.write_text(
        json.dumps(
            {
                "interval": 30,
                "jitter": 5,
                "state_file": str(state_file),
                "notify": ["terminal"],
                "targets": [
                    {
                        "name": "cloud",
                        "platform": "mornai",
                        "kind": "cloud",
                        "gpu": ["4090"],
                    },
                    {
                        "name": "container",
                        "platform": "mornai",
                        "kind": "container",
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
        code = main(
            argv,
            adapters=adapters,
            state=WatchState(),
            sleeper=lambda seconds: None,
        )
    return code, out.getvalue(), err.getvalue()


class ConfigWatchCliTests(unittest.TestCase):
    def test_once_json_two_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            config = write_config(tmp, state_path)
            fake = FakeMornAI()
            code, out, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--once", "--json", "--quiet",
                ],
                {"mornai": fake},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(
                [job["name"] for job in payload["jobs"]],
                ["cloud", "container"],
            )
            self.assertEqual(
                sum(len(job["events"]) for job in payload["jobs"]),
                2,
            )
            self.assertTrue(state_path.exists())
            self.assertEqual(sorted(fake.calls), ["cloud", "container"])

    def test_state_file_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_state = Path(tmp) / "config-state.json"
            override = Path(tmp) / "override-state.json"
            config = write_config(tmp, config_state)
            code, _, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--state-file", str(override),
                    "--once", "--json", "--quiet",
                ],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 0)
            self.assertTrue(override.exists())
            self.assertFalse(config_state.exists())

    def test_config_error_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            code, _, err = run_cli(
                ["watch", "--config", str(path), "--once"],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 2)
            self.assertIn("JSON", err)
            code, _, _ = run_cli(
                ["watch", "--config", str(Path(tmp) / "missing.json")],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 2)

    def test_mixing_target_args_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(
                tmp, Path(tmp) / "state.json"
            )
            code, _, err = run_cli(
                [
                    "watch", "--config", str(config),
                    "--gpu", "4090", "--once",
                ],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 2)
            self.assertIn("混用", err)

    def test_config_explicit_overrides_exit_two(self):
        for flag, value in (
            ("--interval", "7"),
            ("--jitter", "2"),
            ("--min-free", "1"),
        ):
            with self.subTest(flag=flag):
                with tempfile.TemporaryDirectory() as tmp:
                    config = write_config(
                        tmp, Path(tmp) / "state.json"
                    )
                    code, _, err = run_cli(
                        [
                            "watch", "--config", str(config),
                            flag, value, "--once",
                        ],
                        {"mornai": FakeMornAI()},
                    )
                    self.assertEqual(code, 2)
                    self.assertIn("混用", err)

    def test_platform_mixing_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(
                tmp, Path(tmp) / "state.json"
            )
            code, _, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--platform", "mornai", "--once",
                ],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 2)

    def test_lock_busy_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            config = write_config(tmp, state_path)
            lock = FileLock(Path(str(state_path) + ".lock"))
            lock.acquire()
            try:
                code, _, err = run_cli(
                    [
                        "watch", "--config", str(config),
                        "--once",
                    ],
                    {"mornai": FakeMornAI()},
                )
            finally:
                lock.release()
            self.assertEqual(code, 3)
            self.assertIn("状态文件", err)

    def test_all_jobs_fail_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(
                tmp, Path(tmp) / "state.json"
            )
            code, _, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--once", "--quiet",
                ],
                {"mornai": FakeMornAI(fail=True)},
            )
            self.assertEqual(code, 3)

    def test_json_with_terminal_notify_keeps_stdout_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(
                tmp, Path(tmp) / "state.json"
            )
            code, out, err = run_cli(
                [
                    "watch", "--config", str(config),
                    "--json", "--notify", "terminal",
                    "--once",
                ],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(len(payload["jobs"]), 2)
            self.assertIn("[available]", err)

    def test_gongji_config_once_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_gongji_config(
                tmp, Path(tmp) / "state.json"
            )
            fake = FakeGongji()
            code, out, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--once", "--json", "--quiet",
                ],
                {"gongji": fake},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["jobs"][0]["name"], "gongji-4090")
            self.assertEqual(len(payload["jobs"][0]["events"]), 1)
            self.assertEqual(fake.token_calls, 0)
            self.assertEqual(fake.calls[0]["gpu_model"], "4090")
            self.assertEqual(fake.calls[0]["region"], "广东")

    def test_gongji_missing_token_is_target_failure_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_gongji_config(
                tmp, Path(tmp) / "state.json"
            )
            code, _, err = run_cli(
                ["watch", "--config", str(config), "--once"],
                {"gongji": FakeGongji(error="token")},
            )
            self.assertEqual(code, 3)
            self.assertIn("gongji.token", err)

    def test_bad_target_does_not_stop_good_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "interval": 30,
                        "jitter": 5,
                        "state_file": str(Path(tmp) / "state.json"),
                        "notify": ["terminal"],
                        "targets": [
                            {
                                "name": "gongji",
                                "platform": "gongji",
                                "gpu": "4090",
                                "region": "广东",
                            },
                            {
                                "name": "mornai",
                                "platform": "mornai",
                                "gpu": ["4090"],
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            code, out, _ = run_cli(
                [
                    "watch", "--config", str(path),
                    "--once", "--json", "--quiet",
                ],
                {
                    "gongji": FakeGongji(error="token"),
                    "mornai": FakeMornAI(),
                },
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            jobs = {job["name"]: job for job in payload["jobs"]}
            self.assertEqual(
                [e["kind"] for e in jobs["gongji"]["events"]],
                ["failure"],
            )
            self.assertEqual(
                [e["kind"] for e in jobs["mornai"]["events"]],
                ["available"],
            )

    def test_matpool_config_once_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_matpool_config(
                tmp, Path(tmp) / "state.json"
            )
            fake = FakeMatpool()
            code, out, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--once", "--json", "--quiet",
                ],
                {"matpool": fake},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(
                payload["jobs"][0]["name"], "matpool-4090"
            )
            self.assertEqual(len(payload["jobs"][0]["events"]), 1)
            self.assertEqual(fake.calls[0]["gpu_model"], "4090")
            self.assertEqual(fake.calls[0]["region"], "13区")

    def test_notify_override_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_config(
                tmp, Path(tmp) / "state.json"
            )
            code, _, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--notify", "terminal",
                    "--once", "--quiet",
                ],
                {"mornai": FakeMornAI()},
            )
            self.assertEqual(code, 0)

    def test_gpugeek_config_once_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_gpugeek_config(
                tmp, Path(tmp) / "state.json"
            )
            fake = FakeGPUGeek()
            code, out, _ = run_cli(
                [
                    "watch", "--config", str(config),
                    "--once", "--json", "--quiet",
                ],
                {"gpugeek": fake},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(
                payload["jobs"][0]["name"], "gpugeek-a100"
            )
            self.assertEqual(len(payload["jobs"][0]["events"]), 1)
            self.assertEqual(fake.calls[0]["gpu_model"], "A100")
            self.assertEqual(fake.calls[0]["region"], "西北")
            self.assertEqual(fake.calls[0]["min_free"], 1)
