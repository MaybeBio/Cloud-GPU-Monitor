import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.cli import main
from cloudgpu.errors import AdapterError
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
