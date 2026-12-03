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
from cloudgpu.watch import WatchOptions, WatchState, run_watch


def make_offer(model, free, kind="cloud"):
    return GpuOffer(
        platform="mornai",
        service_kind=kind,
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=24,
        free=free,
        url="https://www.mornai.cn/store/list",
        checked_at="2026-12-03T12:00:00Z",
    )


class FakeAdapter:
    platform = "mornai"

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def list_offers(self, *, kind=None):
        self.calls.append(kind)
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeNotifier:
    name = "fake"

    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append(event)


class WatchLoopTests(unittest.TestCase):
    def test_once_sends_event_and_saves_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WatchState()
            notifier = FakeNotifier()
            options = WatchOptions(
                platform="mornai",
                kinds=("cloud",),
                gpu_patterns=("4090",),
                min_free=1,
                interval=30,
                jitter=5,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            code = run_watch(
                FakeAdapter([[make_offer("RTX4090_48", 1)]]),
                notifier,
                state,
                options,
            )
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in notifier.events], ["available"])
            self.assertTrue((Path(tmp) / "state.json").exists())

    def test_continuous_availability_does_not_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WatchState()
            notifier = FakeNotifier()
            options = WatchOptions(
                platform="mornai",
                kinds=("cloud",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=False,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            code = run_watch(
                FakeAdapter([[make_offer("X", 1)], [make_offer("X", 1)]]),
                notifier,
                state,
                options,
                sleeper=lambda seconds: None,
                max_cycles=2,
            )
            self.assertEqual(code, 0)
            self.assertEqual(len(notifier.events), 1)

    def test_state_save_failure_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WatchState()
            notifier = FakeNotifier()
            options = WatchOptions(
                platform="mornai",
                kinds=("cloud",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp),
            )
            err = io.StringIO()
            with redirect_stderr(err):
                code = run_watch(
                    FakeAdapter([[make_offer("X", 1)]]),
                    notifier,
                    state,
                    options,
                )
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in notifier.events], ["available"])
            self.assertIn("状态保存失败", err.getvalue())

    def test_failure_does_not_update_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WatchState()
            state.inventory["mornai|cloud|X"] = {"free": 1, "checked_at": "t"}
            options = WatchOptions(
                platform="mornai",
                kinds=("cloud",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()
            code = run_watch(
                FakeAdapter([AdapterError("down")]), notifier, state, options
            )
            self.assertEqual(code, 3)
            self.assertEqual(state.inventory["mornai|cloud|X"]["free"], 1)
            self.assertEqual([e.kind for e in notifier.events], ["failure"])


def run_cli(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, **kwargs)
    return code, out.getvalue(), err.getvalue()


class CliWatchTests(unittest.TestCase):
    def test_once_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            notifier = FakeNotifier()
            code, _, _ = run_cli(
                ["watch", "--once", "--quiet", "--state-file", str(Path(tmp) / "s.json")],
                adapter=FakeAdapter([[make_offer("X", 1)]]),
                notifiers=[notifier],
                state=WatchState(),
                sleeper=lambda seconds: None,
            )
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in notifier.events], ["available"])

    def test_json_once_outputs_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = run_cli(
                [
                    "watch", "--once", "--json", "--quiet",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                adapter=FakeAdapter([[make_offer("X", 1)]]),
                notifiers=[],
                state=WatchState(),
                sleeper=lambda seconds: None,
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertIn("events", payload)
            self.assertIn("inventory", payload)
            self.assertIn("failures", payload)

    def test_lock_busy_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            lock = FileLock(Path(str(state_path) + ".lock"))
            lock.acquire()
            try:
                code, _, err = run_cli(
                    [
                        "watch", "--once", "--quiet",
                        "--state-file", str(state_path),
                    ],
                    adapter=FakeAdapter([[make_offer("X", 1)]]),
                    state=WatchState(),
                )
            finally:
                lock.release()
            self.assertEqual(code, 3)
            self.assertIn("状态文件", err)

    def test_gpushare_flags_rejected_for_mornai(self):
        code, _, err = run_cli(
            ["watch", "--max-price", "3", "--once"],
            adapter=FakeAdapter([]),
        )
        self.assertEqual(code, 2)
        self.assertIn("仅 gpushare", err)

    def test_interval_below_five_returns_two(self):
        code, _, err = run_cli(
            ["watch", "--interval", "4"],
            adapter=FakeAdapter([]),
            notifiers=[],
            state=WatchState(),
        )
        self.assertEqual(code, 2)
        self.assertIn("interval", err)

    def test_min_free_zero_returns_two(self):
        code, _, err = run_cli(
            ["watch", "--min-free", "0"],
            adapter=FakeAdapter([]),
            notifiers=[],
            state=WatchState(),
        )
        self.assertEqual(code, 2)
        self.assertIn("min-free", err)

    def test_missing_wecom_env_returns_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run_cli(
                [
                    "watch", "--notify", "wecom", "--once",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                adapter=FakeAdapter([[]]),
                state=WatchState(),
                env={},
            )
            self.assertEqual(code, 2)
            self.assertIn("CLOUDGPU_WECOM_WEBHOOK", err)

    def test_json_with_terminal_notify_keeps_stdout_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = run_cli(
                [
                    "watch", "--once", "--json", "--notify", "terminal",
                    "--state-file", str(Path(tmp) / "s.json"),
                ],
                adapter=FakeAdapter([[make_offer("X", 1)]]),
                state=WatchState(),
                env={},
                sleeper=lambda seconds: None,
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(
                [event["kind"] for event in payload["events"]],
                ["available"],
            )
            self.assertIn("[available]", err)

    def test_json_without_once_returns_two(self):
        code, _, err = run_cli(
            ["watch", "--json"],
            adapter=FakeAdapter([]),
            notifiers=[],
            state=WatchState(),
        )
        self.assertEqual(code, 2)
        self.assertIn("once", err)
