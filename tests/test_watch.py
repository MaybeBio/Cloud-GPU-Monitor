import tempfile
import unittest
from pathlib import Path

from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer
from cloudgpu.watch import WatchState, evaluate_failure, evaluate_success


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


class EdgeTests(unittest.TestCase):
    def test_first_available_alerts_once(self):
        state = WatchState()
        events = evaluate_success(
            [make_offer("RTX4090_48", 1)],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=("4090",),
            min_free=1,
            checked_at="2026-12-03T12:00:00Z",
        )
        self.assertEqual([e.kind for e in events], ["available"])
        again = evaluate_success(
            [make_offer("RTX4090_48", 1)],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=("4090",),
            min_free=1,
            checked_at="2026-12-03T12:00:01Z",
        )
        self.assertEqual(again, [])

    def test_drop_then_return_alerts_again(self):
        state = WatchState()
        args = dict(
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=("4090",),
            min_free=1,
            checked_at="2026-12-03T12:00:00Z",
        )
        evaluate_success([make_offer("RTX4090_48", 1)], state, **args)
        evaluate_success([make_offer("RTX4090_48", 0)], state, **args)
        events = evaluate_success([make_offer("RTX4090_48", 1)], state, **args)
        self.assertEqual([e.kind for e in events], ["available"])

    def test_threshold_crossing(self):
        state = WatchState()
        args = dict(
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=2,
            checked_at="2026-12-03T12:00:00Z",
        )
        self.assertEqual(
            evaluate_success([make_offer("X", 1)], state, **args), []
        )
        events = evaluate_success([make_offer("X", 2)], state, **args)
        self.assertEqual([e.kind for e in events], ["available"])

    def test_absent_model_resets_to_zero(self):
        state = WatchState()
        args = dict(
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="2026-12-03T12:00:00Z",
        )
        evaluate_success([make_offer("X", 1)], state, **args)
        evaluate_success([], state, **args)
        events = evaluate_success([make_offer("X", 1)], state, **args)
        self.assertEqual([e.kind for e in events], ["available"])

    def test_available_body_mentions_mornai_platform_scope(self):
        state = WatchState()
        events = evaluate_success(
            [make_offer("X", 1)],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="2026-12-03T12:00:00Z",
        )
        self.assertIn("全平台", events[0].body)

    def test_kinds_are_isolated(self):
        state = WatchState()
        args = dict(
            platform="mornai",
            gpu_patterns=(),
            min_free=1,
            checked_at="2026-12-03T12:00:00Z",
        )
        evaluate_success(
            [make_offer("X", 1, "cloud")], state, kinds=("cloud",), **args
        )
        events = evaluate_success(
            [make_offer("X", 1, "container")],
            state,
            kinds=("container",),
            **args,
        )
        self.assertEqual([e.kind for e in events], ["available"])


class FailureTests(unittest.TestCase):
    def test_failure_alerts_once_then_recovery(self):
        state = WatchState()
        first = evaluate_failure(
            "mornai", "cloud", AdapterError("down"), state,
            "2026-12-03T12:00:00Z",
        )
        second = evaluate_failure(
            "mornai", "cloud", AdapterError("down"), state,
            "2026-12-03T12:00:01Z",
        )
        self.assertEqual([e.kind for e in first], ["failure"])
        self.assertEqual(second, [])
        recovered = evaluate_success(
            [],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="2026-12-03T12:00:02Z",
        )
        self.assertEqual([e.kind for e in recovered], ["recovery"])

    def test_failure_does_not_clear_inventory(self):
        state = WatchState()
        evaluate_success(
            [make_offer("X", 1)],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t1",
        )
        evaluate_failure("mornai", "cloud", AdapterError("down"), state, "t2")
        self.assertEqual(state.inventory["mornai|cloud|X"]["free"], 1)


class StateTests(unittest.TestCase):
    def test_roundtrip_and_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = WatchState()
            state.inventory["mornai|cloud|X"] = {"free": 1, "checked_at": "t"}
            state.failures["mornai|cloud"] = True
            state.save(path)
            loaded = WatchState.load(path)
            self.assertEqual(loaded.inventory, state.inventory)
            self.assertTrue(loaded.failures["mornai|cloud"])
            self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")

    def test_corrupt_file_warns_and_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{not json", encoding="utf-8")
            warnings = []
            state = WatchState.load(path, warn=warnings.append)
            self.assertEqual(state.inventory, {})
            self.assertEqual(len(warnings), 1)
