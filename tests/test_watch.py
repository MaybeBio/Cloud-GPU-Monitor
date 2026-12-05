import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
)
from cloudgpu.models import GpuOffer
from cloudgpu.watch import (
    WatchOptions,
    WatchState,
    evaluate_failure,
    evaluate_success,
    run_watch,
)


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


class FakeNotifier:
    name = "fake"

    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append(event)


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

    def test_auth_failure_gpushare_title_and_hint(self):
        events = evaluate_failure(
            "gpushare",
            "machine",
            AuthFailedError("登录态失效"),
            WatchState(),
            "t",
        )
        self.assertIn("凭据失效", events[0].title)
        self.assertIn("gpu_share_token", events[0].body)
        self.assertIn("gpushare.token", events[0].body)

    def test_auth_failure_autodl_hint(self):
        events = evaluate_failure(
            "autodl",
            "region",
            AuthFailedError("登录态失效"),
            WatchState(),
            "t",
        )
        self.assertIn("autodl.token", events[0].body)

    def test_normal_failure_stays_generic(self):
        events = evaluate_failure(
            "gpushare",
            "machine",
            AdapterError("down"),
            WatchState(),
            "t",
        )
        self.assertIn("监控失效", events[0].title)
        self.assertNotIn("凭据", events[0].body)

    def test_failure_scope_isolated(self):
        state = WatchState()
        first = evaluate_failure(
            "autodl",
            "region",
            AdapterError("a"),
            state,
            "t",
            scope="job-a",
        )
        second = evaluate_failure(
            "autodl",
            "region",
            AdapterError("b"),
            state,
            "t",
            scope="job-b",
        )
        self.assertEqual([e.kind for e in first], ["failure"])
        self.assertEqual([e.kind for e in second], ["failure"])
        self.assertEqual(
            evaluate_failure(
                "autodl",
                "region",
                AdapterError("a"),
                state,
                "t",
                scope="job-a",
            ),
            [],
        )
        self.assertIn("autodl|region|job-a", state.failures)
        self.assertIn("autodl|region|job-b", state.failures)

    def test_failure_scope_recovery_isolated(self):
        state = WatchState()
        evaluate_failure(
            "autodl", "region", AdapterError("a"), state, "t",
            scope="job-a",
        )
        evaluate_failure(
            "autodl", "region", AdapterError("b"), state, "t",
            scope="job-b",
        )
        recovered = evaluate_success(
            [],
            state,
            platform="autodl",
            kinds=("region",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
            failure_scope="job-a",
        )
        self.assertEqual([e.kind for e in recovered], ["recovery"])
        self.assertFalse(state.failures["autodl|region|job-a"])
        self.assertTrue(state.failures["autodl|region|job-b"])

    def test_legacy_failure_key_without_scope(self):
        state = WatchState()
        evaluate_failure(
            "autodl", "region", AdapterError("x"), state, "t"
        )
        self.assertIn("autodl|region", state.failures)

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

    def test_save_writes_version_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            WatchState().save(path)
            payload = json.loads(
                path.read_text(encoding="utf-8")
            )
            self.assertEqual(payload["version"], 2)

    def test_load_accepts_version_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text(
                '{"version": 1, "inventory": '
                '{"mornai|cloud|X": {"free": 1, "checked_at": "t"}}, '
                '"failures": {}}',
                encoding="utf-8",
            )
            state = WatchState.load(path)
            self.assertEqual(
                state.inventory,
                {"mornai|cloud|X": {"free": 1, "checked_at": "t"}},
            )

    def test_corrupt_file_warns_and_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{not json", encoding="utf-8")
            warnings = []
            state = WatchState.load(path, warn=warnings.append)
            self.assertEqual(state.inventory, {})
            self.assertEqual(len(warnings), 1)


class AutoDLKeyTests(unittest.TestCase):
    def test_region_keys_include_region(self):
        state = WatchState()
        offers = [
            autodl_offer("RTX 4090", 1, "region", "西北B区"),
            autodl_offer("RTX 4090", 2, "region", "北京B区"),
        ]
        events = evaluate_success(
            offers,
            state,
            platform="autodl",
            kinds=("region",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertEqual(len(events), 2)
        self.assertIn("autodl|region|西北B区|RTX 4090|", state.inventory)
        self.assertIn("autodl|region|北京B区|RTX 4090|", state.inventory)

    def test_machine_keys_include_machine_id(self):
        state = WatchState()
        offers = [
            autodl_offer("RTX 4090", 1, "machine", "西北B区", "m-1"),
            autodl_offer("RTX 4090", 2, "machine", "西北B区", "m-2"),
        ]
        events = evaluate_success(
            offers,
            state,
            platform="autodl",
            kinds=("machine",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertEqual(len(events), 2)
        self.assertIn(
            "autodl|machine|西北B区|RTX 4090|m-1", state.inventory
        )
        self.assertIn(
            "autodl|machine|西北B区|RTX 4090|m-2", state.inventory
        )

    def test_absent_region_resets_only_that_region(self):
        state = WatchState()
        args = dict(
            platform="autodl",
            kinds=("region",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        a = autodl_offer("X", 1, "region", "A")
        b = autodl_offer("X", 1, "region", "B")
        evaluate_success([a, b], state, **args)
        evaluate_success([a], state, **args)
        events = evaluate_success([a, b], state, **args)
        self.assertEqual([e.kind for e in events], ["available"])
        self.assertIn("B", events[0].title)

    def test_region_body_mentions_region_aggregate(self):
        state = WatchState()
        events = evaluate_success(
            [autodl_offer("RTX 4090", 1, "region", "西北B区")],
            state,
            platform="autodl",
            kinds=("region",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertIn("西北B区", events[0].title)
        self.assertIn("地区级", events[0].body)

    def test_machine_body_mentions_price_and_cpu(self):
        state = WatchState()
        events = evaluate_success(
            [
                autodl_offer(
                    "RTX 4090", 1, "machine", "西北B区", "m-1", 2.5
                )
            ],
            state,
            platform="autodl",
            kinds=("machine",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertIn("m-1", events[0].title)
        self.assertIn("2.50", events[0].body)
        self.assertIn("12.8", events[0].body)
        self.assertIn("Xeon", events[0].body)

    def test_reset_prefixes_limit_absent_reset(self):
        state = WatchState()
        args = dict(
            platform="autodl",
            kinds=("region",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        a = autodl_offer("X", 1, "region", "A")
        b = autodl_offer("X", 1, "region", "B")
        evaluate_success([a, b], state, **args)
        evaluate_success(
            [a],
            state,
            reset_prefixes=("autodl|region|A|",),
            **args,
        )
        self.assertEqual(
            state.inventory["autodl|region|B|X|"]["free"], 1
        )

    def test_reset_prefixes_limit_machine_reset(self):
        state = WatchState()
        args = dict(
            platform="autodl",
            kinds=("machine",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        m1 = autodl_offer("X", 1, "machine", "A", "m-1")
        m2 = autodl_offer("X", 1, "machine", "A", "m-2")
        m3 = autodl_offer("X", 1, "machine", "B", "m-3")
        evaluate_success([m1, m2, m3], state, **args)
        evaluate_success(
            [m1],
            state,
            reset_prefixes=("autodl|machine|A|X|",),
            **args,
        )
        self.assertEqual(
            state.inventory["autodl|machine|A|X|m-2"]["free"], 0
        )
        self.assertEqual(
            state.inventory["autodl|machine|B|X|m-3"]["free"], 1
        )

    def test_legacy_mornai_key_remains_three_segments(self):
        state = WatchState()
        events = evaluate_success(
            [make_offer("RTX4090_48", 1)],
            state,
            platform="mornai",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertEqual(len(events), 1)
        self.assertIn("mornai|cloud|RTX4090_48", state.inventory)


class TargetScopeTests(unittest.TestCase):
    def test_inventory_key_appends_target_suffix(self):
        key = WatchState.inventory_key(
            "autodl", "machine", "RTX 4090", "西北B区", "m-1",
            target="job-a",
        )
        self.assertEqual(
            key, "autodl|machine|西北B区|RTX 4090|m-1|job-a"
        )

    def test_two_targets_same_offer_alert_independently(self):
        offer = autodl_offer("RTX 4090", 1, "machine", "西北B区", "m-1")
        state = WatchState()
        first = evaluate_success(
            [offer], state, platform="autodl",
            kinds=("machine",), gpu_patterns=(), min_free=1,
            checked_at="t", target="job-a",
        )
        second = evaluate_success(
            [offer], state, platform="autodl",
            kinds=("machine",), gpu_patterns=(), min_free=1,
            checked_at="t", target="job-b",
        )
        self.assertEqual([e.kind for e in first], ["available"])
        self.assertEqual([e.kind for e in second], ["available"])
        self.assertEqual(len(state.inventory), 2)

    def test_inventory_key_escapes_target_pipes(self):
        key = WatchState.inventory_key(
            "mornai", "cloud", "X", target="a|b",
        )
        self.assertEqual(key, "mornai|cloud|X|a%7Cb")

    def test_other_target_does_not_reset_absence(self):
        offer = autodl_offer("RTX 4090", 1, "machine", "西北B区", "m-1")
        state = WatchState()
        args = dict(
            platform="autodl",
            kinds=("machine",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        evaluate_success([offer], state, target="job-a", **args)
        evaluate_success([offer], state, target="job-b", **args)
        again_a = evaluate_success([offer], state, target="job-a", **args)
        again_b = evaluate_success([offer], state, target="job-b", **args)
        self.assertEqual(again_a, [])
        self.assertEqual(again_b, [])

    def test_target_with_pipe_resets_and_realerts(self):
        offer = autodl_offer("RTX 4090", 1, "machine", "西北B区", "m-1")
        state = WatchState()
        args = dict(
            platform="autodl",
            kinds=("machine",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
            target="a|b",
        )
        first = evaluate_success([offer], state, **args)
        self.assertEqual([e.kind for e in first], ["available"])
        evaluate_success([], state, **args)
        self.assertEqual(
            state.inventory[
                "autodl|machine|西北B区|RTX 4090|m-1|a%7Cb"
            ]["free"],
            0,
        )
        again = evaluate_success([offer], state, **args)
        self.assertEqual([e.kind for e in again], ["available"])


class FetchClosureTests(unittest.TestCase):
    def test_run_watch_uses_fetch_offers_closure(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="autodl",
                kinds=("region",),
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
                object(),
                notifier,
                WatchState(),
                options,
                fetch_offers=lambda kind: calls.append(kind) or [
                    autodl_offer("X", 1, "region", "A")
                ],
            )
            self.assertEqual(code, 0)
            self.assertEqual(calls, ["region"])
            self.assertEqual(
                [event.kind for event in notifier.events], ["available"]
            )

    def test_run_watch_machine_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="autodl",
                kinds=("machine",),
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
                object(),
                notifier,
                WatchState(),
                options,
                fetch_offers=lambda kind: [
                    autodl_offer("X", 1, "machine", "A", "m-1", 2.5)
                ],
            )
            self.assertEqual(code, 0)
            self.assertIn("m-1", notifier.events[0].title)

    def test_run_watch_closure_value_error_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="autodl",
                kinds=("region",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()

            def fetch(kind):
                raise ValueError("未找到匹配地区")

            code = run_watch(
                object(),
                notifier,
                WatchState(),
                options,
                fetch_offers=fetch,
            )
            self.assertEqual(code, 3)
            self.assertEqual(
                [event.kind for event in notifier.events], ["failure"]
            )

    def test_run_watch_continuous_value_error_does_not_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="autodl",
                kinds=("region",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=False,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()

            def fetch(kind):
                raise ValueError("未找到匹配地区")

            code = run_watch(
                object(),
                notifier,
                WatchState(),
                options,
                fetch_offers=fetch,
                max_cycles=1,
            )
            self.assertEqual(code, 0)
            self.assertEqual(
                [event.kind for event in notifier.events], ["failure"]
            )

    def test_run_watch_auth_failure_prints_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="gpushare",
                kinds=("machine",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()

            def fetch(kind):
                raise AuthFailedError("登录态失效")

            err = io.StringIO()
            with redirect_stderr(err):
                code = run_watch(
                    object(),
                    notifier,
                    WatchState(),
                    options,
                    fetch_offers=fetch,
                )
            self.assertEqual(code, 3)
            self.assertEqual(
                [event.kind for event in notifier.events], ["failure"]
            )
            self.assertIn("凭据失效", notifier.events[0].title)
            self.assertIn("gpu_share_token", err.getvalue())

    def test_run_watch_auth_hint_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="gpushare",
                kinds=("machine",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=False,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()

            def fetch(kind):
                raise AuthFailedError("登录态失效")

            err = io.StringIO()
            with redirect_stderr(err):
                code = run_watch(
                    object(),
                    notifier,
                    WatchState(),
                    options,
                    fetch_offers=fetch,
                    sleeper=lambda seconds: None,
                    max_cycles=3,
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(notifier.events), 1)
            self.assertEqual(err.getvalue().count("提醒:"), 1)

    def test_run_watch_closure_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = WatchOptions(
                platform="autodl",
                kinds=("region",),
                gpu_patterns=(),
                min_free=1,
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            notifier = FakeNotifier()

            def fetch(kind):
                raise AdapterError("down")

            code = run_watch(
                object(),
                notifier,
                WatchState(),
                options,
                fetch_offers=fetch,
            )
            self.assertEqual(code, 3)
            self.assertEqual(
                [event.kind for event in notifier.events], ["failure"]
            )


def gpugeek_offer(free=1):
    return GpuOffer(
        platform="gpugeek",
        service_kind="cloud",
        gpu_model="A100-SXM4-80G",
        display_name="A100-SXM4-80G",
        description="AMD EPYC 7763",
        gpu_memory_gb=80,
        free=free,
        total=8,
        region="西北一区",
        machine_id="qingyang-a|A100-SXM4-80G|AMD EPYC 7763|31c|127g|80g",
        price_per_hour=6.01,
        charge_type="payg",
        url="https://gpugeek.com/computing-power-list",
        checked_at="2026-12-04T12:00:00Z",
        extra={"cpu_name": "AMD EPYC 7763"},
    )


class GPUGeekWatchTests(unittest.TestCase):
    def test_inventory_key_escapes_machine_id_pipes(self):
        key = WatchState.inventory_key(
            "gpugeek",
            "cloud",
            "A100-SXM4-80G",
            "西北一区",
            "qingyang-a|A100-SXM4-80G|CPU|31c|127g|80g",
        )
        self.assertEqual(
            key,
            "gpugeek|cloud|西北一区|A100-SXM4-80G|"
            "qingyang-a%7CA100-SXM4-80G%7CCPU%7C31c%7C127g%7C80g",
        )
        self.assertEqual(key.count("|"), 4)

    def test_gpugeek_absent_spec_resets_with_escaped_key(self):
        state = WatchState()
        args = dict(
            platform="gpugeek",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            reset_prefixes=(
                "gpugeek|cloud|西北一区|A100-SXM4-80G|",
            ),
            checked_at="t",
        )
        evaluate_success([gpugeek_offer()], state, **args)
        evaluate_success([], state, **args)
        events = evaluate_success([gpugeek_offer()], state, **args)
        self.assertEqual([e.kind for e in events], ["available"])

    def test_gpugeek_body_mentions_spec_scope_price_and_cpu(self):
        state = WatchState()
        events = evaluate_success(
            [gpugeek_offer()],
            state,
            platform="gpugeek",
            kinds=("cloud",),
            gpu_patterns=(),
            min_free=1,
            checked_at="t",
        )
        self.assertEqual(len(events), 1)
        self.assertIn("规格级", events[0].body)
        self.assertIn("¥6.01", events[0].body)
        self.assertIn("AMD EPYC 7763", events[0].body)
