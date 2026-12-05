import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLImage, AutoDLQuote
from cloudgpu.autodl_buy import (
    BuyConstraints,
    NoCandidateError,
    execute_buy,
    reconcile_orders,
)
from cloudgpu.config import load_config
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    OrderRejectedError,
    OrderUncertainError,
)
from cloudgpu.grab import (
    load_grab_options,
    plan_grab,
    reconcile_delayed,
    run_execute,
    run_shadow,
)
from cloudgpu.grab_store import GrabRun, GrabStore
from cloudgpu.lock import FileLock
from cloudgpu.models import AdapterCapabilities, GpuOffer
from cloudgpu.orders import OrderStore


def offer(machine_id="m-1", free=2, price=2.5):
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=24,
        free=free,
        total=8,
        region="西北B区",
        machine_id=machine_id,
        price_per_hour=price,
        charge_type="payg",
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-04T12:00:00Z",
        extra={"highest_cuda_version": "12.8"},
    )


class FakeAdapter:
    platform = "autodl"
    capabilities = AdapterCapabilities(
        read_only=False, purchase=True
    )

    def __init__(self):
        self.images = [
            AutoDLImage(
                "base:img",
                "PyTorch",
                "base",
                "img",
                "12.4",
                "x86",
                "nvidia",
                {},
            )
        ]
        self.candidates = [offer()]
        self.quote = AutoDLQuote({"origin_price": 4200}, 4.2)
        self.constraint_calls = []
        self.write_calls = []
        self.created = []
        self.create_error = None

    def list_images(self, *, gpu_model):
        return list(self.images)

    def search_candidates(
        self,
        *,
        gpu_model,
        count,
        region=None,
        machine_ids=(),
        min_vram_gb=None,
        min_ram_gb=None,
        min_cuda=None,
        max_card_price=None,
    ):
        self.constraint_calls.append(
            {
                "gpu_model": gpu_model,
                "count": count,
                "region": region,
                "machine_ids": tuple(machine_ids),
                "min_vram_gb": min_vram_gb,
                "min_ram_gb": min_ram_gb,
                "min_cuda": min_cuda,
                "max_card_price": max_card_price,
            }
        )
        result = []
        for candidate in self.candidates:
            if candidate.free < count:
                continue
            if machine_ids and candidate.machine_id not in machine_ids:
                continue
            result.append(candidate)
        return result

    def preview_order(self, *, machine_id, count):
        return self.quote

    def create_payg_order(self, **kwargs):
        self.write_calls.append("create_payg_order")
        self.created.append(kwargs)
        if self.create_error is not None:
            raise self.create_error
        return "u-1"

    def list_instances(self, *, name=""):
        return []


class RecordingNotifier:
    name = "recording"

    def __init__(self, error=None):
        self.events = []
        self._error = error

    def send(self, event):
        if self._error is not None:
            raise self._error
        self.events.append(event)


class FakeTime:
    """可推进的时钟，sleep 会同步前进。"""

    def __init__(self):
        self.current = datetime(
            2026, 12, 5, tzinfo=timezone.utc
        )
        self.sleeps = []

    def clock(self):
        return self.current

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.current = self.current + timedelta(
            seconds=seconds
        )


def machine_target(**extra):
    target = {
        "name": "a",
        "platform": "autodl",
        "scope": "machine",
        "region": "西北B区",
        "gpu": "RTX 4090",
    }
    target.update(extra)
    return target


def region_target():
    return {
        "name": "a",
        "platform": "autodl",
        "gpu": "RTX 4090",
        "region": "西北B区",
    }


class GrabOptionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, targets):
        path = self.dir / "config.json"
        path.write_text(
            json.dumps({"targets": targets}), encoding="utf-8"
        )
        return load_config(path)

    def test_load_grab_options_builds_fields_and_constraints(self):
        config = self.build(
            [
                machine_target(
                    max_price=3.0,
                    min_vram=24,
                    min_ram=32,
                    min_cuda="12.0",
                    machine=["m-1"],
                    grab={
                        "image": "base:img",
                        "max_hourly": 5,
                        "count": 2,
                        "max_attempts": 3,
                        "interval": 10,
                        "reject_review_seconds": 120,
                        "name_prefix": "grab",
                    },
                )
            ]
        )
        options = load_grab_options(config, "a")
        self.assertEqual(options.target, "a")
        self.assertEqual(options.gpu_model, "RTX 4090")
        self.assertEqual(options.region, "西北B区")
        self.assertEqual(options.image_id, "base:img")
        self.assertEqual(options.count, 2)
        self.assertEqual(options.max_hourly, 5)
        self.assertEqual(options.max_attempts, 3)
        self.assertIsNone(options.deadline)
        self.assertEqual(options.interval, 10)
        self.assertEqual(options.reject_review_seconds, 120)
        self.assertEqual(options.name_prefix, "grab")
        self.assertEqual(
            options.constraints,
            BuyConstraints(
                machine_ids=("m-1",),
                min_vram_gb=24,
                min_ram_gb=32,
                min_cuda="12.0",
                max_card_price=3.0,
            ),
        )

    def test_overrides_replace_grab_settings(self):
        config = self.build(
            [
                machine_target(
                    grab={
                        "image": "base:img",
                        "max_hourly": 5,
                        "count": 1,
                    }
                )
            ]
        )
        options = load_grab_options(
            config,
            "a",
            image="other:img",
            count=4,
            max_hourly=7,
            max_attempts=2,
            interval=20,
            deadline="2999-01-01T00:00:00Z",
        )
        self.assertEqual(options.image_id, "other:img")
        self.assertEqual(options.count, 4)
        self.assertEqual(options.max_hourly, 7)
        self.assertEqual(options.max_attempts, 2)
        self.assertEqual(options.interval, 20)
        self.assertEqual(
            options.deadline,
            datetime(2999, 1, 1, tzinfo=timezone.utc),
        )

    def test_load_grab_options_requires_machine_scope(self):
        config = self.build([region_target()])
        with self.assertRaises(ValueError):
            load_grab_options(
                config, "a", image="base:img"
            )

    def test_load_grab_options_requires_autodl(self):
        config = self.build(
            [
                {
                    "name": "a",
                    "platform": "gpushare",
                    "gpu": "4090-24G",
                    "region": "北京",
                }
            ]
        )
        with self.assertRaises(ValueError):
            load_grab_options(
                config, "a", image="base:img"
            )

    def test_load_grab_options_requires_image(self):
        config = self.build([machine_target()])
        with self.assertRaises(ValueError):
            load_grab_options(config, "a")

    def test_expired_deadline_is_config_error(self):
        config = self.build(
            [
                machine_target(
                    grab={
                        "image": "base:img",
                        "max_hourly": 5,
                    }
                )
            ]
        )
        now = lambda: datetime(
            2026, 12, 5, tzinfo=timezone.utc
        )
        with self.assertRaises(ValueError) as ctx:
            load_grab_options(
                config,
                "a",
                now=now,
                deadline="2026-12-04T00:00:00Z",
            )
        self.assertIn("过期", str(ctx.exception))

    def test_future_deadline_is_accepted(self):
        config = self.build(
            [
                machine_target(
                    grab={
                        "image": "base:img",
                        "max_hourly": 5,
                    }
                )
            ]
        )
        now = lambda: datetime(
            2026, 12, 5, tzinfo=timezone.utc
        )
        options = load_grab_options(
            config,
            "a",
            now=now,
            deadline="2026-12-06T00:00:00Z",
        )
        self.assertEqual(
            options.deadline,
            datetime(2026, 12, 6, tzinfo=timezone.utc),
        )

    def test_load_grab_options_rejects_unknown_target(self):
        config = self.build(
            [
                machine_target(
                    grab={
                        "image": "base:img",
                        "max_hourly": 5,
                    }
                )
            ]
        )
        with self.assertRaises(ValueError):
            load_grab_options(config, "missing")


class GrabPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, target):
        path = self.dir / "config.json"
        path.write_text(
            json.dumps({"targets": [target]}), encoding="utf-8"
        )
        return load_config(path)

    def options(self, adapter, **overrides):
        config = self.build(
            machine_target(
                grab={
                    "image": "base:img",
                    "max_hourly": 5,
                }
            )
        )
        return load_grab_options(config, "a", **overrides)

    def store(self):
        return OrderStore(self.dir / "orders.db")

    def test_plan_mode_reports_candidate(self):
        adapter = FakeAdapter()
        options = self.options(adapter)
        plan = plan_grab(adapter, self.store(), options)
        self.assertEqual(plan.offer.machine_id, "m-1")
        self.assertEqual(plan.gpu_model, "RTX 4090")
        self.assertEqual(plan.count, 1)
        self.assertEqual(plan.region, "西北B区")

    def test_plan_does_not_touch_write_apis_or_ledger(self):
        adapter = FakeAdapter()
        store = self.store()
        options = self.options(adapter)
        plan_grab(adapter, store, options)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(store.all(), [])

    def test_plan_applies_target_constraints(self):
        adapter = FakeAdapter()
        adapter.candidates = [
            offer(machine_id="m-1"),
            offer(machine_id="m-2"),
        ]
        config = self.build(
            machine_target(
                machine=["m-2"],
                max_price=3.0,
                min_vram=24,
                min_cuda="12.0",
                grab={
                    "image": "base:img",
                    "max_hourly": 5,
                },
            )
        )
        options = load_grab_options(config, "a")
        plan = plan_grab(adapter, self.store(), options)
        self.assertEqual(plan.offer.machine_id, "m-2")
        self.assertEqual(
            adapter.constraint_calls[0]["machine_ids"], ("m-2",)
        )
        self.assertEqual(
            adapter.constraint_calls[0]["max_card_price"], 3.0
        )
        self.assertEqual(
            adapter.constraint_calls[0]["min_vram_gb"], 24
        )
        self.assertEqual(
            adapter.constraint_calls[0]["min_cuda"], "12.0"
        )

    def test_plan_without_candidate_raises(self):
        adapter = FakeAdapter()
        adapter.candidates = []
        options = self.options(adapter)
        with self.assertRaises(NoCandidateError):
            plan_grab(adapter, self.store(), options)


class ShadowModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, target):
        path = self.dir / "config.json"
        path.write_text(
            json.dumps({"targets": [target]}), encoding="utf-8"
        )
        return load_config(path)

    def options(self, **overrides):
        config = self.build(
            machine_target(
                grab={
                    "image": "base:img",
                    "max_hourly": 5,
                    "interval": 10,
                }
            )
        )
        return load_grab_options(config, "a", **overrides)

    def order_store(self):
        return OrderStore(self.dir / "orders.db")

    def grab_store(self):
        return GrabStore(path=self.dir / "grab.db")

    def existing_run(self, **overrides):
        values = dict(
            target="a",
            phase="waiting",
            instance_name=None,
            order_id=None,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=10,
            consecutive_errors=0,
            last_machine=None,
            last_price=None,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )
        values.update(overrides)
        return GrabRun(**values)

    def test_shadow_never_creates_order_or_increments_attempts(self):
        adapter = FakeAdapter()
        orders = self.order_store()
        store = self.grab_store()
        code = run_shadow(
            adapter,
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=2,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        self.assertEqual(orders.all(), [])
        self.assertEqual(adapter.write_calls, [])
        row = store.load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.attempts, 0)
        self.assertEqual(row.last_machine, "m-1")
        self.assertEqual(row.last_price, 4.2)
        self.assertIn("m-1", row.message)

    def test_shadow_refuses_existing_attempt_budget(self):
        orders = self.order_store()
        store = self.grab_store()
        store.save(self.existing_run(attempts=10))
        adapter = FakeAdapter()
        code = run_shadow(
            adapter,
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        row = store.load("a")
        self.assertEqual(row.attempts, 10)
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(
            row.created_at, "2026-12-05T00:00:00Z"
        )

    def test_shadow_refuses_terminal_or_active_phase(self):
        for phase in ("success", "review", "submitting", "paused"):
            with self.subTest(phase=phase):
                orders = self.order_store()
                store = self.grab_store()
                store.save(
                    self.existing_run(phase=phase, attempts=0)
                )
                adapter = FakeAdapter()
                code = run_shadow(
                    adapter,
                    orders,
                    store,
                    self.options(),
                    sleeper=lambda seconds: None,
                    max_cycles=1,
                    lock_path=self.dir / "grab.lock",
                )
                self.assertEqual(code, 4)
                self.assertEqual(adapter.write_calls, [])
                self.assertEqual(store.load("a").phase, phase)
                self.assertEqual(orders.all(), [])

    def test_shadow_after_success_then_execute_creates_nothing(self):
        orders = self.order_store()
        store = self.grab_store()
        store.save(
            self.existing_run(
                phase="success",
                order_id=7,
                instance_name="grab-done",
                attempts=1,
            )
        )
        code = run_shadow(
            FakeAdapter(),
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 4)
        self.assertEqual(store.load("a").phase, "success")

        adapter = FakeAdapter()
        code = run_execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            sleeper=lambda seconds: None,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        self.assertEqual(store.load("a").phase, "success")

    def test_shadow_lock_contention_returns_four(self):
        adapter = FakeAdapter()
        orders = self.order_store()
        store = self.grab_store()
        lock_path = self.dir / "grab.lock"
        with FileLock(lock_path):
            code = run_shadow(
                adapter,
                orders,
                store,
                self.options(),
                sleeper=lambda seconds: None,
                max_cycles=1,
                lock_path=lock_path,
            )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        self.assertIsNone(store.load("a"))

    def test_shadow_continues_after_adapter_error(self):
        adapter = FakeAdapter()
        original = adapter.search_candidates
        calls = {"count": 0}

        def flaky(**kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise AdapterError("network")
            return original(**kwargs)

        adapter.search_candidates = flaky
        orders = self.order_store()
        store = self.grab_store()
        code = run_shadow(
            adapter,
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=2,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        row = store.load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.consecutive_errors, 0)
        self.assertEqual(row.last_machine, "m-1")

    def test_shadow_auth_required_is_fatal(self):
        adapter = FakeAdapter()

        def fail(**kwargs):
            raise AuthRequiredError("缺少 AutoDL token")

        adapter.list_images = fail
        with self.assertRaises(AuthRequiredError):
            run_shadow(
                adapter,
                self.order_store(),
                self.grab_store(),
                self.options(),
                sleeper=lambda seconds: None,
                max_cycles=1,
                lock_path=self.dir / "grab.lock",
            )
        self.assertEqual(adapter.write_calls, [])

    def test_shadow_records_consecutive_adapter_errors(self):
        adapter = FakeAdapter()

        def fail(**kwargs):
            raise AdapterError("network")

        adapter.search_candidates = fail
        orders = self.order_store()
        store = self.grab_store()
        code = run_shadow(
            adapter,
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        row = store.load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.consecutive_errors, 1)

    def test_shadow_stderr_does_not_echo_raw_adapter_error(self):
        adapter = FakeAdapter()

        def fail(**kwargs):
            raise AdapterError("secret-token-value")

        adapter.search_candidates = fail
        err = io.StringIO()
        with redirect_stderr(err):
            run_shadow(
                adapter,
                self.order_store(),
                self.grab_store(),
                self.options(),
                sleeper=lambda seconds: None,
                max_cycles=1,
                lock_path=self.dir / "grab.lock",
            )
        output = err.getvalue()
        self.assertIn("AdapterError", output)
        self.assertNotIn("secret-token-value", output)

    def test_shadow_no_candidate_writes_waiting(self):
        adapter = FakeAdapter()
        adapter.candidates = []
        orders = self.order_store()
        store = self.grab_store()
        code = run_shadow(
            adapter,
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        row = store.load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.attempts, 0)
        self.assertIsNone(row.last_machine)
        self.assertIsNone(row.last_price)
        self.assertIn("无候选", row.message)
        self.assertEqual(orders.all(), [])

    def test_shadow_persists_options_and_clock(self):
        frozen = datetime(2026, 12, 6, tzinfo=timezone.utc)
        orders = self.order_store()
        store = self.grab_store()
        run_shadow(
            FakeAdapter(),
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            clock=lambda: frozen,
            max_cycles=1,
            lock_path=self.dir / "grab.lock",
        )
        row = store.load("a")
        self.assertEqual(row.target, "a")
        self.assertEqual(row.image_id, "base:img")
        self.assertEqual(row.count, 1)
        self.assertEqual(row.max_hourly, 5.0)
        self.assertEqual(row.updated_at, "2026-12-06T00:00:00Z")
        self.assertEqual(row.created_at, "2026-12-06T00:00:00Z")

    def test_shadow_sleeps_interval_plus_jitter(self):
        sleeps = []
        run_shadow(
            FakeAdapter(),
            self.order_store(),
            self.grab_store(),
            self.options(),
            sleeper=sleeps.append,
            random_func=lambda: 0.5,
            max_cycles=2,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(sleeps, [10 + 5.0])

    def test_shadow_stops_on_keyboard_interrupt(self):
        def interrupt(seconds):
            raise KeyboardInterrupt

        code = run_shadow(
            FakeAdapter(),
            self.order_store(),
            self.grab_store(),
            self.options(),
            sleeper=interrupt,
            lock_path=self.dir / "grab.lock",
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            self.grab_store().load("a").phase, "waiting"
        )


class ExecuteModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.lock_path = self.dir / "grab.lock"

    def build(self, target):
        path = self.dir / "config.json"
        path.write_text(
            json.dumps({"targets": [target]}), encoding="utf-8"
        )
        return load_config(path)

    def options(self, grab=None, **overrides):
        settings = {
            "image": "base:img",
            "max_hourly": 5,
            "interval": 10,
        }
        settings.update(grab or {})
        config = self.build(machine_target(grab=settings))
        return load_grab_options(config, "a", **overrides)

    def order_store(self):
        return OrderStore(self.dir / "orders.db")

    def grab_store(self):
        return GrabStore(path=self.dir / "grab.db")

    def execute(self, adapter, orders, store, options, **kwargs):
        kwargs.setdefault("sleeper", lambda seconds: None)
        kwargs.setdefault("lock_path", self.lock_path)
        return run_execute(
            adapter, orders, store, options, **kwargs
        )

    def test_execute_requires_max_hourly(self):
        from dataclasses import replace

        options = replace(self.options(max_attempts=1), max_hourly=None)
        code = self.execute(
            FakeAdapter(),
            self.order_store(),
            self.grab_store(),
            options,
        )
        self.assertEqual(code, 2)

    def test_execute_requires_attempt_cap_or_deadline(self):
        code = self.execute(
            FakeAdapter(),
            self.order_store(),
            self.grab_store(),
            self.options(),
        )
        self.assertEqual(code, 2)

    def test_execute_requires_purchase_capability(self):
        adapter = FakeAdapter()
        adapter.capabilities = AdapterCapabilities(
            purchase=False
        )
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            self.grab_store(),
            self.options(max_attempts=1),
            max_cycles=1,
        )
        self.assertEqual(code, 2)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])

    def test_execute_stderr_does_not_echo_raw_adapter_error(self):
        adapter = FakeAdapter()

        def fail(**kwargs):
            raise AdapterError("secret-token-value")

        adapter.search_candidates = fail
        err = io.StringIO()
        with redirect_stderr(err):
            self.execute(
                adapter,
                self.order_store(),
                self.grab_store(),
                self.options(max_attempts=1),
                max_cycles=1,
            )
        output = err.getvalue()
        self.assertIn("AdapterError", output)
        self.assertNotIn("secret-token-value", output)

    def test_execute_success_writes_created_and_success(self):
        adapter = FakeAdapter()
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=1,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(adapter.created), 1)
        rows = orders.all()
        self.assertEqual(rows[0]["status"], "created")
        row = store.load("a")
        self.assertEqual(row.phase, "success")
        self.assertEqual(row.attempts, 1)
        self.assertEqual(row.order_id, rows[0]["id"])
        self.assertEqual(
            row.instance_name, rows[0]["instance_name"]
        )

    def test_execute_rejection_marks_unknown_and_review(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderRejectedError(
            "sold", kind="sold_out"
        )
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=3),
            max_cycles=2,
        )
        self.assertEqual(code, 4)
        self.assertEqual(len(adapter.created), 1)
        blocking = orders.blocking()
        self.assertEqual(len(blocking), 1)
        self.assertEqual(blocking[0]["status"], "unknown")
        row = store.load("a")
        self.assertEqual(row.phase, "review")
        self.assertEqual(row.order_id, blocking[0]["id"])

    def test_execute_unknown_blocks_next_attempt(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderUncertainError("timeout")
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=3),
            max_cycles=3,
        )
        self.assertEqual(code, 4)
        self.assertEqual(len(adapter.created), 1)
        self.assertEqual(
            orders.blocking()[0]["status"], "unknown"
        )
        self.assertEqual(store.load("a").phase, "review")

    def test_execute_existing_submitting_phase_blocks(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="submitting",
                instance_name="grab-old",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()
        code = self.execute(
            adapter,
            self.order_store(),
            store,
            self.options(max_attempts=1),
            max_cycles=1,
        )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

    def test_execute_blocking_order_returns_review(self):
        orders = self.order_store()
        options = self.options(max_attempts=1)
        setup_adapter = FakeAdapter()
        plan = plan_grab(setup_adapter, orders, options)
        setup_adapter.create_error = OrderUncertainError(
            "timeout"
        )
        with self.assertRaises(OrderUncertainError):
            execute_buy(
                setup_adapter, orders, plan, max_hourly=5
            )
        adapter = FakeAdapter()
        store = self.grab_store()
        code = self.execute(
            adapter, orders, store, options, max_cycles=1
        )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

    def test_execute_success_phase_is_terminal(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="success",
                instance_name="grab-done",
                order_id=7,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="已创建订单 7",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        row = store.load("a")
        self.assertEqual(row.phase, "success")
        self.assertEqual(row.order_id, 7)
        self.assertEqual(row.attempts, 1)

    def test_resume_created_order_writes_success_no_create(self):
        orders = self.order_store()
        store = self.grab_store()
        first = FakeAdapter()
        first.create_error = OrderUncertainError("timeout")
        code = self.execute(
            first,
            orders,
            store,
            self.options(max_attempts=2),
            max_cycles=1,
        )
        self.assertEqual(code, 4)
        order = orders.blocking()[0]

        class Instance:
            uuid = "u-1"
            name = order["instance_name"]

        first.list_instances = lambda *, name="": [Instance()]
        reconcile_orders(first, orders)
        self.assertEqual(orders.blocking(), [])

        second = FakeAdapter()
        code = self.execute(
            second,
            orders,
            store,
            self.options(max_attempts=2),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(second.write_calls, [])
        self.assertEqual(store.load("a").phase, "success")
        self.assertEqual(len(orders.all()), 1)

    def test_resume_not_created_starts_new_attempt(self):
        orders = self.order_store()
        store = self.grab_store()
        first = FakeAdapter()
        first.create_error = OrderUncertainError("timeout")
        code = self.execute(
            first,
            orders,
            store,
            self.options(max_attempts=2),
            max_cycles=1,
        )
        self.assertEqual(code, 4)
        old = orders.blocking()[0]
        orders.resolve_not_created(old["id"])
        self.assertEqual(orders.blocking(), [])

        second = FakeAdapter()
        code = self.execute(
            second,
            orders,
            store,
            self.options(max_attempts=2),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(second.created), 1)
        rows = orders.all()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["status"], "not_created")
        self.assertEqual(rows[1]["status"], "created")
        self.assertNotEqual(
            rows[0]["instance_name"], rows[1]["instance_name"]
        )

    def test_resume_no_order_finds_instance_by_name(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="submitting",
                instance_name="grab-x",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()

        class Instance:
            uuid = "u-x"
            name = "grab-x"

        adapter.list_instances = lambda *, name="": [Instance()]
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=1,
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        row = store.load("a")
        self.assertEqual(row.phase, "success")
        self.assertEqual(row.instance_name, "grab-x")

    def test_resume_no_order_missing_instance_stays_review(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="submitting",
                instance_name="grab-x",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()
        adapter.list_instances = lambda *, name="": []
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        self.assertEqual(store.load("a").phase, "review")

    def _resume_run(self, store, phase="submitting"):
        store.save(
            GrabRun(
                target="a",
                phase=phase,
                instance_name="grab-x",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )

    def test_resume_auth_failure_keeps_review(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")

        def fail(*, name=""):
            raise AuthFailedError("auth")

        adapter = FakeAdapter()
        adapter.list_instances = fail
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 5)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

    def test_resume_adapter_failure_keeps_review(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")

        def fail(*, name=""):
            raise OrderUncertainError("broken")

        adapter = FakeAdapter()
        adapter.list_instances = fail
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 3)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

    def test_resume_instance_error_then_found(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")

        def fail(*, name=""):
            raise OrderUncertainError("broken")

        first = FakeAdapter()
        first.list_instances = fail
        orders = self.order_store()
        code = self.execute(
            first,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 3)
        self.assertEqual(first.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

        class Instance:
            uuid = "u-x"
            name = "grab-x"

        second = FakeAdapter()
        second.list_instances = lambda *, name="": [Instance()]
        code = self.execute(
            second,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(second.write_calls, [])
        self.assertEqual(store.load("a").phase, "success")

    def test_resume_ledger_error_with_created_order_keeps_review(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-x",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        orders.mark_created(order_id, "u-1")

        def fail_all():
            raise OrderUncertainError("ledger broken")

        orders.all = fail_all
        first = FakeAdapter()
        code = self.execute(
            first,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 3)
        self.assertEqual(first.write_calls, [])
        self.assertEqual(store.load("a").phase, "review")

        del orders.all
        second = FakeAdapter()
        code = self.execute(
            second,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(second.write_calls, [])
        self.assertEqual(store.load("a").phase, "success")
        self.assertEqual(len(orders.all()), 1)

    def test_reconcile_delayed_marks_created(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-late",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        run = GrabRun(
            target="a",
            phase="review",
            instance_name="grab-late",
            order_id=order_id,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=1,
            consecutive_errors=0,
            last_machine="m-1",
            last_price=4.2,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )

        class Instance:
            uuid = "u-late"
            name = "grab-late"

        adapter = FakeAdapter()
        adapter.list_instances = lambda *, name="": [Instance()]
        result = reconcile_delayed(
            adapter, orders, run, seconds=30
        )
        self.assertEqual(result, "created")
        row = orders.get(order_id)
        self.assertEqual(row["status"], "created")
        self.assertEqual(row["instance_uuid"], "u-late")

    def test_reconcile_delayed_resolves_not_created(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-absent",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        run = GrabRun(
            target="a",
            phase="review",
            instance_name="grab-absent",
            order_id=order_id,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=1,
            consecutive_errors=0,
            last_machine="m-1",
            last_price=4.2,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )
        adapter = FakeAdapter()
        fake_time = FakeTime()
        result = reconcile_delayed(
            adapter,
            orders,
            run,
            seconds=60,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
        )
        self.assertEqual(result, "not_created")
        self.assertEqual(
            orders.get(order_id)["status"], "not_created"
        )
        self.assertEqual(fake_time.sleeps, [30, 30])

    def test_reconcile_delayed_clock_jump_without_sleeps_stays_review(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-jump",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        order = orders.get(order_id)
        orders.mark_status(order_id, "unknown", order["error"])
        run = GrabRun(
            target="a",
            phase="review",
            instance_name="grab-jump",
            order_id=order_id,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=1,
            consecutive_errors=0,
            last_machine="m-1",
            last_price=4.2,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )
        fake_time = FakeTime()
        jumped = fake_time.current + timedelta(seconds=3600)
        calls = {"count": 0}

        def jump_clock():
            calls["count"] += 1
            if calls["count"] == 1:
                return fake_time.clock()
            return jumped

        sleeps = []
        result = reconcile_delayed(
            FakeAdapter(),
            orders,
            run,
            seconds=300,
            sleeper=sleeps.append,
            clock=jump_clock,
        )
        self.assertEqual(result, "review")
        self.assertEqual(sleeps, [])
        self.assertEqual(
            orders.get(order_id)["status"], "unknown"
        )

    def test_reconcile_delayed_zero_seconds_rejected(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-zero",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        run = GrabRun(
            target="a",
            phase="review",
            instance_name="grab-zero",
            order_id=order_id,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=1,
            consecutive_errors=0,
            last_machine="m-1",
            last_price=4.2,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )
        with self.assertRaises(ValueError):
            reconcile_delayed(
                FakeAdapter(),
                orders,
                run,
                seconds=0,
            )
        self.assertEqual(
            orders.get(order_id)["status"], "submitting"
        )

    def test_reconcile_delayed_uncertain_never_not_created(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-uncertain",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        order = orders.get(order_id)
        orders.mark_status(
            order_id, "unknown", order["error"]
        )
        run = GrabRun(
            target="a",
            phase="review",
            instance_name="grab-uncertain",
            order_id=order_id,
            image_id="base:img",
            count=1,
            max_hourly=5.0,
            attempts=1,
            consecutive_errors=0,
            last_machine="m-1",
            last_price=4.2,
            message="",
            created_at="2026-12-05T00:00:00Z",
            updated_at="2026-12-05T00:00:00Z",
        )
        adapter = FakeAdapter()
        fake_time = FakeTime()
        result = reconcile_delayed(
            adapter,
            orders,
            run,
            seconds=30,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
            allow_not_created=False,
        )
        self.assertEqual(result, "review")
        self.assertEqual(
            orders.get(order_id)["status"], "unknown"
        )

    def test_rejected_order_delayed_instance_found(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderRejectedError(
            "sold", kind="sold_out"
        )
        state = {"visible": False}

        def list_instances(*, name=""):
            if not state["visible"]:
                return []

            class Instance:
                uuid = "u-late"

            Instance.name = name
            return [Instance()]

        adapter.list_instances = list_instances
        fake_time = FakeTime()

        def sleeper(seconds):
            state["visible"] = True
            fake_time.sleep(seconds)

        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(
                grab={"reject_review_seconds": 30},
                max_attempts=1,
            ),
            max_cycles=2,
            sleeper=sleeper,
            clock=fake_time.clock,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(adapter.created), 1)
        rows = orders.all()
        self.assertEqual(rows[0]["status"], "created")
        row = store.load("a")
        self.assertEqual(row.phase, "success")
        self.assertEqual(row.order_id, rows[0]["id"])

    def test_rejected_order_without_instance_replans(self):
        class RejectOnceAdapter(FakeAdapter):
            def __init__(self):
                super().__init__()
                self.reject_remaining = 1

            def create_payg_order(self, **kwargs):
                self.write_calls.append("create_payg_order")
                self.created.append(kwargs)
                if self.reject_remaining > 0:
                    self.reject_remaining -= 1
                    raise OrderRejectedError(
                        "sold", kind="sold_out"
                    )
                return "u-ok"

        adapter = RejectOnceAdapter()
        adapter.list_instances = lambda *, name="": []
        fake_time = FakeTime()
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(
                grab={"reject_review_seconds": 30},
                max_attempts=2,
            ),
            max_cycles=3,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
            random_func=lambda: 0.0,
        )
        self.assertEqual(code, 0)
        rows = orders.all()
        self.assertEqual(
            [row["status"] for row in rows],
            ["not_created", "created"],
        )
        self.assertNotEqual(
            rows[0]["instance_name"],
            rows[1]["instance_name"],
        )
        self.assertEqual(len(adapter.created), 2)
        self.assertEqual(store.load("a").phase, "success")

    def test_uncertain_order_without_instance_stays_review(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderUncertainError("timeout")
        adapter.list_instances = lambda *, name="": []
        fake_time = FakeTime()
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(
                grab={"reject_review_seconds": 30},
                max_attempts=2,
            ),
            max_cycles=2,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
        )
        self.assertEqual(code, 4)
        rows = orders.all()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "unknown")
        self.assertEqual(len(adapter.created), 1)
        self.assertEqual(store.load("a").phase, "review")

    def test_delayed_check_adapter_error_keeps_review(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderRejectedError(
            "sold", kind="sold_out"
        )

        def fail(*, name=""):
            raise AdapterError("boom")

        adapter.list_instances = fail
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(
                grab={"reject_review_seconds": 30},
                max_attempts=2,
            ),
            max_cycles=2,
            sleeper=lambda seconds: None,
        )
        self.assertEqual(code, 4)
        rows = orders.all()
        self.assertEqual(rows[0]["status"], "unknown")
        self.assertEqual(store.load("a").phase, "review")

    def test_paused_run_with_created_order_resumes_success(self):
        orders = self.order_store()
        order_id = orders.create_intent(
            instance_name="grab-paused",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        orders.mark_created(order_id, "u-1")
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="paused",
                instance_name="grab-paused",
                order_id=order_id,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(len(orders.all()), 1)
        self.assertEqual(store.load("a").phase, "success")

    def test_execute_lock_contention_returns_four(self):
        adapter = FakeAdapter()
        orders = self.order_store()
        with FileLock(self.lock_path):
            code = self.execute(
                adapter,
                orders,
                self.grab_store(),
                self.options(max_attempts=1),
                max_cycles=1,
            )
        self.assertEqual(code, 4)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])

    def test_execute_auth_failure_pauses(self):
        adapter = FakeAdapter()
        adapter.create_error = AuthFailedError("auth")
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=1,
        )
        self.assertEqual(code, 5)
        self.assertEqual(store.load("a").phase, "paused")
        self.assertEqual(orders.blocking(), [])

    def test_execute_no_candidate_waits_and_stops(self):
        adapter = FakeAdapter()
        adapter.candidates = []
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=2,
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])
        self.assertEqual(orders.all(), [])
        row = store.load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.attempts, 0)

    def test_execute_deadline_already_passed(self):
        from dataclasses import replace

        adapter = FakeAdapter()
        options = replace(
            self.options(max_attempts=1),
            deadline=datetime(2020, 1, 1, tzinfo=timezone.utc),
        )
        code = self.execute(
            adapter,
            self.order_store(),
            self.grab_store(),
            options,
            max_cycles=2,
        )
        self.assertEqual(code, 2)
        self.assertEqual(adapter.write_calls, [])

    def test_execute_future_deadline_allows_success(self):
        adapter = FakeAdapter()
        code = self.execute(
            adapter,
            self.order_store(),
            self.grab_store(),
            self.options(
                max_attempts=1,
                deadline="2999-01-01T00:00:00Z",
            ),
            max_cycles=1,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(adapter.created), 1)

    def test_execute_retries_transient_query_errors(self):
        adapter = FakeAdapter()
        original = adapter.search_candidates
        calls = {"count": 0}

        def flaky(**kwargs):
            calls["count"] += 1
            if calls["count"] <= 2:
                raise AdapterError("network")
            return original(**kwargs)

        adapter.search_candidates = flaky
        fake_time = FakeTime()
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=5,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
            random_func=lambda: 0.0,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(adapter.created), 1)
        self.assertEqual(store.load("a").phase, "success")
        self.assertEqual(store.load("a").consecutive_errors, 0)
        self.assertEqual(fake_time.sleeps, [10, 20])

    def test_execute_pauses_after_three_query_errors(self):
        adapter = FakeAdapter()

        def fail(**kwargs):
            raise AdapterError("network")

        adapter.search_candidates = fail
        fake_time = FakeTime()
        orders = self.order_store()
        store = self.grab_store()
        code = self.execute(
            adapter,
            orders,
            store,
            self.options(max_attempts=1),
            max_cycles=10,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
            random_func=lambda: 0.0,
        )
        self.assertEqual(code, 3)
        self.assertEqual(adapter.write_calls, [])
        row = store.load("a")
        self.assertEqual(row.phase, "paused")
        self.assertEqual(row.consecutive_errors, 3)
        self.assertEqual(fake_time.sleeps, [10, 20])

    def test_execute_deadline_exhaustion_sends_stopped(self):
        from dataclasses import replace

        adapter = FakeAdapter()
        adapter.candidates = []
        notifier = RecordingNotifier()
        fake_time = FakeTime()
        options = replace(
            self.options(max_attempts=1),
            deadline=fake_time.current + timedelta(seconds=5),
        )
        code = self.execute(
            adapter,
            self.order_store(),
            self.grab_store(),
            options,
            max_cycles=2,
            notifier=notifier,
            sleeper=fake_time.sleep,
            clock=fake_time.clock,
            random_func=lambda: 0.0,
        )
        self.assertEqual(code, 0)
        stopped = [
            event
            for event in notifier.events
            if event.kind == "stopped"
        ]
        self.assertEqual(len(stopped), 1)
        self.assertIn("截止", stopped[0].body)

    def test_execute_success_sends_created_notification(self):
        adapter = FakeAdapter()
        notifier = RecordingNotifier()
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            self.grab_store(),
            self.options(max_attempts=1),
            max_cycles=1,
            notifier=notifier,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(notifier.events), 1)
        event = notifier.events[0]
        self.assertEqual(event.kind, "created")
        self.assertIn("m-1", event.body)
        self.assertIn("RTX 4090", event.body)
        self.assertIn("4.20", event.body)
        self.assertIn("u-1", event.body)
        self.assertIn(orders.all()[0]["instance_name"], event.body)

    def test_execute_unknown_sends_review_notification(self):
        adapter = FakeAdapter()
        adapter.create_error = OrderUncertainError("timeout")
        adapter.list_instances = lambda *, name="": []
        notifier = RecordingNotifier()
        orders = self.order_store()
        code = self.execute(
            adapter,
            orders,
            self.grab_store(),
            self.options(max_attempts=2),
            max_cycles=1,
            notifier=notifier,
        )
        self.assertEqual(code, 4)
        review = [
            event
            for event in notifier.events
            if event.kind == "review"
        ]
        self.assertEqual(len(review), 1)
        self.assertIn(
            "cloudgpu autodl orders --reconcile",
            review[0].body,
        )
        self.assertIn(
            orders.all()[0]["instance_name"], review[0].body
        )

    def test_execute_auth_failure_sends_paused_without_token(self):
        token = "secret-token-value"
        adapter = FakeAdapter()
        adapter.create_error = AuthFailedError(token)
        notifier = RecordingNotifier()
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.execute(
                adapter,
                self.order_store(),
                self.grab_store(),
                self.options(max_attempts=1),
                max_cycles=1,
                notifier=notifier,
            )
        self.assertEqual(code, 5)
        paused = [
            event
            for event in notifier.events
            if event.kind == "paused"
        ]
        self.assertEqual(len(paused), 1)
        self.assertIn("token", paused[0].body)
        self.assertNotIn(token, paused[0].body)
        self.assertIn("token", err.getvalue())
        self.assertNotIn(token, err.getvalue())

    def test_execute_attempt_exhaustion_sends_stopped(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="waiting",
                instance_name=None,
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=2,
                consecutive_errors=0,
                last_machine=None,
                last_price=None,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        notifier = RecordingNotifier()
        code = self.execute(
            FakeAdapter(),
            self.order_store(),
            store,
            self.options(max_attempts=2),
            max_cycles=2,
            notifier=notifier,
        )
        self.assertEqual(code, 0)
        stopped = [
            event
            for event in notifier.events
            if event.kind == "stopped"
        ]
        self.assertEqual(len(stopped), 1)
        self.assertIn("尝试", stopped[0].body)

    def test_notifier_error_does_not_change_exit_code(self):
        notifier = RecordingNotifier(error=RuntimeError("push down"))
        adapter = FakeAdapter()
        orders = self.order_store()
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.execute(
                adapter,
                orders,
                self.grab_store(),
                self.options(max_attempts=1),
                max_cycles=1,
                notifier=notifier,
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(adapter.created), 1)
        self.assertIn("通知失败", err.getvalue())

    def test_resume_success_sends_created_notification(self):
        store = self.grab_store()
        self._resume_run(store, phase="submitting")

        class Instance:
            uuid = "u-x"
            name = "grab-x"

        adapter = FakeAdapter()
        adapter.list_instances = lambda *, name="": [Instance()]
        notifier = RecordingNotifier()
        code = self.execute(
            adapter,
            self.order_store(),
            store,
            self.options(max_attempts=1),
            max_cycles=2,
            notifier=notifier,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(notifier.events), 1)
        self.assertEqual(notifier.events[0].kind, "created")
        self.assertIn("grab-x", notifier.events[0].body)

    def test_resume_review_sends_review_notification(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")
        adapter = FakeAdapter()
        adapter.list_instances = lambda *, name="": []
        notifier = RecordingNotifier()
        code = self.execute(
            adapter,
            self.order_store(),
            store,
            self.options(max_attempts=1),
            max_cycles=2,
            notifier=notifier,
        )
        self.assertEqual(code, 4)
        self.assertEqual(len(notifier.events), 1)
        event = notifier.events[0]
        self.assertEqual(event.kind, "review")
        self.assertIn("未找到订单或实例", event.body)
        self.assertIn(
            "cloudgpu autodl orders --reconcile", event.body
        )

    def test_resume_auth_sends_review_with_hint_not_token(self):
        token = "secret-token-value"
        store = self.grab_store()
        self._resume_run(store, phase="review")

        def fail(*, name=""):
            raise AuthFailedError(token)

        adapter = FakeAdapter()
        adapter.list_instances = fail
        notifier = RecordingNotifier()
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.execute(
                adapter,
                self.order_store(),
                store,
                self.options(max_attempts=1),
                max_cycles=2,
                notifier=notifier,
            )
        self.assertEqual(code, 5)
        self.assertEqual(len(notifier.events), 1)
        event = notifier.events[0]
        self.assertEqual(event.kind, "review")
        self.assertIn("token", event.body)
        self.assertNotIn(token, event.body)
        self.assertIn("token", err.getvalue())
        self.assertNotIn(token, err.getvalue())
        self.assertEqual(store.load("a").phase, "review")

    def test_resume_adapter_error_sends_review_notification(self):
        store = self.grab_store()
        self._resume_run(store, phase="review")

        def fail(*, name=""):
            raise OrderUncertainError("secret-token-value")

        adapter = FakeAdapter()
        adapter.list_instances = fail
        notifier = RecordingNotifier()
        code = self.execute(
            adapter,
            self.order_store(),
            store,
            self.options(max_attempts=1),
            max_cycles=2,
            notifier=notifier,
        )
        self.assertEqual(code, 3)
        self.assertEqual(len(notifier.events), 1)
        event = notifier.events[0]
        self.assertEqual(event.kind, "review")
        self.assertIn("OrderUncertainError", event.body)
        self.assertNotIn("secret-token-value", event.body)
        self.assertIn(
            "cloudgpu autodl orders --reconcile", event.body
        )

    def test_execute_respects_existing_attempt_budget(self):
        store = self.grab_store()
        store.save(
            GrabRun(
                target="a",
                phase="waiting",
                instance_name=None,
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=2,
                consecutive_errors=0,
                last_machine=None,
                last_price=None,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        adapter = FakeAdapter()
        code = self.execute(
            adapter,
            self.order_store(),
            store,
            self.options(max_attempts=2),
            max_cycles=3,
        )
        self.assertEqual(code, 0)
        self.assertEqual(adapter.write_calls, [])


if __name__ == "__main__":
    unittest.main()
