import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLImage, AutoDLQuote
from cloudgpu.autodl_buy import BuyConstraints, NoCandidateError
from cloudgpu.config import load_config
from cloudgpu.grab import load_grab_options, plan_grab, run_shadow
from cloudgpu.grab_store import GrabRun, GrabStore
from cloudgpu.models import GpuOffer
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
        return "u-1"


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
            deadline="2026-12-06T00:00:00Z",
        )
        self.assertEqual(options.image_id, "other:img")
        self.assertEqual(options.count, 4)
        self.assertEqual(options.max_hourly, 7)
        self.assertEqual(options.max_attempts, 2)
        self.assertEqual(options.interval, 20)
        self.assertEqual(
            options.deadline,
            datetime(2026, 12, 6, tzinfo=timezone.utc),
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

    def test_shadow_ignores_existing_attempt_budget(self):
        orders = self.order_store()
        store = self.grab_store()
        store.save(self.existing_run(attempts=10))
        code = run_shadow(
            FakeAdapter(),
            orders,
            store,
            self.options(),
            sleeper=lambda seconds: None,
            max_cycles=1,
        )
        self.assertEqual(code, 0)
        row = store.load("a")
        self.assertEqual(row.attempts, 0)
        self.assertEqual(row.created_at, "2026-12-05T00:00:00Z")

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
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            self.grab_store().load("a").phase, "waiting"
        )


if __name__ == "__main__":
    unittest.main()
