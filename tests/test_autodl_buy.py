import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLImage, AutoDLQuote
from cloudgpu.autodl_buy import (
    BuyBlockedError,
    NoCandidateError,
    execute_buy,
    prepare_buy,
    reconcile_orders,
)
from cloudgpu.errors import (
    AuthFailedError,
    OrderRejectedError,
    OrderUncertainError,
)
from cloudgpu.models import GpuOffer
from cloudgpu.orders import OrderStore


def clock():
    return lambda: datetime(
        2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc
    )


def offer(free=2, price=2.5, machine_id="m-1", cuda="12.8"):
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
        extra={"highest_cuda_version": cuda},
    )


class FakeAdapter:
    platform = "autodl"

    def __init__(self):
        self.candidates = [offer()]
        self.quote = AutoDLQuote({"origin_price": 4200}, 4.2)
        self.create_error = None
        self.create_hook = None
        self.created = []
        self.preview_calls = []
        self.regions = []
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

    def list_images(self, *, gpu_model):
        return list(self.images)

    def search_candidates(self, *, gpu_model, count, region=None):
        self.regions.append(region)
        return [
            item for item in self.candidates if item.free >= count
        ]

    def preview_order(self, *, machine_id, count):
        self.preview_calls.append((machine_id, count))
        return self.quote

    def create_payg_order(self, **kwargs):
        if self.create_hook is not None:
            self.create_hook(**kwargs)
        if self.create_error:
            raise self.create_error
        self.created.append(kwargs)
        return "u-1"

    def list_instances(self, *, name=""):
        return []


class BuyServiceTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        store = OrderStore(
            Path(self.tmp.name) / "orders.db", clock=clock()
        )
        return FakeAdapter(), store

    def test_prepare_buy_dry_run_does_not_write(self):
        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        self.assertEqual(plan.offer.machine_id, "m-1")
        self.assertAlmostEqual(plan.quote.hourly_total, 4.2)
        self.assertTrue(plan.instance_name.startswith("cloudgpu-"))
        self.assertEqual(store.all(), [])

    def test_prepare_requires_known_image(self):
        adapter, store = self.make()
        with self.assertRaises(ValueError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=1,
                image_id="base:missing",
                clock=clock(),
            )

    def test_prepare_rejects_over_price_and_cuda(self):
        adapter, store = self.make()
        adapter.quote = AutoDLQuote(
            {"origin_price": 6000}, 6.0
        )
        with self.assertRaises(NoCandidateError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=1,
                image_id="base:img",
                max_hourly=5,
                clock=clock(),
            )
        adapter.quote = AutoDLQuote(
            {"origin_price": 4200}, 4.2
        )
        adapter.candidates = [offer(cuda="12.0")]
        with self.assertRaises(NoCandidateError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=1,
                image_id="base:img",
                clock=clock(),
            )

    def test_execute_success_writes_ledger(self):
        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        result = execute_buy(
            adapter, store, plan, max_hourly=5, clock=clock()
        )
        self.assertEqual(result.status, "created")
        self.assertEqual(result.instance_uuid, "u-1")
        self.assertEqual(len(adapter.created), 1)
        rows = store.all()
        self.assertEqual(rows[0]["status"], "created")
        self.assertEqual(rows[0]["instance_uuid"], "u-1")

    def test_execute_requires_price_cap(self):
        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            clock=clock(),
        )
        with self.assertRaises(ValueError):
            execute_buy(adapter, store, plan, max_hourly=None)

    def test_execute_unknown_blocks_next_buy(self):
        adapter, store = self.make()
        adapter.create_error = OrderUncertainError("timeout")
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(OrderUncertainError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(
            store.all()[0]["status"], "unknown"
        )
        with self.assertRaises(BuyBlockedError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=1,
                image_id="base:img",
                max_hourly=5,
                clock=clock(),
            )

    def test_execute_sold_out_is_terminal(self):
        adapter, store = self.make()
        adapter.create_error = OrderRejectedError(
            "sold", kind="sold_out"
        )
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(OrderRejectedError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(
            store.all()[0]["status"], "sold_out"
        )
        self.assertEqual(store.blocking(), [])

    def test_execute_recheck_failure_does_not_create(self):
        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        adapter.candidates = [offer(free=0)]
        with self.assertRaises(NoCandidateError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(adapter.created, [])
        self.assertEqual(store.all(), [])

    def test_reconcile_unknown_to_created(self):
        adapter, store = self.make()
        adapter.create_error = OrderUncertainError("timeout")
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(OrderUncertainError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )

        order = store.all()[0]

        class Instance:
            uuid = "u-1"
            name = order["instance_name"]

        adapter.list_instances = lambda *, name="": [Instance()]
        rows = reconcile_orders(adapter, store)
        self.assertEqual(rows[0]["status"], "created")
        self.assertEqual(store.blocking(), [])

    def test_execute_auth_failed_marks_rejected(self):
        adapter, store = self.make()
        adapter.create_error = AuthFailedError("auth")
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(AuthFailedError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(
            store.all()[0]["status"], "rejected"
        )
        self.assertEqual(store.blocking(), [])

    def test_execute_uses_original_region(self):
        from dataclasses import replace

        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            region="西北B区",
            max_hourly=5,
            clock=clock(),
        )
        plan = replace(
            plan,
            offer=replace(
                plan.offer, region="西北企业区"
            ),
        )
        adapter.regions.clear()
        execute_buy(
            adapter, store, plan, max_hourly=5, clock=clock()
        )
        self.assertEqual(adapter.regions, ["西北B区"])

    def test_execute_submits_rechecked_price(self):
        adapter, store = self.make()
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        adapter.quote = AutoDLQuote(
            {"origin_price": 4500}, 4.5
        )
        execute_buy(
            adapter, store, plan, max_hourly=5, clock=clock()
        )
        self.assertEqual(
            adapter.created[0]["price_info"]["origin_price"],
            4500,
        )

    def test_ledger_exists_inside_create(self):
        adapter, store = self.make()
        seen = []
        adapter.create_hook = lambda **kwargs: seen.append(
            len(store.blocking())
        )
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        execute_buy(
            adapter, store, plan, max_hourly=5, clock=clock()
        )
        self.assertEqual(seen, [1])

    def test_reconcile_requires_name_match(self):
        adapter, store = self.make()
        adapter.create_error = OrderUncertainError("timeout")
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(OrderUncertainError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )

        class Instance:
            uuid = "u-other"
            name = "unrelated"

        adapter.list_instances = lambda *, name="": [Instance()]
        reconcile_orders(adapter, store)
        self.assertEqual(
            store.all()[0]["status"], "unknown"
        )

    def test_reconcile_propagates_adapter_error(self):
        adapter, store = self.make()
        adapter.create_error = OrderUncertainError("timeout")
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            clock=clock(),
        )
        with self.assertRaises(OrderUncertainError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )

        def fail(*, name=""):
            raise AuthFailedError("auth")

        adapter.list_instances = fail
        with self.assertRaises(AuthFailedError):
            reconcile_orders(adapter, store)
