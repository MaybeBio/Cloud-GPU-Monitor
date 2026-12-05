import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLImage, AutoDLQuote
from cloudgpu.autodl_buy import (
    BuyBlockedError,
    BuyConstraints,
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


def offer(
    free=2,
    price=2.5,
    machine_id="m-1",
    cuda="12.8",
    vram=24,
    mem=32 * 1024 ** 3,
):
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=vram,
        free=free,
        total=8,
        region="西北B区",
        machine_id=machine_id,
        price_per_hour=price,
        charge_type="payg",
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "highest_cuda_version": cuda,
            "mem_per_gpu": mem,
        },
    )


def cuda_version(value):
    if value is None:
        return None
    parts = str(value).strip().split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None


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
        self.constraint_calls = []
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
        self.regions.append(region)
        self.constraint_calls.append(
            {
                "machine_ids": tuple(machine_ids),
                "min_vram_gb": min_vram_gb,
                "min_ram_gb": min_ram_gb,
                "min_cuda": min_cuda,
                "max_card_price": max_card_price,
            }
        )
        result = []
        for item in self.candidates:
            if item.free < count:
                continue
            if machine_ids and item.machine_id not in machine_ids:
                continue
            if min_vram_gb is not None and (
                item.gpu_memory_gb is None
                or item.gpu_memory_gb < min_vram_gb
            ):
                continue
            extra = item.extra or {}
            if min_ram_gb is not None:
                mem = extra.get("mem_per_gpu")
                if not isinstance(mem, int) or mem / 1024 ** 3 < min_ram_gb:
                    continue
            if min_cuda is not None:
                supported = cuda_version(
                    extra.get("highest_cuda_version")
                )
                if supported is None or supported < cuda_version(min_cuda):
                    continue
            if max_card_price is not None and (
                item.price_per_hour is None
                or item.price_per_hour > max_card_price
            ):
                continue
            result.append(item)
        return result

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

    def test_execute_auth_failure_does_not_persist_secret(self):
        token = "secret-token-value"
        adapter, store = self.make()
        adapter.create_error = AuthFailedError(token)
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
        rows = store.all()
        self.assertEqual(rows[0]["status"], "rejected")
        self.assertNotIn(token, rows[0]["error"] or "")
        row = store.get(rows[0]["id"])
        self.assertNotIn(token, str(row))
        self.assertIn("鉴权失败", row["error"])

    def test_execute_uncertain_does_not_persist_adapter_text(self):
        token = "secret-token-value"
        adapter, store = self.make()
        adapter.create_error = OrderUncertainError(token)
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
        row = store.all()[0]
        self.assertEqual(row["status"], "unknown")
        self.assertNotIn(token, row["error"] or "")
        self.assertNotIn(token, str(store.get(row["id"])))

    def test_execute_rejection_does_not_persist_adapter_text(self):
        token = "secret-token-value"
        adapter, store = self.make()
        adapter.create_error = OrderRejectedError(
            token, kind="sold_out", code="MachineGpuNumUpdateFailed"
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
        row = store.all()[0]
        self.assertEqual(row["status"], "sold_out")
        self.assertNotIn(token, row["error"] or "")
        self.assertIn(
            "MachineGpuNumUpdateFailed", row["error"]
        )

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

    def test_prepare_buy_honors_machine_ids(self):
        adapter, store = self.make()
        adapter.candidates = [
            offer(machine_id="m-1"),
            offer(machine_id="m-2"),
        ]
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            constraints=BuyConstraints(machine_ids=("m-2",)),
            clock=clock(),
        )
        self.assertEqual(plan.offer.machine_id, "m-2")

    def test_prepare_buy_honors_hardware_constraints(self):
        adapter, store = self.make()
        adapter.candidates = [
            offer(
                machine_id="m-1",
                price=2.5,
                vram=16,
                mem=16 * 1024 ** 3,
                cuda="11.8",
            ),
            offer(
                machine_id="m-2",
                price=2.0,
                vram=24,
                mem=32 * 1024 ** 3,
                cuda="12.8",
            ),
        ]
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            constraints=BuyConstraints(
                machine_ids=("m-1", "m-2"),
                min_vram_gb=24,
                min_ram_gb=32,
                min_cuda="12.0",
                max_card_price=2.0,
            ),
            clock=clock(),
        )
        self.assertEqual(plan.offer.machine_id, "m-2")
        self.assertEqual(
            adapter.constraint_calls[0],
            {
                "machine_ids": ("m-1", "m-2"),
                "min_vram_gb": 24,
                "min_ram_gb": 32,
                "min_cuda": "12.0",
                "max_card_price": 2.0,
            },
        )

    def test_prepare_buy_excludes_missing_metadata(self):
        adapter, store = self.make()
        candidate = replace(
            offer(machine_id="m-1"),
            extra={"mem_per_gpu": None},
        )
        adapter.candidates = [candidate]
        with self.assertRaises(NoCandidateError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=1,
                image_id="base:img",
                max_hourly=5,
                constraints=BuyConstraints(min_ram_gb=32),
                clock=clock(),
            )

    def test_count_two_checks_card_price(self):
        adapter, store = self.make()
        adapter.candidates = [offer(price=2.5)]
        with self.assertRaises(NoCandidateError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=2,
                image_id="base:img",
                max_hourly=10,
                constraints=BuyConstraints(max_card_price=2.0),
                clock=clock(),
            )

    def test_count_two_checks_order_total(self):
        adapter, store = self.make()
        adapter.candidates = [offer(price=2.5)]
        adapter.quote = AutoDLQuote({"origin_price": 5000}, 5.0)
        with self.assertRaises(NoCandidateError):
            prepare_buy(
                adapter,
                store,
                gpu_model="RTX 4090",
                count=2,
                image_id="base:img",
                max_hourly=4.0,
                constraints=BuyConstraints(max_card_price=3.0),
                clock=clock(),
            )

    def test_count_two_passes_both_caps(self):
        adapter, store = self.make()
        adapter.candidates = [offer(price=2.5)]
        adapter.quote = AutoDLQuote({"origin_price": 5000}, 5.0)
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=2,
            image_id="base:img",
            max_hourly=5.0,
            constraints=BuyConstraints(max_card_price=2.5),
            clock=clock(),
        )
        self.assertEqual(plan.offer.machine_id, "m-1")
        self.assertAlmostEqual(plan.quote.hourly_total, 5.0)

    def test_execute_rechecks_card_price(self):
        adapter, store = self.make()
        adapter.candidates = [offer(price=2.0)]
        constraints = BuyConstraints(max_card_price=2.0)
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            constraints=constraints,
            clock=clock(),
        )
        adapter.candidates = [offer(price=2.5)]
        with self.assertRaises(NoCandidateError):
            execute_buy(
                adapter,
                store,
                plan,
                max_hourly=5,
                constraints=constraints,
                clock=clock(),
            )
        self.assertEqual(adapter.created, [])
        self.assertEqual(store.all(), [])

    def test_execute_rechecks_order_total(self):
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
        adapter.quote = AutoDLQuote({"origin_price": 6000}, 6.0)
        with self.assertRaises(NoCandidateError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(adapter.created, [])

    def test_execute_passes_constraints_to_search(self):
        adapter, store = self.make()
        constraints = BuyConstraints(
            machine_ids=("m-1",),
            min_ram_gb=32,
            max_card_price=3.0,
        )
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            constraints=constraints,
            clock=clock(),
        )
        adapter.constraint_calls.clear()
        execute_buy(
            adapter,
            store,
            plan,
            max_hourly=5,
            constraints=constraints,
            clock=clock(),
        )
        self.assertEqual(
            adapter.constraint_calls[0],
            {
                "machine_ids": ("m-1",),
                "min_vram_gb": None,
                "min_ram_gb": 32,
                "min_cuda": None,
                "max_card_price": 3.0,
            },
        )

    def test_execute_inherits_plan_constraints(self):
        adapter, store = self.make()
        adapter.candidates = [
            offer(machine_id="m-1"),
            offer(machine_id="m-2", price=2.0),
        ]
        plan = prepare_buy(
            adapter,
            store,
            gpu_model="RTX 4090",
            count=1,
            image_id="base:img",
            max_hourly=5,
            constraints=BuyConstraints(
                machine_ids=("m-2",),
                max_card_price=2.0,
            ),
            clock=clock(),
        )
        self.assertEqual(plan.offer.machine_id, "m-2")
        self.assertEqual(plan.constraints.machine_ids, ("m-2",))
        self.assertEqual(plan.constraints.max_card_price, 2.0)

        adapter.candidates = [
            offer(machine_id="m-2", price=2.5)
        ]
        adapter.constraint_calls.clear()
        with self.assertRaises(NoCandidateError):
            execute_buy(
                adapter, store, plan, max_hourly=5, clock=clock()
            )
        self.assertEqual(
            adapter.constraint_calls[0]["machine_ids"], ("m-2",)
        )
        self.assertEqual(
            adapter.constraint_calls[0]["max_card_price"], 2.0
        )
        self.assertEqual(adapter.created, [])
        self.assertEqual(store.all(), [])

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

    def test_exception_order_id_defaults_to_none(self):
        self.assertIsNone(OrderRejectedError("x").order_id)
        self.assertIsNone(OrderUncertainError("x").order_id)

    def test_execute_rejection_hold_for_review_marks_unknown(self):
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
        with self.assertRaises(OrderRejectedError) as ctx:
            execute_buy(
                adapter,
                store,
                plan,
                max_hourly=5,
                clock=clock(),
                hold_for_review=True,
            )
        order_id = ctx.exception.order_id
        self.assertIsNotNone(order_id)
        self.assertEqual(
            store.get(order_id)["status"], "unknown"
        )
        self.assertEqual(len(store.blocking()), 1)

    def test_execute_uncertain_hold_for_review_sets_order_id(self):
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
        with self.assertRaises(OrderUncertainError) as ctx:
            execute_buy(
                adapter,
                store,
                plan,
                max_hourly=5,
                clock=clock(),
                hold_for_review=True,
            )
        order_id = ctx.exception.order_id
        self.assertIsNotNone(order_id)
        self.assertEqual(
            store.get(order_id)["status"], "unknown"
        )

    def test_execute_auth_failed_stays_rejected_in_review_mode(self):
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
                adapter,
                store,
                plan,
                max_hourly=5,
                clock=clock(),
                hold_for_review=True,
            )
        self.assertEqual(
            store.all()[0]["status"], "rejected"
        )
        self.assertEqual(store.blocking(), [])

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
