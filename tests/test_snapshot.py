import unittest
from datetime import datetime, timezone

from cloudgpu.config import AppConfig, TargetConfig
from cloudgpu.errors import AdapterError, AuthRequiredError
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import collect_snapshot


def make_offer(
    platform="mornai",
    model="RTX4090",
    kind="cloud",
    free=1,
    region=None,
    machine_id=None,
    price=None,
    memory=24,
):
    return GpuOffer(
        platform=platform,
        service_kind=kind,
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=memory,
        free=free,
        total=8,
        region=region,
        machine_id=machine_id,
        price_per_hour=price,
        charge_type="payg",
        url="https://example.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


def target(name, platform, **options):
    options.setdefault("min_free", 1)
    return TargetConfig(name, platform, options)


def config(targets):
    return AppConfig(
        interval=30,
        jitter=5,
        state_file="~/.cloudgpu/state.json",
        notify=("terminal",),
        platforms={},
        targets=tuple(targets),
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


class FakeMatpool:
    platform = "matpool"

    def __init__(self, machines=None, error=None, models=None):
        self.machines = list(machines or [])
        self.error = error
        self.models = models or [
            {"name": "NVIDIA RTX 4090", "count": 1, "min_price": 3}
        ]
        self.calls = []

    def list_models(self):
        return list(self.models)

    def list_regions(self):
        return [{"name": "13区", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return list(self.machines)


class FakeAutoDL:
    platform = "autodl"

    def __init__(self, error=None):
        self.error = error or AuthRequiredError(
            "缺少 AutoDL token。autodl.token"
        )

    def require_token(self):
        raise self.error

    def list_offers(self, **kwargs):
        raise self.error


class FakeAutoDLConstruction:
    platform = "autodl"

    def __init__(self, error):
        self.error = error

    def list_models(self):
        raise self.error


class SnapshotTests(unittest.TestCase):
    def clock(self):
        return lambda: datetime(2026, 12, 4, tzinfo=timezone.utc)

    def test_collect_snapshot_records_target_status(self):
        cfg = config([target("a", "mornai")])
        snap = collect_snapshot(
            cfg, adapters={"mornai": FakeMornAI([make_offer()])}
        )
        status = {s.target: s for s in snap.target_statuses}["a"]
        self.assertTrue(status.ok)
        self.assertEqual(status.error_count, 0)
        self.assertIsNone(status.last_success_at)
        self.assertIsNone(status.last_error)

    def test_collect_snapshot_records_failed_target_status(self):
        snap = collect_snapshot(
            config([target("bad", "mornai")]),
            adapters={"mornai": FakeMornAI(error=AdapterError("down"))},
            clock=self.clock(),
        )
        status = {s.target: s for s in snap.target_statuses}["bad"]
        self.assertFalse(status.ok)
        self.assertEqual(status.error_count, 1)
        self.assertIn("down", status.last_error)
        self.assertEqual(
            status.checked_at, "2026-12-04T00:00:00Z"
        )

    def test_collects_and_sorts_by_price(self):
        mornai = FakeMornAI(
            [
                make_offer(
                    platform="mornai",
                    model="RTX4090",
                    price=5.0,
                )
            ]
        )
        matpool = FakeMatpool(
            [
                make_offer(
                    platform="matpool",
                    model="NVIDIA RTX 4090",
                    kind="machine",
                    region="13区",
                    machine_id="m-1",
                    price=3.0,
                )
            ]
        )
        snapshot = collect_snapshot(
            config(
                [
                    target("mornai", "mornai", gpu=("4090",)),
                    target(
                        "matpool",
                        "matpool",
                        gpu="4090",
                        region="13区",
                    ),
                ]
            ),
            adapters={"mornai": mornai, "matpool": matpool},
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 2)
        self.assertEqual(snapshot.targets_total, 2)
        self.assertEqual(
            [item.offer.price_per_hour for item in snapshot.items],
            [3.0, 5.0],
        )
        self.assertEqual(snapshot.items[0].target, "matpool")
        self.assertEqual(
            snapshot.checked_at, "2026-12-04T00:00:00Z"
        )

    def test_partial_failure_is_isolated(self):
        snapshot = collect_snapshot(
            config(
                [
                    target("bad", "autodl", scope="region", gpu=("4090",)),
                    target("good", "mornai", gpu=("4090",)),
                ]
            ),
            adapters={
                "autodl": FakeAutoDL(),
                "mornai": FakeMornAI([make_offer()]),
            },
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 1)
        self.assertEqual(snapshot.targets_total, 2)
        self.assertEqual(len(snapshot.items), 1)
        self.assertEqual(len(snapshot.errors), 1)
        self.assertEqual(snapshot.errors[0].target, "bad")
        self.assertEqual(snapshot.errors[0].platform, "autodl")
        self.assertIn("token", snapshot.errors[0].error)

    def test_all_fail_has_zero_ok(self):
        snapshot = collect_snapshot(
            config(
                [
                    target("bad1", "autodl", scope="region", gpu=("4090",)),
                    target("bad2", "mornai"),
                ]
            ),
            adapters={
                "autodl": FakeAutoDL(),
                "mornai": FakeMornAI(error=AdapterError("down")),
            },
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 0)
        self.assertEqual(snapshot.targets_total, 2)
        self.assertEqual(len(snapshot.errors), 2)
        self.assertEqual(snapshot.items, ())

    def test_snapshot_keeps_same_offer_for_each_target(self):
        offer = make_offer()
        cfg = config([
            target("a", "mornai"),
            target("b", "mornai"),
        ])
        snap = collect_snapshot(
            cfg, adapters={"mornai": FakeMornAI([offer])}
        )
        self.assertEqual([item.target for item in snap.items], ["a", "b"])

    def test_dedupe_keeps_different_machine_ids(self):
        offers = [
            make_offer(
                platform="matpool",
                model="NVIDIA RTX 4090",
                kind="machine",
                region="13区",
                machine_id="m-1",
                price=3.0,
            ),
            make_offer(
                platform="matpool",
                model="NVIDIA RTX 4090",
                kind="machine",
                region="13区",
                machine_id="m-2",
                price=3.0,
            ),
        ]
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "p", "matpool", gpu="4090", region="13区"
                    )
                ]
            ),
            adapters={"matpool": FakeMatpool(offers)},
            clock=self.clock(),
        )
        self.assertEqual(len(snapshot.items), 2)
        self.assertEqual(
            {
                item.offer.machine_id
                for item in snapshot.items
            },
            {"m-1", "m-2"},
        )

    def test_platform_filter_limits_targets(self):
        mornai = FakeMornAI([make_offer()])
        matpool = FakeMatpool(
            [
                make_offer(
                    platform="matpool",
                    model="NVIDIA RTX 4090",
                    kind="machine",
                    region="13区",
                    machine_id="m-1",
                )
            ]
        )
        snapshot = collect_snapshot(
            config(
                [
                    target("m", "mornai", gpu=("4090",)),
                    target(
                        "p", "matpool", gpu="4090", region="13区"
                    ),
                ]
            ),
            adapters={"mornai": mornai, "matpool": matpool},
            platforms={"mornai"},
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_total, 1)
        self.assertEqual(snapshot.targets_ok, 1)
        self.assertEqual(len(snapshot.items), 1)
        self.assertEqual(matpool.calls, [])

    def test_mornai_both_kinds(self):
        fake = FakeMornAI(
            [
                make_offer(kind="cloud", model="RTX4090"),
                make_offer(kind="container", model="RTX4090"),
            ]
        )

        def list_by_kind(*, kind=None):
            return [
                offer
                for offer in fake.offers
                if offer.service_kind == kind
            ]

        fake.list_offers = list_by_kind
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "both", "mornai", kind="both", gpu=("4090",)
                    )
                ]
            ),
            adapters={"mornai": fake},
            clock=self.clock(),
        )
        self.assertEqual(len(snapshot.items), 2)
        self.assertEqual(
            {item.offer.service_kind for item in snapshot.items},
            {"cloud", "container"},
        )

    def test_multi_kind_partial_failure_discards_target(self):
        fake = FakeMornAI()

        def list_offers(*, kind=None):
            if kind == "container":
                raise AdapterError("container down")
            return [make_offer(kind="cloud")]

        fake.list_offers = list_offers
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "both", "mornai", kind="both", gpu=("4090",)
                    )
                ]
            ),
            adapters={"mornai": fake},
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 0)
        self.assertEqual(snapshot.items, ())
        self.assertEqual(len(snapshot.errors), 1)
        self.assertIn("container down", snapshot.errors[0].error)

    def test_target_filters_apply(self):
        fake = FakeMornAI(
            [
                make_offer(model="RTX4090", free=1),
                make_offer(model="RTX4090", free=2),
                make_offer(model="A100", free=8),
            ]
        )
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "m", "mornai", gpu=("4090",), min_free=2
                    )
                ]
            ),
            adapters={"mornai": fake},
            clock=self.clock(),
        )
        self.assertEqual(len(snapshot.items), 1)
        self.assertEqual(snapshot.items[0].offer.free, 2)

    def test_unknown_model_is_target_error(self):
        matpool = FakeMatpool(
            models=[{"name": "NVIDIA A16", "count": 1, "min_price": 1}]
        )
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "bad", "matpool", gpu="4090", region="13区"
                    )
                ]
            ),
            adapters={"matpool": matpool},
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 0)
        self.assertEqual(len(snapshot.errors), 1)
        self.assertIn("型号不存在", snapshot.errors[0].error)

    def test_empty_result_is_success(self):
        snapshot = collect_snapshot(
            config([target("m", "mornai")]),
            adapters={"mornai": FakeMornAI([])},
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 1)
        self.assertEqual(snapshot.items, ())

    def test_status_kept_for_broken_construction(self):
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "bad",
                        "autodl",
                        scope="machine",
                        regions=("北京B区",),
                        gpu=("RTX 4090",),
                    )
                ]
            ),
            adapters={
                "autodl": FakeAutoDLConstruction(
                    AuthRequiredError("缺少 AutoDL token")
                )
            },
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 0)
        self.assertEqual(snapshot.targets_total, 1)
        self.assertEqual(len(snapshot.target_statuses), 1)
        status = snapshot.target_statuses[0]
        self.assertFalse(status.ok)
        self.assertIn("token", status.last_error)
        self.assertTrue(status.stale)

    def test_non_adapter_construction_error_is_isolated(self):
        snapshot = collect_snapshot(
            config(
                [
                    target(
                        "bad",
                        "autodl",
                        scope="machine",
                        regions=("北京B区",),
                        gpu=("RTX 4090",),
                    ),
                    target("good", "mornai"),
                ]
            ),
            adapters={
                "autodl": FakeAutoDLConstruction(ValueError("boom")),
                "mornai": FakeMornAI([make_offer()]),
            },
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 1)
        self.assertEqual(snapshot.targets_total, 2)
        self.assertEqual(len(snapshot.target_statuses), 2)
        statuses = {
            status.target: status for status in snapshot.target_statuses
        }
        self.assertFalse(statuses["bad"].ok)
        self.assertIn("boom", statuses["bad"].last_error)
        self.assertTrue(statuses["good"].ok)

    def test_non_adapter_fetch_error_is_isolated(self):
        snapshot = collect_snapshot(
            config(
                [
                    target("bad", "mornai"),
                    target("good", "mornai"),
                ]
            ),
            adapters={
                "mornai": FakeMornAI(
                    error=RuntimeError("unexpected")
                )
            },
            clock=self.clock(),
        )
        self.assertEqual(snapshot.targets_ok, 0)
        self.assertEqual(len(snapshot.target_statuses), 2)
