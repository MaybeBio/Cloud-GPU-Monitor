import threading
import time
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from cloudgpu.dashboard import (
    DashboardService,
    DashboardState,
    format_free,
    format_price,
    snapshot_payload,
    snapshot_rows,
    _now_text,
)
from cloudgpu.models import GpuOffer
from cloudgpu.snapshot import (
    Snapshot,
    SnapshotError,
    SnapshotItem,
    TargetStatus,
)


def offer(model="RTX 4090", price=2.5, free=1, total=8):
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=24,
        free=free,
        total=total,
        region="西北B区",
        machine_id="m-1",
        price_per_hour=price,
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-04T12:00:00Z",
        extra={},
    )


def snapshot():
    return Snapshot(
        items=(SnapshotItem("a", offer()),),
        errors=(
            SnapshotError("b", "autodl", "缺少 token"),
        ),
        checked_at="2026-12-04T12:00:00Z",
        targets_ok=1,
        targets_total=2,
        target_statuses=(
            TargetStatus(
                target="a",
                platform="autodl",
                ok=True,
                checked_at="2026-12-04T12:00:00Z",
                last_success_at="2026-12-04T12:00:00Z",
                error_count=0,
            ),
        ),
    )


def snapshot_with_status(ok=True):
    status = TargetStatus(
        target="a",
        platform="autodl",
        ok=ok,
        checked_at="2026-12-04T12:00:00Z",
        last_success_at=None,
        error_count=0 if ok else 1,
        last_error=None if ok else "down",
        stale=False,
    )
    return Snapshot(
        items=(SnapshotItem("a", offer()),) if ok else (),
        errors=(
            ()
            if ok
            else (SnapshotError("a", "autodl", "down"),)
        ),
        checked_at="2026-12-04T12:00:00Z",
        targets_ok=1 if ok else 0,
        targets_total=1,
        target_statuses=(status,),
    )


def config(interval=30, jitter=5):
    return SimpleNamespace(interval=interval, jitter=jitter)


class ServiceTests(unittest.TestCase):
    def test_refresh_updates_state(self):
        service = DashboardService(
            config(),
            clock=lambda: datetime(
                2026, 12, 4, tzinfo=timezone.utc
            ),
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            result = service.refresh()
        self.assertEqual(result.checked_at, "2026-12-04T12:00:00Z")
        state = service.state()
        self.assertEqual(state.snapshot, result)
        self.assertIsNone(state.last_error)
        self.assertFalse(state.refreshing)
        self.assertEqual(
            state.last_started_at, "2026-12-04T00:00:00Z"
        )

    def test_refresh_error_keeps_last_snapshot(self):
        service = DashboardService(config())
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            side_effect=RuntimeError("boom"),
        ):
            result = service.refresh()
        self.assertIsNone(result)
        state = service.state()
        self.assertEqual(state.snapshot.checked_at, "2026-12-04T12:00:00Z")
        self.assertIn("boom", state.last_error)

    def test_next_delay(self):
        service = DashboardService(
            config(30, 5), random_func=lambda: 0.5
        )
        self.assertAlmostEqual(service.next_delay(), 32.5)

    def test_dashboard_keeps_last_success_after_failure(self):
        service = DashboardService(config())
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=True),
        ):
            service.refresh()
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=False),
        ):
            service.refresh()
        status = service.state().snapshot.target_statuses[0]
        self.assertIsNotNone(status.last_success_at)
        self.assertEqual(status.error_count, 1)
        self.assertFalse(status.stale)

    def test_dashboard_marks_old_success_stale(self):
        now = [datetime(2026, 12, 4, tzinfo=timezone.utc)]
        service = DashboardService(
            config(10, 0), clock=lambda: now[0]
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=True),
        ):
            service.refresh()
        now[0] = now[0].replace(second=40)
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=False),
        ):
            service.refresh()
        status = service.state().snapshot.target_statuses[0]
        self.assertIsNotNone(status.last_success_at)
        self.assertEqual(status.error_count, 1)
        self.assertTrue(status.stale)

    def test_dashboard_resets_errors_after_success(self):
        service = DashboardService(config())
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=False),
        ):
            service.refresh()
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot_with_status(ok=True),
        ):
            service.refresh()
        status = service.state().snapshot.target_statuses[0]
        self.assertTrue(status.ok)
        self.assertEqual(status.error_count, 0)
        self.assertFalse(status.stale)
        self.assertIsNotNone(status.last_success_at)

    def test_start_and_stop(self):
        service = DashboardService(config(0.01, 0))
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.start()
            deadline = time.time() + 1.0
            while service.state().snapshot is None and time.time() < deadline:
                time.sleep(0.01)
            service.stop()
        self.assertIsNotNone(service.state().snapshot)

    def test_refresh_serialized(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def slow(*args, **kwargs):
            calls.append(1)
            started.set()
            release.wait(1)
            return snapshot()

        service = DashboardService(config())
        with patch(
            "cloudgpu.dashboard.collect_snapshot", side_effect=slow
        ):
            thread = threading.Thread(target=service.refresh)
            thread.start()
            started.wait(1)
            self.assertIsNone(service.refresh())
            release.set()
            thread.join(1)
        self.assertEqual(len(calls), 1)

    def test_loop_survives_refresh_error(self):
        service = DashboardService(config(0.01, 0))
        effects = [RuntimeError("boom"), snapshot()]

        def collect(*args, **kwargs):
            if effects:
                item = effects.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
            return snapshot()

        with patch(
            "cloudgpu.dashboard.collect_snapshot", side_effect=collect
        ):
            service.start()
            deadline = time.time() + 1.0
            while (
                service.state().snapshot is None
                and time.time() < deadline
            ):
                time.sleep(0.01)
            service.stop()
        self.assertIsNotNone(service.state().snapshot)

    def test_stale_after_threshold(self):
        now = [datetime(2026, 12, 4, tzinfo=timezone.utc)]
        service = DashboardService(
            config(10, 0), clock=lambda: now[0]
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        self.assertFalse(service.state().stale)
        now[0] = now[0].replace(second=31)
        self.assertTrue(service.state().stale)

    def test_failure_does_not_update_success(self):
        now = [datetime(2026, 12, 4, tzinfo=timezone.utc)]
        service = DashboardService(
            config(10, 0), clock=lambda: now[0]
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        success = service.state().last_success_at
        now[0] = now[0].replace(second=40)
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            side_effect=RuntimeError("boom"),
        ):
            service.refresh()
        state = service.state()
        self.assertEqual(state.last_success_at, success)
        self.assertTrue(state.stale)

    def test_no_snapshot_not_stale(self):
        service = DashboardService(config(10, 0))
        self.assertFalse(service.state().stale)

    def test_all_failed_is_not_success(self):
        now = [datetime(2026, 12, 4, tzinfo=timezone.utc)]
        service = DashboardService(
            config(10, 0), clock=lambda: now[0]
        )
        failed = Snapshot(
            items=(),
            errors=(SnapshotError("a", "autodl", "down"),),
            checked_at="t",
            targets_ok=0,
            targets_total=1,
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=failed,
        ):
            self.assertIsNone(service.refresh())
        state = service.state()
        self.assertIsNone(state.last_success_at)
        self.assertFalse(state.stale)
        self.assertIn("所有 target", state.last_error)

        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        success = service.state().last_success_at
        now[0] = now[0].replace(second=40)
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=failed,
        ):
            self.assertIsNone(service.refresh())
        state = service.state()
        self.assertEqual(state.last_success_at, success)
        self.assertTrue(state.stale)

    def test_pause_preserves_success_time(self):
        now = [datetime(2026, 12, 4, tzinfo=timezone.utc)]
        service = DashboardService(
            config(10, 0), clock=lambda: now[0]
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        before = service.state()
        service.set_paused(True)
        paused = service.state()
        self.assertTrue(paused.paused)
        self.assertEqual(
            paused.last_success_at, before.last_success_at
        )
        self.assertFalse(paused.stale)

    def test_state_refreshing(self):
        started = threading.Event()
        release = threading.Event()

        def slow(*args, **kwargs):
            started.set()
            release.wait(1)
            return snapshot()

        service = DashboardService(config())
        with patch(
            "cloudgpu.dashboard.collect_snapshot", side_effect=slow
        ):
            thread = threading.Thread(target=service.refresh)
            thread.start()
            started.wait(1)
            self.assertTrue(service.state().refreshing)
            release.set()
            thread.join(1)
        self.assertFalse(service.state().refreshing)


class FormatTests(unittest.TestCase):
    def test_snapshot_rows(self):
        rows = snapshot_rows(snapshot())
        self.assertEqual(rows[0]["target"], "a")
        self.assertEqual(rows[0]["gpu_model"], "RTX 4090")
        self.assertEqual(rows[0]["free"], 1)
        self.assertEqual(rows[0]["total"], 8)
        self.assertEqual(
            rows[0]["target_status"]["target"], "a"
        )
        self.assertTrue(rows[0]["target_status"]["ok"])

    def test_empty_rows(self):
        empty = Snapshot((), (), "t", 0, 0)
        self.assertEqual(snapshot_rows(empty), [])

    def test_payload_includes_target_statuses(self):
        payload = snapshot_payload(
            DashboardState(snapshot(), None, "a", "b", False)
        )
        self.assertEqual(
            payload["offers"][0]["target_status"]["target"], "a"
        )
        self.assertTrue(
            payload["offers"][0]["target_status"]["ok"]
        )
        self.assertEqual(len(payload["target_statuses"]), 1)
        self.assertEqual(
            payload["target_statuses"][0]["target"], "a"
        )

    def test_price_and_free(self):
        self.assertEqual(format_price(2.5), "¥2.50")
        self.assertEqual(format_price(None), "-")
        self.assertEqual(format_free(1, 8), "1/8")
        self.assertEqual(format_free(1, None), "1/?")

    def test_payload_detail_fields_only_when_requested(self):
        current = DashboardState(
            snapshot(), None, "a", "b", False
        )
        plain = snapshot_payload(current)
        self.assertNotIn(
            "detail_fields", plain["offers"][0]
        )
        detailed = snapshot_payload(
            current, include_detail_fields=True
        )
        self.assertEqual(
            detailed["offers"][0]["detail_fields"], []
        )

    def test_payload_without_snapshot(self):
        payload = snapshot_payload(DashboardState(None, "boom", None, None, False))
        self.assertEqual(payload["offers"], [])
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["last_error"], "boom")
        self.assertFalse(payload["refreshing"])

    def test_payload_with_snapshot(self):
        state = DashboardState(
            snapshot(),
            None,
            "a",
            "b",
            False,
        )
        payload = snapshot_payload(state)
        self.assertEqual(payload["targets_ok"], 1)
        self.assertEqual(payload["offers"][0]["target"], "a")
        self.assertEqual(payload["errors"][0]["target"], "b")
        self.assertIn("stale", payload)
        self.assertIn("last_success_at", payload)

    def test_now_text(self):
        self.assertEqual(
            _now_text(
                datetime(2026, 12, 4, tzinfo=timezone.utc)
            ),
            "2026-12-04T00:00:00Z",
        )


class AutoDLBalanceDashboardTests(unittest.TestCase):
    def config(self, show, min_balance=20):
        return SimpleNamespace(
            interval=30,
            jitter=5,
            platforms={
                "autodl": {
                    "show_balance": show,
                    "min_balance": min_balance,
                    "expiry_days": 3,
                    "token_file": None,
                }
            },
        )

    def adapter(self, rows=True, fail=False):
        class Fake:
            def __init__(self):
                self.calls = 0

            def list_instances(self):
                self.calls += 1
                if fail:
                    raise RuntimeError("boom")
                if not rows:
                    return []
                return [SimpleNamespace(
                    uuid="u-1", name="a",
                    deadline="2026-12-06T00:00:00Z",
                )]

            def wallet_balance(self):
                return {"assets": 12345, "voucher_balance": 0}
        return Fake()

    def test_disabled_does_not_query(self):
        adapter = self.adapter()
        service = DashboardService(
            self.config(False), adapters={"autodl": adapter}
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        self.assertEqual(adapter.calls, 0)
        self.assertIsNone(service.state().autodl_balance)

    def test_enabled_shows_low_balance(self):
        adapter = self.adapter()
        service = DashboardService(
            self.config(True),
            adapters={"autodl": adapter},
            clock=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        service._autodl_worker.join(1)
        state = service.state()
        self.assertTrue(state.autodl_balance["low"])
        self.assertAlmostEqual(state.autodl_balance["assets"], 12.345)
        self.assertEqual(len(state.autodl_expiry), 1)

    def test_enabled_without_instances_hides_balance(self):
        adapter = self.adapter(rows=False)
        service = DashboardService(
            self.config(True), adapters={"autodl": adapter}
        )
        with patch(
            "cloudgpu.dashboard.collect_snapshot",
            return_value=snapshot(),
        ):
            service.refresh()
        service._autodl_worker.join(1)
        state = service.state()
        self.assertIsNone(state.autodl_balance)
        self.assertEqual(state.autodl_expiry, ())


class AutoDLMachineQueryTests(unittest.TestCase):
    def test_queries_and_caches_machine_list(self):
        class Adapter:
            def __init__(self):
                self.calls = 0

            def list_machines(self, *, region, gpu_model, min_idle):
                self.calls += 1
                return [offer()]

        adapter = Adapter()
        config = SimpleNamespace(
            interval=30,
            platforms={"autodl": {"token_file": None}},
        )
        service = DashboardService(
            config,
            adapters={"autodl": adapter},
            clock=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
        )
        rows = service.autodl_machines("西北B区", "RTX 4090")
        again = service.autodl_machines("西北B区", "RTX 4090")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(again), 1)
        self.assertEqual(adapter.calls, 1)

    def test_rejects_empty_region_or_model(self):
        service = DashboardService(
            SimpleNamespace(interval=30, platforms={})
        )
        with self.assertRaises(ValueError):
            service.autodl_machines("", "RTX 4090")
        with self.assertRaises(ValueError):
            service.autodl_machines("西北B区", "")
