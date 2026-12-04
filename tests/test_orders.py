import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.orders import OrderConflictError, OrderStore


def clock():
    return lambda: datetime(2026, 12, 4, tzinfo=timezone.utc)


class OrderStoreTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        return OrderStore(
            Path(self.tmp.name) / "orders.db", clock=clock()
        )

    def intent(self, store, name="cloudgpu-1"):
        return store.create_intent(
            instance_name=name,
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )

    def test_create_and_blocking(self):
        store = self.make()
        order_id = self.intent(store)
        self.assertEqual(len(store.blocking()), 1)
        self.assertEqual(
            store.get(order_id)["status"], "submitting"
        )
        store.mark_created(order_id, "u-1")
        self.assertEqual(store.blocking(), [])
        self.assertEqual(
            store.get(order_id)["instance_uuid"], "u-1"
        )
        self.assertEqual(
            store.get(order_id)["created_at"],
            "2026-12-04T00:00:00Z",
        )

    def test_unique_name_and_persistence(self):
        store = self.make()
        self.intent(store)
        with self.assertRaises(Exception):
            self.intent(store)
        reopened = OrderStore(store.path, clock=clock())
        self.assertTrue(reopened.has_name("cloudgpu-1"))
        self.assertEqual(len(reopened.all()), 1)

    def test_resolve_only_unknown(self):
        store = self.make()
        order_id = self.intent(store)
        store.mark_status(order_id, "unknown", "timeout")
        store.resolve_not_created(order_id)
        self.assertEqual(
            store.get(order_id)["status"], "not_created"
        )
        with self.assertRaises(ValueError):
            store.resolve_not_created(order_id)

    def test_file_permissions(self):
        store = self.make()
        self.intent(store)
        self.assertEqual(
            oct(store.path.stat().st_mode & 0o777), "0o600"
        )

    def test_parent_directory_mode_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "shared"
            parent.mkdir()
            parent.chmod(0o755)
            store = OrderStore(parent / "orders.db")
            self.intent(store)
            self.assertEqual(
                oct(parent.stat().st_mode & 0o777), "0o755"
            )

    def test_create_intent_if_clear_conflict(self):
        store = self.make()
        self.intent(store, name="cloudgpu-1")
        with self.assertRaises(OrderConflictError):
            store.create_intent_if_clear(
                instance_name="cloudgpu-2",
                machine_id="m-1",
                gpu_model="RTX 4090",
                gpu_count=1,
                image_id="base:img",
                hourly_total=4.2,
            )
        self.assertEqual(len(store.all()), 1)
