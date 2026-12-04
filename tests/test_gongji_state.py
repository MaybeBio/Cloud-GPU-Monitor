import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.gongji_state import (
    GongjiPendingStore,
    GongjiStateError,
    GongjiTtlStore,
)


def clock():
    return lambda: datetime(
        2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc
    )


class PendingTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "pending.json"
        return GongjiPendingStore(self.path, clock=clock())

    def add(self, store, name="cloudgpu-1"):
        store.add_submitting(
            name=name,
            image="img",
            mark="m-1",
            resource={"gpu_name": "RTX 4090"},
            ttl_seconds=3600,
        )

    def test_add_and_blocking(self):
        store = self.make()
        self.add(store)
        self.assertEqual(len(store.blocking()), 1)
        self.assertEqual(store.all()[0]["status"], "submitting")
        store.mark_created("cloudgpu-1", 42)
        self.assertEqual(store.blocking(), [])
        self.assertEqual(store.all()[0]["task_id"], 42)
        self.assertEqual(
            store.all()[0]["created_at"],
            "2026-12-04T12:00:00Z",
        )

    def test_add_rejects_when_blocking(self):
        store = self.make()
        self.add(store)
        with self.assertRaises(ValueError):
            self.add(store, name="cloudgpu-2")

    def test_unique_name(self):
        store = self.make()
        self.add(store)
        store.mark_rejected("cloudgpu-1", "no")
        with self.assertRaises(ValueError):
            self.add(store, name="cloudgpu-1")

    def test_unknown_and_resolve(self):
        store = self.make()
        self.add(store)
        store.mark_unknown("cloudgpu-1", "timeout")
        store.resolve_not_created("cloudgpu-1")
        self.assertEqual(
            store.all()[0]["status"], "not_created"
        )
        with self.assertRaises(ValueError):
            store.resolve_not_created("cloudgpu-1")

    def test_persistence_and_permissions(self):
        store = self.make()
        self.add(store)
        reopened = GongjiPendingStore(self.path, clock=clock())
        self.assertEqual(len(reopened.all()), 1)
        self.assertEqual(
            oct(self.path.stat().st_mode & 0o777), "0o600"
        )

    def test_corrupt_file_raises(self):
        store = self.make()
        self.add(store)
        self.path.write_text("{bad", encoding="utf-8")
        with self.assertRaises(GongjiStateError):
            store.all()


class TtlTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ttl.json"
        return GongjiTtlStore(self.path, clock=clock())

    def test_register_list_unregister(self):
        store = self.make()
        store.register(42, 3600, "cloudgpu-1")
        rows = store.list_expiring()
        self.assertEqual(rows[0]["task_id"], 42)
        self.assertEqual(rows[0]["expires_in"], 3600.0)
        self.assertFalse(rows[0]["expired"])
        store.unregister(42)
        self.assertEqual(store.all(), [])

    def test_expired(self):
        store = self.make()
        store.register(42, 3600, "cloudgpu-1")
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        raw["entries"]["42"]["expire_at"] = 0
        self.path.write_text(
            json.dumps(raw), encoding="utf-8"
        )
        self.assertTrue(store.list_expiring()[0]["expired"])

    def test_permissions(self):
        store = self.make()
        store.register(42, 3600, "cloudgpu-1")
        self.assertEqual(
            oct(self.path.stat().st_mode & 0o777), "0o600"
        )

    def test_corrupt_raises(self):
        store = self.make()
        store.register(42, 3600, "cloudgpu-1")
        self.path.write_text("{bad", encoding="utf-8")
        with self.assertRaises(GongjiStateError):
            store.all()

    def test_does_not_create_file_on_init(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "ttl.json"
        GongjiTtlStore(path, clock=clock())
        self.assertFalse(path.exists())
