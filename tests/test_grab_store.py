import stat
import tempfile
import unittest
from pathlib import Path

from cloudgpu.grab_store import GrabRun, GrabStore


def make_run(target="a", **overrides):
    values = dict(
        target=target,
        phase="waiting",
        instance_name="n",
        order_id=None,
        image_id="i",
        count=1,
        max_hourly=3.0,
        attempts=0,
        consecutive_errors=0,
        last_machine=None,
        last_price=None,
        message="",
        created_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    values.update(overrides)
    return GrabRun(**values)


class GrabStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "grab.db"

    def store(self):
        return GrabStore(path=self.path)

    def test_save_and_load_run(self):
        store = self.store()
        store.save(make_run())
        loaded = store.load("a")
        self.assertIsInstance(loaded, GrabRun)
        self.assertEqual(loaded.instance_name, "n")
        self.assertEqual(loaded.phase, "waiting")
        self.assertEqual(loaded.count, 1)
        self.assertEqual(loaded.max_hourly, 3.0)
        self.assertIsNone(loaded.order_id)
        self.assertIsNone(loaded.last_machine)

    def test_load_missing_returns_none(self):
        self.assertIsNone(self.store().load("missing"))

    def test_roundtrip_all_fields(self):
        store = self.store()
        run = make_run(
            phase="submitted",
            order_id=42,
            attempts=3,
            consecutive_errors=1,
            last_machine="m-1",
            last_price=2.5,
            message="ok",
            updated_at="2026-12-05T01:00:00Z",
        )
        store.save(run)
        self.assertEqual(store.load("a"), run)

    def test_save_replaces_same_target(self):
        store = self.store()
        store.save(make_run(phase="waiting"))
        store.save(make_run(phase="submitted", attempts=1))
        loaded = store.load("a")
        self.assertEqual(loaded.phase, "submitted")
        self.assertEqual(loaded.attempts, 1)

    def test_targets_are_independent(self):
        store = self.store()
        store.save(make_run(target="a"))
        store.save(make_run(target="b", phase="done"))
        self.assertEqual(store.load("a").phase, "waiting")
        self.assertEqual(store.load("b").phase, "done")

    def test_delete(self):
        store = self.store()
        store.save(make_run())
        store.delete("a")
        self.assertIsNone(store.load("a"))
        store.delete("a")

    def test_persists_across_instances(self):
        self.store().save(make_run())
        self.assertEqual(self.store().load("a").instance_name, "n")

    def test_store_is_600(self):
        store = self.store()
        self.assertEqual(
            stat.S_IMODE(store.path.stat().st_mode), 0o600
        )

    def test_corrupt_store_fails_closed(self):
        self.path.write_text("not sqlite", encoding="utf-8")
        with self.assertRaises(ValueError):
            GrabStore(self.path).load("a")
        self.assertEqual(
            self.path.read_text(encoding="utf-8"), "not sqlite"
        )

    def test_corrupt_store_load_on_existing_instance(self):
        store = self.store()
        store.save(make_run())
        self.path.write_text("not sqlite", encoding="utf-8")
        with self.assertRaises(ValueError):
            store.load("a")
        with self.assertRaises(ValueError):
            store.save(make_run(target="b"))


if __name__ == "__main__":
    unittest.main()
