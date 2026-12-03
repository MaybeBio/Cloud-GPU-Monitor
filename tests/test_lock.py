import tempfile
import unittest
from pathlib import Path

from cloudgpu.lock import FileLock, LockError


class FileLockTests(unittest.TestCase):
    def test_acquire_release_reacquire(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.lock"
            lock = FileLock(path)
            lock.acquire()
            lock.release()
            again = FileLock(path)
            again.acquire()
            again.release()

    def test_second_lock_fails_while_held(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.lock"
            first = FileLock(path)
            first.acquire()
            second = FileLock(path)
            with self.assertRaises(LockError):
                second.acquire()
            first.release()
            second.acquire()
            second.release()

    def test_parent_directory_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "state.lock"
            lock = FileLock(path)
            lock.acquire()
            self.assertTrue(path.parent.exists())
            lock.release()
