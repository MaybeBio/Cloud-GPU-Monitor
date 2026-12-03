from __future__ import annotations

import os
from pathlib import Path


class LockError(RuntimeError):
    """状态文件已被另一个监控进程占用。"""


class FileLock:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self._fd = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            str(self.path),
            os.O_RDWR | os.O_CREAT,
            0o600,
        )
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError:
                    raise LockError(
                        "另一个监控进程正在使用状态文件"
                    ) from None
            else:
                import fcntl

                try:
                    fcntl.flock(
                        fd, fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                except OSError:
                    raise LockError(
                        "另一个监控进程正在使用状态文件"
                    ) from None
        except Exception:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if os.name == "nt":
                import msvcrt

                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False
