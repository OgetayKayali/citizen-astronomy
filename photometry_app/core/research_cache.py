"""Disposable, integrity-checked copies of public archive data only."""
from contextlib import contextmanager, suppress
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
import time

from .research_storage import GB, StorageLimits, is_link


class ArchiveCache:
    lifetime = 86400
    max_entries = 1024

    def __init__(self, output, limits=None):
        self.root = Path(output) / ".archive-cache-v1"
        self.limits = limits or StorageLimits()
        self.budget = self.limits.cache * GB

    @contextmanager
    def _writer(self):
        # Non-blocking across desktop workers and concurrent cube requests.
        self.root.mkdir(mode=0o700, exist_ok=True)
        lock = self.root / "writer.lock"
        if is_link(self.root.lstat()) or lock.is_symlink():
            raise OSError("Unsafe cache directory")
        with lock.open("a+b") as handle:
            if is_link(lock.lstat()) or not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise OSError("Unsafe cache lock")
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def _trim(self, pending, clear):
        entries = []
        removed = 0
        for path in self.root.iterdir():
            if not re.fullmatch(r"[a-f0-9]{64}\.bin|write-[\w-]+\.part", path.name):
                continue
            info = path.lstat()
            if is_link(info) or not stat.S_ISREG(info.st_mode):
                continue
            entries.append((info.st_mtime if path.suffix == ".bin" else 0, path, info.st_size))
        used = sum(item[2] for item in entries)
        now = time.time()
        for i, (modified, path, size) in enumerate(sorted(entries)):
            if (clear or not 0 <= now - modified < self.lifetime or
                    used + pending > self.budget or len(entries) - i + bool(pending) > self.max_entries):
                path.unlink()
                used -= size
                removed += size
        return used, removed

    def prune(self, clear=False):
        if not self.root.exists():
            return 0, 0
        with self._writer():
            return self._trim(0, clear)

    def _path(self, key):
        return self.root / (hashlib.sha256(key.encode()).hexdigest() + ".bin")

    def _read(self, key, maximum, consume):
        path = self._path(key)
        consuming = False
        try:
            if not self.budget or is_link(self.root.lstat()) or is_link(path.lstat()):
                return False
            with path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                if (not stat.S_ISREG(info.st_mode) or not 32 < info.st_size <= min(maximum + 32, self.budget)
                        or not 0 <= time.time() - info.st_mtime < self.lifetime):
                    return False
                expected = handle.read(32)
                checksum = hashlib.sha256(key.encode())
                for chunk in iter(lambda: handle.read(262144), b""):
                    checksum.update(chunk)
                    consuming = True
                    consume(chunk)
                    consuming = False
                return checksum.digest() == expected and handle.tell() == info.st_size
        except OSError as exc:
            # Cache I/O is optional. Never suppress a failed destination write.
            if consuming or isinstance(exc, InterruptedError):
                raise
            return False

    def read_bytes(self, key, length):
        data = bytearray()
        if self._read(key, length, data.extend) and len(data) == length:
            return bytes(data)

    def restore(self, key, path, maximum, before_write):
        if not self.budget or not self._path(key).exists():
            return False
        complete = False
        out = path.open("xb")
        try:
            with out:
                def copy(chunk):
                    if before_write:
                        before_write(out.tell(), len(chunk))
                    out.write(chunk)
                hit = self._read(key, maximum, copy)
            complete = hit
            return hit
        finally:
            if not complete:
                path.unlink()

    def _store(self, key, chunks, size):
        if not 0 < size <= self.budget - 32:
            return
        with self._writer():
            # Leave room for a complete new batch as well as the user's reserve.
            self.limits.check_free(self.root, size + 32 + self.limits.temporary * GB)
            self._trim(size + 32, False)
            checksum = hashlib.sha256(key.encode())
            with tempfile.NamedTemporaryFile(dir=self.root, prefix="write-", suffix=".part", delete=False) as f:
                f.write(bytes(32))
                for chunk in chunks:
                    f.write(chunk)
                    checksum.update(chunk)
                if f.tell() != size + 32:
                    raise OSError("Archive data changed")
                f.seek(0)
                f.write(checksum.digest())
            os.replace(f.name, self._path(key))

    def put_file(self, key, path):
        with suppress(OSError), path.open("rb") as f:
            self._store(key, iter(lambda: f.read(262144), b""), path.stat().st_size)

    def put_bytes(self, key, data):
        with suppress(OSError):
            self._store(key, (data,), len(data))
