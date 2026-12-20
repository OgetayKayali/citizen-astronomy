"""Track individual worker scratch directories, including on removable drives."""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import stat
from uuid import uuid4

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Signal

from photometry_app.core.research_storage import RESULTS, is_link, results_size

MARKER = ".cast-batch"


def registry():
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    if not base:
        raise OSError("No local application data directory")
    return Path(base) / "Citizen Astronomy" / "ResearchWorker" / "batches"


def _lock(path):
    lock = QLockFile(str(path))
    lock.setStaleLockTime(0)  # Only a dead process releases a long or paused job.
    if lock.tryLock(0):
        return lock
    if lock.error() != QLockFile.LockError.LockFailedError:
        raise OSError("Cannot check batch lock")
    return None


class Scratch:
    """Publish a receipt only after the private directory and owner lock exist."""
    def __init__(self, root):
        token = uuid4().hex
        self.folder = Path(root).resolve(strict=True) / ("cast-research-" + token)
        self.record = registry() / (token + ".path")
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.owner = _lock(self.record.with_suffix(".lock"))
        if not self.owner:
            raise OSError("Cannot reserve batch directory")
        self.folder.mkdir(mode=0o700)
        try:
            (self.folder / MARKER).write_text(token, encoding="ascii")
            with self.record.open("x", encoding="utf8") as handle:
                handle.write(str(self.folder))
        except OSError:
            (self.folder / MARKER).unlink(missing_ok=True)
            self.folder.rmdir()
            raise

    def path(self):
        return str(self.folder)

    def remove(self):
        self.owner.unlock()
        # If a file is locked or the drive went offline, retain the receipt for retry.
        inspect_batch(self.record, Usage(), clear=True)


@dataclass
class Usage:
    temporary: int = 0
    cleared: int = 0
    busy: int = 0
    skipped: int = 0


def _ordinary(path, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if is_link(info) or not expected(info.st_mode):
        raise OSError("Unexpected batch entry")
    return info.st_size


def _contents(folder):
    """Allow only the worker's two-level layout. Never recursively erase a tree."""
    files, dirs = [], []
    for entry in folder.iterdir():
        if entry.name == MARKER:
            continue
        if entry.name == "policy.json":
            files.append(entry)
        elif re.fullmatch(r"cast-fields-[a-z0-9_]{8}", entry.name):
            _ordinary(entry, directory=True)
            dirs.append(entry)
            for image in entry.iterdir():
                if not re.fullmatch(r"(?:frame_\d+\.(?:fits|fz)|ztf_\d{14}_\d{6}_z[gri]_c\d\d_o_q[1-4]_sciimg\.fits)", image.name):
                    raise OSError("Unexpected download")
                files.append(image)
        else:
            raise OSError("Unexpected batch file")
    return files, dirs, sum(_ordinary(path) for path in files)


def inspect_batch(record, usage, *, clear):
    owner = child = None
    try:
        if not re.fullmatch("[a-f0-9]{32}", record.stem) or _ordinary(record) > 32768:
            raise OSError("Invalid receipt")
        if clear:
            owner = _lock(record.with_suffix(".lock"))
            if owner:
                child = _lock(record.with_suffix(".child.lock"))
        folder = Path(record.read_text(encoding="utf8"))
        if not folder.is_absolute() or folder.name != "cast-research-" + record.stem:
            raise OSError("Invalid batch location")
        try:
            _ordinary(folder, directory=True)
        except FileNotFoundError:
            # An OS temp cleaner may already have removed this batch.
            if child and folder.parent.is_dir():
                record.unlink(missing_ok=True)
                return
            raise
        marker = folder / MARKER
        if (_ordinary(marker) != 32 or marker.read_text(encoding="ascii") != record.stem
                or folder.resolve(strict=True) != folder):
            raise OSError("Cannot verify ownership")
        files, dirs, size = _contents(folder)
        usage.temporary += size
        if not clear:
            return
        if not child:
            usage.busy += 1
            return
        for path in files:
            path.unlink()
        for path in dirs:
            path.rmdir()
        marker.unlink()
        folder.rmdir()
        record.unlink()
        usage.temporary -= size
        usage.cleared += size
    except (OSError, ValueError, RuntimeError):
        usage.skipped += 1
    finally:
        for lock in (child, owner):
            if lock:
                lock.unlock()


def inspect_storage(clear=False):
    usage = Usage()
    try:
        for record in registry().glob("*.path"):
            inspect_batch(record, usage, clear=clear)
    except OSError:
        usage.skipped += 1
    return usage


def cleanup_on_startup():
    inspect_storage(clear=True)


def readable(size):
    if size is None:
        return "Unavailable"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:,.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1000


class StorageScan(QObject):
    """Run drive queries and evidence enumeration away from the GUI thread."""
    finished = Signal(str, str, str)

    def __init__(self, folder, clear):
        super().__init__()
        self.folder, self.clear = folder, clear

    def run(self):
        def free(path):
            try:
                return readable(shutil.disk_usage(path).free)
            except (OSError, ValueError):
                return "Unavailable"

        usage = inspect_storage(self.clear)
        try:
            saved = readable(results_size())
        except OSError:
            saved = "Unavailable"
        results_drive = RESULTS
        while not results_drive.exists() and results_drive.parent != results_drive:
            results_drive = results_drive.parent
        details = (f"Temporary files   {readable(usage.temporary)}     ·     Saved results   {saved}\n"
                   f"Free on download drive   {free(self.folder)}     ·     Free on results drive   {free(results_drive)}")
        notes = []
        if self.clear:
            notes.append(f"Cleared {readable(usage.cleared)}.")
        if usage.busy:
            notes.append("Active and paused work was kept.")
        if usage.skipped:
            notes.append(f"Couldn’t verify or access {usage.skipped} folder(s). Recheck the drive and retry.")
        self.finished.emit(self.folder, details, " ".join(notes))
