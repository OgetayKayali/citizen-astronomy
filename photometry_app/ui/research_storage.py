"""Track individual worker scratch directories, including on removable drives."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import stat
from uuid import UUID, uuid4

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Signal

from photometry_app.core.research_cache import ArchiveCache
from photometry_app.core.research_storage import INCOMPLETE, RESULTS, StorageLimits, is_link, results_size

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
    def __init__(self, root, assignment=None):
        token = uuid4().hex
        self.folder = Path(root).resolve(strict=True) / ("cast-research-" + token)
        receipt = str(self.folder)
        if assignment is not None:
            receipt = json.dumps({"folder": receipt, "assignment": str(UUID(assignment))})
        self.record = registry() / (token + ".path")
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.owner = _lock(self.record.with_suffix(".lock"))
        if not self.owner:
            raise OSError("Cannot reserve batch directory")
        self.folder.mkdir(mode=0o700)
        created_record = False
        try:
            (self.folder / MARKER).write_text(token, encoding="ascii")
            with self.record.open("x", encoding="utf8") as handle:
                created_record = True
                handle.write(receipt)
        except OSError:
            if created_record:
                self.record.unlink(missing_ok=True)
            (self.folder / MARKER).unlink(missing_ok=True)
            self.folder.rmdir()
            raise

    def path(self):
        return str(self.folder)

    def remove(self):
        # Reuse our lock until cleanup finishes. Creating new locks may be
        # impossible on a full drive. A failed cleanup leaves a receipt for retry.
        usage = Usage()
        inspect_batch(self.record, usage, clear=True, owner=self.owner)
        return not (usage.busy or usage.skipped)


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
        if re.fullmatch(r"policy\.json(?:\.[A-Za-z0-9]{6})?", entry.name):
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


def _clean_results(assignment, token):
    """Only discard known worker artifacts from an uncommitted, matching assignment."""
    folder = RESULTS / assignment
    marker = folder / INCOMPLETE
    try:
        _ordinary(RESULTS, directory=True)
        _ordinary(folder, directory=True)
        size = _ordinary(marker)
    except FileNotFoundError:
        return 0
    if size != 32 or marker.read_text(encoding="ascii") != token:
        raise OSError("Cannot verify result ownership")
    # An atomic evidence write is the commit point, even if submission failed.
    saved = any((folder / name).exists() for name in ("evidence.json", "submission.json"))
    files, dirs = [], []
    for entry in folder.iterdir():
        if entry == marker:
            continue
        if re.fullmatch(r"(?:evidence|submission)\.part|skybot(?:_nea)?\.json\.tmp", entry.name):
            files.append(entry)
        elif saved:
            continue
        elif re.fullmatch(r"skybot(?:_nea)?\.json\.gz|split-stack\.png|deep-\d+\.png|nea_\d+\.(?:npz|png)", entry.name):
            files.append(entry)
        elif entry.name == "candidates":
            _ordinary(entry, directory=True)
            dirs.append(entry)
            for path in entry.iterdir():
                if not re.fullmatch(r"tic_\d+\.npz", path.name):
                    raise OSError("Unknown candidate file")
                files.append(path)
        elif entry.name == "preview":
            _ordinary(entry, directory=True)
            for path in entry.iterdir():
                if path.name == "blink":
                    _ordinary(path, directory=True)
                    for frame in path.iterdir():
                        if not re.fullmatch(r"frame_\d+\.png", frame.name):
                            raise OSError("Unknown preview frame")
                        files.append(frame)
                    dirs.append(path)
                elif re.fullmatch(r"(?:field|candidate)\.png", path.name):
                    files.append(path)
                else:
                    raise OSError("Unknown preview file")
            dirs.append(entry)
        else:
            raise OSError("Unknown result file")
    cleared = sum(_ordinary(path) for path in files)
    for path in files:
        path.unlink()
    for path in dirs:
        path.rmdir()
    marker.unlink()
    if not saved:
        folder.rmdir()
    return cleared


def inspect_batch(record, usage, *, clear, owner=None):
    child = None
    try:
        if not re.fullmatch("[a-f0-9]{32}", record.stem) or _ordinary(record) > 32768:
            raise OSError("Invalid receipt")
        can_clear = False
        if clear:
            child_path = record.with_suffix(".child.lock")
            # Only the original owner knows its process has exited. Scans
            # always need both locks, as does a batch with a child lock file.
            finished = owner is not None and owner.isLocked()
            if not finished:
                owner = _lock(record.with_suffix(".lock"))
            if owner:
                if finished and not child_path.exists():
                    can_clear = True
                else:
                    child = _lock(child_path)
                    can_clear = child is not None
        receipt = record.read_text(encoding="utf8")
        assignment = None
        if receipt.startswith("{"):
            data = json.loads(receipt)
            assignment = str(UUID(str(data["assignment"])))
            folder = Path(data["folder"])
        else:
            folder = Path(receipt)  # Earlier receipts only tracked downloads.
        if not folder.is_absolute() or folder.name != "cast-research-" + record.stem:
            raise OSError("Invalid batch location")
        results_ok = True
        if can_clear and assignment:
            try:
                usage.cleared += _clean_results(assignment, record.stem)
            except (OSError, ValueError):
                # A locked result must not keep gigabytes of images on the other drive.
                results_ok = False
                usage.skipped += 1
        try:
            _ordinary(folder, directory=True)
        except FileNotFoundError:
            # An OS temp cleaner may already have removed this batch.
            if can_clear and folder.parent.is_dir():
                if results_ok:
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
        if not can_clear:
            usage.busy += 1
            return
        for path in files:
            path.unlink()
        for path in dirs:
            path.rmdir()
        marker.unlink()
        folder.rmdir()
        if results_ok:
            record.unlink()
        usage.temporary -= size
        usage.cleared += size
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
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
    try:
        # Settings may not have loaded yet. Only remove expired or interrupted writes.
        ArchiveCache(RESULTS, StorageLimits(cache=1000)).prune()
    except OSError:
        pass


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

    def __init__(self, folder, clear, limits=None):
        self.limits = limits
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
            size, removed = ArchiveCache(RESULTS, self.limits).prune(clear=self.clear)
            usage.cleared += removed
            cached = readable(size)
        except OSError:
            cached = "Unavailable"
            usage.skipped += 1
        try:
            saved = readable(results_size())
        except OSError:
            saved = "Unavailable"
        results_drive = RESULTS
        while not results_drive.exists() and results_drive.parent != results_drive:
            results_drive = results_drive.parent
        details = (f"Temporary files   {readable(usage.temporary)}     ·     Cache   {cached}     ·     Saved results   {saved}\n"
                   f"Free on download drive   {free(self.folder)}     ·     Free on results drive   {free(results_drive)}")
        notes = []
        if self.clear:
            notes.append(f"Cleared {readable(usage.cleared)}.")
        if usage.busy:
            notes.append("Active and paused work was kept.")
        if usage.skipped:
            notes.append(f"Couldn’t verify or access {usage.skipped} folder(s). Recheck the drive and retry.")
        self.finished.emit(self.folder, details, " ".join(notes))
