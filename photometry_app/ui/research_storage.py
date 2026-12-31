"""Track individual worker scratch directories, including on removable drives."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
from uuid import UUID, uuid4

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Signal

from photometry_app.core.research_cache import ArchiveCache
from photometry_app.core.research_storage import INCOMPLETE, RESULTS, StorageLimits, is_link, results_size

MARK_UUID_RE = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
RECONCILE_CHUNK = 200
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
    cleared = _remove_artifacts(folder, saved=saved)
    marker.unlink()
    if not saved:
        folder.rmdir()
    return cleared


def _remove_artifacts(folder, *, saved=False, confirmed=None, curves=None):
    """Validate the whole layout before unlinking any known worker output."""
    files, dirs = [], []
    for entry in folder.iterdir():
        if confirmed and entry.name in ("evidence.json", "submission.json"):
            continue
        if confirmed is not None and entry.name not in confirmed:
            raise OSError("Unexpected submitted result file")
        if entry.name == INCOMPLETE:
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
                if (not re.fullmatch(r"tic_\d+\.npz", path.name)
                        or (curves is not None and path.name not in curves)):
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
    return cleared


def _asteroid_artifacts(codec, folder, engine, unit, cache, record, receipt):
    report = cache["report"]
    if "replay" not in report or receipt != codec.report_digest(report):
        raise ValueError("Missing asteroid replay receipt")
    codec.validate_any_report(report, len(unit["frames"]), engine=engine, science=True,
                              unit=unit, assignment=folder.name)
    if list(record["sha256"].values()) != report["science"]["hashes"]:
        raise ValueError("Archive inputs changed")
    # Only the worker's original files, including the exact pre-review catalog.
    if engine == codec.ztf_work.ENGINE:
        names = {t["id"] + ".png" for t in report["science"]["tracks"]}
        catalog = "skybot.json.gz"
    elif engine == codec.ztf_work.RECOVERY:
        names = {"split-stack.png"}
        catalog = "skybot.json.gz" if report["tracks"] else None
    else:
        names = {f"nea_{i:03d}.{ext}" for i in range(1, min(100, report["tracks"]) + 1) for ext in ("png", "npz")}
        catalog = "skybot_nea.json.gz"
    required = {"evidence.json"}
    if catalog:
        names.add(catalog)
        required.add(catalog)
    if set(cache["local_hashes"]) != required:
        raise ValueError("Missing local asteroid inputs")
    for name in required:
        path = folder / name
        if _ordinary(path) > 64_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != cache["local_hashes"][name]:
            raise ValueError("Local evidence changed")
    return names


def discard_confirmed(assignment, engine, *, sent_report=None, manifest=None, history=None, receipt=None):
    """Only release evidence bound to a stored scientific report and replayable inputs.

    A local submission.json alone is only a retry cache. The server stores one
    immutable report per assignment, alongside its engine and archive manifest.
    """
    from photometry_app.ui.research_job import solar_protocol as solar, tess_protocol as tess
    from photometry_app.ui.research_job import nea_protocol as codec

    try:
        if not isinstance(assignment, str) or str(UUID(assignment)) != assignment or not solar or not tess:
            return False
        asteroid = codec is not None and engine in codec.ASTEROID_ENGINES
        if asteroid and not receipt:
            return False
        if not asteroid and engine not in (*solar.SOLAR_ENGINES, tess.EB_ENGINE, tess.TESS_ENGINE, tess.TESS_FOLLOWUP):
            return False
        folder = RESULTS / assignment
        evidence, submission = folder / "evidence.json", folder / "submission.json"
        _ordinary(RESULTS, directory=True)
        _ordinary(folder, directory=True)
        if _ordinary(submission) > 4_000_000 or _ordinary(evidence) > 64_000_000:
            return False
        cache = json.loads(submission.read_bytes())
        report = cache["report"]
        science = report["science"]
        record = json.loads(evidence.read_bytes())
        unit, result = record["manifest"], record["result"]
        if history is not None:
            if (history["verdict"] not in ("accepted", "pending") or history["id"] != assignment
                    or history["engine_version"] != engine
                    or any(history[k] != report[k] for k in ("tracks", "unmatched", "coverage"))):
                return False
            if receipt is not None:
                # Server reconciliation supplies a cryptographic digest of the stored report.
                if (codec is None or receipt != codec.report_digest(report)
                        or history["batch_key"] != unit["id"]):
                    return False
            else:
                # Older history includes summaries, so require a report that also
                # embeds the server assignment ID and can be rebuilt in full below.
                if science["assignment"] != assignment or history["batch_key"] != science["id"]:
                    return False
        elif manifest is None or report != sent_report:
            return False
        if (record["engine"] != engine or (not asteroid and (result["engine"] != engine or science["engine"] != engine))
                or result["id"] != unit["id"] or (manifest is not None and unit != manifest)
                or cache["fingerprint"] != hashlib.sha256(json.dumps(unit, sort_keys=True).encode()).hexdigest()):
            return False
        curves = None
        if asteroid:
            artifacts = _asteroid_artifacts(codec, folder, engine, unit, cache, record, receipt)
        elif engine in solar.SOLAR_ENGINES:
            followup = engine == solar.SOLAR_FOLLOWUP
            frames = solar.expand_solar(unit)["frames"]
            if (solar.is_solar_followup(unit) != followup
                    or not set(result.get("cutouts", {})) <= {c["id"] for c in science["candidates"]}
                    or record["sha256"] != {f"frame_{i}.fits": h for i, h in enumerate(science["hashes"])}
                    or solar.build_solar_report(result, assignment, followup=followup) != report):
                return False
            solar.validate_solar_report(report, len(frames), unit=unit, assignment=assignment, followup=followup)
            artifacts = {"preview"}
        else:
            tile = tess.expand_tess(unit)
            if (record["sha256"] != {"tile": science["tile_sha256"]}
                    or result["tile_sha256"] != science["tile_sha256"]
                    or any(science[k] != tile[k] for k in ("sector", "camera", "ccd"))):
                return False
            if engine == tess.EB_ENGINE:
                if tess.eb_report(result, unit, assignment) != report:
                    return False
            else:
                followup = engine == tess.TESS_FOLLOWUP
                tess.validate_tess_report(report, len(tile["stars"]), followup=followup)
                # Out-of-range measurements and normalized follow-ups may
                # exist only in the evidence file.
                if (followup != tess.is_tess_followup(unit) or result.get("followup") != report.get("followup")
                        or any(result[k] != v for k, v in science.items() if k != "version")):
                    return False
            artifacts = {"candidates"}
            curves = {f"tic_{c['tic_id']}.npz" for c in science["candidates"]}
        _remove_artifacts(folder, confirmed=artifacts, curves=curves)
        evidence.unlink()
        submission.unlink()
        folder.rmdir()
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError):
        # A locked file or incompatible local format must never fail a submission.
        return False


def local_result_ids(folder=RESULTS) -> list[str]:
    """List local submitted assignment directories eligible for server confirmation checks."""
    ids = []
    try:
        _ordinary(folder, directory=True)
        with os.scandir(folder) as entries:
            for entry in entries:
                if not MARK_UUID_RE.fullmatch(entry.name):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if is_link(info) or not stat.S_ISDIR(info.st_mode):
                        continue
                    path = Path(entry.path)
                    if (path / INCOMPLETE).exists():
                        continue
                    if (path / "submission.json").is_file() and (path / "evidence.json").is_file():
                        ids.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return []
    ids.sort()
    return ids


def reconcile_history(rows):
    """Retry cleanup only for assignments explicitly returned by the member API."""
    removed = 0
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            receipt = row.get("report_sha256")
            if not isinstance(receipt, str):
                receipt = None
            if discard_confirmed(row["id"], row.get("engine_version"), history=row, receipt=receipt):
                removed += 1
    return removed


class ReconcileScan(QObject):
    """Enumerate local submitted assignment IDs away from the GUI thread."""
    finished = Signal(int, list)

    def __init__(self, generation: int, folder=None):
        super().__init__()
        self.generation = generation
        self.folder = folder

    def run(self):
        ids = local_result_ids() if self.folder is None else local_result_ids(self.folder)
        self.finished.emit(self.generation, ids)


class ReconcileClean(QObject):
    """Verify and discard one server-confirmed chunk away from the GUI thread."""
    finished = Signal(int, int)

    def __init__(self, generation: int, rows):
        super().__init__()
        self.generation = generation
        self.rows = list(rows)

    def run(self):
        self.finished.emit(self.generation, reconcile_history(self.rows))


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
