"""Run one isolated ZTF job and pace it through a private stdin/stdout channel."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile

from PySide6.QtCore import QDir, QFileDevice, QObject, QProcess, QSaveFile, QIODevice, Signal

from photometry_app.core.research_storage import GB, RESULTS, StorageLimits, is_disk_full
from photometry_app.ui.research_language import stage_text
from photometry_app.ui.research_storage import Scratch

SCRIPT = Path(__file__).resolve().parents[2] / "research_server" / "panel_job.py"


def _load_protocol():
    # The editable Windows entry point exposes photometry_app only. Load the
    # protocol beside the actual worker, independent of the launch directory.
    path = SCRIPT.with_name("ztf_work.py")
    if getattr(sys, "frozen", False):
        from research_server import ztf_work
        return ztf_work
    if not SCRIPT.is_file() or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_cast_ztf_work", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_tess_protocol():
    path = SCRIPT.with_name("tess_work.py")
    if getattr(sys, "frozen", False):
        from research_server import tess_work
        return tess_work
    if not SCRIPT.is_file() or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_cast_tess_work", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_oc_protocol():
    path = SCRIPT.with_name("oc_work.py")
    if getattr(sys, "frozen", False):
        from research_server import oc_work
        return oc_work
    if not SCRIPT.is_file() or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_cast_oc_work", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_solar_protocol():
    path = SCRIPT.with_name("solar_work.py")
    if getattr(sys, "frozen", False):
        from research_server import solar_work
        return solar_work
    if not SCRIPT.is_file() or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_cast_solar_work", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_nea_protocol(ztf_mod, tess_mod=None):
    path = SCRIPT.with_name("nea_work.py")
    if getattr(sys, "frozen", False):
        from research_server import nea_work
        return nea_work
    if ztf_mod is None or not path.is_file():
        return None
    if tess_mod is None:
        tess_mod = _load_tess_protocol()
    # The shared codec imports its siblings by bare name outside a package.
    oc_mod = _load_oc_protocol()
    solar_mod = _load_solar_protocol()
    prev_ztf = sys.modules.get("ztf_work")
    prev_tess = sys.modules.get("tess_work")
    prev_oc = sys.modules.get("oc_work")
    prev_solar = sys.modules.get("solar_work")
    sys.modules["ztf_work"] = ztf_mod
    if oc_mod is not None:
        sys.modules["oc_work"] = oc_mod
    if solar_mod is not None:
        sys.modules["solar_work"] = solar_mod
    if tess_mod is not None:
        sys.modules["tess_work"] = tess_mod
    try:
        spec = importlib.util.spec_from_file_location("_cast_nea_work", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if prev_ztf is None:
            sys.modules.pop("ztf_work", None)
        else:
            sys.modules["ztf_work"] = prev_ztf
        if prev_tess is None:
            sys.modules.pop("tess_work", None)
        else:
            sys.modules["tess_work"] = prev_tess
        if prev_oc is None:
            sys.modules.pop("oc_work", None)
        else:
            sys.modules["oc_work"] = prev_oc
        if prev_solar is None:
            sys.modules.pop("solar_work", None)
        else:
            sys.modules["solar_work"] = prev_solar


protocol = _load_protocol()
tess_protocol = _load_tess_protocol()
solar_protocol = _load_solar_protocol()
nea_protocol = _load_nea_protocol(protocol, tess_protocol)
ENGINE = protocol.ENGINE if protocol else None
NEA_ENGINE = nea_protocol.NEA_ENGINE if nea_protocol else None
TESS_ENGINE = tess_protocol.TESS_ENGINE if tess_protocol else None
EB_ENGINE = tess_protocol.EB_ENGINE if tess_protocol else None
SOLAR_ENGINE = solar_protocol.SOLAR_ENGINE if solar_protocol else None
SUPPORTED_ENGINES = tuple(e for e in (ENGINE, NEA_ENGINE, TESS_ENGINE, EB_ENGINE, SOLAR_ENGINE) if e)
WORKER_UNAVAILABLE = "Research worker unavailable. Repair or reinstall CAst to restore it."
LOW_SPACE = "Free space is low. Check the download and results drives in Worker → Advanced before restarting."
MIXED_SOLAR = "This batch contains solar images of different dimensions and needs to be regrouped."
INSUFFICIENT_SOLAR = "Too few usable solar pixels or frames for a reliable search."
BUSY_ARCHIVE = "The image archive is temporarily unavailable."
INVALID_IMAGE = "The archive returned an unreadable or incomplete FITS image."


def worker_error(event, stage, batch):
    """Keep the failed checkpoint visible after the unfinished lease is returned."""
    code = event["error"]
    label, percent = stage
    message = {
        "MemoryError": "Insufficient memory for this batch.",
        "GpuUnavailable": "NVIDIA CUDA GPU unavailable or out of VRAM for this NEA batch.",
        "TemporaryLimitReached": "Temporary space limit reached. Check storage limits in Advanced.",
        "FreeSpaceLow": LOW_SPACE,
        "ResultsLimitReached": "Saved results limit reached. Review your results or raise the limit in Advanced.",
        "PendingCleanup": "A previous batch still needs cleanup. Use Clear temporary files in Advanced.",
        "PermissionError": "Access denied. Check permissions for the download and results folders.",
        "ArchiveRangeError": "The archive returned an incomplete or incorrect TESS image range.",
        "InsufficientTessData": "Too few usable TESS measurements for this search.",
        "MixedSolarDimensions": MIXED_SOLAR,
        "InsufficientSolarData": INSUFFICIENT_SOLAR,
        "InvalidArchiveImage": INVALID_IMAGE,
        "SSLError": "The secure connection to the archive failed. Check the network and system clock.",
        "WorkerExit": "The local worker exited unexpectedly.",
    }.get(code)
    if code == "ArchiveResponseError":
        status = event["http_status"]
        message = ("The archive ignored the TESS byte range. CAst stopped to avoid downloading the full cube."
                   if status == 200 else f"The TESS archive returned HTTP {status}.")
    elif code == "ImageArchiveError":
        status = event["http_status"]
        message = (f"{BUSY_ARCHIVE} HTTP {status}." if status in (408, 429) or 500 <= status < 600
                   else f"The image archive returned HTTP {status}.")
    elif code in ("ImportError", "ModuleNotFoundError"):
        module = f" ({event['module']})" if event.get("module") else ""
        message = f"CAst could not load a worker component{module}. Check the installation."
    elif code in ("Timeout", "ReadTimeout", "ConnectTimeout", "ReadTimeoutError", "ConnectTimeoutError"):
        message = "The archive request timed out. Check the connection and try again."
    elif code in ("ConnectionError", "ProxyError", "ProtocolError", "ChunkedEncodingError"):
        message = "The connection to the archive failed. Check network access and try again."
    elif code == "ValueError" and batch.startswith(("tess_", "tessfup_")):
        if percent == 6:
            message = "CAst could not read the TESS image metadata."
        elif label == "Preparing TESS report":
            message = "CAst saved the measurements, but could not prepare a valid TESS report."
        elif percent >= 96:
            message = "The TESS measurements could not be saved or validated for submission."
    details = [batch, f"{percent}% {stage_text(label)}", code]
    if event.get("location"):
        details.append(event["location"])
    return (message or "Local analysis stopped.") + "\n" + " · ".join(details)


def expand_manifest(manifest, engine=None):
    if nea_protocol is not None:
        return nea_protocol.expand_any(manifest, engine)
    return protocol.expand(manifest)


def validate_manifest_report(report, frames, *, engine=None, science=False, recovery=False,
                             unit=None, assignment=None):
    if isinstance(report, dict) and "replay" in report and nea_protocol is not None:
        return nea_protocol.validate_any_report(report, frames, engine=engine, science=science,
                                                unit=unit, assignment=assignment)
    if solar_protocol is not None and engine in solar_protocol.SOLAR_ENGINES:
        return solar_protocol.validate_solar_report(
            report, frames, unit=unit, assignment=assignment,
            followup=(engine == solar_protocol.SOLAR_FOLLOWUP),
        )
    if EB_ENGINE and engine == EB_ENGINE:
        return tess_protocol.validate_eb_report(report, unit, assignment)
    if tess_protocol is not None and engine in (tess_protocol.TESS_ENGINE, tess_protocol.TESS_FOLLOWUP):
        return tess_protocol.validate_tess_report(report, frames, followup=(engine == tess_protocol.TESS_FOLLOWUP))
    if nea_protocol is not None and engine in (nea_protocol.NEA_ENGINE, nea_protocol.NEA_FOLLOWUP):
        return nea_protocol.validate_nea_report(report, frames, followup=(engine == nea_protocol.NEA_FOLLOWUP))
    return protocol.validate_report(report, frames, science=science, recovery=recovery)


def download_folder_error(folder: str, reserve: int = 2) -> str:
    """Check the actual download volume before requesting any work."""
    path = Path(folder or QDir.tempPath())
    try:
        if not path.is_absolute() or not path.is_dir():
            return "Download folder unavailable. Reconnect the drive or choose another folder in Worker."
        if shutil.disk_usage(path).free <= reserve * GB:
            return f"Keep more than {reserve} GB free on the download drive or choose another folder in Worker."
        # A mounted drive can be read-only even when the directory exists.
        with tempfile.TemporaryFile(dir=path, prefix="cast-check-"):
            pass
    except (OSError, ValueError) as exc:
        if is_disk_full(exc):
            return LOW_SPACE
        return "CAst cannot write to the download folder. Choose another folder in Worker."
    return ""


def resources_ready(folder: str = "", reserve: int = 2) -> str:
    if not ENGINE or (not getattr(sys, "frozen", False) and not SCRIPT.is_file()):
        return WORKER_UNAVAILABLE
    return download_folder_error(folder, reserve)


class LocalJob(QObject):
    progress = Signal(str, int, bool)
    preview = Signal(dict)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.proc = QProcess(self)
        self.proc.setStandardErrorFile(QProcess.nullDevice())
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.proc.errorOccurred.connect(self._error)
        self._scratch = None
        self._held = False
        self._pause = False
        self._closed = False
        self.cleanup_pending = False
        self._report = None
        self._policy = None
        self._stage = ("Starting worker", 0)
        self._error_text = ""
        self.failure_event = {}
        self.resources = None

    def set_policy(self, policy):
        if self._closed or policy == self._policy:
            return
        if self._scratch is not None:
            target = QSaveFile(str(self._scratch.folder / "policy.json"))
            payload = json.dumps(policy).encode("ascii")
            if (not target.open(QIODevice.OpenModeFlag.WriteOnly) or
                    target.write(payload) != len(payload) or not target.commit()):
                full = target.error() == QFileDevice.FileError.ResourceError
                # Discard an incomplete QSaveFile before scanning the folder.
                # Its random temporary filename would otherwise block cleanup.
                if target.isOpen():
                    target.cancelWriting()
                    target.commit()
                self._finish(LOW_SPACE if full else "Could not update worker settings.")
                return
        self._policy = policy

    def start(self, lease, cores, download_folder="", limits=StorageLimits()):
        self._unit, self._assignment = lease["manifest"], lease["id"]
        self._engine = lease.get("engine_version")
        expanded = expand_manifest(lease["manifest"], self._engine)
        self._batch = expanded["id"]
        self._frames = len(expanded.get("frames", expanded.get("stars", [])))
        self._science = lease.get("science_version", 0)
        self._recovery = "station" in lease["manifest"]
        # Only this unique subdirectory belongs to CAst. Never clean the selected folder itself.
        try:
            self._scratch = Scratch(download_folder or QDir.tempPath(), lease["id"])
        except (OSError, ValueError, RuntimeError) as exc:
            self._finish(LOW_SPACE if is_disk_full(exc) else
                         "Cannot create a folder for this batch. Check the download folder in Worker.")
            return
        # Never pass session data or use program names supplied by the network.
        lease_payload = {"id": lease["id"], "manifest": lease["manifest"], "science_version": self._science}
        if self._engine:
            lease_payload["engine_version"] = self._engine
        if lease.get("asteroid_replay_version") == 1:
            lease_payload["asteroid_replay_version"] = 1
        data = dict(cores=cores, scratch=self._scratch.path(),
                    child_lock=str(self._scratch.record.with_suffix(".child.lock")),
                    storage=asdict(limits), lease=lease_payload)
        if lease.get("resource_version") == 1:
            data["resource_version"] = 1
        if self._policy:
            data["policy"] = self._policy
        args = ["--research-worker"] if getattr(sys, "frozen", False) else ["-I", "-B", "-u", str(SCRIPT)]
        self.proc.start(sys.executable, args)
        if not self._closed:
            self.proc.write(json.dumps(data, allow_nan=False).encode("ascii") + b"\n")

    def pause(self, requested):
        self._pause = requested
        if self._held and not requested:
            self._advance()

    def _advance(self):
        self._held = self._pause
        self.progress.emit(*self._stage, self._held)
        if not self._held and not self._closed:
            self.proc.write(b"go\n")

    def _read(self):
        if self._closed:
            return
        try:
            if self.proc.bytesAvailable() > 1048576:
                raise ValueError()
            while self.proc.canReadLine():
                event = json.loads(bytes(self.proc.readLine()))
                if "report" in event:
                    self.resources = event.get("resources")
                    self._report = validate_manifest_report(
                        event["report"], self._frames, engine=self._engine,
                        science=self._science in (1, 2, 3, 4, 6), recovery=self._recovery,
                        unit=self._unit, assignment=self._assignment,
                    )
                elif "preview" in event:
                    clean = self._validate_preview(event["preview"])
                    if clean is not None:
                        self.preview.emit(clean)
                elif "error" in event:
                    self.failure_event = event
                    self._error_text = worker_error(event, self._stage, self._batch)
                else:
                    stage, percent = event["stage"], event["percent"]
                    if not isinstance(stage, str) or type(percent) is not int or not 0 <= percent < 100:
                        raise ValueError()
                    self._stage = stage, percent
                    self._advance()
        except (KeyError, TypeError, ValueError):
            self.failure_event = {"error": "InvalidReport"}
            self._finish("The worker returned an invalid message.")

    def _validate_preview(self, raw):
        """Accept only local PNG preview files inside this assignment's private preview directory."""
        if not isinstance(raw, dict):
            return None
        kind = raw.get("kind")
        if kind not in ("field", "candidate"):
            return None
        root = RESULTS.resolve() / str(self._assignment) / "preview"

        def _safe_png(val):
            if not isinstance(val, str) or not val:
                return None
            try:
                p = Path(val).resolve()
            except OSError:
                return None
            if p.suffix.lower() != ".png" or not p.is_file() or not p.is_relative_to(root):
                return None
            return str(p)

        main_path = _safe_png(raw.get("path"))
        if not main_path:
            return None
        frames = [fp for fp in (_safe_png(x) for x in (raw.get("frames") or [])[:24]) if fp]
        labels = [str(x)[:120] for x in (raw.get("frame_labels") or [])[:len(frames)]]
        # The activity log outlives a submitted batch. Keep compressed images
        # in its bounded session history so blink playback survives cleanup.
        images = {}
        remaining = 2_000_000
        for path in (main_path, *frames):
            try:
                with Path(path).open("rb") as stream:
                    png = stream.read(remaining + 1)
            except OSError:
                continue
            if len(png) > remaining:
                break
            images[path] = png
            remaining -= len(png)
        return {
            "kind": kind,
            "images": images,
            "path": main_path,
            "title": str(raw.get("title") or "")[:120],
            "caption": str(raw.get("caption") or "")[:200],
            "batch": str(raw.get("batch") or self._batch)[:80],
            "frames": frames,
            "frame_labels": labels,
        }

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finish("Unable to start the local CAst analysis process.")

    def _finished(self, code, status):
        if not self._closed:
            self._read()
            success = code == 0 and status == QProcess.ExitStatus.NormalExit and self._report is not None
            if not success and not self._error_text:
                self.failure_event = {"error": "WorkerExit"}
                self._error_text = worker_error({"error": "WorkerExit", "location": f"exit {code}"},
                                                self._stage, self._batch)
            self._finish("" if success else self._error_text)

    def _finish(self, error):
        if self._closed:
            return
        self.stop()
        if error:
            self.failed.emit(error)
        else:
            self.done.emit(self._report)

    def stop(self):
        if self._closed:
            return
        self._closed = True
        if self.proc.state() != QProcess.ProcessState.NotRunning:
            self.proc.kill()
            self.proc.waitForFinished(2000)
        if self._scratch is not None:
            if self.proc.state() == QProcess.ProcessState.NotRunning:
                self.cleanup_pending = not self._scratch.remove()
            else:
                # Leave the receipt for startup if the child is still exiting.
                self.cleanup_pending = True
                self._scratch.owner.unlock()
        self.deleteLater()
