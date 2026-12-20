"""Run one isolated ZTF job and pace it through a private stdin/stdout channel."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile

from PySide6.QtCore import QDir, QObject, QProcess, QSaveFile, QIODevice, Signal

from photometry_app.core.research_storage import GB, StorageLimits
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


def _load_nea_protocol(ztf_mod, tess_mod=None):
    path = SCRIPT.with_name("nea_work.py")
    if getattr(sys, "frozen", False):
        from research_server import nea_work
        return nea_work
    if ztf_mod is None or not path.is_file():
        return None
    if tess_mod is None:
        tess_mod = _load_tess_protocol()
    prev_ztf = sys.modules.get("ztf_work")
    prev_tess = sys.modules.get("tess_work")
    sys.modules["ztf_work"] = ztf_mod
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


protocol = _load_protocol()
tess_protocol = _load_tess_protocol()
nea_protocol = _load_nea_protocol(protocol, tess_protocol)
ENGINE = protocol.ENGINE if protocol else None
NEA_ENGINE = nea_protocol.NEA_ENGINE if nea_protocol else None
TESS_ENGINE = tess_protocol.TESS_ENGINE if tess_protocol else None
SUPPORTED_ENGINES = tuple(e for e in (ENGINE, NEA_ENGINE, TESS_ENGINE) if e)
WORKER_UNAVAILABLE = "Research worker unavailable. Repair or reinstall CAst to restore it."


def expand_manifest(manifest, engine=None):
    if nea_protocol is not None:
        return nea_protocol.expand_any(manifest, engine)
    return protocol.expand(manifest)


def validate_manifest_report(report, frames, *, engine=None, science=False, recovery=False):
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
            return "Download folder unavailable. Reconnect the drive or choose another folder in Advanced."
        if shutil.disk_usage(path).free <= reserve * GB:
            return f"Keep more than {reserve} GB free on the download drive or choose another folder in Advanced."
        # A mounted drive can be read-only even when the directory exists.
        with tempfile.TemporaryFile(dir=path, prefix="cast-check-"):
            pass
    except (OSError, ValueError):
        return "CAst cannot write to the download folder. Choose another folder in Advanced."
    return ""


def resources_ready(folder: str = "", reserve: int = 2) -> str:
    if not ENGINE or (not getattr(sys, "frozen", False) and not SCRIPT.is_file()):
        return WORKER_UNAVAILABLE
    return download_folder_error(folder, reserve)


class LocalJob(QObject):
    progress = Signal(str, int, bool)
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
        self._report = None
        self._policy = None
        self._stage = ("Starting worker", 0)
        self._error_text = "Analysis stopped. Check disk space, archive access and the CAst environment."

    def set_policy(self, policy):
        if self._closed or policy == self._policy:
            return
        if self._scratch is not None:
            target = QSaveFile(str(self._scratch.folder / "policy.json"))
            payload = json.dumps(policy).encode("ascii")
            if (not target.open(QIODevice.OpenModeFlag.WriteOnly) or
                    target.write(payload) != len(payload) or not target.commit()):
                self._finish("Could not update worker settings.")
                return
        self._policy = policy

    def start(self, lease, cores, download_folder="", limits=StorageLimits()):
        self._engine = lease.get("engine_version")
        expanded = expand_manifest(lease["manifest"], self._engine)
        self._frames = len(expanded.get("frames", expanded.get("stars", [])))
        self._science = lease.get("science_version", 0)
        self._recovery = "station" in lease["manifest"]
        # Only this unique subdirectory belongs to CAst. Never clean the selected folder itself.
        try:
            self._scratch = Scratch(download_folder or QDir.tempPath())
        except (OSError, ValueError, RuntimeError):
            self._finish("Cannot create a folder for this batch. Check the download folder in Advanced.")
            return
        # Never pass session data or use program names supplied by the network.
        lease_payload = {"id": lease["id"], "manifest": lease["manifest"], "science_version": self._science}
        if self._engine:
            lease_payload["engine_version"] = self._engine
        data = dict(cores=cores, scratch=self._scratch.path(),
                    child_lock=str(self._scratch.record.with_suffix(".child.lock")),
                    storage=asdict(limits), lease=lease_payload)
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
                    self._report = validate_manifest_report(
                        event["report"], self._frames, engine=self._engine,
                        science=self._science in (1, 2, 3), recovery=self._recovery,
                    )
                elif "error" in event:
                    self._error_text = {
                        "MemoryError": "Insufficient memory for this batch.",
                        "GpuUnavailable": "NVIDIA CUDA GPU unavailable or out of VRAM for this NEA batch.",
                        "TemporaryLimitReached": "Batch download limit reached. Increase temporary space in Advanced.",
                        "FreeSpaceLow": "Free space is low. Check the download and results drives in Advanced.",
                        "ResultsLimitReached": "Saved results limit reached. Review your results or raise the limit in Advanced.",
                    }.get(event["error"], self._error_text)
                else:
                    stage, percent = event["stage"], event["percent"]
                    if not isinstance(stage, str) or type(percent) is not int or not 0 <= percent < 100:
                        raise ValueError()
                    self._stage = stage, percent
                    self._advance()
        except (KeyError, TypeError, ValueError):
            self._finish("The worker returned an invalid message.")

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finish("Unable to start the local CAst analysis process.")

    def _finished(self, code, status):
        if not self._closed:
            self._read()
            success = code == 0 and status == QProcess.ExitStatus.NormalExit and self._report is not None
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
            self._scratch.remove()
        self.deleteLater()
