"""Continuous private work, with optional limits and no retry of unconfirmed writes."""
from __future__ import annotations

from datetime import datetime, timezone
from time import monotonic
from uuid import UUID

from PySide6.QtCore import QDir, QLockFile, QObject, QTimer, Signal

from photometry_app.core.research_cpu import available_cpus
from photometry_app.core.research_storage import StorageLimits
from photometry_app.ui.research_job import (
    EB_ENGINE, ENGINE, LocalJob, NEA_ENGINE, SUPPORTED_ENGINES, TESS_ENGINE, expand_manifest, protocol, resources_ready,
)

CLEANUP_PENDING = "Cleanup pending. Check Worker → Advanced → Clear temporary files before starting again."


def seconds_left(iso):
    return (datetime.fromisoformat(iso.replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds()


class WorkerRun(QObject):
    request = Signal(str, dict)
    changed = Signal()
    finished = Signal(str)
    operations = ("claim", "submit", "release")

    def __init__(self, parent):
        super().__init__(parent)
        self.timer = QTimer(self, interval=1000)
        self.timer.timeout.connect(self.tick)
        self.job = None
        self.policy = None
        self.download_folder = ""
        self.storage = StorageLimits()
        self.gpu_available = False
        self._claim_folder = ""
        self._lock = None
        self.reset()

    def _unlock(self):
        if self._lock is not None:
            self._lock.unlock()
            self._lock = None

    def reset(self):
        self.timer.stop()
        if self.job:
            self.job.stop()
            self.job = None
        self._unlock()
        self.active = self.pausing = self.held = False
        self.lease = self.pending = self.reason = self.batch = self.stage = ""
        self.completed = self.percent = self.limit = 0
        self.batch_started = 0
        self.last_batch = ""
        self.deadline = self.started = self.due = self.next_claim = 0
        self.campaign = self.device = ""
        self.campaign_engine = ENGINE

    def start(self, campaign, device, limit, cores, minutes, *, campaign_engine=None):
        if self.active:
            return
        if not (0 <= limit <= 20 and 1 <= cores <= available_cpus() and 0 <= minutes <= 240):
            raise ValueError("Invalid worker limits")
        self.reset()
        self.campaign, self.device = str(UUID(campaign)), str(UUID(device))
        self.campaign_engine = campaign_engine or ENGINE
        self.limit, self.cores = limit, cores
        self.started = monotonic()
        self.deadline = self.started + minutes * 60 if minutes else float("inf")
        self.active = True
        # Reclaiming on the same device returns the same evidence directory.
        lock = QLockFile(QDir.temp().filePath(f"cast-worker-{self.device}.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            self._end("Cannot reserve this device. Check for another running CAst worker.")
            return
        self._lock = lock
        self.timer.start()
        self._claim()

    def _claim(self):
        self.next_claim = 0
        # A folder change during a claim or download takes effect on the next claim.
        self._claim_folder = self.download_folder
        self._claim_storage = self.storage
        error = resources_ready(self._claim_folder, self._claim_storage.reserve)
        if error:
            self._end(error)
            return
        self.percent = 0
        self.batch = ""
        body = {"device": self.device, "engine": ENGINE, "science_version": 1, "recovery_version": 1}
        if EB_ENGINE and self.campaign_engine == EB_ENGINE:
            body.update(engine=EB_ENGINE, engines=[EB_ENGINE], hardware=["CPU"], eb_version=1)
        elif NEA_ENGINE and self.campaign_engine == NEA_ENGINE:
            body.update(
                engine=NEA_ENGINE,
                engines=list(SUPPORTED_ENGINES),
                hardware=["CPU", "GPU"] if self.gpu_available else ["CPU"],
                nea_version=1,
            )
        elif TESS_ENGINE and self.campaign_engine == TESS_ENGINE:
            body.update(
                engine=TESS_ENGINE,
                engines=list(SUPPORTED_ENGINES),
                hardware=["CPU", "GPU"] if self.gpu_available else ["CPU"],
                tess_version=1,
            )
        self._send("claim", "Requesting a batch", id=self.campaign, body=body)

    def _send(self, action, stage, **data):
        self.pending, self.stage = action, stage
        self.changed.emit()
        self.request.emit(action, data)

    def receive(self, action, data, error=""):
        if not self.active or self.pending != action:
            return
        self.pending = ""
        if error:
            cause = self.reason + "\n" if action == "release" and self.reason else ""
            self._end(cause + error + " Check the worker and history before retrying.")
            return
        if action == "release":
            if data.get("released") is not True:
                self._end(self.reason + " Release unconfirmed. Refresh before retrying.")
            else:
                self._end(self.reason + " Unfinished batch returned.")
        elif action == "submit":
            if data.get("verdict") not in ("pending", "accepted", "rejected"):
                self._end("Submission unconfirmed. Check history before retrying.")
                return
            self.completed += 1
            seconds = max(0, round(monotonic() - self.batch_started))
            self.last_batch = f"{seconds // 60}m {seconds % 60:02d}s"
            self.percent = 100
            self.lease = ""
            self.due = 0
            if self.reason or (self.limit and self.completed >= self.limit) or monotonic() >= self.deadline:
                self._end(self.reason or "Run complete.")
            else:
                self._claim()
        elif action == "claim":
            if data.get("available") is False:
                follow = data.get("wait_for_followups") is True
                if not self.reason and (follow or not self.limit):
                    if not self._expired():
                        self.stage = ("Waiting for follow-up work" if follow else "Waiting for work") + " · checking every 30 seconds"
                        self.next_claim = monotonic() + 30
                        self.changed.emit()
                    return
                self._end(self.reason or "No batches available right now.")
                return
            try:
                version = data.get("science_version", 0)
                binary = bool(EB_ENGINE and self.campaign_engine == EB_ENGINE)
                if (data["campaign_id"] != self.campaign or version not in (0, 1, 2, 3, 4)
                        or (version == 4) != binary
                        or bool(EB_ENGINE and data.get("engine_version") == EB_ENGINE) != binary):
                    raise ValueError()
                self.lease = str(UUID(data["id"]))
                self.batch_started = monotonic()
                self.due = monotonic() + seconds_left(data["expires_at"])
                self.batch = expand_manifest(data["manifest"], data.get("engine_version"))["id"]
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                self.stop("The assignment was invalid. Refresh before retrying.")
                return
            if self.reason:
                self.stop(self.reason)
            elif not self._expired():
                self.job = LocalJob(self)
                self.job.progress.connect(self._progress)
                self.job.done.connect(self._submit)
                self.job.failed.connect(self.stop)
                if self.policy and hasattr(self.job, "set_policy"):
                    self.job.set_policy(self.policy)
                self.stage = "Starting local analysis"
                self.changed.emit()
                self.job.start(data, self.cores, self._claim_folder, self._claim_storage)

    def set_policy(self, policy):
        if self.policy == policy:
            return
        self.policy = policy
        self.cores = policy[0]
        if self.job and hasattr(self.job, "set_policy"):
            self.job.set_policy(policy)

    def _expired(self):
        now = monotonic()
        if now >= self.deadline:
            self.stop("Run time limit reached.")
        elif self.due and now >= self.due and self.pausing and not self.limit:
            # A paused member must not hold an assignment indefinitely. Let
            # the server expire it and wait for an explicit resume.
            if self.job:
                self.job.stop()
                if getattr(self.job, "cleanup_pending", False):
                    self.job = None
                    self._end(CLEANUP_PENDING)
                    return True
                self.job = None
            self.lease = self.batch = ""
            self.due = self.percent = 0
            self.held = True
            self.next_claim = now
            self.stage = "Assignment expired · resume to request another"
            self.changed.emit()
        elif self.due and now >= self.due:
            self.lease = ""
            self.stop("The assignment expired.")
        else:
            return False
        return True

    def tick(self):
        if self.active and not self.reason and self._expired():
            return
        if self.active and self.next_claim and not self.pausing and monotonic() >= self.next_claim:
            self._claim()
            return
        self.changed.emit()

    def _progress(self, stage, percent, held):
        self.stage, self.percent, self.held = stage, percent, held
        self.changed.emit()

    def pause(self):
        if self.active and self.next_claim:
            self.held = self.pausing = not self.pausing
            self.changed.emit()
        elif self.job and not self.reason:
            self.pausing = not self.pausing
            self.job.pause(self.pausing)
            self.changed.emit()

    def _submit(self, report):
        if getattr(self.job, "cleanup_pending", False):
            # Submit the completed batch, but don't accumulate another download.
            self.reason = CLEANUP_PENDING
        self.job = None
        self.pausing = self.held = False
        if not self._expired():
            self.percent = 99
            self._send("submit", "Submitting results", id=self.lease, body={"report": report})

    def stop(self, reason="Stopped."):
        if not self.active:
            return
        self.reason = reason
        self.pausing = self.held = False
        if self.job:
            self.job.stop()
            if getattr(self.job, "cleanup_pending", False):
                self.reason += " " + CLEANUP_PENDING
            self.job = None
        if self.pending:
            # A claim in flight must be returned. A submitted summary cannot be recalled.
            self.stage = "Stopping after the server responds"
            self.changed.emit()
        elif self.lease:
            self._send("release", "Returning unfinished batch", id=self.lease)
        else:
            self._end(self.reason)

    def _end(self, message):
        self.timer.stop()
        self._unlock()
        self.active = False
        self.lease = self.pending = ""
        self.stage = message
        self.changed.emit()
        self.finished.emit(message)
