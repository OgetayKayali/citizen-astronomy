"""Continuous private work, with optional limits and no retry of unconfirmed writes."""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import partial
import random
from time import monotonic
from uuid import UUID

from PySide6.QtCore import QDir, QLockFile, QObject, QThreadPool, QTimer, Signal

from photometry_app.core.research_cpu import available_cpus, claim_capacity
from photometry_app.core.research_diagnostics import diagnosis
from photometry_app.core.research_storage import StorageLimits
from photometry_app.ui.research_language import local_result, log_step, observations, stage_text
from photometry_app.ui.research_storage import discard_confirmed
from photometry_app.ui.research_job import (
    BUSY_ARCHIVE, EB_ENGINE, ENGINE, INSUFFICIENT_SOLAR, INVALID_IMAGE, LocalJob, MIXED_SOLAR, NEA_ENGINE,
    SOLAR_ENGINE, SUPPORTED_ENGINES, TESS_ENGINE,
    expand_manifest, protocol, resources_ready, solar_protocol,
)

CLEANUP_PENDING = "Cleanup pending. Check Worker → Advanced → Clear temporary files before starting again."
POLL_SECONDS = 30
RETRY_ARCHIVE_SECONDS = 60
SKIP_RETRY_SECONDS = 15
STALL_DOWNLOAD_SECONDS = 300
STALL_COMPUTE_SECONDS = 600
MAX_TRANSIENT_ARCHIVE_RETRIES = 3
CAUGHT_UP = "No new batches for this computer"


def _is_transient_archive_error(message: str) -> bool:
    return message.startswith((
        BUSY_ARCHIVE,
        "The connection to the archive failed.",
        "The archive request timed out.",
    ))


def _stall_limit(stage: str) -> int:
    low = (stage or "").lower()
    if any(k in low for k in ("download", "starting", "preparing", "reading tess cube metadata")):
        return STALL_DOWNLOAD_SECONDS
    return STALL_COMPUTE_SECONDS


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
        self.free_vram_mb = 0
        self.scheduling_enabled = False
        self._avoid = {}
        self._unit_id = self._archive = ""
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
        self.checking_for_work = self._has_prior_reports = False
        self.lease = self.pending = self.reason = self.batch = self.stage = ""
        self.completed = self.percent = self.limit = 0
        self.finish_after_batch = False
        self.activity = deque(maxlen=200)
        self.durations = defaultdict(lambda: deque(maxlen=8))
        self.batch_kind = ""
        self.paused_seconds = 0
        self._pause_start = None
        self._steps = set()
        self._pending_media = None
        self._submission_cleanup = None
        self._transient_failures = 0
        self._claim_retries = 0
        self._diagnostics_enabled = False
        self._failure = None
        self._retrying_release = False
        self._retry_delay = RETRY_ARCHIVE_SECONDS
        self._retry_stage = ""
        self._last_progress = 0.0
        self.batch_started = 0
        self.last_batch = ""
        self.deadline = self.started = self.due = self.next_claim = 0
        self.campaign = self.device = ""
        self.campaign_engine = ENGINE
        self.campaign_engines = ()

    def start(self, campaign, device, limit, cores, minutes, *, campaign_engine=None, has_prior_reports=False,
              campaign_engines=()):
        if self.active:
            return
        if not (0 <= limit <= 20 and 1 <= cores <= available_cpus() and 0 <= minutes <= 240):
            raise ValueError("Invalid worker limits")
        self.reset()
        self.campaign, self.device = str(UUID(campaign)), str(UUID(device))
        self.campaign_engine = campaign_engine or ENGINE
        self.campaign_engines = tuple(e for e in campaign_engines if e in SUPPORTED_ENGINES)
        self._has_prior_reports = has_prior_reports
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
        self._log("Session started")
        self._claim()

    def _log(self, text, media=None):
        if media is not None:
            self.activity.append((datetime.now().strftime("%H:%M:%S"), text, media))
        elif not self.activity or self.activity[-1][1] != text:
            self.activity.append((datetime.now().strftime("%H:%M:%S"), text))

    def _preview(self, payload):
        if not self.active or not isinstance(payload, dict):
            return
        self._last_progress = monotonic()
        kind = payload.get("kind")
        if kind == "field":
            title = payload.get("title") or observations(self.batch)
            self._log(f"Scanning {title}", media=payload)
            self.changed.emit()
        elif kind == "candidate":
            self._pending_media = payload

    def finish_current(self):
        """Toggle a graceful stop without changing the configured limits or interrupting a submission."""
        if not self.active or self.reason:
            return
        if self.waiting or (self.pending == "claim" and self.completed):
            self.stop("Session finished.")
            return
        self.finish_after_batch = not self.finish_after_batch
        self._log("Finishing after this batch" if self.finish_after_batch else "Restored session limits")
        self.changed.emit()

    @property
    def caught_up(self):
        return self.checking_for_work and (self.completed > 0 or self._has_prior_reports)

    @property
    def waiting(self):
        # A paused, expired assignment also has a next claim, but is not an empty queue.
        return self.active and bool(self.next_claim or self.checking_for_work)

    @property
    def state_label(self):
        if self.reason:
            return "Stopping"
        if self.checking_for_work:
            if self.held:
                return "Checks paused"
            return "Caught up" if self.caught_up else "Idle"
        if self.held:
            return "Paused"
        if self.pausing:
            return "Pausing"
        return "Waiting" if self.waiting else "Running"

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
        if self.campaign_engine == ENGINE and self.campaign_engines:
            body.update(engines=list(self.campaign_engines),
                        hardware=["CPU", "GPU"] if self.gpu_available else ["CPU"],
                        nea_version=int(NEA_ENGINE in self.campaign_engines))
        elif SOLAR_ENGINE and self.campaign_engine == SOLAR_ENGINE:
            body.update(
                engine=SOLAR_ENGINE,
                engines=list(SUPPORTED_ENGINES),
                hardware=["CPU", "GPU"] if self.gpu_available else ["CPU"],
                solar_version=1,
            )
        elif EB_ENGINE and self.campaign_engine == EB_ENGINE:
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
        if self.scheduling_enabled:
            self._avoid = {key: until for key, until in self._avoid.items() if until > monotonic()}
            try:
                body["capacity"] = claim_capacity(self._claim_folder or QDir.tempPath(), self._claim_storage,
                                                  self.free_vram_mb if self.gpu_available else 0, self._avoid)
            except OSError:
                self._end("Could not check available download space. Check the download folder.")
                return
        # Keep the idle controls stable while an automatic check is in flight.
        stage = self.stage if self.checking_for_work else "Requesting a batch"
        self._send("claim", stage, id=self.campaign, body=body)

    def _send(self, action, stage, **data):
        if action == "release" and self._diagnostics_enabled and self._failure:
            data["body"] = self._failure
        self._failure = None
        self.pending, self.stage = action, stage
        self.changed.emit()
        self.request.emit(action, data)

    def receive(self, action, data, error=""):
        if not self.active or self.pending != action:
            return
        self.pending = ""
        if error:
            err_code = data.get("error", "") if isinstance(data, dict) else ""
            if (action == "claim" and err_code in ("server_timeout", "service", "limited")
                    and not self.reason and not self.finish_after_batch
                    and self._claim_retries < MAX_TRANSIENT_ARCHIVE_RETRIES
                    and not self._expired()):
                self._claim_retries += 1
                delay = 30 * (2 ** (self._claim_retries - 1))
                short = {
                    "server_timeout": "Server took too long to assign a batch",
                    "limited": "Server rate limit reached",
                    "service": "Server temporarily unavailable",
                }[err_code]
                self._log(error)
                self._log(f"{short} · retrying in {delay}s ({self._claim_retries}/{MAX_TRANSIENT_ARCHIVE_RETRIES})")
                self.next_claim = monotonic() + delay
                self.stage = f"{short} · retrying in {delay}s"
                self.changed.emit()
                return
            cause = self.reason + "\n" if action == "release" and self.reason else ""
            self._end(cause + error)
            return
        if action == "release":
            if data.get("released") is not True:
                self._retrying_release = False
                prefix = self.reason + " " if self.reason else ""
                self._end(prefix + "Release unconfirmed. Refresh before retrying.")
            elif self._retrying_release and not self.reason and not self.finish_after_batch:
                self._retrying_release = False
                self.lease = ""
                self.batch = ""
                self.due = 0
                self.percent = 0
                self._last_progress = 0.0
                if not self._expired():
                    delay = self._retry_delay or RETRY_ARCHIVE_SECONDS
                    self.stage = self._retry_stage or f"Archive busy · retrying in {delay}s"
                    self.next_claim = monotonic() + delay
                    self.changed.emit()
            else:
                self._retrying_release = False
                prefix = (self.reason or "Session finished.") + " "
                self._end(prefix + "Unfinished batch returned.")
        elif action == "submit":
            if data.get("verdict") not in ("pending", "accepted", "rejected"):
                self._end("Submission unconfirmed. Check history before retrying.")
                return
            # "pending" confirms database receipt. Scientific review happens later.
            if data["verdict"] in ("pending", "accepted") and self._submission_cleanup:
                cleanup = self._submission_cleanup
                if "report_sha256" in data:
                    cleanup = partial(cleanup, receipt=data["report_sha256"])
                QThreadPool.globalInstance().start(cleanup)
            self._submission_cleanup = None
            self._transient_failures = 0
            self.completed += 1
            verdict = {"pending": "awaiting review", "accepted": "report accepted",
                       "rejected": "report rejected"}[data["verdict"]]
            self._log(f"Batch {self.completed} submitted · {verdict}")
            seconds = max(0, round(monotonic() - self.batch_started - self.paused_seconds))
            if seconds:
                self.durations[self.batch_kind].append(seconds)
            self.last_batch = f"{seconds // 60}m {seconds % 60:02d}s"
            self.percent = 100
            self.lease = ""
            self.due = 0
            if self.reason or self.finish_after_batch or (self.limit and self.completed >= self.limit) or monotonic() >= self.deadline:
                self._end(self.reason or "Run complete.")
            else:
                self._claim()
        elif action == "claim":
            self._claim_retries = 0
            self._diagnostics_enabled = data.get("diagnostics_version") == 1
            if data.get("available") is False:
                blocked = data.get("waiting_for", [])
                details = {"temporary": "temporary space", "ram": "available memory",
                           "vram": "GPU memory", "cooldown": "archive or batch cooldown"}
                reason = ", ".join(text for key, text in details.items() if key in blocked)
                guidance = f"No suitable batch right now · {reason}" if reason else ""
                follow = data.get("wait_for_followups") is True
                # The catalog's available count is campaign-wide. Claims are per member and PC.
                contributed = self.completed > 0 or self._has_prior_reports
                if not self.reason and not self.finish_after_batch and (follow or not self.limit):
                    if not self._expired():
                        self.checking_for_work = True
                        waiting = "Waiting for follow-up work" if follow else "Waiting for work"
                        self.stage = guidance or (CAUGHT_UP if contributed else waiting)
                        self._log(self.stage)
                        self.next_claim = monotonic() + POLL_SECONDS
                        self.changed.emit()
                    return
                self._end(self.reason or guidance or (CAUGHT_UP if contributed else "No batches available right now."))
                return
            self.checking_for_work = False
            try:
                version = data.get("science_version", 0)
                binary = bool(EB_ENGINE and self.campaign_engine == EB_ENGINE)
                solar = bool(SOLAR_ENGINE and self.campaign_engine == SOLAR_ENGINE)
                if (data["campaign_id"] != self.campaign or version not in (0, 1, 2, 3, 4, 6)
                        or (version == 4) != binary
                        or bool(EB_ENGINE and data.get("engine_version") == EB_ENGINE) != binary
                        or (version == 6) != solar
                        or bool(solar_protocol and data.get("engine_version") in solar_protocol.SOLAR_ENGINES) != solar):
                    raise ValueError()
                self.lease = str(UUID(data["id"]))
                self._manifest = data["manifest"]
                self._engine = data.get("engine_version")
                self._unit_id = data.get("unit_id", "")
                self._archive = data.get("archive", "")
                self._measure_usage = data.get("resource_version") == 1
                self.batch_started = monotonic()
                self.paused_seconds = 0
                self._pause_start = None
                self._steps.clear()
                self._pending_media = None
                self.due = monotonic() + seconds_left(data["expires_at"])
                self.batch = expand_manifest(data["manifest"], data.get("engine_version"))["id"]
                self.batch_kind = self.batch.split("_", 1)[0]
                estimate = data.get("estimate") or {}
                if estimate.get("seconds"):
                    self._log(f"Similar verified work took about {estimate['seconds']} seconds.")
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                self._failure = diagnosis({"error": "InvalidManifest"}, "", 0, 0)
                self.stop("The assignment was invalid. Refresh before retrying.")
                return
            if self.reason:
                self.stop(self.reason)
            elif not self._expired():
                self.job = LocalJob(self)
                self.job.progress.connect(self._progress)
                if hasattr(self.job, "preview"):
                    self.job.preview.connect(self._preview)
                self.job.done.connect(self._submit)
                self.job.failed.connect(self._job_failed)
                if self.policy and hasattr(self.job, "set_policy"):
                    self.job.set_policy(self.policy)
                self.stage = "Starting local analysis"
                self._last_progress = monotonic()
                self._log(f"Batch {self.completed + 1} · {observations(self.batch)}")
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
        elif self.due and now >= self.due and self.pausing and not self.limit and not self.finish_after_batch:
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
        if (self.active and not self.reason and self.job and not self.held
                and not self.pausing and not self.pending and self._last_progress):
            stalled = monotonic() - self._last_progress
            if stalled >= _stall_limit(self.stage):
                self._handle_stall(stalled)
                return
        self.changed.emit()

    def _progress(self, stage, percent, held):
        if held and not self.held:
            self._pause_start = monotonic()
            self._log("Paused")
        elif not held and self._pause_start is not None:
            self.paused_seconds += monotonic() - self._pause_start
            self._pause_start = None
            self._last_progress = monotonic()
            self._log("Resumed")
        elif not held:
            self._last_progress = monotonic()
        message = log_step(stage)
        if not held and message not in self._steps:
            self._steps.add(message)
            self._log(message)
        self.stage, self.percent, self.held = stage, percent, held
        self.changed.emit()

    def pause(self):
        if self.active and self.next_claim:
            self.held = self.pausing = not self.pausing
            self._log("Checks paused" if self.held else "Checking for work again")
            self.changed.emit()
        elif self.job and not self.reason:
            self.pausing = not self.pausing
            self.job.pause(self.pausing)
            self.changed.emit()

    def _submit(self, report):
        resources = getattr(self.job, "resources", None)
        if getattr(self.job, "cleanup_pending", False):
            # Submit the completed batch, but don't accumulate another download.
            self.reason = CLEANUP_PENDING
        self.job = None
        self.pausing = self.held = False
        if not self._expired():
            media = self._pending_media
            self._pending_media = None
            self._log(local_result(report, self.batch), media=media)
            self._log("Sending measurements for review")
            self.percent = 99
            body = {"report": report}
            if (getattr(self, "_measure_usage", False) and isinstance(resources, dict)
                    and set(resources) == {"ram", "scratch", "download", "vram"}
                    and all(type(n) is int and 0 <= n <= 1048576 and n % 16 == 0 for n in resources.values())):
                elapsed = round(monotonic() - self.batch_started - self.paused_seconds)
                if 1 <= elapsed <= 3600:
                    body["resources"] = dict(resources, seconds=elapsed)
            self._submission_cleanup = partial(discard_confirmed, self.lease, self._engine,
                                               sent_report=report, manifest=self._manifest)
            self._send("submit", "Submitting results", id=self.lease, body=body)

    def _handle_stall(self, stalled_seconds):
        self._failure = diagnosis({"error": "Stalled"}, self.stage, self.percent, monotonic()-self.batch_started)
        if self.scheduling_enabled and self._unit_id:
            self._avoid[self._unit_id] = monotonic() + 900
        mins = max(1, int(round(stalled_seconds / 60)))
        step = stage_text(self.stage)
        detail = f"Batch stalled for {mins} min at {self.percent}% ({step})."
        self._last_progress = 0.0
        cleanup_pending = False
        if self.job:
            self.job.stop()
            cleanup_pending = bool(getattr(self.job, "cleanup_pending", False))
            self.job = None
        if cleanup_pending:
            self.stop(detail + " " + CLEANUP_PENDING)
            return
        if (not self.finish_after_batch and self.lease
                and self._transient_failures < MAX_TRANSIENT_ARCHIVE_RETRIES
                and not self._expired()):
            self._transient_failures += 1
            self.pausing = self.held = self.checking_for_work = False
            self._log(
                f"Batch stalled for {mins} min ({step}) · skipping to a new batch "
                f"({self._transient_failures}/{MAX_TRANSIENT_ARCHIVE_RETRIES})"
            )
            self._retrying_release = True
            self._retry_delay = SKIP_RETRY_SECONDS
            self._retry_stage = f"Skipped stalled batch · requesting a new batch in {SKIP_RETRY_SECONDS}s"
            self._send("release", "Skipping stalled batch", id=self.lease)
            return
        self.stop(detail)

    def _job_failed(self, message):
        if not self.active:
            return
        self._last_progress = 0.0
        event = getattr(self.job, "failure_event", {})
        minimum = event.get("retry_after", 0)
        self._failure = diagnosis(event, self.stage, self.percent,
                                  monotonic()-self.batch_started-self.paused_seconds)
        cleanup_pending = bool(self.job and getattr(self.job, "cleanup_pending", False))
        bad_images = self._failure["code"] in ("dimensions", "insufficient", "invalid_image", "missing") or (
            message.startswith((MIXED_SOLAR, INSUFFICIENT_SOLAR, INVALID_IMAGE)))
        batch_error = bool(event.get("error")) and self._failure["code"] in ("analysis", "invalid_report")
        network = self._failure["code"] in ("busy", "timeout", "connection", "range") or (
            self.scheduling_enabled and self._archive and self._failure["http_status"] == 403)
        if self.scheduling_enabled:
            if self._unit_id:
                self._avoid[self._unit_id] = monotonic() + 900
            if network and self._archive:
                self._avoid[self._archive] = monotonic() + max(minimum, 120 * 2 ** self._transient_failures)
        if (not self.reason and not self.finish_after_batch and not cleanup_pending
                and self.lease and (bad_images or batch_error or network or _is_transient_archive_error(message))
                and self._transient_failures < MAX_TRANSIENT_ARCHIVE_RETRIES):
            self._transient_failures += 1
            if self.job:
                self.job.stop()
                cleanup_pending = getattr(self.job, "cleanup_pending", False)
                self.job = None
            if not cleanup_pending and not self._expired():
                self.pausing = self.held = self.checking_for_work = False
                self._log(message)
                reason = ("Unusable images" if bad_images
                          else "Batch analysis failed" if batch_error
                          else "Archive temporarily unreachable")
                self._retry_delay = SKIP_RETRY_SECONDS if (bad_images or batch_error) else RETRY_ARCHIVE_SECONDS
                if network and self.scheduling_enabled and self._archive:
                    # The next claim excludes this host. Other archives can still work.
                    self._retry_delay = SKIP_RETRY_SECONDS * 2 ** (self._transient_failures - 1) + random.randint(0, 5)
                elif network:
                    self._retry_delay = max(minimum, RETRY_ARCHIVE_SECONDS * 2 ** (self._transient_failures - 1))
                self._log(
                    f"{reason} · skipping to a new batch in "
                    f"{self._retry_delay}s ({self._transient_failures}/{MAX_TRANSIENT_ARCHIVE_RETRIES})"
                )
                self._retrying_release = True
                self._retry_stage = f"{reason} · trying a new batch in {self._retry_delay}s"
                self._send("release", "Returning unfinished batch", id=self.lease)
                return
            if cleanup_pending:
                message += " " + CLEANUP_PENDING
        self.stop(message)

    def stop(self, reason="Stopped."):
        if not self.active:
            return
        self._retrying_release = False
        self.reason = reason
        self.pausing = self.held = self.checking_for_work = False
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
        self._submission_cleanup = None
        self._unlock()
        self.active = False
        self.finish_after_batch = False
        self._retrying_release = False
        self._log(message)
        self.checking_for_work = False
        self.lease = self.pending = ""
        self.stage = message
        self.changed.emit()
        self.finished.emit(message)
