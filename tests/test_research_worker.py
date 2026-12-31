"""Private desktop lifecycle tests. Never open SSH or contact an archive."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QDir, QObject, QSettings, Signal
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QPushButton

from photometry_app.ui import research_job
from photometry_app.core.research_cpu import preset_limits
from photometry_app.ui.launcher_navigation import ResearchActivity
from photometry_app.ui.research_controls import LoadControls
from photometry_app.ui.research_language import observations, report_summary
from photometry_app.ui.research_panel import ResearchNetworkPanel
from tests.test_research_panel import ConnectionStub, campaign

REPORT = dict(tracks=5, unmatched=0, coverage=4, sample=[], shuffled=1)


def assignment(cid):
    unit = dict(id="ztf_20190209_000570_zr_c07_q3", ra=143., dec=17.,
                frames=[[f"20190209{100000*i}", 2458523.5+i/10, 30, 2] for i in range(1, 5)])
    return dict(id=str(uuid4()), campaign_id=cid, manifest=unit,
                expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())


class JobStub(QObject):
    progress = Signal(str, int, bool)
    done = Signal(dict)
    failed = Signal(str)
    stopped = False

    def start(self, lease, cores, download_folder="", limits=None):
        self.limits = limits
        self.download_folder = download_folder
        self.lease, self.cores = lease, cores

    def pause(self, value):
        self.progress.emit("Screening", 93, value)

    def stop(self):
        self.stopped = True


class TestWorkerStartup(unittest.TestCase):
    def test_tess_failure_includes_checkpoint_and_reason_without_raw_error(self):
        from research_server.panel_job import failure_event
        from research_server.tess_fits import ArchiveResponseError

        key = "tess_s0055_c4_d1_x0500_y0500"
        for exc, expected in (
            (ArchiveResponseError(403), "HTTP 403"),
            (ArchiveResponseError(200), "full cube"),
            (ModuleNotFoundError("private path", name="batman"), "batman"),
            (PermissionError("private path"), "permissions"),
            (ValueError("private path"), "metadata"),
        ):
            event = failure_event(exc)
            self.assertNotIn("private path", str(event))
            message = research_job.worker_error(event, ("Reading TESS cube metadata", 6), key)
            self.assertIn(expected, message)
            self.assertIn(key, message)
            self.assertIn("6%", message)
            self.assertNotIn("disk space", message)

        report_error = research_job.worker_error(
            failure_event(ValueError("private path")), ("Preparing TESS report", 97), key)
        self.assertIn("saved the measurements", report_error)
        self.assertIn("97% Preparing TESS report", report_error)
        self.assertNotIn("private path", report_error)

    def test_presets_scale_with_available_processors(self):
        for count, caps in [(1,(1,1,1)), (2,(1,1,2)), (4,(1,2,4)), (8,(1,4,8)),
                            (16,(2,8,16)), (32,(4,16,32)), (64,(8,32,64))]:
            self.assertEqual(preset_limits(count), caps)

    @unittest.skipUnless(os.name=="nt", "Windows live affinity")
    def test_live_affinity_can_grow_and_shrink_within_original_mask(self):
        source = """
import sys
sys.path[:0] = sys.argv[1:]
import panel_job
from photometry_app.core.research_cpu import available_cpus, frame_workers, preset_limits
total = available_cpus()
mask = panel_job.limit_cpu(1)
assert available_cpus() == 1
for n in (*preset_limits(total), 1):
    panel_job.apply_policy((n, 0, 0), mask)
    assert available_cpus() == n
    assert 1 <= frame_workers() <= n
try:
    panel_job.limit_cpu(mask.bit_count() + 1, mask)
except ValueError:
    pass
else:
    raise AssertionError("Exceeded initial process affinity")
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", source, str(research_job.SCRIPT.parent),
                        str(research_job.SCRIPT.parents[1])], check=True, timeout=15)

    def test_entry_point_without_project_root(self):
        # Expose only the desktop package, as the editable console launcher does.
        source = """
import sys
sys.path.insert(0, sys.argv[1])
import photometry_app
sys.path.pop(0)
sys.modules['research_server'] = None
before = sys.path.copy()
from photometry_app.ui import research_job
assert research_job.ENGINE == "cast-ztf-deep-v1"
assert callable(research_job.protocol.expand)
assert callable(research_job.protocol.validate_report)
assert sys.path == before
"""
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-I", "-B", "-c", source, str(Path(__file__).resolve().parents[1])],
                           cwd=directory, check=True, timeout=20)

    def test_packaged_worker_loads_both_engines_without_project_scripts(self):
        with patch.object(sys, "frozen", True, create=True):
            protocol = research_job._load_protocol()
            self.assertEqual(protocol.ENGINE, research_job.ENGINE)
            self.assertEqual(research_job._load_nea_protocol(protocol).NEA_ENGINE, research_job.NEA_ENGINE)
            self.assertEqual(research_job._load_tess_protocol().TESS_ENGINE, research_job.TESS_ENGINE)
            self.assertIn(research_job.TESS_ENGINE, research_job.SUPPORTED_ENGINES)
            with patch.object(research_job, "download_folder_error", return_value=""):
                self.assertEqual(research_job.resources_ready(), "")
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(research_job, "SCRIPT", Path(directory) / "panel_job.py"):
                self.assertIsNone(research_job._load_protocol())


class TestWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.connection = ConnectionStub()
        self.panel = p = ResearchNetworkPanel(connection=self.connection)
        self.worker = p.worker
        self.addCleanup(p.shutdown)
        self.addCleanup(p.hide)
        self.calls = self.connection.calls
        self.reply = self.connection.response.emit
        self.run_state = p.run
        self.job_patch = patch("photometry_app.ui.research_run.LocalJob", JobStub)
        self.job_patch.start()
        self.addCleanup(self.job_patch.stop)
        self.enterContext(patch("photometry_app.ui.research_run.resources_ready", return_value=""))
        p.show()
        p.email.setText("example@example.org")
        p.password.setText("Mock member password")
        p.submit.click()
        self.reply("login", dict(name="Test", email="example@example.org"))
        self.row = campaign("Test ZTF", joined=True)
        self.device = dict(id=str(uuid4()), label=self.worker.load.device_label)
        self.lease = assignment(self.row["id"])
        self.catalog = dict(engine=research_job.ENGINE, devices=[self.device], leases=[],
                            campaigns=[self.row, campaign("Hidden", joined=True, state="paused"),
                                       campaign("Not joined")], history=[])
        self.reply("catalog", self.catalog)
        p.tabs.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual(self.worker.campaign.count(), 1)
        self.assertTrue(self.worker.start.isEnabled())
        self.assertEqual(len(self.calls), 2)

    def launch(self):
        self.worker.start.click()
        self.assertEqual(self.calls[-1], ("claim", dict(id=self.row["id"], body=dict(
            device=self.device["id"], engine=research_job.ENGINE, science_version=1, recovery_version=1))))
        self.assertTrue(self.worker.stop.isEnabled())
        self.assertFalse(self.panel.logout.isEnabled())
        self.assertFalse(self.worker.start.isEnabled())
        self.reply("claim", self.lease)
        return self.run_state.job

    def test_unified_asteroid_negotiates_both_engines_under_one_id(self):
        engines=[research_job.ENGINE,research_job.NEA_ENGINE]
        row=dict(self.row, title="Asteroid", engine_version=research_job.ENGINE,
                 engines=engines,permanent=True)
        self.worker.update_memberships([row])
        self.worker.batch_limit.setValue(2)
        self.worker.start.click()
        for _ in range(2):
            action,fields=self.calls[-1]
            self.assertEqual((action,fields["id"]),("claim",row["id"]))
            self.assertEqual(fields["body"]["engines"],engines)
            self.assertEqual(fields["body"]["nea_version"],1)
            self.reply("claim",assignment(row["id"]))
            self.run_state.job.done.emit(REPORT)
            self.reply("submit",dict(verdict="pending"))
        self.assertFalse(self.run_state.active)
        self.assertEqual(self.run_state.completed,2)

    def test_negotiated_scheduling_avoids_busy_archive_after_confirmed_return(self):
        run = self.run_state
        self.panel.refresh.click()
        self.reply("catalog", dict(self.catalog, scheduling_version=1))
        self.assertTrue(run.scheduling_enabled)
        self.worker.start.click()
        self.assertEqual(self.calls[-1][1]["body"]["capacity"]["avoid"], [])
        unit = str(uuid4())
        self.reply("claim", dict(self.lease, unit_id=unit, archive="a.example", diagnostics_version=1))
        run.job.failure_event = dict(error="ImageArchiveError", http_status=429, retry_after=600)
        run.job.failed.emit("busy")
        self.assertEqual(self.calls[-1][0], "release")
        self.assertNotIn("retry_after", self.calls[-1][1]["body"])
        self.reply("release", dict(released=True))
        self.assertTrue(15 <= run._retry_delay <= 20)
        run._claim()
        self.assertEqual(self.calls[-1][1]["id"], self.row["id"])
        self.assertEqual(set(self.calls[-1][1]["body"]["capacity"]["avoid"]), {unit, "a.example"})
        self.reply("claim", dict(available=False, waiting_for=["ram", "cooldown"]))
        self.assertIn("available memory", run.stage)
        self.assertIn("cooldown", run.stage)
        self.assertEqual(run.completed, 0)

    def test_no_blind_retry_after_lost_submission_or_release_reply(self):
        job = self.launch()
        job.done.emit(REPORT)
        self.reply("submit", {})
        self.assertFalse(self.run_state.active)
        self.assertEqual([a for a, _ in self.calls if a in ("claim", "submit", "release")], ["claim", "submit"])
        self.assertEqual(self.run_state.completed, 0)

    def test_cleanup_is_queued_only_after_confirmed_submission(self):
        self.lease["engine_version"] = research_job.ENGINE
        with patch("photometry_app.ui.research_run.discard_confirmed") as discard, \
                patch("photometry_app.ui.research_run.QThreadPool") as pool:
            pool.globalInstance.return_value.start.side_effect = lambda action: action()
            job = self.launch()
            job.done.emit(REPORT)
            discard.assert_not_called()
            self.reply("submit", dict(verdict="pending"))
            discard.assert_called_once_with(self.lease["id"], research_job.ENGINE,
                                            sent_report=REPORT, manifest=self.lease["manifest"])
            self.reply("submit", dict(verdict="accepted"))
            discard.assert_called_once()

    def test_rejected_submission_keeps_evidence(self):
        with patch("photometry_app.ui.research_run.QThreadPool") as pool:
            self.launch().done.emit(REPORT)
            self.reply("submit", dict(verdict="rejected"))
            pool.globalInstance.return_value.start.assert_not_called()

    def test_resource_sample_requires_negotiation_and_keeps_report_unchanged(self):
        self.lease.update(resource_version=1, estimate={"seconds": 82})
        job = self.launch()
        self.run_state.batch_started -= 20
        job.resources = dict(ram=1024, vram=0, scratch=128, download=256)
        job.done.emit(REPORT)
        action, request = self.calls[-1]
        self.assertEqual(action, "submit")
        self.assertEqual(request["body"]["report"], REPORT)
        self.assertEqual(request["body"]["resources"]["ram"], 1024)
        self.assertGreaterEqual(request["body"]["resources"]["seconds"], 20)

    def test_bad_usage_reading_never_prevents_submission(self):
        self.lease["resource_version"] = 1
        job = self.launch()
        job.resources = dict(ram=-1, path="private")
        job.done.emit(REPORT)
        self.assertEqual(self.calls[-1][1]["body"], {"report": REPORT})

    def test_diagnostics_negotiated_and_sanitized(self):
        self.lease["diagnostics_version"] = 1
        job = self.launch()
        job.progress.emit("Downloading image 2 of 6 (attempt 3/5)", 11, False)
        job.failure_event = {"error": "ConnectTimeout", "detail": "private path", "url": "private"}
        job.failed.emit("private text")
        action, request = self.calls[-1]
        self.assertEqual(action, "release")
        body = request["body"]
        self.assertEqual((body["code"], body["stage"], body["percent"]), ("timeout", "download", 11))
        self.assertEqual((body["frame_number"], body["attempt"]), (2, 3))
        self.assertNotIn("private", str(body))

    def test_finish_after_batch_paused_then_submit_once(self):
        job = self.launch()
        run = self.run_state
        self.worker.pause.click()
        self.worker.finish.click()
        self.assertTrue(run.finish_after_batch)
        self.assertTrue(run.held)
        self.assertEqual(self.worker.target(), 1)
        self.assertEqual(self.panel.tray.finish.text(), "Undo finish")
        self.worker.pause.click()
        job.done.emit(REPORT)
        self.assertEqual(self.calls[-1][0], "submit")
        self.assertTrue(run.active)
        self.reply("submit", dict(verdict="pending"))
        self.assertFalse(run.active)
        self.assertFalse(run.finish_after_batch)
        self.assertEqual(run.completed, 1)
        self.assertEqual([action for action, _ in self.calls], ["login", "catalog", "claim", "submit", "catalog"])
        self.assertEqual(self.worker.batch_limit.value(), 0)
        self.assertIn("awaiting review", self.worker.activity.log.toPlainText())

    def test_finish_toggle_and_tray_during_submission(self):
        self.worker.batch_limit.setValue(3)
        job = self.launch()
        self.worker.finish.click()
        self.worker.finish.click()
        self.assertEqual(self.worker.target(), 3)
        job.done.emit(REPORT)
        self.panel.tray.finish.trigger()
        self.assertTrue(self.run_state.finish_after_batch)
        self.reply("submit", dict(verdict="accepted"))
        self.assertFalse(self.run_state.active)
        self.assertEqual(self.worker.batch_limit.value(), 3)
        self.assertEqual(sum(action == "claim" for action, _ in self.calls), 1)
        self.assertNotIn("release", [action for action, _ in self.calls])

    def test_finish_during_first_claim_with_no_work_does_not_poll(self):
        self.worker.start.click()
        self.worker.finish.click()
        self.reply("claim", dict(available=False, wait_for_followups=True))
        self.assertFalse(self.run_state.active)
        self.assertFalse(self.run_state.next_claim)
        self.assertEqual(self.calls[-1], ("catalog", {}))

    def test_finish_does_not_bypass_time_limit_or_claim_again_on_failure(self):
        self.worker.minutes.setValue(1)
        self.launch()
        self.worker.finish.click()
        self.run_state.deadline = 1
        self.run_state.tick()
        self.assertEqual(self.calls[-1][0], "release")
        self.reply("release", dict(released=True))
        self.assertIn("time limit", self.worker.activity.log.toPlainText())
        self.assertNotIn("submitted", self.worker.activity.log.toPlainText())

    def test_log_groups_steps_and_does_not_claim_acceptance_before_ack(self):
        job = self.launch()
        for i in range(1, 5):
            job.progress.emit(f"Downloading image {i} of 4", 10*i, False)
        job.progress.emit("Detecting sources", 60, False)
        job.progress.emit("Saving local evidence", 96, False)
        science = dict(version=1, hashes=["a"]*4, tracks=[dict(status="unmatched")])
        job.done.emit(dict(REPORT, unmatched=1, science=science))
        text = self.worker.activity.log.toPlainText()
        self.assertEqual(text.count("Downloading telescope images"), 1)
        self.assertIn("Searching for asteroids", text)
        self.assertIn("Possible asteroid candidate", text)
        self.assertIn("February 9, 2019", text)
        self.assertIn("Sending measurements for review", text)
        self.assertNotIn("report accepted", text)
        self.assertNotIn(self.lease["id"], text)
        self.assertRegex(text, r"^\d\d:\d\d:\d\d")
        self.reply("submit", dict(verdict="rejected"))
        self.assertIn("report rejected", self.worker.activity.log.toPlainText())
        self.panel.shutdown()
        self.assertFalse(self.worker.activity.log.toPlainText())
        self.assertFalse(self.run_state.activity)

    def settle_layout(self):
        # Scroll bars and wrapped labels post follow-up layout requests.
        for _ in range(12):
            self.app.processEvents()

    def test_overview_settings_reveals_folder_in_narrow_worker(self):
        p, w = self.panel, self.worker
        p.enable_navigation()
        p.tabs.setCurrentIndex(0)
        p.resize(510, 640)
        self.settle_layout()
        p.overview.settings.click()
        self.settle_layout()
        self.assertIs(p.tabs.currentWidget(), p.worker_page)
        self.assertIs(w.views.currentWidget(), w.settings_area)
        self.assertFalse(w.load.browse_folder.visibleRegion().isEmpty())

    def test_worker_settings_never_move_session_or_campaign(self):
        p, w = self.panel, self.worker
        p.enable_navigation()
        p.show_worker()
        self.launch()
        w.refresh_progress([dict(self.row, units=100, verified=50, members=3, my_reports=4)])
        w.campaign.setItemText(w.campaign.currentIndex(), "ZTF asteroid survey · Northern hemisphere (Wave 1)")
        self.enterContext(patch.object(w.load, "_scan_storage"))

        def geometry():
            self.settle_layout()
            return [control.geometry() for control in (w.main, w.sky, w.bar, w.pause, w.finish,
                                                       w.stop, w.summary, w.sidebar)]

        for width, height, split in ((2556, 1280, True), (1320, 835, True), (1150, 650, True),
                                     (1080, 750, True), (890, 815, False), (510, 640, False),
                                     (900, 990, False)):
            with self.subTest(width=width, height=height):
                w.load.advanced.setChecked(False)
                w.activity_button.click()
                p.resize(width, height)
                before = geometry()
                self.assertIs(w.views.currentWidget(), w.activity)
                self.assertTrue(w.summary.isVisible())
                self.assertTrue(w.pause.isVisible())
                for label in (w.active_campaign, w.status):
                    self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
                if split:
                    self.assertGreater(w.sidebar.x(), w.main.geometry().right())
                else:
                    self.assertGreater(w.sidebar.y(), w.main.geometry().bottom())
                w.settings.click()
                self.assertEqual(geometry(), before)
                self.assertIs(w.views.currentWidget(), w.settings_area)
                w.load.advanced.click()
                self.assertEqual(geometry(), before)
                self.assertGreater(w.load.cpu.y(), w.load.cores.geometry().bottom())
                self.assertGreaterEqual(w.load.options.height(), w.load.options.heightForWidth(w.load.options.width()))
                if height <= 650:
                    self.assertGreater(w.settings_area.verticalScrollBar().maximum(), 0)
                w.load.advanced.click()
                w.activity_button.click()
                self.assertEqual(geometry(), before)

    def test_activity_uses_available_height_and_keeps_the_readers_place(self):
        self.launch()
        self.panel.resize(1680, 1200)
        self.settle_layout()
        log = self.worker.activity.log
        rect = log.geometry()
        scroll = log.verticalScrollBar()
        for n in range(8):
            self.run_state._log(f"Step {n}")
        self.run_state.changed.emit()
        self.settle_layout()
        self.assertIn("Step 7", log.toPlainText().splitlines()[0])
        self.assertEqual(scroll.maximum(), 0)
        for n in range(8, self.run_state.activity.maxlen):
            self.run_state._log(f"Step {n}")
        self.run_state.changed.emit()
        self.settle_layout()
        self.assertEqual(log.geometry(), rect)
        self.assertGreater(scroll.maximum(), 0)
        self.assertEqual(scroll.value(), 0)
        scroll.setValue(scroll.maximum() // 2)
        corner = log.viewport().rect().topLeft()
        reading = log.cursorForPosition(corner).block().text()
        self.run_state._log("Checking measurements")
        self.run_state._log("Sending measurements for review")
        self.run_state.changed.emit()
        self.settle_layout()
        self.assertEqual(log.cursorForPosition(corner).block().text(), reading)

    def test_activity_refits_wrapped_entries_when_window_widens(self):
        self.launch()
        log = self.worker.activity.log
        self.run_state.activity.clear()
        for n in range(6):
            self.run_state._log(f"Batch {n+1} · Checking for a repeating signal across multiple TESS observing sectors.")
        self.run_state.changed.emit()
        for width, overflow in ((510, True), (1680, False)):
            self.panel.resize(width, 1100)
            self.settle_layout()
            self.assertEqual(log.horizontalScrollBar().maximum(), 0)
            self.assertEqual(log.verticalScrollBar().maximum() > 0, overflow)

    def test_campaign_refresh_and_breakdown_keep_active_device_and_progress(self):
        row = dict(self.row, units=100, completed=58, completed_followups=4,
                   verified=50, members=3, devices=3, available=20,
                   holders=3, finished=2, pending=1, accepted=107, runs=200, followups=10,
                   verified_followups=2, archive_mode="off", copies=2, my_reports=4,
                   my_rc=50, my_pending=0, survey_rc=50)
        job = self.launch()
        other = dict(row, id=str(uuid4()), title="Another survey")
        self.panel.refresh.click()
        self.reply("catalog", dict(self.catalog, campaigns=[row, other], devices=[]))
        self.app.processEvents()
        self.assertEqual(self.worker.device.currentData(), self.device["id"])
        self.assertIn("58 of 100", self.worker.summary.verified.text())
        self.worker.summary.click()
        self.app.processEvents()
        self.assertIs(self.panel.tabs.currentWidget(), self.panel.worker_page)
        self.assertTrue(self.panel.detail_dock.isVisible())
        from photometry_app.ui.research_visuals import BatchMap
        maps = [w for w in self.panel.detail_body.findChildren(BatchMap) if w.isVisible()]
        self.assertEqual([(m.completed, m.verified, m.total) for m in maps], [(54, 48, 90), (4, 2, 10)])
        self.panel.detail_campaign.setCurrentIndex(1)
        self.assertEqual(self.panel._detail_id, other["id"])
        self.assertEqual(self.worker.campaign.currentData(), row["id"])
        self.assertIs(self.run_state.job, job)
        self.panel.detail_dock.pause.click()
        self.assertTrue(self.run_state.held)
        self.panel.back_to_session.click()
        self.assertTrue(self.worker.campaign.isVisible())
        self.assertEqual(self.worker.device.currentData(), self.device["id"])
        self.assertEqual(sum(a == "claim" for a, _ in self.calls), 1)

    def test_finished_catalog_and_worker_details_navigation(self):
        from photometry_app.ui.research_visuals import BatchProgress
        p, w = self.panel, self.worker
        p.enable_navigation()
        p.resize(1900, 1000)
        row = dict(self.row, units=8, completed=8, my_remaining=0, verified=2, members=3,
                   available=6, holders=0, finished=2, pending=6, accepted=4, runs=16,
                   devices=0, followups=0, verified_followups=0, archive_mode="off", copies=2,
                   my_reports=8, my_rc=0, my_pending=400, survey_rc=50, objective="Look for stars.")
        other = dict(row, id=str(uuid4()), title="Second field", completed=4, my_remaining=4,
                     my_reports=1, pending=2, available=10)
        p.refresh.click()
        self.reply("catalog", dict(self.catalog, campaigns=[row, other]))
        p._browse_campaigns("")
        self.settle_layout()
        labels = [label.text() for label in p.results.findChildren(QLabel) if label.isVisible()]
        self.assertIn("Completed batches", labels)
        self.assertIn("Finished", labels)
        self.assertIn("8 / 8", labels)
        bar = next(b for b in p.results.findChildren(BatchProgress) if b.isVisible() and b.total == b.done)
        self.assertEqual(bar.value(), 1000)
        self.assertEqual(bar.verified, 2)
        self.assertIn("2 verified", bar.accessibleDescription())
        self.assertEqual(len([b for b in p.results.findChildren(QPushButton)
                              if b.isVisible() and b.text() == "Start"]), 1)
        p.search.setText(row["title"])
        p.joined_only.click()
        self.settle_layout()
        next(b for b in p.results.findChildren(QPushButton) if b.isVisible() and b.text() == "Details").click()
        self.settle_layout()
        self.assertTrue(p.details_page.isVisible())
        self.assertTrue(any(label.isVisible() and label.text() == row["objective"]
                            for label in p.detail_body.findChildren(QLabel)))
        p.detail_campaign.setCurrentIndex(1)
        self.assertEqual(w.campaign.currentData(), other["id"])
        p.back_to_session.click()
        self.settle_layout()
        self.assertEqual(w.active_campaign.text(), other["title"])
        self.assertEqual(len(self.calls), 3)
        p.tabs.setCurrentWidget(p.browse_page)
        self.settle_layout()
        self.assertFalse(p.search.text())
        self.assertFalse(p.joined_only.isChecked())
        self.assertTrue(p.filters.isVisible())
        self.assertEqual(sum(bar.isVisible() for bar in p.results.findChildren(BatchProgress)), 2)
        p.show_worker()
        w.campaign.setCurrentIndex(0)
        self.assertEqual(w.status.text(), "Finished")
        self.assertEqual(w.start.text(), "Watch for new work")
        self.assertEqual(w.summary.values[1].text(), "Finished")
        w.campaign.setCurrentIndex(1)
        self.settle_layout()
        before = w.sky.y()
        w.start.click()
        self.settle_layout()
        self.assertEqual(before, w.sky.y())
        self.assertTrue(w.campaign.isVisible())
        self.assertFalse(w.campaign.isEnabled())
        self.assertFalse(w.batch_limit.isEnabled())
        self.assertTrue(w.details_button.isEnabled())
        self.assertEqual(self.calls[-1][1]["id"], other["id"])
        self.reply("claim", dict(available=False))
        p.tabs.setCurrentWidget(p.browse_page)
        self.settle_layout()
        self.assertIn("Caught up", [label.text() for label in p.results.findChildren(QLabel) if label.isVisible()])
        self.assertNotIn("Estimating…", p.overview.pace.text())
        w.stop.click()

    def test_binary_claim_submission_and_history(self):
        engine = research_job.EB_ENGINE
        self.row.update(title="Binary Star Survey", engine_version=engine, hardware=["CPU"])
        self.worker.update_memberships([self.row])
        self.worker.batch_limit.setValue(1)
        self.worker.start.click()
        action, request = self.calls[-1]
        self.assertEqual(action, "claim")
        body = request["body"]
        self.assertEqual((body["engine"], body["hardware"], body["eb_version"]), (engine, ["CPU"], 1))
        self.assertNotIn("tess_version", body)
        unit = dict(id="tess_s0007_c2_d1_x0100_y0100", sector=7, camera=2, ccd=1, part="",
                    x0=100, x1=136, y0=100, y1=136, ra=108., dec=-25.,
                    stars=[[1000+i,108.+.01*i,-25.,12.,1.,5000,.02,int(i==0)] for i in range(3)])
        self.lease.update(engine_version=engine, science_version=4, manifest=unit)
        self.reply("claim", self.lease)
        self.assertEqual(self.run_state.job.lease, self.lease)
        report = dict(tracks=0, unmatched=0, coverage=1, sample=[], shuffled=0,
                      science=dict(version=4, engine=engine, id=unit["id"], sector=7, camera=2, ccd=1,
                                   assignment=self.lease["id"], tile_sha256="a"*64, n_cadences_good=500,
                                   targets_owned=1, targets_searched=1, skipped_tics=[], candidates=[]))
        validated = research_job.validate_manifest_report(report, 3, engine=engine, science=True,
                                                         unit=unit, assignment=self.lease["id"])
        self.run_state.job.done.emit(validated)
        self.assertEqual(self.calls[-1], ("submit", dict(id=self.lease["id"], body=dict(report=report))))
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.run_state.completed, 1)
        self.assertEqual(self.calls[-1], ("catalog", {}))
        self.assertIn("eclipses", report_summary(dict(report, engine_version=engine)))

    def test_pause_resume_complete_and_refresh_history(self):
        self.worker.batch_limit.setValue(1)
        self.worker.cores.setValue(1)
        job = self.launch()
        self.assertEqual(job.cores, 1)
        self.worker.pause.click()
        self.assertTrue(self.run_state.held)
        self.assertEqual(self.worker.bar.value(), 93)
        self.assertEqual(self.worker.pause.text(), "Resume")
        self.worker.pause.click()
        self.assertFalse(self.run_state.held)
        job.done.emit(REPORT)
        self.assertEqual(self.calls[-1], ("submit", dict(id=self.lease["id"], body=dict(report=REPORT))))
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.calls[-1], ("catalog", {}))
        self.assertEqual(self.run_state.completed, 1)
        self.assertFalse(self.run_state.active)
        entry = dict(received_at="2026-12-01T14:45:00Z", verdict="accepted", title="Closed survey",
                     label="Desk", batch_key="Batch 01", tracks=5, unmatched=0)
        self.reply("catalog", dict(self.catalog, history=[entry]))
        self.panel.tabs.setCurrentIndex(2)
        self.panel.reports_button.click()
        self.app.processEvents()
        labels = [w.text() for w in self.panel.history.findChildren(QLabel) if w.isVisible()]
        self.assertIn("Accepted", labels)
        self.assertIn("Closed survey", labels)
        self.panel.shutdown()
        self.assertFalse(self.worker.device.count())
        self.assertFalse(self.worker.campaign.count())
        self.assertFalse(self.run_state.completed)

    def test_explain_processing_with_observation_date(self):
        job=self.launch()
        job.progress.emit("Linking candidate tracks",78,False)
        self.assertIn("Tracing possible paths",self.worker.status.text())
        self.assertIn("February 9, 2019",self.worker.detail.text())
        self.assertEqual(self.worker.detail.toolTip(), self.lease["manifest"]["id"])
        self.assertIn("Dark Energy Camera images from May 26, 2022",
                      observations("recover_W84_20220526_"+uuid4().hex))
        self.assertIn("Follow-up",observations("recover_I41_20190212_"+uuid4().hex))
        self.assertEqual(observations("Batch 01"),"Batch 01")
        self.assertIn("No moving",report_summary(dict(tracks=0,unmatched=0)))
        self.assertIn("no clear match",report_summary(dict(tracks=5,unmatched=1)))

    def test_run_limit_text_follows_controls_and_submission(self):
        worker = self.worker
        self.assertIn("Continuous work", worker.detail.text())
        worker.batch_limit.setValue(1)
        self.assertEqual(worker.detail.text(), "Stop after 1 batch.")
        self.assertIn(worker.detail.text(), self.panel.campaign_hint.text())
        job = self.launch()
        self.assertIn("Batch 1 of 1", worker.detail.text())
        self.assertNotIn("Continuous", worker.timing.text())
        self.assertIn("1 batch", worker.timing.text())
        job.done.emit(REPORT)
        self.reply("submit", dict(verdict="pending"))
        self.reply("catalog", self.catalog)
        self.assertIn("1 batch submitted.", worker.detail.text())
        worker.batch_limit.setValue(3)
        self.assertIn("Stop after 3 batches.", worker.detail.text())
        worker.minutes.setValue(1)
        self.assertIn("3 batches or 1 minute, whichever comes first.", worker.detail.text())
        worker.batch_limit.setValue(0)
        self.assertIn("Stop after 1 minute.", worker.detail.text())
        self.assertIn("Stop after 1 minute.", self.panel.campaign_hint.text())
        worker.minutes.setValue(0)
        self.assertIn("Continuous work", worker.detail.text())

    def test_spotlight_follows_live_worker_and_refresh_without_changing_the_run(self):
        p = self.panel
        p.enable_navigation()
        self.worker.batch_limit.setValue(3)
        job = self.launch()
        overview = p.overview
        row = dict(self.row, engine_version=research_job.ENGINE, units=100, completed=55, verified=50,
                   members=8, devices=2, available=20, holders=2, finished=2, pending=1,
                   accepted=104, runs=200, followups=10, verified_followups=2, archive_mode="off",
                   copies=2, my_reports=7, my_rc=350, my_pending=0, survey_rc=50)
        p.refresh.click()
        self.reply("catalog", dict(self.catalog, campaigns=[campaign("Other"), row]))
        job.progress.emit("Detecting sources", 66, False)
        self.app.processEvents()
        self.assertEqual(overview.hero.kind, "asteroid")
        self.assertEqual(overview.progress.value(), 66)
        self.assertEqual(overview.batch.text(), "Batch 1 of 3")
        self.assertEqual(overview.verified.text(), "55 of 100 completed")
        self.assertIn("50 verified", overview.pace.text())
        self.assertEqual(overview.network_bar.value(), 550)
        self.assertIn("7 reports", overview.pace.text())
        overview.pause.click()
        self.assertTrue(self.run_state.held)
        self.assertIn("PAUSED", overview.heading.text())
        self.assertIn("submitted this session", overview.timing.text())
        self.assertEqual(overview.pause.text(), "Resume")
        overview.pause.click()
        overview.network_card.click()
        self.assertEqual(p._detail_id, self.row["id"])
        overview.primary.click()
        self.assertIs(p.tabs.currentWidget(), p.worker_page)
        self.assertIs(self.run_state.job, job)
        self.assertEqual(sum(a == "claim" for a, _ in self.calls), 1)

    def test_time_and_batch_limits_in_progress(self):
        self.worker.batch_limit.setValue(2)
        self.worker.minutes.setValue(10)
        self.launch()
        self.assertIn("Batch 1 of 2", self.worker.detail.text())
        self.assertIn("Run remaining", self.worker.timing.text())
        self.assertNotIn("Continuous", self.worker.timing.text())

    def test_default_continuous_and_empty_polling(self):
        self.panel.enable_navigation()
        job = self.launch()
        self.assertEqual(self.run_state.limit, 0)
        self.assertEqual(self.run_state.deadline, float("inf"))
        job.done.emit(REPORT)
        with patch("photometry_app.ui.research_run.monotonic", return_value=self.run_state.batch_started+286):
            self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.calls[-1][0], "claim")
        with patch("photometry_app.ui.research_run.monotonic", return_value=1000):
            self.reply("claim", dict(available=False))
        self.assertTrue(self.run_state.active)
        self.assertEqual(self.run_state.next_claim, 1030)
        self.assertIn("No new batches", self.worker.status.text())
        self.assertIn("30 seconds", self.worker.auto_check.text())
        self.assertIn("1 batch submitted this session", self.worker.detail.text())
        self.assertEqual(self.panel.overview.stage.text(), self.worker.status.text())
        self.assertEqual(self.panel.overview.detail.text(), self.worker.detail.text())
        self.assertEqual(self.panel.tray.stage.text(), self.worker.status.text())
        self.assertTrue(self.worker.timing.isHidden())
        self.assertIn("4m 46s",self.panel.tray.note.text())
        self.assertIn("No images",self.worker.detail.text())
        self.assertFalse(self.worker.bar.isVisible())
        self.worker.auto_check.click()
        self.assertIn("Resume checks", self.worker.detail.text())
        self.assertFalse(self.worker.auto_check.isChecked())
        self.assertEqual(self.worker.activity.state.text(), "Checks paused")
        self.run_state.next_claim = -1
        requests = len(self.calls)
        self.run_state.tick()
        self.assertEqual(len(self.calls), requests)
        self.worker.auto_check.click()
        self.assertIn("automatically", self.worker.detail.text())
        self.run_state.tick()
        self.assertEqual(len(self.calls), requests + 1)
        self.assertEqual(self.calls[-1][0], "claim")
        self.assertIn("No new batches", self.worker.status.text())
        self.assertTrue(self.worker.pause.isHidden())
        self.assertFalse(self.worker.auto_check.isEnabled())
        self.assertTrue(self.panel.overview.progress.isHidden())
        new_batch = assignment(self.row["id"])
        self.reply("claim", new_batch)
        self.assertEqual(self.run_state.job.lease, new_batch)
        self.assertNotIn("No new batches", self.worker.status.text())
        self.assertTrue(self.worker.auto_check.isHidden())
        self.assertFalse(self.worker.pause.isHidden())
        self.assertEqual(self.worker.stop.text(), "Stop")
        self.assertIn("Batch 2", self.worker.detail.text())
        self.assertFalse(self.panel.overview.progress.isHidden())

    def test_idle_worker_separates_submitted_reports_from_network_verification(self):
        self.row.update(units=8, verified=0, members=2, devices=2, available=8,
                        holders=0, finished=0, pending=8, accepted=0, runs=16, followups=0,
                        verified_followups=0, archive_mode="off", copies=2, my_reports=8,
                        my_rc=0, my_pending=400, survey_rc=50)
        w, run = self.worker, self.run_state
        self.panel.refresh.click()
        self.reply("catalog", self.catalog)
        w.start.click()
        self.reply("claim", dict(available=False))
        self.settle_layout()
        self.assertEqual(run.completed, 0)
        self.assertEqual(w.activity.state.text(), "Caught up")
        self.assertIn("Caught up", w.running_badge.text())
        self.assertIn("No new batches", w.activity.log.toPlainText())
        self.assertIn("No analysis running", w.activity.resources.text())
        for control in (w.pause, w.finish, w.more, w.session_title, w.timing, w.bar, w.segments):
            self.assertTrue(control.isHidden())
        self.assertTrue(w.auto_check.isChecked())
        self.assertEqual(w.stop.text(), "End session")
        self.assertEqual(w.summary.heading.text(), "Whole campaign")
        self.assertIn("8 of 8 completed", w.summary.verified.text())
        self.assertEqual(w.summary.captions[0].text(), "Verified")
        self.assertEqual(w.summary.captions[1].text(), "Volunteers")
        self.assertEqual([value.text() for value in w.summary.values], ["0", "2", "8"])

        # A catalog refresh or a poll must not revive the analysis controls.
        w.refresh_progress([dict(self.row, verified=2, estimate="Estimating…")])
        self.assertEqual([value.text() for value in w.summary.values], ["2", "2", "8"])
        run.next_claim = -1
        run.tick()
        self.assertEqual(run.pending, "claim")
        self.assertTrue(w.pause.isHidden())
        self.assertEqual(w.summary.captions[1].text(), "Volunteers")
        self.reply("claim", self.lease)
        self.assertFalse(w.pause.isHidden())
        self.assertTrue(w.auto_check.isHidden())
        self.assertEqual(w.summary.captions[1].text(), "Est. time left")
        self.assertEqual(w.activity.state.text(), "Running")
        self.assertEqual(w.stop.text(), "Stop")
        w.more.click()
        run.job.done.emit(REPORT)
        self.reply("submit", dict(verdict="pending"))
        self.reply("claim", dict(available=False))
        self.assertTrue(w.timing.isHidden())
        self.assertTrue(w.pause.isHidden())
        w.stop.click()
        self.assertFalse(run.active)
        self.assertFalse(run.timer.isActive())
        self.assertFalse(run.checking_for_work)
        self.assertEqual(w.activity.state.text(), "Session ended")

    def test_returning_contributor_waits_for_followups_without_recounting_reports(self):
        self.row.update(my_reports=12, available=3)
        self.panel.refresh.click()
        self.reply("catalog", self.catalog)
        self.worker.batch_limit.setValue(2)
        self.worker.start.click()
        self.reply("claim", dict(available=False, wait_for_followups=True))
        self.assertTrue(self.run_state.active)
        self.assertEqual(self.run_state.completed, 0)
        self.assertIn("No new batches", self.worker.status.text())
        self.assertIn("automatically", self.worker.detail.text())
        self.assertNotIn("0 submitted", self.worker.detail.text())
        activity = ResearchActivity()
        activity.sync(self.worker)
        self.assertIn("Caught up", activity.state.text())
        self.assertIn("30 seconds", activity.detail.text())
        self.assertIn("automatically", activity.toolTip())
        self.assertIn("30 seconds", self.panel.tray.note.text())
        self.assertEqual(self.panel.tray.pause.text(), "Pause checks")
        self.panel.tray.pause.trigger()
        activity.sync(self.worker)
        self.assertEqual(activity.pause.text(), "Resume checks")
        self.assertFalse(self.worker.auto_check.isChecked())
        self.assertIn("Checks paused", activity.detail.text())
        self.assertIn("Checks paused", self.panel.tray.note.text())
        self.worker.stop.click()
        self.assertFalse(self.run_state.active)
        self.assertNotIn("automatically", self.worker.detail.text())
        self.assertNotIn("No new batches", self.worker.status.text())

    def test_empty_queue_does_not_count_reports_from_another_campaign(self):
        self.catalog["campaigns"][1]["my_reports"] = 12
        self.panel.refresh.click()
        self.reply("catalog", self.catalog)
        self.worker.start.click()
        self.reply("claim", dict(available=False))
        self.assertIn("Waiting for work", self.worker.status.text())
        self.assertNotIn("completed", self.worker.status.text())
        self.assertTrue(self.run_state.active)
        self.assertEqual(self.worker.activity.state.text(), "Idle")
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(self.worker.activity.state.text(), "Idle")
        self.assertTrue(self.worker.pause.isHidden())
        self.reply("claim", dict(available=False))
        self.assertFalse(self.run_state.caught_up)

    def test_failed_cleanup_stops_continuous_downloads_after_submitting_valid_report(self):
        job = self.launch()
        job.cleanup_pending = True
        job.done.emit(REPORT)
        self.assertEqual(self.calls[-1][0], "submit")
        self.reply("submit", dict(verdict="pending"))
        self.assertFalse(self.run_state.active)
        self.assertEqual(self.run_state.completed, 1)
        self.assertIn("Cleanup pending", self.worker.status.text())
        self.assertEqual([action for action, _ in self.calls].count("claim"), 1)

    def test_archive_error_is_retained_after_release(self):
        job = self.launch()
        failure = research_job.worker_error({"error": "ArchiveResponseError", "http_status": 503},
                                            ("Reading TESS cube metadata", 6), "tess_s0055_c4_d1_x0500_y0500")
        job.failed.emit(failure)
        self.reply("release", dict(released=True))
        self.reply("catalog", self.catalog)
        self.assertIn("HTTP 503", self.worker.status.text())
        self.assertIn("6%", self.worker.status.text())
        self.assertIn("Unfinished batch returned", self.worker.status.text())

    def test_join_autoregisters_then_starts_once(self):
        self.panel.tabs.setCurrentIndex(0)
        row = campaign("New field")
        self.panel.refresh.click()
        self.reply("catalog",dict(self.catalog,campaigns=[self.row,row],devices=[]))
        next(b for b in self.panel.results.findChildren(QPushButton)
             if b.accessibleName() == "Join & start New field").click()
        self.assertEqual(self.calls[-1][0],"join")
        self.reply("join",dict(id=row["id"],joined=True))
        self.assertEqual(self.calls[-1][0],"device")
        self.assertTrue(self.calls[-1][1]["body"]["label"].startswith("CAst PC "))
        self.reply("device",self.device)
        self.assertEqual(self.calls[-1][0],"catalog")
        self.reply("catalog",dict(self.catalog,campaigns=[self.row,dict(row,joined=True)]))
        self.assertEqual(self.calls[-1][0],"claim")
        self.assertEqual(self.calls[-1][1]["id"],row["id"])
        self.assertEqual(self.panel.tabs.currentIndex(),1)
        self.assertEqual(len([k for k,_ in self.calls if k=="claim"]),1)

    def test_join_uses_remembered_device(self):
        row = campaign("Joined on this PC")
        self.panel.refresh.click()
        self.reply("catalog",dict(self.catalog,campaigns=[self.row,row]))
        self.panel._membership(self.panel._campaigns[1])
        self.reply("join",dict(id=row["id"],joined=True))
        self.assertEqual([item[0] for item in self.calls[-2:]],["join","claim"])
        self.assertEqual(self.calls[-1][1]["body"]["device"],self.device["id"])

    def test_automatic_registration_failure_does_not_start_later(self):
        self.panel.refresh.click()
        self.reply("catalog",dict(self.catalog,devices=[]))
        self.worker.start.click()
        self.assertEqual(self.calls[-1][0],"device")
        self.reply("device",dict(error="device_limit"))
        self.panel.refresh.click()
        self.reply("catalog",self.catalog)
        self.assertFalse(self.run_state.active)
        self.assertFalse(any(op=="claim" for op,_ in self.calls))

    def test_refresh_during_analysis_serializes_report(self):
        job = self.launch()
        for i in range(self.panel.tabs.count()):
            self.assertTrue(self.panel.tabs.isTabEnabled(i))
            self.panel.tabs.setCurrentIndex(i)
        self.panel.refresh.click()
        self.assertEqual(self.calls[-1][0],"catalog")
        job.done.emit(REPORT)
        self.assertEqual(self.calls[-1][0],"catalog")
        self.reply("catalog",self.catalog)
        self.assertEqual(self.calls[-1][0],"submit")
        self.reply("submit",dict(verdict="pending"))
        self.assertEqual(self.calls[-1][0],"claim")
        self.assertEqual(self.panel.tabs.currentIndex(),4)

    def test_automatic_credit_refresh_waits_for_submit_and_next_claim(self):
        job = self.launch()
        job.done.emit(REPORT)
        self.panel._updated_at -= 20
        with patch.object(self.panel, "isActiveWindow", return_value=True):
            self.panel.tabs.setCurrentIndex(2)
        self.assertEqual(self.calls[-1][0], "submit")
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", assignment(self.row["id"]))
        self.assertEqual(self.calls[-1], ("catalog", {}))
        self.reply("catalog", self.catalog)
        self.assertTrue(self.run_state.active)
        self.assertEqual(self.run_state.completed, 1)
        self.assertEqual(self.panel.tabs.currentIndex(), 2)

    def test_minimize_to_tray_and_restore(self):
        self.launch()
        tray=self.panel.tray
        with patch.object(tray, "isSystemTrayAvailable", return_value=True):
            self.panel.showMinimized()
            self.app.processEvents()
            self.app.processEvents()
        self.assertTrue(tray.isVisible())
        self.assertFalse(self.panel.isVisible())
        self.assertIsNotNone(tray.contextMenu())
        self.assertIn("Test ZTF",tray.toolTip())
        self.assertFalse(tray.icon().isNull())
        tray.pause.trigger()
        self.assertTrue(self.run_state.held)
        self.assertEqual(tray.pause.text(),"Resume")
        tray.pause.trigger()
        self.assertFalse(self.run_state.held)
        tray.stop.trigger()
        self.reply("release",dict(released=True))
        self.reply("catalog",self.catalog)
        tray.start.trigger()
        self.assertEqual(self.calls[-1][0],"claim")
        tray.activated.emit(tray.ActivationReason.Trigger)
        self.app.processEvents()
        self.assertTrue(self.panel.isVisible())
        self.assertFalse(tray.isVisible())

    def test_missing_system_tray_keeps_panel_accessible(self):
        with patch.object(self.panel.tray, "isSystemTrayAvailable", return_value=False):
            self.panel.showMinimized()
            self.app.processEvents()
            self.app.processEvents()
            self.assertTrue(self.panel.isVisible())
            self.assertFalse(self.panel.tray.isVisible())

    def test_saved_preset_rescales_but_custom_count_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            store = QSettings(str(Path(directory)/"worker.ini"), QSettings.Format.IniFormat)
            for key, value in dict(cores=3, cpu=1, gpu=1).items():
                store.setValue(key, str(value))
            with patch("photometry_app.ui.research_controls.QSettings",return_value=store), \
                    patch("photometry_app.ui.research_controls.available_cpus",side_effect=[32,16,32]):
                first = LoadControls(self.run_state, True)
                self.assertEqual((first.mode,first.cores.value()),("Medium",16))
                first.preset(2)
                second = LoadControls(self.run_state, True)
                self.assertEqual((second.mode,second.cores.value()),("Heavy",16))
                second.cores.setValue(6)
                third = LoadControls(self.run_state, True)
                self.assertEqual((third.mode,third.cores.value()),("Custom",6))

    def test_download_folder_selection_cancel_and_reset(self):
        load = self.worker.load
        with tempfile.TemporaryDirectory() as directory, patch.object(QFileDialog, "open"):
            store = QSettings(str(Path(directory) / "worker.ini"), QSettings.Format.IniFormat)
            load.store = store
            self.assertFalse(load.advanced.isChecked())
            self.assertTrue(load.browse_folder.isVisible())
            self.assertTrue(load.folder_path.isVisible())
            self.assertIn("4 GB free", load.storage_summary.text())
            self.assertFalse(load.default_folder.isEnabled())
            load.browse_folder.click()
            picker = load.findChild(QFileDialog)
            self.assertEqual(picker.fileMode(), QFileDialog.FileMode.Directory)
            picker.fileSelected.emit(directory)
            self.assertEqual(Path(load.folder_path.text()), Path(directory))
            self.assertTrue(load.default_folder.isEnabled())
            picker.reject()
            self.assertEqual(Path(self.run_state.download_folder), Path(directory))
            with patch("photometry_app.ui.research_controls.QSettings", return_value=store):
                restored = LoadControls(self.run_state, True)
                self.assertEqual(Path(restored.folder_path.text()), Path(directory))
                restored.default_folder.click()
                self.assertEqual(self.run_state.download_folder, "")
                self.assertEqual(Path(restored.folder_path.text()), Path(QDir.tempPath()))
                self.assertEqual(store.value("download_folder"), "")

    def test_bad_download_drive_prevents_claim_and_preserves_previous_setting(self):
        load = self.worker.load
        with tempfile.TemporaryDirectory() as directory:
            load._choose_folder(directory)
            previous = self.run_state.download_folder
            self.assertTrue(previous)
            missing = str(Path(directory) / "missing")
            load._choose_folder(missing)
            self.assertIn("unavailable", load.folder_warning.text())
            self.assertEqual(self.run_state.download_folder, previous)
            with patch.object(research_job.shutil, "disk_usage") as usage:
                usage.return_value.free = 1_999_999_999
                self.assertIn("2 GB", research_job.download_folder_error(previous))
                usage.assert_called_once_with(Path(directory))
            with patch.object(research_job.tempfile, "TemporaryFile", side_effect=PermissionError):
                self.assertIn("cannot write", research_job.download_folder_error(previous))
        with patch("photometry_app.ui.research_run.resources_ready", research_job.resources_ready):
            self.worker.start.click()
        self.assertFalse(self.run_state.active)
        self.assertIn("Download folder unavailable", self.run_state.stage)
        self.assertNotIn("claim", [action for action, _ in self.calls])

    def test_inflight_claim_keeps_its_folder_until_next_batch(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.worker.load._choose_folder(first)
            self.worker.start.click()
            self.worker.load._choose_folder(second)
            self.worker.load.space_limits["temporary"].setValue(7)
            self.reply("claim", self.lease)
            self.assertEqual(Path(self.run_state.job.download_folder), Path(first))
            self.assertEqual(self.run_state.job.limits.temporary, 2)
            self.run_state.job.done.emit(REPORT)
            self.reply("submit", dict(verdict="pending"))
            self.reply("claim", assignment(self.row["id"]))
            self.assertEqual(Path(self.run_state.job.download_folder), Path(second))
            self.assertEqual(self.run_state.job.limits.temporary, 7)
            self.assertNotIn("temporary", str(self.calls))
            self.assertNotIn("download_folder", str(self.calls))

    @unittest.skipUnless(os.name=="nt","Windows input and scheduling")
    def test_load_and_idle_boost(self):
        load=self.worker.load
        load.group.button(1).click()
        self.assertEqual(self.run_state.policy,(load.cap[1],1,1))
        load.group.button(0).click()
        self.launch()
        with patch("photometry_app.ui.research_controls.idle_seconds",return_value=999):
            self.run_state.tick()
            self.assertEqual(self.run_state.policy,(load.cap[0],0,0))
            load.boost.setChecked(True)
            self.assertEqual(self.run_state.policy,(load.max_cpu,2,2))
        with patch("photometry_app.ui.research_controls.idle_seconds",return_value=0):
            self.run_state.tick()
            self.assertEqual(self.run_state.policy,(load.cap[0],0,0))

    def test_pause_past_expiration_waits_until_resume(self):
        job=self.launch()
        self.worker.pause.click()
        self.run_state.due=-1
        self.run_state.tick()
        self.assertTrue(job.stopped)
        self.assertTrue(self.run_state.held)
        self.assertEqual(len(self.calls),3)
        self.worker.pause.click()
        self.run_state.tick()
        self.assertEqual(self.calls[-1][0],"claim")
        self.assertEqual(len(self.calls),4)

    def test_wait_for_followup_within_limits(self):
        self.worker.start.click()
        empty = dict(available=False, wait_for_followups=True)
        self.reply("claim", empty)
        self.assertTrue(self.run_state.active)
        self.assertIn("follow-up",self.worker.status.text())
        self.worker.pause.click()
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(len(self.calls), 3)
        self.worker.pause.click()
        self.run_state.tick()
        self.run_state.tick()
        self.assertEqual([k for k,_ in self.calls[2:]], ["claim","claim"])
        self.reply("claim",empty)
        self.run_state.deadline = -1
        self.run_state.tick()
        self.assertFalse(self.run_state.active)
        self.assertEqual(self.calls[-1][0],"catalog")

    def test_end_session_during_poll_returns_late_assignment_without_starting(self):
        self.worker.start.click()
        self.reply("claim", dict(available=False))
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(self.worker.stop.text(), "End session")
        self.worker.stop.click()
        self.assertFalse(self.run_state.checking_for_work)
        self.reply("claim", self.lease)
        self.assertIsNone(self.run_state.job)
        self.assertEqual(self.calls[-1], ("release", {"id": self.lease["id"]}))
        self.reply("release", dict(released=True))
        self.assertFalse(self.run_state.active)
        self.assertFalse(self.run_state.timer.isActive())
        self.assertIn("Session ended", self.worker.status.text())

    def test_stop_while_waiting_for_claim(self):
        self.worker.start.click()
        self.worker.stop.click()
        self.reply("claim", self.lease)
        self.assertEqual(self.calls[-1], ("release", {"id": self.lease["id"]}))
        self.assertIsNone(self.run_state.job)
        self.reply("release", dict(released=True))
        self.assertFalse(self.run_state.active)
        self.assertIn("returned", self.worker.status.text())

    def test_stop_during_submit_never_releases_or_claims_again(self):
        self.worker.batch_limit.setValue(2)
        job = self.launch()
        job.done.emit(REPORT)
        self.worker.stop.click()
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual([k for k, _ in self.calls[2:]], ["claim", "submit", "catalog"])
        self.assertIn("1 of 2", self.worker.detail.text())

    def test_bounded_loop_and_empty_queue(self):
        self.worker.batch_limit.setValue(3)
        job = self.launch()
        job.done.emit(REPORT)
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", dict(available=False))
        self.assertFalse(self.run_state.active)
        self.assertIn("No new batches", self.worker.status.text())
        self.assertTrue(self.worker.auto_check.isHidden())
        self.assertNotIn("automatically", self.worker.detail.text())
        self.assertTrue(self.worker.bar.isHidden())
        self.row["my_reports"] = 1
        other = campaign("Another search", joined=True)
        self.catalog["campaigns"].append(other)
        self.reply("catalog", self.catalog)
        self.worker.campaign.setCurrentIndex(self.worker.campaign.findData(other["id"]))
        self.assertNotIn("completed", self.worker.status.text())
        self.assertNotIn("submitted", self.worker.detail.text())
        self.worker.campaign.setCurrentIndex(self.worker.campaign.findData(self.row["id"]))
        self.worker.batch_limit.setValue(0)
        self.assertTrue(self.worker.start.isEnabled())
        self.worker.start.click()
        self.reply("claim", dict(available=False))
        self.assertIn("No new batches", self.worker.status.text())
        self.assertIn("automatically", self.worker.detail.text())
        self.assertIsNone(self.run_state.job)
        self.assertEqual(self.run_state.completed, 0)

    def test_time_limit_while_paused(self):
        job = self.launch()
        self.worker.pause.click()
        self.run_state.deadline = 0
        self.run_state.tick()
        self.assertTrue(job.stopped)
        self.assertEqual(self.calls[-1][0], "release")
        self.reply("release", dict(released=True))
        self.assertIn("time limit", self.worker.status.text())

    def test_expired_assignment_is_not_submitted(self):
        job = self.launch()
        self.run_state.due = -1
        job.done.emit(REPORT)
        self.assertIn("expired", self.worker.status.text())
        self.assertEqual([a for a, _ in self.calls[2:]], ["claim", "catalog"])

    def test_disconnect_cancels_local_processing(self):
        job = self.launch()
        self.connection.disconnected.emit("lost")
        self.assertTrue(job.stopped)
        self.assertFalse(self.worker.device.count())
        self.assertFalse(self.run_state.active)
        self.assertFalse(self.run_state.timer.isActive())
        self.assertFalse(self.panel.email.text())

    def test_stop_close_and_release(self):
        self.lease["diagnostics_version"] = 1
        job = self.launch()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            self.panel.close()
        self.assertFalse(job.stopped)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.panel.close()
        self.assertTrue(job.stopped)
        self.assertEqual(self.calls[-1][0], "release")
        self.assertNotIn("body", self.calls[-1][1])
        self.reply("release", dict(released=True))
        self.assertTrue(self.connection.closed)
        self.assertFalse(self.panel.isVisible())

    def test_register_device_and_return_interrupted_lease(self):
        p = self.panel
        p.refresh.click()
        self.reply("catalog", dict(self.catalog, devices=[]))
        self.assertTrue(self.worker.start.isEnabled())
        self.assertTrue(self.worker.add_device.isEnabled())
        self.assertIn("automatically", self.worker.detail.text())
        self.worker.load.advanced.click()
        self.assertTrue(self.worker.add_device.isVisible())
        with patch("photometry_app.ui.research_panel.QInputDialog.getText", return_value=("Desk", True)):
            self.worker.add_device.click()
        self.assertEqual(self.calls[-1], ("device", dict(body=dict(label="Desk"))))
        self.reply("device", self.device)
        self.reply("catalog", dict(self.catalog, leases=[dict(self.lease, device_id=self.device["id"],
                                                            batch_key="Batch 01")]))
        self.assertTrue(self.worker.start.isEnabled())
        self.assertTrue(self.worker.give_back.isVisible())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.worker.give_back.click()
        self.assertEqual(self.calls[-1], ("release", {"id": self.lease["id"]}))
        self.reply("release", {"released": True})
        self.assertEqual(self.calls[-1][0], "catalog")

    def test_failed_submit_requires_refresh(self):
        job = self.launch()
        job.done.emit(REPORT)
        self.reply("submit", {"error": "service"})
        self.assertEqual(self.calls[-1][0], "catalog")
        self.reply("catalog", {"error": "limited"})
        self.assertFalse(self.worker.start.isEnabled())
        self.assertTrue(self.panel.refresh.isEnabled())

    def test_same_device_blocked_in_second_window(self):
        self.launch()
        second = type(self.run_state)(self.panel)
        self.addCleanup(second.reset)
        requests = QSignalSpy(second.request)
        second.start(self.row["id"], self.device["id"], 1, 1, 60)
        self.assertFalse(second.active)
        self.assertEqual(requests.count(), 0)
        self.assertIn("another", second.stage)

    def test_invalid_manifest_returned_without_starting_analysis(self):
        self.worker.start.click()
        self.lease["manifest"]["url"] = "https://example.invalid"
        self.reply("claim", self.lease)
        self.assertIsNone(self.run_state.job)
        self.assertEqual(self.calls[-1][0], "release")

    def test_real_process_stop_while_held(self):
        with patch("photometry_app.ui.research_run.LocalJob", research_job.LocalJob), patch.dict(
                sys.modules, {"research_server": None, "research_server.ztf_work": None}):
            job = self.launch()
            scratch = Path(job._scratch.path())
            progress = QSignalSpy(job.progress)
            self.worker.pause.click()
            self.assertTrue(progress.wait(5000))
            self.assertTrue(self.run_state.held)
            self.worker.stop.click()
            self.assertFalse(scratch.exists())
            self.assertEqual(self.calls[-1][0], "release")
            self.reply("release", dict(released=True))
            self.assertFalse(self.run_state.active)

    def test_disk_full_during_download_returns_batch_and_cleans_up_before_close(self):
        with tempfile.TemporaryDirectory() as directory:
            downloads = Path(directory) / "images"
            downloads.mkdir()
            keep = downloads / "keep.txt"
            keep.write_bytes(b"personal")
            self.worker.load._choose_folder(str(downloads))
            child = Path(directory) / "offline.py"
            child.write_text(f"""
import errno, sys
from pathlib import Path
sys.path.insert(0, {str(research_job.SCRIPT.parent)!r})
sys.path.insert(1, {str(research_job.SCRIPT.parents[1])!r})
import panel_job, batch_compute
from tests.research_fixtures import synthetic_archive
from photometry_app.core import research_images
from photometry_app.core.research_storage import StorageLimits
original = batch_compute.compute
def full(self, folder, used, pending):
    if used:
        raise OSError(errno.ENOSPC, "Disk full")
def unexpected_retry(*args):
    raise AssertionError("Retried a full disk")
def compute(lease, **kwargs):
    StorageLimits.check_write = full
    research_images.time.sleep = unexpected_retry
    with synthetic_archive(lease["manifest"]):
        return original(lease, Path(__file__).parent / "results", **kwargs)
batch_compute.compute = compute
sys.exit(panel_job.run(sys.stdin, sys.stdout))
""", encoding="utf8")
            with patch("photometry_app.ui.research_storage.RESULTS", Path(directory) / "results"), \
                    patch.object(research_job, "SCRIPT", child), patch(
                    "photometry_app.ui.research_run.LocalJob", research_job.LocalJob):
                job = self.launch()
                receipt = job._scratch.record
                self.assertTrue(QSignalSpy(self.run_state.request).wait(20000))
                self.assertIn("Free space", self.run_state.reason)
                self.assertEqual(self.calls[-1], ("release", {"id": self.lease["id"]}))
                self.assertFalse(receipt.exists())
                self.assertEqual(list(downloads.iterdir()), [keep])
                results = Path(directory) / "results"
                self.assertTrue(all(p.name == ".archive-cache-v1" for p in results.iterdir()))
                self.assertFalse(list(results.rglob("*.part")))
                self.assertLessEqual(len(list(results.rglob("*.bin"))), 1)
                self.assertFalse(list(Path(directory).rglob("submission.json")))
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    self.panel.close()
                self.reply("release", dict(released=True))
                self.assertTrue(self.connection.closed)
                self.assertEqual(keep.read_bytes(), b"personal")

    def test_full_results_folder_returns_lease_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            self.worker.load._choose_folder(directory)
            self.worker.load.space_limits["results"].setValue(3)
            child = Path(directory) / "offline.py"
            child.write_text(f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(research_job.SCRIPT.parent)!r})
import panel_job, batch_compute as private_worker
from photometry_app.core import research_storage
research_storage.results_size = lambda folder: 3 * research_storage.GB
original = private_worker.compute
def check(lease, **kwargs):
    assert kwargs['storage'].results == 3
    return original(lease, Path(__file__).parent, **kwargs)
private_worker.compute = check
def offline(event, args):
    if event == 'socket.connect':
        raise AssertionError("No network in this test")
sys.addaudithook(offline)
sys.exit(panel_job.run(sys.stdin, sys.stdout))
""", encoding="utf8")
            with patch.object(research_job, "SCRIPT", child), patch(
                    "photometry_app.ui.research_run.LocalJob", research_job.LocalJob):
                self.launch()
                self.assertTrue(QSignalSpy(self.run_state.request).wait(20000))
                self.assertEqual(self.calls[-1][0], "release")
                self.reply("release", dict(released=True))
                self.assertFalse(self.run_state.active)
                self.assertIn("Saved results limit", self.run_state.stage)
                self.assertEqual(list(Path(directory).iterdir()), [child])

    def test_panel_through_real_analysis_and_submission(self):
        from photometry_app.ui import research_storage
        from PySide6.QtCore import QThreadPool
        self.lease.update(science_version=1, engine_version=research_job.ENGINE, asteroid_replay_version=1)
        with tempfile.TemporaryDirectory() as directory:
            downloads = Path(directory) / "CAst images Ω"
            downloads.mkdir()
            keep = downloads / "existing.txt"
            keep.write_text("keep", encoding="utf8")
            self.worker.load._choose_folder(str(downloads))
            file = Path(directory) / "synthetic.py"
            file.write_text(f"""
import sys
from pathlib import Path
def offline(event, args):
    if event == 'socket.connect':
        raise RuntimeError('Network forbidden in synthetic test')
sys.addaudithook(offline)
sys.path.insert(0, {str(research_job.SCRIPT.parent)!r})
sys.path.insert(1, {str(research_job.SCRIPT.parents[1])!r})
import panel_job, batch_compute as private_worker
from tests.research_fixtures import synthetic_archive
original = private_worker.compute
def synthetic(lease, **kwargs):
    with synthetic_archive(lease['manifest']) as search:
        analyse = search.analyse
        def check_paths(batch, output, paths, **options):
            assert all(p.is_file() and p.is_relative_to(Path(__file__).parent / "CAst images Ω") for p in paths)
            return analyse(batch, output, paths, **options)
        search.analyse = check_paths
        return original(lease, Path(__file__).parent, **kwargs)
private_worker.compute = synthetic
sys.exit(panel_job.run(sys.stdin, sys.stdout))
""", encoding="utf8")
            with patch.object(research_job, "SCRIPT", file), patch(
                    "photometry_app.ui.research_run.LocalJob", research_job.LocalJob):
                job = self.launch()
                self.assertEqual(Path(job._scratch.path()).parent, downloads)
                progress = QSignalSpy(job.progress)
                sent = QSignalSpy(self.run_state.request)
                self.assertTrue(sent.wait(30000))
                self.assertEqual(self.calls[-1][0], "submit", self.run_state.reason)
                report = self.calls[-1][1]["body"]["report"]
                self.assertEqual(report["coverage"], 0)
                self.assertEqual(report["science"]["version"], 1)
                self.assertEqual(len(report["science"]["hashes"]), 4)
                self.assertNotIn("manifest", report)
                self.assertGreater(progress.count(), 10)
                self.assertTrue((file.parent / self.lease["id"] / "evidence.json").is_file())
                self.assertEqual(list(downloads.iterdir()), [keep])
                self.assertEqual(keep.read_text(encoding="utf8"), "keep")
                self.assertEqual(report["replay"]["manifest"], self.lease["manifest"])
                with patch.object(research_storage, "RESULTS", file.parent):
                    self.reply("submit", dict(verdict="pending", report_sha256=research_job.nea_protocol.report_digest(report)))
                    self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
                    self.assertFalse((file.parent / self.lease["id"]).exists())
                self.assertEqual(self.run_state.completed, 1)

    def test_real_child_pause_then_resume(self):
        # Exercise the actual job protocol, CPU restriction and scratch cleanup.
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "offline.py"
            file.write_text(f"""
import os, sys, types
sys.path.insert(0, {str(research_job.SCRIPT.parent)!r})
import panel_job
def compute(lease, scratch, checkpoint, storage):
    assert os.environ['OMP_NUM_THREADS'] == '1'
    assert os.path.isdir(scratch)
    checkpoint('Offline test', 85)
    return {REPORT!r}
sys.modules['batch_compute'] = types.SimpleNamespace(compute=compute)
sys.exit(panel_job.run(sys.stdin, sys.stdout))
""", encoding="utf8")
            with patch.object(research_job, "SCRIPT", file):
                job = research_job.LocalJob(self.panel)
                progress, done = QSignalSpy(job.progress), QSignalSpy(job.done)
                job.start(self.lease, 1)
                scratch = Path(job._scratch.path())
                job.pause(True)
                self.assertTrue(progress.wait(5000))
                self.assertTrue(progress.at(0)[2])
                self.assertEqual(done.count(), 0)
                job.pause(False)
                self.assertTrue(done.wait(5000))
                self.assertEqual(done.at(0)[0], REPORT)
                self.assertFalse(scratch.exists())

    def test_mixed_solar_batch_releases_without_submitting_or_claiming_before_ack(self):
        from photometry_app.ui import research_run
        job = self.launch()
        message = research_job.worker_error(
            {"error": "MixedSolarDimensions"}, ("Downloading image 2 of 12", 7),
            "sol_stereo_a_cor2_20261220_0953_w05",
        )
        job.failed.emit(message)
        self.assertTrue(job.stopped)
        self.assertEqual(self.calls[-1][0], "release")
        self.assertFalse(self.run_state.next_claim)
        self.reply("release", dict(released=True))
        self.assertEqual(self.run_state._retry_delay, research_run.SKIP_RETRY_SECONDS)
        self.assertIn("different dimensions", self.worker.activity.log.toPlainText())
        self.assertEqual(self.run_state.completed, 0)
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", self.lease)
        self.run_state.finish_current()
        self.run_state.job.failed.emit(message)
        self.reply("release", dict(released=True))
        self.assertFalse(self.run_state.active)
        self.assertNotIn("submit", [action for action, _ in self.calls])

    def test_transient_archive_connection_error_retries_then_stops_after_limit(self):
        conn_err = research_job.worker_error(
            {"error": "ConnectionError", "location": "batch_compute:221"},
            ("Downloading image 1 of 11", 4),
            "sol_soho_c2_20250503_0307_w01",
        )
        # Three consecutive transient download failures release and schedule a retry without ending the session.
        job = self.launch()
        for attempt in range(1, 4):
            job.failed.emit(conn_err)
            self.assertEqual(self.calls[-1][0], "release")
            self.reply("release", dict(released=True))
            self.assertTrue(self.run_state.active)
            self.assertGreater(self.run_state.next_claim, 0)
            self.assertIn(f"({attempt}/3)", self.worker.activity.log.toPlainText())
            self.run_state.next_claim = -1
            self.run_state.tick()
            self.assertEqual(self.calls[-1][0], "claim")
            self.reply("claim", self.lease)
            job = self.run_state.job
        # A successful submission resets the transient counter.
        job.done.emit(REPORT)
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.run_state._transient_failures, 0)
        self.reply("claim", self.lease)
        job = self.run_state.job
        # After 3 retries without a success, the 4th consecutive failure stops cleanly with the retained message.
        for _ in range(3):
            job.failed.emit(conn_err)
            self.reply("release", dict(released=True))
            self.run_state.next_claim = -1
            self.run_state.tick()
            self.reply("claim", self.lease)
            job = self.run_state.job
        job.failed.emit(conn_err)
        self.reply("release", dict(released=True))
        self.assertFalse(self.run_state.active)
        self.assertIn("ConnectionError", self.worker.status.text())
        self.assertIn("Unfinished batch returned", self.worker.status.text())

    def test_stalled_batch_skips_to_new_batch_and_respects_pause(self):
        from photometry_app.ui import research_run

        job = self.launch()
        run = self.run_state
        # Download stall limit is 5 minutes; before that, ticking must not skip.
        job.progress.emit("Downloading image 1 of 11", 4, False)
        run._last_progress -= research_run.STALL_DOWNLOAD_SECONDS - 10
        run.tick()
        self.assertIs(run.job, job)
        # While paused, even a long elapsed duration must never trigger a stall skip.
        self.worker.pause.click()
        self.assertTrue(run.held)
        run._last_progress -= research_run.STALL_COMPUTE_SECONDS + 120
        run.tick()
        self.assertIs(run.job, job)
        # Resuming resets the stall timer cleanly.
        self.worker.pause.click()
        self.assertFalse(run.held)
        run.tick()
        self.assertIs(run.job, job)
        # Exceeding the download stall timeout kills the stuck job, releases, and claims a new batch.
        job.progress.emit("Downloading image 2 of 11", 8, False)
        run._last_progress -= research_run.STALL_DOWNLOAD_SECONDS + 5
        run.tick()
        self.assertTrue(job.stopped)
        self.assertIsNone(run.job)
        self.assertEqual(self.calls[-1][0], "release")
        self.reply("release", dict(released=True))
        self.assertTrue(run.active)
        self.assertGreater(run.next_claim, 0)
        self.assertIn("skipping to a new batch (1/3)", self.worker.activity.log.toPlainText())
        run.next_claim = -1
        run.tick()
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", self.lease)
        # Compute stage uses the longer 10-minute stall threshold.
        job2 = run.job
        job2.progress.emit("Running multi-velocity blind shift-and-stack", 68, False)
        run._last_progress -= research_run.STALL_DOWNLOAD_SECONDS + 30
        run.tick()
        self.assertIs(run.job, job2)
        run._last_progress -= research_run.STALL_COMPUTE_SECONDS
        run.tick()
        self.assertTrue(job2.stopped)
        self.assertEqual(self.calls[-1][0], "release")
        self.reply("release", dict(released=True))
        self.assertTrue(run.active)
        self.assertIn("(2/3)", self.worker.activity.log.toPlainText())

    def test_honest_worker_error_messages_for_server_timeout_and_outage(self):
        # Claim server timeout retries up to 3 times with backoff, then stops with an honest message (never blaming account).
        self.worker.start.click()
        for attempt in range(1, 4):
            self.reply("claim", {"error": "server_timeout"})
            self.assertTrue(self.run_state.active)
            self.assertGreater(self.run_state.next_claim, 0)
            self.assertIn(f"({attempt}/3)", self.worker.activity.log.toPlainText())
            self.assertNotIn("account", self.run_state.stage.lower())
            self.run_state.next_claim = -1
            self.run_state.tick()
            self.assertEqual(self.calls[-1][0], "claim")
        # 4th consecutive timeout stops cleanly with the honest full message and zero doubled phrasing.
        self.reply("claim", {"error": "server_timeout"})
        self.assertFalse(self.run_state.active)
        self.assertIn("server took too long to assign a batch", self.run_state.stage.lower())
        self.assertNotIn("account", self.run_state.stage.lower())
        self.assertEqual(self.run_state.stage.lower().count("retrying"), 0)

        # A successful claim resets the claim-retry counter; generic 5xx stops cleanly after 3 retries.
        self.reply("catalog", self.catalog)
        self.worker.start.click()
        self.reply("claim", {"error": "service"})
        self.assertTrue(self.run_state.active)
        self.assertEqual(self.run_state._claim_retries, 1)
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.reply("claim", self.lease)
        self.assertEqual(self.run_state._claim_retries, 0)

        # Submit timeout STILL never auto-retries (unconfirmed write safety) and tells the user to check My research once.
        job = self.run_state.job
        job.done.emit(REPORT)
        self.reply("submit", {"error": "server_timeout"})
        self.assertFalse(self.run_state.active)
        self.assertIn("my research", self.run_state.stage.lower())
        self.assertNotIn("account", self.run_state.stage.lower())
        self.assertEqual(self.run_state.stage.lower().count("before retrying"), 1)

    def test_single_batch_analysis_error_skips_to_next_batch_and_local_errors_still_stop(self):
        # A real per-batch report/analysis ValueError puts the batch on cooldown and moves on (up to 3 in a row).
        job = self.launch()
        unit1 = str(uuid4())
        self.run_state._unit_id = unit1
        self.run_state.scheduling_enabled = True
        job.failure_event = {"error": "ValueError", "location": "tess_work:34"}
        job.failed.emit("CAst saved the measurements, but could not prepare a valid TESS report.")
        self.assertEqual(self.calls[-1][0], "release")
        self.reply("release", dict(released=True))
        self.assertTrue(self.run_state.active)
        self.assertIn(unit1, self.run_state._avoid)
        self.assertIn("Batch analysis failed · skipping to a new batch in 15s (1/3)", self.worker.activity.log.toPlainText())
        # Moving to the next batch and submitting resets the consecutive counter.
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", self.lease)
        self.run_state.job.done.emit(REPORT)
        self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.run_state._transient_failures, 0)

        # True local machine / installation errors (e.g. out of RAM or missing module) STILL stop immediately.
        self.reply("claim", self.lease)
        job2 = self.run_state.job
        job2.failure_event = {"error": "MemoryError"}
        job2.failed.emit("Not enough memory to finish this batch.")
        self.reply("release", dict(released=True))
        self.assertFalse(self.run_state.active)
        self.assertIn("Not enough memory", self.worker.status.text())
