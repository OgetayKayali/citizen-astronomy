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

    def test_time_and_batch_limits_in_progress(self):
        self.worker.batch_limit.setValue(2)
        self.worker.minutes.setValue(10)
        self.launch()
        self.assertIn("Batch 1 of 2", self.worker.detail.text())
        self.assertIn("Run remaining", self.worker.timing.text())
        self.assertNotIn("Continuous", self.worker.timing.text())

    def test_default_continuous_and_empty_polling(self):
        job = self.launch()
        self.assertEqual(self.run_state.limit, 0)
        self.assertEqual(self.run_state.deadline, float("inf"))
        job.done.emit(REPORT)
        with patch("photometry_app.ui.research_run.monotonic", return_value=self.run_state.batch_started+286):
            self.reply("submit", dict(verdict="pending"))
        self.assertEqual(self.calls[-1][0], "claim")
        self.reply("claim", dict(available=False))
        self.assertTrue(self.run_state.active)
        self.assertIn("4m 46s",self.worker.timing.text())
        self.assertIn("4m 46s",self.panel.tray.note.text())
        self.assertIn("No images",self.worker.detail.text())
        self.assertFalse(self.worker.bar.isVisible())
        self.worker.pause.click()
        self.run_state.next_claim = -1
        self.run_state.tick()
        self.assertEqual(self.calls[-1][0], "claim")
        self.worker.stop.click()
        self.assertFalse(self.run_state.active)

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
        self.assertIn("No batches", self.worker.status.text())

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
        job = self.launch()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            self.panel.close()
        self.assertFalse(job.stopped)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.panel.close()
        self.assertTrue(job.stopped)
        self.assertEqual(self.calls[-1][0], "release")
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
                self.assertEqual(list((Path(directory) / "results").iterdir()), [])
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
        self.lease["science_version"] = 1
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
                self.reply("submit", dict(verdict="pending"))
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
