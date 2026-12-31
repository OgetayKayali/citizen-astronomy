"""Only disposable local worker files. No network or real maintenance records."""
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEventLoop, QFileDevice, QSaveFile, QSettings, QTimer
from PySide6.QtWidgets import QApplication

from photometry_app.core.research_storage import (
    GB, INCOMPLETE, FreeSpaceLow, PendingCleanup, ResultsLimitReached, StorageLimits,
    TemporaryLimitReached, prepare_results, results_size,
)
from photometry_app.ui import research_job, research_storage as storage
from photometry_app.ui.research_controls import LoadControls
from photometry_app.ui.research_run import WorkerRun


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.registry = self.root / "receipts"
        self.enterContext(patch.object(storage, "registry", return_value=self.registry))
        self.results = self.root / "results"
        self.enterContext(patch.object(storage, "RESULTS", self.results))
        self.evidence = self.results / str(uuid4()) / "evidence.json"
        self.evidence.parent.mkdir(parents=True)
        self.evidence.write_bytes(b"saved")

    def batch(self):
        batch = storage.Scratch(self.root)
        self.addCleanup(batch.owner.unlock)
        image = batch.folder / "cast-fields-q13_xd02" / "frame_0.fits"
        image.parent.mkdir()
        image.write_bytes(b"download")
        return batch, image

    def test_startup_recovers_dead_process_in_previous_folder(self):
        old = self.root / "old downloads"
        old.mkdir()
        code = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from photometry_app.ui import research_storage as storage
from photometry_app.core.research_storage import prepare_results
storage.registry = lambda: Path(sys.argv[2])
job = storage.Scratch(sys.argv[3], sys.argv[5])
out = Path(sys.argv[4]) / sys.argv[5]
prepare_results(out, job.path())
(out / "candidates").mkdir()
(out / "candidates" / "tic_123.npz").write_bytes(b"unfinished")
(out / "evidence.part").write_bytes(b"partial")
(job.folder / "policy.json.A8fDs3").write_bytes(b"interrupted")
images = job.folder / "cast-fields-12345abc"
images.mkdir()
(images / "frame_1.fz").write_bytes(b"partial")
os._exit(0)  # No destructors, cleanup handlers or explicit unlock.
"""
        assignment = str(uuid4())
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]),
                        str(self.registry), str(old), str(self.results), assignment], check=True, timeout=15)
        self.assertEqual(storage.inspect_storage().temporary, 18)
        self.assertTrue((self.results / assignment / "evidence.part").exists())
        storage.cleanup_on_startup()
        self.assertFalse((self.results / assignment).exists())
        self.assertEqual(list(old.iterdir()), [])
        self.assertEqual(list(self.registry.iterdir()), [])
        self.assertEqual(self.evidence.read_bytes(), b"saved")

    def test_results_cleanup_requires_ownership_and_protects_committed_evidence(self):
        for committed in (False, True):
            dest = self.results / str(uuid4())
            batch = storage.Scratch(self.root, dest.name)
            self.addCleanup(batch.owner.unlock)
            prepare_results(dest, batch.path())
            with self.assertRaises(PendingCleanup):
                prepare_results(dest, batch.path())
            if committed:
                (dest / "evidence.json").write_bytes(b"completed")
            stamp = dest / "nea_001.npz"
            stamp.write_bytes(b"measurement")
            partial = dest / "submission.part"
            partial.write_bytes(b"partial")
            storage.cleanup_on_startup()
            self.assertTrue(partial.exists())
            self.assertTrue(batch.remove())
            self.assertFalse(partial.exists())
            self.assertEqual(stamp.exists(), committed)
            self.assertFalse((dest / INCOMPLETE).exists())
            if committed:
                self.assertEqual((dest / "evidence.json").read_bytes(), b"completed")

    def test_unrecognized_output_does_not_block_download_cleanup_or_erase_user_files(self):
        dest = self.results / str(uuid4())
        batch = storage.Scratch(self.root, dest.name)
        self.addCleanup(batch.owner.unlock)
        prepare_results(dest, batch.path())
        keep = dest / "personal.txt"
        keep.write_bytes(b"keep")
        self.assertFalse(batch.remove())
        self.assertFalse(batch.folder.exists())
        self.assertTrue(batch.record.exists())
        storage.cleanup_on_startup()
        self.assertEqual(keep.read_bytes(), b"keep")
        keep.unlink()
        (dest / INCOMPLETE).write_text("0" * 32)
        storage.cleanup_on_startup()
        self.assertTrue(dest.is_dir())
        (dest / INCOMPLETE).write_text(batch.record.stem)
        storage.cleanup_on_startup()
        self.assertFalse(dest.exists())
        self.assertFalse(batch.record.exists())

    def test_cleanup_needs_matching_report_and_verified_worker_layout(self):
        solar = research_job.solar_protocol
        engine = solar.SOLAR_ENGINE
        folder = self.evidence.parent
        unit = dict(id="sol_soho_c2_20250503_1600_w01", instrument="soho_c2",
                    frames=[[f"250503/{22987900+i}", 2460799.1+i*.01, 25.] for i in range(8)])
        hashes = [f"{i:064x}" for i in range(8)]
        result = dict(id=unit["id"], instrument="soho_c2", engine=engine, observatory="SOHO",
                      candidates=[], hashes=hashes, backend="cpu", grid_hash="a"*16, coarse_factor=2,
                      coverage=1, n_velocities=1000, quality_shuffled=0, raw_shuffled=0,
                      epoch_start_jd=2460799.1, epoch_end_jd=2460799.17, center_ra_deg=36.,
                      center_dec_deg=12., scale_as=12., common_valid_frac=.8, star_subtracted=True)
        report = solar.build_solar_report(result, folder.name)
        record = dict(manifest=unit, result=result, engine=engine,
                      sha256={f"frame_{i}.fits": h for i,h in enumerate(hashes)})
        self.evidence.write_text(json.dumps(record))
        cache = dict(report=report, fingerprint=hashlib.sha256(json.dumps(unit, sort_keys=True).encode()).hexdigest())
        (folder / "submission.json").write_text(json.dumps(cache))
        row = dict(id=folder.name, engine_version=engine, batch_key=unit["id"], verdict="pending",
                   tracks=0, unmatched=0, coverage=1)
        self.assertFalse(storage.discard_confirmed(folder.name, engine))
        self.assertFalse(storage.discard_confirmed(folder.name, engine, sent_report=dict(report, shuffled=1),
                                                   manifest=unit))
        storage.reconcile_history([{}, dict(row, verdict="rejected"), dict(row, tracks=1),
                                   dict(row, batch_key="other"), dict(row, id="../other")])
        self.assertTrue(self.evidence.exists())
        for name in ("personal.txt", INCOMPLETE, "submission.part"):
            extra = folder / name
            extra.write_text("keep")
            storage.reconcile_history([row])
            self.assertTrue(self.evidence.exists())
            extra.unlink()
        self.evidence.write_text(json.dumps(dict(record, sha256={})))
        storage.reconcile_history([row])
        self.assertTrue(self.evidence.exists())
        self.evidence.write_text(json.dumps(record))
        storage.reconcile_history([row])
        self.assertFalse(folder.exists())

    def test_both_processes_must_release_locks(self):
        job, image = self.batch()
        self.assertEqual(storage.inspect_storage(clear=True).busy, 1)
        lock = storage._lock(job.record.with_suffix(".child.lock"))
        self.addCleanup(lock.unlock)
        job.owner.unlock()
        storage.cleanup_on_startup()
        self.assertTrue(image.is_file())
        lock.unlock()
        self.assertEqual(storage.inspect_storage(clear=True).cleared, 8)
        self.assertFalse(job.folder.exists())

    def test_unverified_folders_and_unexpected_files_survive(self):
        fake = self.root / ("cast-research-" + uuid4().hex)
        fake.mkdir()
        (fake / "personal.txt").write_text("safe")
        job, image = self.batch()
        job.owner.unlock()
        other = image.parent / "unrelated.fits"
        other.write_bytes(b"keep")
        self.assertEqual(storage.inspect_storage(clear=True).skipped, 1)
        self.assertEqual(other.read_bytes(), b"keep")
        other.unlink()
        (job.folder / storage.MARKER).write_text("0" * 32)
        self.assertEqual(storage.inspect_storage(clear=True).skipped, 1)
        self.assertTrue(image.exists())
        self.assertTrue((fake / "personal.txt").exists())

    def test_failed_cleanup_can_be_retried(self):
        job, image = self.batch()
        job.owner.unlock()
        with patch.object(Path, "unlink", side_effect=PermissionError):
            self.assertEqual(storage.inspect_storage(clear=True).skipped, 1)
        self.assertTrue(image.is_file())
        self.assertTrue(job.record.is_file())
        storage.cleanup_on_startup()
        self.assertFalse(job.folder.exists())

    def test_owner_can_clean_without_new_writes_on_a_full_drive(self):
        job, image = self.batch()
        with patch.object(storage, "_lock", side_effect=OSError(errno.ENOSPC, "Disk full")) as lock:
            job.remove()
        lock.assert_not_called()
        self.assertFalse(image.exists())
        self.assertFalse(job.folder.exists())
        self.assertFalse(job.record.exists())
        self.assertFalse(job.owner.isLocked())
        self.assertEqual(self.evidence.read_bytes(), b"saved")

    def test_owner_respects_live_child_and_startup_can_retry(self):
        job, image = self.batch()
        lock = storage._lock(job.record.with_suffix(".child.lock"))
        self.addCleanup(lock.unlock)
        job.remove()
        self.assertTrue(image.is_file())
        self.assertTrue(job.record.is_file())
        lock.unlock()
        storage.cleanup_on_startup()
        self.assertFalse(job.folder.exists())

    def test_full_drive_during_policy_update_discards_temporary_file_before_cleanup(self):
        class ShortWrite(QSaveFile):
            def write(self, data):
                return super().write(data[:1])

            def error(self):
                return QFileDevice.FileError.ResourceError

        job = research_job.LocalJob(None)
        batch, _ = self.batch()
        job._scratch = batch
        errors = []
        job.failed.connect(errors.append)
        with patch.object(research_job, "QSaveFile", ShortWrite):
            job.set_policy((1, 0, 0))
        self.assertEqual(errors, [research_job.LOW_SPACE])
        self.assertFalse(batch.folder.exists())
        self.assertFalse(batch.record.exists())

    def test_full_results_drive_does_not_replace_evidence_or_leave_partial_json(self):
        from photometry_app.core.research_images import write_json
        with patch("shutil.disk_usage") as disk:
            disk.return_value.free = 2 * GB + 1
            with self.assertRaises(FreeSpaceLow):
                write_json(self.evidence, {"new": 1}, storage=StorageLimits())
        partial = self.evidence.with_suffix(".part")
        with patch.object(Path, "replace", side_effect=OSError(errno.ENOSPC, "Disk full")):
            with self.assertRaises(OSError):
                write_json(self.evidence, {"new": 1})
        self.assertFalse(partial.exists())
        self.assertEqual(self.evidence.read_bytes(), b"saved")

    def test_limits_check_pending_write_and_never_evict_results(self):
        limits = StorageLimits(1, 3, 5)
        with patch("shutil.disk_usage") as disk:
            disk.return_value.free = 3 * GB + 100
            limits.check_write(self.root, GB - 100, 100)
            with self.assertRaises(TemporaryLimitReached):
                limits.check_write(self.root, GB - 99, 100)
            with self.assertRaises(FreeSpaceLow):
                limits.check_write(self.root, 0, 101)
        self.assertEqual(results_size(self.results), 5)
        with patch("photometry_app.core.research_storage.results_size", return_value=5 * GB):
            with self.assertRaises(ResultsLimitReached):
                limits.check_results(self.results)
        self.assertEqual(self.evidence.read_bytes(), b"saved")

    def test_advanced_usage_clear_and_persistence(self):
        store = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("photometry_app.ui.research_controls.QSettings", return_value=store))
        self.enterContext(patch.object(storage, "results_size", return_value=5))
        run = WorkerRun(None)
        job, image = self.batch()
        job.owner.unlock()
        active, keep = self.batch()
        controls = LoadControls(run, True)
        self.addCleanup(controls.close)
        def wait_for_scan():
            loop = QEventLoop()
            controls._scan.finished.connect(loop.quit)
            QTimer.singleShot(5000, loop.quit)
            loop.exec()
            self.assertIsNone(controls._scan)

        controls.show()
        controls.advanced.click()
        wait_for_scan()
        self.assertIn("16 B", controls.disk_usage.text())
        self.assertIn("5 B", controls.disk_usage.text())
        controls.clear_temp.click()
        wait_for_scan()
        self.assertIn("Cleared 8 B", controls.cleanup_status.text())
        self.assertIn("8 B", controls.disk_usage.text())
        self.assertTrue(keep.is_file())
        self.assertFalse(image.exists())
        self.assertTrue(self.evidence.is_file())
        for key, value in (("temporary", 3), ("reserve", 4), ("results", 8)):
            controls.space_limits[key].setValue(value)
        self.assertIn("7 GB free", controls.storage_summary.text())
        restored = LoadControls(WorkerRun(None), True)
        self.assertEqual(restored.run.storage, StorageLimits(3, 4, 8))

    def test_solar_preview_cleanup_removes_interrupted_previews_and_protects_unknown_files(self):
        dest = self.results / str(uuid4())
        batch = storage.Scratch(self.root, dest.name)
        self.addCleanup(batch.owner.unlock)
        prepare_results(dest, batch.path())
        preview = dest / "preview"
        blink = preview / "blink"
        blink.mkdir(parents=True)
        (preview / "field.png").write_bytes(b"png")
        (preview / "candidate.png").write_bytes(b"png")
        (blink / "frame_00.png").write_bytes(b"png")
        (blink / "frame_01.png").write_bytes(b"png")
        # Unknown files inside preview must still block cleanup rather than deleting user files.
        extra = preview / "notes.txt"
        extra.write_bytes(b"keep")
        self.assertFalse(batch.remove())
        self.assertEqual(extra.read_bytes(), b"keep")
        self.assertFalse(batch.folder.exists())
        self.assertTrue(batch.record.exists())
        extra.unlink()
        batch.owner.unlock()
        # Next startup (or Clear temporary files) finishes cleaning the leftover preview tree and receipt.
        storage.cleanup_on_startup()
        self.assertFalse(dest.exists())
        self.assertFalse(batch.record.exists())

    def test_local_result_ids_and_receipt_reconcile_for_tess_and_solar(self):
        tess = research_job.tess_protocol
        codec = research_job.nea_protocol
        aid = str(uuid4())
        folder = self.results / aid
        folder.mkdir(parents=True)
        tile_hash = "b" * 64
        unit = dict(
            id="tess_s0055_c4_d1_x0000_y0000", sector=55, camera=4, ccd=1, part="",
            x0=0, x1=32, y0=0, y1=32, ra=10.0, dec=-20.0,
            stars=[
                [123456, 10.0, -20.0, 11.0, 1.0, 5800, 0.05, 1],
                [123457, 10.01, -20.01, 11.5, 1.0, 5600, 0.02, 0],
                [123458, 10.02, -20.02, 12.0, 1.0, 5400, 0.01, 0],
            ],
        )
        result = dict(
            id=unit["id"], engine=tess.TESS_ENGINE, tile_sha256=tile_hash,
            sector=55, camera=4, ccd=1, n_cadences_total=100, n_cadences_good=98,
            span_days=25.0, stars_catalog=3, stars_measured=3,
            median_red_ppm=120.0, jitter_rms_px=0.05, inverted_hits=0, candidates=[],
        )
        report = dict(
            coverage=3, tracks=0, unmatched=0, shuffled=0, sample=[],
            science=dict(
                version=3, engine=tess.TESS_ENGINE, tile_sha256=tile_hash,
                sector=55, camera=4, ccd=1, n_cadences_total=100, n_cadences_good=98,
                span_days=25.0, stars_catalog=3, stars_measured=3,
                median_red_ppm=120.0, jitter_rms_px=0.05, inverted_hits=0, candidates=[],
            ),
        )
        record = dict(manifest=unit, result=result, engine=tess.TESS_ENGINE, sha256={"tile": tile_hash})
        (folder / "evidence.json").write_text(json.dumps(record))
        cache = dict(report=report, fingerprint=hashlib.sha256(json.dumps(unit, sort_keys=True).encode()).hexdigest())
        (folder / "submission.json").write_text(json.dumps(cache))
        # Incomplete and non-UUID folders must never be listed.
        incomplete = self.results / str(uuid4())
        incomplete.mkdir()
        (incomplete / "evidence.json").write_text("{}")
        (incomplete / "submission.json").write_text("{}")
        (incomplete / INCOMPLETE).write_text("0" * 32)
        (self.results / "not-a-uuid").mkdir()

        self.assertEqual(storage.local_result_ids(self.results), [aid])
        row = dict(
            id=aid, engine_version=tess.TESS_ENGINE, batch_key=unit["id"],
            verdict="accepted", tracks=0, unmatched=0, coverage=3,
        )
        # Without cryptographic receipt, TESS diff (no assignment in science) stays protected.
        self.assertEqual(storage.reconcile_history([row]), 0)
        self.assertTrue(folder.exists())
        # Wrong receipt must not delete.
        self.assertEqual(storage.reconcile_history([dict(row, report_sha256="0" * 64)]), 0)
        self.assertTrue(folder.exists())
        # Exact server receipt cleans the confirmed folder cleanly.
        digest = codec.report_digest(report)
        self.assertEqual(storage.reconcile_history([dict(row, report_sha256=digest)]), 1)
        self.assertFalse(folder.exists())
