"""Only disposable local worker files. No network or real maintenance records."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication

from photometry_app.core.research_storage import (
    GB, FreeSpaceLow, ResultsLimitReached, StorageLimits, TemporaryLimitReached, results_size,
)
from photometry_app.ui import research_storage as storage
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
storage.registry = lambda: Path(sys.argv[2])
job = storage.Scratch(sys.argv[3])
images = job.folder / "cast-fields-12345abc"
images.mkdir()
(images / "frame_1.fz").write_bytes(b"partial")
os._exit(0)  # No destructors, cleanup handlers or explicit unlock.
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]),
                        str(self.registry), str(old)], check=True, timeout=15)
        self.assertEqual(storage.inspect_storage().temporary, 7)
        storage.cleanup_on_startup()
        self.assertEqual(list(old.iterdir()), [])
        self.assertEqual(list(self.registry.iterdir()), [])
        self.assertEqual(self.evidence.read_bytes(), b"saved")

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
        restored = LoadControls(WorkerRun(None), True)
        self.assertEqual(restored.run.storage, StorageLimits(3, 4, 8))
