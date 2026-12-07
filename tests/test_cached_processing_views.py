from datetime import datetime, timezone
from threading import Event
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from photometry_app.core.models import CatalogStar, FieldCatalog, LightCurvePoint, LightCurveSeries, PhotometryMeasurement, ProcessingReport
from photometry_app.ui.processing_views import MeasurementViewFilter
from photometry_app.ui.workers import CachedProcessingReportWorker


@pytest.mark.parametrize("cancel", [False, True])
def test_cache_preparation_services_gui_events(tmp_path, cancel):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "exposure.fit"
    t = datetime(2026, 12, 1, tzinfo=timezone.utc)
    star = CatalogStar("vsx", "1", "Target", 31., 47., 12., True)
    row = PhotometryMeasurement("1", "Target", "vsx", "field", path, t, "L", 31., 47.,
                                1., 1., 100., 1., -5., 12., True, False)
    series = LightCurveSeries("field", "1", "Target", "L", [LightCurvePoint(t, path, 12., -5., 100., 1.)])
    report = ProcessingReport("field", 1, 1, FieldCatalog(31., 47., 1., variable_stars=[star]),
                              measurements=[row], light_curves=[series])
    store = Mock()
    started, release = Event(), Event()

    def load_model(mode):
        started.set()
        assert release.wait(5), "Qt did not dispatch the timer while preparing Source Results"
        return None

    store.load_predictor.side_effect = load_model
    worker = CachedProcessingReportWorker(tmp_path, "field", training_store=store, include_measurements=True,
                                          view_filter=MeasurementViewFilter("", "", False, None))
    worker._pipeline.load_cached_processing_report = Mock(return_value=(report, "Cache hit"))
    results, errors, stages = [], [], []
    worker.cache_loaded.connect(results.append)
    worker.view_failed.connect(errors.append)
    worker.view_progress.connect(lambda stage, detail: stages.append((stage, detail)))
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    timer = QTimer()

    def heartbeat():
        if started.is_set():
            if cancel:
                worker.request_cancel()
            release.set()
            timer.stop()

    timer.timeout.connect(heartbeat)
    timer.start(5)
    worker.start()
    loop.exec()
    timer.stop()
    worker.wait()
    app.processEvents()
    if cancel:
        assert not results
        assert errors and "cancel" in errors[0]
        return
    assert not errors
    restored, note, views = results[0]
    assert restored is report and note == "Cache hit"
    assert views.file_rows == [(path.name, "L", "1", "1", "0", "-")]
    assert views.ordered_rows == [row]
    assert views.index.entries == [star] and views.count == 1 and views.curves[0].points == series.points
    assert {s for s, _ in stages} == {"Restoring saved fits", "Indexing measurements", "Preparing File Results",
                                      "Preparing Source Results", "Filtering measurements", "Preparing light curves",
                                      "Sorting measurement rows"}
