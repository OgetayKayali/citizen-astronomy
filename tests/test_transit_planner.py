from datetime import UTC, date, datetime
from dataclasses import replace
from unittest.mock import Mock
import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from photometry_app.core import transit_planner as planner
from photometry_app.core.transit_catalog import DATA, _sky_catalog
from photometry_app.ui.variable_ephemeris_dialog import VariableEphemerisDialog


@pytest.fixture
def site(monkeypatch, tmp_path):
    path = DATA / "exoclock_transits.json"
    rows, coords, stamp = _sky_catalog(path, path.stat().st_mtime_ns)
    index = next(i for i, row in enumerate(rows) if row["name"] == "HAT-P-12b")
    monkeypatch.setattr(planner, "transit_catalog",
                        lambda cache: ([rows[index]], coords[[index]], stamp))
    return dict(cache_dir=tmp_path, latitude_deg=31.55, longitude_deg=55,
                timezone_name="Asia/Dubai", elevation_m=400, min_altitude_deg=15)


def test_known_event_timing_depth_and_site_visibility(site):
    options = dict(first_date=date(2026, 3, 18), nights=1, now=datetime(2026, 3, 1, tzinfo=UTC))
    events, _ = planner.plan_transits(**site, **options)
    event, = events
    assert event.full and event.mid.astimezone(UTC).strftime("%Y-%m-%d %H:%M") == "2026-03-18 22:01"
    assert event.visible_start.day == 19  # After midnight on the selected observing night.
    assert event.dip_percent == pytest.approx(2.51, abs=.01)
    assert event.min_aperture_mm == pytest.approx(151.9, abs=.1)
    assert event.ra_deg == pytest.approx(209.389445, abs=.00001)
    assert event.dec_deg == pytest.approx(43.493501, abs=.00001)
    assert 0 < event.timing_error_min < 1
    texas = dict(site, longitude_deg=-99.38, timezone_name="America/Chicago")
    assert not planner.plan_transits(**texas, **options)[0]


def test_upcoming_only_and_ongoing_transit(site):
    # 02:15 local on the 19th, with the transit already underway.
    now = datetime(2026, 3, 18, 22, 15, tzinfo=UTC)
    events, _ = planner.plan_transits(**site, first_date=date(2026, 3, 19), nights=1, now=now)
    event, = events
    assert not event.full and event.visible_start == now and event.visible_end == event.end
    assert not planner.plan_transits(**site, first_date=date(2026, 3, 19), nights=1,
                                     now=datetime(2026, 3, 19, 0, tzinfo=UTC))[0]


def test_visibility_limits_can_cross_inside_same_sample():
    # Star rises above its altitude limit before the sky brightens.
    times = np.array([0, 300])
    assert planner._visible_spans(times, [-1, 3], [3, -1]) == [(75, 225)]
    assert not planner._visible_spans(times, [-3, 1], [1, -3])


def test_missing_location_and_polar_day(site):
    options = dict(first_date=date(2026, 6, 21), nights=7, now=datetime(2026, 6, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="observing latitude"):
        planner.plan_transits(**dict(site, latitude_deg=None), **options)
    assert not planner.plan_transits(**dict(site, latitude_deg=80), **options)[0]


def test_planner_tab_lists_events_and_compares_gear(site, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(VariableEphemerisDialog, "_start_site_schedule_worker", lambda self: None)
    dialog = VariableEphemerisDialog(**site, telescope_aperture_mm=80)
    try:
        panel = dialog._transit_planner
        panel.date.blockSignals(True)
        panel.date.setDate(date(2026, 3, 18))
        panel.date.blockSignals(False)
        dialog._mode_tabs.setCurrentWidget(panel)
        deadline = time.monotonic() + 12
        while panel.stamp is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.015)
        assert panel.table.rowCount() == 1, panel.status.text()
        assert [panel.table.horizontalHeaderItem(i).text() for i in (5, 6, 7)] == [
            "V mag", "RA / Dec (J2000)", "Suggested telescope diameter"]
        assert panel.table.item(0, 6).text().split() == ["13:57:33.4668", "+43:29:36.602"]
        assert "152 mm" in panel.gear.text() and "80 mm" in panel.gear.text()
        assert panel.name.text() == "HAT-P-12b"
        assert panel.timeline.transit == panel.visible_events[0]
        panel.scatter.setValue(1.0)
        assert "2.51×" in panel.detail.text()
        panel.filter.setCurrentIndex(2)
        assert panel.table.rowCount() == 0 and "this filter" in panel.status.text()
        assert panel.inspector.isHidden()
        panel.atlas_button.click()
        assert dialog.atlas_target is None
        panel.filter.setCurrentIndex(0)
        assert panel.table.rowCount() == 1
        original = panel._selected_event()
        deeper = replace(original, name="Deeper target", depth_mmag=120.,
                         coordinates="01:00:00  -05:00:00", ra_deg=15., dec_deg=-5.)
        panel.events = [original, deeper]
        panel._display_events()
        panel.table.sortItems(3, Qt.SortOrder.DescendingOrder)
        assert panel.table.item(0, 0).text() == deeper.name
        panel.table.selectRow(0)
        assert panel.timeline.transit == deeper
        assert panel.name.text() == deeper.name
        clipboard = Mock()
        monkeypatch.setattr(QApplication, "clipboard", lambda: clipboard)
        panel.copy_button.click()
        clipboard.setText.assert_called_once_with(deeper.coordinates)
        panel.filter.setCurrentIndex(1)
        assert panel._selected_event() == deeper
        panel.atlas_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted
        target = dialog.atlas_target
        assert (target.name, target.ra_deg, target.dec_deg) == (deeper.name, deeper.ra_deg, deeper.dec_deg)
        assert target.catalog == "ExoClock" and target.magnitude == deeper.magnitude
    finally:
        dialog.reject()
        app.processEvents()
