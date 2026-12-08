from datetime import UTC, date, datetime, timedelta
import math
from zoneinfo import ZoneInfo

from astropy.utils import iers
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.variable_ephemeris import TonightScheduleSample
from photometry_app.ui.sky_atlas_object_card import ObjectNightPanel, _highest_point, _reading, _track, horizon_events, object_names


@pytest.mark.parametrize(("name", "aliases", "kind", "title", "identifiers"), [
    ("Vega", ("Alpha Lyrae", "α Lyr", "HD 172167", "hd 172167"), "Star",
     "Vega (α Lyr)", ("HD 172167",)),
    ("Arcturus", ("Alpha Boötis", "α Boo"), "Star", "Arcturus (α Boo)", ()),
    ("Theta1 Orionis C", ("θ1 Ori C", "HIP 26221"), "Star", "θ1 Ori C", ("HIP 26221",)),
    ("α CMa", ("Alpha Canis Majoris", "HIP 32349"), "Star", "α CMa", ("HIP 32349",)),
    ("Carina Nebula", ("Eta Carinae Nebula",), "Nebula", "Carina Nebula", ("Eta Carinae Nebula",)),
])
def test_card_keeps_identifiers_separate_from_bayer_name(name, aliases, kind, title, identifiers):
    obj = SkyAtlasObject(name, kind, 0, 0, None, "Test", aliases)
    assert object_names(obj) == (title, identifiers)


def test_horizon_crossings_interpolate_times():
    start = datetime(2026, 6, 1, 12, tzinfo=UTC)
    samples = tuple(
        TonightScheduleSample(local=start + timedelta(minutes=5 * i), sun_altitude_deg=-20, star_altitude_deg=alt)
        for i, alt in enumerate((-1, 4, -1))
    )
    assert horizon_events(samples) == ([start + timedelta(minutes=1)], [start + timedelta(minutes=9)])


@pytest.mark.parametrize(("dec", "above"), [(89, True), (-89, False)])
def test_polar_targets_on_a_clock_change_night(dec, above):
    with iers.conf.set_temp("auto_download", False):
        samples = _track((date(2026, 3, 7), "America/New_York", 45, -74, 0, 0, dec, None))
    assert samples[-1].local - samples[0].local == timedelta(hours=23)
    assert all((sample.star_altitude_deg > 0) == above for sample in samples)
    assert horizon_events(samples) == ([], [])


@pytest.mark.parametrize("peak_minute", (2, 7, 14))
def test_peak_can_fall_between_samples_including_the_end_intervals(peak_minute):
    start = datetime(2026, 10, 1, 12, tzinfo=UTC)
    points = [
        (start + timedelta(minutes=t), math.degrees(math.asin(0.8 - 0.001 * (t - peak_minute) ** 2)))
        for t in (0, 5, 10, 15)
    ]
    moment, altitude = _highest_point(points)
    assert moment == start + timedelta(minutes=peak_minute)
    assert altitude == pytest.approx(math.degrees(math.asin(0.8)))


def test_hover_and_peak_for_object_below_horizon_across_clock_change():
    app = QApplication.instance() or QApplication([])
    panel = ObjectNightPanel(None)
    chart = panel.chart
    chart.zone = ZoneInfo("America/New_York")
    start = datetime(2026, 11, 1, 5, 0, tzinfo=UTC)
    samples = tuple(
        TonightScheduleSample(start + timedelta(hours=i), -20, star_altitude_deg=alt)
        for i, alt in enumerate((-30, -20, -10))
    )
    panel._display(samples)
    assert not chart.isHidden()
    assert panel.events.isHidden()
    assert panel.peak_label.text() == "Peak  -10.0°  ·  Sun 02:00 EST"
    chart.resize(345, 142)
    box = chart._plot_rect()
    for fraction, expected in [(0.25, "-25.0°  ·  Sun 01:30 EDT"), (0.75, "-15.0°  ·  Sun 01:30 EST")]:
        position = QPointF(box.left() + box.width() * fraction, box.center().y())
        app.sendEvent(chart, QMouseEvent(QEvent.Type.MouseMove, position, position, Qt.MouseButton.NoButton,
                                         Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        assert _reading(chart.hovered, chart.zone) == expected
    app.sendEvent(chart, QEvent(QEvent.Type.Leave))
    assert chart.hovered is None
    panel._display(())
    assert chart.peak is None
    assert panel.peak_label.isHidden()
    assert not chart.isHidden()
    panel.close()
