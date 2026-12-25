from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
import math

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget

from photometry_app.core.sky_atlas_bodies import BODIES
from photometry_app.core.sky_atlas_ephemeris import AU_KM, BodyState
from photometry_app.ui import sky_atlas_object_card as chart
from photometry_app.ui.sky_atlas_planet_card import PlanetCard


WHEN = datetime(2025, 1, 10, 5, tzinfo=UTC)


def _state(key, **changes):
    state = BodyState(BODIES[key], ra_deg=80, dec_deg=10, altitude=20, azimuth=200,
                      distance_km=4.5*AU_KM, diameter_arcsec=43.2, magnitude=None,
                      phase=math.pi/2, sun_pa=0, pole_pa=0, latitude=0, rotation=0,
                      approximate=False)
    return replace(state, **changes)


@pytest.fixture
def card():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    yield PlanetCard(parent)
    parent.close()
    app.processEvents()


def test_card_updates_in_place_and_navigates_both_ways(card):
    frames, targets = [], []
    card.frameRequested.connect(lambda: frames.append(True))
    card.bodyRequested.connect(targets.append)
    assert card.isHidden()
    states = {599: _state(599), 501: _state(501, east_arcsec=-3, north_arcsec=4, transiting=True)}
    card.set_target(BODIES[599], states, WHEN)
    assert not card.isHidden()
    assert card.distance.text() == "4.500 AU"
    assert card.diameter.text() == "43.20″"
    assert card.illumination.text() == "50.0%"
    assert "90.0°" in card.illumination.toolTip()
    assert card.frame_button.text() == "Frame system"
    assert "Cassini ISS" in card.map_credit.text()
    assert "PIA07782" in card.map_credit.toolTip()
    assert card.map_credit.openExternalLinks()
    card.frame_button.click()
    assert frames == [True]
    assert list(card.moon_buttons) == [501, 502, 503, 504]
    io = card.moon_buttons[501]
    assert "Transit" in io.text()
    assert "5.0″" in io.accessibleName()
    states[501] = replace(states[501], transiting=False, occulted=True)
    card.set_target(BODIES[599], states, WHEN + timedelta(hours=20))
    assert card.moon_buttons[501] is io
    assert "Behind Jupiter" in io.toolTip()
    io.click()
    assert targets == [501]
    card.set_target(BODIES[501], states, WHEN)
    assert not card.moon_buttons
    assert "Galileo SSI" in card.map_credit.text()
    assert "5.0″ from Jupiter" in card.offset.text()
    assert "E -3.0″" in card.offset.text() and "N +4.0″" in card.offset.text()
    assert "Behind Jupiter" in card.notice.text()
    card.parent_button.click()
    assert targets == [501, 599]
    card.set_target(BODIES[299], {299: _state(299)}, WHEN)
    assert "365 nm UV" in card.map_credit.text()
    assert card.frame_button.text() == "Frame disk"
    assert card.parent_button.isHidden() and card.offset.isHidden()
    card.set_target(None, {}, WHEN)
    assert card.isHidden()


def test_card_loading_missing_and_degraded_data(card):
    card.set_target(BODIES[599], {599: _state(599)}, WHEN, pending=True)
    assert not card.frame_button.isEnabled()
    assert card.frame_button.text() == "Frame system"
    assert "Calculating" in card.moon_buttons[501].toolTip()
    card.set_target(BODIES[801], {}, WHEN, failed=True)
    assert "unavailable" in card.notice.text()
    card.set_target(BODIES[801], {}, WHEN)
    assert "Calculating" in card.notice.text()
    assert card.metrics.isHidden()
    assert not card.frame_button.isEnabled()
    states = {899: _state(899, approximate=True, altitude=-1)}
    card.set_target(BODIES[801], states, WHEN)
    assert "unavailable" in card.notice.text()
    assert not card.parent_button.isHidden()
    outside = WHEN.replace(year=2041)
    card.set_target(BODIES[801], states, outside)
    assert "2020–2040" in card.notice.text()
    card.set_target(BODIES[899], states, outside)
    assert "Approximate" in card.notice.text()
    assert "Below horizon" in card.notice.text()
    assert "2020–2040" in card.notice.text()
    assert card.frame_button.isEnabled()


def test_all_saturn_moons_fit_a_compact_card(card):
    states = {key: _state(key, east_arcsec=100) for key in range(601, 609)}
    states[699] = _state(699)
    card.set_target(BODIES[699], states, WHEN)
    card.ensurePolished()
    assert len(card.moon_buttons) == 8
    assert card.moon_grid.rowCount() == 4
    assert card.moon_grid.columnCount() == 2
    # Windows' Qt offscreen plugin can have no fonts at all and draw a
    # full-em square for every character. Only measure width with a real font.
    if card.distance.fontMetrics().inFont("A"):
        assert card.minimumSizeHint().width() <= 235


@pytest.mark.parametrize("key", [499, 501])
def test_moving_target_chart_samples_the_observer_and_whole_local_night(monkeypatch, key):
    site = (40.7, -74., 10.)
    def track(body, dates, position):
        assert body == BODIES[key] and position == site
        assert dates[0] == datetime(2026, 3, 7, 17, tzinfo=UTC)
        assert dates[-1] - dates[0] == timedelta(hours=23)
        return np.linspace(-45, 15, len(dates))

    monkeypatch.setattr(chart, "altitude_track", track)
    data = chart._track((date(2026, 3, 7), "America/New_York", *site, None, None, BODIES[key].name.casefold()))
    assert len(data) == 289
    assert data[0].star_altitude_deg == -45
    assert data[-1].star_altitude_deg == 15
    assert all(math.isfinite(sample.sun_altitude_deg) for sample in data)


def test_unavailable_moon_does_not_fall_back_to_planet_or_star(monkeypatch):
    monkeypatch.setattr(chart, "altitude_track", lambda *_: None)
    monkeypatch.setattr(chart, "_sample_tonight_schedule", lambda *_a, **_kw: pytest.fail("Unexpected fallback"))
    assert chart._track((date(2010, 2, 3), "UTC", 40, 45, 50, 90, 20, "io")) == ()
