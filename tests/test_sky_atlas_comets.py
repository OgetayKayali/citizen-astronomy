"""Offline checks for importing, observing and projecting comets."""
from dataclasses import replace
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import time
import tomllib

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from photometry_app.core import sky_atlas_comets as catalog
from photometry_app.core.sky_atlas_bodies import atlas_body, comet_body, search_bodies
from photometry_app.core.sky_atlas_ephemeris import AU_KM, PlanetEphemeris, altitude_track
from photometry_app.core.sky_atlas_object_filters import classify_sky_atlas_object
from photometry_app.ui.main_window import _SkyAtlasViewWidget
from photometry_app.ui.sky_atlas_comet_dialog import CometDialog
from photometry_app.ui.sky_atlas_planet_card import PlanetCard
from photometry_app.ui.sky_atlas_planets import pick_body, project_bodies

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "tests/data/sky_atlas_comet_references.json").read_text())
SITE = (40.7, -74., 10.)
TIME = datetime.fromisoformat("2024-10-13T23:40:00Z")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_STATE_PATH", str(tmp_path / "state.json"))


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def wait_for(check):
    end = time.monotonic() + 12.
    while not check() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(.01)
    assert check()


def test_bundled_orbits_and_search():
    comets = catalog.installed_comets()
    assert {c.spkid for c in comets} == {r["spkid"] for r in REFERENCE}
    public = (ROOT / "packaging/public_app_data.txt").read_text().splitlines()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    wheel = project["tool"]["setuptools"]["package-data"]["photometry_app"]
    for comet in comets:
        assert public.count(comet.filename) == wheel.count("data/"+comet.filename) == 1
        assert search_bodies(comet.designation, comets)[0].comet == comet
    assert len(search_bodies("comets", comets)) == 5
    for query in ["Tsuchinshan", "C/2023 A3", "2023a3"]:
        obj = search_bodies(query, comets)[0]
        assert atlas_body(obj).id == 1003913
        assert classify_sky_atlas_object(obj) == "solar_comet"
    assert search_bodies("Halley", comets)[0].comet.spkid == 1000036


def test_horizons_topocentric_directions_brightness_and_tail_angles():
    provider = PlanetEphemeris(comets=catalog.installed_comets())
    try:
        for row in REFERENCE:
            utc = datetime.fromisoformat(row["utc"])
            state = provider.sample(utc, tuple(row["site"]), moons=False, span=900).at(utc)[row["spkid"]]
            assert state.ra_deg == pytest.approx(row["R.A.___(ICRF)"], abs=.001/3600)
            assert state.dec_deg == pytest.approx(row["DEC____(ICRF)"], abs=.001/3600)
            for angle, key in ((state.gas_pa, "PsAng"), (state.dust_pa, "PsAMV")):
                assert abs(math.remainder(math.degrees(angle)-row[key], 360)) < .001
            # Future UTC to UT1 predictions differ between Skyfield and JPL.
            tolerance = 8 if utc.year > 2026 else .25
            assert abs(state.altitude-row["Elevation_(a-app)"]) * 3600 < tolerance
            assert abs(state.azimuth-row["Azimuth_(a-app)"]) * 3600 * math.cos(math.radians(state.altitude)) < tolerance
            assert state.distance_km / AU_KM == pytest.approx(row["delta"], abs=1.e-8)
            assert state.heliocentric_au == pytest.approx(row["r"], abs=1.e-8)
            # Some near-Sun T-mag entries in the observer table only have integer precision.
            model = state.body.comet
            expected = model.m1 + 5*math.log10(row["delta"]) + model.k1*math.log10(row["r"])
            assert state.magnitude == pytest.approx(expected, abs=1.e-6)
            assert abs(state.magnitude-row["T-mag"]) < (.5 if row["T-mag"].is_integer() else .001)
    finally:
        provider.close()


def test_missing_magnitude_and_corrupt_orbit_do_not_break_other_bodies(tmp_path):
    first, second = catalog.installed_comets()[:2]
    broken = tmp_path / first.filename
    broken.write_bytes(b"truncated")
    damaged = replace(first, path=broken)
    unknown = replace(second, m1=None)
    reader = PlanetEphemeris(comets=(damaged, unknown))
    try:
        states = reader.sample(TIME, SITE).at(TIME)
        assert first.spkid not in states and 599 in states
        assert states[unknown.spkid].magnitude is None
        assert altitude_track(comet_body(damaged), [TIME], SITE) is None
        assert altitude_track(comet_body(unknown), [TIME.replace(year=2019)], SITE) is None
    finally:
        reader.close()


def test_site_change_playback_pick_filter_and_card(app):
    canvas = _SkyAtlasViewWidget()
    card = PlanetCard(None)
    card.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    try:
        canvas.resize(1280, 720)
        canvas.set_atmosphere_enabled(False)
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_simulation_frame_time(TIME, time_rate=1., playing=False)
        obj = search_bodies("Tsuchinshan", canvas._comets)[0]
        canvas.set_selected_object(obj)
        canvas.set_tracking_selected(True)
        wait_for(lambda: 1003913 in canvas._planet_states)
        assert canvas.is_tracking_selected()
        canvas.frame_planet_system()
        assert canvas._field_width_deg == 5.
        rect = canvas._view_rect()
        state = canvas._planet_states[1003913]
        card.set_target(state.body, canvas._planet_states, TIME)
        assert "68.1°" in card.bearings.text() and "249.5°" in card.bearings.text()
        assert card.inspect_button.isHidden() and card.frame_button.text() == "Frame comet"
        assert card.illumination.text() == "6.0"
        assert altitude_track(state.body, [TIME], SITE)[0] == pytest.approx(state.altitude, abs=.0001)
        # The bearing must rotate with the camera rather than stay fixed in screen space.
        canvas._camera_up = (0., 0., 1.)
        before = next(i for i in project_bodies(canvas, rect, None) if i.obj.comet == obj.comet)
        assert pick_body([before], before.x, before.y, exact=True).name == obj.name
        assert abs(math.remainder(before.gas_axis + math.pi/2 + state.gas_pa - state.zenith_pa, math.tau)) < .001
        assert abs(math.remainder(before.dust_axis - before.gas_axis + state.dust_pa - state.gas_pa, math.tau)) < .001
        canvas.set_enabled_object_subtypes({"solar_planet"})
        assert not any(i.enabled and i.obj.comet for i in project_bodies(canvas, rect, None))
        canvas.set_enabled_object_subtypes({"solar_comet"})
        for mins in (32, 75, -12):
            canvas.set_simulation_frame_time(TIME+timedelta(minutes=mins), time_rate=3600, playing=True)
            item = next(i for i in project_bodies(canvas, rect, None) if i.obj.comet == obj.comet)
            assert math.hypot(item.x-rect.center().x(), item.y-rect.center().y()) < .01
            assert item.state.magnitude != state.magnitude and item.state.gas_pa != state.gas_pa
        canvas.set_simulation_frame_time(TIME, time_rate=1., playing=False)
        canvas.set_observer_context(-33.45, -70.66, 520., configured=True)
        wait_for(lambda: 1003913 in canvas._planet_states)
        moved = canvas._planet_states[1003913]
        assert moved.gas_pa != state.gas_pa and moved.ra_deg != state.ra_deg
        card.set_target(state.body, {}, TIME.replace(year=2019))
        assert "2040" in card.notice.text() and card.bearings.isHidden()
    finally:
        card.close()
        canvas.close()


def test_search_and_persist_refresh_remove(app, monkeypatch):
    original = catalog.installed_comets()[0]
    with np.load(original.path) as archive:
        data = archive["vectors"]
    entry = catalog.Comet(1000320, "73P-B", "73P/Schwassmann-Wachmann 3-B")
    monkeypatch.setattr(catalog, "query_catalog", lambda: (entry, original))
    monkeypatch.setattr(catalog, "fetch_orbit", lambda c: (replace(c, solution="JPL#7", fetched="2026-01-10"), data))
    canvas = _SkyAtlasViewWidget()
    dlg = CometDialog("73P-B")
    dlg.changed.connect(canvas.reload_comets)
    try:
        dlg.lookup.click()
        wait_for(lambda: dlg._future is None)
        assert dlg._selected() == entry
        dlg.choose.click()
        wait_for(lambda: dlg._future is None)
        assert dlg.chosen in catalog.installed_comets()
        assert search_bodies("73P-B", canvas._comets)[0].comet == dlg.chosen
        saved = dlg.chosen
        canvas.set_observation_time(TIME)
        canvas.set_selected_object(comet_body(saved).as_object())
        canvas.set_tracking_selected(True)
        wait_for(lambda: saved.spkid in canvas._planet_states)
        assert canvas.is_tracking_selected()
        dlg = CometDialog("73P-B")
        dlg.changed.connect(canvas.reload_comets)
        def offline(_):
            raise OSError("Offline")
        monkeypatch.setattr(catalog, "fetch_orbit", offline)
        dlg.refresh.click()
        wait_for(lambda: dlg._future is None)
        assert "Offline" in dlg.status.text() and saved in catalog.installed_comets()
        monkeypatch.setattr(catalog, "fetch_orbit", lambda c: (replace(c, solution="JPL#8"), data))
        dlg.refresh.click()
        wait_for(lambda: dlg._future is None)
        assert dlg._selected().solution == "JPL#8"
        wait_for(lambda: saved.spkid in canvas._planet_states)
        assert canvas.selected_object().comet.solution == "JPL#8"
        assert canvas.is_tracking_selected()
        dlg.remove.click()
        assert not saved.path.exists() and not search_bodies("73P-B", canvas._comets)
        assert not canvas.is_tracking_selected() and canvas.selected_object() is None
    finally:
        dlg.close()
        canvas.close()


def test_unexpected_target_is_rejected(monkeypatch):
    entry = catalog.Comet(1000320, "73P-B", "Schwassmann-Wachmann 3-B")
    def wrong_target(url, params):
        assert params["COMMAND"] == "'DES=1000320;CAP'"
        assert not {"SITE_COORD", "COORD_TYPE"} & params.keys()
        return {"result": "Target body name: 73P-BA/test {source: JPL#3}\nCenter body name: Sun (10)\n"
                          "Reference frame : ICRF\nOutput units    : AU-D\nOutput type     : GEOMETRIC\n"
                          "JDTDB Comet physical\n$$SOE\n$$EOE"}
    monkeypatch.setattr(catalog, "_request", wrong_target)
    with pytest.raises(ValueError, match="Unexpected JPL target"):
        catalog.fetch_orbit(entry)
