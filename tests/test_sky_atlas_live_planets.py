"""Observer, UI, and clock regression checks for the live atlas layer."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import json
import math
from threading import Event
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas_bodies import BODIES, search_bodies
from photometry_app.core.sky_atlas_ephemeris import PlanetEphemeris
from photometry_app.ui.main_window import MainWindow, _SkyAtlasViewWidget
from photometry_app.ui.sky_atlas_body_sampler import BodySampler
from photometry_app.ui.sky_atlas_planets import draw_bodies, project_bodies, pick_body, system_width

TRANSIT = datetime(2026, 1, 11, 10, 30, tzinfo=UTC)
SITE = (40.7, -74., 10.)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_until(condition):
    deadline = monotonic() + 10
    while not condition() and monotonic() < deadline:
        QApplication.processEvents()
        sleep(.01)
    assert condition()


def test_search_registry_distinguishes_moon_aliases_from_planets():
    assert search_bodies(" io ")[0].name == "Io"
    assert search_bodies("Jupiter I")[0].name == "Io"
    assert search_bodies("Jupiter Io")[0].name == "Io"
    assert search_bodies("Mars")[0].name == "Mars"
    assert len(search_bodies("Jupiter")) == 5
    assert len(search_bodies("Pluto")) == 6
    assert search_bodies("Pluto I")[0].name == "Charon"
    assert search_bodies("134340")[0].name == "Pluto"
    assert search_bodies("(134340) Pluto")[0].object_type == "Dwarf Planet"
    assert search_bodies("4 Vesta")[0].object_type == "Asteroid"
    assert all(search_bodies(body.name)[0].name == body.name for body in BODIES.values())


def test_hidden_window_search_card_and_live_tracking(app, tmp_path, monkeypatch):
    for key, filename in (("CONFIG_PATH", "settings.json"), ("STATE_PATH", "state.json"),
                          ("TRAINING_DB", "training.sqlite3")):
        monkeypatch.setenv("CITIZEN_PHOTOMETRY_" + key, str(tmp_path / filename))
    (tmp_path / "settings.json").write_text(json.dumps(
        {"default_settings": {"show_mode_launcher_on_startup": False}}), encoding="utf8")
    (tmp_path / "state.json").write_text("{}", encoding="utf8")
    window = MainWindow()
    try:
        canvas = window._sky_view_canvas
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_simulation_frame_time(TRANSIT, time_rate=1., playing=False)
        canvas.set_atmosphere_enabled(False)
        canvas.set_show_ground(False)
        window._sky_view_search_objects = (canvas.solar_object(),)
        assert window._query_sky_view_search("moon")[0].name == "Moon"
        # Simulate opening search from the wide field with planet positions
        # already cached. The paused card must refresh when the moons arrive.
        wait_until(lambda: bool(canvas._planet_sampler.states(TRANSIT, SITE, moons=False)))
        stale = window._query_sky_view_search("Jupiter")[0]
        window._go_to_sky_view_search_result(stale)
        assert math.isfinite(canvas.selected_object().ra_deg)
        assert canvas.is_tracking_selected() and window._sky_view_right_track_button.isChecked()
        wait_until(lambda: 501 in canvas._planet_states)
        jupiter = canvas.selected_object()
        assert jupiter.name == "Jupiter"
        assert canvas._center_ra_deg == pytest.approx(jupiter.ra_deg)
        assert window._sky_view_search_pin_objects == ()
        assert jupiter not in canvas._objects
        card = window._sky_view_planet_card
        assert card.frame_button.isEnabled() and len(card.moon_buttons) == 4
        card.frame_button.click()
        assert .05 <= canvas._field_width_deg < 1.
        assert canvas.is_tracking_selected()
        card.moon_buttons[501].click()
        assert canvas.selected_object().name == "Io"
        assert canvas._planet_states[501].transiting
        canvas.set_tracking_selected(True)
        canvas.set_objects(())
        old_ra = canvas.selected_object().ra_deg
        later = TRANSIT + timedelta(hours=1)
        canvas.set_simulation_frame_time(later, time_rate=3600., playing=True)
        assert canvas.is_tracking_selected()
        assert canvas.selected_object().ra_deg != old_ra
        assert canvas._center_ra_deg == pytest.approx(canvas.selected_object().ra_deg, abs=1e-8)
        canvas.set_simulation_frame_time(TRANSIT, time_rate=-3600., playing=True)
        assert canvas.selected_object().ra_deg == pytest.approx(old_ra, abs=1e-8)
        canvas.set_observer_context(-33.45, -70.66, 520., configured=True)
        wait_until(lambda: 501 in canvas._planet_states)
        assert canvas.selected_object().ra_deg != old_ra
        assert canvas.is_tracking_selected()
        assert canvas._center_ra_deg == pytest.approx(canvas.selected_object().ra_deg, abs=1e-8)
        card.parent_button.click()
        assert canvas.selected_object().name == "Jupiter"
        assert not canvas.is_tracking_selected()
        window._go_to_sky_view_search_result(window._query_sky_view_search("134340")[0])
        assert canvas.selected_object().name == "Pluto"
        assert canvas.is_tracking_selected()
        assert set(card.moon_buttons) == set(range(901, 906))
        card.frame_button.click()
        assert .0005 < canvas._field_width_deg < .01
        assert canvas.is_tracking_selected()
        assert "New Horizons" in card.map_credit.text()
        card.moon_buttons[905].click()
        assert canvas.selected_object().name == "Styx"
        assert "mas" in card.diameter.text()
        window._go_to_sky_view_search_result(window._query_sky_view_search("(4) Vesta")[0])
        assert canvas.selected_object().name == "Vesta" and canvas.is_tracking_selected()
        card.frame_button.click()
        assert canvas._field_width_deg == pytest.approx(.0005)
        assert canvas._sky_view_footer_segments(QRectF(0, 0, 1280, 720))[2] == "FOV 1.8″x1.0″"
        assert "Dawn" in card.map_credit.text()
        comet = window._query_sky_view_search("Tsuchinshan")[0]
        window._go_to_sky_view_search_result(comet)
        assert canvas.selected_object().object_type == "Comet"
        assert canvas.is_tracking_selected() and not card.bearings.isHidden()
        assert "Gas" in card.bearings.text() and "Dust" in card.bearings.text()
        assert card.frame_button.text() == "Frame comet"
        card.frame_button.click()
        assert canvas._field_width_deg == 5.
        assert window._sky_view_search_pin_objects == ()
        canvas.set_simulation_frame_time(datetime(2019, 5, 1, tzinfo=UTC), time_rate=1., playing=False)
        window._go_to_sky_view_search_result(search_bodies("Io")[0])
        wait_until(lambda: 599 in canvas._planet_states)
        assert canvas._planet_states[599].approximate
        assert math.isnan(canvas.selected_object().ra_deg)
        assert not canvas.is_tracking_selected()
        assert not card.frame_button.isEnabled()
        assert "2040" in card.notice.text()
        assert window._sky_view_ra_value_label.text() == "—"
        window._go_to_sky_view_search_result(search_bodies("Pluto")[0])
        assert not canvas.is_tracking_selected()
        assert card.notice.text().count("2040") == 1
        canvas.close()
    finally:
        window.close()


def test_cold_search_tracks_once_resolved_and_respects_pan(app, monkeypatch):
    canvas = _SkyAtlasViewWidget()
    try:
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_observation_time(TRANSIT)
        provider = PlanetEphemeris()
        try:
            states = provider.sample(TRANSIT, SITE).at(TRANSIT)
        finally:
            provider.close()
        available = {}
        sampler = canvas._planet_sampler
        monkeypatch.setattr(sampler, "states", lambda *args, **kwargs: available)
        for cancel in (True, False):
            available = {}
            sampler.pending = True
            canvas.set_selected_object(BODIES[501].as_object())
            canvas.set_tracking_selected(True)
            assert not canvas.is_tracking_selected()
            if cancel:
                canvas._apply_drag_rotation(4., 0., canvas._view_rect())
            available = states
            sampler.pending = False
            canvas._planet_window_ready()
            assert canvas.is_tracking_selected() == (not cancel)
            assert canvas.selected_object().name == "Io"
        assert canvas._center_ra_deg == pytest.approx(states[501].ra_deg)
    finally:
        canvas.close()


@pytest.mark.parametrize(("code", "width"), [(599, .05), (999, .0005), (901, .0005), (2000001, .0005)])
def test_tracking_slew_finishes_on_a_moving_body_at_max_zoom(app, monkeypatch, code, width):
    canvas = _SkyAtlasViewWidget()
    try:
        canvas.resize(1280, 720)
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_simulation_frame_time(TRANSIT, time_rate=1., playing=True)
        canvas.set_atmosphere_enabled(False)
        canvas.set_selected_object(BODIES[code].as_object(), center=True)
        wait_until(lambda: code in canvas._planet_states)
        selected = canvas.selected_object()
        canvas._set_camera_target(selected.ra_deg, selected.dec_deg, width, animate=False)
        assert canvas._field_width_deg == pytest.approx(width)
        rect = canvas._view_rect()
        canvas._apply_drag_rotation(65., 10., rect)
        # Exercise the animated path with a deterministic wall clock, without
        # waiting for real-time QTimer dispatch in a visible GL window.
        monkeypatch.setattr(canvas, "isVisible", lambda: True)
        monkeypatch.setattr(canvas, "isValid", lambda: True)
        wall = 0.
        monkeypatch.setattr("photometry_app.ui.main_window.perf_counter", lambda: wall)
        canvas.set_tracking_selected(True)
        assert canvas._tracking_slewing
        elapsed = 0.
        for frame in range(100):
            dt = (.016, .033, .018)[frame % 3]
            wall += dt
            rate = 1 if frame < 45 else (60 if frame < 70 else -3600)
            elapsed += rate * dt
            canvas.set_simulation_frame_time(TRANSIT + timedelta(seconds=elapsed), time_rate=rate, playing=True)
            if canvas._camera_animation_timer.isActive():
                canvas._advance_camera_animation()
            if wall > .8:
                assert not canvas._tracking_slewing and not canvas._camera_animation_timer.isActive()
                disk = next(p for p in project_bodies(canvas, rect, None) if p.state.body.id == code)
                assert math.hypot(disk.x - rect.center().x(), disk.y - rect.center().y()) < .01
    finally:
        canvas.close()


def test_paused_selection_uses_frame_cadence_only_while_visible(app, monkeypatch):
    canvas = _SkyAtlasViewWidget()
    try:
        monkeypatch.setattr(canvas, "_paint_sky_frame", lambda: None)
        canvas.set_selected_object(canvas.solar_object())
        for playing, visible, interval in ((False, True, 16), (False, False, 90),
                                            (False, True, 16), (True, True, 90)):
            canvas._sky_view_simulation_playing = playing
            canvas._selection_crosshair_drawn = visible
            canvas.paintGL()
            assert canvas._appearance_animation_timer.interval() == interval
        canvas._sky_view_simulation_playing = False
        canvas._ground_layer_interaction_defer_active = True
        monkeypatch.setattr(canvas, "isVisible", lambda: True)
        updates = []
        monkeypatch.setattr(canvas, "update", lambda: updates.append(True))
        canvas._handle_appearance_animation_timeout()
        assert updates == [True]
    finally:
        canvas.close()


def test_project_and_pick_transit_and_hidden_filters(app):
    canvas = _SkyAtlasViewWidget()
    try:
        canvas.resize(1280, 720)
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_observation_time(TRANSIT)
        canvas.set_atmosphere_enabled(False)
        canvas.set_selected_object(BODIES[599].as_object(), center=True)
        wait_until(lambda: 501 in canvas._planet_states)
        planet = canvas.selected_object()
        state = canvas._planet_states[599]
        # Go To while paused must rotate the stellar frame and the planet
        # together, even when the previous view was on the opposite sky.
        apparent = canvas._horizon_vector_from_az_alt(state.azimuth, state.altitude)
        assert math.degrees(canvas._vector_angle(canvas._camera_forward, apparent)) * 3600 < 1.
        assert canvas._camera_forward == pytest.approx(
            canvas._equatorial_to_horizon_vector(planet.ra_deg, planet.dec_deg), abs=1e-10)
        canvas._set_camera_target(planet.ra_deg, planet.dec_deg, .001, animate=False)
        assert canvas._field_width_deg == .05
        rect = QRectF(0, 0, 1280, 720)
        assert canvas._sky_view_footer_segments(rect)[2] == "FOV 0.05°x0.028°"
        # Put local up at the top just like the horizon-up inspector.
        canvas._camera_up = (0., 0., 1.)
        draws = project_bodies(canvas, rect, None)
        jupiter = next(p for p in draws if p.obj.name == "Jupiter")
        assert abs(math.remainder(jupiter.pole - (state.zenith_pa-state.pole_pa), math.tau)) < .0002
        assert jupiter.sun == pytest.approx(state.pole_pa-state.sun_pa)
        io = next(p for p in draws if p.obj.name == "Io")
        assert pick_body(draws, io.x, io.y).name == "Io"
        assert pick_body(draws, 640, 360).name == "Jupiter"
        canvas.set_enabled_object_subtypes({"solar_planet"})
        assert pick_body(project_bodies(canvas, rect, None), io.x, io.y).name == "Jupiter"
        canvas.set_enabled_object_subtypes({"solar_moon"})
        assert pick_body(project_bodies(canvas, rect, None), 640, 360) is None
        primary, width = system_width(canvas._planet_states, BODIES[501], rect)
        assert primary.body.id == 599 and width > .05
        canvas.set_observation_time(datetime(2026, 1, 10, 13, tzinfo=UTC))
        wait_until(lambda: 501 in canvas._planet_states)
        assert canvas._planet_states[501].occulted
        canvas.set_enabled_object_subtypes(None)
        canvas.frame_planet_system()
        assert all(p.obj.name != "Io" for p in project_bodies(canvas, rect, None))
    finally:
        canvas.close()


def test_stale_site_request_and_shutdown(app):
    release = Event()
    closed = Event()

    class SlowProvider(PlanetEphemeris):
        def sample(self, *args, **kwargs):
            assert release.wait(5)
            return super().sample(*args, **kwargs)

        def close(self):
            super().close()
            closed.set()

    sampler = BodySampler(provider=SlowProvider())
    other = (-33.45, -70.66, 520.)
    try:
        assert not sampler.states(TRANSIT, SITE)
        assert not sampler.states(TRANSIT, other)
        release.set()
        wait_until(lambda: bool(sampler.states(TRANSIT, other)))
        assert sampler.states(TRANSIT, other)[599].altitude != sampler.states(TRANSIT, SITE)[599].altitude
        sampler.states(TRANSIT + timedelta(days=1), other)
    finally:
        release.set()
        sampler.shutdown()
    assert closed.wait(10)
    assert not sampler.states(TRANSIT, SITE)


def test_partial_moon_clipped_and_picked_with_planet_filter_off(app):
    canvas = _SkyAtlasViewWidget()
    try:
        canvas.resize(1280, 720)
        canvas.set_observer_context(*SITE, configured=True)
        canvas.set_observation_time(TRANSIT)
        canvas.set_atmosphere_enabled(False)
        canvas.set_selected_object(BODIES[599].as_object(), center=True)
        wait_until(lambda: 501 in canvas._planet_states)
        planet, moon = (canvas._planet_states[key] for key in (599, 501))
        canvas._set_camera_target(planet.ra_deg, planet.dec_deg, .05, animate=False)
        canvas.set_selected_object(None)
        canvas.set_enabled_object_subtypes({"solar_satellite"})
        # Synthetic spherical disk with the moon centered at its limb.
        planet = replace(planet, latitude=math.pi/2)
        moon = replace(moon, partial=True, transiting=False, ra_deg=planet.ra_deg,
                       dec_deg=planet.dec_deg + planet.diameter_arcsec/7200,
                       distance_km=planet.distance_km+1000)
        canvas._planet_states = {599: planet, 501: moon}
        draws = project_bodies(canvas, QRectF(0, 0, 1280, 720), None)
        io, = draws
        dx, dy = (io.x-640) * .015, (io.y-360) * .015
        inside = (round(io.x-dx), round(io.y-dy))
        outside = (round(io.x+dx), round(io.y+dy))
        assert pick_body(draws, *inside) is None
        assert pick_body(draws, *outside).name == "Io"
        image = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0)
        with QPainter(image) as painter:
            draw_bodies(painter, draws, 1.)
        assert image.pixelColor(*inside).alpha() == 0
        assert image.pixelColor(*outside).alpha() > 0
    finally:
        canvas.close()


def test_zoom_in_retains_planets_during_satellite_load(app):
    sampler = BodySampler()
    try:
        wait_until(lambda: bool(sampler.states(TRANSIT, SITE, moons=False)))
        wide = sampler.states(TRANSIT, SITE, moons=False)
        assert set(wide) == {b.id for b in BODIES.values() if not b.parent_id}
        assert sampler.states(TRANSIT, SITE, moons=True) == wide
        assert sampler.pending
        wait_until(lambda: 501 in sampler.states(TRANSIT, SITE))
        assert not sampler.pending
        assert sampler.states(TRANSIT, SITE)[599].ra_deg == pytest.approx(wide[599].ra_deg)
    finally:
        sampler.shutdown()


def test_worker_failure_ends_pending_state(app):
    class FailedProvider(PlanetEphemeris):
        def sample(self, *args, **kwargs):
            raise OSError("data not readable")

    sampler = BodySampler(provider=FailedProvider())
    try:
        assert not sampler.states(TRANSIT, SITE)
        wait_until(lambda: not sampler.states(TRANSIT, SITE) and sampler.failed)
        assert not sampler.pending
    finally:
        sampler.shutdown()
