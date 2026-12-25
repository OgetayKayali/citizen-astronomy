"""Exercise the actual pixels, not just the spin angle in the ephemeris."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import math

import numpy as np
import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas_bodies import BODIES
from photometry_app.core.sky_atlas_ephemeris import PlanetEphemeris
from photometry_app.ui.planet_surfaces import disk_image, maps
from photometry_app.ui.planet_surfaces.archive import CENTERS, reference_image
from photometry_app.ui.sky_atlas_disk import close_up, facing_map, paint_disk
from photometry_app.ui.sky_atlas_planet_card import PlanetCard

SITE = (40.7, -74., 10.)
TIME = datetime(2026, 1, 3, 3, 25, tzinfo=UTC)


@pytest.fixture(scope="module")
def provider():
    reader = PlanetEphemeris()
    try:
        yield reader
    finally:
        reader.close()


@pytest.fixture(scope="module")
def window(provider):
    return provider.sample(TIME, SITE)


def _render(states, key, **options):
    image = QImage(360, 360, QImage.Format.Format_RGBA8888)
    image.fill(0)
    with QPainter(image) as painter:
        paint_disk(painter, QRectF(image.rect()), states[key], states, **options)
    return np.frombuffer(image.bits(), dtype=np.uint8).reshape(360, 360, 4).astype(float)


def test_real_moon_reference_maps_and_distinct_flyby_photo(window):
    unmapped = {902, 903, 904, 905, 2000002, 2000003, 2000010, 2136108, 2136199, 2136472}
    assert set(CENTERS) == set(BODIES) - unmapped - {607}
    states = window.at(TIME)
    for code, body in BODIES.items():
        if code in unmapped:
            image = reference_image(body, 160)
            if body.parent_id == 999:
                assert image.width() == image.height() == 400
                assert image.pixelColor(200, 200).red() > 20
            else:
                assert image.isNull()
            assert facing_map(states[code], 160).isNull()
        elif body.parent_id and code != 607:
            compact = maps._pyramid(body.name)[0]
            detailed = maps._moon_detail(body.name)[0]
            assert detailed.shape[1] > compact.shape[1]
            assert not reference_image(body, 160).isNull()
    assert reference_image(BODIES[607], 160).width() == 1024
    assert not states[607].oriented
    assert all(states[code].oriented for code in CENTERS)
    assert maps.sample("Hyperion", 0., 0., 1., 0., 1., 200) is None


def test_eyepiece_transform_reverses_every_pixel_including_lighting(window):
    states = window.at(TIME)
    for key in (501, 499, 699):
        direct = _render(states, key)
        assert direct[..., 3].max() == 255
        mirrored = _render(states, key, mirrored=True)
        inverted = _render(states, key, inverted=True)
        assert np.mean(np.abs(direct[:, ::-1] - mirrored)) < .15
        assert np.mean(np.abs(direct[::-1, ::-1] - inverted)) < .15
        assert np.mean(np.abs(direct - mirrored)) > 1.


def test_visible_haze_and_opaque_occultation(window):
    states = window.at(TIME)
    for key in (299, 606):
        state = states[key]
        # A full phase gives a uniform visible haze for these two bodies.
        states[key] = replace(state, phase=0., occulted=False, eclipsed=False, partial=False)
        first = _render(states, key)
        mapped = facing_map(states[key], 160)
        assert not mapped.isNull()
        states[key] = replace(states[key], rotation=state.rotation+1.57)
        assert np.array_equal(first, _render(states, key))
        assert mapped != facing_map(states[key], 160)
        states[key] = replace(states[key], oriented=False)
        assert facing_map(states[key], 160).isNull()
        assert np.array_equal(first, _render(states, key))
    states[501] = replace(states[501], occulted=True)
    assert not _render(states, 501).any()


def test_horizon_matches_zenith_and_north_up_faces_east_to_left(window):
    states = window.at(TIME)
    # An artificial source due east must illuminate the left half, whatever
    # the target pole angle. With east at the zenith it lights the top.
    states[299] = replace(states[299], phase=math.pi/2, sun_pa=math.pi/2,
                          pole_pa=.64, zenith_pa=math.pi/2)
    north = _render(states, 299, horizon=False)
    horizon = _render(states, 299)
    assert north[180, 90, 0] > 100 and north[180, 270, 0] == 0
    assert horizon[90, 180, 0] > 100 and horizon[270, 180, 0] == 0


def test_observer_motion_reaches_the_rendered_moon(window):
    states = window.at(TIME)
    later = window.at(TIME + timedelta(hours=2))
    assert math.degrees(states[501].rotation - later[501].rotation) == pytest.approx(17., abs=.3)
    assert np.mean(np.abs(_render(states, 501, horizon=False) - _render(later, 501, horizon=False))) > 4
    assert states[501].east_arcsec != later[501].east_arcsec
    # Do not substitute an arbitrary longitude when orientation data is lost.
    states[501] = replace(states[501], oriented=False)
    first = _render(states, 501)
    states[501] = replace(states[501], rotation=states[501].rotation+2.)
    assert np.array_equal(first, _render(states, 501))


def test_red_spot_drift_wrap_and_observed_meridians(window):
    data = maps.catalog()["Jupiter"]["red_spot"]
    for stamp, expected, _ in data["observations"]:
        t = datetime.fromisoformat(stamp).replace(tzinfo=UTC)
        angle, estimated = maps.jupiter_cloud_offset(t.timestamp())
        assert estimated
        assert (math.degrees(angle) + data["cassini_west_deg"]) % 360 == pytest.approx(expected)
    limit = (datetime(2025, 12, 11, tzinfo=UTC) + timedelta(days=548)).timestamp()
    endpoint, estimated = maps.jupiter_cloud_offset(limit)
    assert estimated
    assert maps.jupiter_cloud_offset(datetime(2033, 1, 1, tzinfo=UTC).timestamp()) == (endpoint, False)
    # Independent observing prediction on Jan 2 at 20:39 EST, within 20 min.
    # https://skyandtelescope.org/astronomy-news/observing-news/this-weeks-sky-at-a-glance-january-2-11/
    states = window.at(TIME.replace(hour=1, minute=39))
    jupiter = states[599]
    center = jupiter.rotation + maps.jupiter_cloud_offset(jupiter.emission_time)[0]
    assert abs(math.remainder(math.degrees(center) + 48., 360.)) < 12.
    # Inspect the actual spot in the rendered view with the pole upright.
    states[599] = replace(jupiter, zenith_pa=jupiter.pole_pa)
    view = _render(states, 599)
    red = view[220:255, 122:238, 0] - view[220:255, 122:238, 1]
    assert red[:, 30:86].max() > 45
    assert red.mean(axis=0).argmax() in range(12, 104)


def test_io_shadow_precedes_the_moon_and_moves_across_oblate_disk(provider):
    # Same published observing guide, Jan 5 at 20:51 and 20:57 EST.
    utc = datetime(2026, 1, 6, 1, 54, tzinfo=UTC)
    sample = provider.sample(utc, SITE)
    assert not sample.at(utc - timedelta(minutes=10))[599].shadows
    ingress = sample.at(utc)
    assert ingress[599].shadows[0].x < -.9 and not ingress[501].transiting
    states = sample.at(utc + timedelta(hours=1))
    planet = states[599]
    assert states[501].transiting and len(planet.shadows) == 1
    assert [p.state.body.id for p in close_up(planet, states, 350)][:2] == [599, 501]
    shadow = planet.shadows[0]
    assert abs(shadow.x) < .15
    args = ("Jupiter", 400, planet.latitude, planet.phase, planet.pole_pa - planet.sun_pa,
            planet.rotation, planet.body.polar_ratio, planet.body.color)
    lit = disk_image(*args)
    dark = disk_image(*args, shadows=planet.shadows)
    # Real-time clock ticks often move the shadow by far less than a pixel.
    shifted = replace(shadow, x=shadow.x + 1.e-9, penumbra=shadow.penumbra + 1.e-10)
    assert disk_image(*args, shadows=(shifted,)).cacheKey() == dark.cacheKey()
    moved = replace(shadow, x=shadow.x + .02)
    assert disk_image(*args, shadows=(moved,)).cacheKey() != dark.cacheKey()
    pixel = round(200*(1+shadow.x)), round(200*(1-shadow.y))
    assert dark.pixelColor(*pixel).red() < lit.pixelColor(*pixel).red() / 2
    assert not sample.at(utc + timedelta(minutes=141))[599].shadows


def test_controls_update_archive_and_do_not_retain_a_stale_view(window):
    app = QApplication.instance() or QApplication([])
    card = PlanetCard(None)
    card.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    try:
        states = window.at(TIME)
        card.set_target(BODIES[501], states, TIME)
        card.inspect_button.click()
        assert not card.disk.isHidden()
        previous = card.disk.center.text()
        then = TIME + timedelta(hours=1)
        card.set_target(BODIES[501], window.at(then), then)
        assert card.disk.center.text() != previous
        card.disk.mode.setCurrentText("Facing map")
        assert card.disk.facing and "Full light" in card.disk.center.text()
        card.disk.mode.setCurrentText("Archive")
        assert card.disk.archive and not card.disk.mirror.isEnabled()
        assert "Fixed map" in card.disk.center.text()
        card.set_target(BODIES[607], states, TIME)
        assert "Cassini" in card.map_credit.text() and "2005" in card.disk.center.text()
        card.disk.mode.setCurrentText("Horizon up")
        assert card.disk.mirror.isEnabled() and "unknown" in card.disk.center.text()
        card.set_target(BODIES[902], states, TIME)
        assert card.disk.archive and card.disk.mode.isHidden()
        assert "New Horizons" in card.disk.center.text()
        assert "LORRI" in card.map_credit.text()
        card.set_target(BODIES[2136199], states, TIME)
        assert not card.inspect_button.isEnabled() and card.disk.isHidden()
        assert "No surface map" in card.map_credit.text()
        card.set_target(BODIES[999], states, TIME)
        assert not card.disk.isHidden() and not card.disk.archive
        assert not card.disk.mode.isHidden() and card.disk.mirror.isEnabled()
        card.set_target(BODIES[501], {}, then, pending=True)
        assert "Archive" in card.disk.center.text()
        card.inspect_button.click()
        assert card.disk.isHidden()
    finally:
        card.close()
        app.processEvents()
