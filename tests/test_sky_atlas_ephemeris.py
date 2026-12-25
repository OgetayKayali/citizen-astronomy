"""Offline JPL Horizons comparisons and numerical checks for the atlas."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path

import numpy as np
import pytest

from photometry_app.core import sky_atlas_ephemeris as ephemeris
from photometry_app.core.sky_atlas_bodies import BODIES, PLANETS


REFERENCE = json.loads((Path(__file__).parent / "data/sky_atlas_horizons.json").read_text("utf8"))
UTC0 = datetime(2026, 1, 10, 5, tzinfo=UTC)
SITE = (40.7, -74., 10.)


@pytest.fixture(scope="module")
def provider():
    reader = ephemeris.PlanetEphemeris()
    try:
        yield reader
    finally:
        reader.close()


def separation_arcsec(lon, lat, ref_lon, ref_lat):
    """Great-circle residual with no wrap or polar singularity."""
    a, b = math.radians(lat), math.radians(ref_lat)
    hav = math.sin((a - b) / 2)**2 + math.cos(a)*math.cos(b)*math.sin(math.radians(lon-ref_lon) / 2)**2
    return 7200 * math.degrees(math.asin(math.sqrt(min(1., hav))))


def test_horizons_observer_tables(provider):
    states = {}
    seen = set()
    for row in REFERENCE["rows"]:
        location = row.get("site", REFERENCE["site"])
        site = (location["latitude_deg"], location["longitude_deg"], location["elevation_m"])
        utc = datetime.fromisoformat(row["utc"])
        if (utc, site) not in states:
            states[utc, site] = provider.sample(utc, site).at(utc)
        body_id = row["body_id"]
        state = states[utc, site][body_id]
        seen.add(body_id)
        case = (utc, site, state.body.name)
        assert not state.approximate, case
        assert separation_arcsec(state.ra_deg, state.dec_deg, row["ra_deg"], row["dec_deg"]) <= 1., case
        assert separation_arcsec(state.azimuth, state.altitude, row["az_deg"], row["alt_deg"]) <= 5., case
        assert 0 <= state.illumination <= 1, case
        # Horizons quantity 13 uses the longest equatorial radius. We draw
        # moons with mean radii. The absolute allowance covers triaxial moons,
        # especially Hyperion (135 km mean versus about 180 km equatorial).
        absolute = .015 if body_id == 607 else .004 if state.body.parent_id else 0.
        if row["diameter_arcsec"] is None:
            # No Horizons angular diameter for Pluto's small moons or these TNOs.
            assert body_id in (902, 903, 904, 905, 2136108, 2136199, 2136472)
            assert 0 < state.diameter_arcsec < .1
        else:
            assert state.diameter_arcsec == pytest.approx(row["diameter_arcsec"], rel=.01, abs=absolute), case
        if state.body.parent_id:
            # Quantity 6 is rounded to 0.001 arcsec. The ICRF tangent plane
            # differs from the required apparent coordinates of date.
            assert state.east_arcsec == pytest.approx(row["x_arcsec"], abs=.002), case
            assert state.north_arcsec == pytest.approx(row["y_arcsec"], abs=.002), case
            flag = row["visibility"]
            assert state.transiting == (flag == "t"), case
            assert state.occulted == (flag in ("O", "U")), case
            assert state.eclipsed == (flag in ("u", "U")), case
    assert seen == set(BODIES)


def test_interpolated_positions_between_samples(provider):
    when = UTC0 + timedelta(seconds=150)
    interpolated = provider.sample(UTC0, SITE).at(when)
    direct = provider.sample(when, SITE, step=30, span=60).at(when)
    for code in direct:
        a, b = interpolated[code], direct[code]
        assert separation_arcsec(a.ra_deg, a.dec_deg, b.ra_deg, b.dec_deg) < .005, a.body.name
        assert abs(a.east_arcsec - b.east_arcsec) < .005, a.body.name
        assert abs(a.north_arcsec - b.north_arcsec) < .005, a.body.name


def test_apparent_offset_wraps_at_the_meridian(monkeypatch):
    monkeypatch.setattr(ephemeris, "horizon_matrix", lambda *args: np.eye(3))
    # For an equatorial observer the apparent longitude comes from east/up.
    # Place Jupiter and Io one arcsecond either side of the arctan2 branch.
    eps = math.radians(1 / 3600)
    local = np.array([[eps, .4, -1.], [-eps, .4, -1.]]) * 5 * ephemeris.AU_KM
    samples = np.column_stack((local, local, -local, np.full(2, 99.)))
    window = ephemeris.SampleWindow((0., 0., 0.), np.array([UTC0.timestamp(), UTC0.timestamp()+1]),
                                    [BODIES[599], BODIES[501]], set(), np.stack((samples, samples)))
    io = window.at(UTC0)[501]
    assert io.east_arcsec == pytest.approx(2 / math.hypot(1., .4))
    assert io.north_arcsec == pytest.approx(0.)


def test_oblate_limb_and_shadow_are_independent(provider):
    states = provider.sample(UTC0, SITE).at(UTC0)
    planet = replace(states[599], pole_pa=0., latitude=0., diameter_arcsec=40.,
                     distance_km=4*ephemeris.AU_KM)
    moon = replace(states[501], diameter_arcsec=1., distance_km=planet.distance_km + 1.e6)

    def classify(offset, target=moon, solar_au=5.):
        # 70,550 km off the shadow axis. The satellite center falls inside
        # the umbra when the Sun is 5 AU away, outside when it is 4 AU away.
        return ephemeris._moon_state(target, planet, offset, offset, np.array([70550., 0., 1.e6]),
                                     np.array([0., 0., -1.]), solar_au*ephemeris.AU_KM)

    assert classify((19.3, 0.)).occulted
    assert not classify((0., 19.3)).occulted
    assert classify((0., 18.7)).partial
    assert classify((0., 0.), replace(moon, distance_km=planet.distance_km - 1.e6)).transiting
    assert classify((30., 0.)).eclipsed
    assert not classify((30., 0.), solar_au=4.).eclipsed


@pytest.mark.parametrize("key", [501, 901, 999, 2000001, 2136199])
def test_card_and_render_altitudes_agree(provider, key):
    dates = [UTC0 + timedelta(minutes=i) for i in (0, 30, 60)]
    window = provider.sample(UTC0, SITE)
    expected = [window.at(date)[key].altitude for date in dates]
    actual = ephemeris.altitude_track(BODIES[key], dates, SITE)
    np.testing.assert_allclose(actual, expected, atol=1./3600, rtol=0.)


def test_small_body_brightness_against_horizons_quantity_9(provider):
    states = provider.sample(UTC0, SITE).at(UTC0)
    for code, expected in ((2000001, 8.972), (2000004, 7.775), (999, 14.566), (901, 16.451)):
        assert states[code].magnitude == pytest.approx(expected, abs=.002)


def test_unavailable_system_keeps_other_moons_and_planet(monkeypatch):
    original = Path.open

    def open_except_jupiter(path, *args, **kwargs):
        if path.name == "sky_atlas_jup365.bsp":
            raise FileNotFoundError(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_except_jupiter)
    reader = ephemeris.PlanetEphemeris()
    try:
        states = reader.sample(UTC0, SITE).at(UTC0)
        assert states[599].approximate and 501 not in states
        assert not states[606].approximate
        assert ephemeris.altitude_track(BODIES[501], [UTC0], SITE) is None
        track = ephemeris.altitude_track(BODIES[599], [UTC0], SITE)
        assert track[0] == pytest.approx(states[599].altitude, abs=1./3600)
    finally:
        reader.close()


def test_missing_manifest_falls_back_to_planets(tmp_path):
    reader = ephemeris.PlanetEphemeris(tmp_path)
    states = reader.sample(UTC0, SITE, span=300).at(UTC0)
    assert set(states) == {body.id for body in PLANETS}
    assert all(s.approximate and math.isfinite(s.altitude) for s in states.values())
    # Even approximate RA/Dec follows the astrometric convention. Returning
    # apparent GCRS coordinates here would put Mercury about 21 arcsec off.
    mercury = next(row for row in REFERENCE["rows"] if row["body_id"] == 199
                   and datetime.fromisoformat(row["utc"]) == UTC0)
    assert separation_arcsec(states[199].ra_deg, states[199].dec_deg,
                             mercury["ra_deg"], mercury["dec_deg"]) < 5.


@pytest.mark.parametrize("boundary", [ephemeris.START, ephemeris.END])
@pytest.mark.filterwarnings("ignore:.*dubious year:erfa.ErfaWarning")
@pytest.mark.filterwarnings("ignore:Tried to get polar motions:astropy.utils.exceptions.AstropyWarning")
def test_coverage_boundary_does_not_expose_padding(provider, boundary):
    right = datetime.fromtimestamp(boundary, UTC)
    left = right - timedelta(microseconds=1)
    for date, outside in ((left, right), (right, left)):
        window = provider.sample(date, SITE, span=600)
        states = window.at(date)
        covered = ephemeris.START <= date.timestamp() < ephemeris.END
        for code in (501, 999, 901, 2000001, 2136199):
            assert (code in states) == covered
            if not covered:
                assert ephemeris.altitude_track(BODIES[code], [date], SITE) is None
        assert states[599].approximate != covered
        with pytest.raises(ValueError, match="outside"):
            window.at(outside)
