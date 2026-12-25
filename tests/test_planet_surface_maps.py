"""Check real source pixels and viewing geometry independently of the renderer."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import tomllib

import numpy as np
from PIL import Image
import pytest

from photometry_app.core.sky_atlas_bodies import BODIES
from photometry_app.core.sky_atlas_ephemeris import PlanetEphemeris
from photometry_app.ui.planet_surfaces import maps, disk_image
from photometry_app.ui.planet_surfaces.archive import CENTERS

ROOT = Path(__file__).resolve().parents[1]
MAPPED = [BODIES[code] for code in CENTERS]


def test_public_map_files_and_credits():
    public = (ROOT / "packaging/public_app_data.txt").read_text().splitlines()
    wheel = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    package_files = wheel["tool"]["setuptools"]["package-data"]["photometry_app"]
    info = json.loads((maps.DATA / "sky_atlas_maps.json").read_text(encoding="utf8"))
    assert set(info["maps"]) == {b.name for b in MAPPED}
    assert public.count("sky_atlas_maps.json") == 1
    for spec in (*info["maps"].values(), info["orientation"], *info["dawn_orientations"],
                 info["rings"], info["hyperion_photo"], info["pluto_moons_photo"]):
        filename = spec["file"]
        assert public.count(filename) == package_files.count("data/" + filename) == 1
        data = (maps.DATA / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == spec["sha256"]
        assert spec["credit"] and spec.get("reference", spec.get("url")).startswith("https://")


@pytest.mark.parametrize("body", MAPPED, ids=lambda b: b.name)
def test_full_resolution_map_sample_and_rotation(body):
    spec = maps.catalog()[body.name]
    assert spec["latitude"] in {"planetocentric", "planetographic"}
    assert bool(spec.get("satellite")) == bool(body.parent_id)
    source = maps.DATA / spec["file"]
    with Image.open(source) as img:
        assert img.width == 2 * img.height
        rgba = np.asarray(img.convert("RGBA"))
    # Check a dispersed set of actual measured source pixels at their centers.
    y, x = np.where((rgba[..., 3] == 255) & (rgba[..., :3].max(axis=2) > 12))
    step = max(1, len(y)//127)
    y, x = y[::step], x[::step]
    lat = (.5 - (y+.5)/rgba.shape[0])*math.pi
    lon = (x+.5)/rgba.shape[1]*math.tau + math.radians(spec["left_east_deg"])
    ratio = body.polar_ratio
    scale = ratio if spec["latitude"] == "planetographic" else 1/ratio
    beta = np.arctan(np.tan(lat)*scale)

    def sample(angle, offset):
        return maps.sample(body.name, np.sin(angle)*np.cos(beta), np.sin(beta),
                           np.cos(angle)*np.cos(beta), offset, ratio, 2048)

    expected = rgba[y, x, :3].astype(float)/255.
    np.testing.assert_allclose(sample(lon, 0.), expected, atol=1.e-6)
    np.testing.assert_allclose(sample(lon-.51, .51+math.tau), expected, atol=1.e-6)
    assert np.std(expected) > .005


@pytest.mark.parametrize("name", ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"])
def test_map_seam_is_continuous_and_opaque_at_both_poles(name):
    seam = math.radians(maps.catalog()[name]["left_east_deg"])
    color = maps.sample(name, np.array([-1e-10, 1e-10]), np.zeros(2), np.ones(2), seam, 1., 512)
    np.testing.assert_allclose(color[0], color[1], atol=1e-6)
    for sign in (1., -1.):
        image = disk_image(name, 101, sign*math.pi/2, 0., 0., seam, 1., "#f000f0")
        center = image.pixelColor(image.width()//2, image.height()//2)
        assert center.alpha() == 255
        assert center.green() > 0


def test_opal_holes_and_corrupt_assets_do_not_invent_features(monkeypatch):
    raster = np.zeros((4, 8, 4), dtype=np.uint8)
    raster[0] = [50, 60, 70, 255]
    raster[3] = [80, 90, 100, 255]
    filled = np.asarray(maps._coverage_rgb(Image.fromarray(raster), {"clouds": True}))
    assert np.all(filled[1] == [60, 70, 80])
    assert np.all(filled[2] == [70, 80, 90])
    monkeypatch.setattr(maps, "catalog", lambda: {"Damaged": {
        "file": "sky_atlas_map_mercury.jpg", "sha256": "invalid",
    }})
    image = disk_image("Damaged", 51, 0, 0, 0, 0, 1., "#dd3311")
    assert image.pixelColor(25, 25).name() == "#dd3311"


def test_sub_observer_longitude_and_latitude_against_horizons():
    import erfa

    reference = json.loads((ROOT / "tests/data/sky_atlas_horizons_meridians.json").read_text())
    rows = reference["rows"]
    observations = {(row["utc"], row["site"]) for row in rows}
    assert {site for _, site in observations} == {"new_york", "santiago"}
    assert {2020, 2026, 2033, 2040} <= {datetime.fromisoformat(t).year for t, _ in observations}
    assert {(r["utc"], r["site"], r["id"]) for r in rows} == {
        (t, site, body.id) for t, site in observations for body in MAPPED
    }
    provider = PlanetEphemeris()
    cases = {}
    try:
        for row in rows:
            t = datetime.fromisoformat(row["utc"])
            key = t, row["site"]
            if key not in cases:
                site = reference["sites"][row["site"]]
                coords = (site["latitude_deg"], site["longitude_deg"], site["elevation_m"])
                cases[key] = provider.sample(t, coords).at(t)
            state = cases[key][row["id"]]
            target = reference["bodies"][str(row["id"])]
            context = (state.body.name, *key)
            assert target["name"] == state.body.name and not state.approximate, context

            # Q14 reports the visible surface. Center light time in the atlas
            # differs by up to one radius/c, or 0.0024° of rotation on Jupiter.
            east = row["longitude"] * {"East": 1, "West": -1}[target["positive"]]
            delta = math.remainder(math.degrees(state.rotation) - east, 360.)
            assert abs(delta) < (.0001 if state.body.parent_id else .003), context

            # Q1 and Q32 give independent ICRF sightlines to the body and its
            # north pole. Q17's angle is relative to true north of date.
            directions = np.radians([row[k] for k in ("ra", "dec", "pole_ra", "pole_dec")])
            latitude = math.degrees(erfa.seps(*directions)) - 90.
            assert math.degrees(state.latitude) == pytest.approx(latitude, abs=.0001), context
            pa_error = math.remainder(state.pole_pa - erfa.pas(*directions), math.tau)
            assert abs(math.degrees(pa_error)) < .0001, context

            # Q14's planetodetic latitude is the normal on the reference
            # spheroid (a,a,c) through the actual triaxial surface point.
            # Check the normal equation at the reported angle. Treating the
            # point as on the spheroid itself would miss Deimos by over 3°.
            axes = target["radii_km"]
            unit = erfa.s2c(state.rotation, state.latitude)
            x, y, z = unit / np.linalg.norm(unit / axes)
            e2 = 1. - (axes[2] / axes[0])**2
            s = math.sin(math.radians(row["latitude"]))
            n = axes[0] / math.sqrt(1. - e2*s*s)
            normal = math.atan2(z + e2*n*s, math.hypot(x, y))
            assert math.degrees(normal) == pytest.approx(row["latitude"], abs=.0001), context

            # Also guard the renderer's planet flattening. Its spherical
            # Mercury model accounts for up to 0.021° in this sample.
            if not state.body.parent_id:
                graphic = math.atan2(z, math.hypot(x, y) * state.body.polar_ratio**2)
                if state.body.id == 2000004:
                    # Vesta has unequal equatorial axes. The oblate drawing
                    # uses the longer one. The triaxial normal is checked above.
                    assert state.body.polar_ratio == pytest.approx(axes[2] / axes[0])
                    assert math.degrees(graphic) == pytest.approx(row["latitude"], abs=.28), context
                else:
                    assert math.degrees(graphic) == pytest.approx(row["latitude"], abs=.03), context
    finally:
        provider.close()
