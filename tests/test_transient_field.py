"""Independent comparison stars, WCS registration and end-to-end host fits."""
from __future__ import annotations

import csv
from types import SimpleNamespace

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pytest
from scipy.signal import fftconvolve

from photometry_app.core.settings import AppSettings
from photometry_app.core.transient import search_transients_in_folder
from photometry_app.core.transient_export import export_transient_curves
from photometry_app.core.transient_field import (
    FieldStars, _aperture_fluxes, _offset, _psf_model, measure_stars, solve_scales,
)
from photometry_app.core.transient_scene import _Stamp, _apply_field
from photometry_app.core.transient_photometry import FrameProfile


HEADER = dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=114., CRVAL2=16.,
              CRPIX1=161., CRPIX2=161., CDELT1=-.25/3600, CDELT2=.25/3600,
              FILTER="r", EXPTIME=40., GAIN=40., SATURATE=4000.)
PROFILE = FrameProfile(4., 0., 3., 1., 4000., 40., False)
OUTSIDE = [(x, y) for x in range(38, 300, 60) for y in range(38, 300, 60)
           if x < 80 or x > 240 or y < 80 or y > 240]


def _kernel(width):
    y, x = np.mgrid[-18:19, -18:19]
    return (1+4*(x*x+y*y)*(2**(1/3.5)-1)/width**2)**-3.5


def _stars(data, scale=1., width=4., gradient=0.):
    for i, (x, y) in enumerate(OUTSIDE):
        profile = _kernel(width + gradient*(x-160))
        data[y-18:y+19, x-18:x+19] += scale*(13000+i*700)*profile/profile.sum()


def test_field_shape_needs_predictive_stars_and_rejects_contaminants():
    data = np.zeros((320, 320))
    _stars(data, gradient=.0025)
    data[38, 38] = PROFILE.saturation
    data[39, 98] = np.nan
    data[38, 218] = 1700.  # spike
    data[142:179, 142:179] = 2300*_kernel(4.)
    hosts = [[160, 160], [np.nan, np.nan]]
    stars = measure_stars(data, PROFILE, hosts)
    assert stars.model == "spatial"
    assert all(min(np.linalg.norm(stars.xy-xy, axis=1)) > 4
               for xy in ((38, 38), (98, 38), (218, 38), (160, 160)))
    for x in (50, 260):
        half_width = .5*(4+.0025*(x-160))
        assert stars.kernel([x, 160], half_width, 0.) == pytest.approx(.5, abs=.015)
    assert measure_stars(data, PROFILE, hosts, spatial=False).model == "global"
    assert measure_stars(np.zeros_like(data), PROFILE, hosts) is None


def _solve(science):
    contexts, catalogs = [], []
    # The first and third visits share no stars. One dither bridges them.
    for i, (indices, scale) in enumerate(((range(12), 1.), (range(5, 16), .8),
                                          (range(12, 20), 1.2), (range(6, 14), science),
                                          (range(20, 25), 1.5))):
        idx = np.array(list(indices))
        wcs = WCS(fits.Header(HEADER))
        wcs.wcs.crpix += [4*i, -5*i]
        xy = np.column_stack((20+10*idx+4*i+.3*i, 80+idx-5*i))
        flux = scale*(idx+100.)
        if i == 3:
            flux[0] *= 5.
        contexts.append(SimpleNamespace(profile=PROFILE, wcs=wcs, frame_result=SimpleNamespace(
            registration_dx_px=.3*i, registration_dy_px=0.)))
        catalogs.append(FieldStars(xy, flux, np.full(len(idx), 60.), np.zeros(2), np.zeros((1, 4)), .01))
    solve_scales(contexts, catalogs, 3)
    return catalogs


def test_dither_partial_overlap_variable_and_no_science_leakage():
    catalogs = _solve(.62)
    np.testing.assert_allclose([s.scale for s in catalogs[:4]], [1., .8, 1.2, .62])
    assert catalogs[3].matches == 7
    assert catalogs[4].scale is None
    assert [s.scale for s in catalogs[:3]] == [s.scale for s in _solve(1.44)[:3]]


class _Offline:
    def query_gaia_stars_limited(self, *_args, **_kwargs):
        return []


def _images(folder, flux, stars=True):
    rng = np.random.default_rng(81027)
    y, x = np.mgrid[:320, :320]
    galaxy = 650*np.exp(-np.hypot((x-160)/15, (y-160)/12))
    scales = [1., .93, 1.1, 1.08, .96, 1.21, .85]
    for i, scale in enumerate(scales):
        width = 3.9+.10*(i % 3)
        kernel = _kernel(width)
        scene = galaxy.copy()
        if i >= 5:
            scene[160, 160] += flux
        data = scale*fftconvolve(scene, kernel/kernel.sum(), mode="same")
        if stars and i != 4:
            _stars(data, scale, width)
        data += rng.normal(0., 3., data.shape)
        header = fits.Header(HEADER)
        header["HIERARCH CHIP.SEEING"] = (width, "FWHM in pixels")
        header["DATE-OBS"] = f"2025-12-0{i+1}T01:00:00"
        fits.writeto(folder/f"e{i}.fits", data.astype("f4"), header)
    return scales


def _run(folder, **kwargs):
    return search_transients_in_folder(folder, AppSettings.from_root(folder), catalog_service=_Offline(),
                                       edge_margin_fraction=.25, reference_frame_count=5, **kwargs)


def test_calibrators_outside_search_area_and_partial_scale_export(tmp_path):
    scales = _images(tmp_path, 2200.)
    result = _run(tmp_path)
    frames = result.frame_results
    assert frames[4].field_psf is None and frames[4].field_scale is None
    for i in (0, 1, 2, 3, 5, 6):
        assert frames[i].field_star_count >= 10
        assert frames[i].field_matches >= 10
        assert frames[i].field_scale/frames[0].field_scale == pytest.approx(scales[i], rel=.02)
    event, = [c.difference for c in result.candidates if c.difference and c.difference.joint_fit]
    assert event.field_calibration
    assert event.snr > 5
    assert len(event.references) == 5
    assert np.hypot(event.ra_deg-114., event.dec_deg-16.)*3600 <= .4
    path = tmp_path/"curves.csv"
    export_transient_curves(result, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["difference_method"] == "joint_host"]
    assert rows and rows[0]["field_calibration"] == "1"
    assert any(r["field_scale"] and float(r["field_scale_error"]) > 0 for r in rows)
    profiles_only = _run(tmp_path, field_photometry=False)
    assert [f.field_star_count for f in profiles_only.frame_results] == [f.field_star_count for f in frames]
    assert all(f.field_scale is None and f.field_matches == 0 for f in profiles_only.frame_results)
    assert any("brightness calibration is off" in note for note in profiles_only.notes)
    for options in (dict(field_calibration=False), dict(covariance_fit=False)):
        previous = _run(tmp_path, **options)
        assert all(f.field_psf is None and f.field_scale is None for f in previous.frame_results)


def test_static_nucleus_and_outside_stars_create_no_candidates(tmp_path):
    _images(tmp_path, 0.)
    result = _run(tmp_path)
    assert not result.candidates
    assert any(f.field_scale for f in result.frame_results)


def test_sparse_fallback_retains_the_previous_result(tmp_path):
    _images(tmp_path, 2200., stars=False)
    previous = _run(tmp_path, field_calibration=False)
    current = _run(tmp_path)
    assert not any(f.field_psf for f in current.frame_results)
    assert previous.candidates
    assert [c.difference.snr for c in current.candidates if c.difference] == [
        c.difference.snr for c in previous.candidates if c.difference]


def test_psf_plane_rejects_diagonal_star_distribution():
    u = np.linspace(-.9, .9, 24)
    center = np.full(2, 500.)
    xy = center + np.column_stack((u, .2+.8*u))*center
    values = np.column_stack((np.log(4.)+.07*u, np.full(24, np.log(3.5)), u*.02, u*.01))
    coefficients, _ = _psf_model(xy, values, center, spatial=True)
    assert len(coefficients) == 1


def test_stellar_scale_requires_consistent_repeated_photometry():
    assert _offset(np.zeros(3), np.ones(3)) is None
    assert _offset(np.linspace(-.3, .3, 10), np.ones(10)) is None
    assert _offset(np.array([.2, .2, .2, np.nan, .7]), np.ones(5)) is None


def test_integrated_stellar_counts_follow_native_pixel_area_and_scene_coverage():
    catalogs = _solve(1.2)
    # Newly solved scales are integrated star counts. The resampled
    # surface brightness also depends on each stamp's local Jacobian.
    xy = np.column_stack((np.arange(6)*10., np.arange(6)*5.))
    contexts = []
    for i, stars in enumerate(catalogs):
        stars.xy = xy
        stars.flux = np.ones(6)*(1.2 if i == 3 else 1.)
        stars.strength = np.ones(6)*40
        stars.scale = stars.scale_error = None
        stars.matches = 0
        frame = SimpleNamespace(registration_dx_px=0., registration_dy_px=0.)
        contexts.append(SimpleNamespace(profile=PROFILE, wcs=WCS(fits.Header(HEADER)), frame_result=frame))
    def stamp(i):
        return _Stamp(i, np.ones((9, 9)), np.ones((9, 9)), 1., native_area=1.21 if i == 3 else 1.)
    complete = [stamp(i) for i in range(5)]
    incomplete = [stamp(i) for i in (1, 3, 4)]
    _apply_field([complete, incomplete], 3, catalogs, contexts, [])
    assert contexts[3].frame_result.field_scale == pytest.approx(1.2)
    assert complete[3].calibration == pytest.approx(1.2/1.21)
    assert all(s.calibration is None for s in incomplete)


@pytest.mark.parametrize("bad", [np.nan, PROFILE.saturation])
def test_recentering_onto_bad_corner_cannot_poison_other_psfs(bad):
    data = np.zeros((320, 320))
    _stars(data)
    xy = np.array(OUTSIDE, dtype=float)
    xy[0, 0] += .6  # New footprint starts one pixel farther right.
    stars = FieldStars(xy, np.ones(len(xy)), np.full(len(xy), 50.), np.array([160., 160.]),
                       np.array([[np.log(4.), np.log(3.5), 0., 0.]]), .01)
    half = int(np.ceil(2.8*PROFILE.fwhm))
    data[38-half, 39+half] = bad
    with np.errstate(invalid="raise"):
        flux = _aperture_fluxes(data, stars, PROFILE)
    assert np.isnan(flux[0])
    assert np.isfinite(flux[1:]).all()
    assert stars.correction is not None and np.isfinite(stars.correction).all()
    y, x = np.mgrid[-6:7, -6:7]
    kernel = stars.kernel([160, 160], x, y)
    assert np.isfinite(kernel).all() and kernel.sum() > 0
