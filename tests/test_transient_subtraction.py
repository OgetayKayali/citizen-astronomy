"""End-to-end tests of the matched-reference path on offline FITS sequences."""
from __future__ import annotations

import csv
import json
from unittest.mock import patch

from astropy.io import fits
import numpy as np
import pytest

from photometry_app.core.settings import AppSettings
from photometry_app.core.transient import search_transients_in_folder
from photometry_app.core.transient_export import export_transient_curves
from photometry_app.core.transient_psf import fit_field
from photometry_app.core.transient_subtraction import _Registration, _Tile, _difference, _peaks


class _Offline:
    def query_gaia_stars_limited(self, *_args, **_kwargs):
        return []


def _run(root, **options):
    return search_transients_in_folder(root, AppSettings.from_root(root),
                                       catalog_service=_Offline(), **options)


def _sequence(root, *, event=680., sparse=False, count=5, active=(1,), varying=False):
    """Changing throughput, seeing, sky, dithers and residual WCS translations."""
    rng = np.random.default_rng(119)
    yy, xx = np.indices((212, 224))
    stars = [(x+rng.uniform(-1, 1), y+rng.uniform(-1, 1), rng.uniform(1800, 4700))
             for x in range(24, 211, 35) for y in range(23, 196, 32)
             if np.hypot(x-112, y-106) > 36]
    for i in range(count):
        sigma = (1.35, 1.15, 1.5, 1.23, 1.1, 1.25, 1.4)[i]
        light = (1., .86, 1.12, 1.14, .93, .9, .97)[i]
        dx, dy = .45*i, -.8*i
        header = fits.Header(dict(
            FILTER="r", EXPTIME=40., GAIN=18., FWHM=2.355*sigma,
            CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=114., CRVAL2=16.,
            CRPIX1=113+dx, CRPIX2=107+dy, CDELT1=-1/3600, CDELT2=1/3600,
        ))
        header["DATE-OBS"] = f"2025-12-0{i+1}T01:00:00"
        x, y = xx-dx-.052*i, yy-dy+.038*i
        image = rng.normal(180+3*i, 2., xx.shape)
        # A resolved galaxy with a nearly flat core. Its central surface
        # brightness exceeds the peak of the added source.
        if not sparse:
            image += light * 56*np.exp(-.5*(((x-112)/10)**2 + ((y-106)/7)**2))
        sources = stars[:3] if sparse else stars.copy()
        flux = (max(-event, 0.) if i not in active else max(event, 0.))
        sources.append((112, 106, flux))
        for cx, cy, total in sources:
            width = sigma * (1 + (-1)**i * .002*(cx-112)) if varying else sigma
            profile = np.exp(-((x-cx)**2+(y-cy)**2)/(2*width**2))
            image += light*total*profile/(2*np.pi*width**2)
        fits.writeto(root/f"e{i}.fits", image.astype("f4"), header)


def test_matched_nucleus_and_export(tmp_path):
    _sequence(tmp_path)
    result = _run(tmp_path)
    assert len(result.candidates) == 1, result.notes
    candidate = result.candidates[0]
    peak = candidate.difference
    assert peak and peak.source_path.name == "e1.fits" and peak.snr > 5
    assert abs(peak.ra_deg-114)*3600 < .6 and abs(peak.dec_deg-16)*3600 < .6
    assert len(peak.references) == 4 and peak.source_path not in peak.references
    assert len(candidate.measurements) == 5
    assert candidate.variability_snr == peak.snr
    sci, ref, residual = peak.stamps
    np.testing.assert_allclose(sci-ref, residual, atol=.001)
    assert residual[len(residual)//2, len(residual)//2] == peak.flux
    assert all(f.subtraction_scale for f in result.frame_results)
    dx = [f.registration_dx_px for f in result.frame_results]
    assert dx[-1]-dx[0] == pytest.approx(.208, abs=.09)
    path = tmp_path/"curve.csv"
    assert export_transient_curves(result, path) == 5
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    events = [r for r in rows if r["difference_snr"]]
    assert len(events) == 1
    event = events[0]
    assert event["file"] == "e1.fits"
    assert float(event["difference_flux"]) == peak.flux
    assert float(event["relative_flux"]) != peak.flux
    assert json.loads(event["reference_files_json"]) == [p.name for p in peak.references]
    assert all(r["subtraction_anchor"] == peak.anchor.name for r in rows)
    # A target on a tile boundary must be emitted once, at the same position.
    with patch("photometry_app.core.transient_subtraction._TILE", 112):
        tiled = _run(tmp_path)
    assert len(tiled.candidates) == 1
    assert tiled.candidates[0].difference.flux == pytest.approx(peak.flux, rel=.01)


def test_negative_difference_keeps_the_fading_epoch(tmp_path):
    _sequence(tmp_path, event=-1200.)
    result = _run(tmp_path)
    assert len(result.candidates) == 1
    peak = result.candidates[0].difference
    assert peak and peak.snr < -8 and peak.source_path.name == "e1.fits"
    assert peak.source_path not in peak.references


def test_static_field_and_cancellation(tmp_path):
    _sequence(tmp_path, event=0.)
    result = _run(tmp_path)
    assert not result.candidates
    assert any(n.startswith("PSF subtraction used 5/5") for n in result.notes)
    log = []
    with pytest.raises(RuntimeError, match="cancelled"):
        _run(tmp_path, progress_callback=log.append,
             cancel_callback=lambda: any(s.startswith("[Subtract]") for s in log))


def test_sparse_sequence_keeps_direct_detection(tmp_path):
    _sequence(tmp_path, sparse=True)
    fallback = _run(tmp_path)
    direct = _run(tmp_path, use_subtraction=False)
    assert any(n.startswith("No reliable matched reference") for n in fallback.notes)
    assert len(fallback.candidates) == 1 and fallback.candidates == direct.candidates
    assert fallback.candidates[0].difference is None


def test_single_reference_is_allowed_for_two_frames(tmp_path):
    _sequence(tmp_path, count=2, event=1200.)
    result = _run(tmp_path)
    assert len(result.candidates) == 1
    peak = result.candidates[0].difference
    assert peak and peak.source_path not in peak.references and len(peak.references) == 1


def test_reference_size_and_band_isolation(tmp_path):
    _sequence(tmp_path, count=7)
    image, header = fits.getdata(tmp_path/"e1.fits", header=True)
    header["FILTER"] = "g"
    fits.writeto(tmp_path/"unrelated.fits", image, header)
    result = _run(tmp_path)
    assert len(result.candidates) == 1
    peak = result.candidates[0].difference
    assert peak is not None
    assert len(set(peak.references)) == 5
    assert peak.source_path not in peak.references
    assert tmp_path/"unrelated.fits" not in peak.references
    assert len(result.candidates[0].measurements) == 7


def test_invalid_member_cannot_change_flux_error_or_halo_at_target():
    shape = (51, 51)
    psf = np.full((3, 3), 1/9, dtype="f4")

    def tile(i):
        frame = _Registration(i, psf, 2., np.zeros(2), 1., 2., 10., shape)
        return _Tile(np.zeros(shape, "f4"), np.ones(shape, bool), frame, np.zeros(shape, "f4"))

    science, ref, defect = map(tile, range(3))
    science.image[25, 25] = 30
    defect.valid[25, 26] = False
    defect.halo[25, 25] = 1e6
    defect.image[25, 26] = 1e6
    a = _difference(science, [ref])
    b = _difference(science, [ref, defect])
    assert b[2][25, 25] == 1 and b[2][10, 10] == 3
    np.testing.assert_allclose([v[25, 25] for v in a], [v[25, 25] for v in b], atol=.01)
    assert np.isinf(_difference(science, [defect])[1][25, 25])


def test_dipole_and_linear_trail_rejection():
    y, x = np.indices((51, 51))
    star = 20*np.exp(-((x-25)**2+(y-25)**2)/6)
    err = np.ones_like(star)
    assert len(list(_peaks(star, err, 5., 3.))) == 1
    assert not list(_peaks(star-np.roll(star, 4, axis=0), err, 5., 3.))
    assert not list(_peaks(20*np.exp(-(x-25)**2/6), err, 5., 3.))


def test_spatial_psf_predicts_varying_width_and_preserves_flat_sky():
    yy, xx = np.mgrid[-9:10, -9:10]
    radius = np.hypot(yy, xx)
    rng = np.random.default_rng(148)
    positions = rng.uniform(0, 200, (118, 2))
    widths = 1.1+.003*positions[:, 0]
    stamps = np.exp(-.5*(radius/widths[:, None, None])**2)
    stamps += rng.normal(0, .004, stamps.shape)
    stamps[::11, 10, 11] += .9
    model = fit_field(stamps, positions, (201, 201), 3.3, radius)
    assert model and model.degree == 2
    heights = model.height(np.array([[20., 45.], [180., 45.]]))
    assert heights[0] > 1.6*heights[1]
    tile = model.on_tile(16, 48, (44, 102))
    other = model.on_tile(41, 48, (44, 77))
    image = np.ones((44, 102), dtype="f4")
    flat = tile.convolve(image)
    np.testing.assert_allclose(flat[10:-10, 10:-10], 1., atol=1e-5)
    np.testing.assert_allclose(other.weights, tile.weights[:, 25:], atol=1e-6)
    # The center response of two symmetric PSFs is their inner product.
    expected = tile.inner(tile, None)
    psf = np.einsum("i,ijk->jk", tile.weights[20, 41], tile.kernels)
    assert expected[20, 41] == pytest.approx(np.sum(psf**2), rel=1e-5)
    assert fit_field(stamps[:10], positions[:10], (201, 201), 3.3, radius) is None
    positions[:, 1] = 100.
    assert fit_field(stamps, positions, (201, 201), 3.3, radius) is None


def test_stack_uses_only_earlier_images_and_records_roles(tmp_path):
    _sequence(tmp_path, count=7, active=(5, 6), event=1100.)
    # Acquisition time wins over filename order.
    (tmp_path/"e0.fits").rename(tmp_path/"z_first.fits")
    result = _run(tmp_path, reference_frame_count=5)
    assert len(result.candidates) == 1, result.notes
    peak = result.candidates[0].difference
    assert peak and peak.pre_event and peak.snr > 5
    paths = {f.source_path for f in result.frame_results if f.is_reference}
    assert len(paths) == 5 and paths == set(peak.references)
    assert peak.source_path not in paths and peak.anchor in paths
    assert peak.source_path.name in ("e5.fits", "e6.fits")
    assert all(f.source_path not in paths for f in result.frame_results[5:])
    path = tmp_path/"curves.csv"
    assert export_transient_curves(result, path) == 7
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["reference_role"] for r in rows] == ["reference"]*5 + ["science"]*2
    event, = [r for r in rows if r["difference_flux"]]
    assert event["difference_reference_mode"] == "pre_event"
    assert event["difference_psf_model"] in ("global", "spatial")


def test_spatial_stack_recovers_change_with_reversing_seeing_gradient(tmp_path):
    _sequence(tmp_path, varying=True, count=7, active=(5, 6), event=1100.)
    result = _run(tmp_path, reference_frame_count=5, spatial_psf=True)
    assert any(frame.spatial_psf for frame in result.frame_results)
    peaks = [row.difference for row in result.candidates if row.difference and
             np.hypot(row.difference.ra_deg-114, row.difference.dec_deg-16)*3600 < 1.]
    peak, = peaks
    assert peak.spatial_psf and peak.pre_event and peak.snr > 5
    assert {path.name for path in peak.references} == {f"e{i}.fits" for i in range(5)}
    assert peak.source_path.name in ("e5.fits", "e6.fits")
    science, reference, diff = peak.stamps
    np.testing.assert_allclose(science-reference, diff, atol=.001)


def test_bad_early_visit_cannot_promote_the_first_science_image(tmp_path):
    _sequence(tmp_path, count=7, active=(4, 5, 6), event=1100.)
    path = tmp_path/"e1.fits"
    fits.writeto(path, np.zeros((212, 224), dtype="f4"), fits.getheader(path), overwrite=True)
    result = _run(tmp_path, reference_frame_count=4)
    assert any(note.startswith("Skipped measurement") for note in result.notes)
    peak = result.candidates[0].difference
    assert {f.name for f in peak.references} == {"e0.fits", "e2.fits", "e3.fits"}


@pytest.mark.parametrize("missing", [True, False])
def test_stack_requires_unambiguous_times(tmp_path, missing):
    _sequence(tmp_path)
    with fits.open(tmp_path/"e3.fits", mode="update") as f:
        if missing:
            del f[0].header["DATE-OBS"]
        else:
            f[0].header["DATE-OBS"] = "2025-12-03T01:00:00"
    result = _run(tmp_path, reference_frame_count=3)
    assert not result.candidates
    assert any("distinct DATE-OBS" in note for note in result.notes)


def test_fixed_stack_limits_and_no_later_visit(tmp_path):
    _sequence(tmp_path)
    for count in (-2, 1, 33):
        with pytest.raises(ValueError):
            _run(tmp_path, reference_frame_count=count)
    with pytest.raises(ValueError):
        _run(tmp_path, reference_frame_count=2, use_subtraction=False)
    result = _run(tmp_path, reference_frame_count=5)
    assert not result.candidates and any("No later visit" in note for note in result.notes)


def test_stack_mask_accounting_above_eight_and_noise_floor():
    shape = (41, 41)
    psf = np.full((3, 3), 1/9, dtype="f4")

    def frame(i):
        reg = _Registration(i, psf, 2., np.zeros(2), 1., 1., None, shape)
        return _Tile(np.zeros(shape, "f4"), np.ones(shape, bool), reg, np.zeros(shape, "f4"))

    refs = [frame(i) for i in range(32)]
    for ref in refs[:-1]:
        ref.valid[12, 12] = False
    _, error, members, _ = _difference(frame(32), refs, deep=True)
    assert int(members[28, 28]) == (1 << 32)-1
    assert members[12, 12] == 0 and np.isinf(error[12, 12])
    # The repeated science side stays in the variance even with many inputs.
    assert error[28, 28] == pytest.approx(.9*3*np.sqrt(1+1/32), rel=1e-5)
