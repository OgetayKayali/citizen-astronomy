"""End-to-end checks on small, star-poor galaxy cutouts."""
from __future__ import annotations

import csv
import json
from unittest.mock import patch

from astropy.io import fits
import numpy as np
import pytest
from scipy.signal import fftconvolve

from photometry_app.core.settings import AppSettings
from photometry_app.core.transient import search_transients_in_folder
from photometry_app.core.transient_export import export_transient_curves
from photometry_app.core.transient_photometry import detect_peaks


class _Offline:
    def query_gaia_stars_limited(self, *_args, **_kwargs):
        return []


def _field(tmp_path, flux=2200., masked=(), offset=(0, 0)):
    """Off-center galaxy and no alignment stars. A change on both later visits."""
    rng = np.random.default_rng(1783)
    y, x = np.mgrid[:174, :193]
    gal = 380*np.exp(-np.hypot((x-65)/16, (y-103)/13))
    gal += 120*np.exp(-((x-65)**2+(y-103)**2)/72)
    yy, xx = np.mgrid[-18:19, -18:19]
    for i, width in enumerate((3.9, 4.25, 4., 3.95, 4.1, 4.1, 3.9)):
        kernel = (1+4*(xx**2+yy**2)*(2**(1/3.5)-1)/width**2)**-3.5
        image = gal.copy()
        if i >= 5:
            image[103+offset[1], 65+offset[0]] += flux
        data = fftconvolve(image, kernel/kernel.sum(), mode="same")
        data += rng.normal(0., 3., data.shape)
        if i in masked:
            data[102:105, 65] = np.nan
        h = fits.Header(dict(
            CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=114., CRVAL2=16.,
            CRPIX1=66., CRPIX2=104., CDELT1=-.25/3600, CDELT2=.25/3600,
            FILTER="r", EXPTIME=40., GAIN=40.,
        ))
        h["HIERARCH CHIP.SEEING"] = (width, "FWHM in pixels")
        h["DATE-OBS"] = f"2025-12-0{i+1}T01:00:00"
        fits.writeto(tmp_path/f"e{i}.fits", data.astype("f4"), h)


def _run(folder, count=5, **kwargs):
    return search_transients_in_folder(folder, AppSettings.from_root(folder), catalog_service=_Offline(),
                                       reference_frame_count=count, **kwargs)


def test_star_poor_galaxy_fit_and_export(tmp_path):
    _field(tmp_path)
    result = _run(tmp_path)
    assert any(note.startswith("Joint fit used") for note in result.notes)
    peak, = [c.difference for c in result.candidates if c.difference and c.difference.joint_fit]
    assert peak.pre_event and peak.snr > 5
    assert peak.source_path.name in {"e5.fits", "e6.fits"}
    assert {f.name for f in peak.references} == {f"e{i}.fits" for i in range(5)}
    assert np.hypot(peak.ra_deg-114, peak.dec_deg-16)*3600 < .4
    assert peak.flux == pytest.approx(2200., rel=.3)
    science, galaxy, residual = peak.stamps
    np.testing.assert_allclose(science-galaxy, residual, atol=.0001)
    export_transient_curves(result, tmp_path/"events.csv")
    with (tmp_path/"events.csv").open(encoding="utf-8-sig", newline="") as stream:
        event, = [r for r in csv.DictReader(stream) if r["difference_method"] == "joint_host"]
    assert event["difference_psf_model"] == "local"
    if peak.joint_snr:
        assert float(event["joint_snr"]) == peak.joint_snr
        assert json.loads(event["joint_science_files_json"]) == ["e5.fits", "e6.fits"]
    assert all(not c.difference or not c.difference.joint_fit
               for c in _run(tmp_path, joint_fit=False).candidates)


def test_constant_resolved_host(tmp_path):
    _field(tmp_path, 0.)
    result = _run(tmp_path)
    assert not result.candidates
    assert any(note.startswith("Joint fit used") for note in result.notes)


def test_masked_visits_are_never_fitted(tmp_path):
    _field(tmp_path, masked=(0, 6))
    result = _run(tmp_path)
    peak, = [c.difference for c in result.candidates if c.difference and c.difference.joint_fit]
    assert peak.source_path.name == "e5.fits" and not peak.joint_snr
    assert {p.name for p in peak.references} == {f"e{i}.fits" for i in range(1, 5)}


@pytest.mark.parametrize("count", [0, 2])
def test_joint_fit_requires_three_designated_earlier_visits(tmp_path, count):
    _field(tmp_path)
    assert not any(n.startswith("Joint fit used") for n in _run(tmp_path, count=count).notes)


def test_extended_light_can_seed_without_a_compact_peak(tmp_path):
    _field(tmp_path)

    def no_stars(*args, **kwargs):
        profile, peaks = detect_peaks(*args, **kwargs)
        return profile, peaks[:0]

    with patch("photometry_app.core.transient.detect_peaks", side_effect=no_stars):
        result = _run(tmp_path)
    assert result.detected_source_count == 0
    assert len(result.candidates) == 1
    assert result.candidates[0].difference.joint_fit


def test_two_usable_references_cannot_seed_scene(tmp_path):
    _field(tmp_path, masked=(0, 1, 3))
    result = _run(tmp_path)
    assert not any(c.difference and c.difference.joint_fit for c in result.candidates)


def test_joint_setting_respects_custom_threshold(tmp_path):
    _field(tmp_path)
    assert not _run(tmp_path, detection_sigma=1000).candidates


def test_offset_and_single_science_visit(tmp_path):
    _field(tmp_path, masked=(5,), offset=(2, -1))
    result = _run(tmp_path)
    peak, = [c.difference for c in result.candidates if c.difference and c.difference.joint_fit]
    assert not peak.joint_snr
    assert peak.joint_science == (tmp_path/"e6.fits",)
    # A positive pixel x points toward decreasing RA. The scale is 0.25 arcsec.
    dx = (114.-peak.ra_deg)*np.cos(np.deg2rad(16))*3600/.25
    dy = (peak.dec_deg-16.)*3600/.25
    assert np.hypot(dx-2, dy+1) < 1.
    assert peak.flux == pytest.approx(2200., rel=.3)


def test_impulse_in_a_science_visit_cannot_seed_a_joint_peak(tmp_path):
    _field(tmp_path, flux=0.)
    with fits.open(tmp_path/"e5.fits", mode="update") as hdul:
        hdul[0].data[103, 65:67] += [3000., 2600.]
    result = _run(tmp_path)
    assert not any(c.difference and c.difference.joint_fit for c in result.candidates)


def test_shuffled_file_names_respect_observation_chronology(tmp_path):
    _field(tmp_path)
    (tmp_path/"e6.fits").rename(tmp_path/"a.fits")
    (tmp_path/"e5.fits").rename(tmp_path/"b.fits")
    peak, = [c.difference for c in _run(tmp_path).candidates if c.difference and c.difference.joint_fit]
    assert {p.name for p in peak.references} == {f"e{i}.fits" for i in range(5)}
    assert peak.source_path.name in {"a.fits", "b.fits"}
    assert not set(peak.joint_science).intersection(peak.references)
