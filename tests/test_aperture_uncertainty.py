"""Regression tests for detector uncertainties at the differential-photometry entry points."""
from dataclasses import replace
from hashlib import blake2b

import csv

import numpy as np
import pytest
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.wcs import WCS
from photutils.aperture import CircularAnnulus, CircularAperture

from photometry_app.core.exporters import _science_measurement_value, _write_light_curves_csv
from photometry_app.core.matching import (
    _overview_frame_contexts, _overview_light_curve_point_from_row, _point_analysis_error,
)
from photometry_app.core.models import (
    CatalogStar, ManualPhotometryConfig, ManualSourceConfig, ManualSourceRole, RecenterMode,
    ASSUMED_GAIN_FLAG, LightCurveSeries, UNAVAILABLE_APERTURE_ERROR, quality_flags,
)
from photometry_app.core.photometry import measure_manual_sources, measure_targets
from photometry_app.core.plotting import _light_curve_point_error
from photometry_app.core.scanner import inspect_fits_file
from photometry_app.core.settings import AppSettings
from photometry_app.core.pipeline import _photometry_settings_signature
from photometry_app.core.standard_magnitude import compute_standard_magnitude_context


def measure(tmp_path, mode, gain, flat=False, retained=None, minimum=None, osc=False, bpm=None):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [1, 1]
    wcs.wcs.crval = [150, 2]
    wcs.wcs.cdelt = [-0.001, 0.001]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    x, y = 30.32, 32.71
    ra, dec = map(float, wcs.pixel_to_world_values(x, y))
    image = np.full((66, 65), 100.)
    if not flat:
        image += np.random.default_rng(31).normal(0, 2, image.shape)
        image[32, 38] = np.nan
        image[33, 39] = 10000.
    yy, xx = np.indices(image.shape)
    core = np.hypot(xx-x, yy-y) < 4
    image[core] += 700*np.exp(-((xx[core]-x)**2+(yy[core]-y)**2)/3)
    if retained is not None:
        radius = np.hypot(xx-x, yy-y)
        image[(radius >= 5.7) & (radius < 11)] = np.nan
        sky_y, sky_x = np.where((radius >= 7.0) & (radius < 9.7))
        image[sky_y[:retained], sky_x[:retained]] = 100. + np.arange(retained) % 3
        if retained:
            image[sky_y[retained], sky_x[retained]] = 10000.  # one finite pixel rejected by clipping
    header = wcs.to_header()
    header["FILTER"] = "V"
    if gain is not None:
        header["EGAIN"] = gain
    path = tmp_path/"source.fits"
    if osc:
        header["OSCCHAN"] = "G"
        saturation = np.zeros_like(image)
        variance = np.full_like(image, 9.)
        saturation[sky_y[0], sky_x[0]] = 1.
        variance[sky_y[1], sky_x[1]] = np.nan
        fits.HDUList([fits.PrimaryHDU(image, header), fits.ImageHDU(variance, name="VARIANCE"),
                      fits.ImageHDU(saturation, name="SATFRAC")]).writeto(path, overwrite=True)
    else:
        fits.writeto(path, image, header, overwrite=True)
    if bpm is not None:
        mask = np.zeros_like(image, dtype="u1")
        mask[bpm] = 1
        fits.append(path, mask, fits.Header({"EXTNAME": "BPM"}))
    scan = inspect_fits_file(path, "Field")
    star = CatalogStar("test", "T", "Target", ra, dec, 12., True)
    if mode == "catalog":
        settings = None if minimum is None else replace(AppSettings.defaults(tmp_path), minimum_sky_pixels=minimum)
        rows = measure_targets(path, scan, path, [star], [], 3.2, 6.4, 10.2, settings=settings)
    else:
        config = ManualPhotometryConfig("Field", recenter_mode=RecenterMode.NONE)
        config.sources.append(ManualSourceConfig("T", "Target", ManualSourceRole.TARGET,
                                                 ra, dec, path.name, x, y, 3.2, 6.4, 10.2))
        kwargs = {} if minimum is None else {"minimum_sky_pixels": minimum}
        rows = measure_manual_sources(path, scan, path, config, **kwargs)
    row, = rows
    return row, image


@pytest.mark.parametrize("mode", ["manual", "catalog"])
@pytest.mark.parametrize("gain", [2.7, 1., None, -1., "invalid"])
def test_detector_equation_through_fits(tmp_path, mode, gain):
    row, image = measure(tmp_path, mode, gain)
    src = CircularAperture((row.x, row.y), 3.2).to_mask("exact")
    ring = CircularAnnulus((row.x, row.y), 6.4, 10.2).to_mask("center")
    w = src.data[src.data > 0]
    pixels = src.cutout(image)[src.data > 0]
    sky = ring.cutout(image)[ring.data > 0]
    assert np.any(~np.isfinite(sky))
    sky = sky[np.isfinite(sky)]
    clip = SigmaClip(sigma=3, maxiters=5)
    kept = clip(sky, masked=False)
    assert len(kept) < len(sky)
    seed = int.from_bytes(blake2b(sky.astype("<f8").tobytes(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    # Scalar clipping and median on each replicate, independent of the batched implementation.
    medians = [np.median(clip(rng.choice(sky, len(sky)), masked=False)) for _ in range(399)]
    signal = pixels - np.median(kept)
    assumed = gain in (None, -1., "invalid")
    g = 1. if assumed else gain
    assert (ASSUMED_GAIN_FLAG in row.flags) == assumed
    assert ASSUMED_GAIN_FLAG not in quality_flags(row.flags)
    variance = max(0., sum(w**2*signal))/g + sum(w**2)*np.var(kept) + sum(w)**2*np.var(medians, ddof=1)
    assert row.flux == pytest.approx(sum(w*signal))
    assert row.flux_error == pytest.approx(np.sqrt(variance))
    assert row.snr == pytest.approx(row.flux/row.flux_error)
    unit, _, err = _science_measurement_value(row, {})
    assert unit == "instrumental_magnitude"
    assert err == pytest.approx((2.5/np.log(10))*row.flux_error/row.flux)
    assert _point_analysis_error(row) == pytest.approx(err)
    assert _science_measurement_value(replace(row, instrumental_magnitude=None), {})[2] == row.flux_error


@pytest.mark.parametrize("mode", ["manual", "catalog"])
def test_degenerate_sky_is_flagged(tmp_path, mode):
    row, _ = measure(tmp_path, mode, 2., flat=True)
    assert row.flux > 0 and row.flux_error is None and row.snr is None
    assert UNAVAILABLE_APERTURE_ERROR in row.flags
    assert _science_measurement_value(row, {})[2] is None
    good = replace(row, flux_error=10., flags=[])
    ref = replace(row, band_magnitudes={"V": {"mag": 12., "error": .01, "source": "vsp"}})
    mag, error, _, zp_error, *_ = compute_standard_magnitude_context(good, [ref])
    assert mag is not None and error is None and zp_error is None


@pytest.mark.parametrize("mode", ["manual", "catalog"])
@pytest.mark.parametrize("retained,minimum,passed", [
    (0, None, False), (24, None, False), (25, None, True), (25, 26, False), (24, 24, True),
])
def test_retained_sky_boundary_after_masking_and_clipping(tmp_path, mode, retained, minimum, passed):
    row, _ = measure(tmp_path, mode, 2., retained=retained, minimum=minimum)
    if passed:
        assert row.flux > 0 and row.flux_error > 0 and not row.excluded_from_analysis
    else:
        reason = f"Insufficient background sampling: {retained} pixels retained, {minimum or 25} required."
        assert reason in row.flags and reason in row.exclusion_reasons
        assert row.excluded_from_analysis
        assert row.flux is None and row.flux_error is None and row.instrumental_magnitude is None


@pytest.mark.parametrize("mode", ["manual", "catalog"])
def test_osc_uses_the_same_clean_sample_for_sky_and_threshold(tmp_path, mode):
    row, _ = measure(tmp_path, mode, None, retained=26, osc=True)
    assert "Insufficient background sampling: 24 pixels retained, 25 required." in row.flags
    row, _ = measure(tmp_path, mode, None, retained=27, osc=True)
    assert row.flux_error > 0 and ASSUMED_GAIN_FLAG not in row.flags


@pytest.mark.parametrize("mode", ["manual", "catalog"])
def test_external_bpm_rejects_defective_reference_and_masks_sky(tmp_path, mode):
    from photometry_app.core.matching import apply_differential_photometry
    bad, _ = measure(tmp_path, mode, 2., bpm=(33,30))
    assert bad.excluded_from_analysis and bad.flux is None
    sky, _ = measure(tmp_path, mode, 2., bpm=(34,38))
    assert sky.flux > 0 and sky.flux_error > 0
    assert any("sky annulus" in s for s in sky.flags)
    rows = [replace(bad,source_id="bad",is_reference=True,is_variable=False),
            replace(sky,source_id="good",is_reference=True,is_variable=False),
            replace(sky,requested_comparison_source_ids=["bad","good"])]
    target = apply_differential_photometry(rows)[-1]
    assert target.comparison_source_ids == ["good"]
    assert target.ensemble_diagnostics["missing_requested"] == ["bad"]
    assert target.ensemble_diagnostics["weight"] == {"good": 1.0}


def test_disable_target_filter_preserves_detector_exclusion(tmp_path):
    from photometry_app.core.matching import apply_measurement_quality_analysis
    from datetime import datetime, timedelta, timezone
    row, _ = measure(tmp_path,"manual",2.)
    rng = np.random.default_rng(123)
    rows = [replace(row,file_path=tmp_path/str(i),observation_time=datetime(2020,1,1,tzinfo=timezone.utc)+timedelta(minutes=i),
                    exposure_seconds=60.,differential_magnitude=v+(.05 if i==32 else 0),is_saturated=i==20)
            for i,v in enumerate(rng.normal(0,.001,65))]
    filtered = apply_measurement_quality_analysis(rows)
    assert filtered[32].excluded_from_analysis
    clean = apply_measurement_quality_analysis([replace(r,target_outlier_filter=False) for r in filtered])
    assert not clean[32].excluded_from_analysis and clean[20].excluded_from_analysis


def test_sky_setting_cache_and_assumed_gain_export(tmp_path):
    prefs = AppSettings.defaults(tmp_path)
    assert prefs.minimum_sky_pixels == 25
    changed = replace(prefs, minimum_sky_pixels=37, config_path=tmp_path/"settings.json")
    from photometry_app.core.settings import _settings_from_payload, _settings_payload
    restored = _settings_from_payload(_settings_payload(changed, tmp_path), changed.config_path, False)
    assert restored.minimum_sky_pixels == 37
    assert _photometry_settings_signature(changed) != _photometry_settings_signature(prefs)
    row, _ = measure(tmp_path, "manual", None)
    point = _overview_light_curve_point_from_row(row, role="target", frame_contexts={})
    path = tmp_path/"curve.csv"
    _write_light_curves_csv([LightCurveSeries("Field", "T", "Target", "V", [point])], path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        exported, = csv.DictReader(handle)
    assert ASSUMED_GAIN_FLAG in exported["flags"] and float(exported["flux_error"]) > 0


def test_overview_check_uses_reference_error(tmp_path):
    row, _ = measure(tmp_path, "manual", 2.)
    target = replace(row, comparison_reference_flux=900., comparison_reference_flux_error=25.,
                     comparison_source_ids=["C"])
    def overview(source):
        return _overview_light_curve_point_from_row(source, role="check", frame_contexts=_overview_frame_contexts([target]))
    check = overview(row)
    expected = 2.5/np.log(10)*np.hypot(row.flux_error/row.flux, 25./900)
    assert check.differential_magnitude_error == pytest.approx(expected)
    assert _light_curve_point_error(check, "relative_flux") == pytest.approx(row.flux/900*expected*np.log(10)/2.5)
    comp = overview(replace(row, source_id="C"))
    assert comp.differential_magnitude_error is None
    assert _light_curve_point_error(comp, "relative_flux") is None
    assert _light_curve_point_error(check, "standard_magnitude") is None
