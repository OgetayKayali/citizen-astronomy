"""Scientific invariants for correlated-noise transient photometry."""
import csv
import json
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from scipy.ndimage import convolve1d

from photometry_app.core.transient_covariance import (
    constant_score, noise_spectrum, proper_stack, reference_correlation, sky_correlation, temporal_stack,
)
from photometry_app.core.transient_export import export_transient_curves
from photometry_app.core.transient_scene import _corroborated, _empirical
from tests.test_transient_scene import _field, _run


def test_measured_correlation_on_anisotropic_masked_sky():
    rng = np.random.default_rng(218905)
    image = convolve1d(rng.normal(size=(512, 512)), [.23, 1., .23], axis=1)
    image[:60] = np.nan
    image[200:300, 200:300] += 100.
    lag = sky_correlation(image, 0., 1.)
    assert lag[4, 4] == 1
    assert lag[4, 5] == pytest.approx(.46/(1+2*.23**2), abs=.055)
    assert abs(lag[5, 4]) < .03
    shape = (41, 41)
    power = noise_spectrum(lag, shape, np.eye(2))
    rotated = noise_spectrum(lag, shape, np.array([[0., 1.], [-1., 0.]]))
    assert power.min() >= .18
    assert power[12, 0] > power[0, 12]
    assert rotated[12, 0] < rotated[0, 12]
    assert sky_correlation(np.full(shape, np.nan), 0., 1.) is None


def test_frequency_stack_retains_flux_with_different_psfs_and_colored_noise():
    fy, fx = np.fft.fftfreq(33)[:, None], np.fft.rfftfreq(33)[None, :]
    psf = np.array([np.exp(-2*np.pi**2*s*s*(fx**2+fy**2)) for s in (1.3, 2.1, 2.6)])
    noise = np.array([v*(1+rho*np.cos(2*np.pi*fx)) for v, rho in [(1., .6), (4., .1), (2., .45)]])
    signal = 892.*np.exp(-2j*np.pi*(fx*1.25+fy*.25))
    precision = np.sum(psf**2/noise, axis=0)
    rhs = np.sum(psf*(psf*signal)/noise, axis=0)
    precision[-1, -1] = 0.
    result, response = proper_stack(precision, rhs, .73)
    assert result[-1, -1] == 0
    np.testing.assert_allclose(result, signal*response, atol=1.e-10)
    np.testing.assert_allclose(response**2/.73**2, precision, atol=1.e-12)


def test_shared_reference_information_saturates_even_for_many_visits():
    # A fixed reference with variance 4 and independent visits with variance
    # 1 give variance 4 + 1/n, never 5/n, in a constant-flux estimate.
    for n in (2, 4, 16):
        ref = np.full((11, 6), .25)
        science = np.ones((n, *ref.shape))
        corr = reference_correlation(ref, science)
        assert corr[0, 1] == pytest.approx(.8)
        flux = np.tile([12., -3.], (n, 1))
        score = constant_score(flux, np.full_like(flux, np.sqrt(5.)), corr)
        np.testing.assert_allclose(score, flux[0]/np.sqrt(4.+1./n))


def test_generalized_score_matches_direct_noise_model():
    ref = np.full((13, 7), 1/3)
    visits = np.array([1., 1/4, 1/5])[:, None, None]*np.ones_like(ref)
    covariance = np.diag([1., 4., 5.])+3.
    errors = np.sqrt(np.diag(covariance))[:, None]
    flux = np.array([[4., 8.], [3., 5.], [11., 3.]])
    weight = np.linalg.solve(covariance, np.ones(3))
    actual = constant_score(flux, errors, reference_correlation(ref, visits))
    np.testing.assert_allclose(actual, (weight @ flux)/np.sqrt(weight.sum()))


def test_shared_reference_correlation_on_colored_noise_realizations():
    # Generate four independent noise images, then reuse the first image as
    # a common reference. Unequal blur and anisotropic noise spectra make
    # the cross-visit correlation frequency dependent.
    rng = np.random.default_rng(328221)
    kx, ky = np.fft.rfftfreq(13)[None, :], np.fft.fftfreq(13)[:, None]
    precision = np.stack([np.exp(-s*(kx*kx+ky*ky))/(1+rho*np.cos(2*np.pi*kx))
                          for s, rho in [(13., .6), (9., -.45), (28., .1), (18., .4)]])
    covariance = reference_correlation(precision[0], precision[1:])
    estimates = []
    for _ in range(20):
        white = rng.standard_normal((4, 256, 13, 13))
        noise = np.fft.rfft2(white)/np.sqrt(precision[:, None])
        variance = 1/precision[0] + 1/precision[1:]
        score = (noise[1:]-noise[0])/variance[:, None]
        score[:, :, 0, 0] = 0.
        estimates.append(np.fft.irfft2(score, s=(13, 13), axes=(-2, -1))[:, :, 0, 0])
    empirical = np.corrcoef(np.concatenate(estimates, axis=1))
    np.testing.assert_allclose(empirical, covariance, atol=.03)


def test_covariance_switch_and_provenance(tmp_path):
    _field(tmp_path)
    for enabled in (True, False):
        result = _run(tmp_path, covariance_fit=enabled)
        event, = [c.difference for c in result.candidates if c.difference and c.difference.joint_fit]
        assert event.covariance_fit is enabled
        assert event.joint_snr > event.snr > 0
        assert {p.name for p in event.joint_science} == {"e5.fits", "e6.fits"}
        assert not set(event.joint_science).intersection(event.references)
        export_transient_curves(result, tmp_path/"export.csv")
        with (tmp_path/"export.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        saved, = [r for r in rows if r["covariance_fit"]]
        assert int(saved["covariance_fit"]) == enabled
        assert json.loads(saved["joint_science_files_json"]) == ["e5.fits", "e6.fits"]
        assert float(saved["difference_snr"]) == pytest.approx(event.snr)
        assert float(saved["joint_snr"]) == pytest.approx(event.joint_snr)


def test_sliding_pair_recovers_only_the_active_visits():
    # The full-stack fit would miss this event. A single spike with the
    # same total counts must not by itself qualify as a stack.
    flux = np.array([[0., 0., 3.], [4.6, 9.2, 3.], [4.6, 0., 3.], [0., 0., 3.]])
    score, bounds = temporal_stack(flux, np.ones_like(flux), np.eye(4), flux.sum(axis=0)/2)
    assert score[0] == pytest.approx(np.sqrt(2*4.6**2-2*np.log(5)))
    assert score[1] == 0.
    assert score[2] == pytest.approx(6.)
    np.testing.assert_array_equal(bounds[0], [1, 3])
    np.testing.assert_array_equal(bounds[2], [0, 4])


def test_short_window_penalty_and_full_image_confirmation():
    flux = np.array([[0., 2.6], [3.9, 2.6], [3.9, 2.6], [0., 2.6]])
    score, _ = temporal_stack(flux, np.ones_like(flux), np.eye(4), np.array([0., 1.]))
    assert np.all(score < 5.)


def test_covariance_fallback_without_quiet_sky(tmp_path, monkeypatch):
    _field(tmp_path)
    monkeypatch.setattr("photometry_app.core.transient_scene.sky_correlation", lambda *args: None)
    event, = [c.difference for c in _run(tmp_path).candidates if c.difference and c.difference.joint_fit]
    assert np.isfinite(event.snr)
    assert event.flux == pytest.approx(2200., rel=.3)


def test_scalar_retry_needs_support_at_same_position_and_epoch():
    support = dict(offsets=np.array([[0, 0], [1, 0]]), indices=[5, 7, 8],
                   snr=np.array([[8., 1.5], [6., 2.], [5., 3.]]))

    def accepted(index, pooled=0., offset=(1, 0)):
        fit = SimpleNamespace(stamp=SimpleNamespace(index=index))
        return _corroborated((fit, None, offset, 1., 6., pooled, [5, 7, 8]), support)

    assert not accepted(7)  # Stronger evidence at a neighboring point is irrelevant.
    assert accepted(8)
    assert not accepted(6, 5.2)
    assert not accepted(8, 5.2, offset=(2, 0))
    assert not accepted(5, 5.2)
    assert accepted(7, 5.2)
    support["snr"][[0, 2], 1] = 1.49
    assert not accepted(7, 5.2)


def test_undersampled_stellar_profile_skips_empty_half_maximum_ring():
    profile = SimpleNamespace(fwhm=1.53, sky=0., noise=1., saturation=1000.)
    image = np.zeros((31, 31))
    image[15, 15] = 100.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _empirical(image, profile, [(15., 15.)]*3) is None
