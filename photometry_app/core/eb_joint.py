"""Robust, exposure-integrated fit of two periodic Gaussian eclipse profiles."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .eb_harmonics import harmonic_peak, refine, sinusoidal
from .eb_periods import MAX_PERIOD, MIN_PERIOD, search_eclipses
from .eb_scene import aperture_flux, flatten, scene_flux
from .eb_trends import _scatter

_K = 4 * np.log(2.0)


def _seed(t, y, period):
    bins = min(160, len(t) // 4)
    idx = np.floor((t % period) * bins / period).astype(int) % bins
    counts = np.bincount(idx, minlength=bins)
    sums = np.bincount(idx, weights=y, minlength=bins)
    # Smooth over one bin, never treating an empty bin as a zero-flux point.
    def smooth(v):
        return gaussian_filter1d(v.astype(float), .8, mode="wrap")
    weight = smooth(counts)
    folded = np.divide(smooth(sums), weight, out=np.full(bins, np.median(y)), where=weight > .25)
    baseline = float(np.percentile(folded, 85))
    first = int(np.argmin(folded))
    diff = (np.arange(bins) - first) % bins
    half = (baseline + folded[first]) / 2
    crossing = np.flatnonzero(np.roll(folded, -first) >= half)
    if not len(crossing):
        return None
    width = np.clip((crossing[0] + bins - crossing[-1]) / bins, .01, .25)
    minimum = max(.08, 1.4 * width)
    free = (diff / bins > minimum) & (diff / bins < 1 - minimum)
    second = int(np.argmin(np.where(free, folded, np.inf)))
    return np.array([baseline, 0., (first + .5) / bins, diff[second] / bins,
                     max(1e-6, baseline - folded[first]), max(1e-6, baseline - folded[second]),
                     width, width])


def _model(u, params, jacobian=False):
    """u is in initial-period cycles. The fitted period has fractional adjustment dp."""
    base, dp, epoch, sep, d1, d2, w1, w2 = params
    phase = u / (1 + dp) - epoch
    flux = np.full(len(u), base)
    if jacobian:
        jac = np.zeros((len(u), 8))
        jac[:, 0] = 1
    for j, (center, depth, width) in enumerate(((0, d1, w1), (sep, d2, w2))):
        distance = phase - center
        distance -= np.rint(distance)
        arg = _K * (distance / width)**2
        profile = np.exp(-arg)
        flux -= depth * profile.mean(axis=1)
        if jacobian:
            slope = -2 * _K * depth * profile * distance / width**2
            jac[:, 1] += (slope * u).mean(axis=1) / (1 + dp)**2
            jac[:, 2] += slope.mean(axis=1)
            if j:
                jac[:, 3] = slope.mean(axis=1)
            jac[:, 4+j] = -profile.mean(axis=1)
            jac[:, 6+j] = -2 * depth * (profile * arg).mean(axis=1) / width
    return jac if jacobian else flux


def _event(t, y, period, epoch, width, depth, noise, baseline):
    cycles = np.rint((t - epoch) / period)
    inside = abs(t - epoch - cycles * period) < .55 * width * period
    if inside.sum() < 5:
        return None
    _, groups = np.unique(cycles[inside], return_inverse=True)
    counts = np.bincount(groups)
    means = np.bincount(groups, weights=baseline - y[inside]) / counts
    usable = counts >= 2
    supported = int(np.count_nonzero(usable & (means > .3 * depth)))
    if supported < max(2, .65 * usable.sum()):
        return None
    error = max(noise / np.sqrt(inside.sum()), _scatter(means[usable]) / np.sqrt(usable.sum()))
    return dict(t0_bjd=float(epoch), duration_hours=float(width * period * 24),
                depth_ppm=float(depth * 1e6), depth_error_ppm=float(error * 1e6),
                snr=float(depth / error), events=supported)


def fit_pair(time, flux, exposure_s, trial):
    """Fit both eclipses at once with shared period and independent widths and depths.

    Inputs are valid time-ordered measurements in days, relative flux and seconds.
    The Gaussian widths are FWHM. Fit statistics are screening diagnostics.
    """
    t, y, exposure = (np.asarray(a, dtype=float) for a in (time, flux, exposure_s))
    if t.ndim != 1 or y.shape != t.shape or exposure.shape != t.shape:
        raise ValueError("Expected equal-length time, flux and exposure vectors")
    valid = np.isfinite(t) & np.isfinite(y) & np.isfinite(exposure) & (exposure > 0)
    t, y, exposure = t[valid], y[valid], exposure[valid]
    if (len(t) < 80 or not MIN_PERIOD <= trial <= MAX_PERIOD or np.ptp(y) == 0
            or np.ptp(t) < trial * 1.5 or np.median(y) <= 0):
        return None
    y = y / np.median(y)
    ref = float(t[0])
    u = (t - ref) / trial
    init = _seed(t-ref, y, trial)
    if init is None:
        return None
    samples = u[:, None] + exposure[:, None] / (86400 * trial) * np.array([-.333333, 0, .333333])
    sigma = max(_scatter(np.diff(y)) / np.sqrt(2), 1e-6)
    delta = min(.04, .15 / np.ptp(u))
    minimum = max(.002, .5 * np.median(exposure) / (86400 * trial))
    if minimum >= .23:
        return None
    lower = [.6, -delta, init[2]-.08, .06, 0, 0, minimum, minimum]
    upper = [1.6, delta, init[2]+.08, .94, 1, 1, .30, .30]
    solution = least_squares(lambda v: _model(samples, v) - y, np.clip(init, lower, upper),
                             jac=lambda v: _model(samples, v, True), bounds=(lower, upper),
                             loss="soft_l1", f_scale=2*sigma, x_scale="jac", max_nfev=65)
    if not solution.success:
        return None
    base, dp, phase0, sep, d1, d2, w1, w2 = solution.x
    p = trial * (1 + dp)
    if not MIN_PERIOD <= p <= MAX_PERIOD or min(sep, 1-sep) < .75 * (w1+w2):
        return None
    residual = solution.fun
    noise = max(_scatter(residual), sigma)
    if d2 > d1:
        phase0, sep, d1, d2, w1, w2 = phase0 + sep, 1 - sep, d2, d1, w2, w1
    epoch = ref + (phase0 % 1) * p
    first = _event(t, y, p, epoch, w1, d1, noise, base)
    second = _event(t, y, p, epoch+sep*p, w2, d2, noise, base)
    if not first or not second or first["snr"] < 8 or second["snr"] < 5:
        return None
    # Quantify the improvement from the second dip against the same primary
    # model with a refitted constant. This is not a false alarm probability.
    phase = (samples / (1+dp) - phase0 - sep)
    omitted = residual + d2 * np.exp(-_K * ((phase - np.rint(phase)) / w2)**2).mean(axis=1)
    def cost(r):
        z = (r - np.median(r)) / noise
        return float(np.sum(2 * (np.sqrt(1 + z**2) - 1)))
    gain = cost(omitted) - cost(residual)
    if gain < 3 * np.log(len(y)):
        return None
    contrast_error = np.hypot(first["depth_error_ppm"], second["depth_error_ppm"])
    ambiguous = (abs(sep-.5) < max(.006, .12*min(w1,w2)) and
                 (d1-d2)*1e6 < max(4*contrast_error, .05*d1*1e6))
    fit = dict(method="joint", period_days=float(p), primary=first, secondary=second,
               at_fit_bound=bool(np.any(solution.active_mask)),
               secondary_phase=float(sep), status="ambiguous_half_period" if ambiguous else "paired",
               baseline=float(base), residual_ppm=float(noise*1e6), secondary_gain=float(gain),
               model="two_gaussians_fwhm", loss_ratio=cost(residual)/max(cost(y), 1e-10))
    if ambiguous:
        fit["alternate_period_days"] = float(p/2)
    return fit


def search_joint(tile, stars, i, differential_ok, fallback, stable):
    """Compare independent photometry at blind periods, retaining the combined fallback."""
    scene, diag = scene_flux(tile, stars, i)
    curves = {"scene": scene, "aperture": aperture_flux(tile, i)}
    if differential_ok:
        curves["differential"] = tile.tight[i]
    diag["curves"] = {}
    solutions = []
    scene_backup = None
    for name, raw in curves.items():
        if raw is None:
            continue
        good = stable & np.isfinite(raw) & np.isfinite(tile.time) & (tile.exposure > 0)
        t = tile.time[good]
        if len(t) < 80 or np.ptp(t) <= 0:
            continue
        y = flatten(t, raw[good].astype(float))
        if np.ptp(y) == 0 or np.median(y) <= 0:
            continue
        y /= np.median(y)
        noise = max(_scatter(np.diff(y)) / np.sqrt(2), 1e-6)
        err = np.full(len(t), noise)
        lo, hi = max(MIN_PERIOD, 6 * np.median(np.diff(t))), min(MAX_PERIOD, np.ptp(t)/1.5)
        peak = harmonic_peak(t, y, err, lo, hi)
        seeds = []
        if peak:
            seeds.extend(peak[0] * factor for factor in (1, 2, .5))
        if fallback:
            seeds.extend([fallback["period_days"], fallback.get("alternate_period_days", 0)])
        elif name == "scene":
            # Narrow eclipses can have very little power in the first three harmonics.
            box = search_eclipses(t, y, err)
            if box:
                seeds.extend(box["tested_periods_days"])
                if box["status"] == "single_train":
                    box["photometry"] = name
                    scene_backup = box, raw, good, y, err
        tested = []
        diag["curves"][name] = dict(peak_days=peak[0] if peak else None,
                                    power=peak[1] if peak else None, trials=tested)
        for seed in seeds:
            if not lo <= seed <= hi or any(abs(1/p - 1/seed)*np.ptp(t) < .1 for p in tested):
                continue
            period = refine(t, y, seed, lo, hi)
            tested.append(period)
            fit = fit_pair(t, y, tile.exposure[good], period)
            if not fit or fit["loss_ratio"] > .8:
                continue
            if sinusoidal(t, y, err, peak):
                fit["status"] = "sinusoidal"
            fit.update(photometry=name, tested_periods_days=tested)
            solutions.append((fit, raw, good, y, err))
    if not solutions:
        return scene_backup, diag
    best = min(solutions, key=lambda s: s[0]["loss_ratio"])
    fit = best[0]
    if (fit["status"] == "ambiguous_half_period" and fallback and
            abs(2 * fallback["period_days"] / fit["period_days"] - 1) < .01):
        # Repeating one train twice adds no evidence for a longer orbit.
        # Retain the measured shorter repeat and expose both hypotheses.
        fallback.update(status="ambiguous_half_period", alternate_period_days=fit["period_days"])
        diag["ambiguous_pair"] = fit
        return None, diag
    return best, diag
