"""Single-sector search for detached and continuous eclipses. Times and periods are in days."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares
from .eb_harmonics import continuous_fit, dispersion, harmonic_peak, refine, sinusoidal

MIN_PERIOD = 0.1
MAX_PERIOD = 12.0


@dataclass(frozen=True)
class _Box:
    period: float
    epoch: float
    duration: float
    snr: float

    def distance(self, t):
        delta = t - self.epoch
        return np.abs(delta - self.period * np.rint(delta / self.period))


def _peak(model, periods, durations, oversample):
    result = model.power(periods, durations, objective="snr", oversample=oversample)
    values = np.where(np.isfinite(result.depth_snr), result.depth_snr, -np.inf)
    i = int(np.argmax(values))
    if values[i] <= 0:
        return None
    return _Box(float(result.period[i]), float(result.transit_time[i]),
                float(result.duration[i]), float(values[i]))


def _durations(period, cadence):
    # Limit duty cycle so a broad rotational minimum cannot fill half an orbit.
    upper = min(0.40, 0.14 * period)
    lower = max(1.5 * cadence, 0.012, period * 0.012)
    if lower > upper:
        return None
    return np.geomspace(lower, upper, 7)


def _blind_peak(model, cadence, span):
    best = None
    # Scale the frequency spacing to eclipse width. Separate bands avoid a
    # short-period duration grid driving the cost of the entire search.
    lo = max(MIN_PERIOD, 12 * cadence)
    hi = min(MAX_PERIOD, span / 1.5)
    while lo < hi:
        end = min(hi, 2 * lo)
        durations = _durations(lo, cadence)
        if durations is not None:
            n = int(np.ceil((1 / lo - 1 / end) * 2.5 * span * end / durations[0])) + 1
            periods = 1 / np.linspace(1 / end, 1 / lo, n)
            peak = _peak(model, periods, durations, 4)
            if peak and (best is None or peak.snr > best.snr):
                best = peak
        lo = end
    return best


def _measure(box, t, y, err, baseline, scatter):
    inside = box.distance(t) <= 0.5 * box.duration
    if inside.sum() < 4:
        return None
    cycles = np.rint((t[inside] - box.epoch) / box.period).astype(int)
    dips = baseline - y[inside]
    errors = np.maximum(err[inside], scatter)
    depth = float(np.median(dips))
    uncertainty = float(1.253 * np.sqrt(np.sum(errors ** 2)) / len(dips))
    if depth <= 0 or depth < 5 * uncertainty:
        return None
    # Count observed, independently supported events, never cycles in data gaps.
    _, groups = np.unique(cycles, return_inverse=True)
    counts = np.bincount(groups)
    significant = np.bincount(groups, weights=dips) > 2 * np.sqrt(np.bincount(groups, weights=errors ** 2))
    supported = int(np.sum((counts >= 2) & significant))
    if supported < 2 or supported < 0.6 * int(np.sum(counts >= 2)):
        return None
    return dict(t0_bjd=box.epoch, duration_hours=box.duration * 24, depth_ppm=depth * 1e6,
                depth_error_ppm=uncertainty * 1e6, snr=depth / uncertainty, events=supported)


def _evaluate(model, t, y, err, cadence, trial, span):
    durations = _durations(trial, cadence)
    if durations is None:
        return None
    width = 0.06 * trial ** 2 / span
    periods = np.linspace(max(MIN_PERIOD, trial - width), min(MAX_PERIOD, trial + width), 61)
    primary = _peak(model, periods, durations, 12)
    if primary is None or primary.snr < 7:
        return None
    p = primary.period
    # The secondary may be far from phase 0.5. Mask the primary and its
    # shoulders so ingress or egress cannot supply a spurious second event.
    free = primary.distance(t) > 0.9 * primary.duration
    if free.sum() < 32:
        return None
    secondary = _peak(BoxLeastSquares(t[free], y[free], err[free]), [p], durations, 12)
    outside = free.copy()
    if secondary and secondary.snr >= 5 and (
        primary.distance(secondary.epoch) > 0.9 * (primary.duration + secondary.duration)
    ):
        outside &= secondary.distance(t) > 0.9 * secondary.duration
    else:
        secondary = None
    if outside.sum() < 32:
        return None
    baseline = float(np.median(y[outside]))
    scatter = float(1.4826 * np.median(np.abs(y[outside] - baseline)))
    first = _measure(primary, t, y, err, baseline, scatter)
    if not first or first["snr"] < 8:
        return None
    second = _measure(secondary, t, y, err, baseline, scatter) if secondary else None
    if second and second["depth_ppm"] > first["depth_ppm"]:
        first, second = second, first
    phase = None
    status = "single_train"
    if second:
        phase = ((second["t0_bjd"] - first["t0_bjd"]) / p) % 1
        difference = first["depth_ppm"] - second["depth_ppm"]
        noise = np.hypot(first["depth_error_ppm"], second["depth_error_ppm"])
        # Alternating samples of a single periodic signal also fit two
        # indistinguishable eclipses at twice the measured repetition period.
        same_spacing = abs(phase - 0.5) * p <= max(cadence, first["duration_hours"] / 120)
        status = "ambiguous_half_period" if same_spacing and difference <= 3 * noise else "paired"
    return dict(period_days=p, primary=first, secondary=second, secondary_phase=phase, status=status)


def _alternation_sigma(t, y, fit):
    """Compare odd/even events using identical windows and cycle-to-cycle errors."""
    first, second = fit["primary"], fit["secondary"]
    half_period = fit["period_days"] / 2
    dt = t - first["t0_bjd"]
    cycles = np.rint(dt / half_period).astype(int)
    width = min(first["duration_hours"], second["duration_hours"]) / 24
    inside = abs(dt - half_period * cycles) <= 0.45 * width
    centers, groups = np.unique(cycles[inside], return_inverse=True)
    counts = np.bincount(groups)
    means = np.bincount(groups, weights=y[inside]) / counts
    odd, even = [means[(centers % 2 == parity) & (counts >= 2)] for parity in (1, 0)]
    if min(len(odd), len(even)) < 2:
        return None
    error = np.sqrt(np.var(odd, ddof=1) / len(odd) + np.var(even, ddof=1) / len(even))
    floor = np.hypot(first["depth_error_ppm"], second["depth_error_ppm"]) * 1e-6
    return float(abs(np.mean(odd) - np.mean(even)) / max(error, floor, 1e-10))


def _resolve_period(t, y, err, model, cadence, span, trials, fits):
    lo, hi = max(MIN_PERIOD, 7 * cadence), min(MAX_PERIOD, span / 1.5)
    harmonic = harmonic_peak(t, y, err, lo, hi)
    if harmonic:
        for p in (harmonic[0], harmonic[0] * 2, harmonic[0] / 2):
            if not lo <= p <= hi:
                continue
            period = refine(t, y, p, lo, hi)
            if not any(abs(1 / f - 1 / period) * span < 0.02 for f in trials):
                trials.append(period)
                fit = _evaluate(model, t, y, err, cadence, period, span)
                if fit:
                    fits.append(fit)
            if harmonic[1] > 0.35:
                smooth = continuous_fit(t, y, err, period)
                if smooth:
                    fits.append(smooth)
    if not fits:
        return None
    # Long orbits need finer phase bins to resolve narrow dips. Compare
    # adjacent harmonics at roughly equal bin widths in time.
    for fit in fits:
        fit.setdefault("method", "box")
        bins = min(max(16, len(y) // 8), 240, max(48, round(24 * fit["period_days"])))
        fit["pdm_theta"] = dispersion(t, y, fit["period_days"], bins=bins)
    # Compare a pair with the shorter repeat at the same time resolution.
    # A near-half-phase duplicate alone cannot establish a longer orbit.
    for fit in fits:
        if not fit["secondary"] or abs(fit["secondary_phase"] - 0.5) > 0.015:
            continue
        p = fit["period_days"]
        shorter = [f for f in fits if abs(2 * f["period_days"] / p - 1) < 0.01]
        if not shorter:
            continue
        half = min(shorter, key=lambda f: f["pdm_theta"])
        first, second = fit["primary"], fit["secondary"]
        contrast = 1 - second["depth_ppm"] / first["depth_ppm"]
        if fit["method"] == "continuous":
            continue
        sigma = _alternation_sigma(t, y, fit)
        fit["alternation_sigma"] = sigma
        if contrast > 0.12 or (sigma is not None and sigma >= 4):
            continue
        # Compare exactly synchronized folds. A tiny difference between two
        # independent BLS periods can otherwise mimic alternating minima.
        short_theta = dispersion(t, y, p / 2, bins=48)
        long_theta = dispersion(t, y, p, bins=96)
        if long_theta >= 0.95 * short_theta or (sigma is not None and sigma < 4):
            fit["status"] = "ambiguous_half_period"
            fit["alternate_period_days"] = half["period_days"]

    def rank(fit):
        return fit["pdm_theta"] - 0.008 * (fit["method"] == "continuous")

    result = min(fits, key=rank)
    # Reject a four-minimum interpretation of a well fitted continuous
    # profile. Its two deepest dips alone can give a convincing box fit.
    smooth = [f for f in fits if f["method"] == "continuous" and
              abs(result["period_days"] / f["period_days"] - 2) < 0.03
              and f["pdm_theta"] <= result["pdm_theta"] + 0.025]
    if smooth:
        result = min(smooth, key=rank)
    if result["status"] == "ambiguous_half_period" and result["method"] == "box":
        p = result["period_days"]
        shorter = [f for f in fits if abs(f["period_days"] * 2 / p - 1) < 0.01]
        if shorter and ("alternate_period_days" in result or
                        dispersion(t, y, p / 2, 48) <= 1.05 * dispersion(t, y, p, 96)):
            result = min(shorter, key=rank)
    if result["status"] == "single_train":
        p = result["period_days"]
        doubles = [f for f in fits if abs(f["period_days"] / p - 2) < 0.02 and f["secondary"]]
        # Narrow eclipses may favor a short fold simply because each bin
        # samples less time. Respect significant alternating minima.
        alternating = [f for f in doubles if f["status"] == "paired"
                       and abs(f["secondary_phase"] - 0.5) <= 0.025
                       and (f.get("alternation_sigma") or 0) >= 4]
        if alternating:
            result = min(alternating, key=rank)
        elif doubles:
            result["status"] = "ambiguous_half_period"
            result["alternate_period_days"] = min(doubles, key=rank)["period_days"]
    if result["status"] == "ambiguous_half_period" and result["secondary"]:
        result.setdefault("alternate_period_days", result["period_days"] / 2)
    result["harmonic_peak_days"] = harmonic[0] if harmonic else None
    if sinusoidal(t, y, err, harmonic):
        result["status"] = "sinusoidal"
    result["tested_periods_days"] = trials
    return result


def search_eclipses(time_bjd, flux, error, *, legacy=False):
    """Return a provisional eclipse measurement or None. Input errors are 1-sigma flux errors."""
    t, y, err = (np.asarray(a, dtype=float) for a in (time_bjd, flux, error))
    if t.ndim != 1 or t.shape != y.shape or t.shape != err.shape:
        raise ValueError("Expected time, flux and error vectors of equal length")
    good = np.isfinite(t) & np.isfinite(y) & np.isfinite(err) & (err > 0)
    order = np.argsort(t[good])
    t, y, err = (a[good][order] for a in (t, y, err))
    if len(t) < 50:
        return None
    cadence = float(np.median(np.diff(t)))
    span = float(t[-1] - t[0])
    scale = float(np.median(y))
    if cadence <= 0 or scale <= 0 or np.ptp(y) == 0:
        return None
    y, err = y / scale, err / scale
    model = BoxLeastSquares(t, y, err)
    peak = _blind_peak(model, cadence, span)
    trials = []
    if peak and peak.snr >= 7:
        trials = [p for p in (peak.period, 0.5 * peak.period, 2 * peak.period)
                  if MIN_PERIOD <= p <= min(MAX_PERIOD, span / 1.5)]
    fits = []
    for period in trials:
        fit = _evaluate(model, t, y, err, cadence, period, span)
        if fit:
            fits.append(fit)
    if not legacy:
        return _resolve_period(t, y, err, model, cadence, span, trials, fits)
    if not fits:
        return None

    def rank(fit):
        other = fit["secondary"]
        return (fit["status"] == "paired", other is not None,
                np.hypot(fit["primary"]["snr"], other["snr"] if other else 0))

    result = max(fits, key=rank)
    result["tested_periods_days"] = trials
    return result
