"""Independent period proposals and folded-profile diagnostics for the binary pilot."""
from __future__ import annotations

import numpy as np
from astropy.timeseries import LombScargle
from scipy.optimize import minimize_scalar


def harmonic_peak(t, y, err, lo, hi):
    """Fit three Fourier harmonics at once on a regular frequency grid."""
    if hi <= lo:
        return None
    span = np.ptp(t)
    n = max(3, int(np.ceil((1 / lo - 1 / hi) * 10 * span)) + 1)
    frequency = np.linspace(1 / hi, 1 / lo, n)
    try:
        power = LombScargle(t - t[0], y, err, nterms=3).power(frequency, method="fastchi2")
    except np.linalg.LinAlgError:
        return None
    power = np.where(np.isfinite(power) & (power <= 1.01), power, 0)
    i = int(np.argmax(power))
    if power[i] < max(0.06, 45 / len(t)):
        return None
    return float(1 / frequency[i]), float(power[i])


def sinusoidal(t, y, err, peak):
    """A pure sinusoid can fit as several minima at an integer multiple of its period."""
    if not peak or peak[1] < 0.85:
        return False
    model = LombScargle(t - t[0], y, err)
    for multiple in (1, 2, 3):
        f = multiple / peak[0]
        width = 0.2 / np.ptp(t)
        power = -minimize_scalar(lambda freq: -model.power(freq), bounds=(f-width, f+width),
                                 method="bounded").fun
        if power > 0.96:
            return True
    return False


def dispersion(t, y, period, bins=32):
    """Within-bin variance divided by total variance, averaged over two phase origins."""
    phase = (t - t[0]) * (bins / period)
    centered = y - np.mean(y)
    total = centered @ centered
    if total <= 0:
        return 1.0
    values = []
    for shift in (0, 0.5):
        idx = np.floor(phase + shift).astype(int) % bins
        counts = np.bincount(idx, minlength=bins)
        sums = np.bincount(idx, weights=centered, minlength=bins)
        degrees = len(y) - np.count_nonzero(counts)
        if degrees <= 0:
            return 1.0
        within = total - np.sum(sums ** 2 / np.maximum(1, counts))
        values.append(max(0.0, within / total) * (len(y) - 1) / degrees)
    return float(np.mean(values))


def refine(t, y, trial, lo, hi):
    """Minimize phase dispersion locally without crossing the trial's frequency alias."""
    half_width = 0.10 / np.ptp(t)
    grid = np.linspace(max(1 / hi, 1 / trial - half_width), min(1 / lo, 1 / trial + half_width), 41)
    return float(1 / min(grid, key=lambda f: dispersion(t, y, 1 / f)))


def continuous_fit(t, y, err, period):
    """Measure two broad minima in a smooth, repeatable folded profile."""
    phase = (t - t[0]) / period
    n = 512
    grid = np.arange(n) / n

    def design(p):
        angles = 2 * np.pi * p[:, None] * np.arange(1, 5)
        return np.column_stack((np.ones(len(p)), np.cos(angles), np.sin(angles)))

    basis = design(phase)
    coef = np.linalg.lstsq(basis / err[:, None], y / err, rcond=None)[0]
    model = basis @ coef
    residual = y - model
    if np.var(residual) > 0.6 * np.var(y):
        return None
    profile = design(grid) @ coef
    minima = np.flatnonzero((profile < np.roll(profile, 1)) & (profile <= np.roll(profile, -1)))
    if len(minima) != 2:
        return None
    a, b = sorted(minima, key=lambda i: profile[i])
    separation = float((grid[b] - grid[a]) % 1)
    if not 0.35 <= separation <= 0.65:
        return None
    between = ((grid - grid[a]) % 1) < separation
    top = min(profile[between].max(), profile[~between].max())
    if top - profile[b] < 0.15 * np.ptp(profile):
        return None
    noise = max(1e-7, 1.4826 * float(np.median(abs(residual - np.median(residual)))))
    events = []
    for j in (a, b):
        depth = top - profile[j]
        half = profile[j] + depth / 2
        left = np.flatnonzero(profile[(j - np.arange(n)) % n] >= half)[0]
        right = np.flatnonzero(profile[(j + np.arange(n)) % n] >= half)[0]
        duration = (left + right) / n
        if not 0.09 <= duration <= 0.35:
            return None
        cycles = np.rint(phase - grid[j])
        center = abs(phase - grid[j] - cycles) < duration * 0.35
        if center.sum() < 10:
            return None
        # Use the scatter of independent cycle depths to avoid treating
        # all the samples of a single minimum as independent observations.
        _, groups = np.unique(cycles[center], return_inverse=True)
        counts = np.bincount(groups)
        dips = np.bincount(groups, weights=top - y[center]) / counts
        dips = dips[counts >= 2]
        supported = int(np.sum(dips > 0.35 * depth))
        if supported < 3 or supported < 0.7 * len(dips):
            return None
        sigma = max(noise / np.sqrt(center.sum()), np.std(dips) / np.sqrt(len(dips)))
        if depth < 8 * sigma:
            return None
        events.append(dict(t0_bjd=float(t[0] + period * grid[j]), duration_hours=float(period * duration * 24),
                           depth_ppm=float(1e6 * depth), depth_error_ppm=float(1e6 * sigma),
                           snr=float(depth / sigma), events=supported))
    first, second = events
    delta = first["depth_ppm"] - second["depth_ppm"]
    uncertainty = np.hypot(first["depth_error_ppm"], second["depth_error_ppm"])
    ambiguous = delta <= max(4 * uncertainty, 0.03 * first["depth_ppm"])
    return dict(period_days=period, primary=first, secondary=second, secondary_phase=separation,
                status="ambiguous_half_period" if ambiguous else "paired", method="continuous")
