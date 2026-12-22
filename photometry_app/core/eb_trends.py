"""Remove coherent instrumental variation without using the target as a trend template."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from astropy.timeseries import LombScargle
from scipy.ndimage import median_filter

from .tess_pipeline import TilePhotometry


def protected_depth(time, original, corrected, eclipse, period):
    """Estimate local depth without using the in-eclipse trend template.

    For each complete event, interpolate the baseline of the original
    differential photometry between adjacent out-of-eclipse medians. This
    cancels a locally linear trend while retaining the observed dip.
    """
    duration = eclipse["duration_hours"] / 24
    dt = time - eclipse["t0_bjd"]
    if duration <= 0 or duration > 0.10 * period:
        return None
    depths = []
    for n in np.unique(np.rint(dt / period)):
        phase = (dt - n * period) / duration
        valid = np.isfinite(original) & np.isfinite(corrected)
        inside = valid & (np.abs(phase) <= 0.5)
        left = valid & (phase >= -1.5) & (phase <= -0.75)
        right = valid & (phase >= 0.75) & (phase <= 1.5)
        if min(inside.sum(), left.sum(), right.sum()) < 2:
            continue
        xs = [np.median(phase[left]), np.median(phase[right])]
        pair = []
        for curve in (original, corrected):
            ys = [np.median(curve[left]), np.median(curve[right])]
            baseline = np.interp(phase[inside], xs, ys)
            pair.append(np.median(baseline - curve[inside]) * 1e6)
        depths.append(pair)
    if len(depths) < 2:
        return None
    raw, filtered = np.asarray(depths).T
    change = raw - filtered
    return dict(events=len(raw), depth_ppm=float(np.median(raw)),
                corrected_depth_ppm=float(np.median(filtered)),
                change_error_ppm=_scatter(change) / float(np.sqrt(len(raw))))


def _scatter(y):
    return float(1.4826 * np.median(np.abs(y - np.median(y))))


def _references(time, curves):
    """Standardize and clip each reference. Never smooth across observing gaps."""
    prepared = np.zeros_like(curves, dtype=float)
    valid = np.zeros(len(curves), dtype=bool)
    dt = np.median(np.diff(time))
    if not np.isfinite(dt) or dt <= 0:
        return prepared, valid
    edges = np.r_[0, np.flatnonzero(np.diff(time) > 4 * dt) + 1, len(time)]
    width = max(1, min(15, int(round(0.035 / dt)) | 1))
    for i, y in enumerate(curves):
        ok = np.isfinite(y)
        if ok.sum() < 0.85 * len(time):
            continue
        med = np.median(y[ok])
        scale = _scatter(y[ok])
        if med <= 0 or not 1e-6 < scale / med < 0.15:
            continue
        z = np.where(ok, np.clip((y - med) / scale, -4, 4), 0)
        for start, stop in zip(edges[:-1], edges[1:]):
            z[start:stop] = median_filter(z[start:stop], size=width, mode="nearest")
        z -= z.mean()
        norm = np.linalg.norm(z)
        if norm > 0:
            prepared[i] = z / norm
            valid[i] = True
    return prepared, valid


def _basis(refs):
    # Unit-norm rows prevent one bright or highly variable star dominating.
    # A mode must be supported by several distinct comparison stars.
    values, vectors = np.linalg.eigh(refs @ refs.T)
    modes = []
    for val, vec in zip(values[-2:][::-1], vectors[:, -2:].T[::-1]):
        if val < max(2.5, 0.12 * len(refs)) or np.count_nonzero(abs(vec) * np.sqrt(val) > 0.4) < 4:
            continue
        modes.append((vec @ refs) * np.sqrt(refs.shape[1] / val))
    return np.array(modes).T if modes else None


def _fit(design, y):
    """Iteratively exclude dips and outliers from regression against shared modes."""
    keep = np.ones(len(y), bool)
    for _ in range(5):
        coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        residual = y - design @ coef
        scale = max(_scatter(residual), 1e-7)
        next_keep = np.abs(residual - np.median(residual)) < 3 * scale
        if np.array_equal(keep, next_keep) or next_keep.sum() < 0.6 * len(y):
            break
        keep = next_keep
    return coef


def _removes_periodic_signal(time, flux, trend):
    """Guard against a repeating signal leaking into other apertures or their ensemble."""
    span = np.ptp(time)
    if span <= 0.2 or np.ptp(trend) < 1e-8:
        return False
    frequency, power = LombScargle(time, flux).autopower(
        minimum_frequency=4 / span, maximum_frequency=20, samples_per_peak=6,
    )
    j = int(np.argmax(power))
    # A shared slow drift is expected. Protect coherent stellar harmonics
    # when the correction itself is dominated by the same frequency.
    return power[j] > 0.1 and LombScargle(time, trend).power(frequency[j]) > 1 / 3


def _correct(time, y, refs):
    ok = np.isfinite(y)
    if ok.sum() < 100 or len(refs) < 6:
        return y, 0
    modes = _basis(refs)
    if modes is None:
        return y, 0
    design = np.column_stack((np.ones(ok.sum()), modes[ok]))
    flux = y[ok]
    before = _scatter(flux)
    if before < 1e-6:
        return y, 0
    # Require a gain on interleaved held-out days, including both halves of
    # a sector. Do not infer a trend by fitting the target as a function of time.
    fold = (np.floor(time[ok] - time[ok][0]).astype(int) % 2) == 0
    if min(fold.sum(), (~fold).sum()) < 40:
        return y, 0
    residual = np.empty_like(flux)
    for train in (fold, ~fold):
        coef = _fit(design[train], flux[train])
        residual[~train] = flux[~train] - design[~train] @ coef
    if _scatter(residual) > 0.95 * before:
        return y, 0
    trend = design @ _fit(design, flux)
    detrended = flux - (trend - np.median(trend))
    if _scatter(detrended) > 0.95 * before or np.any(detrended <= 0):
        return y, 0
    if _removes_periodic_signal(time[ok], flux, trend):
        return y, 0
    out = y.copy()
    out[ok] = detrended
    return out, modes.shape[1]


def correct_tile(tile: TilePhotometry, stars: list[dict]) -> TilePhotometry:
    """Correct the two apertures independently. Return a new tile for paired comparisons."""
    diag = [dict(d, tight_modes=0, wide_modes=0) for d in tile.diagnostics]
    tight, wide = tile.tight.copy(), tile.wide.copy()
    if len(tile.time) < 100:
        return replace(tile, diagnostics=diag)
    for curves, output, label in ((tile.tight, tight, "tight_modes"), (tile.wide, wide, "wide_modes")):
        refs, valid = _references(tile.time, curves)
        valid &= np.array([s["contam"] <= 0.45 for s in stars])
        for i, star in enumerate(stars):
            if not star.get("own", True) or not diag[i]["ok"]:
                continue
            distance = np.linalg.norm(tile.star_xy - tile.star_xy[i], axis=1)
            eligible = np.flatnonzero(valid & (distance >= 5))
            indices = eligible[np.argsort(distance[eligible], kind="stable")[:32]]
            output[i], diag[i][label] = _correct(tile.time, curves[i], refs[indices])
    # Retain the original error floor. Lower scatter alone is not evidence
    # of improved per-exposure precision.
    return replace(tile, tight=tight, wide=wide, diagnostics=diag)
