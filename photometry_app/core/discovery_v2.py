"""Asteroid/comet discovery v2. Matched residual peaks and multi-baseline linking."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


def _noise(image):
    stride = max(1, int(np.sqrt(image.size / 150000)))
    sample = image[::stride, ::stride]
    median = np.median(sample)
    return float(median), float(1.4826 * np.median(np.abs(sample - median)))


def matched_peaks(residual, *, fwhm, threshold, margin, limit, excluded=(),
                  min_snr=0., max_snr=0., template=None, reject_lines=True):
    """Return (x,y,peak,S/N) using empirical noise *after* PSF filtering.

    A wider smoothing kernel removes gradients. A reference, when supplied,
    downweights bright static structure where small PSF errors dominate.
    """
    sigma = np.clip(fwhm / 2.355, .65, 4.)
    data = np.asarray(residual, dtype=np.float32)
    if not np.isfinite(data).all():
        data = np.where(np.isfinite(data), data, 0.)
    smooth = gaussian_filter(data, sigma, truncate=3)
    smooth -= gaussian_filter(data, 3.5 * sigma, truncate=2.5)
    median, noise = _noise(smooth)
    if not np.isfinite(noise) or noise <= 0:
        return []
    smooth -= median
    h, w = data.shape
    margin = max(3, int(margin))
    # Filter above threshold first to avoid enumerating every noise maximum.
    score = smooth / noise
    if template is not None:
        base, _ = _noise(template)
        static = gaussian_filter(template, sigma, truncate=3)
        static -= base
        np.maximum(static, 0, out=static)
        score /= np.hypot(1., static * (.10 / noise))
    cut = max(threshold, min_snr)
    y, x = np.nonzero((score >= cut) & (smooth == maximum_filter(smooth, size=5)))
    keep = (x >= margin) & (x < w-margin) & (y >= margin) & (y < h-margin)
    if max_snr > 0:
        keep &= score[y, x] <= max_snr
    y, x = y[keep], x[keep]
    if reject_lines and len(y):
        # A bad column can produce dozens of local maxima. Test the shape in
        # each exposure, never the direction of the inter-frame motion.
        wing = max(4, int(np.ceil(3.5*sigma)))
        offsets = np.arange(wing, wing+8)
        offsets = np.r_[-offsets, offsets]
        cutoff = np.maximum(1.5, .32*score[y, x])[:, None]
        reject = np.zeros(len(y), dtype=bool)
        for axis in (0, 1):
            yy = y[:, None] + (offsets if axis==0 else 0)
            xx = x[:, None] + (offsets if axis==1 else 0)
            valid = (yy>=0) & (yy<h) & (xx>=0) & (xx<w)
            high = valid & (score[yy.clip(0, h-1), xx.clip(0, w-1)] >= cutoff)
            reject |= (valid.sum(axis=1) >= 8) & (high.sum(axis=1) >= .65*valid.sum(axis=1))
        y, x = y[~reject], x[~reject]
    exclusions = cKDTree(excluded) if len(excluded) else None
    result = []
    for i in np.argsort(-score[y, x]):
        if len(result) >= limit:
            break
        r, c = int(y[i]), int(x[i])
        patch = data[r-2:r+3, c-2:c+3]
        peak = float(patch.max())
        # Reject isolated hot pixels/cosmic rays and strong subtraction dipoles.
        if peak <= 0 or peak > .58 * np.maximum(patch, 0.).sum():
            continue
        if smooth[r-3:r+4, c-3:c+4].min() < -.75 * smooth[r, c]:
            continue
        def vertex(a, b, d):
            return float(.5 * (a - d) / (a - 2*b + d)) if a + d < 2*b else 0.

        cx = c + vertex(*smooth[r, c-1:c+2])
        cy = r + vertex(*smooth[r-1:r+2, c])
        if exclusions is not None and exclusions.query([cx, cy])[0] <= 6.:
            continue
        result.append((cx, cy, peak, float(score[r, c])))
    return result


def _pairs(hours):
    """Use separated observations, sampling long series at fixed quantiles."""
    ordered = np.argsort(hours)
    if len(ordered) > 14:
        ordered = ordered[np.rint(np.linspace(0, len(ordered)-1, 14)).astype(int)]
    span = np.ptp(hours)
    return [(a, b) for a, b in combinations(ordered, 2)
            if hours[b] - hours[a] >= .24 * span]


def link(rows, *, frame_times, pixel_scale_arcsec_per_pixel, minimum_candidate_frames,
         min_seed_displacement_px, min_motion_px_per_hour, max_motion_px_per_hour,
         cancel_callback=None, cancellation_message="Discover cancelled.", radius=1.55,
         max_rms=.85, min_fraction=.55, allow_gaps=True):
    """Fit tracks at actual exposure times, allowing gaps and unordered inputs.

    Use paired seeds across a substantial part of the time series. Look up all
    predicted positions in a frame in one tree query and refit only survivors.
    """
    from photometry_app.core.discovery import _build_candidate, _raise_if_cancelled

    if not frame_times:
        return []
    first = min(frame_times)
    hours = np.array([(t - first).total_seconds()/3600 for t in frame_times])
    span = np.ptp(hours)
    required = max(minimum_candidate_frames, int(np.ceil(min_fraction * len(rows))), 3)
    minimum = required
    if allow_gaps and len(rows) >= 12:
        minimum = min(required, max(minimum_candidate_frames, int(np.ceil(.45 * len(rows)))))
    if span <= 0 or len(set(frame_times)) < minimum:
        return []
    points = [np.array([(p.x, p.y) for p in frame], dtype=float).reshape(-1, 2) for frame in rows]
    trees = [cKDTree(p) for p in points]
    lo = min_motion_px_per_hour or 0.
    hi = max_motion_px_per_hour or np.inf
    candidates = {}
    seen = set()
    for a, b in _pairs(hours):
        _raise_if_cancelled(cancel_callback, cancellation_message)
        dt = hours[b] - hours[a]
        if not len(points[a]) or not len(points[b]):
            continue
        edges = trees[a].sparse_distance_matrix(trees[b], hi*dt + radius, output_type="ndarray")
        edges = edges[edges["v"] >= max(lo*dt-radius, min_seed_displacement_px)]
        for start in range(0, len(edges), 4096):
            _raise_if_cancelled(cancel_callback, cancellation_message)
            block = edges[start:start+4096]
            origin = points[a][block["i"]]
            velocity = (points[b][block["j"]] - origin)/dt
            indices = np.array([tree.query(origin + (t-hours[a])*velocity,
                                           distance_upper_bound=radius)[1]
                                for tree, t in zip(trees, hours)])
            valid = indices < np.array([len(p) for p in points])[:, None]
            for k in np.flatnonzero(valid.sum(axis=0) >= minimum):
                key = tuple((j, indices[j, k]) for j in np.flatnonzero(valid[:, k]))
                if key in seen:
                    continue
                seen.add(key)
                for _ in range(2):
                    times = hours[[j for j, _ in key]]
                    if len(np.unique(times)) < minimum:
                        break
                    xy = np.array([points[j][i] for j, i in key])
                    mid = times.mean()
                    slope = (times - mid) @ xy / np.sum((times - mid)**2)
                    predicted = xy.mean(axis=0) + (hours - mid)[:, None] * slope
                    updated = tuple((j, i) for j, tree in enumerate(trees)
                                    if (i := tree.query(predicted[j], distance_upper_bound=radius)[1]) < tree.n)
                    if updated == key:
                        break
                    key = updated
                if key in candidates or len({frame_times[j] for j, i in key}) < minimum:
                    continue
                matched = sorted((rows[j][i] for j, i in key), key=lambda d: d.observation_time)
                candidate = _build_candidate(matched, frame_hours=hours,
                                             pixel_scale_arcsec_per_pixel=pixel_scale_arcsec_per_pixel,
                                             discovery_method="v2")
                # Partial support needs a precise fit spread over most of the night.
                if len({p.observation_time for p in matched}) < required:
                    baseline = (matched[-1].observation_time - matched[0].observation_time).total_seconds()
                    if candidate.fit_rms_px > .35 or baseline < .75 * span * 3600:
                        continue
                if (lo <= candidate.motion_px_per_hour <= hi and candidate.fit_rms_px <= max_rms
                        and candidate.displacement_px >= max(3., min_seed_displacement_px)
                        and candidate.max_deflection_px <= radius):
                    candidates[key] = candidate
    # Competing fits that use the same detections are not independent movers.
    used = set()
    result = []
    for key, track in sorted(candidates.items(), key=lambda item: (-len(item[0]), item[1].fit_rms_px)):
        if len(used.intersection(key)) >= 2:
            continue
        used.update(key)
        result.append(track)
    return result
