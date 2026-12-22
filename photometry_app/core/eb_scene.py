"""Local simultaneous point-source extraction for crowded TESS cutouts."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.ndimage import median_filter

from .eb_trends import _scatter


def stable_cadences(tile):
    """Reject extreme image-wide excursions using up to 256 evenly spaced pixels."""
    ny, nx = tile.cleaned.shape[1:]
    y, x = np.meshgrid(np.arange(0, ny, (ny + 15)//16), np.arange(0, nx, (nx + 15)//16))
    pixels = tile.cleaned[tile.good_idx[:, None], y.ravel(), x.ravel()].astype(float)
    pixels = pixels[:, np.all(np.isfinite(pixels), axis=0)]
    if pixels.shape[1] < 24:
        return np.ones(len(tile.time), dtype=bool)
    deviation = abs(pixels - np.median(pixels, axis=0))
    scale = np.maximum(1., np.median(deviation, axis=0))
    return np.median(deviation/scale, axis=1) < 6


def _profile(x, y, centers, sigma):
    # Integrate over pixel boundaries rather than sampling at the pixel center.
    def mass(offset):
        return ndtr((offset + .5) / sigma) - ndtr((offset - .5) / sigma)
    return mass(x[:, None] - centers[:, 0]) * mass(y[:, None] - centers[:, 1])


def scene_flux(tile, stars, i):
    """Fit a target, its neighbors and a background plane at every usable cadence.

    Fit the common Gaussian width and position offset on the median image
    only. Do not use the target's period or eclipse phase to select a model.
    """
    xy = tile.star_xy
    sx, sy = xy[i]
    result = dict(available=False, unresolved=False, neighbors=0)
    ny, nx = tile.cleaned.shape[1:]
    if not (1.5 <= sx < nx - 1.5 and 1.5 <= sy < ny - 1.5):
        return None, result
    yy, xx = np.mgrid[:ny, :nx]
    mask = (abs(xx - sx) <= 4.5) & (abs(yy - sy) <= 4.5)
    x, y = xx[mask], yy[mask]
    pixels = tile.cleaned[tile.good_idx[:, None], y, x].astype(float)
    valid = np.isfinite(pixels).mean(axis=0) > .95
    if valid.sum() < 24:
        return None, result
    pixels, x, y = pixels[:, valid], x[valid], y[valid]
    distance = np.linalg.norm(xy - xy[i], axis=1)
    mag = np.array([s["tmag"] for s in stars])
    neighbors = np.flatnonzero((distance < 5.5) & (np.arange(len(xy)) != i))
    result["neighbors"] = len(neighbors)
    result["nearest_px"] = float(distance[neighbors].min()) if len(neighbors) else None
    # Mark unresolved sources even when a good combined light curve exists.
    result["unresolved"] = bool(np.any((distance[neighbors] < .8) & (mag[neighbors] <= mag[i] + 3)))
    keep = [i]
    for j in neighbors[np.argsort(mag[neighbors])]:
        if len(keep) >= min(len(x)//3, 20):
            break
        if np.min(np.linalg.norm(xy[keep] - xy[j], axis=1)) >= .65:
            keep.append(int(j))
    centers = xy[keep]
    plane = np.column_stack((np.ones(len(x)), (x-sx)/4, (y-sy)/4))
    med = np.nanmedian(pixels, axis=0)
    weight = 1 / np.sqrt(np.maximum(med, max(1., np.median(abs(med)))))
    best = None
    for sigma in (.55, .75, .95, 1.15):
        for offset in ((0, 0), (.25, 0), (-.25, 0), (0, .25), (0, -.25)):
            profiles = _profile(x, y, centers + offset, sigma)
            design = np.column_stack((profiles, plane))
            weighted = design * weight[:, None]
            coeff, _, rank, _ = np.linalg.lstsq(weighted, med * weight, rcond=1e-6)
            if rank < design.shape[1] or coeff[0] <= 0:
                continue
            score = float(np.sum(((med - design @ coeff) * weight) ** 2))
            if best is None or score < best[0]:
                best = score, weighted, sigma, offset, profiles
    if best is None:
        return None, result
    _, weighted, sigma, offset, profiles = best
    kernel = np.linalg.pinv(weighted, rcond=1e-6)[0] * weight
    amplification = np.linalg.norm(kernel) * np.linalg.norm(profiles[:, 0])
    result.update(width_px=sigma, offset_px=list(offset), noise_gain=float(amplification),
                  sources_fit=len(centers))
    if amplification > 4:
        return None, result
    # A missing pixel in the fitted stamp invalidates this cadence.
    flux = pixels @ kernel
    ok = np.isfinite(flux) & (flux > 0)
    if ok.sum() < max(50, .7 * len(flux)):
        return None, result
    flux[~ok] = np.nan
    flux /= np.nanmedian(flux)
    result["available"] = True
    return flux, result


def aperture_flux(tile, i):
    """Independent aperture for fields with poor reference-star photometry."""
    sx, sy = tile.star_xy[i]
    ny, nx = tile.cleaned.shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    y, x = np.where((xx - sx)**2 + (yy - sy)**2 < 1.5**2)
    if len(x) < 4:
        return None
    flux = tile.cleaned[tile.good_idx[:, None], y, x].sum(axis=1, dtype=float)
    ok = np.isfinite(flux) & (flux > 0)
    if ok.sum() < max(50, .7 * len(flux)):
        return None
    flux[~ok] = np.nan
    return flux / np.nanmedian(flux)


def flatten(time, flux):
    """Remove local slow drift from a search curve, preserving gaps."""
    ok = np.isfinite(flux)
    out = flux.copy()
    if ok.sum() < 50:
        return out
    t, y = time[ok], flux[ok]
    step = np.median(np.diff(t))
    if step <= 0:
        return out
    width = max(9, min(401, int(round(2.0 / step)) | 1))
    edges = np.r_[0, np.flatnonzero(np.diff(t) > max(6 * step, .15)) + 1, len(t)]
    for start, end in zip(edges[:-1], edges[1:]):
        segment = y[start:end]
        if len(segment) < width // 2:
            continue
        trend = median_filter(segment, size=width, mode="reflect")
        # A second pass prevents narrow eclipses from pulling the baseline down.
        scatter = max(_scatter(segment - trend), 1e-6)
        clean = np.where(abs(segment - trend) > 3 * scatter, trend, segment)
        y[start:end] = segment - median_filter(clean, size=width, mode="reflect") + 1
    out[ok] = y
    return out
