"""Attribute an eclipse to a catalog position using the missing light in each dip."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .eb_scene import _profile
from .eb_trends import _scatter
from .tess_pipeline import TESS_PIXEL_SCALE_ARCSEC


def _differences(t, stamps, period, event, other):
    """Interpolate between local flanks and mask the other eclipse, even across phase zero."""
    allowed = np.ones(len(t), dtype=bool)
    if other:
        dt = t - other["t0_bjd"]
        allowed &= abs(dt - period * np.rint(dt / period)) > .65 * other["duration_hours"] / 24
    width = event["duration_hours"] / 24
    dt = t - event["t0_bjd"]
    cycles = np.rint(dt / period)
    outer = min(2.2 * width, .45 * period)
    for n in np.unique(cycles):
        offset = dt - n * period
        inside = allowed & (abs(offset) <= .45 * width)
        left = allowed & (offset >= -outer) & (offset < -.75 * width)
        right = allowed & (offset <= outer) & (offset > .75 * width)
        if inside.sum() < 2 or min(left.sum(), right.sum()) < 1 or left.sum()+right.sum() < 4:
            continue
        x0, center, x1 = [np.median(offset[m]) for m in (left, inside, right)]
        a, b, c = [np.median(stamps[m], axis=0) for m in (left, inside, right)]
        yield a + (c - a) * ((center - x0) / (x1 - x0)) - b


def _position(x, y, images):
    """Fit one pixel-integrated source plus a local plane to the median difference."""
    if len(images) < 2:
        return None
    stack = np.asarray(images, dtype=float)
    keep = np.all(np.isfinite(stack), axis=0)
    if keep.sum() < 25:
        return None
    x, y, stack = x[keep], y[keep], stack[:, keep]
    plane = np.column_stack((np.ones(len(x)), x, y))
    diff = np.median(stack, axis=0)
    # Remove a slope before picking the start position. The final fit estimates it jointly.
    background = np.linalg.lstsq(plane, diff, rcond=None)[0]
    signal = diff - plane @ background
    peak = int(np.argmax(signal))
    scale = float(signal[peak])
    if scale <= 1e-10:
        return None
    signal /= scale

    def residual(v):
        psf = _profile(x, y, v[None, :2], v[2])[:, 0]
        return v[3] * psf + plane @ v[4:] - signal

    guess = [x[peak], y[peak], .8, 4, 0, 0, 0]
    result = least_squares(residual, guess, bounds=(
        [x.min(), y.min(), .4, 0, -np.inf, -np.inf, -np.inf],
        [x.max(), y.max(), 1.6, np.inf, np.inf, np.inf, np.inf]),
        loss="soft_l1", f_scale=.12, max_nfev=60)
    if not result.success:
        return None
    dx, dy, sigma, amplitude = result.x[:4]
    # A truncated or poorly resolved peak cannot support a unique association.
    if min(dx-x.min(), x.max()-dx, dy-y.min(), y.max()-dy) < .8 or result.active_mask[2]:
        return None
    profile = _profile(x, y, result.x[None, :2], sigma)[:, 0]
    # Project away the plane before measuring support in independent events.
    kernel = profile - plane @ np.linalg.lstsq(plane, profile, rcond=None)[0]
    norm = np.linalg.norm(kernel)
    if norm < 1e-8:
        return None
    contributions = stack @ kernel / (norm**2 * scale)
    support = int(np.sum(contributions > .25 * amplitude))
    noise = max(_scatter(result.fun)/norm, np.std(contributions, ddof=1)/np.sqrt(len(stack)), 1e-6)
    snr = float(amplitude / noise)
    quality = 1 - float(result.fun @ result.fun) / max(float(signal @ signal), 1e-9)
    if snr < 5 or quality < .4 or support < max(2, .6*len(stack)):
        return None
    return dict(dx_px=float(dx), dy_px=float(dy), width_px=float(sigma),
                offset_arcsec=float(np.hypot(dx, dy) * TESS_PIXEL_SCALE_ARCSEC),
                error_px=max(.10, float(1.5*sigma/snr)), snr=snr,
                explained_fraction=quality, supported_events=support, events=len(stack))


def localize(tile, stars, i, fit, good):
    """Localize each train independently and require agreement before assigning a TIC."""
    sx, sy = tile.star_xy[i]
    result = dict(status="unavailable", source_tic=None, primary=None, secondary=None)
    if not np.isfinite([sx, sy]).all():
        return result
    ny, nx = tile.cleaned.shape[1:]
    x0, y0 = round(sx), round(sy)
    yy, xx = np.mgrid[max(0, y0-6):min(ny, y0+7), max(0, x0-6):min(nx, x0+7)]
    x, y = xx.ravel(), yy.ravel()
    stamps = tile.cleaned[tile.good_idx[good, None], y, x].astype(float)
    t = tile.time[good]
    positions = []
    for key, other in (("primary", "secondary"), ("secondary", "primary")):
        if not fit[key]:
            continue
        images = list(_differences(t, stamps, fit["period_days"], fit[key], fit[other]))
        pos = _position(x-sx, y-sy, images)
        if pos is None:
            continue
        result[key] = pos
        positions.append([pos["dx_px"], pos["dy_px"]])
        distance = np.linalg.norm(tile.star_xy - [sx+pos["dx_px"], sy+pos["dy_px"]], axis=1)
        ranked = np.argsort(distance)
        j = ranked[0]
        pos.update(nearest_tic=int(stars[j]["tic_id"]), nearest_px=float(distance[j]))
        tolerance = max(.4, 2.5 * pos["error_px"])
        if distance[j] > min(.65, tolerance):
            pos["match"] = "unmatched"
        elif len(ranked) > 1 and distance[ranked[1]] - distance[j] < tolerance:
            pos["match"] = "confused"
        else:
            pos["match"] = "target" if j == i else "neighbor"
    if len(positions) != 2:
        return result
    a, b = result["primary"], result["secondary"]
    separation = float(np.linalg.norm(np.subtract(*positions)))
    result["separation_px"] = separation
    if separation > max(.45, 3*np.hypot(a["error_px"], b["error_px"])):
        result["status"] = "inconsistent"
    elif a["match"] != b["match"] or a["nearest_tic"] != b["nearest_tic"]:
        result["status"] = "confused"
    else:
        result["status"] = a["match"]
        if a["match"] in ("target", "neighbor"):
            result["source_tic"] = a["nearest_tic"]
    return result
