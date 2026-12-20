"""Opt-in blind synthetic tracking on registered, signed residual images.

Input and output use zero-based x (column), y (row), pixels and seconds.
The reference time is halfway between the earliest and latest midpoints.
Search scores depend on the grid, noise and refinement. Calibrate thresholds
on matching controls before interpreting candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from photometry_app.core.tracking_sweep import TrackingNoiseError


@dataclass(frozen=True, slots=True)
class Track:
    x: float
    y: float
    vx: float
    vy: float
    score: float
    seed_index: int


def _filter(frames, widths, gpu=None, checkpoint=None):
    """Standardize after PSF correlation and weight by expected unit-flux S/N."""
    maps = np.empty(frames.shape, np.float32)
    weights = []
    for image, width, out in zip(frames, widths, maps):
        if checkpoint:
            checkpoint()
        sigma = width / 2.35482
        valid = np.isfinite(image)
        stride = max(1, int(np.sqrt(image.size/150000)))
        sky = image[::stride, ::stride][valid[::stride, ::stride]].astype('f', copy=False)
        if sky.size < 16:
            raise TrackingNoiseError("Too few valid sky pixels")
        baseline = np.median(sky)
        cut = 15*1.4826*np.median(np.abs(sky-baseline))
        radius = int(4*sigma+.5)
        g = np.exp(-.5*(np.arange(-radius, radius+1)/sigma)**2)
        g /= g.sum()
        complete = valid.all()
        if gpu is not None and complete:
            gpu.filter_frame(image, out, baseline, cut, g)
        else:
            clean = np.where(valid, image, 0.).astype('f', copy=False)
            clean[valid] -= baseline
            # A high isolated impulse has no seeing disk. Check the brightest
            # four-connected neighbor before it spreads through the filter.
            y, x = np.nonzero(clean > cut)
            inside = (y > 0) & (x > 0) & (y < image.shape[0]-1) & (x < image.shape[1]-1)
            y, x = y[inside], x[inside]
            wing = np.maximum.reduce([clean[y-1,x], clean[y+1,x], clean[y,x-1], clean[y,x+1]])
            isolated = wing < .20*clean[y,x]
            clean[y[isolated], x[isolated]] = 0
            gaussian_filter(clean, sigma, output=out, mode='constant')
        if complete:
            border = max(1, int(np.ceil(2.33*sigma-.5)))
            out[:border] = out[-border:] = np.nan
            out[:, :border] = out[:, -border:] = np.nan
        else:
            mass = gaussian_filter(valid.astype('f'), sigma, mode='constant')
            out[~valid | (mass < .98)] = np.nan
        sample = out[::stride, ::stride]
        sample = sample[np.isfinite(sample)]
        if sample.size < 16:
            raise TrackingNoiseError("Too few valid sky pixels")
        center = np.median(sample)
        noise = 1.4826 * np.median(np.abs(sample-center))
        if not np.isfinite(noise) or noise <= 0:
            raise TrackingNoiseError("Frame has no measurable sky noise")
        out -= center
        out /= noise
        # The central response to a unit-flux Gaussian is sum(PSF**2).
        weights.append(np.sum(g**2)**2 / noise)
    weights = np.asarray(weights)
    weights /= np.linalg.norm(weights)
    np.minimum(maps, 7., out=maps)
    maps *= weights.astype('f')[:, None, None]
    maps[~np.isfinite(maps)] = -np.inf
    return maps, weights


def _add(out, image, x, y):
    """Accumulate image[row+y,col+x]. Invalidate edges without wrapping."""
    h, w = out.shape
    if abs(y) >= h or abs(x) >= w:
        out.fill(-np.inf)
        return
    lo, hi = max(0, -y), min(h, h-y)
    left, right = max(0, -x), min(w, w-x)
    out[lo:hi, left:right] += image[lo+y:hi+y, left+x:right+x]
    if y < 0:
        out[:lo] = -np.inf
    elif y > 0:
        out[hi:] = -np.inf
    if x < 0:
        out[:, :left] = -np.inf
    elif x > 0:
        out[:, right:] = -np.inf


def _sweep(maps, dt, displacements, reuse_mib, checkpoint=None):
    # A group with identical relative shifts is reusable at any absolute
    # offset. Anchor on an actual frame so clipping preserves exact support.
    n, h, w = maps.shape
    best = np.full((h, w), -np.inf, np.float32)
    winner = np.zeros((h, w), np.intp)
    total = np.empty_like(best)
    capacity = int(reuse_mib*1024**2 // best.nbytes)
    block = 4 if capacity >= (n+3)//4 and n >= 8 else 1

    @lru_cache(maxsize=capacity)
    def partial(start, relative):
        result = maps[start].copy()
        for i, (x, y) in enumerate(relative, start+1):
            _add(result, maps[i], x, y)
        return result

    try:
        for index, delta in enumerate(displacements):
            if checkpoint:
                checkpoint()
            if np.any(np.abs(delta) > [w+1, h+1]):
                continue
            offsets = np.rint(dt[:, None]*delta).astype(int).tolist()
            total.fill(0)
            for start in range(0, n, block):
                x, y = offsets[start]
                image = maps[start]
                if block > 1:
                    key = tuple((u-x, v-y) for u, v in offsets[start+1:start+block])
                    image = partial(start, key)
                _add(total, image, x, y)
            np.copyto(winner, index, where=total > best)
            np.maximum(best, total, out=best)
    finally:
        partial.cache_clear()
    return best, winner


def _sample(maps, trials):
    """Quadratic interpolation of smooth PSF maps for local refinement."""
    n, h, w = maps.shape
    x, y = trials.transpose(2, 0, 1)
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    safe = (ix > 0) & (ix < w-1) & (iy > 0) & (iy < h-1)
    ix = ix.clip(1, w-2)
    iy = iy.clip(1, h-2)
    dx, dy = x-ix, y-iy
    value = np.zeros_like(x)
    t = np.arange(n)
    for j, wy in enumerate((dy*(dy-1)/2, 1-dy**2, dy*(dy+1)/2)):
        for i, wx in enumerate((dx*(dx-1)/2, 1-dx**2, dx*(dx+1)/2)):
            sample = maps[t, iy+j-1, ix+i-1]
            finite = np.isfinite(sample)
            safe &= finite
            value += wy*wx*np.where(finite, sample, 0.)
    return np.where(safe, value, -np.inf)


def _score(values, weights):
    # Limit the contribution of a single unusually strong exposure.
    valid = np.isfinite(values).all(axis=1)
    values = np.where(valid[:, None], values, 0.)
    total = values.sum(axis=1)
    k = values.argmax(axis=1)
    remaining = np.sqrt(np.maximum(1.e-12, 1-weights[k]**2))
    without = (total-values.max(axis=1))/remaining
    return np.where(valid, np.minimum(total, 1.5*without), -np.inf)


def _refine(maps, dt, weights, seeds):
    # At each scale take the best single position or displacement step.
    # Always re-evaluate the zero step in the same interpolated statistic.
    stencil = np.vstack((np.zeros(4), np.eye(4), -np.eye(4)))
    current = seeds.copy()
    for step in (1., .5, .25):
        offsets = stencil * [step, step, 2*step, 2*step]
        trial = current[:, None, :] + offsets
        flat = trial.reshape(-1, 4)
        locations = flat[:, None, :2] + dt[None, :, None] * flat[:, None, 2:]
        scores = _score(_sample(maps, locations), weights).reshape(len(current), -1)
        current = trial[np.arange(len(current)), scores.argmax(axis=1)]
    return current, scores.max(axis=1)


def search_tracks(frames, times_s, velocities, *, fwhm=2.5, threshold=6.,
                  mode='fast', max_candidates=25, reuse_mib=32,
                  backend='cpu', checkpoint=None) -> list[Track]:
    """Search a velocity grid (vx, vy in px/s) on a (time, y, x) cube.

    Use registered signed residuals scaled to a common flux system. Supply
    exposure midpoints in seconds, scalar or per-frame Gaussian FWHM in px,
    and NaN for masks. Every exposure must support the track. The fast mode
    returns a grid vector. Deep mode can move up to 3.5 px in displacement
    beyond a seed, including beyond grid boundaries. Set reuse_mib=0 for
    direct integer sums without caching. Neither mode models long trails.
    Use backend='cuda' for a strict GPU sweep and GPU Deep refinement,
    'auto' for CUDA with a warning on CPU fallback, or 'cpu' (default).
    CUDA filters finite images. Masked frames use the CPU filter. Sky
    statistics, candidate selection and final ranking always use the CPU.
    """
    if backend not in ('cpu', 'auto', 'cuda'):
        raise ValueError("Expected cpu, cuda or auto")
    data = np.asarray(frames)
    t = np.asarray(times_s, float)
    v = np.asarray(velocities, float)
    if (data.ndim != 3 or min(data.shape[1:]) < 8 or t.shape != (len(data),)
            or len(t) < 3 or not np.isfinite(t).all() or np.unique(t).size != len(t)):
        raise ValueError("Need at least three frames with distinct finite midpoints")
    widths = np.broadcast_to(np.asarray(fwhm, float), t.shape)
    if (v.ndim != 2 or v.shape[1] != 2 or not len(v) or not np.isfinite(v).all()
            or not np.isfinite(widths).all() or widths.min() < 1.5 or widths.max() > 20):
        raise ValueError("Expect finite velocity pairs and FWHM in [1.5, 20] px")
    if (mode not in ('fast', 'deep') or not np.isfinite(threshold) or threshold <= 0
            or not isinstance(max_candidates, (int, np.integer)) or max_candidates < 1
            or not np.isfinite(reuse_mib) or reuse_mib < 0):
        raise ValueError("Invalid mode, threshold, candidate count or cache size")
    span = np.ptp(t)
    dt = (t-t.min())/span-.5
    delta = v*span
    if backend != 'cpu':
        from .tracking_cuda import CudaSweep, _SOURCE
        from .tracking_cuda_driver import Driver

        try:
            with Driver(_SOURCE).active() as driver:
                gpu = CudaSweep(driver, data.shape)
                maps, weights = _filter(data, widths, gpu, checkpoint)
                return _search(maps, dt, delta, weights, widths, span, threshold,
                               mode, max_candidates, reuse_mib, gpu, checkpoint)
        except (RuntimeError, OSError) as exc:
            if backend == 'cuda':
                raise
            warnings.warn(f"CUDA unavailable, retrying on CPU: {exc}", RuntimeWarning, stacklevel=2)
    maps, weights = _filter(data, widths, checkpoint=checkpoint)
    return _search(maps, dt, delta, weights, widths, span, threshold,
                   mode, max_candidates, reuse_mib, None, checkpoint)


def _search(maps, dt, delta, weights, widths, span, threshold, mode, max_candidates, reuse_mib, gpu, checkpoint):
    if gpu is None:
        best, winner = _sweep(maps, dt, delta, reuse_mib, checkpoint)
    else:
        best, winner = gpu.sweep(maps, dt, delta, checkpoint)
    radius = max(1, int(np.median(widths)))
    floor = threshold if mode == 'fast' else max(.5*threshold, threshold-1.5)
    y, x = np.nonzero((best >= floor) & (best == maximum_filter(best, size=2*radius+1)))
    if not len(x):
        return []
    order = np.argsort(-best[y, x], kind='stable')[:max_candidates*8]
    x, y = x[order], y[order]
    indices = winner[y, x]
    seeds = np.column_stack((x, y, delta[indices]))
    if mode == 'deep':
        if gpu is None:
            seeds, scores = _refine(maps, dt, weights, seeds)
        else:
            seeds, scores = gpu.refine(dt, weights, seeds)
    else:
        offsets = np.rint(dt[None, :, None]*delta[indices, None]).astype(int)
        scores = _score(maps[np.arange(len(dt)), y[:, None]+offsets[:, :, 1],
                             x[:, None]+offsets[:, :, 0]], weights)
    tracks = []
    for k in np.argsort(-scores, kind='stable'):
        if scores[k] < threshold or len(tracks) == max_candidates:
            break
        cx, cy, dx, dy = map(float, seeds[k])
        if any((cx-r.x)**2+(cy-r.y)**2 + .25*((dx-r.vx*span)**2+(dy-r.vy*span)**2)
               < (2*radius)**2 for r in tracks):
            continue
        tracks.append(Track(cx, cy, dx/span, dy/span, float(scores[k]), int(indices[k])))
    return tracks
