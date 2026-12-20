"""Blind shift-and-add on registered difference images, with no source seeds.

Coordinates are zero-based (x=column, y=row) at the middle of the time span.
Velocities are image pixels per second. Pixel masks are NaNs. Every input
frame must support a trial. For mosaics, load a halo around each disjoint
reference-position ROI, accounting for displacement, PSF and trail length.

The reported score is a *search statistic*, not a calibrated false-alarm
probability. Use independent exposures, time shuffles and shifted controls.
The optional CUDA accelerator compiles an in-memory kernel with the installed
CUDA Toolkit. It does not require changes to the Python environment.
"""
from __future__ import annotations

import ctypes as ct
import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from photometry_app.core.nea_tracking_v3_ptx import precompiled_ptx
from photometry_app.core.tracking_cuda_driver import Driver
from photometry_app.core.tracking_sweep import TrackingNoiseError


def _times(times_s):
    t = np.asarray(times_s, dtype=float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or len(np.unique(t)) != len(t):
        raise ValueError("Need at least three distinct, finite exposure midpoints in seconds")
    return t


def velocity_grid(times_s, pixel_scale, min_speed, max_speed, *, step_px=2., max_trials=5_000_000):
    """Cartesian grid within an inclusive speed annulus in arcsec/hour.

    step_px is spacing in pixels over the entire span in each component.
    A source inside a complete grid cell thus differs by at most step_px/sqrt(8)
    at either end, before nearest-pixel sampling. At speed boundaries allow
    additional margin for incomplete cells, scale variation and acceleration.
    """
    span = np.ptp(_times(times_s))
    if (not np.isfinite([pixel_scale, min_speed, max_speed, step_px]).all()
            or not 0 <= min_speed <= max_speed or step_px <= 0 or pixel_scale <= 0):
        raise ValueError("Invalid speed interval, scale or grid spacing")
    unit = step_px / span
    speed = unit * pixel_scale * 3600.
    inner, outer = min_speed / speed, max_speed / speed
    if math.pi * (outer**2 - inner**2) > max_trials * 1.01 or outer > max_trials:
        raise ValueError("Velocity grid too large. Split speed bands, shorten baseline or increase step_px")
    r = math.floor(outer + 1e-10)
    xs, ys = [], []
    for y in range(-r, r+1):
        lo = math.ceil(math.sqrt(max(0., inner*inner - y*y)) - 1e-10)
        hi = math.floor(math.sqrt(max(0., outer*outer - y*y)) + 1e-10)
        if hi < lo:
            continue
        x = (np.arange(-hi, hi+1) if lo == 0 else
             np.r_[np.arange(-hi, -lo+1), np.arange(lo, hi+1)])
        xs.append(x)
        ys.append(np.full_like(x, y))
    if not xs or sum(map(len, xs)) > max_trials:
        raise ValueError("Velocity grid is empty or exceeds max_trials")
    return np.column_stack([np.concatenate(xs), np.concatenate(ys)]) * unit


def trail_velocity_grid(times_s, pixel_scale, min_speed, max_speed, *, exposure_s,
                        step_px=2., radial_fraction=.7, max_trials=5_000_000):
    """Polar bank with coarser along-track resolution for elongated sources.

    Inputs share units with velocity_grid. Every nonzero shell spans a full
    revolution. Tangential spacing is <= step_px in total-displacement units.
    Consecutive radii are separated by at most the larger of step_px or
    radial_fraction times the shortest trail on the inner shell. Thus, at
    either temporal endpoint the nearest radial trial has a mismatch of at
    most one quarter of that spacing. The approximation assumes uniform
    illumination and straight motion; fast variability can bias centroids.
    Both speed boundaries are sampled. Use a fixed grid to quantify losses.
    """
    span = np.ptp(_times(times_s))
    exp = np.broadcast_to(np.asarray(exposure_s, dtype=float), (len(times_s),))
    if (not np.isfinite([pixel_scale, min_speed, max_speed, step_px, radial_fraction]).all()
            or not 0 <= min_speed <= max_speed or not (0 < radial_fraction <= 1.)
            or step_px <= 0 or pixel_scale <= 0 or exp.min() < 0 or not np.isfinite(exp).all()):
        raise ValueError("Invalid exposure, velocity range, scale or polar sampling")
    lo, hi = np.array([min_speed, max_speed]) * span/(3600*pixel_scale)
    rate = exp.min()/span * radial_fraction
    shells, size = [], 0
    while True:
        n = 1 if lo == 0 else 4*max(1, math.ceil(.5*np.pi*lo / step_px))
        size += n
        if size > max_trials:
            raise ValueError("Polar bank exceeds max_trials; split speed bands or shorten baseline")
        shells.append((lo, n))
        if lo >= hi:
            break
        step = max(step_px, lo*rate)
        # Divide a short final gap evenly to avoid nearly duplicated shells.
        gap = hi-lo
        lo = hi if gap <= step else lo + (gap/2 if gap < 2*step else step)
    bank = np.empty((size,2), dtype=float)
    pos = 0
    for j,(displacement,n) in enumerate(shells):
        angle = (np.arange(n) + .5*(j % 2)) * (2*np.pi/n)
        bank[pos:pos+n,0] = np.cos(angle) * (displacement/span)
        bank[pos:pos+n,1] = np.sin(angle) * (displacement/span)
        pos += n
    return bank


def _prepare(frames, widths, checkpoint=None):
    # PSF correlation, with a separate mask so a few bad pixels cannot poison
    # an image. Reject centers with >2% masked Gaussian mass, including edges.
    cube = np.empty(frames.shape, dtype=np.float32)
    scales = []
    for f, width, out in zip(frames, widths, cube):
        if checkpoint:
            checkpoint()
        sigma = width / 2.35482
        finite = np.isfinite(f)
        gaussian_filter(np.where(finite, f, 0.).astype('f'), sigma, mode='constant', output=out)
        mass = gaussian_filter(finite.astype('f'), sigma, mode='constant')
        out[~finite | (mass < .98)] = np.nan
        stride = max(1, int(math.sqrt(out.size / 200_000)))
        med, scale = _scale(out[::stride, ::stride])
        out -= med
        out /= scale
        scales.append((med, scale))
    return cube, scales


def _scale(sample):
    valid = sample[np.isfinite(sample)]
    if len(valid) < 16:
        raise TrackingNoiseError("Too few unmasked pixels to estimate the noise")
    med = float(np.median(valid))
    sig = float(np.median(np.abs(valid-med))) * 1.4826022
    if sig <= 0 or not np.isfinite(sig):
        raise TrackingNoiseError("No measurable noise dispersion in frame")
    return med, sig


def _groups(v, widths, exp):
    """Pool nearby trail kernels. Shift rates themselves remain unbinned."""
    max_exp = exp.max()
    width = widths.min()
    trails = np.hypot(v[:, 0], v[:, 1]) * max_exp
    # Logarithmic length bins and orientation modulo 180 degrees.
    index = np.zeros(len(v), dtype=int)
    use = trails > .65*width
    index[use] = 1 + np.floor(np.log(trails[use]/(.65*width))/np.log(1.5)).astype(int)
    for i in np.unique(index):
        ix = np.flatnonzero(index == i)
        if not i:
            yield ix, np.zeros((len(exp), 2))
            continue
        upper = .65*width * 1.5**int(i)
        bins = max(3, math.ceil(np.pi * min(upper, trails[ix].max())/(1.7*width)))
        a = np.arctan2(v[ix, 1], v[ix, 0])
        faces = np.rint(a * (bins/np.pi)).astype(int) % bins
        for j in np.unique(faces):
            indices = ix[faces == j]
            # Circular mean avoids an orientation bias on a sparse grid.
            vec = v[indices]
            ang = np.angle(np.mean(np.exp(2j*np.arctan2(vec[:, 1], vec[:, 0]))))/2
            length = np.median(trails[indices])
            yield indices, np.outer(exp * length/max_exp, [math.cos(ang), math.sin(ang)])


def _line(delta):
    """Bilinearly sampled finite-exposure line kernel for a blurred point map."""
    n = max(1, math.ceil(2*np.hypot(*delta)))
    samples = ((np.arange(n) + .5)/n - .5)[:, None] * delta
    sparse = {}
    for x, y in samples:
        for j in (math.floor(y), math.floor(y)+1):
            for i in (math.floor(x), math.floor(x)+1):
                weight = (1.-abs(x-i)) * (1.-abs(y-j))/n
                if weight > 1.e-8:
                    sparse[i, j] = sparse.get((i, j), 0.) + weight
    return [(x, y, np.float32(w)) for (x, y), w in sparse.items()]


def _slices(h, w, rx, ry):
    return slice(ry, h-ry), slice(rx, w-rx)


def _blur(a, kernel):
    h, w = a.shape
    rx = max(abs(x) for x, y, r in kernel)
    ry = max(abs(y) for x, y, r in kernel)
    out = np.full_like(a, np.nan)
    if 2*ry >= h or 2*rx >= w:
        return out
    mid = out[_slices(h, w, rx, ry)]
    mid.fill(0)
    for x, y, weight in kernel:
        mid += weight * a[ry+y:h-ry+y, rx+x:w-rx+x]
    return out


def _cpu(cube, kernels, shifts, ids, roi, best, winning, cap, group_scales, checkpoint=None):
    """Reference backend. Vectorized over image coordinates, one motion at a time."""
    n, h, w = cube.shape
    left, top, right, bottom = roi
    if kernels is None:
        filtered = cube
        group_scales.append(None)
    else:
        filtered = np.empty_like(cube)
        stats = []
        for f, kernel, dest in zip(cube, kernels, filtered):
            dest[:] = _blur(f, kernel)
            shift, scale = _trail_scale(dest)
            stats.append((shift, scale))
            dest -= shift
            dest /= scale
        group_scales.append(stats)
    filtered = np.minimum(filtered, np.float32(cap))
    count = 0
    for track, ident in zip(shifts, ids):
        if checkpoint:
            checkpoint()
        rx, ry = np.abs(track).max(axis=0)
        x0, x1 = max(left, rx), min(right, w-rx)
        y0, y1 = max(top, ry), min(bottom, h-ry)
        if x1 <= x0 or y1 <= y0:
            continue
        xy = np.s_[y0-top:y1-top, x0-left:x1-left]
        total = np.zeros((y1-y0, x1-x0), np.float32)
        high = np.full_like(total, -np.inf)
        for frame, (dx, dy) in zip(filtered, track):
            sample = frame[y0+dy:y1+dy, x0+dx:x1+dx]
            total += sample
            np.maximum(high, sample, out=high)
        score = np.minimum(total, (total-high) * np.float32(1.35*n/(n-1))) / np.float32(np.sqrt(n))
        count += int(np.isfinite(score).sum())
        take = score > best[xy]
        np.copyto(best[xy], score, where=take)
        winning[xy][take] = ident
    return count


def _trail_scale(frame):
    stride = max(1, math.ceil(math.sqrt(frame.size / 16384)))
    return _scale(frame[::stride, ::stride])


_CODE = r'''
extern "C" __global__
void trail(const float *image, float *output, const int *starts,
           const int *kernel, int w, int h, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h*n) return;
    int f = p/(w*h), i = p - f*w*h, y = i/w, x = i-y*w;
    float val = 0;
    for (int s=starts[f]; s<starts[f+1]; ++s) {
        int sx = x + kernel[s*3], sy = y + kernel[s*3+1];
        if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
            val=__int_as_float(0x7fc00000); break;
        }
        val += image[(f*h+sy)*w+sx] * __int_as_float(kernel[s*3+2]);
    }
    output[p] = val;
}

extern "C" __global__
void samples(const float *cube, float *output, int w, int h, int n, int stride) {
    int nx=(w+stride-1)/stride, ny=(h+stride-1)/stride;
    int id=blockIdx.x*blockDim.x + threadIdx.x;
    if (id >= nx*ny*n) return;
    int f=id/(nx*ny), y=(id/nx)%ny, x=id%nx;
    output[id] = cube[(f*h+y*stride)*w+x*stride];
}

extern "C" __global__
void normalize(float *cube, const float *scale, int area, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= area*n) return;
    int f=i/area;
    cube[i]=(cube[i]-scale[2*f])/scale[2*f+1];
}

extern "C" __global__
void search_tracks(const float *cube, const int *table, float *best, int *ids,
                   unsigned int *counts, int w, int h, int left, int top, int rw,
                   int rh, int n, int trials, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rw*rh) return;
    int x=i%rw+left, y=i/rw+top, pos=y*w+x;
    int mx=min(x,w-1-x), my=min(y,h-1-y);
    float high=best[i];
    int bid=ids[i];
    int valid=0;
    const float gain=1.35f*n/(n-1);
    const float norm=rsqrtf((float)n);
    for (int j=0; j<trials; ++j) {
        const int *row=table+j*(n+3);
        if (mx < row[0] || my < row[1]) continue;
        float sum=0, peak=-1.e38f;
        #pragma unroll 4
        for (int k=0; k<n; ++k) {
            float val=cube[pos+row[k+3]];
            val = val>cap ? cap : val;
            sum += val;
            peak = fmaxf(peak,val);
        }
        if (!isfinite(sum)) continue;
        ++valid;
        float score=fminf(sum, (sum-peak)*gain)*norm;
        if (score>high) { high=score; bid=row[2]; }
    }
    best[i]=high; ids[i]=bid;
    counts[i]+=valid;
}
'''


def _kernel_list(lengths):
    if not np.any(lengths):
        return None
    if np.all(lengths == lengths[0]):
        return [_line(lengths[0])] * len(lengths)
    return [_line(delta) for delta in lengths]


def _cuda(cube, times, v, groups, roi, best, winning, cap, group_scales, checkpoint=None, gpu_pace=None):
    n, h, w = cube.shape
    left, top, right, bottom = roi
    size = best.size
    counts = np.zeros(best.shape, np.uint32)
    # Keep launches small enough for a display GPU.
    base_batch = max(1, min(4096, 1_200_000_000 // (size*n)))
    with Driver(_CODE, ptx=precompiled_ptx(_CODE)).active() as gpu:
        device_cube = gpu.alloc(cube.nbytes)
        gpu.put(device_cube, cube)
        values = gpu.alloc(best.nbytes)
        gpu.put(values, best)
        ids = gpu.alloc(winning.nbytes)
        gpu.put(ids, winning)
        good = gpu.alloc(counts.nbytes)
        gpu.put(good, counts)
        tracks = gpu.alloc(4*base_batch*(n+3))
        if any(np.any(lengths) for group, lengths in groups):
            trail = gpu.alloc(cube.nbytes)
            stride = max(1, math.ceil(math.sqrt(w*h/16384)))
            samples = np.empty((n, math.ceil(h/stride), math.ceil(w/stride)), np.float32)
            patch = gpu.alloc(samples.nbytes)
            first = gpu.alloc((n+1)*4)
            # Each line sample expands to at most four bilinear weights.
            max_terms = max(4*(1+math.ceil(2*np.linalg.norm(d, axis=1).max()))*n
                            for g, d in groups if np.any(d))
            offsets = gpu.alloc(max_terms * 12)
        for g, lengths in groups:
            kernels = _kernel_list(lengths)
            use = device_cube
            if kernels is not None:
                starts = np.cumsum([0]+[len(k) for k in kernels], dtype=np.int32)
                flat = [(x,y,c.view(np.int32)) for k in kernels for x,y,c in k]
                assert len(flat) <= max_terms
                gpu.put(first, starts)
                gpu.put(offsets, np.asarray(flat, np.int32))
                gpu.launch('trail', cube.size, device_cube, trail, first, offsets, w, h, n)
                gpu.launch('samples', samples.size, trail, patch, w, h, n, stride)
                gpu.get(samples, patch)
                scale = np.asarray([_scale(a) for a in samples], np.float32)
                group_scales.append(scale)
                gpu.put(patch, scale)
                gpu.launch('normalize', cube.size, trail, patch, h*w, n)
                use = trail
            else:
                group_scales.append(None)
            start = 0
            while start < len(g):
                if checkpoint:
                    checkpoint()
                divisor, pause_s = gpu_pace() if callable(gpu_pace) else (gpu_pace or (1, 0.0))
                step = max(1, base_batch // max(1, int(divisor)))
                b = g[start:start+step]
                start += len(b)
                shifts = _shifts(v[b], times)
                rows = np.empty((len(b), n+3), np.int32)
                rows[:, :2] = np.abs(shifts).max(axis=1)
                rows[:, 2] = b
                rows[:, 3:] = shifts[:, :, 0] + w * shifts[:, :, 1] + np.arange(n)*(h*w)
                gpu.put(tracks, rows)
                gpu.launch('search_tracks', size, use, tracks, values, ids, good, w, h, left,
                           top, right-left, bottom-top, n, len(b), ct.c_float(cap))
                if pause_s and pause_s > 0:
                    gpu.call('CtxSynchronize')
                    time.sleep(float(pause_s))
        gpu.get(best, values)
        gpu.get(winning, ids)
        gpu.get(counts, good)
    return int(counts.sum(dtype=np.uint64))


def _shifts(v, centered):
    return np.rint(v[:, None, :] * centered[None, :, None]).astype(np.int32)


def _sample_line(frame, kernel, x, y):
    score = np.zeros(x.shape, np.float32)
    h, w = frame.shape
    for dx, dy, weight in kernel:
        iy, ix = y+dy, x+dx
        valid = (iy >= 0) & (ix >= 0) & (ix < w) & (iy < h)
        score[~valid] = np.nan
        score[valid] += weight * frame[iy[valid], ix[valid]]
    return score


def _get_tracks(cube, centered, v, groups, group_scales, roi, best, winning, threshold, max_candidates,
                min_sep_px, cap):
    n, h, w = cube.shape
    radius = int(math.floor(min_sep_px))
    yy, xx = np.nonzero((best >= threshold) & (best == maximum_filter(best, size=2*radius+1)))
    order = np.argsort(-best[yy, xx], kind="stable")
    seeds, ends = [], np.empty((max_candidates, 4), float)
    for k in order:
        if len(seeds) >= max_candidates:
            break
        i, j = int(yy[k]), int(xx[k])
        x, y = j+roi[0], i+roi[1]
        idx = int(winning[i, j])
        vx, vy = v[idx]
        edge = np.array([x+vx*centered.min(), y+vy*centered.min(),
                         x+vx*centered.max(), y+vy*centered.max()])
        if np.any(np.sum((ends[:len(seeds)]-edge)**2, axis=1) <= 2*(2*min_sep_px)**2):
            continue
        ends[len(seeds)] = edge
        seeds.append(dict(x=x, y=y, vx=float(vx), vy=float(vy), score=float(best[i, j]),
                          velocity_index=idx))
    if not seeds:
        return seeds, len(xx)
    # Extract per-frame diagnostics only at winning locations.
    look = np.zeros(len(v), bool)
    look[[r['velocity_index'] for r in seeds]] = True
    for (g, lengths), scales in zip(groups, group_scales):
        if not look[g].any():
            continue
        indices = set(g[look[g]])
        rows = [r for r in seeds if r['velocity_index'] in indices]
        x0 = np.array([p['x'] for p in rows])
        y0 = np.array([p['y'] for p in rows])
        offsets = _shifts(v[[p['velocity_index'] for p in rows]], centered)
        kernels = _kernel_list(lengths)
        vals = np.empty((len(rows), n), np.float32)
        for t in range(n):
            x, y = x0+offsets[:, t, 0], y0+offsets[:, t, 1]
            if kernels is None:
                vals[:, t] = cube[t, y, x]
            else:
                med, scale = scales[t]
                vals[:, t] = (_sample_line(cube[t], kernels[t], x, y)-med)/scale
        for r, values in zip(rows, vals):
            clipped = np.minimum(values, np.float32(cap))
            r.update(frame_scores=values.tolist(), support=int((values > 1).sum()),
                     raw_score=float(values.sum()/np.sqrt(n)),
                     odd=float(clipped[::2].sum()/np.sqrt(len(clipped[::2]))),
                     even=float(clipped[1::2].sum()/np.sqrt(len(clipped[1::2]))),
                     leave_brightest_out=float((clipped.sum()-clipped.max())/np.sqrt(n-1)))
    return seeds, len(xx)


def search(frames, times_s, velocities, *, fwhm=2.5, exposure_s=0., threshold=6.,
           backend='auto', max_candidates=200, roi=None, min_sep_px=None, cap=7.,
           checkpoint=None, gpu_pace=None):
    """Maximize a clipped, masked, shift-and-add statistic over unknown motion.

    frames: (n,height,width) registered residual images. Positive sources,
        NaNs for unusable pixels. Point and trail maps are standardized per
        frame by robust MAD. Provide images containing a sky-noise sample.
    times_s: distinct frame midpoints in seconds; ordering may be arbitrary.
    velocities: (m,2) image pixels/s; every vector is tested without a seed.
    fwhm, exposure_s: scalar or per-frame seeing (pixels) and exposure (s).
        A zero exposure disables trail matching for that frame.
    roi: optional x0,y0,x1,y1 reference-position rectangle; upper bounds excluded.
        Pixel coordinates returned are always relative to the input frames.
    backend: 'cpu', 'cuda' or 'auto' (CUDA when available). The CPU fallback
        is for small pilots. For large runs prefer explicit 'cuda'.
    cap: per-frame upper clip in standardized units. Lower outliers are kept.
        The score cannot exceed 1.35 times the leave-brightest-out mean
        scaled by sqrt(n). Nominal full-stack score equals sum/sqrt(n).
    min_sep_px: spatial nonmaximum radius; endpoints are also suppressed
        within twice this RMS separation. Only one winning rate per pixel.
    """
    start = time.perf_counter()
    a = np.asarray(frames)
    t = _times(times_s)
    if a.ndim != 3 or len(a) != len(t) or min(a.shape[1:]) < 8 or a.size >= 2**31:
        raise ValueError("Expect a registered [time,y,x] cube with one frame per timestamp")
    if backend not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Select cpu, cuda or auto')
    n, h, w = a.shape
    widths = np.broadcast_to(np.asarray(fwhm, float), (n,))
    exp = np.broadcast_to(np.asarray(exposure_s, float), (n,))
    if (not np.isfinite(widths).all() or widths.min() <= 0 or not np.isfinite(exp).all()
            or exp.min() < 0):
        raise ValueError("Invalid seeing or exposure duration")
    if min_sep_px is None:
        min_sep_px = max(1., float(np.median(widths)))
    if (not isinstance(max_candidates, (int, np.integer)) or max_candidates < 1
            or not np.isfinite([threshold, cap, min_sep_px]).all() or cap <= 0 or min_sep_px < 0):
        raise ValueError("Invalid thresholds")
    box = (0, 0, w, h) if roi is None else tuple(map(int, roi))
    if len(box) != 4 or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
        raise ValueError("ROI must lie inside the input cube")
    v = np.asarray(velocities, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Provide an array of finite [vx,vy] trials")
    ref = float(t.min()+np.ptp(t)/2)
    dt = (t-t.min())-np.ptp(t)/2
    if np.max(np.abs(v)) * np.ptp(t) >= 2**30:
        raise ValueError("Velocities too large for integer pixel shifts")
    # Exclude geometrically impossible rates from both backends. Keep
    # original row numbers for the exact velocity-index audit.
    usable = ((np.rint(np.abs(v)*np.ptp(t)*.5)*2 < [w, h]).all(axis=1)
              & (np.abs(v)*exp.max() < [w-2, h-2]).all(axis=1))
    possible = np.flatnonzero(usable)
    groups = [(possible[ix], lengths) for ix, lengths in _groups(v[possible], widths, exp)]
    cube, scales = _prepare(a, widths, checkpoint)
    best = np.full((box[3]-box[1], box[2]-box[0]), -np.inf, np.float32)
    winning = np.full(best.shape, -1, np.int32)
    prepared = time.perf_counter()
    fallback = ''
    group_scales = []
    if backend != 'cpu':
        try:
            count = _cuda(cube, dt, v, groups, box, best, winning, cap, group_scales, checkpoint, gpu_pace)
            backend = 'cuda'
        except (RuntimeError, OSError) as exc:
            if backend == 'cuda':
                raise
            fallback = str(exc)
            backend = 'cpu'
            best.fill(-np.inf)
            winning.fill(-1)
            group_scales.clear()
    if backend == 'cpu':
        count = 0
        for g, lengths in groups:
            count += _cpu(cube, _kernel_list(lengths), _shifts(v[g], dt), g,
                          box, best, winning, cap, group_scales, checkpoint)
    searched = time.perf_counter()
    seeds, n_peaks = _get_tracks(cube, dt, v, groups, group_scales, box, best, winning, threshold,
                                 max_candidates, min_sep_px, cap)
    return dict(candidates=seeds, backend=backend, fallback=fallback, t_ref=ref,
                roi=list(box), n_velocities=len(v), n_possible=len(possible),
                n_groups=len(groups), trials=count, peaks=n_peaks,
                threshold=float(threshold), cap=float(cap), min_sep_px=float(min_sep_px),
                point_map_scales=scales, prepare_s=prepared-start, search_s=searched-prepared,
                elapsed_s=time.perf_counter()-start)
