"""PSF-matched leave-one-out image subtraction for Transient Finder.

Project each exposure onto a common sky grid. For science image i and
reference member j, form (I_i * P_j - I_j * P_i) / <P_i,P_j>, where * is
convolution and each empirical stellar kernel P sums to one. A point source
then has unit peak response in flux units. Combine only valid pairs, keeping
the shared science noise separate from the independent reference variances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.wcs import NoConvergence
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter, uniform_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from photometry_app.core.transient_psf import KernelMap, PSFField, fit_field


_MIN_STARS = 8
_TILE = 640
_MAX_REFERENCE = 5


@dataclass(frozen=True, slots=True)
class DifferencePeak:
    source_path: Path
    references: tuple[Path, ...]
    anchor: Path
    flux: float
    error: float
    ra_deg: float
    dec_deg: float
    radius_arcsec: float
    stamps: np.ndarray = field(repr=False, compare=False)
    pre_event: bool = False
    spatial_psf: bool = False
    joint_fit: bool = False
    joint_snr: float = 0.
    joint_science: tuple[Path, ...] = ()
    covariance_fit: bool = False
    field_calibration: bool = False

    @property
    def snr(self) -> float:
        return self.flux / self.error


@dataclass(slots=True)
class SubtractionResult:
    peaks: list[DifferencePeak]
    support: np.ndarray
    coverage: np.ndarray
    frames: int
    anchor: Path
    registrations: dict[int, _Registration]
    reference_frames: int = 0


@dataclass(slots=True)
class _Registration:
    index: int
    psf: np.ndarray
    width: float
    offset: np.ndarray
    scale: float
    noise: float
    gain: float | None
    shape: tuple[int, int]
    field: PSFField | None = None


@dataclass(slots=True)
class _Tile:
    image: np.ndarray
    valid: np.ndarray
    frame: _Registration
    halo: np.ndarray
    model: KernelMap | None = None
    energy: np.ndarray | None = None


def _stellar_profile(data, stars, jacobian, width, half, profile, *, projected=None, shape=None, minimum=_MIN_STARS):
    """Median stack of locally sky-subtracted star stamps on the output grid.

    Estimate centering and scale from the high-signal core. The median limits
    contamination by companions. Taper noisy wings and enforce point symmetry
    so the effective response of each pair is its PSF inner product.
    """
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    r = np.hypot(xx, yy)
    dx, dy = (jacobian @ np.array([xx.ravel(), yy.ravel()])).reshape(2, *xx.shape)
    # Cubic interpolation on individual native stamps avoids both inter-star
    # mixing and the subpixel broadening of bilinear interpolation.
    pad = int(np.ceil(max(abs(dx).max(), abs(dy).max()))) + 3
    stamps = []
    indices = []
    for index, (cx, cy) in enumerate(stars[:100 if projected is None else 180]):
        ix, iy = round(cx), round(cy)
        if min(ix, iy, data.shape[1]-ix-1, data.shape[0]-iy-1) < pad:
            continue
        raw = data[iy-pad:iy+pad+1, ix-pad:ix+pad+1]
        if np.isfinite(raw).all() and raw.max() < profile.saturation:
            indices.append(index)
            stamps.append(map_coordinates(raw, [pad+cy-iy+dy, pad+cx-ix+dx], order=3))
    if len(stamps) < minimum:
        return None
    stamps = np.asarray(stamps)
    stamps -= np.median(stamps[:, r >= 1.85*width], axis=1)[:, None, None]
    core = stamps[:, half, half]
    good = (core > 8*profile.noise) & (stamps[:, r < width].max(axis=1) < core*1.18)
    if good.sum() < minimum:
        return None
    stack = stamps[good]/core[good, None, None]
    center = np.median(stack, axis=0)
    residual = np.median(abs(stack[:, r <= width]-center[r <= width]), axis=1)
    keep = residual <= max(.045, 2*np.median(residual))
    if keep.sum() >= minimum:
        center = np.median(stack[keep], axis=0)
    psf = np.maximum(0., .5*(center + center[::-1, ::-1]))
    psf *= np.clip((2.25*width - r)/(.7*width), 0, 1)
    if not .5*width**2 < psf.sum() < 3.5*width**2:
        return None
    model = None
    if projected is not None:
        model = fit_field(stack, projected[indices][good], shape, width, r)
    return (psf / psf.sum()).astype("f4"), model


def _pixel_transform(anchor, wcs, x, y):
    coords = anchor.pixel_to_world(x, y)
    try:
        return np.asarray(wcs.world_to_pixel(coords))
    except NoConvergence:
        return np.full((2, *np.shape(x)), np.nan)


def _calibration_stars(data, xy, profile):
    """Measure local, background-subtracted peak heights at subpixel centers."""
    half = math.ceil(2.5*profile.fwhm)
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    ring = xx**2 + yy**2 >= (.8*half)**2
    x, y = xy.T
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    valid = (ix >= half) & (iy >= half) & (ix < data.shape[1]-half) & (iy < data.shape[0]-half)
    values = np.full(len(x), np.nan)
    if not valid.any():
        return values
    native = data[iy[valid, None, None]+yy, ix[valid, None, None]+xx]
    sky = np.median(native[:, ring], axis=1)
    core = native[:, half-2:half+3, half-2:half+3]
    heights = []
    for patch, dx, dy in zip(core, (x-ix)[valid], (y-iy)[valid], strict=True):
        heights.append(map_coordinates(patch, [[2+dy], [2+dx]], order=3)[0])
    values[valid] = np.where(core.max(axis=(1, 2)) < profile.saturation, heights-sky, np.nan)
    return values


def _registrations(contexts, detections, load, check, spatial=False, n_ref=0):
    by_path = {c.frame_result.source_path: [] for c in contexts}
    for d in detections:
        if d.snr >= 15:
            by_path[d.source_path].append((d.x, d.y))
    points = [np.asarray(by_path[c.frame_result.source_path][:500]) for c in contexts]
    anchors = sorted(range(n_ref or len(contexts)), key=lambda i: -len(points[i]))
    scales = np.array([c.wcs.proj_plane_pixel_scales()[0].value for c in contexts])
    # Many peaks on a resolved galaxy can be knots, not useful PSF stars.
    # In stack mode try another earlier image before abandoning the band.
    for anchor in (anchors if n_ref else anchors[:1]):
        check()
        ref = contexts[anchor]
        if len(points[anchor]) < _MIN_STARS:
            return {}, anchor
        widths = np.array([c.profile.fwhm for c in contexts])*scales/scales[anchor]
        half = math.ceil(2.5*min(12., max(widths)))
        if not 1.25 <= widths[anchor] <= 12:
            continue
        data = load(ref)
        anchor_profile = _stellar_profile(
            data, points[anchor], np.eye(2), widths[anchor], half, ref.profile,
            projected=points[anchor] if spatial and len(points[anchor]) >= 24 else None,
            shape=data.shape, minimum=5 if n_ref else _MIN_STARS,
        )
        if anchor_profile is not None:
            break
    else:
        return {}, anchors[0]
    regs = {}
    for i in [anchor] + [k for k in range(len(contexts)) if k != anchor]:
        check()
        c = contexts[i]
        if len(points[i]) < _MIN_STARS or not 1.25 <= widths[i] <= 12:
            continue
        if i != anchor:
            data = load(c)
        h, w = data.shape
        jacobian = np.eye(2)
        offset = np.zeros(2)
        if i != anchor:
            if anchor not in regs:
                break
            ah, aw = regs[anchor].shape
            xy = _pixel_transform(ref.wcs, c.wcs, aw/2 + np.array([0, 1, 0]),
                                  ah/2 + np.array([0, 0, 1]))
            jacobian = xy[:, 1:]-xy[:, :1]
            if not np.isfinite(jacobian).all() or not .5 <= abs(np.linalg.det(jacobian)) <= 2:
                continue
        projected = None
        shape = (h, w) if i == anchor else regs[anchor].shape
        if spatial and len(points[i]) >= 24:
            projected = points[i] if i == anchor else _pixel_transform(c.wcs, ref.wcs, *points[i].T).T
        result = anchor_profile if i == anchor else _stellar_profile(
            data, points[i], jacobian, widths[i], half, c.profile, projected=projected,
            shape=shape, minimum=5 if n_ref else _MIN_STARS,
        )
        if result is None:
            continue
        psf, field = result
        heights = _calibration_stars(data, points[i], c.profile)
        centers = field.height(projected) if field is not None else psf[half, half]
        fluxes = heights/centers
        if i == anchor:
            base_flux = fluxes
            scale = 1.
        else:
            predicted = _pixel_transform(ref.wcs, c.wcs, *points[anchor].T).T
            if not np.isfinite(predicted).all():
                continue
            dist, idx = cKDTree(points[i]).query(predicted)
            delta = points[i][idx] - predicted
            possible = np.flatnonzero(dist < max(2., .8*c.profile.fwhm))
            if len(possible) < _MIN_STARS:
                continue
            _, nearest = np.unique(idx[possible], return_index=True)
            matched = possible[nearest]
            offset = np.median(delta[matched], axis=0)
            matched = matched[np.linalg.norm(delta[matched]-offset, axis=1) < .65]
            if len(matched) < _MIN_STARS:
                continue
            offset = np.median(delta[matched], axis=0)
            values = heights[idx[matched]]
            good = ((values > 5*c.profile.noise) & (base_flux[matched] > 0)
                    & np.isfinite(fluxes[idx[matched]]) & (fluxes[idx[matched]] > 0))
            ratios = fluxes[idx[matched[good]]]/base_flux[matched[good]]
            if len(ratios) < _MIN_STARS:
                continue
            scale = np.median(ratios)
            spread = np.median(abs(ratios/scale-1))
            if not np.isfinite(scale) or scale <= 0 or spread > .22:
                continue
            scale = float(np.median(ratios[abs(ratios/scale-1) <= max(.05, 3*spread)]))
        detector_gain = c.profile.gain or (c.profile.cell_gain if n_ref else None)
        gain = detector_gain*scale if detector_gain else None
        # Pixel differences reduce the effect of unmodelled sky gradients.
        # Estimate correlated noise on the actual matched difference later.
        sample = data[::max(1, h//350), ::max(1, w//500)]
        steps = np.diff(sample, axis=1)
        steps = steps[np.isfinite(steps)]
        if not len(steps):
            continue
        white_noise = float(np.median(abs(steps))) / .95387
        sigma = np.clip(white_noise, .5*c.profile.noise, c.profile.noise)
        regs[i] = _Registration(i, psf, widths[i], offset, scale,
                                float(sigma)/scale, gain, (h, w), field)
    return regs, anchor


def _warp(context, frame, anchor, bounds, load, check_impulses=False):
    """Warp only the native region needed for one tile, retaining defect masks."""
    y0, y1, x0, x1 = bounds
    h, w = frame.shape
    if context is anchor:
        y, x = np.mgrid[y0:y1, x0:x1].astype("f4")
    else:
        gx = np.linspace(x0, x1-1, max(4, math.ceil((x1-x0)/24)+1))
        gy = np.linspace(y0, y1-1, max(4, math.ceil((y1-y0)/24)+1))
        nodes = _pixel_transform(anchor.wcs, context.wcs, *np.meshgrid(gx, gy))
        if not np.isfinite(nodes).all():
            return None
        x, y = [RectBivariateSpline(gy, gx, z)(np.arange(y0, y1), np.arange(x0, x1)).astype("f4")+d
                for z, d in zip(nodes, frame.offset.astype("f4"), strict=True)]
    left, right = max(0, int(x.min())-8), min(w, math.ceil(x.max())+9)
    top, bottom = max(0, int(y.min())-8), min(h, math.ceil(y.max())+9)
    if right-left < 16 or bottom-top < 16:
        return None
    native = load(context)[top:bottom, left:right]
    p = context.profile
    good = np.isfinite(native) & (native < p.saturation)
    if p.sky > 8*p.noise:
        good &= native != 0
    image = np.where(good, native-p.sky, 0.).astype("f4")
    neighbours = maximum_filter(image, footprint=np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], bool))
    good &= image < 5*np.maximum(0, neighbours) + 10*p.noise
    if check_impulses and p.fwhm >= 2.7:
        # Resampling can split one hot pixel between two or four neighbours.
        # A well sampled PSF also distributes light beyond those neighbours.
        good &= image < .27*9*uniform_filter(np.maximum(image, 0.), 3)+12*p.noise
    image[~good] = 0
    image -= uniform_filter(np.clip(image, -3*p.noise, 3*p.noise),
                            size=2*math.ceil(5*p.fwhm)+1)
    valid = (x >= context.margin) & (x < w-context.margin) & (y >= context.margin) & (y < h-context.margin)
    coords = [y-top, x-left]
    valid &= map_coordinates(good, coords, order=0, cval=False)
    # Keep mask boundaries out of kernel footprints. Isolated impulses have
    # been removed on native pixels, before resampling can spread them.
    if not valid.any():
        return None
    warped = map_coordinates(image, coords, order=3) if context is not anchor else image[y0-top:y1-top, x0-left:x1-left]
    # Kernel mismatch in a very bright core can leave a ring far outside
    # the saturated pixels. Estimate the nearby compact flux, excluding
    # extended backgrounds, and carry a fractional error into the wings.
    contrast = image - uniform_filter(image, size=2*math.ceil(1.5*p.fwhm)+1)
    bright = np.maximum(contrast - 55*p.noise, 0.)
    bright[native >= p.saturation] = p.saturation-p.sky
    halo = maximum_filter(bright, size=2*math.ceil(2*p.fwhm)+1)
    halo = np.maximum(halo, .35*maximum_filter(halo, size=2*math.ceil(p.fwhm)+1))
    halo = map_coordinates(halo, coords, order=0) / (frame.scale * float(frame.psf.max()))
    model = frame.field.on_tile(x0, y0, warped.shape) if frame.field is not None else None
    energy = model.inner(model, None) if model else None
    return _Tile(warped / frame.scale, valid, frame, halo, model, energy)


def _matched(tile, kernel):
    """Local stellar convolution and noise in native anchor units."""
    f = tile.frame
    psf = kernel.frame.psf
    if kernel.model is None:
        image = fftconvolve(tile.image, psf, mode="same")
        variance = np.full(image.shape, f.noise**2*np.sum(psf**2), dtype="f4")
        if f.gain:
            variance += np.maximum(fftconvolve(tile.image, psf**2, mode="same"), 0)/f.gain
    else:
        image = kernel.model.convolve(tile.image)
        variance = f.noise**2*kernel.energy
        if f.gain:
            # Approximate the local shot-noise distribution with the global
            # squared profile but propagate the exact local kernel energy.
            shot = np.maximum(fftconvolve(tile.image, psf**2, mode="same"), 0)
            variance += shot * kernel.energy / (f.gain * np.sum(psf**2))
    return image, variance


def _pair(science, reference):
    """Matched difference and per-side variance, all on the anchor flux scale."""
    a, var_a = _matched(science, reference)
    b, var_b = _matched(reference, science)
    if science.model is not None:
        response = science.model.inner(reference.model, reference.frame.psf)
    elif reference.model is not None:
        response = reference.model.inner(None, science.frame.psf)
    else:
        response = float(np.sum(science.frame.psf*reference.frame.psf))
    return a, b, response, var_a, var_b


def _difference(science, references, *, check=None, deep=False):
    """Coadd the matched references with masked inverse sky variance weights.

    Match each input before stacking. This keeps the effective PSF of the
    science side identical to the weighted reference PSF even where masks
    exclude some members. The bitmask records the exact contributors.
    """
    shape = science.image.shape
    numerator, weight, noise, ref_var, signal = np.zeros((5, *shape), dtype="f4")
    members = np.zeros(shape, dtype=np.uint32 if len(references) > 8 else np.uint8)
    halo = science.halo.copy()
    for index, ref in enumerate(references):
        if check:
            check()
        # Each image is convolved with the other image's PSF. Use the
        # broader footprint on both sides, including the interpolation core.
        margin = math.ceil(1.65*max(science.frame.width, ref.frame.width))
        both = minimum_filter(science.valid & ref.valid, size=2*margin+1)
        if not both.any():
            continue
        np.maximum(halo, ref.halo, out=halo, where=both)
        a, b, response, var_a, var_b = _pair(science, ref)
        # Same noise realization in every term containing the science image.
        # Sum its standard deviations linearly as a conservative upper bound.
        w = both.astype("f4") / (ref.frame.noise*ref.frame.width)**2
        weight += w
        members[both] |= 1 << index
        w /= response
        numerator += w * (a-b)
        signal += w * b
        noise += w * np.sqrt(var_a)
        ref_var += w**2 * var_b
    if deep:
        # A power of two means there is only one usable reference here.
        single = (members & (members - 1)) == 0
        members[single] = 0
        numerator[single] = signal[single] = 0
    valid = members > 0
    weight[~valid] = 1
    diff = numerator/weight
    # Allow for residual registration and PSF errors on bright structure.
    variance = (noise**2 + ref_var)/weight**2
    variance[~valid] = np.inf
    err = np.sqrt(variance)
    width = science.frame.width
    # Remove a differential sky pedestal, clipping the input so a variable
    # source does not bias its own local sky estimate appreciably.
    diff -= uniform_filter(np.clip(diff, -3*err, 3*err), size=2*math.ceil(3.5*width)+1)
    z = diff/err
    # Retain the model floor when the observed sky happens to be quieter.
    sample = z[valid][::max(1, int(valid.sum())//30000)]
    if len(sample) >= 128:
        scatter = 1.4826*np.median(abs(sample-np.median(sample)))
        err *= max(.9, float(scatter))
    # In calibrated rate images without electron gain, photon variance
    # cannot be derived from a sky RMS. Use a more conservative allowance.
    fraction = .032 if science.frame.gain is None else .007
    wing = .047
    if deep:
        # A diffuse host pedestal cancels under PSF matching. The change in
        # a smooth surface due to a PSF error is much smaller than in an
        # unresolved core of the same peak brightness.
        template = signal/weight
        smooth = uniform_filter(template, size=2*math.ceil(1.6*width)+1)
        structure = np.clip(1.6*(template-smooth)/np.maximum(template, err), .3, 1.)
        fraction = fraction * structure
        wing = .032*structure
    err = np.sqrt(err**2 + (fraction*signal/weight)**2 + (wing*halo)**2)
    return diff, err, members, signal/weight


def _stamps(diff, reference, members, x, y, width):
    """Return matched science, reference and signed residual in a shared grid."""
    half = max(8, min(17, round(4*width)))
    cut = np.s_[max(0, y-half):y+half+1, max(0, x-half):x+half+1]
    ref, residual = reference[cut], diff[cut]
    stamps = np.full((3, 2*half+1, 2*half+1), np.nan, dtype="f4")
    y0, x0 = max(0, half-y), max(0, half-x)
    data = np.stack((ref+residual, ref, residual))
    data[:, members[cut] == 0] = np.nan
    stamps[:, y0:y0+ref.shape[0], x0:x0+ref.shape[1]] = data
    return stamps


def _peaks(diff, err, threshold, width):
    """Find both signs, reject dipoles and refine the residual centroid."""
    z = diff/err
    size = 2*max(1, round(.65*width))+1
    y, x = np.nonzero((abs(z) >= threshold) & (abs(z) == maximum_filter(abs(z), size=size)))
    pad = math.ceil(2.25*width)
    keep = (x >= pad) & (x < z.shape[1]-pad) & (y >= pad) & (y < z.shape[0]-pad)
    x, y = x[keep], y[keep]
    if not len(x):
        return
    yy, xx = np.mgrid[-pad:pad+1, -pad:pad+1]
    r2 = xx**2 + yy**2
    core = r2 <= (.85*width)**2
    ring = (r2 >= (1.25*width)**2) & (r2 <= (2.*width)**2)
    for start in range(0, len(x), 256):
        ix, iy = x[start:start+256], y[start:start+256]
        stamps = z[iy[:, None, None]+yy, ix[:, None, None]+xx]
        stamps *= np.sign(z[iy, ix])[:, None, None]
        height = stamps[:, pad, pad]
        # A significant adjacent lobe of opposite sign suggests motion,
        # misregistration or a bad PSF. Long, thin residuals fail the core test.
        keep = (stamps.min(axis=(1, 2)) > -np.maximum(4., .42*height))
        amplitudes = diff[iy[:, None, None]+yy, ix[:, None, None]+xx]
        keep &= np.max(abs(amplitudes), axis=(1, 2)) < 1.7*abs(diff[iy, ix])
        # A trail can look compact across its width but remains bright along
        # the same axis on opposite sides of the peak. A star fades in both.
        opposite = .5*(stamps + stamps[:, ::-1, ::-1])
        keep &= opposite[:, ring].max(axis=1) < np.maximum(.60*height, 3.6)
        keep &= np.median(abs(stamps[:, ring]), axis=1) < .23*height
        keep &= stamps[:, core].mean(axis=1) > .33*height
        weights = np.maximum(stamps[:, core], 0)**2
        norm = weights.sum(axis=1)
        dx = (weights * xx[core]).sum(axis=1)/norm
        dy = (weights * yy[core]).sum(axis=1)/norm
        for k in np.flatnonzero(keep):
            yield ix[k], iy[k], dx[k], dy[k]


def subtract(contexts, detections, positions, *, load, check, progress, threshold, limit,
             spatial=True, check_impulses=False):
    """Detect new peaks and test the known sky groups for residual support."""
    n_ref = sum(c.frame_result.is_reference for c in contexts)
    regs, anchor = _registrations(contexts, detections, load, check, spatial, n_ref)
    if len(regs) < 2:
        return None
    base = contexts[anchor]
    h, w = regs[anchor].shape
    scale = float(base.wcs.proj_plane_pixel_scales()[0].value * 3600)
    cx, cy = base.wcs.world_to_pixel(positions)
    support = np.zeros(len(cx))
    coverage = np.zeros((len(contexts), len(cx)), dtype=bool)
    peaks = []
    ordered = sorted(regs, key=lambda i: regs[i].width*regs[i].noise)
    sources = [i for i in ordered if i >= n_ref]
    templates = [i for i in ordered if i < n_ref] if n_ref else ordered
    if not sources or len(templates) < 2:
        return None
    pad = math.ceil(5*max(r.width for r in regs.values()))
    trials = len(sources) if n_ref else len(regs)-1
    floor = max(threshold, math.sqrt(5.1**2 + 2*math.log(max(1, trials))))
    used = set()
    size = min(_TILE, 320) if n_ref > 10 else _TILE
    for y in range(0, h, size):
        for x in range(0, w, size):
            bounds = max(0, y-pad), min(y+size+pad, h), max(0, x-pad), min(x+size+pad, w)
            y0, _, x0, _ = bounds
            inside = np.flatnonzero((cx >= x) & (cx < x+size) & (cy >= y) & (cy < y+size))
            cache = {}
            for i in templates:
                check()
                progress(f"[Subtract] {contexts[i].frame_result.source_path.name}")
                tile = _warp(contexts[i], regs[i], base, bounds, load, check_impulses)
                if tile is not None:
                    cache[i] = tile
                if not n_ref and len(cache) > _MAX_REFERENCE:
                    break
            if len(cache) < 2:
                continue
            for i in sources:
                check()
                tile = cache.get(i)
                if tile is None:
                    tile = _warp(contexts[i], regs[i], base, bounds, load, check_impulses)
                if tile is None:
                    continue
                refs = list(cache.values()) if n_ref else [v for k, v in cache.items() if k != i][:_MAX_REFERENCE]
                if n_ref:
                    progress(f"[Subtract] {contexts[i].frame_result.source_path.name} against "
                             f"{len(refs)} earlier frames")
                diff, error, members, reference = _difference(tile, refs, check=check, deep=bool(n_ref))
                if not members.any():
                    continue
                used.add(i)
                if n_ref:
                    bits = int(np.bitwise_or.reduce(members.ravel()))
                    used.update(ref.frame.index for bit, ref in enumerate(refs) if bits & (1 << bit))
                width = regs[i].width
                near = maximum_filter(abs(diff/error), size=2*max(1, round(.4*width))+1)
                yi = np.clip(np.rint(cy[inside]-y0).astype(int), 0, near.shape[0]-1)
                xi = np.clip(np.rint(cx[inside]-x0).astype(int), 0, near.shape[1]-1)
                support[inside] = np.maximum(support[inside], near[yi, xi])
                coverage[i, inside] = members[yi, xi] > 0
                matches = []
                for ix, iy, dx, dy in _peaks(diff, error, floor, width):
                    if int(members[iy, ix]).bit_count() < 2 and len(refs) >= 2:
                        continue
                    # Be conservative with residuals on images without
                    # electron statistics or near a bright stellar core.
                    required = max(floor, 6.8 if regs[i].gain is None else 0.,
                                   6. if tile.halo[iy, ix] > 0 else 0.)
                    if abs(diff[iy, ix]) < required*error[iy, ix]:
                        continue
                    if x <= ix+x0 < x+size and y <= iy+y0 < y+size:
                        matches.append((ix+x0+dx, iy+y0+dy, ix, iy))
                if not matches:
                    continue
                xs, ys, _, _ = zip(*matches)
                sky = base.wcs.pixel_to_world(np.array(xs), np.array(ys)).icrs
                for (_, _, ix, iy), ra, dec in zip(matches, sky.ra.deg, sky.dec.deg, strict=True):
                    if np.isfinite(ra) and np.isfinite(dec):
                        files = tuple(contexts[ref.frame.index].frame_result.source_path
                                      for bit, ref in enumerate(refs) if members[iy, ix] & (1 << bit))
                        peak = DifferencePeak(
                            contexts[i].frame_result.source_path, files, base.frame_result.source_path,
                            float(diff[iy, ix]), float(error[iy, ix]), float(ra), float(dec),
                            max(1.5, .75*width)*scale, _stamps(diff, reference, members, ix, iy, width),
                            bool(n_ref), tile.model is not None or any(
                                ref.model is not None and (members[iy, ix] & (1 << bit))
                                for bit, ref in enumerate(refs)),
                        )
                        peaks.append(peak)
                if len(peaks) > 2*limit:
                    peaks = sorted(peaks, key=lambda p: -abs(p.snr))[:limit]
    if len(used) < 2:
        return None
    # A flare creates a negative counterpart in other epochs' references.
    # Prefer the strongest absolute excursion within a resolution element.
    # Weak negative peaks require a native counterpart. In an ambiguous
    # two-image pair keep the positive excursion eligible first.
    peaks.sort(key=lambda p: (-8. < p.snr < 0., -abs(p.snr), p.snr < 0))
    distinct = []
    if peaks:
        sky = SkyCoord([p.ra_deg for p in peaks], [p.dec_deg for p in peaks], unit="deg")
        xyz = sky.cartesian.xyz.value.T
        tree = cKDTree(xyz)
        used_peaks = np.zeros(len(peaks), dtype=bool)
        for k, p in enumerate(peaks):
            if not used_peaks[k]:
                distinct.append(p)
                used_peaks[tree.query_ball_point(xyz[k], math.radians(p.radius_arcsec/3600))] = True
                if len(distinct) >= limit:
                    break
    return SubtractionResult(distinct, support, coverage, len(used), base.frame_result.source_path, regs,
                             sum(i < n_ref for i in used))
