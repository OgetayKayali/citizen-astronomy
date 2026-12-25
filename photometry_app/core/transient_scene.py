"""Local scene photometry for bright resolved hosts with a pre-event baseline.

Each reference constrains the same arbitrary pixelized galaxy. In Fourier
space a PSF convolution is diagonal. Eliminate the unknown galaxy separately
at each frequency, then fit a point source together with local calibration,
registration, PSF and sky terms. No catalogue or host coordinate is required.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from astropy.coordinates import SkyCoord
from astropy.wcs import NoConvergence
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, uniform_filter
from scipy.spatial import cKDTree

from photometry_app.core.transient_covariance import (
    noise_spectrum, proper_stack, reference_correlation, sky_correlation, temporal_stack,
)
from photometry_app.core.transient_field import fit_profiles, measure_stars, solve_scales
from photometry_app.core.transient_subtraction import DifferencePeak


@dataclass(slots=True)
class _Stamp:
    index: int
    image: np.ndarray
    kernel: np.ndarray
    sigma: float
    scale: float = 1.
    calibration: float | None = None
    sky_sigma: float = 0.
    gain: float | None = None
    power: np.ndarray | None = None
    width_error: float | None = None
    width_precision: float | None = None
    scale_error: float | None = None
    native_area: float = 1.


@dataclass(slots=True)
class _Fit:
    stamp: _Stamp
    flux: np.ndarray
    error: np.ndarray
    science: np.ndarray
    residual: np.ndarray
    ref_fraction: float
    basis: np.ndarray
    projection: np.ndarray


def _centers(data, profile, margin):
    """Seed bright, extended peaks on an early visit, including diffuse cores."""
    w = profile.fwhm
    edge = max(margin, math.ceil(3*w))
    image = np.where(np.isfinite(data), data-profile.sky, 0.)
    smooth = gaussian_filter(image, .54*w)
    y, x = np.nonzero((smooth > 8*profile.noise) &
                      (smooth == maximum_filter(smooth, 2*math.ceil(1.6*w)+1)))
    good = ((x >= edge) & (y >= edge) & (x < image.shape[1]-edge) & (y < image.shape[0]-edge)
            & (data[y, x] < profile.saturation))
    x, y = x[good], y[good]
    order = np.argsort(-smooth[y, x])[:1024]
    x, y = x[order], y[order]
    if not len(x):
        return np.empty((0, 2))
    angle = np.arange(32)*math.pi/16
    ring = map_coordinates(smooth, [y[:, None]+2.1*w*np.sin(angle),
                                    x[:, None]+2.1*w*np.cos(angle)], order=1)
    # Reject isolated stars. A pedestal must extend around most of the core.
    base = np.median(ring, axis=1)
    good = (base > 2*profile.noise) & (base > .044*smooth[y, x])
    keep = []
    for i in np.flatnonzero(good):
        if all((x[i]-x[j])**2 + (y[i]-y[j])**2 > (3*w)**2 for j in keep):
            keep.append(i)
            if len(keep) == 64:
                break
    return np.column_stack((x[keep], y[keep]))


@dataclass(slots=True)
class _Stars:
    xy: np.ndarray
    flux: np.ndarray
    shape: np.ndarray
    slopes: np.ndarray | None

    def kernel(self, origin, dx, dy):
        a, b, c, beta = self.shape
        if self.slopes is not None:
            correction = np.clip(self.slopes @ [*origin, 1.], .87, 1.13)
            a, b, c = np.array([a, b, c])*correction
        return (1+a*dx**2 + b*dy**2 + 2*c*dx*dy)**-beta


def _empirical(data, p, points):
    """Original in-ROI stellar model, also used for fallback on sparse fields."""
    result = fit_profiles(data, p, points)
    if result is None:
        return None
    locations, flux, width, shapes, _ = result
    w = p.fwhm
    # Width and Moffat exponent covary. Take the median ellipticity and
    # enforce the measured median FWHM after computing the median exponent.
    profile = np.median(shapes, axis=0)
    profile[:3] *= 4*(2**(1/profile[3])-1)/(w*np.median(width))**2
    slopes = None
    if len(locations) >= 9:
        predictors = np.column_stack((locations, np.ones(len(locations))))
        slopes = np.linalg.lstsq(predictors, (np.median(width)/width)**2, rcond=None)[0]
    return _Stars(locations, flux, profile, slopes)


def _scales(scenes, n_ref, models, contexts):
    """Measure scale changes using only common stars, never the nuclear flux."""
    anchor = max(range(n_ref), key=lambda i: len(models[i].flux) if models[i] else 0)
    base = models[anchor]
    if base is None:
        return
    ref = contexts[anchor]
    sky = ref.wcs.pixel_to_world(*base.xy.T)
    for i, stars in enumerate(models):
        if stars is None:
            continue
        try:
            predicted = np.column_stack(contexts[i].wcs.world_to_pixel(sky))
        except NoConvergence:
            continue
        if not np.isfinite(predicted).all():
            continue
        dist, idx = cKDTree(stars.xy).query(predicted)
        match = dist < 1.5
        ratios = stars.flux[idx[match]]/base.flux[match]
        if len(ratios) < 4:
            continue
        center = np.median(ratios)
        spread = np.median(abs(ratios/center-1))
        if .3 < center < 3. and spread < .035:
            accepted = abs(ratios/center-1) < max(.012, 3*spread)
            weights = base.flux[match][accepted]
            center = np.average(ratios[accepted], weights=np.minimum(weights, 2*np.median(weights)))
            for scene in scenes:
                for stamp in scene:
                    if stamp.index == i:
                        stamp.calibration = center
    # Keep a common normalization within each scene.
    for scene in scenes:
        if any(s.calibration is None for s in scene):
            for s in scene:
                s.calibration = None


def _apply_field(scenes, n_ref, catalogs, contexts, notes, photometry=True):
    """Keep each independently calibrated visit, including partial overlaps."""
    if photometry:
        solve_scales(contexts, catalogs, n_ref)
    usable = [i for i, stars in enumerate(catalogs) if stars is not None]
    scaled = {i for i in usable if catalogs[i].scale is not None}
    for i in usable:
        frame = contexts[i].frame_result
        stars = catalogs[i]
        frame.field_star_count = len(stars.xy)
        frame.field_psf = stars.model
        frame.field_scale = stars.scale
        frame.field_scale_error = stars.scale_error
        frame.field_matches = stars.matches
    for scene in scenes:
        # Tie uncalibrated stamps to the same units using an early annulus.
        if sum(s.index in scaled and s.index < n_ref for s in scene) < 2:
            continue
        for stamp in scene:
            if stamp.index in scaled:
                stars = catalogs[stamp.index]
                # Values are interpolated onto the anchor grid. One output
                # pixel spans native_area input pixels. Integrated stellar
                # fluxes require this conversion to predict interpolated counts.
                stamp.calibration = stars.scale/stamp.native_area
                stamp.scale_error = stars.scale_error
    if notes is not None and not photometry:
        notes.append(f"Full-frame field stars supplied PSFs on {len(usable)}/{len(contexts)} "
                     "visits. Field brightness calibration is off.")
    elif notes is not None:
        notes.append(f"Full-frame field stars supplied PSFs on {len(usable)}/{len(contexts)} "
                     f"visits and independent brightness scales on {len(scaled)}/{len(contexts)}. "
                     "Scenes require two calibrated references to use these scales.")


def _project(base, context, centers):
    """Local affine projection including camera rotation and pixel scale."""
    offsets = np.array([[0., 0.], [1., 0.], [0., 1.]])
    grid = centers[:, None, :] + offsets
    if base is context:
        return grid + np.array([base.frame_result.registration_dx_px, base.frame_result.registration_dy_px])
    sky = base.wcs.pixel_to_world(*np.moveaxis(grid, -1, 0))
    xy = np.stack(context.wcs.world_to_pixel(sky), axis=-1)
    frame = context.frame_result
    return xy + np.array([frame.registration_dx_px, frame.registration_dy_px])


def _sample(data, context, index, projection, x, y, radius, width, stellar=None, lag=None):
    """Warp a small native cutout without interpolating across bad pixels."""
    if not np.isfinite(projection).all() or not 1.5 <= context.profile.fwhm <= 12.:
        return None
    origin = projection[0]
    jac = projection[1:]-origin
    ratio = math.sqrt(abs(np.linalg.det(jac)))
    if not .6 < ratio < 1.7:
        return None
    px = origin[0] + jac[0, 0]*x + jac[1, 0]*y
    py = origin[1] + jac[0, 1]*x + jac[1, 1]*y
    x0, x1 = math.floor(px.min())-2, math.ceil(px.max())+3
    y0, y1 = math.floor(py.min())-2, math.ceil(py.max())+3
    if x0 < 0 or y0 < 0 or x1 > data.shape[1] or y1 > data.shape[0]:
        return None
    p = context.profile
    cut = data[y0:y1, x0:x1].astype(float)
    if not np.isfinite(cut).all() or np.any(cut >= p.saturation):
        return None
    if p.sky > 8*p.noise and np.any(cut == 0):
        return None
    signal = cut-p.sky
    if p.fwhm >= 2.7 and np.any(signal > .27*9*uniform_filter(np.maximum(signal, 0.), 3)+12*p.noise):
        return None
    image = map_coordinates(signal, [py-y0, px-x0], order=3)
    fwhm = p.fwhm/ratio
    if not .52*width < fwhm < 1.9*width:
        return None
    # A scene can lack even a single clean stellar stamp. Use the measured
    # width as a prior and fit its local blur and ellipticity below.
    beta = 3.5
    alpha = .5*fwhm / np.sqrt(2**(1/beta)-1)
    kernel = (1+(radius/alpha)**2)**-beta
    if stellar is not None:
        kernel = stellar.kernel(origin, px-origin[0], py-origin[1])
    kernel /= kernel.sum()
    gain = p.gain or p.cell_gain or p.warp_gain
    variance = p.noise**2
    if gain:
        variance += max(0., np.median(image[radius <= .75*width]))/gain
    power = noise_spectrum(lag, image.shape, jac)
    # The covariance replaces the scalar sky correlation allowance. For
    # linear single-visit warps the nominal gain refers to native counts.
    # Interpolation conserves DC power but reduces pixel-to-pixel variance.
    if power is not None and gain and (p.warp_gain or p.cell_gain):
        gain *= max(1., power[0, 0])
        variance = p.noise**2 + max(0., np.median(image[radius <= .75*width]))/gain
    corr = min(1.18, p.noise_factor) if power is None else 1.
    return _Stamp(index, image, kernel, math.sqrt(variance)*corr, power=power,
                  sky_sigma=p.noise*corr, gain=gain/corr**2 if gain else None, native_area=ratio**2)


def _fourier(stamps, r, width):
    """Normal equations for the common galaxy, with a tapered outer boundary."""
    # Avoid a jump in the periodic extension. Keep the search area untouched.
    taper = np.clip((r.shape[0]//2-r)/width, 0, 1)
    outer = (r >= 3*width) & (r <= 4*width)
    images = np.array([(s.image - np.median(s.image[outer]))*taper for s in stamps])
    kernels = np.array([s.kernel for s in stamps])
    transfer = np.fft.rfft2(np.fft.ifftshift(kernels, axes=(-2, -1)))
    power = abs(transfer)**2
    var = np.array([s.sigma**2 for s in stamps])[:, None, None]
    if any(s.power is not None for s in stamps):
        var = var * np.stack([s.power if s.power is not None else np.ones_like(power[0]) for s in stamps])
    data = np.fft.rfft2(images)
    return data, transfer, power/var, data*transfer.conj()/var, var


def _fit(stamp, data, psf, precision, rhs, x, y, r, width, offsets, variance):
    """Profile the static galaxy, then solve a small penalized least squares fit.

    At each frequency k, the common galaxy G has reference-only normal
    equations A G = B. The Schur complement in the science image has residual
    D - P B/A and variance v + |P|²/A. Whiten both data and the source model
    by that variance. The zero and unsupported modes carry no information.
    """
    power = abs(psf)**2
    den = precision*variance + power
    valid = (precision > 1e-6*precision[0, 0]) & (power > 1e-6)
    valid[0, 0] = False
    galaxy = np.divide(rhs, precision, out=np.zeros_like(rhs), where=valid)
    whiten = np.sqrt(np.divide(precision, den, out=np.zeros_like(den), where=valid))
    model = psf*galaxy
    shape = r.shape

    def real(spectrum):
        return np.fft.irfft2(spectrum, s=shape, axes=(-2, -1))

    observed = real((data-model)*whiten)
    # Linearized relative throughput, shift and second PSF moments. Use a
    # low-pass galaxy estimate for derivatives so noise cannot set the blur.
    kx = 2*np.pi*np.fft.rfftfreq(shape[1])[None, :]
    ky = 2*np.pi*np.fft.fftfreq(shape[0])[:, None]
    # The noise-weighted common scene is orthogonal to the whitened
    # difference. Its derivatives stabilize small shift and blur corrections.
    # The reference prediction above only uses pre-event photons.
    common = (model*variance*precision + data*power)/np.maximum(den, 1e-20)
    smooth = common*whiten*np.exp(-.5*(.125*width)**2*(kx*kx+ky*ky))
    dx, dy, dxx, dyy, dxy = real(np.stack((
        1j*kx*smooth, 1j*ky*smooth, -kx*kx*smooth, -ky*ky*smooth, -kx*ky*smooth)))
    blur = (.003 if stamp.calibration else .018)*width**2
    scale_error = .002 if stamp.calibration else .025
    if stamp.width_error is not None:
        # For a Gaussian, half the change in variance is approximately
        # FWHM^2 * fractional_width_error / (8 log 2).
        blur = np.clip(.18*stamp.width_error, .002, .018)*width**2
    radial = blur
    if stamp.width_precision is not None:
        # A radial width adjustment is nearly degenerate with a point
        # source at the center of a compact bulge. Constrain this mode
        # by the precision of the estimated mean width. Allow ellipticity
        # to vary by the full star-to-star scatter.
        radial = np.clip(.18*stamp.width_precision, .0006, .018)*width**2
    if stamp.scale_error is not None:
        scale_error = stamp.scale_error
    basis = np.stack((np.ones_like(r)*3, x/width, y/width, scale_error*real(model*whiten),
                      .12*dx, .12*dy, radial*(dxx+dyy), blur*(dxx-dyy), 2*blur*dxy))
    used = r < 3.45*width
    # Approximate the local change in photon variance after whitening.
    # Keep a floor for the reference covariance and resampling correlations.
    weights = np.ones_like(r, dtype=float)
    if stamp.gain:
        signal = gaussian_filter(stamp.image, .32*width)
        local = (stamp.sky_sigma/stamp.scale)**2 + np.maximum(signal, 0)/(stamp.gain*stamp.scale)
        weights = np.clip(stamp.sigma/np.sqrt(local), .5, 2.5)
    if stamp.power is not None and not stamp.calibration:
        # A header PSF has uncertain wings. A smoothed fourth derivative
        # allows residual radial kurtosis after fitting second moments.
        fourth = real((kx*kx+ky*ky)**2*smooth*np.exp(-.5*(.22*width)**2*(kx*kx+ky*ky)))
        basis = np.concatenate((basis, (.0008*width**4*fourth)[None]))
    design = basis[:, used]*weights[used]
    target = observed[used]*weights[used]
    # Fit sky and calibration simultaneously with each trial point source.
    # The unit diagonal corresponds to Gaussian priors in the scaled basis.
    inverse = np.linalg.inv(design @ design.T + np.eye(len(design)))
    base = inverse @ (design @ target)
    residual = observed - np.einsum("i,ijk->jk", base, basis)
    template = np.fft.fftshift(real(psf*whiten))
    # Extract only the trial PSFs that overlap the central search aperture.
    cy, cx = np.nonzero(used)
    trial = template[(cy[None, :]-offsets[:, 1, None]) % shape[0],
                     (cx[None, :]-offsets[:, 0, None]) % shape[1]]
    trial *= weights[used]
    cross = trial @ design.T
    info = (trial*trial).sum(axis=1) - ((cross @ inverse)*cross).sum(axis=1)
    norms = np.sqrt(np.maximum(info, 1e-18))
    error = 1/norms
    flux = (trial @ (weights[used]*residual[used]))/norms**2
    # Account for excess noise measured off the core, away from the taper.
    background = (weights*residual)[(r > 1.6*width) & (r < 3*width)]
    scatter = 1.4826*np.median(abs(background-np.median(background)))
    error *= max(1., scatter)
    # The following fraction estimates the shared reference variance in
    # several science measurements at one sky position.
    weights = power*whiten**2
    if not weights.sum() > 0:
        return None
    shared = np.sum(weights * (1-variance*whiten**2))/weights.sum()
    units = stamp.sigma*stamp.scale
    return _Fit(stamp, flux*stamp.scale, error*stamp.scale, real(data*whiten)*units,
                residual*units, float(np.clip(shared, 0., 1.)), basis*stamp.sigma, cross @ inverse)


def _stack_fit(later, a, b, precision, rhs, x, y, r, width, offsets):
    """Combine science normal equations before subtracting the shared host."""
    weights = np.array([1/f.stamp.sigma**2 for f in later])
    sigma = 1/np.sqrt(weights.sum())
    data, psf = proper_stack(a.sum(axis=0), b.sum(axis=0), sigma)
    image = np.average([f.stamp.image for f in later], weights=weights, axis=0)
    # A proper stack has white noise at the representative core level.
    # Propagate the local sky and gain terms for the radial weight correction.
    sky = np.array([f.stamp.sky_sigma/f.stamp.scale for f in later])
    weights /= weights.sum()
    gain = None
    if all(f.stamp.gain for f in later):
        gain = 1/sum(w*w/(f.stamp.gain*f.stamp.scale) for f, w in zip(later, weights, strict=True))
    stack = _Stamp(-1, image, later[0].stamp.kernel, sigma, sky_sigma=np.linalg.norm(weights*sky),
                   gain=gain, calibration=1. if all(f.stamp.calibration for f in later) else None)
    # A common reference contributes to each exposure's calibration error.
    # Keep a typical uncertainty, even for longer science windows.
    if all(f.stamp.width_error is not None for f in later):
        stack.width_error = float(np.median([f.stamp.width_error for f in later]))
    if all(f.stamp.width_precision is not None for f in later):
        stack.width_precision = float(np.median([f.stamp.width_precision for f in later]))
    if all(f.stamp.scale_error is not None for f in later):
        stack.scale_error = float(np.median([f.stamp.scale_error for f in later]))
    return _fit(stack, data, psf, precision, rhs, x, y, r, width, offsets, sigma**2)


def _scene(stamps, n_ref, x, y, r, width, covariance=False, support=None):
    """Evaluate one-visit and persistent changes relative to earlier visits."""
    refs = [s for s in stamps if s.index < n_ref]
    if len(refs) < 3 or len(refs) == len(stamps):
        return None
    # Estimate throughput on an annulus that excludes the possible event.
    ring = (r >= 1.8*width) & (r <= 3*width)
    levels = np.array([np.median(s.image[ring]) for s in stamps])
    level = np.median(levels[:len(refs)])
    tied = [levels[i]/s.calibration for i, s in enumerate(refs) if s.scale_error is not None]
    if len(tied) >= 2:
        level = np.median(tied)
    if level <= 0:
        return None
    if covariance:
        # Do not accidentally give a low-throughput exposure unit weight.
        # Drop unscalable stamps, and scale faint usable visits including
        # their noise. Preserve the chronological split after masking.
        keep = [i for i, s in enumerate(stamps) if .1 < (s.calibration or levels[i]/level) < 10.]
        stamps = [stamps[i] for i in keep]
        levels = levels[keep]
        refs = [s for s in stamps if s.index < n_ref]
        if len(refs) < 3 or len(stamps) == len(refs):
            return None
    for s, ratio in zip(stamps, levels/level, strict=True):
        ratio = s.calibration or ratio
        if covariance or .35 < ratio < 2.8:
            s.scale = ratio
            s.image = s.image/ratio
            s.sigma /= ratio
    if any(s.width_error is not None for s in stamps):
        # A science stamp is compared to uncertain reference measurements.
        # A missing PSF/scale in the template still contributes uncertainty.
        width_prior = np.linalg.norm([s.width_error or .08 for s in refs])/len(refs)
        precision_prior = np.linalg.norm([s.width_precision or .08 for s in refs])/len(refs)
        scale_prior = np.linalg.norm([s.scale_error or .025 for s in refs])/len(refs)
        for s in stamps:
            if s.width_error is not None:
                s.width_error = math.hypot(s.width_error, width_prior)
            if s.width_precision is not None:
                s.width_precision = math.hypot(s.width_precision, precision_prior)
            if s.scale_error is not None:
                s.scale_error = min(.025, math.hypot(s.scale_error, scale_prior))
    offsets = np.column_stack((x[r <= width], y[r <= width]))
    data, psf, a, b, variance = _fourier(stamps, r, width)
    precision = a[:len(refs)].sum(axis=0)
    rhs = b[:len(refs)].sum(axis=0)
    fits = []
    for i, s in enumerate(stamps):
        prior = i < len(refs)
        fit = _fit(s, data[i], psf[i], precision-a[i] if prior else precision,
                   rhs-b[i] if prior else rhs, x, y, r, width, offsets, variance[i])
        if fit is None:
            return None
        fits.append(fit)
    # Compare every early visit with the other references. Structured PSF
    # mismatch or variable nuclei should reduce the weight of these sites.
    control = np.stack([f.flux/f.error for f in fits[:len(refs)]])
    floor = np.maximum(1., np.median(abs(control))/.85)
    later = fits[len(refs):]
    flux = np.stack([f.flux/f.stamp.scale for f in later])
    errors = np.stack([f.error/f.stamp.scale for f in later])*floor
    snr = flux/errors
    # Only brightening seeds new candidates. Ordinary subtraction and the
    # direct search retain their existing sensitivity to fading sources.
    best = np.argmax(snr, axis=0)
    single = np.max(snr, axis=0)
    pooled = np.zeros_like(single)
    bounds = None
    if covariance and len(later) > 1:
        stack = _stack_fit(later, a[len(refs):], b[len(refs):], precision, rhs, x, y, r, width, offsets)
        if stack is not None:
            coadded = stack.flux/(stack.error*floor)
            if len(later) <= 64:
                correlation = reference_correlation(precision, a[len(refs):])
                pooled, bounds = temporal_stack(flux, errors, correlation, coadded)
            else:
                pooled = coadded
                pooled[np.sum(snr >= 2., axis=0) < 2] = 0.
    elif len(later) > 1:
        share = np.array([f.ref_fraction for f in later])[:, None]
        weight = 1/errors**2
        variance = np.sum(weight*(1-share), axis=0) + np.sum(np.sqrt(weight*share), axis=0)**2
        pooled = np.sum(flux*weight, axis=0)/np.sqrt(variance)
        pooled[np.sum(snr >= 2., axis=0) < 2] = 0.
    if support is not None:
        support.update(offsets=offsets, indices=[f.stamp.index for f in later], snr=snr)
    pos = int(np.argmax(np.maximum(single, pooled)))
    row = best[pos]
    joint = float(pooled[pos]) if pooled[pos] > single[pos] else 0.
    selected = later
    if joint and bounds is not None:
        start, end = bounds[pos]
        selected = later[start:end]
        row = start + np.argmax(snr[start:end, pos])
    # Reconstruct the host with the point-source term in the model. The
    # null-model nuisance fit alone would absorb some of the event light.
    fit = later[row]
    fit.residual += fit.flux[pos]*np.einsum("i,ijk->jk", fit.projection[pos], fit.basis)
    return (fit, refs, offsets[pos], float(errors[row, pos]*later[row].stamp.scale),
            float(flux[row, pos]*later[row].stamp.scale), joint, [f.stamp.index for f in selected])


def _scalar_stamp(stamp, profile, radius, width):
    """Reconstruct the original noise model on the same unscaled pixels."""
    gain = profile.gain or profile.cell_gain or profile.warp_gain
    variance = profile.noise**2
    if gain:
        variance += max(0., np.median(stamp.image[radius <= .75*width]))/gain
    corr = min(1.18, profile.noise_factor)
    return replace(stamp, power=None, sigma=math.sqrt(variance)*corr,
                   sky_sigma=profile.noise*corr, gain=gain/corr**2 if gain else None)


def _corroborated(outcome, support):
    """Require supporting covariance-aware flux at the same position and time."""
    fit, _, offset, _, _, pooled, _ = outcome
    match = np.flatnonzero((support["offsets"] == offset).all(axis=1))
    if not len(match) or fit.stamp.index not in support["indices"]:
        return False
    scores = support["snr"][:, match[0]]
    peak = scores[support["indices"].index(fit.stamp.index)]
    if pooled:
        return peak >= 2. and np.sum(scores >= 1.5) >= 2
    return peak >= 3.


def joint_peaks(contexts, n_ref, detections, *, load, check, threshold, progress, covariance=False,
                notes=None, refine=True, field_calibration=False, spatial=True, field_photometry=True):
    """Return positive host residuals and the number of testable scenes."""
    if n_ref < 3 or n_ref == len(contexts):
        return [], 0
    widths = np.array([c.profile.fwhm for c in contexts])
    width = float(np.median(widths[:n_ref]))
    if not 2. <= width <= 9.:
        return [], 0
    anchor = int(np.argmin(abs(widths[:n_ref]-width)))
    base = contexts[anchor]
    scale = base.wcs.proj_plane_pixel_scales()[0].value*3600
    centers = _centers(load(base), base.profile, base.margin)
    if not len(centers):
        return [], 0
    progress(f"[Host] Testing {len(centers)} bright peaks against {n_ref} reference visits.")
    centers = centers.astype(float)
    centers -= [base.frame_result.registration_dx_px, base.frame_result.registration_dy_px]
    half = math.ceil(5*width)
    y, x = np.mgrid[-half:half+1, -half:half+1]
    radius = np.hypot(x, y)
    # Stream by exposure so a large uncached image is loaded just once.
    # Bound retained stamps for long time series.
    cap = max(1, (96*1024**2)//(x.size*(24 if covariance else 16)*len(contexts)))
    centers = centers[:cap]
    scenes = [[] for _ in centers]
    models = [None]*len(contexts)
    catalogs = [None]*len(contexts)
    measured = 0
    points = {c.frame_result.source_path: [] for c in contexts}
    for d in detections:
        if d.snr >= 30:
            points[d.source_path].append((d.x, d.y))
    for i, c in enumerate(contexts):
        check()
        try:
            projections = _project(base, c, centers)
            image = load(c)
        except (NoConvergence, ValueError, OSError):
            continue
        try:
            if field_calibration:
                catalogs[i] = measure_stars(image, c.profile, projections[:, 0], spatial)
            stellar = catalogs[i] or _empirical(image, c.profile, points[c.frame_result.source_path])
        except np.linalg.LinAlgError:
            stellar = None
        models[i] = stellar
        lag = sky_correlation(image, c.profile.sky, c.profile.noise) if covariance else None
        measured += int(lag is not None)
        for scene, projection in zip(scenes, projections, strict=True):
            stamp = _sample(image, c, i, projection, x, y, radius, width, stellar, lag)
            if stamp is not None:
                if catalogs[i] is not None:
                    stamp.width_error = catalogs[i].width_error
                    stamp.width_precision = stamp.width_error/math.sqrt(len(catalogs[i].xy))
                scene.append(stamp)
        del image
    if field_calibration:
        _apply_field(scenes, n_ref, catalogs, contexts, notes, photometry=field_photometry)
    if not any(catalogs):
        _scales(scenes, n_ref, models, contexts)
    if covariance and notes is not None:
        notes.append(f"Measured sky covariance on {measured}/{len(contexts)} visits. "
                     "Other usable visits use a scalar noise estimate. "
                     "Only usable later visits enter the science stack.")
    peaks = []
    fitted = 0
    for center, stamps in zip(centers, scenes, strict=True):
        check()
        use_covariance = covariance
        support = {} if covariance and refine else None
        try:
            # Preserve raw pixels for a second noise model when the measured
            # covariance is too conservative to yield a significant result.
            samples = [replace(s) for s in stamps] if support is not None else stamps
            outcome = _scene(samples, n_ref, x, y, radius, width, covariance, support)
        except np.linalg.LinAlgError:
            continue
        if outcome is None:
            continue
        fitted += 1
        fit, refs, shift, error, flux, pooled, contributing = outcome
        score = max(flux/error, pooled)
        if support and score < max(threshold, 5. if pooled else 5.5) and support["snr"].max() >= 2.:
            check()
            scalar = [_scalar_stamp(s, contexts[s.index].profile, radius, width) for s in stamps]
            try:
                alternate = _scene(scalar, n_ref, x, y, radius, width)
            except np.linalg.LinAlgError:
                alternate = None
            if alternate is not None and _corroborated(alternate, support):
                fit, refs, shift, error, flux, pooled, contributing = alternate
                score = max(flux/error, pooled)
                use_covariance = False
        if not np.isfinite(score) or score < max(threshold, 5. if pooled else 5.5):
            continue
        sky = base.wcs.pixel_to_world(*(center+shift)).icrs
        if not np.isfinite([sky.ra.deg, sky.dec.deg]).all():
            continue
        source = contexts[fit.stamp.index].frame_result.source_path
        paths = tuple(contexts[s.index].frame_result.source_path for s in refs)
        dx, dy = shift
        side = min(half-max(abs(dx), abs(dy)), 16)
        cut = np.s_[half+dy-side:half+dy+side+1, half+dx-side:half+dx+side+1]
        science, residual = fit.science[cut], fit.residual[cut]
        images = np.stack((science, science-residual, residual)).astype("f4")
        used = contributing if pooled else (fit.stamp.index,)
        calibrated = any(s.width_error is not None for s in refs) or any(catalogs[i] for i in used)
        peaks.append(DifferencePeak(source, paths, source, flux, error, float(sky.ra.deg), float(sky.dec.deg),
                                    .85*width*scale, images, pre_event=True, joint_fit=True, joint_snr=pooled,
                                    joint_science=tuple(contexts[i].frame_result.source_path for i in contributing)
                                    if pooled else (source,), covariance_fit=use_covariance,
                                    field_calibration=calibrated))
    if covariance and notes is not None:
        fallback = sum(not p.covariance_fit for p in peaks)
        if fallback:
            notes.append(f"Retained {fallback} scalar-noise host peaks after checking "
                         "covariance-weighted flux at the same position and time.")
    return peaks, fitted


def distinct_hosts(peaks, existing):
    """A matched subtraction peak takes precedence within one resolution element."""
    if not peaks or not existing:
        return peaks
    sky = SkyCoord([(p.ra_deg, p.dec_deg) for p in existing+peaks], unit="deg")
    coordinates = sky.cartesian.xyz.value.T
    nearest = cKDTree(coordinates[:len(existing)])
    distance, index = nearest.query(coordinates[len(existing):])
    return [p for p, d, i in zip(peaks, distance, index, strict=True)
            if d > math.radians(max(p.radius_arcsec, existing[i].radius_arcsec)/3600)]
