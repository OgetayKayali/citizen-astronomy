"""Independent stellar PSF and relative photometry for fixed-reference host fits.

Photometric reference fluxes come only from the earlier images. Stars anywhere
on a frame can calibrate that frame, independently of the candidate search ROI.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from astropy.wcs import NoConvergence
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree


def fit_profiles(data, p, points, *, wide=False):
    """Fit elliptical Moffat profiles to isolated bright comparison stars.

    Use stellar integrated fluxes to transfer the photometric scale separately
    from the host. The coordinates are native pixel coordinates in this frame.
    """
    if len(points) < 3 or not 1.5 <= p.fwhm <= 12.:
        return None
    w = p.fwhm
    half = int(math.ceil(2.8*w))
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    radius = np.hypot(xx, yy)/w
    keep = radius < 2.4
    half_max = abs(radius-.5) <= .14
    if not half_max.any():
        # An undersampled profile has no pixels in this annulus.
        return None
    stamps, xy, heights = [], [], []
    for x, y in points[:384 if wide else 120]:
        ix, iy = round(x), round(y)
        if min(ix, iy, data.shape[1]-ix-1, data.shape[0]-iy-1) < half:
            continue
        sample = data[iy-half:iy+half+1, ix-half:ix+half+1].astype(float)
        if not np.isfinite(sample).all() or sample.max() >= p.saturation:
            continue
        sky = np.median(sample[radius > 2.4])
        peak = sample[half, half]-sky
        if peak < (10 if wide else 22)*p.noise or sky-p.sky > max(3*p.noise, .012*peak):
            continue
        normalized = (sample-sky)/peak
        if not .25 < np.median(normalized[half_max]) < .72:
            continue
        if normalized[radius > 1.7].max() > (max(.20, 4*p.noise/peak) if wide else .20):
            continue
        stamps.append(normalized[keep])
        xy.append((ix, iy))
        heights.append(peak)
        if len(stamps) >= (128 if wide else 36):
            break
    if len(stamps) < 3:
        return None
    samples = np.asarray(stamps)
    # Gauss-Newton updates for all stellar profiles. Normalized radius and
    # height keep the small systems well scaled. Reject divergent solutions.
    params = np.tile([1., 0., 0., 0., .9, .9, 0., 3.5], (len(samples), 1))
    for _ in range(9 if wide else 6):
        height, sky, cx, cy, a, b, c, beta = params.T[:, :, None]
        u, v = xx[keep]/w-cx, yy[keep]/w-cy
        z = 1 + a*u*u + b*v*v + 2*c*u*v
        unit = z**-beta
        model = height*unit
        delta = samples-model-sky
        d = -beta*model/z
        jac = np.stack((unit, np.ones_like(z), -2*d*(a*u+c*v), -2*d*(b*v+c*u),
                        d*u*u, d*v*v, 2*d*u*v, -model*np.log(z)), axis=1)
        normal = jac @ jac.transpose(0, 2, 1)
        rhs = jac @ delta[:, :, None]
        if wide:
            # Weak wing prior. At low S/N the Moffat exponent trades off
            # against sky and core size, biasing integrated fluxes.
            penalty = (.6/np.asarray(heights)*p.noise)**2
            normal[:, 7, 7] += penalty
            rhs[:, 7, 0] += penalty*(3.5-params[:, 7])
        step = np.linalg.solve(normal + 1e-6*np.eye(8), rhs)
        if wide:
            # Limit large simultaneous updates in shape and exponent.
            step /= np.maximum(1., abs(step[:, 7:8])/1.2)
        params += step[:, :, 0]
        params = np.clip(params, [.6, -.2, -.3, -.3, .28, .28, -.23, 1.45],
                         [1.6, .2, .3, .3, 2.5, 2.5, .23, 7.5])
    height, sky, cx, cy, a, b, c, beta = params.T
    det = np.sqrt(a*b-c*c)
    width = 2*np.sqrt((2**(1/beta)-1)/det)
    # Integrate the stellar model, including the wings beyond the cutout.
    flux = np.pi*w*w*height*np.asarray(heights)/((beta-1)*det)
    rms = np.sqrt(np.mean(delta**2, axis=1))
    tolerance = np.clip(1.35*p.noise/np.asarray(heights), .045, .11) if wide else .045
    good = ((rms < tolerance) & (width > .72) & (width < 1.3) & (beta > 1.6) & (beta < 7.)
            & (np.hypot(cx, cy) < .33))
    if good.sum() < 3:
        return None
    good &= abs(width/np.median(width[good])-1) < .11
    if good.sum() < 3:
        return None
    locations = (np.array(xy)+w*np.column_stack((cx, cy)))[good]
    shape = np.column_stack((a/det, b/det, c/det, beta))[good]
    return locations, flux[good], width[good], shape, np.asarray(heights)[good]/p.noise


def _isolated_peaks(data, profile, hosts):
    """Bright unsaturated maxima away from all projected host stamps.

    A grouped round-robin over detector cells keeps one dense part of a
    frame from taking all the available stellar fits. These peaks never
    enter the transient catalog.
    """
    h, w = data.shape
    size = profile.fwhm
    pad = math.ceil(2.8*size)
    if min(h, w) <= 2*pad:
        return []
    image = np.where(np.isfinite(data), data, -np.inf)
    y, x = np.nonzero((image > profile.sky + 10*profile.noise)
                      & (image < profile.saturation)
                      & (image == maximum_filter(image, 2*max(1, round(size))+1)))
    keep = (x >= pad) & (x < w-pad) & (y >= pad) & (y < h-pad)
    x, y = x[keep], y[keep]
    hosts = np.asarray(hosts).reshape(-1, 2)
    hosts = hosts[np.isfinite(hosts).all(axis=1)]
    if len(hosts):
        # Also exclude galaxy outskirts. Allow for visit-to-visit seeing changes.
        far = cKDTree(hosts).query(np.column_stack((x, y)))[0] > max(24., 9*size)
        x, y = x[far], y[far]
    if len(x) < 4:
        return []
    # Ignore very sharp defects before taking the brightest peaks.
    peak = image[y, x]-profile.sky
    core = sum(image[y+dy, x+dx]-profile.sky for dx, dy in ((-1, 0), (0, 1), (1, 0), (0, -1)))
    order = np.argsort(-peak, kind="stable")
    order = order[core[order] > 1.1*peak[order]]
    cells = (4*y//h)*4 + 4*x//w
    ranks = np.zeros(len(cells), dtype=int)
    for cell in range(16):
        indices = order[cells[order] == cell]
        ranks[indices] = np.arange(len(indices))
    order = order[np.argsort(ranks[order], kind="stable")[:384]]
    return np.column_stack((x[order], y[order]))


@dataclass(slots=True)
class FieldStars:
    xy: np.ndarray
    flux: np.ndarray
    strength: np.ndarray
    center: np.ndarray
    coefficients: np.ndarray
    width_error: float
    scale: float | None = None
    scale_error: float | None = None
    matches: int = 0
    correction: np.ndarray | None = None

    @property
    def model(self):
        return "spatial" if len(self.coefficients) > 1 else "global"

    def parameters(self, origin):
        values = self.coefficients[0].copy()
        if self.model == "spatial":
            uv = np.clip((origin-self.center)/self.center, -1., 1.)
            # Limit extrapolation outside the well-measured part of the field.
            values += np.clip(uv @ self.coefficients[1:], [-.12, -.15, -.15, -.15], [.12, .15, .15, .15])
        values[2:] = np.clip(values[2:], -.4, .4)
        return values

    def kernel(self, origin, dx, dy):
        """Predict the corrected stellar shape on native detector offsets."""
        values = self.parameters(origin)
        width, beta = np.exp(values[:2])
        e, cross = values[2:]
        # Symmetric positive shape with unit determinant.
        radial = np.sqrt(1+e*e+cross*cross)
        radius2 = (radial+e)*dx**2 + (radial-e)*dy**2 + 2*cross*dx*dy
        model = (1 + 4*(2**(1/beta)-1)/width**2*radius2)**-beta
        if self.correction is not None:
            half = len(self.correction)//2
            offsets = np.broadcast_arrays(np.atleast_1d(dy)+half, np.atleast_1d(dx)+half)
            delta = map_coordinates(self.correction, offsets, order=1, mode="constant")
            model = np.maximum(model+delta.reshape(np.shape(model)), 0.)
        return model


def _psf_model(xy, parameters, center, spatial):
    """Accept a plane only when leave-one-star-out predictions improve."""
    global_fit = np.median(parameters, axis=0)
    constant = global_fit[None, :]
    scatter = 1.4826*np.median(np.abs(parameters[:, 0]-global_fit[0]))
    if not spatial or len(xy) < 12:
        return constant, scatter
    uv = (xy-center)/center
    # Require area coverage, including along the narrowest principal axis.
    if np.linalg.eigvalsh(np.cov(uv.T)).min() < .25**2:
        return constant, scatter
    design = np.column_stack((np.ones(len(xy)), uv))
    projector = np.linalg.pinv(design)
    coeff = projector @ parameters
    leverage = np.sum(design*projector.T, axis=1)
    if leverage.max() > .65 or np.any(abs(coeff[0]-global_fit) > [.10, .13, .12, .12]):
        return constant, scatter
    residual = (parameters-design @ coeff)/(1-leverage[:, None])
    # Avoid promoting a plane just for a noisy wing exponent.
    metric = np.array([1., .08, .35, .35])
    flat = np.median(np.linalg.norm((parameters-global_fit)*metric, axis=1))
    predicted = np.median(np.linalg.norm(residual*metric, axis=1))
    if not predicted < .9*flat:
        return constant, scatter
    return coeff, 1.4826*np.median(abs(residual[:, 0]))


def _empirical_correction(samples, model, stars, width, dx, dy):
    """Interpolate reproducible PSF residuals from high-S/N comparison stars.

    Fit a separate sky and amplitude to each star. Keep only structure
    coherent across stars, not individual noisy pixels or close companions.
    """
    use = np.flatnonzero((stars.strength >= 25.) & np.isfinite(samples).all(axis=(1, 2)))
    if len(use) < 3:
        return None
    use = use[np.argsort(-stars.strength[use])[:24]]
    size = model.shape[-1]
    half = size//2
    y, x = np.mgrid[:size, :size]
    aligned = []
    for i in use:
        template = model[i]
        values = samples[i]
        contrast = template-template.mean()
        height = (contrast*values).sum() / (contrast*contrast).sum()
        if height <= 0:
            continue
        residual = values/height-template
        residual -= np.median(residual)
        aligned.append(map_coordinates(residual, [y-dy[i, half, half], x-dx[i, half, half]],
                                       order=3, mode="constant"))
    if len(aligned) < 3:
        return None
    median = np.median(aligned, axis=0)
    error = np.maximum(.0003, 1.48*np.median(abs(np.asarray(aligned)-median), axis=0)/np.sqrt(len(aligned)))
    # Shrink pixel noise and taper before the edge of the measured stellar area.
    signal = median*median/(median*median+4*error*error)
    radius = np.hypot(x-half, y-half)
    taper = np.clip((.88*half-radius)/(.4*half), 0., 1.)
    return gaussian_filter(median*signal, max(.5, .12*np.median(width)))*taper


def _aperture_fluxes(data, stars, profile):
    """Measure local-sky subtracted counts with an ensemble aperture correction.

    A common star profile constrains the fraction missed outside the aperture.
    Using each noisy star's fitted wing exponent for this step can produce
    large spurious throughput changes, especially at poor seeing.
    """
    half = math.ceil(2.8*profile.fwhm)
    y, x = np.mgrid[-half:half+1, -half:half+1]
    ix, iy = np.rint(stars.xy).astype(int).T
    # The fitted centroid can round to a different pixel than the original
    # maximum. Recheck the *new* footprint before stacking residuals. Even
    # one masked corner can poison an entire spline-interpolated PSF.
    ix = np.clip(ix, half, data.shape[1]-half-1)
    iy = np.clip(iy, half, data.shape[0]-half-1)
    samples = data[iy[:, None, None]+y, ix[:, None, None]+x].astype(float)
    valid = np.isfinite(samples).all(axis=(1, 2)) & (samples.max(axis=(1, 2)) < profile.saturation)
    samples[~valid] = np.nan
    dx = x+(ix-stars.xy[:, 0])[:, None, None]
    dy = y+(iy-stars.xy[:, 1])[:, None, None]
    params = np.stack([stars.parameters(point) for point in stars.xy])[:, :, None, None]
    width, beta = np.exp(params[:, :2].transpose(1, 0, 2, 3))
    e, cross = params[:, 2:].transpose(1, 0, 2, 3)
    radius = np.hypot(dx, dy)
    aperture = np.clip(np.minimum(1.8*width, .66*half)+.5-radius, 0., 1.)
    ring = (radius > .81*half) & (radius < half)
    sky = np.ma.median(np.ma.array(samples, mask=~ring), axis=(1, 2)).filled(np.nan)
    # Integrate the fitted profile with the identical aperture and sky rule.
    alpha2 = width**2 / (4*(2**(1/beta)-1))
    radial = np.sqrt(1+e*e+cross*cross)
    r2 = (radial+e)*dx**2 + (radial-e)*dy**2 + 2*cross*dx*dy
    model = (1+r2/alpha2)**-beta
    stars.correction = _empirical_correction(samples, model, stars, width, dx, dy)
    background = np.ma.median(np.ma.array(model, mask=~ring), axis=(1, 2)).filled(np.nan)
    signal = np.sum((samples-sky[:, None, None])*aperture, axis=(1, 2))
    enclosed = np.sum((model-background[:, None, None])*aperture, axis=(1, 2))
    # A finite common seeing-scaled radius limits extrapolation of uncertain wings.
    fraction = 1-(1+(3.5*width)**2/alpha2)**(1-beta)
    total = (fraction*np.pi*alpha2/(beta-1)).ravel()
    return np.where(valid & (signal > 0), signal*total/enclosed, np.nan)


def measure_stars(data, profile, hosts, spatial=True):
    """Estimate an independent stellar profile and integrated comparison fluxes."""
    if not 1.5 <= profile.fwhm <= 12.:
        return None
    points = _isolated_peaks(data, profile, hosts)
    result = fit_profiles(data, profile, points, wide=True)
    if result is None:
        return None
    xy, flux, width, shape, strength = result
    a, b, c, beta = shape.T
    parameters = np.column_stack((np.log(width*profile.fwhm), np.log(beta), (a-b)/2, c))
    deviations = np.abs(parameters-np.median(parameters, axis=0))
    scatter = np.maximum(1.4826*np.median(deviations, axis=0), [.02, .11, .035, .035])
    keep = (deviations < 3.5*scatter).all(axis=1) & np.isfinite(flux) & (flux > 0)
    if keep.sum() < 4:
        return None
    center = np.asarray(data.shape[::-1], dtype=float)*.5
    values = parameters[keep]
    coeff, error = _psf_model(xy[keep], values, center, spatial)
    # Scatter reflects remaining position dependence as well as photon noise.
    # Don't assume the error falls indefinitely with the number of stars.
    stars = FieldStars(xy[keep], flux[keep], strength[keep], center, coeff,
                       float(np.clip(error, .008, .1)))
    stars.flux = _aperture_fluxes(data, stars, profile)
    return stars


def _star_map(contexts, catalogs, anchor, n_ref):
    """Group by WCS with a one-to-one assignment. Only early visits add stars."""
    base = contexts[anchor]
    radius = max(1.5, .45*base.profile.fwhm)
    positions = np.empty((0, 2))
    rows = {}
    order = [anchor] + [i for i in range(len(catalogs)) if i != anchor]
    for i in order:
        stars = catalogs[i]
        if stars is None:
            continue
        context = contexts[i]
        frame = context.frame_result
        xy = stars.xy - [frame.registration_dx_px, frame.registration_dy_px]
        try:
            if i != anchor:
                sky = context.wcs.pixel_to_world(*xy.T)
                xy = np.column_stack(base.wcs.world_to_pixel(sky))
        except (NoConvergence, ValueError):
            continue
        index = np.flatnonzero(np.isfinite(xy).all(axis=1))
        xy = xy[index]
        if not len(xy):
            continue
        matched = np.full(len(xy), -1, dtype=int)
        fresh = np.ones(len(xy), dtype=bool)
        if len(positions):
            dist, near = cKDTree(positions).query(xy, k=2)
            back = cKDTree(xy).query(positions)[1]
            good = ((dist[:, 0] < radius) & (dist[:, 1] > radius)
                    & (back[near[:, 0]] == np.arange(len(xy))))
            matched[good] = near[good, 0]
            fresh = dist[:, 0] > 2*radius
        if i < n_ref:
            matched[fresh] = len(positions) + np.arange(fresh.sum())
            positions = np.concatenate((positions, xy[fresh]))
        good = matched >= 0
        rows[i] = (matched[good], index[good])
    return rows, len(positions)


def _offset(log_ratios, strength):
    """Estimate log throughput and fractional uncertainty, rejecting variables."""
    good = np.isfinite(log_ratios)
    if good.sum() < 4:
        return None
    midpoint = np.median(log_ratios[good])
    residual = np.abs(log_ratios-midpoint)
    spread = 1.4826*np.median(residual[good])
    if spread > .065:
        return None
    good &= residual < max(.025, 3*spread)
    if good.sum() < 4:
        return None
    # Cap each star's leverage so a single variable cannot set the zero point.
    weights = np.clip(strength[good], 20., 80.)
    value = np.average(log_ratios[good], weights=weights)
    rms = np.sqrt(np.average((log_ratios[good]-value)**2, weights=weights))
    error = max(.003, rms/np.sqrt(good.sum()-1))
    return value, float(error), good


def solve_scales(contexts, catalogs, n_ref):
    """Solve an ensemble with missing measurements, then freeze it for science.

    log(star counts) = log(reference brightness) + log(relative throughput).
    Start in the best-populated reference, bridge gaps through overlapping
    visits, and reject unstable comparison stars using earlier residuals only.
    A disconnected visit is left uncalibrated.
    """
    usable = [i for i in range(n_ref) if catalogs[i] is not None]
    if len(usable) < 2:
        return
    anchor = max(usable, key=lambda i: len(catalogs[i].xy))
    rows, n_stars = _star_map(contexts, catalogs, anchor, n_ref)
    if anchor not in rows or n_stars < 4:
        return
    counts = np.full((n_ref, n_stars), np.nan)
    for i, (cols, idx) in rows.items():
        if i < n_ref:
            counts[i, cols] = np.log(catalogs[i].flux[idx])
    offsets = np.full(n_ref, np.nan)
    offsets[anchor] = 0.
    master = counts[anchor].copy()
    for _ in range(n_ref):
        changed = False
        for i in usable:
            if i not in rows or np.isfinite(offsets[i]):
                continue
            cols, idx = rows[i]
            fit = _offset(counts[i, cols]-master[cols], catalogs[i].strength[idx])
            if fit is None:
                continue
            offsets[i] = fit[0]
            missing = ~np.isfinite(master[cols])
            master[cols[missing]] = counts[i, cols[missing]]-fit[0]
            changed = True
        if not changed:
            break
    connected = np.isfinite(offsets)
    if connected.sum() < 2:
        return
    for _ in range(4):
        corrected = np.ma.masked_invalid(counts-offsets[:, None])
        master = np.ma.median(corrected, axis=0).filled(np.nan)
        # Require repeated stars. Reject large excursions before the final
        # pass, including two-visit variables with both values near the median.
        spread = np.ma.median(np.ma.abs(corrected-master), axis=0).filled(np.inf)
        master[(corrected.count(axis=0) < 2) | (spread > .045)] = np.nan
        for i in np.flatnonzero(connected):
            cols, idx = rows[i]
            fit = _offset(counts[i, cols]-master[cols], catalogs[i].strength[idx])
            if fit is not None:
                offsets[i] = fit[0]
        offsets -= np.median(offsets[connected])
    for i, (cols, idx) in rows.items():
        if i < n_ref and not connected[i]:
            continue
        stars = catalogs[i]
        fit = _offset(np.log(stars.flux[idx])-master[cols], stars.strength[idx])
        if fit is not None and abs(fit[0]) < np.log(5.) and fit[1] <= .025:
            stars.scale = float(np.exp(fit[0]))
            stars.scale_error = fit[1]
            stars.matches = int(fit[2].sum())
