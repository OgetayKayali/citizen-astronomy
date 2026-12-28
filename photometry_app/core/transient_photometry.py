"""Native-pixel point-source detection and forced photometry for Transient Finder."""
from __future__ import annotations

from dataclasses import dataclass
import math

from astropy.io.fits import Header
from astropy.stats import sigma_clipped_stats
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter


@dataclass(frozen=True, slots=True)
class FrameProfile:
    fwhm: float
    sky: float
    noise: float
    noise_factor: float
    saturation: float
    gain: float | None
    count_rate: bool
    cell_gain: float | None = None
    warp_gain: float | None = None


def _positive(header: Header, key: str) -> float | None:
    try:
        value = float(header[key])
    except (KeyError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _header_width(header: Header) -> float | None:
    # SEEING frequently denotes arcseconds. Require explicit pixel units.
    for key in ("FWHM", "SEEING", "CHIP.SEEING"):
        value = _positive(header, key)
        if value and 1.2 <= value <= 12 and "pix" in header.comments[key].lower():
            return value
    return None


def _seeing(image: np.ndarray, sky: float, noise: float, fallback: float) -> float:
    """Area above half maximum for bright, compact stars, in pixels."""
    mask = (image > sky + 14 * noise) & (image == maximum_filter(image, size=9))
    y, x = np.nonzero(mask)
    valid = (x >= 8) & (x < image.shape[1]-8) & (y >= 8) & (y < image.shape[0]-8)
    x, y = x[valid], y[valid]
    if len(x) < 3:
        return fallback
    order = np.argsort(image[y, x])[-256:]
    yy, xx = np.mgrid[-8:9, -8:9]
    stamps = image[y[order, None, None]+yy, x[order, None, None]+xx]
    backgrounds = np.median(stamps[:, xx**2 + yy**2 >= 49], axis=1)
    peaks = stamps[:, 8, 8] - backgrounds
    areas = np.sum(stamps > (backgrounds + .5*peaks)[:, None, None], axis=(1, 2))
    use = (areas >= 3) & (areas <= 60) & (peaks > 10 * noise)
    if use.sum() < 3:
        return fallback
    return float(2 * np.sqrt(np.median(areas[use]) / np.pi))


def _sky_stats(data: np.ndarray) -> tuple[float, float]:
    # Sample large sensors without making a second full-resolution float array.
    sample = data.ravel()[::max(1, data.size // 500_000)]
    sample = sample[np.isfinite(sample)]
    if sample.size < 32:
        raise ValueError("Too few finite pixels.")
    _, sky, noise = sigma_clipped_stats(sample)
    if not math.isfinite(noise) or noise <= 0:
        raise ValueError("Cannot estimate the sky noise.")
    return float(sky), float(noise)


def _compact_peaks(image: np.ndarray, x: np.ndarray, y: np.ndarray,
                   sigma: float, noise: float) -> np.ndarray:
    """Reject ridges whose smoothed profile is nearly flat along one axis.

    The Hessian of the Gaussian-smoothed image is a weighted second moment.
    A Gaussian star has normalized curvature near 1/2 on both axes. A long
    straight trail has near-zero curvature along its length.
    """
    pad = math.ceil(3.5 * sigma)
    yy, xx = np.mgrid[-pad:pad+1, -pad:pad+1]
    keep = np.ones(len(x), dtype=bool)
    valid = np.flatnonzero((x >= pad) & (y >= pad) &
                           (x < image.shape[1]-pad-.5) & (y < image.shape[0]-pad-.5))
    for start in range(0, len(valid), 256):
        idx = valid[start:start+256]
        ix, iy = np.rint(x[idx]).astype(int), np.rint(y[idx]).astype(int)
        pixels = image[iy[:, None, None]+yy, ix[:, None, None]+xx]
        dx = (xx + (ix-x[idx])[:, None, None]) / sigma
        dy = (yy + (iy-y[idx])[:, None, None]) / sigma
        r2 = dx**2 + dy**2
        background = np.median(pixels[:, xx**2 + yy**2 > (3*sigma)**2], axis=1)
        weight = np.exp(-.5*r2) * (pixels - background[:, None, None])
        total = weight.sum(axis=(1, 2))
        trace = ((2-r2)*weight).sum(axis=(1, 2))
        diff = ((dx**2-dy**2)*weight).sum(axis=(1, 2))
        cross = (2*dx*dy*weight).sum(axis=(1, 2))
        smaller = .5 * (trace - np.hypot(diff, cross))
        # Allow for noise in the curvature of faint peaks.
        keep[idx] = smaller + noise*sigma >= .12 * total
    return keep


def detect_peaks(
    data: np.ndarray, *, header: Header, fallback_fwhm: float, threshold: float, margin: int, limit: int,
) -> tuple[FrameProfile, np.ndarray]:
    """Return (x, y, filtered S/N, flux estimate, peak) for local maxima."""
    sky, noise = _sky_stats(data)
    image = np.where(np.isfinite(data), data, sky)
    fwhm = _header_width(header) or _seeing(image, sky, noise, fallback_fwhm)
    saturation = _positive(header, "SATURATE") or _positive(header, "CELL.SATURATION") or math.inf
    unit = str(header.get("BUNIT", "")).lower().replace(" ", "")
    count_rate = unit.endswith(("/s", "/sec", "s-1", "s**-1", "/second"))
    gain = None if count_rate else (_positive(header, "EGAIN") or _positive(header, "GAIN"))
    sigma = max(.65, fwhm / 2.355)
    image -= sky
    filtered = gaussian_filter(image, sigma)
    # Limit the contribution of bright stars to the local background. A box
    # average of unbounded pixels would bury nearby transients in a dark halo.
    filtered -= uniform_filter(np.clip(image, -4*noise, 4*noise), size=2*math.ceil(4*fwhm)+1)
    # The empirical scatter also tracks noise correlations in resampled frames.
    ideal_noise = noise / (2 * math.sqrt(math.pi) * sigma)
    # Estimate sky correlations away from luminous cores. Including their
    # wings here would count crowding twice, globally and in the local sky.
    blank = maximum_filter(image, size=2*math.ceil(fwhm)+1) < 4*noise
    center, scatter = _sky_stats(filtered[blank] if blank.sum() >= max(64, .1*data.size) else filtered)
    factor = max(1., min(scatter / ideal_noise, noise / ideal_noise))
    # Preserve any detector-cell gain as a separate proxy for single-visit
    # warped counts. It is not an effective gain for rate images or stacks.
    cell_gain = (_positive(header, "CELL.GAIN") if not count_rate and "CHIP.SEEING" in header
                 and "NCOMBINE" not in header and "FPA.ZP" not in header else None)
    # A single linear warp may also carry a photometric zero point. Keep
    # this nominal chip gain separate from calibrated detector metadata.
    warp_gain = (_positive(header, "CELL.GAIN") if not count_rate and "CHIP.SEEING" in header
                 and "NCOMBINE" not in header and "FPA.ZP" in header and "BSOFTEN" not in header else None)
    profile = FrameProfile(fwhm, sky, noise, factor, saturation, gain, count_rate, cell_gain, warp_gain)
    filtered -= center
    y, x = np.nonzero((filtered >= threshold * ideal_noise * factor)
                      & (filtered == maximum_filter(filtered, size=3)))
    edge = max(2, margin)
    keep = (x >= edge) & (x < data.shape[1]-edge) & (y >= edge) & (y < data.shape[0]-edge)
    x, y = x[keep], y[keep]
    peak = image[y, x]
    height = filtered[y, x]
    # An isolated impulse is much sharper than a PSF even after smoothing.
    keep = np.isfinite(data[y, x]) & (peak > 0) & (data[y, x] < saturation)
    keep &= peak < height * max(3.5, 3.8*sigma)
    # Even for an undersampled PSF there must be light in neighbouring pixels.
    neighbours = sum(image[y+dy, x+dx] for dy in range(-1, 2) for dx in range(-1, 2) if dx or dy)
    keep &= neighbours > .3 * peak - 2 * noise
    order = np.argsort(-height[keep], kind="stable")[:limit]
    x, y = x[keep][order], y[keep][order]
    height, peak = height[keep][order], peak[keep][order]

    def offset(left, right):
        curvature = 2.0 * height - left - right
        return np.divide(.5 * (right-left), curvature, out=np.zeros_like(left), where=curvature > 0)

    dx = offset(filtered[y, x-1], filtered[y, x+1])
    dy = offset(filtered[y-1, x], filtered[y+1, x])
    compact = _compact_peaks(image, x+dx, y+dy, sigma, noise)
    return profile, np.column_stack((x+dx, y+dy, height/(factor*ideal_noise),
                                     height*(4*np.pi*sigma**2), peak))[compact]


def forced_photometry(data: np.ndarray, x: np.ndarray, y: np.ndarray, profile: FrameProfile,
                      margin: int, common_fwhm: float, *, check_wings: bool = False
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a fixed PSF amplitude with an annular sky, in batches of projected positions.

    A missing or incomplete core is missing evidence, never a zero-flux observation.
    Also measure an approximately seeing-matched flux for checking blends.
    Both errors precede ensemble scaling and systematic floors.
    """
    sigma = max(.65, profile.fwhm / 2.355)
    common_fwhm = min(2.5*profile.fwhm, max(profile.fwhm, common_fwhm))
    pad = max(6, math.ceil(3.1*common_fwhm))
    edge = max(pad, margin)
    valid = np.flatnonzero((x >= edge) & (x < data.shape[1]-edge-.5)
                           & (y >= edge) & (y < data.shape[0]-edge-.5))
    flux = np.full(len(x), np.nan)
    error = np.full(len(x), np.nan)
    check_flux = np.full(len(x), np.nan)
    check_error = np.full(len(x), np.nan)
    yy, xx = np.mgrid[-pad:pad+1, -pad:pad+1]
    sky_mask = xx**2 + yy**2 >= (.65*pad)**2
    for start in range(0, len(valid), 128):
        idx = valid[start:start+128]
        ix, iy = np.rint(x[idx]).astype(int), np.rint(y[idx]).astype(int)
        patches = data[iy[:, None, None]+yy, ix[:, None, None]+xx]
        # An invalid column in the wings can bias a fitted amplitude when
        # a bright neighbour moves across the defect between exposures.
        core_factor = 1.15 if check_wings else .65
        core = patches[:, xx**2 + yy**2 <= max(2., (core_factor*profile.fwhm)**2)]
        # A missing detector column can be encoded as literal zero. A zero
        # by itself is legitimate in background-subtracted data.
        usable = np.isfinite(core) & (core < profile.saturation)
        if profile.sky > 8 * profile.noise:
            usable &= core != 0
        use = (np.all(usable, axis=1)
               & (np.isfinite(patches[:, sky_mask]).sum(axis=1) >= sky_mask.sum() / 2))
        if not use.any():
            continue
        patches, idx = patches[use], idx[use]
        sky = patches[:, sky_mask]
        sky[~np.isfinite(sky)] = np.nan
        local = np.nanmedian(sky, axis=1)
        scatter = 1.4826 * np.nanmedian(np.abs(sky-local[:, None]), axis=1)
        noise = np.maximum(scatter, .9 * profile.noise) * profile.noise_factor
        dx = (x[idx] - ix[use])[:, None]
        dy = (y[idx] - iy[use])[:, None]
        r2 = (xx[~sky_mask] - dx)**2 + (yy[~sky_mask] - dy)**2
        psf = np.exp(-.5 * r2 / sigma**2)
        psf /= psf.sum(axis=1, keepdims=True)
        source = patches[:, ~sky_mask] - local[:, None]
        finite = np.isfinite(source)
        psf[~finite] = 0
        source[~finite] = 0
        # A cosmic ray can also land on a star seeded in another exposure.
        central = np.where(r2 < (1.3*profile.fwhm)**2, source, -np.inf)
        top = np.partition(central, -2, axis=1)[:, -2:]
        impulse = top[:, 1] > 5*np.maximum(top[:, 0], 0) + 10*noise
        sky_var = np.pi / (2*np.isfinite(sky).sum(axis=1))

        # Convolving a Gaussian PSF with a Gaussian weight adds their
        # variances. Choose the second weight to keep that sum constant as
        # seeing changes. Normalize both measurements to unit point flux.
        smooth_var = max(sigma**2, 2*(common_fwhm/2.355)**2 - sigma**2)
        smooth = np.exp(-.5 * r2 / smooth_var)
        smooth[~finite] = 0
        for kernel, values, errors in ((psf, flux, error), (smooth, check_flux, check_error)):
            weights = kernel / (psf * kernel).sum(axis=1, keepdims=True)
            measured = (weights * source).sum(axis=1)
            variance = noise**2 * ((weights**2).sum(axis=1) + sky_var * weights.sum(axis=1)**2)
            if profile.gain:
                variance += np.maximum(measured, 0) * (weights**2 * psf).sum(axis=1) / profile.gain
            values[idx] = np.where(impulse, np.nan, measured)
            errors[idx] = np.where(impulse, np.nan, np.sqrt(variance))
    return flux, error, check_flux, check_error
