"""Before, now, and difference pictures of one finding, drawn north up on the same patch of sky. Read-only."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from photometry_app.core.deck_science import DeckCandidate
from photometry_app.core.image_io import read_header, read_photometry_image_data
from photometry_app.core.wcs import celestial_wcs


CUTOUT_PIXELS = 220


def make_cutouts(candidate: DeckCandidate) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Grayscale before, now, and now-minus-before images, and their width in arcseconds."""
    if len(candidate.before) < 2 or len(candidate.now) < 2:
        raise ValueError("This report has no pictures. Search the object again to see them.")
    before_wcs, now_wcs = (celestial_wcs(read_header(Path(pair[1]))) for pair in (candidate.before, candidate.now))
    scale = float(np.mean([value.to_value("arcsec") for value in now_wcs.proj_plane_pixel_scales()]))
    width = min(600.0, max(40.0, 64.0 * scale))
    before = _sample(Path(candidate.before[0]), before_wcs, candidate, width)
    now = _sample(Path(candidate.now[0]), now_wcs, candidate, width)
    before, before_noise = _flatten(before)
    now, now_noise = _flatten(now)
    before, before_noise = _match(before, now, before_noise)
    difference = now - before
    top = max(8.0 * now_noise, float(np.nanpercentile(now, 99.7)))
    noise = math.hypot(before_noise, now_noise) or 1.0
    limit = max(6.0 * noise, 0.6 * float(np.nanmax(np.abs(_center(difference)))))
    return (
        _gray(np.arcsinh(before / max(now_noise, 1e-9) / 2), -1.0, float(np.arcsinh(top / max(now_noise, 1e-9) / 2))),
        _gray(np.arcsinh(now / max(now_noise, 1e-9) / 2), -1.0, float(np.arcsinh(top / max(now_noise, 1e-9) / 2))),
        _gray(difference, -limit, limit),
        width,
    )


def _sample(path: Path, wcs, candidate: DeckCandidate, width_arcsec: float) -> np.ndarray:
    data = np.squeeze(read_photometry_image_data(path, dtype=np.float32))
    if data.ndim == 3:
        data = data.mean(axis=0 if data.shape[0] in (3, 4) else -1)
    offsets = (np.arange(CUTOUT_PIXELS) - (CUTOUT_PIXELS - 1) / 2) / CUTOUT_PIXELS * width_arcsec / 3600.0
    dec = candidate.dec_deg - offsets[:, None]
    ra = candidate.ra_deg - offsets[None, :] / math.cos(math.radians(candidate.dec_deg))
    x, y = wcs.world_to_pixel_values(*np.broadcast_arrays(ra % 360.0, dec))
    return map_coordinates(np.nan_to_num(data), [y, x], order=1, mode="constant", cval=np.nan)


def _center(image: np.ndarray) -> np.ndarray:
    third = CUTOUT_PIXELS // 3
    return image[third:-third, third:-third]


def _flatten(image: np.ndarray) -> tuple[np.ndarray, float]:
    if not np.isfinite(image).any():
        raise ValueError("The finding lies outside one of these images.")
    sky = float(np.nanmedian(image))
    return image - sky, 1.4826 * float(np.nanmedian(np.abs(image - sky))) or 1.0


def _match(before: np.ndarray, now: np.ndarray, noise: float) -> tuple[np.ndarray, float]:
    """Bring the earlier image to the same brightness scale, using everything except the finding itself."""
    usable = np.isfinite(before) & np.isfinite(now) & (before > 6.0 * noise)
    middle = CUTOUT_PIXELS // 2
    usable[middle - 18 : middle + 18, middle - 18 : middle + 18] = False
    if usable.sum() < 30:
        return before, noise
    ratio = float(np.median(now[usable] / before[usable]))
    return (before * ratio, noise * ratio) if 0.05 < ratio < 20.0 else (before, noise)


def _gray(image: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = np.clip((np.nan_to_num(image, nan=low) - low) / max(1e-9, high - low), 0.0, 1.0)
    return np.ascontiguousarray((scaled * 255.0).astype(np.uint8))
