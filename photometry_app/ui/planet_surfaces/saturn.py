"""Saturn's main rings, based on a Voyager 2 stellar occultation."""
from functools import lru_cache
import logging

import numpy as np

from .maps import DATA


@lru_cache(maxsize=1)
def ring_profile():
    """NASA PDS VG_2801 PS1P01. Normal optical depth sampled every 10 km."""
    try:
        tau = np.load(DATA / "sky_atlas_rings.npy", allow_pickle=False)
        if tau.shape != (7051,) or not np.isfinite(tau).all():
            raise ValueError("Unexpected ring profile")
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("Saturn ring measurements unavailable", exc_info=True)
        return np.zeros((7051, 4), dtype=np.float32)
    # A fixed slant path makes the broad density differences readable even
    # near the ring plane. The measured profile supplies all radial structure.
    # 99 denotes an opaque sample, small negative depths are detector noise.
    opacity = -np.expm1(-1.8 * np.maximum(0., tau))
    tone = .49 + .44 * opacity
    return np.stack((tone, tone*.935, tone*.81, opacity), axis=-1).astype(np.float32)


def rings(radius):
    """Unpremultiplied display color and alpha, indexed in equatorial radii."""
    km = np.asarray(radius) * 60268
    profile = ring_profile()
    index = np.rint((km - 72000) / 10).astype(np.intp)
    colors = profile[np.clip(index, 0, len(profile)-1)]
    return np.where(((km >= 74491) & (km <= 136770))[..., None], colors, 0.)
