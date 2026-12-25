"""IAU poles and sub-observer meridians for the atlas's mapped globes.

See NAIF's PCK Required Reading, sections on text kernels and orientation.
https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/pck.html
"""
from datetime import UTC, datetime
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyval
from skyfield.data.text_pck import load

from .sky_atlas_frames import timescale


@lru_cache(maxsize=1)
def _constants():
    constants = {}
    directory = Path(__file__).resolve().parents[1] / "data"
    # The Dawn gravity solutions supersede the older generic pole models.
    for name in ("sky_atlas_pck.tpc", "sky_atlas_ceres.tpc", "sky_atlas_vesta.tpc"):
        try:
            values = {}
            with (directory / name).open("rb") as source:
                load(source, values)
            constants.update(values)
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Atlas pole data unavailable in %s.", name)
    return constants


def has_orientation(body):
    return f"BODY{body.id}_PM" in _constants()


def orientation_samples(bodies, seconds, distances_km):
    """Unwrapped pole RA, pole declination and W for each emission epoch.

    Evaluate on the same time grid as positions in the sampling worker.
    W can make several revolutions within a window. Keep it continuous until
    after interpolation. Pole polynomials use centuries, W uses TDB days.
    """
    pck = _constants()
    t = timescale().from_datetimes([datetime.fromtimestamp(s, UTC) for s in seconds])
    days = (t.whole - 2451545. + t.tdb_fraction)[:, None] - distances_km / (86400 * 299792.458)
    angles = np.empty((*days.shape, 3))
    for i, body in enumerate(bodies):
        key = f"BODY{body.id}_"
        # Vesta defines its own nutation arguments. Planetary satellites
        # share a system-wide set of arguments instead.
        system = key if key + "NUT_PREC_ANGLES" in pck else f"BODY{body.id // 100}_"
        d = days[:, i]
        if key + "PM" not in pck:
            # Hyperion tumbles chaotically. No stable IAU map orientation.
            angles[:, i, :2] = (body.pole_ra, body.pole_dec)
            angles[:, i, 2] = body.spin_deg_day * d
            continue
        centuries = d / 36525.
        angles[:, i, 0] = polyval(centuries, pck[key + "POLE_RA"])
        angles[:, i, 1] = polyval(centuries, pck[key + "POLE_DEC"])
        angles[:, i, 2] = polyval(d, pck[key + "PM"])
        if system + "NUT_PREC_ANGLES" not in pck:
            continue
        degree = pck.get(system + "MAX_PHASE_DEGREE", 1)
        coeff = np.reshape(pck[system + "NUT_PREC_ANGLES"], (-1, degree + 1))
        phases = np.deg2rad(polyval(centuries, coeff.T))
        for j, label in enumerate(("RA", "DEC", "PM")):
            weights = np.atleast_1d(pck.get(key + "NUT_PREC_" + label, ()))
            if weights.size:
                wave = np.cos if j == 1 else np.sin
                angles[:, i, j] += weights @ wave(phases[:len(weights)])
    return np.deg2rad(angles)


def viewing_geometry(angles, direction):
    """Return ICRF pole vectors and east longitudes facing the observer."""
    ra, dec, w = angles.T
    c, s = np.cos(ra), np.sin(ra)
    pole = np.column_stack((c*np.cos(dec), s*np.cos(dec), np.sin(dec)))
    # Ascending node of the body's equator on the ICRF xy plane. W is
    # measured eastward from that node. The observer lies along -direction.
    node = np.column_stack((-s, c, np.zeros_like(ra)))
    axis = np.cross(pole, node)
    x = np.einsum("ij,ij->i", -direction, node)
    y = np.einsum("ij,ij->i", -direction, axis)
    longitude = (np.arctan2(y, x) - w) % (2*np.pi)
    return pole, longitude
