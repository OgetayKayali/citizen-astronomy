"""Local sky orientation for inertial chart coordinates and apparent vectors."""
from datetime import UTC, datetime
from functools import lru_cache
import math
import warnings

import erfa
import numpy as np


@lru_cache(maxsize=1)
def timescale():
    from skyfield.api import load
    return load.timescale(builtin=True)


@lru_cache(maxsize=32)
def _orientation(hour):
    # Earth's spin is evaluated per frame. Slower terms are effectively
    # constant over an hour, including the tabulated UT1-UTC correction.
    utc = datetime.fromtimestamp(hour * 3600 + 1800, UTC)
    jd = (hour + .5) / 24
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", erfa.ErfaWarning)
        tai = erfa.utctai(2440587.5, jd)
        tt = erfa.taitt(*tai)
        celestial = erfa.c2i06a(*tt)
        velocity = erfa.epv00(*tt)[1]["v"] / 173.1446326846693
    # Avoid applying extrapolated Delta T centuries away from the IERS table.
    dut1 = float(timescale().from_datetime(utc).dut1) if 2020 <= utc.year <= 2040 else 0.
    return celestial, dut1, velocity


def horizon_matrix(utc, lat, lon, *, center=None):
    """Rotate GCRS to local east, north, up. Polar motion is neglected.

    For an ICRS catalog use a rigid tangent-field aberration correction about
    the viewing axis. This preserves inverse projection and GPU rotations.
    """
    seconds = utc.timestamp()
    celestial, dut1, velocity = _orientation(math.floor(seconds / 3600))
    phi = math.radians(lat)
    angle = erfa.era00(2440587.5, (seconds + dut1) / 86400.) + math.radians(lon)
    c, s = math.cos(angle), math.sin(angle)
    cp, sp = math.cos(phi), math.sin(phi)
    rotation = np.array(((-s, c, 0.), (-sp*c, -sp*s, cp), (cp*c, cp*s, sp))) @ celestial
    if center is not None:
        # First order displacement v/c minus its radial component.
        axis = rotation.T @ center
        delta = np.outer(velocity, axis) - np.outer(axis, velocity)
        rotation = rotation @ (np.eye(3) + delta + .5 * (delta @ delta))
    return rotation
