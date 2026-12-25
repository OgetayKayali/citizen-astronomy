"""Sample the bundled cylindrical mission maps, with east to the right."""
from datetime import UTC, datetime
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


DATA = Path(__file__).resolve().parents[2] / "data"
LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _manifest():
    try:
        return json.loads((DATA / "sky_atlas_maps.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        LOG.warning("Atlas surface catalog unavailable", exc_info=True)
        return {}


def catalog():
    return _manifest().get("maps", {})


def flyby_photo(name):
    if name == "Hyperion":
        return _manifest().get("hyperion_photo")
    family = _manifest().get("pluto_moons_photo", {})
    return family if name in family.get("crops", {}) else None


@lru_cache(maxsize=1)
def _storm_offsets():
    data = catalog().get("Jupiter", {}).get("red_spot")
    if not data:
        return ()
    # Observations are less than half a turn apart. Unwrap across 360°
    # before interpolating, retaining the archived storm as the zero point.
    dates, west, _ = zip(*data["observations"])
    times = [datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp() for d in dates]
    offsets = np.unwrap(np.deg2rad(west)) - math.radians(data["cassini_west_deg"])
    return times, offsets


def jupiter_cloud_offset(emission_time):
    """Return the map offset in radians and whether a drift estimate applies.

    Advancing a feature west requires sampling farther east in the old map.
    Limit a linear extension of the last interval to one more observing season.
    Hold the endpoint registration outside coverage to avoid a sudden jump.
    """
    curve = _storm_offsets()
    if not curve or emission_time is None:
        return 0., False
    times, offsets = curve
    if emission_time <= times[-1]:
        return float(np.interp(emission_time, times, offsets)), emission_time >= times[0]
    rate = (offsets[-1] - offsets[-2]) / (times[-1] - times[-2])
    elapsed = emission_time - times[-1]
    limit = 548 * 86400
    return float(offsets[-1] + rate * min(elapsed, limit)), elapsed <= limit


def _read(spec):
    data = (DATA / spec["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Image checksum mismatch")
    return data


def photo_bytes(name):
    spec = flyby_photo(name)
    if spec:
        try:
            return _read(spec)
        except (OSError, KeyError, ValueError):
            LOG.warning("Flyby photo unavailable for %s", name, exc_info=True)
    return b""


def _coverage_rgb(image, spec):
    """Preserve measured pixels. Fill no-data areas with a flat local color."""
    if image.mode != "RGBA" and not spec.get("black_nodata"):
        return image.convert("RGB")
    pixels = np.asarray(image.convert("RGBA"))
    valid = pixels[:, :, 3] > 0
    if spec.get("black_nodata"):
        valid &= pixels[:, :, :3].max(axis=2) > 12
    rgb = pixels[:, :, :3].copy()
    if valid.all():
        return Image.fromarray(rgb)
    # Unseen terrain gets the map's mean tone. For atmospheric mosaics,
    # interpolate only the latitude-band means across unobserved latitudes.
    # No patch from a different longitude or hemisphere is repeated.
    if not valid.any():
        raise ValueError("Empty surface map")
    if spec.get("clouds"):
        count = valid.sum(axis=1)
        rows = np.flatnonzero(count)
        sums = np.sum(rgb, axis=1, where=valid[..., None], dtype=np.float64)
        for channel in range(3):
            tone = np.interp(np.arange(image.height), rows, sums[rows, channel] / count[rows])
            np.copyto(rgb[..., channel], tone[:, None].astype(np.uint8), where=~valid)
    else:
        rgb[~valid] = rgb[valid].mean(axis=0).round()
    return Image.fromarray(rgb)


@lru_cache(maxsize=32)
def _pyramid(name):
    return _decode(name, compact=True)


@lru_cache(maxsize=3)
def _moon_detail(name):
    # Only retain full satellite maps for recently inspected disks.
    return _decode(name, compact=False)


def _decode(name, *, compact):
    spec = catalog().get(name)
    if spec is None:
        return ()
    try:
        data = _read(spec)
        with Image.open(BytesIO(data)) as source:
            if source.width != 2*source.height:
                raise ValueError("Invalid cylindrical projection dimensions")
            image = _coverage_rgb(source, spec)
        # Satellites span only a few pixels at the atlas's closest zoom.
        if compact and spec.get("satellite"):
            image.thumbnail((256, 128), Image.Resampling.BOX)
        levels = []
        while True:
            # Duplicate one column at each side for bilinear filtering across
            # the seam. The latitude boundaries are clamped, never wrapped.
            frame = np.pad(np.asarray(image), ((0, 0), (1, 1), (0, 0)), mode="wrap")
            frame.flags.writeable = False
            levels.append(frame)
            if image.width <= 48:
                return tuple(levels)
            image = image.reduce(2)
    except (OSError, KeyError, ValueError):
        LOG.warning("Could not use %s map, displaying a plain disk", name, exc_info=True)
        return ()


def warm_maps(names):
    """Decode and reduce once on the atlas worker, before the first close view."""
    for name in names:
        if name in catalog():
            _pyramid(name)


def sample(name, x, north, front, longitude, ratio, diameter):
    spec = catalog().get(name)
    if not spec:
        return None
    detailed = diameter > 80 and spec.get("satellite")
    levels = _moon_detail(name) if detailed else _pyramid(name)
    if not levels:
        return None
    level = levels[0]
    for smaller in levels[1:]:
        if smaller.shape[1] - 2 < diameter * 2.25:
            break
        level = smaller
    height, width = level.shape[0], level.shape[1] - 2
    # 'north' is the normalized polar coordinate on an ellipsoid. Convert
    # to radial latitude for planetocentric maps, surface normal for graphic.
    radial = np.hypot(x, front)
    factor = 1 / ratio if spec["latitude"] == "planetographic" else ratio
    lat = np.arctan2(north * factor, radial)
    lon = np.arctan2(x, front) + (longitude - math.radians(spec["left_east_deg"]))
    column = np.remainder(lon / math.tau, 1.) * width + .5
    row = (.5 - lat / math.pi) * height - .5
    coords = np.stack((row, column))
    result = np.empty(x.shape + (3,), dtype=np.float32)
    for i in range(3):
        map_coordinates(level[..., i], coords, output=result[..., i], order=1, mode="nearest",
                        prefilter=False)
    return result * np.float32(1 / 255.)
