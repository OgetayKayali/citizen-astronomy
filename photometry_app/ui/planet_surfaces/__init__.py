"""North-up, orthographic planet disks for Sky Atlas."""
from dataclasses import replace
from functools import lru_cache
import math

import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter

from . import maps, saturn


def disk_image(name: str, diameter: int, subobserver_lat: float, phase_angle: float,
               sun_angle: float, rotation: float, polar_ratio: float, color: str,
               *, use_map: bool = True, shadows=()) -> QImage:
    """Return the disk in pixels, with 2.3× padding for Saturn's rings.

    Angles are radians. The Sun's direction is clockwise from planetary north,
    phase is zero at full illumination, and positive latitude shows the north pole.
    Rotation is the sub-observer east longitude. Unmapped bodies get the
    supplied solid albedo. The caller rotates the image
    for the projected pole angle and sets its angular size.
    """
    if diameter < 1:
        return QImage()
    # One step moves features by less than a pixel at the globe's equator.
    # Quantize the ring opening more finely since the rings extend beyond it.
    steps = max(64, diameter * 4)

    def quantize(angle, n=steps):
        return (round(angle * (n / math.tau)) % n) * (math.tau / n)

    if shadows:
        # Coordinates are in equatorial radii. A 1/16-pixel grid prevents
        # infinitesimal shadow motion from invalidating the whole disk every frame.
        def subpixel(value):
            return round(value * diameter * 8) / (diameter * 8)

        shadows = tuple(replace(s, x=subpixel(s.x), y=subpixel(s.y), penumbra=subpixel(s.penumbra))
                        for s in shadows)

    image = _render(
        name, diameter, quantize(subobserver_lat, steps * 3 if name == "Saturn" else steps),
        quantize(phase_angle), quantize(sun_angle), quantize(rotation),
        polar_ratio, color, use_map, shadows,
    )
    # Share the raster until a caller modifies its own QImage.
    return QImage(image)


@lru_cache(maxsize=12)
def _render(name, diameter, latitude, phase, angle, rotation, ratio, color, use_map, shadows):
    ringed = name == "Saturn"
    width = round(2.3 * diameter) if ringed else diameter
    pad = (width - diameter) // 2
    size = width - 2*pad
    axis = (2*np.arange(size, dtype=np.float32) + 1 - size) / diameter
    s, c = math.sin(latitude), math.cos(latitude)
    # Apparent minor radius of an oblate spheroid. Stretch the projected
    # ellipse to a circle, then rotate back into body-fixed coordinates.
    minor = math.hypot(s, ratio*c)
    x, up = np.meshgrid(axis, -axis / minor)
    r2 = x*x + up*up
    depth = np.sqrt(np.maximum(0, 1 - r2))
    north = (ratio*c*up + s*depth) / minor
    front = (ratio*c*depth - s*up) / minor
    alpha = np.clip(.5 + (.5*diameter)*(1 - np.sqrt(r2)), 0, 1)

    # Rotate the Sun into the same frame. The polar normal component needs
    # the reciprocal of the polar radius for an oblate globe.
    sx = math.sin(phase)*math.sin(angle)
    sy = math.sin(phase)*math.cos(angle)
    sz = math.cos(phase)
    sn, sf = c*sy + s*sz, c*sz - s*sy
    norm = np.sqrt(1 + (1/ratio**2 - 1)*north*north)
    incidence = (sx*x + (sn/ratio)*north + sf*front) / norm
    emission = depth * (minor/ratio) / norm
    light = np.maximum(0, incidence)**.32 * (.74 + .26*emission)

    if shadows and sz > 0:
        # Project each visible surface pixel onto the same sky plane along
        # the Sun vector. Distance perpendicular to that ray naturally
        # foreshortens the footprint near the limb on an oblate planet.
        z = (ratio*s*north + c*front) / sz
        plane_x, plane_y = x - z*sx, up*minor - z*sy
        for cast in shadows:
            dx, dy = plane_x - cast.x, plane_y - cast.y
            d = np.sqrt(np.maximum(0, dx*dx + dy*dy - (dx*sx + dy*sy)**2))
            # Approximate the penumbra with a linear edge, at least one
            # pixel wide. Small moons may cover only part of the Sun.
            edge = max(1/diameter, cast.penumbra)
            cover = min(1., (cast.radius/edge)**2)
            light *= 1 - cover*np.clip(.5 + (cast.radius - d)/(2*edge), 0, 1)

    if ringed and abs(sn) > 1e-5:
        # Project the visible surface toward the Sun onto the ring plane.
        t = (-ratio/sn) * north
        shadow = (t > 0) & (t < 3.3)
        radius = np.hypot(x[shadow] + sx*t[shadow], front[shadow] + sf*t[shadow])
        light[shadow] *= 1 - .7*_sample_rings(radius, 1/(diameter*abs(sn)))[..., 3]

    rgb = maps.sample(name, x, north, front, rotation, ratio, diameter) if use_map else None
    if rgb is None:
        rgb = np.array(QColor(color).getRgbF()[:3], dtype=np.float32)
    # The unlit side remains opaque to the background star field.
    globe = np.empty((size, size, 4), dtype=np.uint8)
    globe[..., :3] = np.clip(rgb * (255*light*alpha)[..., None] + .5, 0, 255)
    globe[..., 3] = 255*alpha + .5
    if not ringed:
        return _image(globe)

    result = QImage(width, width, QImage.Format.Format_RGBA8888_Premultiplied)
    result.fill(0)
    painter = QPainter(result)
    try:
        painter.drawImage(pad, pad, _image(globe))
        if abs(s) > 1e-5:
            # Draw the far half beneath the globe and the near half over it.
            # When the north pole faces us, the lower half is near.
            layer = _ring_layer(width, diameter, s, ratio, sx, sn, sf)
            start = (width - layer.height()) // 2
            split = layer.height() // 2
            mode = QPainter.CompositionMode
            for y, height, near in ((0, split, s < 0), (split, layer.height() - split, s > 0)):
                painter.setCompositionMode(mode.CompositionMode_SourceOver if near
                                           else mode.CompositionMode_DestinationOver)
                painter.drawImage(0, start + y, layer, 0, y, width, height)
    finally:
        painter.end()
    return result


def _image(rgba):
    h, w = rgba.shape[:2]
    return QImage(rgba.data, w, h, rgba.strides[0],
                  QImage.Format.Format_RGBA8888_Premultiplied).copy()


_RING_SAMPLES = 4096  # samples per equatorial radius


@lru_cache(maxsize=1)
def _integrated_profile():
    """Integrate premultiplied ring colors once for radial pixel filtering."""
    radius = np.arange(math.ceil(2.3*_RING_SAMPLES), dtype=np.float32) / _RING_SAMPLES
    profile = saturn.rings(radius)
    profile[:, :3] *= profile[:, 3:]
    return np.cumsum(profile, axis=0)


def _sample_rings(radius, half):
    """Average the ring profile across the radial extent of a pixel."""
    table = _integrated_profile()
    lo = np.maximum(0, (radius - half)*_RING_SAMPLES).astype(np.int32)
    hi = np.maximum(lo + 1, ((radius + half)*_RING_SAMPLES).astype(np.int32))
    total = table[np.minimum(hi, len(table)-1)] - table[np.minimum(lo, len(table)-1)]
    return total / (hi - lo).astype(np.float32)[..., None]


@lru_cache(maxsize=1)
def _ring_layer(width, diameter, s, ratio, sx, sn, sf):
    """Reuse the projected rings as the globe turns beneath them."""
    # Restrict work to the rows containing the projected ring ellipse.
    opening = max(abs(s), 1/diameter)
    start = max(0, math.floor(width*(1 - opening)/2 - .5))
    stop = width - start
    axis = (2*np.arange(width, dtype=np.float32) + 1 - width) / diameter
    # The ellipse and radial filtering are symmetric in both axes.
    mid = width // 2
    x = axis[None, mid:]
    z = axis[mid:stop, None] / opening
    radius = np.sqrt(x*x + z*z)
    half = np.sqrt(x*x + (z/opening)**2) / np.maximum(radius, 1e-6) / diameter
    quadrant = _sample_rings(radius, half)
    quadrant *= abs(s)/opening
    rings = np.empty((stop-start, width, 4), dtype=np.float32)
    rings[mid-start:, mid:] = quadrant
    rings[mid-start:, :mid] = quadrant[:, width % 2:][:, ::-1]
    rings[:mid-start] = rings[mid-start + width % 2:][::-1]

    # The shadow of the planet breaks the symmetry. Test whether a ray
    # from a ring particle toward the Sun intersects the oblate globe.
    x = axis[None, :]
    z = axis[start:stop, None] / math.copysign(opening, s)
    dot = sx*x + sf*z
    closest2 = x*x + z*z - np.minimum(dot, 0)**2 / (1 + (1/ratio**2 - 1)*sn*sn)
    shadow = np.clip(.5 + (closest2 - 1) * (.25*diameter), 0, 1)
    brightness = (.68 + .32*math.sqrt(abs(sn))) if s*sn >= 0 else .27
    rings[..., :3] *= (brightness*(.10 + .90*shadow))[..., None]

    return _image(np.clip(rings*255 + .5, 0, 255).astype(np.uint8))
