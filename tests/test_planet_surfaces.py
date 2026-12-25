import math

import numpy as np
import pytest
from PySide6.QtGui import QColor

from photometry_app.ui.planet_surfaces import disk_image


def _pixels(name="Hyperion", diameter=121, lat=0., phase=0., angle=0., ratio=1.):
    image = disk_image(name, diameter, lat, phase, angle, .1, ratio, "#d59745")
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.width(), 4,
    ).copy()


@pytest.mark.parametrize("name", [
    "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Ganymede",
])
@pytest.mark.parametrize("diameter", [1, 7, 64])
def test_each_disk_has_an_opaque_center_and_transparent_background(name, diameter):
    image = _pixels(name, diameter, lat=.33, phase=.2)
    width = round(2.3*diameter) if name == "Saturn" else diameter
    assert image.shape == (width, width, 4)
    assert np.all(image[..., :3] <= image[..., 3:])
    if diameter > 1:
        assert image[0, 0, 3] == 0
        assert image[width//2, width//2, 3] == 255
        assert np.any((image[..., 3] > 0) & (image[..., 3] < 255))
    assert image[..., 3].max() > 0


def test_unmapped_satellite_color_limb_and_opaque_night_side():
    full = _pixels()
    assert tuple(full[60, 60]) == (213, 151, 69, 255)
    assert 0 < full[60, 118, 0] < full[60, 60, 0]
    dark = _pixels(phase=math.pi)
    np.testing.assert_array_equal(dark[..., 3], full[..., 3])
    assert dark[..., :3].max() == 0


@pytest.mark.parametrize("angle,day,night", [
    (0., (20, 60), (100, 60)),
    (math.pi/2, (60, 100), (60, 20)),
    (math.pi, (100, 60), (20, 60)),
    (-math.pi/2, (60, 20), (60, 100)),
])
def test_half_lit_disk_follows_clockwise_sun_angle(angle, day, night):
    image = _pixels("Venus", phase=math.pi/2, angle=angle)
    assert image[day][0] > 100
    assert tuple(image[night]) == (0, 0, 0, 255)


def test_apparent_flattening_depends_on_latitude():
    for lat in (0., .55, math.pi/2):
        image = _pixels("Jupiter", lat=lat, ratio=.93)
        axis = image.shape[0]//2
        expected = math.hypot(math.sin(lat), .93*math.cos(lat))
        assert image[:, axis, 3].sum()/255 == pytest.approx(121*expected, abs=1)
        assert image[axis, :, 3].sum()/255 == pytest.approx(121, abs=1)


@pytest.mark.parametrize("sign", [1, -1])
def test_saturn_ring_gap_and_occlusion_reverse_across_the_equator(sign):
    # A backlit planet makes it easy to tell which arc lies over the disk.
    image = _pixels("Saturn", 200, lat=sign*math.asin(.4), phase=math.pi, ratio=.902)
    mid = len(image)//2
    assert image[mid, mid + 177, 3] > 190  # dense B ring
    assert image[mid, mid + 198, 3] < 35   # Cassini Division
    assert image[mid, mid + 212, 3] > 110  # A ring
    assert image[mid + sign*71, mid, 0] > 0
    assert tuple(image[mid - sign*71, mid]) == (0, 0, 0, 255)
    # Edge-on rings disappear without drawing a spurious line.
    edge = _pixels("Saturn", 200, lat=0, ratio=.902)
    assert not edge[:, :mid-100].any()


def test_disk_cache_quantizes_angles_and_detaches_mutations():
    def disk(rotation):
        return disk_image("Jupiter", 114, 0, .04, 0., rotation, .935, "#ffffff")

    first = disk(0.)
    almost = disk(math.tau + 1e-6)
    assert first.cacheKey() == almost.cacheKey()
    first.fill(QColor("magenta"))
    assert disk(0.).cacheKey() == almost.cacheKey() != first.cacheKey()
    assert disk(math.pi) != almost
