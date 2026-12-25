"""Fixed reference views of the mission data, independent of the atlas clock."""
from functools import lru_cache
import math

from PySide6.QtGui import QImage

from photometry_app.core.sky_atlas_bodies import Body
from . import disk_image, maps


# East longitude and planetocentric latitude in degrees. Favor observed regions,
# e.g. the south polar terrain imaged during Voyager 2's Uranus encounter.
CENTERS = {
    199: (-160, 0), 299: (150, 0), 499: (-62, -10), 599: (-75, 1),
    699: (40, 24), 799: (170, 54), 899: (65, -23),
    401: (-25, 12), 402: (0, 0),
    501: (105, -12), 502: (92, -10), 503: (-140, 15), 504: (-55, 12),
    601: (-112, 3), 602: (40, -50), 603: (-125, 5), 604: (72, 0),
    605: (-115, -15), 606: (155, -24), 608: (-160, 10),
    701: (-33, -71), 702: (-40, -71), 703: (-15, -73), 704: (28, -65),
    705: (18, -85), 801: (-15, -68),
    999: (175, 48), 901: (-5, 52), 2000001: (-105, 10), 2000004: (-25, -8),
}


@lru_cache(maxsize=5)
def _flyby(name):
    spec = maps.flyby_photo(name)
    image = QImage.fromData(maps.photo_bytes(name))
    if not image.isNull() and spec and "crops" in spec:
        return image.copy(*spec["crops"][name])
    return image


def reference_image(body: Body, diameter: int) -> QImage:
    if body.id not in CENTERS:
        return QImage(_flyby(body.name)) if maps.flyby_photo(body.name) else QImage()
    lon, lat = CENTERS[body.id]
    return disk_image(body.name, diameter, math.radians(lat), 0., 0.,
                      math.radians(lon), body.polar_ratio, body.color)
