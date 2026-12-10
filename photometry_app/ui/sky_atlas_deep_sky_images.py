"""Registered texture footprints, clockwise from the top-left image edge (ICRS)."""
from dataclasses import dataclass

from photometry_app.core import sky_atlas_m42_texture as orion


@dataclass(frozen=True)
class DeepSkyImage:
    filename: str
    corners: tuple[tuple[float, float], ...]
    # A packed texture has a logical sky frame and pairs of destination/source rects.
    frame_size: tuple[int, int] | None = None
    patches: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()


_HORSEHEAD = DeepSkyImage("horsehead.jpg", (
    # Cropped field edges from the TAN fit to 523 Tycho-2 stars (1.03 arcsec median residual).
    (84.113261, -1.270747), (84.378515, -4.060786),
    (86.208120, -3.886029), (85.939050, -1.096200)))

_LAGOON = DeepSkyImage("m8_lagoon.jpg", (
    # Cropped TAN field fitted to 1,641 Tycho-2 matches (2.19 arcsec median residual).
    (272.359107, -25.069695), (272.132903, -22.413504),
    (270.023595, -22.549190), (270.205455, -25.208676)))

DEEP_SKY_IMAGES = {
    ("Messier", "M8"): _LAGOON,
    ("Messier", "M20"): _LAGOON,
    # Native 512-pixel crop of the stars-only layer on the Lagoon plate solution.
    ("Messier", "M21"): DeepSkyImage("m21_cluster.jpg", (
        (271.310525, -22.691598), (271.276560, -22.250093),
        (270.799453, -22.280706), (270.831781, -22.722331))),
    ("Barnard", "Barnard 33"): _HORSEHEAD,
    ("NGC", "NGC 2024"): _HORSEHEAD,
    # TAN fit to 395 Tycho-2 stars, 1.16 arcsec median residual. Corners include
    # the rotation and crop used by prepare_m31_atlas_texture.py.
    ("Messier", "M31"): DeepSkyImage("m31_andromeda.jpg", (
        (9.755614, 39.336318), (13.007075, 42.375882),
        (11.409535, 43.342443), (8.185729, 40.258661))),
    # Cropped TAN field fitted to 132 Tycho-2 stars, 0.44 arcsec median residual.
    ("Messier", "M33"): DeepSkyImage("m33_triangulum.jpg", (
        (22.801746, 31.358012), (22.953204, 29.900097),
        (24.152779, 29.986713), (24.019438, 31.445937))),
    # TAN fit to 353 Tycho-2 stars, 0.85 arcsec median residual.
    ("Messier", "M42"): DeepSkyImage("m42_nebula.jpg", (
        (85.152469, -7.380929), (84.918633, -3.765747),
        (82.376735, -3.923142), (82.595420, -7.539054)),
        orion.FRAME_SIZE, (
            ((0, 0, *orion.FRAME_SIZE), (0, 0, *orion.DUST_SIZE)),
            (orion.CORE_RECT, (0, orion.CORE_STRIP_Y, *orion.CORE_RECT[2:])),
        )),
}

IMAGE_CATALOGS = frozenset(catalog for catalog, _ in DEEP_SKY_IMAGES)
