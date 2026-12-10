"""Prepare M21 from the stars-only layer of the registered Lagoon photograph."""
import argparse
from pathlib import Path
import sqlite3

import numpy as np
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import gaussian_filter


SOURCE_SIZE = (6204, 4117)
CROP = (4024, 2020, 4536, 2532)
# Original zero-based pixel centers to tangent-plane arcseconds, from the M8 plate fit.
PLATE = np.array([[-.21256408926, -3.10684615501, 8410.55885582],
                  [3.10838277389, -.21322164720, -5997.63215066]])


def catalog_pixels(catalog_dir):
    positions = []
    for filename in ("hipparcos_vmag_le_12p0.field.sqlite", "tycho2_vmag_le_12p5.field.sqlite"):
        path = (catalog_dir / filename).resolve()
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            positions.extend(db.execute("SELECT ra, dec FROM stars WHERE band BETWEEN -23 AND -22 "
                                        "AND ra BETWEEN 270.7 AND 271.4 AND dec BETWEEN -22.8 AND -22.2"))
    gaia = np.load(catalog_dir / "gaia_dr3_vmag_le_13p0.npy", mmap_mode="r", allow_pickle=False)
    ra, dec = gaia["ra_deg"], gaia["dec_deg"]
    nearby = (ra > 270.7) & (ra < 271.4) & (dec > -22.8) & (dec < -22.2)
    positions.extend(zip(ra[nearby], dec[nearby]))
    plane = WCS(naxis=2)
    plane.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    plane.wcs.crval = [270.925, -24.38]
    plane.wcs.crpix = [1, 1]
    tangent = plane.all_world2pix(np.asarray(positions), 0) * 3600
    return (tangent - PLATE[:, 2]) @ np.linalg.inv(PLATE[:, :2]).T - CROP[:2]


def prepare(source: Path, destination: Path, catalog_dir: Path):
    with Image.open(source) as stars:
        if stars.size != SOURCE_SIZE:
            raise ValueError("M21 requires the uncropped 6204 × 4117 Lagoon stars layer.")
        rgb = np.asarray(stars.crop(CROP).convert("RGB"), dtype=np.float32)
    lum = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    peaks = gaussian_filter(lum, 1)
    local_y, local_x = np.ogrid[-8:9, -8:9]
    radius = np.hypot(local_x, local_y)
    # Cap each matched photographic core at its local wing brightness. Keep
    # the broader halo and let the existing atlas sprite provide the peak.
    attenuation = np.ones_like(lum)
    matched = set()
    for px, py in catalog_pixels(catalog_dir):
        x, y = round(px), round(py)
        if not (11 <= x < lum.shape[1]-11 and 11 <= y < lum.shape[0]-11):
            continue
        nearby = peaks[y-2:y+3, x-2:x+3]
        iy, ix = np.unravel_index(nearby.argmax(), nearby.shape)
        y, x = y + int(iy) - 2, x + int(ix) - 2
        if nearby.max() < 10 or (x, y) in matched:
            continue
        matched.add((x, y))
        patch = lum[y-8:y+9, x-8:x+9]
        cap = np.median(patch[(radius >= 4) & (radius < 6)])
        core = np.clip(1 - radius/6, 0, 1)
        weight = 1 - core*(1 - np.minimum(1, cap/np.maximum(patch, 1)))
        area = attenuation[y-8:y+9, x-8:x+9]
        np.minimum(area, weight, out=area)

    y, x = np.ogrid[:lum.shape[0], :lum.shape[1]]
    # Center the feather on the photographed concentration, including its eastern members.
    r = np.hypot((x-250)/246, (y-245)/236)
    fade = np.clip((1-r)/.47, 0, 1)
    fade = fade*fade*(3-2*fade)
    # Suppress the dense unresolved background that would otherwise reveal the crop.
    contrast = np.clip(lum / 125, 0, 1)**.85
    light = np.maximum(rgb - 4, 0) * (attenuation * fade * contrast)[..., None]
    # Retain the blue-white cluster stars while moderating the field's red speckle.
    light = .78*light + .22*(light @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    image = Image.fromarray(np.rint(light).astype(np.uint8))
    image.resize((352, 352), Image.Resampling.LANCZOS).save(
        destination, format="JPEG", quality=94, subsampling=2, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--catalog-dir", type=Path, default=Path(__file__).resolve().parents[1] / "sky-atlas")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.catalog_dir)
