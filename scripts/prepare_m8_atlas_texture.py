"""Prepare the Lagoon and Trifid field from M8-Lagoon-Nebula-starless.png."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


SOURCE_SIZE = (6204, 4117)
CROP = (1200, 1120, 4280, 3380)  # Registered source pixel edges, left/top/right/bottom.
TEXTURE_SIZE = (960, 704)


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def field_radii(width, height):
    left, top, right, bottom = CROP
    y, x = np.ogrid[:height, :width]
    u = (left + (x + .5) * (right-left)/width) * 800/SOURCE_SIZE[0]
    v = (top + (y + .5) * (bottom-top)/height) * 800/SOURCE_SIZE[0]
    # The Lagoon's rim curves east at its southern end. The Trifid has a
    # separate blue reflection lobe alongside the brighter emission core.
    lagoon = np.hypot((u - 282 - .12*(v-318))/102, (v-306)/140)
    trifid = np.hypot((u-480)/54, (v-356)/52)
    return lagoon, trifid


def sky_background(image):
    # Estimate the changing color of the Galactic background from surrounding
    # sky on a coarse grid. Keep both nebulae out of the background samples.
    size = (120, 88)
    samples = np.asarray(image.resize(size, Image.Resampling.BOX), dtype=np.float32)
    lagoon, trifid = field_radii(*size)
    weight = smoothstep((np.minimum(lagoon, trifid) - .84)/.30)
    norm = gaussian_filter(weight, 10)
    sky = gaussian_filter(samples * weight[..., None], (10, 10, 0)) / norm[..., None]
    small = Image.fromarray(np.rint(sky).astype(np.uint8))
    return np.asarray(small.resize(image.size, Image.Resampling.BICUBIC), dtype=np.float32)


def prepare(source: Path, destination: Path):
    with Image.open(source) as original:
        if original.size != SOURCE_SIZE:
            raise ValueError("Lagoon registration requires the original 6204 × 4117 field.")
        image = original.convert("RGB").resize(TEXTURE_SIZE, Image.Resampling.LANCZOS, box=CROP)
    rgb = np.asarray(image, dtype=np.float32)
    background = sky_background(image)
    light = np.maximum(0, (rgb - .86*background)/(255 - .86*background))
    luminance = light @ np.array([.2126, .7152, .0722], dtype=np.float32)
    diffuse = gaussian_filter(luminance, 2.5)
    lagoon, trifid = field_radii(*TEXTURE_SIZE)
    footprint = 1 - smoothstep((np.minimum(lagoon, trifid) - .67)/.48)
    h, w = luminance.shape
    y, x = np.ogrid[:h, :w]
    edge = np.minimum(np.minimum(x, w-1-x), np.minimum(y, h-1-y))
    gain = .96 * np.maximum(luminance, 0)**.15 * smoothstep((diffuse-.025)/.12)
    emission = light * (gain * footprint * smoothstep(edge/32))[..., None]
    Image.fromarray(np.rint(255*np.clip(emission, 0, 1)).astype(np.uint8)).save(
        destination, format="JPEG", quality=92, subsampling=2, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
