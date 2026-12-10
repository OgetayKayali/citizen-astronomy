"""Prepare additive light from the registered Desktop horsehead-starless.png."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


SOURCE_SIZE = (4758, 3149)
# Source pixel edges (left, top, right, bottom), also used for the sky footprint.
CROP = (1280, 660, 4520, 2780)
TEXTURE_SIZE = (1440, 942)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t*t*(3 - 2*t)


def prepare(source: Path, destination: Path, extended: bool = False) -> None:
    with Image.open(source) as image:
        if image.size != SOURCE_SIZE:
            raise ValueError("Horsehead registration requires the uncropped 4758 × 3149 field.")
        resized = image.convert("RGB").resize(TEXTURE_SIZE, Image.Resampling.LANCZOS, box=CROP)
        rgb = np.asarray(resized, dtype=np.float32) / 255

    height, width = rgb.shape[:2]
    y, x = np.ogrid[:height, :width]
    # Coordinates in an 800-pixel-wide reference view of the original frame.
    left, top, right, bottom = CROP
    u = (left + (x+.5)*(right-left)/width) * 800/SOURCE_SIZE[0]
    v = (top + (y+.5)*(bottom-top)/height) * 800/SOURCE_SIZE[0]
    def region(cx, cy, rx, ry):
        return 1 - smoothstep((np.hypot((u-cx)/rx, (v-cy)/ry) - .55)/.45)

    # Follow IC 434 along its bright rim; the Flame and NGC 2023 have independent halos.
    rim = region(484, 285, 231 if extended else 194, 166 if extended else 135)
    flame = region(354, 348, 104, 104)
    reflection = region(436, 365, 57, 76)
    footprint = np.maximum.reduce((rim, flame, reflection))
    edge = np.minimum(np.minimum(x, width-1-x), np.minimum(y, height-1-y))
    footprint *= smoothstep(edge/65)

    luminance = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    diffuse = gaussian_filter(luminance, 4)
    weak = 1 - smoothstep((diffuse - .17)/.22)
    black = .086 + (.019 if extended else .047)*weak
    level = .94 * np.maximum(0, (luminance-black)/(1-black)) ** (1.12 + (.08 if extended else .24)*weak)
    # Keep the dark notch by applying the tone curve to each pixel. Smoothing
    # affects only the faint background gate, never the silhouette itself.
    gate = smoothstep((diffuse - (.092 if extended else .114))/.14)
    color = luminance[..., None] + .96*(rgb-luminance[..., None])
    light = color*(level*footprint*gate/np.maximum(luminance, 1.e-5))[..., None]
    Image.fromarray(np.rint(255*np.clip(light, 0, 1)).astype(np.uint8)).save(
        destination, format="JPEG", quality=95, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extended", action="store_true", help="Show more of the faint IC 434 emission.")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.extended)
