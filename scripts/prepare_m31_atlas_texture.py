"""Prepare additive Andromeda light from the uncropped M31-Andromeda-starless.png."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


SOURCE_SIZE = (2635, 1555)
TEXTURE_SIZE = (1680, 652)


def source_transform():
    # Align the long side of the texture with the spiral disk. Leave extra room
    # on the M110 side. Coefficients map output pixel edges into the source PNG.
    theta = math.radians(-16.4)
    c, s = math.cos(theta), math.sin(theta)
    scale_x, scale_y = 2960 / TEXTURE_SIZE[0], 1150 / TEXTURE_SIZE[1]
    return (c * scale_x, -s * scale_y, 1338 - 1480*c + 480*s,
            s * scale_x, c * scale_y, 764 - 1480*s - 480*c)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t*t*(3 - 2*t)


def prepare(source: Path, destination: Path, extended: bool = False):
    width, height = TEXTURE_SIZE
    transform = source_transform()
    with Image.open(source) as image:
        if image.size != SOURCE_SIZE:
            raise ValueError("M31 registration requires the original 2635 × 1555 field.")
        # Resample at double size before reducing to the atlas texture.
        a, b, c, d, e, f = transform
        aligned = image.convert("RGB").transform(
            (2*width, 2*height), Image.Transform.AFFINE, (a/2, b/2, c, d/2, e/2, f),
            resample=Image.Resampling.BICUBIC)
        rgb = np.asarray(aligned.resize(TEXTURE_SIZE, Image.Resampling.LANCZOS), dtype=np.float32) / 255

    y, x = np.ogrid[:height, :width]
    x, y = x + .5, y + .5
    sx, sy = a*x + b*y + c, d*x + e*y + f
    major, minor = x*2960/width - 1480, y*1150/height - 480
    radius = np.hypot(major / 1450, minor / 450)
    disk = smoothstep((1.17 - radius)/.44) if extended else smoothstep((1.03 - radius)/.40)
    # M110 sits beyond the main disk. Feather its own halo independently.
    satellite = smoothstep((1.0 - np.hypot((sx-1507)/190, (sy-1198)/177))/.54)
    edge = np.minimum.reduce((sx, SOURCE_SIZE[0]-sx, sy, SOURCE_SIZE[1]-sy))
    footprint = np.maximum(disk, satellite) * smoothstep(edge/170)
    output_edge = np.minimum(np.minimum(x, width-x), np.minimum(y, height-y))
    footprint *= smoothstep(output_edge/40)

    luminance = rgb @ np.array([.2126, .7152, .0722], np.float32)
    diffuse = gaussian_filter(luminance, 3)
    # Restrict the alternative stretch to the low surface brightness disk.
    faint = 1 - smoothstep((diffuse - .14)/.26)
    black = (.066 if not extended else .066 - .014*faint)
    exponent = 1.07 + (.27 if not extended else -.04)*faint
    level = .94 * np.maximum(0, (luminance-black)/(1-black)) ** exponent
    background = smoothstep((diffuse - (.065 if extended else .079)) / (.071 if extended else .105))
    color = luminance[..., None] + .94*(rgb-luminance[..., None])
    emission = color * (level * footprint * background / np.maximum(luminance, 1.e-5))[..., None]
    texture = Image.fromarray(np.rint(255*np.clip(emission, 0, 1)).astype(np.uint8))
    texture.save(destination, format="JPEG", quality=95, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extended", action="store_true", help="Retain more of the faint outer disk.")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.extended)
