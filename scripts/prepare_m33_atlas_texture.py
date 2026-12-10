"""Prepare additive Triangulum Galaxy light from the registered M33-starless.png."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE_SIZE = (7443, 4284)
CROP = (1200, 320, 6280, 3940)
TEXTURE_SIZE = (960, 684)


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def prepare(source: Path, destination: Path):
    with Image.open(source) as image:
        if image.size != SOURCE_SIZE:
            raise ValueError("M33 registration requires the original 7443 × 4284 field.")
        cropped = image.convert("RGB").resize(TEXTURE_SIZE, Image.Resampling.LANCZOS, box=CROP)
    rgb = np.asarray(cropped, dtype=np.float32)
    height, width = rgb.shape[:2]
    y, x = np.ogrid[:height, :width]
    left, top, right, bottom = CROP
    dx = left + (x + .5) * (right - left) / width - 3750
    dy = top + (y + .5) * (bottom - top) / height - 2080
    angle = np.deg2rad(-31)
    major = dx * np.cos(angle) + dy * np.sin(angle)
    minor = dy * np.cos(angle) - dx * np.sin(angle)
    radius = np.hypot(major / 1880, minor / 930)
    # Sample the sky beyond the blue arms to remove the exposure's color cast.
    sky = np.median(rgb[radius > 1.35], axis=0)
    signal = np.maximum(0, rgb - sky) * (255 / (255 - sky))
    edge = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y))
    fade = smoothstep((1.30 - radius) / .38) * smoothstep(edge / 28)
    output = np.rint(.96 * signal * fade[..., None]).astype(np.uint8)
    Image.fromarray(output).save(destination, format="JPEG", quality=92, subsampling=2, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
