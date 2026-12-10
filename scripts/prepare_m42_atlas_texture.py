"""Prepare the registered 4191 x 2940 starless Orion field for Sky Atlas."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photometry_app.core.sky_atlas_m42_texture import FRAME_SIZE, pack_m42_light


def smoothstep(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def tone_color(rgb, luminance, *, black, exponent, gain, saturation):
    level = np.maximum(0, (luminance - black) / (1 - black)) ** exponent
    color = luminance[..., None] + saturation * (rgb - luminance[..., None])
    color *= (gain * level / np.maximum(luminance, 1e-5))[..., None]
    return np.clip(color, 0, 1)


def prepare(source: Path, destination: Path, style: str = "hybrid") -> None:
    with Image.open(source) as original:
        if original.size != (4191, 2940):
            raise ValueError("The atlas registration requires the original, uncropped Orion field.")
        image = original.convert("RGB").resize(FRAME_SIZE, Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.float32) / 255
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    diffuse = gaussian_filter(luminance, 6.0)
    # Feather around the Trapezium and Running Man, with a longer western dust wing.
    y, x = np.ogrid[0:1:1437j, 0:1:2048j]
    radius = np.hypot((x - 0.53) / 0.52, (y - 0.48) / 0.54)
    edge = np.minimum(np.minimum(x, 1 - x) / .13, np.minimum(y, 1 - y) / .15)
    feather = smoothstep(edge)
    if style != "extended":
        alpha = smoothstep((1.00 - radius) / .55) * smoothstep((diffuse - .13) / .34) * feather
        color = tone_color(rgb, luminance, black=.10, exponent=1.38, gain=.83, saturation=.68)
    if style != "restrained":
        bright_alpha = smoothstep((1.12 - radius) / .50) * smoothstep((diffuse - .095) / .28) * feather
        bright_color = tone_color(rgb, luminance, black=.076, exponent=1.20, gain=.96, saturation=.86)
        if style == "extended":
            color, alpha = bright_color, bright_alpha
        else:
            # The Huygens region and pink inner bowl share B's curve. Taper back
            # to A across the surrounding filaments, before reaching Running Man.
            core_radius = np.hypot((x - .535) / .18, (y - .505) / .24)
            core = smoothstep((1.0 - core_radius) / .42)
            # Blend emitted light (premultiplied RGB), including the two masks.
            dust_weight = (1 - core) * alpha
            core_weight = core * bright_alpha
            alpha = dust_weight + core_weight
            color = (color * dust_weight[..., None] + bright_color * core_weight[..., None])
            color /= np.maximum(alpha[..., None], 1e-12)
    rgba = np.rint(np.clip(np.dstack((color, alpha)), 0, 1) * 255).astype(np.uint8)
    reference = Image.fromarray(rgba)
    if destination.suffix.lower() == ".webp":
        reference.save(destination, format="WEBP", lossless=True, method=6)
    elif destination.suffix.lower() in (".jpg", ".jpeg"):
        pack_m42_light(reference).save(destination, format="JPEG", quality=96, subsampling=0, optimize=True)
    else:
        raise ValueError("Use .jpg for the atlas texture or .webp for the lossless reference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    styles = parser.add_mutually_exclusive_group()
    styles.add_argument("--extended", action="store_const", dest="style", const="extended",
                        help="Retain more of the surrounding dust.")
    styles.add_argument("--restrained", action="store_const", dest="style", const="restrained",
                        help="Use the restrained tone curve throughout the core as well.")
    parser.set_defaults(style="hybrid")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.style)
