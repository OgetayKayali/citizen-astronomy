"""Bake the Sky Atlas background from the NASA SVS Deep Star Maps 2020 celestial EXR."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

from photometry_app.core.milky_way_tile_generator import _load_openexr_pixels


LUMINANCE = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
FILTER_BORDER = 12  # 4 pixels for the median plus ceil(4 * 1.8) for the Gaussian


def _filter_diffuse(source: np.ndarray) -> np.ndarray:
    # Reject compact stars before stretching the HDR highlights. Callers supply
    # enough border for both the 9-pixel median and the truncated Gaussian.
    luminance = source @ LUMINANCE
    local = median_filter(luminance, size=9, mode="nearest")
    gain = np.minimum(1.0, local / np.maximum(luminance, 1e-12))
    return gaussian_filter(source * gain[..., None], sigma=(1.8, 1.8, 0), mode="nearest")


def _sample_rgb(image: np.ndarray, rows: np.ndarray, columns: np.ndarray, mode: str) -> np.ndarray:
    return np.stack([
        map_coordinates(channel, (rows, columns), order=1, mode=mode)
        for channel in image.transpose(2, 0, 1)
    ], axis=-1)


def _filter_polar_cap(source: np.ndarray, output: np.ndarray) -> None:
    """Filter around a pole on an azimuthal equidistant grid, then map it back."""
    height, width = source.shape[:2]
    # Use the polar projection out to 30° from the pole and blend back to the
    # equatorial map by 45°, where both projections are well conditioned.
    cap_rows = int(np.ceil(height / 4))
    half_size = cap_rows + FILTER_BORDER
    axis = np.arange(2 * half_size) + 0.5 - half_size
    x, y = np.meshgrid(axis, axis)
    rows = np.hypot(x, y) - 0.5
    columns = np.arctan2(y, x) * (width / (2 * np.pi)) - 0.5
    plane = _sample_rgb(source, rows, columns, "grid-wrap")
    filtered = _filter_diffuse(plane)

    radius = np.arange(cap_rows)[:, None] + 0.5
    angle = (np.arange(width) + 0.5) * (2 * np.pi / width)
    center = half_size - 0.5
    cap = _sample_rgb(
        filtered, center + radius * np.sin(angle), center + radius * np.cos(angle), "nearest"
    )
    distance_deg = radius * (180.0 / height)
    blend = np.clip((45.0 - distance_deg) / 15.0, 0.0, 1.0)
    weight = (blend * blend * (3.0 - 2.0 * blend))[..., None]
    output[:cap_rows] += weight * (cap - output[:cap_rows])


def diffuse_image(path: Path, width: int) -> Image.Image:
    source = np.asarray(_load_openexr_pixels(path), dtype=np.float32)
    if source.shape != (2048, 4096, 3):
        raise ValueError("Expected the 4096 x 2048 celestial RGB master")
    source = np.maximum(np.nan_to_num(source, posinf=0.0, neginf=0.0), 0.0)
    padded = np.pad(source, ((0, 0), (FILTER_BORDER, FILTER_BORDER), (0, 0)), mode="wrap")
    diffuse = _filter_diffuse(padded)[:, FILTER_BORDER:-FILTER_BORDER]
    _filter_polar_cap(source, diffuse)
    _filter_polar_cap(source[::-1], diffuse[::-1])
    diffuse_luma = diffuse @ LUMINANCE
    # Compress luminance while retaining the relative colors of the core and rift.
    level = max(float(np.percentile(diffuse_luma, 99.7)), 1e-12)
    mapped = 0.88 * (diffuse_luma / (level + diffuse_luma)) ** 0.72
    rgb = diffuse * (mapped / np.maximum(diffuse_luma, 1e-12))[..., None]
    image = Image.fromarray(np.rint(255.0 * np.clip(rgb, 0.0, 1.0)).astype(np.uint8))
    return image.resize((width, width // 2), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("textures/milkyway_2020_4k.exr"))
    parser.add_argument("--output", type=Path, default=Path("photometry_app/data/milky_way_diffuse.png"))
    parser.add_argument("--width", type=int, choices=(2048, 4096), default=2048)
    args = parser.parse_args()
    diffuse_image(args.input, args.width).save(args.output, optimize=True)
