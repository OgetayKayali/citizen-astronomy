"""Small stretched pictures of the user's images for the Observation Deck, kept in CAst's own cache.

Previews are stored in the image's own row and column order, so a plate-solved frame can place one on the sky.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path

import numpy as np

from photometry_app.core.deck_objects import DeckObject
from photometry_app.core.image_io import is_standard_image_path, open_standard_image, read_image_data
from photometry_app.core.observation_deck import DeckImage, ImageKind, observation_deck_database_path, path_key


PREVIEW_SIZE = 720
_VERSION = 1
_MAX_ATTEMPTS = 4
_LARGE_PIXELS = 60_000_000
_BACKGROUND = 0.11


def preview_folder() -> Path:
    return observation_deck_database_path().parent / "deck_previews"


def preview_sources(item: DeckObject) -> list[DeckImage]:
    """Every image that could show an object, best first: a finished stack, then its longest solved exposure."""

    def rank(image: DeckImage) -> tuple:
        return (
            bool(image.read_error),
            image.kind != ImageKind.INTEGRATION,
            image.is_mosaic,
            image.rotation_deg is None,
            -(image.exposure_seconds or 0.0),
            path_key(image.path),
        )

    return sorted(item.all_images, key=rank)


def load_first_preview(paths: Sequence[Path], *, folder: Path | None = None) -> tuple[Path, np.ndarray]:
    """A preview of the first image that is still there and can be read."""
    failed: Exception | None = None
    attempts = 0
    for path in paths:
        if not path.is_file():
            continue
        try:
            return path, load_preview(path, folder=folder)
        except Exception as exc:
            failed = exc
            attempts += 1
            if attempts == _MAX_ATTEMPTS:
                break
    if failed is not None:
        raise ValueError("Cannot be read") from failed
    raise FileNotFoundError("Files not found")


def load_preview(path: Path, *, folder: Path | None = None) -> np.ndarray:
    """An RGB preview, rows and columns in the order the image stores them. Built once, then read from the cache."""
    from PIL import Image

    details = path.stat()
    key = hashlib.sha256(f"{_VERSION}|{path_key(path)}|{details.st_size}|{details.st_mtime_ns}".encode()).hexdigest()[:32]
    cached = (folder or preview_folder()) / f"{key}.jpg"
    try:
        with Image.open(cached) as stored:
            return np.asarray(stored.convert("RGB")).copy()
    except (OSError, ValueError):
        pass
    preview = stretch_preview(_read_reduced(path))
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(".tmp")
        Image.fromarray(preview).save(partial, format="JPEG", quality=88)
        partial.replace(cached)
    except OSError:
        pass  # The preview still works; it is only built again next time.
    return preview


def _read_reduced(path: Path) -> np.ndarray:
    """The image, already averaged down when it is a very large TIFF, PNG or JPEG, to keep memory use reasonable."""
    if is_standard_image_path(path):
        with open_standard_image(path) as image:
            if image.width * image.height > _LARGE_PIXELS:
                factor = max(2, max(image.size) // (2 * PREVIEW_SIZE))
                if image.mode in ("L", "RGB", "RGBA", "F"):
                    return np.asarray(image.reduce(factor), dtype=np.float32)
                return np.asarray(np.asarray(image)[::factor, ::factor], dtype=np.float32)  # 16-bit gray cannot be averaged by Pillow.
    return read_image_data(path, dtype=np.float32)


def stretch_preview(data: np.ndarray, *, size: int = PREVIEW_SIZE) -> np.ndarray:
    planes = _planes(np.asarray(data, dtype=np.float32))
    step = max(1, int(np.ceil(max(planes[0].shape) / size)))
    # Averaging whole blocks shrinks the image, hides noise, and also blends an undebayered color mosaic.
    step += step % 2 if step > 1 else 0
    stretched = []
    for plane in planes:
        rows, columns = (length // step * step for length in plane.shape)
        small = plane[:rows, :columns].reshape(rows // step, step, columns // step, step)
        with np.errstate(invalid="ignore"):
            small = np.nan_to_num(np.nanmean(small, axis=(1, 3)) if step > 1 else plane, nan=0.0, posinf=0.0, neginf=0.0)
        stretched.append(_stretch(small))
    if len(stretched) == 1:
        stretched *= 3
    return np.ascontiguousarray((np.stack(stretched, axis=-1) * 255.0 + 0.5).astype(np.uint8))


def _planes(data: np.ndarray) -> Sequence[np.ndarray]:
    data = np.squeeze(data)
    if data.ndim == 2:
        return [data]
    if data.ndim != 3:
        raise ValueError("Only two-dimensional images can be previewed.")
    if data.shape[-1] in (3, 4):
        return [data[..., index] for index in range(3)]
    if data.shape[0] in (3, 4):
        return [data[index] for index in range(3)]
    return [data[0] if data.shape[0] < data.shape[-1] else data[..., 0]]


def _stretch(plane: np.ndarray) -> np.ndarray:
    """A midtones stretch that puts the sky background at the same dark level in every preview."""
    top = float(np.percentile(plane, 99.9))
    median = float(np.median(plane))
    spread = 1.4826 * float(np.median(np.abs(plane - median)))
    low = max(float(plane.min()), median - 2.8 * spread)
    if not top > low:
        return np.zeros_like(plane)
    scaled = np.clip((plane - low) / (top - low), 0.0, 1.0)
    middle = float(np.clip((median - low) / (top - low), 1e-4, 0.5))
    balance = middle * (_BACKGROUND - 1.0) / (2.0 * _BACKGROUND * middle - _BACKGROUND - middle)
    balance = float(np.clip(balance, 1e-4, 0.9999))
    return np.clip((balance - 1.0) * scaled / ((2.0 * balance - 1.0) * scaled - balance), 0.0, 1.0)
