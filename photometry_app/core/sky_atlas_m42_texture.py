"""Pixel layout of the additive M42 texture in the registered image frame."""
from __future__ import annotations

import numpy as np
from PIL import Image


FRAME_SIZE = (2048, 1437)
DUST_SIZE = (800, 561)
# The core strip starts on a JPEG block boundary, with black padding below the dust.
CORE_STRIP_Y = 576
CORE_RECT = (696, 368, 800, 720)  # x, y, width, height in the registered full frame


def pack_m42_light(rgba: Image.Image) -> Image.Image:
    """Split the feathered light between a low-resolution field and a native-resolution core."""
    if rgba.size != FRAME_SIZE:
        raise ValueError(f"M42 packing expects a registered {FRAME_SIZE} texture.")
    light = Image.new("RGB", FRAME_SIZE)
    light.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
    x, y, w, h = CORE_RECT
    box = (x, y, x + w, y + h)
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    weight = np.clip((1 - np.hypot(xx, yy)) / .25, 0, 1)
    weight = (weight * weight * (3 - 2 * weight))[..., None]
    region = np.asarray(light.crop(box))
    core = np.rint(region * weight).astype(np.uint8)
    light.paste(Image.fromarray(region - core), box)

    sheet = Image.new("RGB", (DUST_SIZE[0], CORE_STRIP_Y + h))
    sheet.paste(light.resize(DUST_SIZE, Image.Resampling.LANCZOS), (0, 0))
    sheet.paste(Image.fromarray(core), (0, CORE_STRIP_Y))
    return sheet
