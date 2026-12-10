import numpy as np
from PIL import Image

from photometry_app.core.sky_atlas_m42_texture import CORE_RECT, CORE_STRIP_Y, DUST_SIZE, FRAME_SIZE, pack_m42_light


def test_packed_m42_preserves_native_core_and_conserves_light_across_feather():
    source = Image.new("RGBA", FRAME_SIZE, (120, 80, 200, 128))
    x, y, width, height = CORE_RECT
    cx, cy = x + width // 2, y + height // 2
    # Adjacent colored pixels would merge if the core were downsampled with the field.
    source.putpixel((cx, cy), (0, 0, 255, 255))
    source.putpixel((cx + 1, cy), (255, 0, 0, 255))
    sheet = pack_m42_light(source)
    dust = sheet.crop((0, 0, *DUST_SIZE)).resize(FRAME_SIZE, Image.Resampling.BILINEAR)
    core = sheet.crop((0, CORE_STRIP_Y, width, CORE_STRIP_Y + height))
    rebuilt = np.array(dust, dtype=np.int16)
    rebuilt[y:y+height, x:x+width] += np.asarray(core)
    assert tuple(rebuilt[cy, cx]) == (0, 0, 255)
    assert tuple(rebuilt[cy, cx + 1]) == (255, 0, 0)
    rebuilt[cy, cx:cx + 2] = (60, 40, 100)
    assert np.abs(rebuilt - (60, 40, 100)).max() <= 2
