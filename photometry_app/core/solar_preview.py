"""Local visual preview renderer for Solar Survey Activity log thumbnails and blink loops.

Generates compact, purely local PNG previews inside a batch's private evidence folder
(never uploaded to the research server). Uses graceful Pillow rendering with no Qt
dependency so background worker processes stay lightweight and isolated.
"""
from __future__ import annotations

from datetime import UTC, datetime
import math
from pathlib import Path
from typing import Any

import numpy as np


INSTRUMENT_TITLES = {
    "soho_c2": "SOHO LASCO C2",
    "soho_c3": "SOHO LASCO C3",
    "goes19_ccor1": "GOES-19 CCOR-1",
    "goes19_ccor1_l3": "GOES-19 CCOR-1 (L3)",
    "punch_nfi": "NASA PUNCH NFI",
    "punch_ctm": "NASA PUNCH CTM",
    "punch_cam": "NASA PUNCH CAM",
    "stereo_a_cor2": "STEREO-A COR2",
    "stereo_b_cor2": "STEREO-B COR2",
    "stereo_a_hi1": "STEREO-A HI1",
    "stereo_b_hi1": "STEREO-B HI1",
    "stereo_a_hi2": "STEREO-A HI2",
    "stereo_b_hi2": "STEREO-B HI2",
    "psp_wispr": "Parker Solar Probe WISPR",
    "solo_solohi": "Solar Orbiter SoloHI",
}


def _jd_to_utc_short(jd: float) -> str:
    dt = datetime.fromtimestamp((float(jd) - 2440587.5) * 86400.0, tz=UTC)
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _jd_to_hms(jd: float) -> str:
    dt = datetime.fromtimestamp((float(jd) - 2440587.5) * 86400.0, tz=UTC)
    return dt.strftime("%H:%M:%S UTC")


def _solar_colormap(norm: np.ndarray, instrument: str) -> np.ndarray:
    """Map [0, 1] float image to recognizable mission-inspired coronagraph RGB colors."""
    t = np.clip(norm, 0.0, 1.0).astype(np.float32)
    if instrument in ("soho_c2", "psp_wispr", "stereo_a_cor2", "stereo_b_cor2"):
        # Classic LASCO C2 warm solar red-orange-gold
        r = np.clip(255.0 * np.power(t, 0.58), 0, 255)
        g = np.clip(255.0 * np.power(t, 1.38), 0, 255)
        b = np.clip(255.0 * np.power(t, 2.85), 0, 255)
    elif instrument in ("soho_c3", "goes19_ccor1", "goes19_ccor1_l3", "punch_nfi", "punch_ctm", "punch_cam"):
        # Classic LASCO C3 / CCOR-1 deep coronagraph space blue -> bright ice white
        r = np.clip(255.0 * np.power(t, 1.85), 0, 255)
        g = np.clip(255.0 * np.power(t, 0.96), 0, 255)
        b = np.clip(255.0 * np.power(t, 0.60), 0, 255)
    else:
        # Cool heliospheric teal-silver for STEREO HI1/HI2 & Solar Orbiter SoloHI
        r = np.clip(255.0 * np.power(t, 1.35), 0, 255)
        g = np.clip(255.0 * np.power(t, 0.85), 0, 255)
        b = np.clip(255.0 * np.power(t, 0.78), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _render_coronagraph_rgb(frame: dict[str, Any], instrument: str, size: int = 320) -> Any | None:
    """Build a crisp unit-invariant arcsinh coronagraph PIL Image (FITS +Y upward).

    Works cleanly across both DN-scaled coronagraphs (SOHO/STEREO) and tiny physical
    Mean Solar Brightness B_sun frames (~1e-13 to 1e-8 in GOES-19 CCOR-1, PUNCH, WISPR,
    SoloHI) without letting extreme inner-occulter diffraction spikes crush the corona.
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    data = np.asarray(frame["data"], dtype=np.float64)
    valid = np.asarray(frame["valid"], dtype=bool) & np.isfinite(data)
    vals = data[valid]
    if vals.size < 64:
        return None
    sample = vals[::max(1, vals.size // 60000)]
    p10, p25, p50, p75, p90 = np.percentile(sample, [10.0, 25.0, 50.0, 75.0, 90.0])
    iqr = float(p75 - p25)
    spread = iqr if iqr > 0.0 else float(p90 - p10)
    if not math.isfinite(spread) or spread <= 0.0:
        spread = float(np.std(sample))
    if not math.isfinite(spread) or spread <= 0.0:
        return None

    # Smooth unit-invariant asinh compression anchored on median/IQR so coronal streamers and
    # stars stay vivid even when inner diffraction spikes are 10,000x brighter than the outer field.
    u = np.zeros(data.shape, dtype=np.float64)
    u[valid] = np.arcsinh((data[valid] - p25) / (0.65 * spread))
    u_samp = u[valid][::max(1, vals.size // 60000)]
    u_lo, u_hi = np.percentile(u_samp, [2.0, 98.5])
    u_span = float(u_hi - u_lo)
    if not math.isfinite(u_span) or u_span <= 0.0:
        return None
    norm = np.where(valid, np.clip((u - u_lo) / u_span, 0.0, 1.0), 0.0)
    rgb = _solar_colormap(norm[::-1, :], instrument)  # Flip vertically so North/FITS +Y is up
    # Darken masked occulter/invalid area cleanly to deep navy-black
    inv_mask = ~valid[::-1, :]
    rgb[inv_mask] = (7, 15, 23)
    im = Image.fromarray(rgb, mode="RGB")
    h, w = data.shape
    scale_f = min(size / max(1, w), size / max(1, h))
    nw, nh = max(32, int(round(w * scale_f))), max(32, int(round(h * scale_f)))
    return im.resize((nw, nh), Image.Resampling.BILINEAR)


def _extract_patch(img: np.ndarray, cx: float, cy: float, half: int = 24) -> np.ndarray:
    size = 2 * half + 1
    out = np.zeros((size, size), dtype=np.float32)
    h, w = img.shape
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = ix - half, ix + half + 1
    y0, y1 = iy - half, iy + half + 1
    sx0, sx1 = max(0, x0), min(w, x1)
    sy0, sy1 = max(0, y0), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        patch = img[sy0:sy1, sx0:sx1]
        out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = np.where(np.isfinite(patch), patch, 0.0)
    return out


def _z_patch_to_pil(patch: np.ndarray, size: int = 220, *, contrast: float = 4.5) -> Any:
    from PIL import Image
    lo, hi = -0.35 * contrast, contrast
    norm = np.clip((patch[::-1, :] - lo) / max(0.5, hi - lo), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def _draw_reticle(draw: Any, px: float, py: float, radius: int = 12, color=(128, 230, 213)) -> None:
    x, y = int(round(px)), int(round(py))
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
    draw.line((x - radius - 8, y, x - radius - 2, y), fill=color, width=2)
    draw.line((x + radius + 2, y, x + radius + 8, y), fill=color, width=2)
    draw.line((x, y - radius - 8, x, y - radius - 2), fill=color, width=2)
    draw.line((x, y + radius + 2, x, y + radius + 8), fill=color, width=2)


def render_field_preview(prep: dict[str, Any], preview_dir: Path, *, batch_id: str = "") -> dict[str, Any] | None:
    """Save a crisp coronagraph overview PNG of the current solar batch."""
    try:
        from PIL import ImageDraw
    except ImportError:
        return None
    frames = prep.get("frames") or []
    if not frames:
        return None
    mid = frames[len(frames) // 2]
    inst = str(mid["spec"].code)
    im = _render_coronagraph_rgb(mid, inst, size=320)
    if im is None:
        return None
    # Subtle Sun center disk marker when inside the image
    h, w = mid["shape"]
    sx = float(mid.get("sun_x", w / 2.0)) * (im.width / max(1, w))
    sy = (h - 1.0 - float(mid.get("sun_y", h / 2.0))) * (im.height / max(1, h))
    rsun_px = float(mid.get("rsun_px", 10.0)) * (im.width / max(1, w))
    if 0 <= sx < im.width and 0 <= sy < im.height and rsun_px >= 2.5:
        draw = ImageDraw.Draw(im)
        r = max(3, int(round(rsun_px)))
        draw.ellipse((sx - r, sy - r, sx + r, sy + r), outline=(255, 224, 152), width=1)

    preview_dir.mkdir(parents=True, exist_ok=True)
    out_path = preview_dir / "field.png"
    im.save(out_path, format="PNG", optimize=True)
    label = INSTRUMENT_TITLES.get(inst, inst)
    epoch = _jd_to_utc_short(mid["mid_jd"])
    return {
        "kind": "field",
        "path": str(out_path),
        "title": f"{label} · {epoch}",
        "caption": f"{len(frames)} frames · {round(float(prep.get('span_s', 0.0)) / 3600.0, 1)} h span",
        "batch": batch_id,
        "frames": [],
        "frame_labels": [],
    }


def render_candidate_preview(
    cand: dict[str, Any],
    prep: dict[str, Any],
    preview_dir: Path,
    *,
    batch_id: str = "",
    half: int = 24,
) -> dict[str, Any] | None:
    """Save a side-by-side candidate cutout + Sun locator card and individual blink frames."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    frames = prep.get("frames") or []
    raw_cube = prep.get("raw_z_cube")
    pts = cand.get("points") or []
    if not frames or raw_cube is None or not pts:
        return None

    n_frames = len(frames)
    mid_idx = n_frames // 2
    mid_frame = frames[mid_idx]
    inst = str(mid_frame["spec"].code)
    h, w = mid_frame["shape"]

    # Map every frame to expected pixel (x, y) using measured trajectory points
    pt_by_idx = {int(p[0]): p for p in pts if isinstance(p, list) and len(p) >= 6 and 0 <= int(p[0]) < n_frames}
    if not pt_by_idx:
        return None
    idxs = sorted(pt_by_idx)
    t_used = np.array([frames[i]["mid_jd"] for i in idxs], dtype=float)
    x_used = np.array([float(pt_by_idx[i][3]) for i in idxs], dtype=float)
    y_used = np.array([float(pt_by_idx[i][4]) for i in idxs], dtype=float)
    t_mid = float(mid_frame["mid_jd"])
    if len(idxs) >= 2 and np.ptp(t_used) > 1e-8:
        dt_u = (t_used - t_mid) * 24.0
        vx, x0 = np.polyfit(dt_u, x_used, 1)
        vy, y0 = np.polyfit(dt_u, y_used, 1)
    else:
        vx, vy = 0.0, 0.0
        x0, y0 = float(cand.get("x_px", x_used.mean())), float(cand.get("y_px", y_used.mean()))

    # Dynamically size fixed-sky blink box so the entire track stays comfortably inside with >=14 px margin
    max_dx = max(abs(float(x0 + vx * ((float(f["mid_jd"]) - t_mid) * 24.0)) - x0) for f in frames)
    max_dy = max(abs(float(y0 + vy * ((float(f["mid_jd"]) - t_mid) * 24.0)) - y0) for f in frames)
    blink_half = max(half, min(68, int(math.ceil(max(max_dx, max_dy))) + 14))

    # Save individual fixed-sky blink frames for interactive playback in the popup dialog
    blink_dir = preview_dir / "blink"
    blink_dir.mkdir(parents=True, exist_ok=True)
    blink_paths: list[str] = []
    blink_labels: list[str] = []
    comov_patches: list[np.ndarray] = []
    patch_size = 2 * blink_half + 1
    tile_px = 260
    scale_px = tile_px / float(patch_size)

    for i in range(n_frames):
        dt_h = (float(frames[i]["mid_jd"]) - t_mid) * 24.0
        if i in pt_by_idx:
            xi, yi = float(pt_by_idx[i][3]), float(pt_by_idx[i][4])
            snr_i = float(pt_by_idx[i][5])
        else:
            xi, yi = float(x0 + vx * dt_h), float(y0 + vy * dt_h)
            snr_i = 0.0
        fixed_patch = _extract_patch(raw_cube[i], x0, y0, half=blink_half)
        comov_patches.append(_extract_patch(raw_cube[i], xi, yi, half=half))
        cut_x = blink_half + (xi - round(x0))
        cut_y = blink_half + (yi - round(y0))
        im_f = _z_patch_to_pil(fixed_patch, size=tile_px, contrast=4.5)
        draw_f = ImageDraw.Draw(im_f)
        _draw_reticle(draw_f, (cut_x + 0.5) * scale_px, (patch_size - 0.5 - cut_y) * scale_px, radius=13)
        fp = blink_dir / f"frame_{i:02d}.png"
        im_f.save(fp, format="PNG", optimize=True)
        blink_paths.append(str(fp))
        blink_labels.append(f"Frame {i + 1}/{n_frames} · {_jd_to_hms(frames[i]['mid_jd'])} · S/N {snr_i:.1f}")

    # Build shift-and-stack image for left panel of the side-by-side thumbnail card
    stack_clip = np.clip(np.stack(comov_patches, axis=0), -3.5, 6.0)
    stack_grid = np.sum(stack_clip, axis=0) / math.sqrt(max(1, len(comov_patches)))
    left = _z_patch_to_pil(stack_grid, size=220, contrast=max(5.5, float(cand.get("full_score", 6.5)) * 0.85))
    draw_l = ImageDraw.Draw(left)
    _draw_reticle(draw_l, left.width / 2.0, left.height / 2.0, radius=14)

    # Right panel: coronagraph overview showing where around the Sun this candidate sits
    right = _render_coronagraph_rgb(mid_frame, inst, size=220)
    if right is None:
        right = Image.new("RGB", (220, 220), (8, 18, 26))
    else:
        right = right.resize((220, 220), Image.Resampling.BILINEAR)
    draw_r = ImageDraw.Draw(right)
    cx_r = x0 * (right.width / max(1, w))
    cy_r = (h - 1.0 - y0) * (right.height / max(1, h))
    _draw_reticle(draw_r, cx_r, cy_r, radius=13)

    # Compose side-by-side card (452 x 220)
    card = Image.new("RGB", (452, 220), (11, 23, 34))
    card.paste(left, (0, 0))
    card.paste(right, (232, 0))
    out_path = preview_dir / "candidate.png"
    card.save(out_path, format="PNG", optimize=True)

    label = INSTRUMENT_TITLES.get(inst, inst)
    cls_text = {
        "kreutz_like": "Kreutz-like comet",
        "non_kreutz_comet": "Non-Kreutz comet",
        "asteroid_like": "Asteroid-like mover",
    }.get(str(cand.get("object_class", "")), "Moving object")
    status = str(cand.get("status", "unmatched"))
    name = str(cand.get("name", "")).strip()
    status_str = f"Known: {name}" if status != "unmatched" and name else "Unmatched lead"
    return {
        "kind": "candidate",
        "path": str(out_path),
        "title": f"{label} · {cls_text} ({status_str})",
        "caption": (
            f"Stack S/N {float(cand.get('full_score', 0)):.1f} · "
            f"{float(cand.get('r_rsun', 0)):.1f} solar radii · "
            f"{float(cand.get('speed_as_h', 0)):.0f}″/h · Click to blink {n_frames} frames"
        ),
        "batch": batch_id,
        "frames": blink_paths,
        "frame_labels": blink_labels,
    }
