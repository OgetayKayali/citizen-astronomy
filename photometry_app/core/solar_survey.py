"""Multi-observatory solar/heliospheric comet & asteroid shift-and-stack engine.

Implements stateless, deterministic CPU_OR_GPU blind search and fixed-prediction
follow-up across SOHO (LASCO C2/C3), GOES-19 (CCOR-1), NASA PUNCH (NFI/CTM/CAM),
STEREO-A/B (SECCHI COR2/HI1/HI2), Parker Solar Probe (WISPR), and Solar Orbiter
(SoloHI) FITS sequences.
"""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
)

from photometry_app.core import nea_tracking_v3 as tracker
from photometry_app.core import solar_catalogs as cat
from photometry_app.core import solar_instruments as inst

PIPELINE_VERSION = "cast-solar-survey-v1"
FOLLOWUP_VERSION = "cast-solar-followup-v1"
SCIENCE_VERSION = 6


class InsufficientSolarData(ValueError):
    """The images do not support a valid motion search."""


def _robust_mad(values: np.ndarray) -> tuple[float, float]:
    valid = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if valid.size < 16:
        return 0.0, 1.0
    med = float(np.median(valid))
    sig = float(np.median(np.abs(valid - med))) * 1.4826022
    if not math.isfinite(sig) or sig <= 0.0:
        sig = float(np.std(valid))
    if not math.isfinite(sig) or sig <= 0.0:
        return med, 1.0
    return med, sig


def _masked_dog(image: np.ndarray, valid: np.ndarray, sigma_lo: float, sigma_hi: float) -> np.ndarray:
    """Mask-normalized Difference-of-Gaussians filter (prevents occulter/edge ringing)."""
    clean = np.where(valid, image, 0.0).astype(np.float32, copy=False)
    mask_f = valid.astype(np.float32)
    m_lo = gaussian_filter(mask_f, sigma_lo, mode="constant", cval=0.0)
    m_hi = gaussian_filter(mask_f, sigma_hi, mode="constant", cval=0.0)
    g_lo = gaussian_filter(clean, sigma_lo, mode="constant", cval=0.0)
    g_hi = gaussian_filter(clean, sigma_hi, mode="constant", cval=0.0)
    ok = valid & (m_lo >= 0.85) & (m_hi >= 0.50)
    out = np.full(image.shape, np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = (g_lo[ok] / m_lo[ok]) - (g_hi[ok] / m_hi[ok])
    return out


def _local_noise_map(image: np.ndarray, block: int = 64) -> np.ndarray:
    """Smooth 2D local MAD scale map handling strong radial coronal photon-noise gradients."""
    h, w = image.shape
    global_med, global_sig = _robust_mad(image[::4, ::4])
    if not math.isfinite(global_sig) or global_sig <= 0.0:
        return np.ones((h, w), dtype=np.float32)
    bh = max(4, (h + block - 1) // block)
    bw = max(4, (w + block - 1) // block)
    grid = np.full((bh, bw), np.nan, dtype=np.float64)
    min_block_sig = max(1e-30, 1e-4 * global_sig)
    for j in range(bh):
        y0, y1 = j * block, min(h, (j + 1) * block)
        for i in range(bw):
            x0, x1 = i * block, min(w, (i + 1) * block)
            patch = image[y0:y1, x0:x1]
            fin = np.asarray(patch[np.isfinite(patch)], dtype=np.float64)
            if fin.size >= 48:
                med = float(np.median(fin))
                sig = float(np.median(np.abs(fin - med))) * 1.4826022
                if math.isfinite(sig) and sig > min_block_sig:
                    grid[j, i] = sig
    # Fill empty blocks with global robust scale and smooth slightly across blocks
    missing = ~np.isfinite(grid)
    if missing.all():
        return np.full((h, w), global_sig, dtype=np.float32)
    grid[missing] = global_sig
    grid = np.clip(grid, 0.2 * global_sig, 25.0 * global_sig)
    grid_s = gaussian_filter(grid, 0.9, mode="nearest")
    yy = np.linspace(0.0, bh - 1.0, h, dtype=np.float64)
    xx = np.linspace(0.0, bw - 1.0, w, dtype=np.float64)
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    noise = map_coordinates(grid_s, (gy, gx), order=1, mode="nearest")
    return np.maximum(noise, max(1e-30, 0.05 * global_sig)).astype(np.float32)


def _warp_between_wcs(src_image: np.ndarray, src_wcs, dst_wcs, shape: tuple[int, int], step: int = 32) -> np.ndarray:
    """Fast piecewise-bilinear celestial WCS warp from src_wcs onto dst_wcs grid."""
    h, w = shape
    gy, gx = np.mgrid[0:h + step:step, 0:w + step:step]
    ra, dec = dst_wcs.all_pix2world(gx.astype(float), gy.astype(float), 0)
    sx, sy = src_wcs.all_world2pix(ra, dec, 0)
    dx = (sx - gx).astype(np.float32)
    dy = (sy - gy).astype(np.float32)
    if not (np.isfinite(dx).any() and np.isfinite(dy).any()):
        return np.full(shape, np.nan, dtype=np.float32)
    out = np.full(shape, np.nan, dtype=np.float32)
    # Replace NaNs in source with 0 and track valid mask so bilinear sampling stays clean
    valid = np.isfinite(src_image)
    src_zero = np.where(valid, src_image, 0.0).astype(np.float32, copy=False)
    mask_f = valid.astype(np.float32)
    for y0 in range(0, h, 256):
        y1 = min(h, y0 + 256)
        py, px = np.mgrid[y0:y1, 0:w].astype(np.float32)
        ids = (py / step, px / step)
        wx = px + map_coordinates(dx, ids, order=1, mode="nearest")
        wy = py + map_coordinates(dy, ids, order=1, mode="nearest")
        val = map_coordinates(src_zero, (wy, wx), order=1, mode="constant", cval=0.0)
        m = map_coordinates(mask_f, (wy, wx), order=1, mode="constant", cval=0.0)
        chunk = np.where(m > 0.92, val / np.maximum(m, 1e-6), np.nan)
        out[y0:y1] = chunk
    return out


def prepare_solar_cube(
    frames: list[dict],
    *,
    subtract_stars: bool = True,
    checkpoint: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Dual-frame corona + sidereal-star-drift background subtraction and noise standardization.

    Returns a dictionary containing:
      - clean_cube: (n, h, w) float32 Winsorized standardized residual images (NaN where masked)
      - raw_z_cube: (n, h, w) float32 unclipped standardized residual images (for PSF/flux checks)
      - times_s: (n,) float64 seconds relative to first frame
      - mid_jd: (n,) float64 exposure midpoint JD UTC
      - common_valid_frac: float fraction of detector pixels usable across frames
      - star_vx_px_s, star_vy_px_s: float mid-field sidereal star-drift velocity in detector frame
      - star_subtracted: bool whether celestial-frame star median subtraction was applied
    """
    n = len(frames)
    if n < 5:
        raise ValueError("Solar shift-and-stack requires at least 5 frames")
    shapes = {f["shape"] for f in frames}
    if len(shapes) != 1:
        raise inst.MixedSolarDimensions(f"Mixed frame dimensions in solar batch: {sorted(shapes)}")
    h, w = frames[0]["shape"]
    spec = frames[0]["spec"]

    # Sort chronologically if needed
    order = np.argsort([f["mid_jd"] for f in frames])
    if not np.array_equal(order, np.arange(n)):
        frames = [frames[int(i)] for i in order]
    mid_jd = np.array([f["mid_jd"] for f in frames], dtype=float)
    if np.any(np.diff(mid_jd) <= 0.0):
        raise ValueError("Solar frame timestamps must be strictly increasing")
    times_s = (mid_jd - mid_jd[0]) * 86400.0
    span_s = float(times_s[-1] - times_s[0])

    if checkpoint:
        checkpoint("Subtracting solar corona background", 54)

    raw_cube = np.empty((n, h, w), dtype=np.float32)
    valid_cube = np.empty((n, h, w), dtype=bool)
    for i, f in enumerate(frames):
        raw_cube[i] = np.where(f["valid"], f["data"], np.nan)
        valid_cube[i] = f["valid"]

    # Step 1: Detector-frame temporal corona subtraction (leave-local-out for long sequences)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        global_corona = np.nanmedian(raw_cube, axis=0).astype(np.float32)
    valid_counts = valid_cube.sum(axis=0)
    static_ok = (valid_counts >= max(3, int(math.ceil(0.5 * n)))) & np.isfinite(global_corona)

    dog_cube = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        # Local gap-median background: uses nearby frames outside [i-1, i, i+1]
        # (typically i-4..i-2 and i+2..i+4). This removes both the static corona
        # AND slowly evolving coronal streamers / CME ridges, while preserving
        # moving comets and asteroids that shift across the gap!
        win_idx = [j for j in range(max(0, i - 4), min(n, i + 5)) if abs(j - i) >= 2]
        if len(win_idx) < 4:
            # Near sequence endpoints, expand slightly on the available side (skipping i+/-1)
            win_idx = [j for j in range(max(0, i - 6), min(n, i + 7)) if abs(j - i) >= 2]
        if len(win_idx) >= 3:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                bg = np.nanmedian(raw_cube[win_idx], axis=0).astype(np.float32)
            bg = np.where(np.isfinite(bg), bg, global_corona)
        else:
            bg = global_corona
        diff = raw_cube[i] - bg
        frame_valid = valid_cube[i] & static_ok & np.isfinite(diff)
        dog_cube[i] = _masked_dog(diff, frame_valid, spec.dog_sigma_low, spec.dog_sigma_high)

    # Step 2: Celestial-frame sidereal star-drift subtraction (with sub-pixel shift polish!)
    star_vx, star_vy = inst.sidereal_drift_velocity(frames)
    star_res_vx, star_res_vy = 0.0, 0.0
    star_disp_px = math.hypot(star_vx, star_vy) * span_s
    star_subtracted = False
    ref_idx = n // 2
    ref_wcs = frames[ref_idx]["wcs"]

    if subtract_stars and star_disp_px >= 1.5 and n >= 6:
        if checkpoint:
            checkpoint("Removing drifting background starfield", 58)
        try:
            sky_cube = np.empty((n, h, w), dtype=np.float32)
            for i in range(n):
                if i == ref_idx:
                    sky_cube[i] = dog_cube[i]
                else:
                    sky_cube[i] = _warp_between_wcs(dog_cube[i], frames[i]["wcs"], ref_wcs, (h, w))

            # Empirical sub-pixel residual shift polish between each warped frame and reference
            # (corrects nominal L0.5 pixel-scale tolerances like LASCO 11.9 vs 11.73"/px & jitter).
            ref_img = sky_cube[ref_idx]
            ref_med, ref_sig = _robust_mad(ref_img[::4, ::4])
            # Extract up to 120 bright isolated stars in reference frame
            star_mask = (
                np.isfinite(ref_img)
                & ((ref_img - ref_med) > 6.0 * ref_sig)
                & (maximum_filter(np.where(np.isfinite(ref_img), ref_img, -1e9), size=9) == ref_img)
            )
            sy_pts, sx_pts = np.nonzero(star_mask)
            ok_pts = (sx_pts >= 16) & (sx_pts < w - 16) & (sy_pts >= 16) & (sy_pts < h - 16)
            sy_pts, sx_pts = sy_pts[ok_pts], sx_pts[ok_pts]
            if len(sx_pts) > 120:
                order_st = np.argsort(-ref_img[sy_pts, sx_pts])[:120]
                sy_pts, sx_pts = sy_pts[order_st], sx_pts[order_st]

            res_shifts = [(0.0, 0.0)] * n
            if len(sx_pts) >= 5:
                # For each frame, find integer + sub-pixel residual shift within +/-5 px maximizing star match
                for i in range(n):
                    if i == ref_idx:
                        continue
                    im = sky_cube[i]
                    best_sh = (0.0, 0.0)
                    best_val = -1e18
                    for ddy in range(-5, 6):
                        for ddx in range(-5, 6):
                            vals = im[sy_pts + ddy, sx_pts + ddx]
                            fin = vals[np.isfinite(vals)]
                            if fin.size >= 4:
                                sc = float(np.median(fin))
                                if sc > best_val:
                                    best_val = sc
                                    best_sh = (float(ddx), float(ddy))
                    if best_sh != (0.0, 0.0):
                        dx_s, dy_s = best_sh
                        # Sub-pixel parabolic polish around integer peak
                        dx_f, dy_f = dx_s, dy_s
                        for ddy in (-0.5, 0.0, 0.5):
                            for ddx in (-0.5, 0.0, 0.5):
                                vals = map_coordinates(
                                    np.nan_to_num(im, nan=0.0),
                                    (sy_pts + dy_s + ddy, sx_pts + dx_s + ddx),
                                    order=1, mode="constant", cval=0.0,
                                )
                                sc = float(np.median(vals))
                                if sc > best_val:
                                    best_val = sc
                                    dx_f, dy_f = dx_s + ddx, dy_s + ddy
                        res_shifts[i] = (dx_f, dy_f)
                        # Shift sky_cube[i] by (-dx_f, -dy_f) to align onto ref_img
                        py, px = np.mgrid[0:h, 0:w].astype(np.float32)
                        valid_i = np.isfinite(im)
                        v_val = map_coordinates(np.where(valid_i, im, 0.0), (py + dy_f, px + dx_f), order=1, mode="constant", cval=0.0)
                        v_m = map_coordinates(valid_i.astype(np.float32), (py + dy_f, px + dx_f), order=1, mode="constant", cval=0.0)
                        sky_cube[i] = np.where(v_m > 0.92, v_val / np.maximum(v_m, 1e-6), np.nan)

                # Update effective detector-frame star drift velocity with robust median slope
                # (immune to single-frame leverage across telemetry gaps) and clamp to +/-8% of WCS drift.
                dt_arr = times_s - times_s[ref_idx]
                rx_arr = np.array([s[0] for s in res_shifts], dtype=float)
                ry_arr = np.array([s[1] for s in res_shifts], dtype=float)
                good_dt = np.abs(dt_arr) >= max(300.0, 0.15 * max(span_s, 1.0))
                if good_dt.sum() >= 2:
                    raw_rvx = -float(np.median(rx_arr[good_dt] / dt_arr[good_dt]))
                    raw_rvy = -float(np.median(ry_arr[good_dt] / dt_arr[good_dt]))
                    max_corr = max(0.08 * math.hypot(star_vx, star_vy), 0.5 / max(span_s, 1.0))
                    corr_mag = math.hypot(raw_rvx, raw_rvy)
                    if corr_mag > max_corr and corr_mag > 0.0:
                        scale_c = max_corr / corr_mag
                        raw_rvx *= scale_c
                        raw_rvy *= scale_c
                    star_res_vx = raw_rvx
                    star_res_vy = raw_rvy
                    star_vx += star_res_vx
                    star_vy += star_res_vy

            min_sky_frames = max(3, int(math.ceil(0.45 * n)))
            sky_ok = np.isfinite(sky_cube).sum(axis=0) >= min_sky_frames
            if float(sky_ok.mean()) < 0.20:
                # Spacecraft slewed/rolled across the sequence with little celestial overlap;
                # never let 1-2 frames subtract themselves from the cube.
                raise RuntimeError("Insufficient celestial overlap for star template")
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                star_template = np.where(sky_ok, np.nanmedian(sky_cube, axis=0), np.nan).astype(np.float32)
            star_med, star_sig = _robust_mad(star_template[::4, ::4])
            # Mask bright star cores (> 4.5 sigma in celestial median) so double-interpolation
            # peak residuals from bright stars cannot crowd out faint moving comets/asteroids.
            # Wide-field deep imagers (HI1/HI2/WISPR/SoloHI) have wider star halos (3 px).
            star_thresh = 3.8 if spec.r_inner_rsun == 0.0 else 4.5
            star_dilate = 3 if spec.r_inner_rsun == 0.0 else 2
            sat_stars = np.isfinite(star_template) & ((star_template - star_med) > star_thresh * star_sig)
            bright_stars = np.isfinite(star_template) & ((star_template - star_med) > 12.0 * star_sig)
            if sat_stars.any():
                sat_stars = binary_dilation(sat_stars, iterations=star_dilate)
            if bright_stars.any():
                sat_stars = sat_stars | binary_dilation(bright_stars, iterations=star_dilate + 2)
            star_template_clean = np.where(np.isfinite(star_template), star_template - star_med, 0.0).astype(np.float32)
            sat_f = sat_stars.astype(np.float32)
            for i in range(n):
                if i == ref_idx:
                    st_i = star_template_clean
                    sat_i = sat_stars
                else:
                    dx_f, dy_f = res_shifts[i]
                    if dx_f != 0.0 or dy_f != 0.0:
                        py, px = np.mgrid[0:h, 0:w].astype(np.float32)
                        st_shifted = map_coordinates(star_template_clean, (py - dy_f, px - dx_f), order=1, mode="constant", cval=0.0)
                        sat_shifted = map_coordinates(sat_f, (py - dy_f, px - dx_f), order=1, mode="constant", cval=0.0)
                    else:
                        st_shifted = star_template_clean
                        sat_shifted = sat_f
                    st_i = _warp_between_wcs(st_shifted, ref_wcs, frames[i]["wcs"], (h, w))
                    st_i = np.where(np.isfinite(st_i), st_i, 0.0)
                    sat_w = _warp_between_wcs(sat_shifted, ref_wcs, frames[i]["wcs"], (h, w))
                    sat_i = np.isfinite(sat_w) & (sat_w > 0.25)
                dog_cube[i] = np.where(sat_i, np.nan, dog_cube[i] - st_i)
            star_subtracted = True
        except Exception:
            star_subtracted = False

    if checkpoint:
        checkpoint("Normalizing radial coronal noise", 62)

    # Step 3: Local 2D MAD noise normalization + Winsorized clipping
    raw_z_cube = np.empty((n, h, w), dtype=np.float32)
    clean_cube = np.empty((n, h, w), dtype=np.float32)
    # Use a shared spatial noise map averaged across frames for stable normalization
    sample_idx = sorted({0, n // 3, (2 * n) // 3, n - 1})
    noise_maps = [_local_noise_map(dog_cube[i], block=64) for i in sample_idx]
    noise_map = np.median(np.stack(noise_maps, axis=0), axis=0).astype(np.float32)

    for i in range(n):
        frame = dog_cube[i]
        fin = np.isfinite(frame)
        med_i, _ = _robust_mad(frame[::5, ::5])
        z = np.full((h, w), np.nan, dtype=np.float32)
        z[fin] = ((frame[fin].astype(np.float64) - med_i) / np.maximum(noise_map[fin].astype(np.float64), 1e-30)).astype(np.float32)
        # Re-scale globally so median MAD is exactly 1.00
        _, z_sig = _robust_mad(z[::5, ::5])
        if z_sig > 0.0 and math.isfinite(z_sig):
            z[fin] /= np.float32(z_sig)
        raw_z_cube[i] = np.where(fin, np.clip(z, np.float32(-100.0), np.float32(999.0)), np.nan)
        clean_cube[i] = np.where(fin, np.clip(z, np.float32(-3.5), np.float32(4.5)), np.nan)

    # Common valid footprint where at least 65% of frames are finite
    common_valid = np.isfinite(clean_cube).sum(axis=0) >= max(4, int(math.ceil(0.65 * n)))
    common_valid_frac = float(common_valid.mean())

    return {
        "frames": frames,
        "clean_cube": clean_cube,
        "raw_z_cube": raw_z_cube,
        "times_s": times_s,
        "mid_jd": mid_jd,
        "span_s": span_s,
        "common_valid_frac": common_valid_frac,
        "star_vx_px_s": star_vx,
        "star_vy_px_s": star_vy,
        "star_res_vx_px_s": star_res_vx,
        "star_res_vy_px_s": star_res_vy,
        "star_subtracted": star_subtracted,
    }


def _downsample_2x(cube: np.ndarray) -> np.ndarray:
    """2x2 mean-preserving pyramid with NaN tolerance for fast coarse blind search."""
    n, h, w = cube.shape
    nh, nw = (h // 2) * 2, (w // 2) * 2
    view = cube[:, :nh, :nw].reshape(n, nh // 2, 2, nw // 2, 2)
    cnt = np.isfinite(view).sum(axis=(2, 4))
    total = np.nansum(view, axis=(2, 4))
    out = np.full((n, nh // 2, nw // 2), np.nan, dtype=np.float32)
    ok = cnt >= 2
    out[ok] = total[ok] / np.sqrt(cnt[ok].astype(np.float32))
    return out


def build_solar_velocity_grid(
    times_s: np.ndarray,
    scale_as: float,
    spec: inst.InstrumentSpec,
    *,
    star_vx_px_s: float = 0.0,
    star_vy_px_s: float = 0.0,
    step_px: float = 2.0,
    max_trials: int = 8000,
    coarse_factor: int = 1,
) -> tuple[np.ndarray, str]:
    """Build deterministic blind 2D velocity grid (px/s in search-cube coordinates),
    excluding zero-motion detector artifacts and sidereal star drift.
    """
    span = float(np.ptp(times_s))
    if span <= 0.0:
        raise ValueError("Zero time span")
    eff_scale = scale_as * coarse_factor
    # Require >= 3.5 native px displacement across the span to beat static/corona residuals
    min_disp_px = 3.5 / coarse_factor
    v_min_as_h = max(spec.min_speed_as_h, min_disp_px * eff_scale * 3600.0 / span)
    v_max_as_h = max(v_min_as_h * 1.5, spec.max_speed_as_h)

    # Adapt step_px cleanly so trial count stays <= max_trials identically across CPU & GPU
    r_max_unit = v_max_as_h * span / (3600.0 * eff_scale)
    eff_step = float(step_px)
    while math.pi * (r_max_unit / eff_step) ** 2 > max_trials * 0.92:
        eff_step *= 1.12

    vel = tracker.velocity_grid(
        times_s, eff_scale, v_min_as_h, v_max_as_h, step_px=eff_step, max_trials=max_trials,
    )
    # Exclude deadzone around sidereal star-drift velocity (accounts for ~2-3% corner distortion)
    svx, svy = star_vx_px_s / coarse_factor, star_vy_px_s / coarse_factor
    star_disp_native = math.hypot(star_vx_px_s, star_vy_px_s) * span
    star_tol_px_s = (max(3.5, 0.06 * star_disp_native) / coarse_factor) / span
    keep = np.hypot(vel[:, 0] - svx, vel[:, 1] - svy) >= star_tol_px_s
    if keep.sum() >= 16:
        vel = vel[keep]
    grid_hash = hashlib.sha256(np.ascontiguousarray(vel, dtype=np.float64).tobytes()).hexdigest()[:16]
    return vel, grid_hash


def _radial_gravity_accel_px_s2(
    x: float, y: float, sun_x: float, sun_y: float, rsun_px: float, dsun_km: float, scale_as: float
) -> tuple[float, float]:
    """Sky-plane radial unit acceleration toward the Sun center for a body at projected r_sky.

    Returns (ax_unit, ay_unit) in px/s^2 corresponding to alpha = 1.0 (in sky plane,
    a_proj = GM_sun / r_sky^2 directed toward (sun_x, sun_y)).
    """
    dx = sun_x - x
    dy = sun_y - y
    r_px = math.hypot(dx, dy)
    if r_px < 2.0 * rsun_px:
        return 0.0, 0.0
    km_per_px = dsun_km * math.radians(scale_as / 3600.0)
    r_km = max(cat.RSUN_KM * 1.5, r_px * km_per_px)
    a_km_s2 = cat.GM_SUN_KM3_S2 / (r_km * r_km)
    a_px_s2 = a_km_s2 / max(1.0, km_per_px)
    return a_px_s2 * (dx / r_px), a_px_s2 * (dy / r_px)


def _sample_trajectory(
    cube: np.ndarray,
    dt: np.ndarray,
    x0: float,
    y0: float,
    vx: float,
    vy: float,
    ax: float = 0.0,
    ay: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly sample standardized cube along quadratic path (x0+vx*dt+0.5*ax*dt^2, ...)."""
    n, h, w = cube.shape
    xs = x0 + vx * dt + 0.5 * ax * dt * dt
    ys = y0 + vy * dt + 0.5 * ay * dt * dt
    vals = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        xi, yi = float(xs[i]), float(ys[i])
        if 1.0 <= xi < w - 2.0 and 1.0 <= yi < h - 2.0:
            x_int, y_int = int(math.floor(xi)), int(math.floor(yi))
            patch = cube[i, y_int:y_int + 2, x_int:x_int + 2]
            if np.isfinite(patch).all():
                fx, fy = xi - x_int, yi - y_int
                vals[i] = (
                    (1.0 - fx) * (1.0 - fy) * patch[0, 0]
                    + fx * (1.0 - fy) * patch[0, 1]
                    + (1.0 - fx) * fy * patch[1, 0]
                    + fx * fy * patch[1, 1]
                )
    return vals, xs, ys


def _clipped_score(vals: np.ndarray, cap: float = 3.5) -> float:
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return -99.0
    c = np.clip(fin, -3.0, cap)
    return float(c.sum() / math.sqrt(len(c)))


def _lbo_score(vals: np.ndarray, cap: float = 3.5) -> float:
    fin = vals[np.isfinite(vals)]
    if fin.size < 2:
        return -99.0
    c = np.clip(fin, -3.0, cap)
    return float((c.sum() - c.max()) / math.sqrt(len(c) - 1))


def _sample_batch_lbo(
    cube: np.ndarray,
    dt: np.ndarray,
    params: np.ndarray,
    *,
    cap: float = 3.5,
    min_valid: int = 4,
) -> np.ndarray:
    """Vectorized bilinear leave-brightest-out score for M trajectories simultaneously.

    params: (M, 6) array of [x0, y0, vx, vy, ax, ay].
    cube: (T, H, W) float32 array (typically training frames only).
    dt: (T,) float64 array of seconds from t_ref.
    """
    m = len(params)
    t_len, h, w = cube.shape
    dt_row = dt[None, :]
    dt2_row = 0.5 * dt_row * dt_row
    xs = params[:, 0:1] + params[:, 2:3] * dt_row + params[:, 4:5] * dt2_row
    ys = params[:, 1:2] + params[:, 3:4] * dt_row + params[:, 5:6] * dt2_row

    in_b = (xs >= 1.0) & (xs < w - 2.0) & (ys >= 1.0) & (ys < h - 2.0)
    xi = np.where(in_b, np.floor(xs), 0.0).astype(np.int32)
    yi = np.where(in_b, np.floor(ys), 0.0).astype(np.int32)
    fx = (xs - xi).astype(np.float32)
    fy = (ys - yi).astype(np.float32)

    t_idx = np.broadcast_to(np.arange(t_len, dtype=np.int32)[None, :], (m, t_len))
    v00 = cube[t_idx, yi, xi]
    v01 = cube[t_idx, yi, xi + 1]
    v10 = cube[t_idx, yi + 1, xi]
    v11 = cube[t_idx, yi + 1, xi + 1]
    ok = in_b & np.isfinite(v00) & np.isfinite(v01) & np.isfinite(v10) & np.isfinite(v11)
    vals = (
        (1.0 - fx) * (1.0 - fy) * np.where(ok, v00, 0.0)
        + fx * (1.0 - fy) * np.where(ok, v01, 0.0)
        + (1.0 - fx) * fy * np.where(ok, v10, 0.0)
        + fx * fy * np.where(ok, v11, 0.0)
    )
    clipped = np.where(ok, np.clip(vals, np.float32(-3.0), np.float32(cap)), np.float32(0.0))
    cnt = ok.sum(axis=1)
    max_v = np.where(ok, clipped, np.float32(-1e9)).max(axis=1)
    tot = clipped.sum(axis=1)
    scores = np.full(m, -1e9, dtype=np.float32)
    good = cnt >= max(2, min_valid)
    scores[good] = (tot[good] - max_v[good]) / np.sqrt((cnt[good] - 1).astype(np.float32))
    return scores


def _refine_and_vet_candidate(
    seed: dict[str, Any],
    prep: dict[str, Any],
    *,
    curved_inner: bool,
    cap: float = 3.5,
    build_cutouts: bool = True,
) -> dict[str, Any] | None:
    """Refine candidate on 2/3 training frames (vectorized), verify on 1/3 hold-out, shifted controls & PSF."""
    cube = prep["clean_cube"]
    raw_z = prep["raw_z_cube"]
    times_s = prep["times_s"]
    frames = prep["frames"]
    n, h, w = cube.shape
    t_ref = float(times_s[0] + 0.5 * np.ptp(times_s))
    dt = times_s - t_ref
    span = float(np.ptp(times_s))
    ref_frame = frames[n // 2]

    # Deterministic 2/3 train / 1/3 hold-out split (hide every 3rd frame)
    held_mask = (np.arange(n) % 3) == 1
    if held_mask.sum() < 2:
        held_mask = np.zeros(n, dtype=bool)
        held_mask[1::3] = True
        held_mask[-2] = True
    train_mask = ~held_mask
    tr_cube = cube[train_mask]
    tr_dt = dt[train_mask]
    min_tr = max(4, int(0.6 * train_mask.sum()))

    x0 = float(seed["x"])
    y0 = float(seed["y"])
    vx = float(seed["vx"])
    vy = float(seed["vy"])

    # Step 1: Vectorized local optimization on TRAINING frames only (prevents hold-out leakage!)
    dv_px = 1.5 / max(1.0, span)
    alphas = np.array((0.0, 0.25, 0.55, 0.85, 1.1) if curved_inner else (0.0,), dtype=float)
    ax_u, ay_u = _radial_gravity_accel_px_s2(
        x0, y0, ref_frame["sun_x"], ref_frame["sun_y"],
        ref_frame["rsun_px"], ref_frame["dsun_km"], ref_frame["scale_as"],
    )

    dxy = np.array((-1.5, 0.0, 1.5), dtype=float)
    dv = np.array((-dv_px, 0.0, dv_px), dtype=float)
    aa, gdx, gdy, gdvx, gdvy = np.meshgrid(alphas, dxy, dxy, dv, dv, indexing="ij")
    grid1 = np.column_stack([
        x0 + gdx.ravel(), y0 + gdy.ravel(),
        vx + gdvx.ravel(), vy + gdvy.ravel(),
        aa.ravel() * ax_u, aa.ravel() * ay_u,
    ])
    sc1 = _sample_batch_lbo(tr_cube, tr_dt, grid1, cap=cap, min_valid=min_tr)
    best_i = int(np.argmax(sc1))
    if sc1[best_i] <= -1e8:
        return None
    bx, by, bvx, bvy, bax, bay = [float(v) for v in grid1[best_i]]
    balpha = float(aa.ravel()[best_i])

    # Sub-pixel polish on training frames only
    dv_fine = 0.5 / max(1.0, span)
    fxy = np.array((-0.5, 0.0, 0.5), dtype=float)
    fdv = np.array((-dv_fine, 0.0, dv_fine), dtype=float)
    gdx2, gdy2, gdvx2, gdvy2 = np.meshgrid(fxy, fxy, fdv, fdv, indexing="ij")
    grid2 = np.column_stack([
        bx + gdx2.ravel(), by + gdy2.ravel(),
        bvx + gdvx2.ravel(), bvy + gdvy2.ravel(),
        np.full(gdx2.size, bax), np.full(gdx2.size, bay),
    ])
    sc2 = _sample_batch_lbo(tr_cube, tr_dt, grid2, cap=cap, min_valid=min_tr)
    best_j = int(np.argmax(sc2))
    if sc2[best_j] > sc1[best_i]:
        bx, by, bvx, bvy, bax, bay = [float(v) for v in grid2[best_j]]

    vals, xs, ys = _sample_trajectory(cube, dt, bx, by, bvx, bvy, bax, bay)
    raw_vals, _, _ = _sample_trajectory(raw_z, dt, bx, by, bvx, bvy, bax, bay)

    used_mask = np.isfinite(vals)
    n_used = int(used_mask.sum())
    min_required = max(5, int(math.ceil(0.60 * n)))
    if n_used < min_required:
        return None

    train_vals = vals[train_mask]
    held_vals = vals[held_mask]
    train_score = _clipped_score(train_vals, cap=cap)
    held_score = _clipped_score(held_vals, cap=cap)
    full_score = _clipped_score(vals, cap=cap)
    lbo_score = _lbo_score(vals, cap=cap)
    odd_score = _clipped_score(vals[::2], cap=cap)
    even_score = _clipped_score(vals[1::2], cap=cap)
    support_n = int((vals[used_mask] > 1.0).sum())
    support_frac = support_n / max(1, n_used)

    # Step 2: Build 41x41 co-added cutout stack (for PSF compactness + local evidence)
    # and 101x101 shifted-path spatial control plane (just like Chang's independent check!)
    ctrl_half = 48
    cut_half = 20
    psf_half = 7
    cy_grid, cx_grid = np.mgrid[-ctrl_half:ctrl_half + 1, -ctrl_half:ctrl_half + 1]
    py_psf, px_psf = np.mgrid[-psf_half:psf_half + 1, -psf_half:psf_half + 1]
    rad_psf = np.hypot(px_psf, py_psf)
    stack_sum = np.zeros((2 * ctrl_half + 1, 2 * ctrl_half + 1), dtype=np.float32)
    stack_cnt = np.zeros((2 * ctrl_half + 1, 2 * ctrl_half + 1), dtype=np.int16)
    psf_stack = np.full((n, 2 * psf_half + 1, 2 * psf_half + 1), np.nan, dtype=np.float32)
    mid_cutout = np.full((2 * cut_half + 1, 2 * cut_half + 1), np.nan, dtype=np.float32)

    for i in range(n):
        xi, yi = int(round(float(xs[i]))), int(round(float(ys[i])))
        y0_src = max(0, yi - ctrl_half)
        y1_src = min(h, yi + ctrl_half + 1)
        x0_src = max(0, xi - ctrl_half)
        x1_src = min(w, xi + ctrl_half + 1)
        if y1_src <= y0_src or x1_src <= x0_src:
            continue
        y0_dst = y0_src - (yi - ctrl_half)
        y1_dst = y0_dst + (y1_src - y0_src)
        x0_dst = x0_src - (xi - ctrl_half)
        x1_dst = x0_dst + (x1_src - x0_src)
        patch = cube[i, y0_src:y1_src, x0_src:x1_src]
        fin = np.isfinite(patch)
        clipped = np.where(fin, np.clip(patch, -3.0, cap), 0.0)
        stack_sum[y0_dst:y1_dst, x0_dst:x1_dst] += clipped
        stack_cnt[y0_dst:y1_dst, x0_dst:x1_dst] += fin.astype(np.int16)
        # Collect unclipped raw-Z PSF stamp for bright-comet-safe median FWHM measurement
        py0, py1 = max(0, yi - psf_half), min(h, yi + psf_half + 1)
        px0, px1 = max(0, xi - psf_half), min(w, xi + psf_half + 1)
        if py1 > py0 and px1 > px0:
            psf_stack[i, py0 - (yi - psf_half):py1 - (yi - psf_half),
                      px0 - (xi - psf_half):px1 - (xi - psf_half)] = raw_z[i, py0:py1, px0:px1]
        if i == n // 2:
            # Extract middle-frame single cutout
            sy0 = max(0, yi - cut_half)
            sy1 = min(h, yi + cut_half + 1)
            sx0 = max(0, xi - cut_half)
            sx1 = min(w, xi + cut_half + 1)
            if sy1 > sy0 and sx1 > sx0:
                dy0 = sy0 - (yi - cut_half)
                dx0 = sx0 - (xi - cut_half)
                mid_cutout[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = cube[i, sy0:sy1, sx0:sx1]

    min_ctrl_cnt = max(4, int(math.ceil(0.55 * n)))
    ctrl_plane = np.full(stack_sum.shape, np.nan, dtype=np.float32)
    ok_plane = stack_cnt >= min_ctrl_cnt
    ctrl_plane[ok_plane] = stack_sum[ok_plane] / np.sqrt(stack_cnt[ok_plane].astype(np.float32))

    # Central peak within 2 px & PSF compactness (rim ratio in 3.5..6.5 px annulus)
    rad = np.hypot(cx_grid, cy_grid)
    core_vals = ctrl_plane[rad <= 2.0]
    core_peak = float(np.nanmax(core_vals)) if np.isfinite(core_vals).any() else full_score
    ann_vals = ctrl_plane[(rad >= 3.5) & (rad <= 6.5)]
    ann_fin = ann_vals[np.isfinite(ann_vals)]
    if ann_fin.size >= 12 and core_peak > 1e-6:
        rim_ratio = float(np.percentile(ann_fin, 90) / core_peak)
        # Measure half-max footprint on unclipped median stack so bright comets (>5 sigma/frame)
        # never flat-top from the SNR cap while cosmic rays are still rejected by the median.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            med_psf = np.nanmedian(psf_stack, axis=0)
        med_core = med_psf[rad_psf <= 2.0]
        med_peak = float(np.nanmax(med_core)) if np.isfinite(med_core).any() else 0.0
        if med_peak > 1.5:
            half_mask = (rad_psf <= 6.0) & np.isfinite(med_psf) & (med_psf >= 0.5 * med_peak)
            fwhm_px = float(2.0 * math.sqrt(max(1.0, float(half_mask.sum())) / math.pi))
        else:
            half_mask = (rad <= 6.0) & np.isfinite(ctrl_plane) & (ctrl_plane >= 0.5 * core_peak)
            fwhm_px = float(2.0 * math.sqrt(max(1.0, float(half_mask.sum())) / math.pi))
    else:
        rim_ratio = 1.0
        fwhm_px = 9.9

    # Shifted-path spatial controls (every 5 px outside r >= 10 px, matching Chang's test)
    ctrl_scores = []
    for dy_c in range(-ctrl_half + 3, ctrl_half - 2, 5):
        for dx_c in range(-ctrl_half + 3, ctrl_half - 2, 5):
            if math.hypot(dx_c, dy_c) < 10.0:
                continue
            sub = ctrl_plane[ctrl_half + dy_c - 2:ctrl_half + dy_c + 3, ctrl_half + dx_c - 2:ctrl_half + dx_c + 3]
            if np.isfinite(sub).any():
                ctrl_scores.append(float(np.nanmax(sub)))
    controls_tested = len(ctrl_scores)
    controls_as_strong = int(sum(1 for sc in ctrl_scores if sc >= core_peak))
    max_control_score = float(max(ctrl_scores)) if ctrl_scores else 0.0

    # Compute exact astrometric trajectory in celestial ICRF (RA, Dec) + solar polar (R_sun, PA)
    points = []
    ras, decs, jds = [], [], []
    for i in range(n):
        if not used_mask[i]:
            continue
        xi, yi = float(xs[i]), float(ys[i])
        try:
            ra_i, dec_i = frames[i]["wcs"].all_pix2world(xi, yi, 0)
            ra_i, dec_i = float(ra_i) % 360.0, float(dec_i)
            if not (math.isfinite(ra_i) and math.isfinite(dec_i)):
                continue
        except Exception:
            continue
        ras.append(ra_i)
        decs.append(dec_i)
        jds.append(float(frames[i]["mid_jd"]))
        pt_snr = float(raw_vals[i]) if math.isfinite(raw_vals[i]) else float(vals[i])
        pt_snr = max(-999.0, min(999.0, pt_snr)) if math.isfinite(pt_snr) else 0.0
        points.append([
            int(i),
            round(ra_i % 360.0, 5),
            round(max(-90.0, min(90.0, dec_i)), 5),
            round(max(-99.0, min(9999.0, xi)), 2),
            round(max(-99.0, min(9999.0, yi)), 2),
            round(pt_snr, 2),
            bool(held_mask[i]),
        ])
    if len(points) < min_required:
        return None

    # Celestial sky-plane motion (east_as_h, north_as_h, speed_as_h) at exact ref_frame epoch
    dt_mid_s = float(dt[n // 2])
    bx_mid = float(bx + bvx * dt_mid_s + 0.5 * bax * dt_mid_s * dt_mid_s)
    by_mid = float(by + bvy * dt_mid_s + 0.5 * bay * dt_mid_s * dt_mid_s)
    mid_jd_val = float(ref_frame["mid_jd"])
    try:
        mid_ra_v, mid_dec_v = ref_frame["wcs"].all_pix2world(bx_mid, by_mid, 0)
        mid_ra, mid_dec = float(mid_ra_v) % 360.0, float(mid_dec_v)
        if not (math.isfinite(mid_ra) and math.isfinite(mid_dec)):
            raise ValueError("Non-finite midpoint sky coordinates")
    except Exception:
        mid_idx = len(points) // 2
        mid_ra, mid_dec = ras[mid_idx], decs[mid_idx]
    t_h = (np.asarray(jds, dtype=float) - mid_jd_val) * 24.0
    t_mean = float(t_h.mean())
    dt_h = t_h - t_mean
    denom = float(np.sum(dt_h * dt_h))
    if denom <= 0.0:
        return None
    dra_unwrap = ((np.asarray(ras, dtype=float) - mid_ra + 180.0) % 360.0) - 180.0
    east_as = dra_unwrap * math.cos(math.radians(mid_dec)) * 3600.0
    north_as = (np.asarray(decs, dtype=float) - mid_dec) * 3600.0
    east_as_h = float(np.sum(dt_h * (east_as - east_as.mean())) / denom)
    north_as_h = float(np.sum(dt_h * (north_as - north_as.mean())) / denom)
    speed_as_h = math.hypot(east_as_h, north_as_h)

    # Solar polar coordinates & radial/tangential velocity (R_sun/h)
    r0, pa0 = inst.pixel_to_solar_polar(frames[points[0][0]], points[0][3], points[0][4])
    r1, pa1 = inst.pixel_to_solar_polar(frames[points[-1][0]], points[-1][3], points[-1][4])
    r_mid, pa_mid = inst.pixel_to_solar_polar(ref_frame, bx_mid, by_mid)
    span_h = max(1e-4, (jds[-1] - jds[0]) * 24.0)
    vr_rsun_h = (r1 - r0) / span_h
    dpa_rad = math.radians(((pa1 - pa0 + 180.0) % 360.0) - 180.0)
    vt_rsun_h = r_mid * dpa_rad / span_h

    # Check velocity distance from EXACT LOCAL sidereal star drift at (bx, by)
    # against BOTH pure WCS drift and empirically polished drift so residual star halos
    # can never slip through across telemetry gaps or wide-field optical projection gradients.
    wcs_svx, wcs_svy = inst.sidereal_drift_velocity(frames, x=bx, y=by)
    loc_svx = wcs_svx + float(prep.get("star_res_vx_px_s", 0.0))
    loc_svy = wcs_svy + float(prep.get("star_res_vy_px_s", 0.0))
    used_span_s = max(1.0, (jds[-1] - jds[0]) * 86400.0)
    star_disp_native = max(math.hypot(wcs_svx, wcs_svy), math.hypot(loc_svx, loc_svy)) * used_span_s
    star_diff_px = min(
        math.hypot(bvx - wcs_svx, bvy - wcs_svy),
        math.hypot(bvx - loc_svx, bvy - loc_svy),
    ) * used_span_s
    det_disp_px = math.hypot(bvx, bvy) * used_span_s

    # Strict multi-layer quality gate (calibrated against real SOHO/CCOR-1/PUNCH/WISPR/HI1 FITS:
    # point-like comets/asteroids have rim_ratio ~0.05-0.25 and fwhm_px ~2.2-3.4;
    # diffuse coronal streamer/CME knots have rim_ratio >=0.35 and fwhm_px >=4.1).
    quality = bool(
        n_used >= min_required
        and full_score >= 6.0
        and train_score >= 5.0
        and held_score >= 2.8
        and lbo_score >= 5.0
        and min(odd_score, even_score) >= 2.5
        and support_frac >= 0.50
        and rim_ratio <= 0.32
        and fwhm_px <= 3.9
        and controls_tested >= 60
        and controls_as_strong <= max(1, int(0.005 * controls_tested))
        and star_diff_px >= max(5.5, 0.22 * star_disp_native)
        and det_disp_px >= 3.0
    )

    dt_utc = datetime.fromtimestamp((mid_jd_val - 2440587.5) * 86400.0, tz=UTC)
    doy = float(dt_utc.timetuple().tm_yday)
    obj_class = cat.classify_solar_object(
        r_rsun=r_mid, pa_deg=pa_mid, vr_rsun_h=vr_rsun_h,
        vt_rsun_h=vt_rsun_h, speed_as_h=speed_as_h, day_of_year=doy,
    )

    result: dict[str, Any] = {
        "epoch_jd_utc": round(mid_jd_val, 6),
        "ra_deg": round(mid_ra % 360.0, 5),
        "dec_deg": round(max(-90.0, min(90.0, mid_dec)), 5),
        "east_as_h": round(max(-29999.0, min(29999.0, east_as_h)), 2),
        "north_as_h": round(max(-29999.0, min(29999.0, north_as_h)), 2),
        "speed_as_h": round(max(0.0, min(29999.0, speed_as_h)), 2),
        "x_px": round(max(-99.0, min(9999.0, bx_mid)), 2),
        "y_px": round(max(-99.0, min(9999.0, by_mid)), 2),
        "vx_px_h": round(max(-9999.0, min(9999.0, bvx * 3600.0)), 3),
        "vy_px_h": round(max(-9999.0, min(9999.0, bvy * 3600.0)), 3),
        "gravity_alpha": round(max(0.0, min(3.0, balpha)), 2),
        "r_rsun": round(max(0.0, min(599.0, r_mid)), 3),
        "pa_deg": round(pa_mid % 360.0, 2),
        "vr_rsun_h": round(max(-49.9, min(49.9, vr_rsun_h)), 4),
        "vt_rsun_h": round(max(-49.9, min(49.9, vt_rsun_h)), 4),
        "n_used": n_used,
        "support_n": support_n,
        "full_score": round(max(-99.0, min(999.0, full_score)), 2),
        "train_score": round(max(-99.0, min(999.0, train_score)), 2),
        "held_score": round(max(-99.0, min(999.0, held_score)), 2),
        "lbo_score": round(max(-99.0, min(999.0, lbo_score)), 2),
        "odd_score": round(max(-99.0, min(999.0, odd_score)), 2),
        "even_score": round(max(-99.0, min(999.0, even_score)), 2),
        "rim_ratio": round(max(-49.9, min(49.9, rim_ratio)), 3),
        "fwhm_px": round(max(0.0, min(99.9, fwhm_px)), 2),
        "controls_tested": controls_tested,
        "controls_as_strong": controls_as_strong,
        "max_control_score": round(max(-99.0, min(999.0, max_control_score)), 2),
        "object_class": obj_class,
        "status": "unmatched",
        "name": "",
        "quality": quality,
        "points": points,
    }
    if build_cutouts:
        crop = slice(ctrl_half - cut_half, ctrl_half + cut_half + 1)
        result["_cutout_stack"] = np.where(np.isfinite(ctrl_plane[crop, crop]), np.round(ctrl_plane[crop, crop], 2), 0.0).tolist()
        result["_cutout_single"] = np.where(np.isfinite(mid_cutout), np.round(mid_cutout, 2), 0.0).tolist()
    return result


def _deduplicate_candidates(
    cands: list[dict[str, Any]], min_sep_px: float = 10.0, *, prefer_grid: bool = False,
) -> list[dict[str, Any]]:
    """Keep highest-scoring non-overlapping trajectories."""
    ordered = sorted(cands, key=lambda c: (
        c["quality"], prefer_grid and "proposal" not in c, c["full_score"], c["held_score"],
    ), reverse=True)
    kept: list[dict[str, Any]] = []
    for c in ordered:
        duplicate = False
        for k in kept:
            pos_sep = math.hypot(c["x_px"] - k["x_px"], c["y_px"] - k["y_px"])
            vel_sep = math.hypot(c["vx_px_h"] - k["vx_px_h"], c["vy_px_h"] - k["vy_px_h"])
            if pos_sep <= min_sep_px and vel_sep <= 12.0:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)
    return kept


def _native_candidates(prep, times_s, *, include_masked, build_cutouts):
    """Native C2 proposals passing the original spatial and trajectory gates."""
    from photometry_app.core.solar_peak_tracks import peak_seeds
    trial = dict(prep, times_s=times_s)
    candidates = []
    for masked in ((False, True) if include_masked else (False,)):
        seeds = peak_seeds(prep, times_s, limit=64 if masked else 96, masked=masked)
        for seed in seeds:
            c = _refine_and_vet_candidate(
                seed, trial, curved_inner=True, cap=3.5, build_cutouts=build_cutouts,
            )
            if c is not None and c["quality"] and c["controls_as_strong"] == 0:
                c["proposal"] = "native_mask" if masked else "native_edge"
                candidates.append(c)
    return candidates


def _merge_native_candidates(grid, extra, *, mask_aware):
    if not mask_aware:
        return _deduplicate_candidates(grid + extra)
    from photometry_app.core.solar_peak_tracks import passes_supplement_checks
    # A new proposal must never displace a quality-passing grid result, even
    # when the 64-row output limit is reached.
    additions = [c for c in extra if passes_supplement_checks(c)]
    return _deduplicate_candidates(grid + additions, prefer_grid=True)


def _search_pass(
    prep: dict[str, Any],
    times_s: np.ndarray,
    *,
    backend: str = "auto",
    gpu_pace=None,
    max_seeds: int = 80,
    supplement: bool = False,
    mask_aware: bool = False,
    coarse_mode: bool = True,
    build_cutouts: bool = True,
    checkpoint: Callable[[str, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one deterministic blind shift-and-stack sweep + native refinement/vetting."""
    cube = prep["clean_cube"]
    frames = prep["frames"]
    spec = frames[0]["spec"]
    scale_as = float(frames[0]["scale_as"])
    n, h, w = cube.shape

    # Decide coarse 2x pyramid vs direct native search based on image size & velocity volume
    span = float(np.ptp(times_s))
    r_max_native = spec.max_speed_as_h * span / (3600.0 * scale_as)
    est_native_trials = math.pi * (r_max_native / 2.0) ** 2
    use_coarse = bool(coarse_mode and (max(h, w) >= 1024) and (est_native_trials > 3000 or max(h, w) > 1200))

    if use_coarse:
        search_cube = _downsample_2x(cube)
        cf = 2
        # Cube is already DoG point-matched; keep tracker smoothing light so diffuse CME
        # blobs do not outscore compact point-like comets and asteroids.
        fwhm_search = 0.95
        step_px = 1.2
        max_trials = 12000
        thresh = 4.4
    else:
        search_cube = cube
        cf = 1
        fwhm_search = min(1.4, spec.psf_fwhm_px * 0.65)
        step_px = 2.0
        max_trials = 8000
        thresh = 5.0

    vel, grid_hash = build_solar_velocity_grid(
        times_s,
        scale_as,
        spec,
        star_vx_px_s=prep["star_vx_px_s"],
        star_vy_px_s=prep["star_vy_px_s"],
        step_px=step_px,
        max_trials=max_trials,
        coarse_factor=cf,
    )

    # Replace transient single-frame NaNs inside common valid region with 0.0 so 1 cosmic-ray/star-core
    # masked pixel in 1 frame never invalidates a 12-frame trajectory. Also filter out any dead/flat
    # telemetry frames that lack measurable pixel dispersion before invoking the tracker.
    def _usable_frame_indices(arr: np.ndarray) -> list[int]:
        good_idx = []
        for fi in range(arr.shape[0]):
            sub = arr[fi, ::4, ::4]
            fin = sub[np.isfinite(sub)]
            if fin.size >= 64:
                med = float(np.median(fin))
                mad = float(np.median(np.abs(fin - med)))
                if math.isfinite(mad) and mad > 0.0:
                    good_idx.append(fi)
        return good_idx

    common_ok = np.isfinite(search_cube).sum(axis=0) >= max(4, int(math.ceil(0.60 * n)))
    track_cube_all = np.where(common_ok[None, :, :], np.nan_to_num(search_cube, nan=0.0), np.nan).astype(np.float32)
    usable_idx = _usable_frame_indices(track_cube_all)
    if len(usable_idx) < 4:
        # Never report a negative detection when no search was performed.
        raise InsufficientSolarData("Too few usable solar frames to run the tracker")
    if len(usable_idx) < n:
        track_cube = track_cube_all[usable_idx]
        search_times_s = times_s[usable_idx]
    else:
        track_cube = track_cube_all
        search_times_s = times_s

    res = tracker.search(
        track_cube,
        search_times_s,
        vel,
        fwhm=fwhm_search,
        exposure_s=0.0,
        threshold=thresh,
        backend=backend,
        max_candidates=max_seeds,
        min_sep_px=max(5.0, 10.0 / cf),
        cap=3.5,
        gpu_pace=gpu_pace,
    )

    raw_seeds = []
    for s in res["candidates"]:
        raw_seeds.append({
            "x": float(s["x"]) * cf + (0.5 if cf == 2 else 0.0),
            "y": float(s["y"]) * cf + (0.5 if cf == 2 else 0.0),
            "vx": float(s["vx"]) * cf,
            "vy": float(s["vy"]) * cf,
            "coarse_score": float(s["score"]),
        })

    # For inner coronagraphs with long spans (> 2.0 h), also scan overlapping ~1.3h sub-windows
    # at native resolution (on <=1024px cameras) so fast & curved faint sungrazers never suffer
    # 2x-pyramid Mexican-hat cancellation or velocity-grid straddling!
    if spec.curved_inner and span > 7200.0 and n >= 10:
        half_n = max(6, n // 2 + 1)
        sub_native = (max(h, w) <= 1100)
        sub_cf = 1 if sub_native else cf
        if sub_native:
            sub_ok = np.isfinite(cube).sum(axis=0) >= max(4, int(math.ceil(0.60 * n)))
            sub_cube_full = np.where(sub_ok[None, :, :], np.nan_to_num(cube, nan=0.0), np.nan).astype(np.float32)
            sub_fwhm = 1.25
            sub_step = 2.4
            sub_trials = 7500
            sub_thresh = 4.5
        else:
            sub_cube_full = track_cube_all
            sub_fwhm = fwhm_search
            sub_step = 1.2
            sub_trials = 6000
            sub_thresh = thresh
        for sl in (slice(0, half_n), slice(n - half_n, n)):
            sub_slice = sub_cube_full[sl]
            sub_t_all = times_s[sl]
            sub_good = _usable_frame_indices(sub_slice)
            if len(sub_good) < 4:
                continue
            sub_slice = sub_slice[sub_good]
            sub_t = sub_t_all[sub_good]
            sub_vel, _ = build_solar_velocity_grid(
                sub_t, scale_as, spec,
                star_vx_px_s=prep["star_vx_px_s"], star_vy_px_s=prep["star_vy_px_s"],
                step_px=sub_step, max_trials=sub_trials, coarse_factor=sub_cf,
            )
            sub_res = tracker.search(
                sub_slice, sub_t, sub_vel,
                fwhm=sub_fwhm, exposure_s=0.0, threshold=sub_thresh,
                backend=res["backend"], max_candidates=max_seeds // 2,
                min_sep_px=max(5.0, 10.0 / sub_cf), cap=3.5, gpu_pace=gpu_pace,
            )
            t_mid_full = float(times_s[0] + 0.5 * span)
            t_mid_sub = float(sub_t[0] + 0.5 * np.ptp(sub_t))
            dt_shift = t_mid_full - t_mid_sub
            for s in sub_res["candidates"]:
                vx_n, vy_n = float(s["vx"]) * sub_cf, float(s["vy"]) * sub_cf
                raw_seeds.append({
                    "x": float(s["x"]) * sub_cf + vx_n * dt_shift,
                    "y": float(s["y"]) * sub_cf + vy_n * dt_shift,
                    "vx": vx_n,
                    "vy": vy_n,
                    "coarse_score": float(s["score"]),
                })

    # Refine & rigorously vet every seed on full native cube
    prep_t = dict(prep, times_s=times_s)
    vetted = []
    for seed in raw_seeds:
        c = _refine_and_vet_candidate(
            seed, prep_t, curved_inner=spec.curved_inner, cap=3.5, build_cutouts=build_cutouts,
        )
        if c is not None and (c["quality"] or c["full_score"] >= 6.0):
            vetted.append(c)

    if (supplement or mask_aware) and spec.code == "soho_c2" and len(usable_idx) == n:
        extra = _native_candidates(prep, times_s, include_masked=mask_aware, build_cutouts=build_cutouts)
        dedup = _merge_native_candidates(vetted, extra, mask_aware=mask_aware)
    else:
        dedup = _deduplicate_candidates(vetted)
    meta = {
        "backend": str(res["backend"]),
        "coarse_factor": cf,
        "n_velocities": int(len(vel)),
        "grid_hash": grid_hash,
        "raw_seeds": len(raw_seeds),
        "usable_frames": len(usable_idx),
        "search_s": round(float(res["elapsed_s"]), 3),
    }
    return dedup, meta


def _mask_control_permutations(times_s, file_ids, count=1):
    """Break temporal order while keeping tracker and vetter on one pivot.

    The native vetter measures time from the first exposure plus half the
    span. Keep the first timestamp fixed and derange the remaining epochs.
    """
    rng = np.random.default_rng(int(hashlib.sha256("".join(file_ids).encode()).hexdigest()[:16], 16))
    result = []
    idx = np.arange(len(times_s))
    for _ in range(5000):
        p = np.r_[0, rng.permutation(idx[1:])]
        if np.any(p[1:] == idx[1:]) or abs(np.corrcoef(times_s, times_s[p])[0, 1]) > .25:
            continue
        if p.tolist() not in result:
            result.append(p.tolist())
        if len(result) == count:
            return result
    raise InsufficientSolarData("No sufficiently disordered timestamp control for this cadence")


def _deranged_times(times_s: np.ndarray, seed_text: str) -> np.ndarray:
    """Deterministic strongly-shuffled timestamp permutation for null false-alarm control."""
    n = len(times_s)
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    best_perm = np.arange(n)
    best_corr = 2.0
    idx = np.arange(n, dtype=float)
    for _ in range(32):
        perm = rng.permutation(n)
        if np.any(perm == np.arange(n)):
            continue
        corr = abs(float(np.corrcoef(idx, perm.astype(float))[0, 1]))
        if corr < best_corr:
            best_corr = corr
            best_perm = perm
    return times_s[best_perm]


def _lasco_positions(frames, points):
    """NRL reports native 1024 detector coordinates at exposure start."""
    positions = []
    for i, _, _, x, y, *_ in points:
        frame = frames[i]
        factor = frame["bin_factor"]
        if tuple(dim * factor for dim in frame["shape"]) != (1024, 1024):
            continue
        t = (frame["mid_jd"] - 2440587.5)*86400 - frame["exptime_s"]/2
        positions.append((t, (x+.5)*factor-.5, (y+.5)*factor-.5))
    return positions


def _screen_candidates(
    candidates: list[dict[str, Any]],
    prep: dict[str, Any],
    *,
    known_catalog: Sequence[dict[str, Any]] | None = None,
    skybot_enabled: bool = False,
    supplement: bool = False,
) -> tuple[int, list[dict[str, Any]]]:
    """Screen candidates against offline planets, known Sungrazers/reports, and optional SkyBoT."""
    frames = prep["frames"]
    ref = frames[len(frames) // 2]
    spec = ref["spec"]
    mid_jd = float(ref["mid_jd"])
    planets = cat.planet_positions_for_observer(mid_jd, hae_xyz_km=ref["hae_km"], l1_offset=spec.code.startswith("soho_"))

    skybot_queue = []
    for idx, c in enumerate(candidates, 1):
        c["id"] = f"sol-{idx:03d}"
        # 1. Offline planet check (exact from spacecraft vector!)
        planet_hit = None
        best_psep = float("inf")
        for pl in planets:
            sep = cat.sky_separation_arcsec(c["ra_deg"], c["dec_deg"], float(pl["ra_deg"]), float(pl["dec_deg"]))
            # Allow generous tolerance for bright planet saturation spikes & PSF wings
            tol = max(600.0, 15.0 * ref["scale_as"])
            if sep <= tol and sep < best_psep:
                best_psep = sep
                planet_hit = str(pl["name"])
        if planet_hit is not None:
            c["status"] = "known_planet"
            c["name"] = planet_hit
            continue

        # 2. Offline Sungrazer confirmed + reported + Chang 54 catalog check
        track = None
        if supplement and spec.code in ("soho_c2", "soho_c3"):
            track = _lasco_positions(frames, c["points"])
        sg = cat.match_known_sungrazer(
            c["epoch_jd_utc"], c["ra_deg"], c["dec_deg"],
            x_px=c["x_px"], y_px=c["y_px"], instrument=spec.code,
            catalog=known_catalog, track=track,
        )
        if sg is not None:
            c["status"] = sg["status"]
            c["name"] = sg["name"]
            if track is not None:
                c["catalog_match"] = sg
            if track is None or sg["status"] != "possible_known_comet":
                continue

        if c["quality"]:
            skybot_queue.append(c)

    # 3. Optional SkyBoT check for Earth-vicinity cameras (SOHO, GOES-19, PUNCH)
    skybot_covered = 1
    if skybot_enabled and spec.earth_vicinity and skybot_queue:
        center_ra, center_dec = inst.frame_center_radec(ref)
        h, w = ref["shape"]
        fov_rad_deg = 0.5 * math.hypot(h, w) * ref["scale_as"] / 3600.0
        ok, verdicts = cat.screen_tracks_skybot(
            skybot_queue,
            epoch_jd_utc=mid_jd,
            field_ra_deg=center_ra,
            field_dec_deg=center_dec,
            radius_deg=min(4.5, max(0.5, fov_rad_deg)),
            observer_code="500",
            match_arcsec=max(180.0, 8.0 * ref["scale_as"]),
        )
        if ok:
            for c in skybot_queue:
                if c["id"] in verdicts:
                    c["status"], c["name"] = verdicts[c["id"]]
        else:
            skybot_covered = 0
            for c in skybot_queue:
                if c["status"] == "unmatched":
                    c["status"] = "unverified"
    return skybot_covered, candidates


def analyse_solar_batch(
    batch: dict[str, Any],
    paths: Sequence[Path | str],
    hashes: Sequence[str] | None = None,
    *,
    backend: str = "auto",
    gpu_pace=None,
    subtract_stars: bool = True,
    skybot_enabled: bool = False,
    known_catalog: Sequence[dict[str, Any]] | None = None,
    run_shuffled: bool = True,
    supplement: bool = False,
    mask_aware: bool = False,
    checkpoint: Callable[[str, int], None] | None = None,
    preview_dir: Path | None = None,
    on_preview: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a blind survey. Opt in to native recovery and position matching
    for local research only. mask_aware includes both native passes with
    stricter checks. Existing network units retain their replay contract.
    """
    t0 = time.perf_counter()
    instrument = str(batch["instrument"])
    if mask_aware and instrument != "soho_c2":
        raise ValueError("Mask-aware recovery requires LASCO C2")
    if instrument not in inst.INSTRUMENTS:
        raise ValueError(f"Unsupported solar instrument: {instrument}")
    if len(paths) < 5:
        raise ValueError("Expected at least 5 FITS frames")

    if checkpoint:
        checkpoint("Reading calibrated solar FITS frames", 48)
    frames = [inst.read_solar_frame(p, instrument) for p in paths]

    prep = prepare_solar_cube(frames, subtract_stars=subtract_stars, checkpoint=checkpoint)
    if prep["common_valid_frac"] < 0.08:
        raise InsufficientSolarData("Insufficient usable coronal field after masking")

    if preview_dir is not None:
        try:
            from photometry_app.core import solar_preview
            field_pv = solar_preview.render_field_preview(prep, Path(preview_dir), batch_id=str(batch.get("id") or ""))
            if field_pv and on_preview:
                on_preview(field_pv)
        except Exception:
            pass

    if checkpoint:
        checkpoint("Running multi-velocity blind shift-and-stack", 68)
    candidates, search_meta = _search_pass(
        prep, prep["times_s"], backend=backend, gpu_pace=gpu_pace,
        max_seeds=180, coarse_mode=True, build_cutouts=True, checkpoint=checkpoint,
        supplement=supplement, mask_aware=mask_aware,
    )

    raw_shuffled = 0
    quality_shuffled = 0
    if run_shuffled:
        if checkpoint:
            checkpoint("Running time-shuffled false-alarm control", 82)
        seed_text = f"{batch.get('id', 'solar')}|{'|'.join(hashes or [Path(p).name for p in paths])}"
        if mask_aware:
            file_ids = hashes or [Path(p).name for p in paths]
            perm = _mask_control_permutations(prep["times_s"], file_ids)[0]
            shuf_t = prep["times_s"][perm]
        else:
            shuf_t = _deranged_times(prep["times_s"], seed_text)
        shuf_cands, _ = _search_pass(
            prep, shuf_t, backend=search_meta["backend"], gpu_pace=gpu_pace,
            max_seeds=180 if mask_aware else 48, coarse_mode=True, build_cutouts=False,
            supplement=supplement, mask_aware=mask_aware,
        )
        raw_shuffled = len(shuf_cands)
        quality_shuffled = sum(1 for c in shuf_cands if c["quality"])

    if checkpoint:
        checkpoint("Screening planets, Sungrazers and catalogs", 91)
    coverage, screened = _screen_candidates(
        candidates, prep, known_catalog=known_catalog, skybot_enabled=skybot_enabled,
        supplement=supplement or mask_aware,
    )
    # Strip private cutout arrays into a separate local-evidence map so wire payloads stay compact
    cutouts = {}
    wire_candidates = []
    for c in screened[:64]:
        item = dict(c)
        c_stack = item.pop("_cutout_stack", None)
        c_single = item.pop("_cutout_single", None)
        if c_stack is not None:
            cutouts[item["id"]] = {"stack": c_stack, "single": c_single}
        wire_candidates.append(item)

    ref = prep["frames"][len(prep["frames"]) // 2]
    center_ra, center_dec = inst.frame_center_radec(ref)

    if preview_dir is not None:
        try:
            from photometry_app.core import solar_preview
            qual_cands = [c for c in wire_candidates if c.get("quality")]
            if qual_cands:
                # Prefer top unmatched lead; otherwise highlight the strongest detected comet/object
                unmatched_q = [c for c in qual_cands if c.get("status") == "unmatched"]
                best_pv_cand = unmatched_q[0] if unmatched_q else qual_cands[0]
                cand_pv = solar_preview.render_candidate_preview(
                    best_pv_cand, prep, Path(preview_dir), batch_id=str(batch.get("id") or ""),
                )
                if cand_pv and on_preview:
                    on_preview(cand_pv)
        except Exception:
            pass

    return {
        "engine": PIPELINE_VERSION + ("-mask" if mask_aware else "-native" if supplement else ""),
        "id": str(batch.get("id") or ""),
        "instrument": instrument,
        "observatory": ref["spec"].observatory,
        "camera": ref["spec"].camera,
        "backend": search_meta["backend"],
        "coarse_factor": search_meta["coarse_factor"],
        "n_velocities": search_meta["n_velocities"],
        "grid_hash": search_meta["grid_hash"],
        "n_frames": len(prep["frames"]),
        "span_hours": round(prep["span_s"] / 3600.0, 3),
        "epoch_start_jd": round(float(prep["mid_jd"][0]), 6),
        "epoch_end_jd": round(float(prep["mid_jd"][-1]), 6),
        "center_ra_deg": round(center_ra, 4),
        "center_dec_deg": round(center_dec, 4),
        "scale_as": round(float(ref["scale_as"]), 3),
        "common_valid_frac": round(prep["common_valid_frac"], 4),
        "star_subtracted": bool(prep["star_subtracted"]),
        "star_vx_px_h": round(prep["star_vx_px_s"] * 3600.0, 3),
        "star_vy_px_h": round(prep["star_vy_px_s"] * 3600.0, 3),
        "coverage": int(coverage),
        "raw_shuffled": int(raw_shuffled),
        "quality_shuffled": int(quality_shuffled),
        "candidates": wire_candidates,
        "cutouts": cutouts,
        "hashes": list(hashes) if hashes is not None else [],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def analyse_solar_followup(
    batch: dict[str, Any],
    paths: Sequence[Path | str],
    hashes: Sequence[str] | None = None,
    *,
    subtract_stars: bool = True,
    checkpoint: Callable[[str, int], None] | None = None,
    preview_dir: Path | None = None,
    on_preview: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Check a predicted cross-observatory trajectory in a second spacecraft/camera."""
    t0 = time.perf_counter()
    instrument = str(batch["instrument"])
    if instrument not in inst.INSTRUMENTS:
        raise ValueError(f"Unsupported solar instrument: {instrument}")
    pred = batch["prediction"]
    pred_epoch = float(pred["epoch_jd_utc"])
    pred_ra = float(pred["ra_deg"])
    pred_dec = float(pred["dec_deg"])
    pred_east = float(pred["east_as_h"])
    pred_north = float(pred["north_as_h"])
    search_rad_as = float(pred.get("radius_arcsec", 300.0))

    if checkpoint:
        checkpoint("Reading follow-up solar FITS frames", 48)
    frames = [inst.read_solar_frame(p, instrument) for p in paths]
    prep = prepare_solar_cube(frames, subtract_stars=subtract_stars, checkpoint=checkpoint)
    if preview_dir is not None:
        try:
            from photometry_app.core import solar_preview
            field_pv = solar_preview.render_field_preview(prep, Path(preview_dir), batch_id=str(batch.get("id") or ""))
            if field_pv and on_preview:
                on_preview(field_pv)
        except Exception:
            pass
    ref = prep["frames"][len(prep["frames"]) // 2]
    n = len(prep["frames"])
    dt_h_ref = (ref["mid_jd"] - pred_epoch) * 24.0
    ra_at_ref = (pred_ra + dt_h_ref * pred_east / (3600.0 * max(0.05, math.cos(math.radians(pred_dec))))) % 360.0
    dec_at_ref = max(-89.9, min(89.9, pred_dec + dt_h_ref * pred_north / 3600.0))

    # Project predicted position and velocity into target camera pixel coordinates
    # (detector-frame velocity = celestial-plane sky motion + local sidereal star drift).
    x_pred, y_pred = ref["wcs"].all_world2pix(ra_at_ref, dec_at_ref, 0)
    x_pred, y_pred = float(x_pred), float(y_pred)
    dt_step_h = 0.5
    ra_p2 = (ra_at_ref + dt_step_h * pred_east / (3600.0 * max(0.05, math.cos(math.radians(dec_at_ref))))) % 360.0
    dec_p2 = max(-89.9, min(89.9, dec_at_ref + dt_step_h * pred_north / 3600.0))
    x2, y2 = ref["wcs"].all_world2pix(ra_p2, dec_p2, 0)
    svx_loc, svy_loc = inst.sidereal_drift_velocity(prep["frames"], x=x_pred, y=y_pred)
    svx_loc += float(prep.get("star_res_vx_px_s", 0.0))
    svy_loc += float(prep.get("star_res_vy_px_s", 0.0))
    vx_pred = (float(x2) - x_pred) / (dt_step_h * 3600.0) + svx_loc
    vy_pred = (float(y2) - y_pred) / (dt_step_h * 3600.0) + svy_loc
    # Anchor initial seed at _refine_and_vet_candidate's t_ref = 0.5 * (t[0] + t[-1])
    times_s = prep["times_s"]
    t_ref = float(times_s[0] + 0.5 * np.ptp(times_s))
    dt_to_tref = t_ref - float(times_s[n // 2])
    x_seed0 = x_pred + vx_pred * dt_to_tref
    y_seed0 = y_pred + vy_pred * dt_to_tref

    if checkpoint:
        checkpoint("Testing predicted cross-observatory path", 78)
    h, w = ref["shape"]
    in_bounds = (12.0 <= x_pred < w - 12.0) and (12.0 <= y_pred < h - 12.0)
    best_cand = None
    if in_bounds:
        rad_px = max(3.0, min(25.0, search_rad_as / max(1.0, ref["scale_as"])))
        step = max(2.0, rad_px / 4.0)
        offsets = np.arange(-rad_px, rad_px + 0.1, step)
        best_score = -1e9
        for dy in offsets:
            for dx in offsets:
                if math.hypot(dx, dy) > rad_px + 1e-6:
                    continue
                seed = {"x": x_seed0 + dx, "y": y_seed0 + dy, "vx": vx_pred, "vy": vy_pred}
                c = _refine_and_vet_candidate(
                    seed, prep, curved_inner=ref["spec"].curved_inner, cap=3.5, build_cutouts=True,
                )
                if c is not None and c["full_score"] > best_score:
                    best_score = c["full_score"]
                    best_cand = c

    supported = bool(
        best_cand is not None
        and best_cand["full_score"] >= 5.0
        and best_cand["held_score"] >= 2.2
        and best_cand["controls_as_strong"] <= max(1, int(0.01 * max(1, best_cand["controls_tested"])))
    )
    cutouts = {}
    wire_cands = []
    if best_cand is not None:
        best_cand["id"] = "sol-fup-001"
        best_cand["status"] = "unmatched"
        c_stack = best_cand.pop("_cutout_stack", None)
        c_single = best_cand.pop("_cutout_single", None)
        if c_stack is not None:
            cutouts[best_cand["id"]] = {"stack": c_stack, "single": c_single}
        wire_cands.append(best_cand)

    offset_as = (
        cat.sky_separation_arcsec(ra_at_ref, dec_at_ref, best_cand["ra_deg"], best_cand["dec_deg"])
        if best_cand is not None else 0.0
    )
    if preview_dir is not None and supported and best_cand is not None:
        try:
            from photometry_app.core import solar_preview
            cand_pv = solar_preview.render_candidate_preview(
                best_cand, prep, Path(preview_dir), batch_id=str(batch.get("id") or ""),
            )
            if cand_pv and on_preview:
                on_preview(cand_pv)
        except Exception:
            pass
    center_ra, center_dec = inst.frame_center_radec(ref)
    return {
        "engine": FOLLOWUP_VERSION,
        "id": str(batch.get("id") or ""),
        "instrument": instrument,
        "observatory": ref["spec"].observatory,
        "camera": ref["spec"].camera,
        "backend": "cpu",
        "coarse_factor": 1,
        "n_velocities": 1,
        "grid_hash": "0" * 16,
        "n_frames": n,
        "span_hours": round(prep["span_s"] / 3600.0, 3),
        "epoch_start_jd": round(float(prep["mid_jd"][0]), 6),
        "epoch_end_jd": round(float(prep["mid_jd"][-1]), 6),
        "center_ra_deg": round(center_ra, 4),
        "center_dec_deg": round(center_dec, 4),
        "scale_as": round(float(ref["scale_as"]), 3),
        "common_valid_frac": round(prep["common_valid_frac"], 4),
        "star_subtracted": bool(prep["star_subtracted"]),
        "star_vx_px_h": round(prep["star_vx_px_s"] * 3600.0, 3),
        "star_vy_px_h": round(prep["star_vy_px_s"] * 3600.0, 3),
        "coverage": 1,
        "raw_shuffled": 0,
        "quality_shuffled": 0,
        "candidates": wire_cands,
        "cutouts": cutouts,
        "hashes": list(hashes) if hashes is not None else [],
        "followup": {
            "supported": supported,
            "in_bounds": in_bounds,
            "predicted_ra_deg": round(ra_at_ref, 5),
            "predicted_dec_deg": round(dec_at_ref, 5),
            "offset_arcsec": round(max(0.0, min(99999.0, offset_as)), 1),
            "full_score": float(best_cand["full_score"]) if best_cand else 0.0,
            "held_score": float(best_cand["held_score"]) if best_cand else 0.0,
            "controls_as_strong": int(best_cand["controls_as_strong"]) if best_cand else 0,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
