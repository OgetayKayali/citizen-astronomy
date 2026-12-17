"""Build the packaged DESI Legacy Imaging Surveys NGC galaxy archive for Sky Atlas.

Reads cached linear g/r/i/z FITS cutouts from DESI Legacy Imaging Surveys DR10,
heals single-band CCD gaps and chromatic star bleed streaks, balances optical
colors (separately calibrated for DECam South and BASS/MzLS North), applies an
intensity-preserving asinh stretch tuned for Sky Atlas additive blending
(CompositionMode_Plus), and packs the JPEGs + ICRS corner manifest into
`photometry_app/data/sky_atlas_desi_ngc.zip` (ZIP_STORED).

Image credit: DESI Legacy Imaging Surveys · Legacy Surveys / D. Lang (Perimeter Institute) (CC BY 4.0)
"""
from __future__ import annotations

import argparse
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    gaussian_filter,
    label,
    median_filter,
)

warnings.filterwarnings("ignore", category=FITSFixedWarning)

# Raw DR10 cutouts excluded due to unrecoverable survey-level defects:
# - NGC 3031 (M81): hard horizontal BASS/MzLS brick seam across the southern disk
# - NGC 7793: wide horizontal DECam g-band missing stripe through the central disk
# - NGC 3621: rectangular red missing-band CCD dropout on the southern disk
# - NGC 1574: bright horizontal cyan CCD readout bleed streak next to nucleus
# - NGC 4696: horizontal red/blue chromatic CCD bleed bar directly above nucleus
# - NGC 6684: multiple bright saturated foreground star chromatic artifacts in halo
EXCLUDED_SURVEY_DEFECTS = frozenset({
    "NGC 3031",
    "NGC 7793",
    "NGC 3621",
    "NGC 1574",
    "NGC 4696",
    "NGC 6684",
})

# Prominent companions visible inside a primary galaxy's feathered footprint share its texture/credit.
SHARED_COMPANIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "NGC 5194": (("NGC", "NGC 5195"),),
    "NGC 4649": (("NGC", "NGC 4647"),),
    "NGC 4631": (("NGC", "NGC 4627"),),
    "NGC 1316": (("NGC", "NGC 1317"),),
    "NGC 4038": (("NGC", "NGC 4039"),),
    "NGC 4438": (("NGC", "NGC 4435"),),
    "NGC 1512": (("NGC", "NGC 1510"),),
    "NGC 3607": (("NGC", "NGC 3605"),),
    "NGC 5566": (("NGC", "NGC 5569"),),
    "NGC 772": (("NGC", "NGC 770"),),
    "NGC 3640": (("NGC", "NGC 3641"),),
    "NGC 1332": (("NGC", "NGC 1331"),),
}


def _normalize_morph_type(raw: str | None) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    try:
        t = float(txt)
    except ValueError:
        return txt
    if t <= -3.5:
        return "E"
    if t <= -0.5:
        return "S0"
    if t < 0.5:
        return "S0/a"
    if t < 1.5:
        return "Sa"
    if t < 2.5:
        return "Sab"
    if t < 3.5:
        return "Sb"
    if t < 4.5:
        return "Sbc"
    if t < 5.5:
        return "Sc"
    if t < 7.5:
        return "Scd/Sd"
    return "Sm/Irr"


def smoothstep(t: np.ndarray | float) -> np.ndarray:
    x = np.clip(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _estimate_sky(plane: np.ndarray, outer_mask: np.ndarray) -> tuple[float, float]:
    valid = outer_mask & np.isfinite(plane) & (plane != 0.0)
    if np.count_nonzero(valid) < 64:
        valid = np.isfinite(plane) & (plane != 0.0)
    if np.count_nonzero(valid) < 16:
        return 0.0, 0.005
    vals = plane[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if mad > 0:
        clipped = vals[(vals > med - 2.5 * mad) & (vals < med + 2.0 * mad)]
        if len(clipped) > 32:
            med = float(np.median(clipped))
            mad = float(np.median(np.abs(clipped - med))) * 1.4826
    return med, max(mad, 1e-4)


def _heal_missing_band(
    target: np.ndarray,
    ref_a: np.ndarray,
    ref_b: np.ndarray | None,
    valid_t: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray | None,
    dilate_iters: int = 5,
) -> np.ndarray:
    """Fill exact-zero masked CCD blocks + Lanczos edge halos from valid neighboring bands."""
    raw_missing = ~valid_t
    if not np.any(raw_missing):
        return target.copy()

    missing = binary_dilation(raw_missing, iterations=dilate_iters)
    clean_t = ~missing
    pred = None
    if ref_b is not None and valid_b is not None:
        both = clean_t & valid_a & valid_b & (ref_a > 0.015) & (ref_b > 0.015) & (target > 0.015)
        if np.count_nonzero(both) > 32:
            geom = np.sqrt(np.maximum(ref_a, 0.0) * np.maximum(ref_b, 0.0))
            ratio = float(np.median(target[both] / np.maximum(geom[both], 1e-5)))
            pred = geom * ratio
    if pred is None:
        both = clean_t & valid_a & (ref_a > 0.015) & (target > 0.015)
        if np.count_nonzero(both) > 32:
            ratio = float(np.median(target[both] / np.maximum(ref_a[both], 1e-5)))
            pred = np.maximum(ref_a, 0.0) * ratio
    if pred is None:
        return target.copy()

    near_hole = binary_dilation(missing, iterations=4)
    anomalous = near_hole & (pred > 0.04) & (target < 0.45 * pred)
    heal_mask = missing | anomalous
    blend = np.clip(gaussian_filter(heal_mask.astype(np.float32), sigma=1.4) * 1.45, 0.0, 1.0)
    blend[raw_missing] = 1.0
    return target * (1.0 - blend) + pred * blend


def _heal_saturated_core(
    g: np.ndarray, r: np.ndarray, i_band: np.ndarray | None, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Repair single-band saturation dropouts inside bright galaxy nuclei."""
    h, w = g.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    core_zone = (yy - cy) ** 2 + (xx - cx) ** 2 <= (min(h, w) * 0.14) ** 2
    max_all = np.maximum.reduce([g, r, z])
    bright = core_zone & (max_all > 1.0)
    if not np.any(bright):
        return g, r, i_band, z

    ring = core_zone & (max_all > 0.25) & (max_all < 2.5) & (g > 0.05) & (r > 0.05) & (z > 0.05)
    if np.count_nonzero(ring) < 20:
        return g, r, i_band, z

    rg_ratio = float(np.median(r[ring] / g[ring]))
    zr_ratio = float(np.median(z[ring] / r[ring]))

    g2, r2, z2 = g.copy(), r.copy(), z.copy()
    i2 = i_band.copy() if i_band is not None else None

    bad_r = bright & (r < 0.40 * g * rg_ratio) & (g > 0.35) & (z > 0.35)
    if np.any(bad_r):
        bad_r = binary_dilation(bad_r, iterations=1)
        r2[bad_r] = 0.5 * (g[bad_r] * rg_ratio + z[bad_r] / max(zr_ratio, 0.2))
    bad_g = bright & (g < 0.40 * r2 / max(rg_ratio, 0.2)) & (r2 > 0.7) & (z > 0.7)
    if np.any(bad_g):
        bad_g = binary_dilation(bad_g, iterations=1)
        g2[bad_g] = r2[bad_g] / max(rg_ratio, 0.2)
    bad_z = bright & (z < 0.40 * r2 * zr_ratio) & (r2 > 0.7) & (g2 > 0.35)
    if np.any(bad_z):
        bad_z = binary_dilation(bad_z, iterations=1)
        z2[bad_z] = r2[bad_z] * zr_ratio

    return g2, r2, i2, z2


def _inpaint_mask_smooth(band: np.ndarray, mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Smoothly replace masked streak pixels via normalized Gaussian convolution of valid neighbors."""
    valid = (~mask).astype(np.float32)
    num = gaussian_filter(band * valid, sigma=sigma)
    den = gaussian_filter(valid, sigma=sigma)
    filled = np.where(den > 1e-4, num / np.maximum(den, 1e-4), median_filter(band, size=(11, 1)))
    blend = np.clip(gaussian_filter(mask.astype(np.float32), sigma=1.1) * 1.4, 0.0, 1.0)
    blend[mask] = 1.0
    return band * (1.0 - blend) + filled * blend


def _suppress_horizontal_bleed_streaks(
    gn: np.ndarray, rn: np.ndarray, zn: np.ndarray, noise_lin: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove thin horizontal CCD readout bleed streaks without disturbing galaxy disks or bars."""
    h, w = gn.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    core_guard = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (min(h, w) * 0.06) ** 2

    bands = [gn.copy(), rn.copy(), zn.copy()]
    vmeds = [median_filter(b, size=(9, 1)) for b in bands]
    excesses = [np.maximum(0.0, b - vm) for b, vm in zip(bands, vmeds)]
    h_streaks = [median_filter(ex, size=(1, 11)) for ex in excesses]
    h_stack = np.stack(h_streaks, axis=0)
    h_min = np.min(h_stack, axis=0)
    h_max = np.max(h_stack, axis=0)

    # 1. Strongly chromatic horizontal streaks (single/dual-band CCD bleed: pure red/cyan/orange bars).
    # Real galaxy disks and bars are broadband, never >2.5x excess in one band over the lowest band.
    min_thresh = max(0.05, 5.5 * noise_lin)
    chroma_streak = (h_max > min_thresh) & (h_max > 2.5 * h_min + 0.035) & (~core_guard)

    # 2. Achromatic saturated horizontal spikes STRICTLY in the faint outer halo/sky (lum_vm < 0.08),
    # so bright equatorial dust lanes (Sombrero) and spiral bars (M83) are never touched.
    lum_ex = (excesses[0] + excesses[1] + excesses[2]) / 3.0
    lum_vm = (vmeds[0] + vmeds[1] + vmeds[2]) / 3.0
    wide_h = median_filter(lum_ex, size=(1, 17))
    white_streak = (
        (wide_h > max(0.09, 7.5 * noise_lin))
        & (lum_vm < 0.08)
        & (~core_guard)
    )

    raw_mask = chroma_streak | white_streak
    if not np.any(raw_mask):
        return bands[0], bands[1], bands[2]

    expanded = binary_dilation(raw_mask, structure=np.ones((3, 5), dtype=bool))
    labeled, n_comp = label(expanded)
    keep = np.zeros_like(raw_mask)
    for comp_id in range(1, n_comp + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(xs) < 10:
            continue
        span_x = int(xs.max() - xs.min() + 1)
        span_y = int(ys.max() - ys.min() + 1)
        # Strict thin horizontal streak geometry (never vertical/square galaxy regions)
        if span_x >= 12 and span_y <= 14 and (span_x / max(span_y, 1)) >= 2.6:
            keep[labeled == comp_id] = True

    if not np.any(keep):
        return bands[0], bands[1], bands[2]

    heal = binary_dilation(keep, structure=np.ones((3, 5), dtype=bool))
    return (
        _inpaint_mask_smooth(bands[0], heal, sigma=2.6),
        _inpaint_mask_smooth(bands[1], heal, sigma=2.6),
        _inpaint_mask_smooth(bands[2], heal, sigma=2.6),
    )


def process_desi_fits(fits_path: Path, item: dict) -> tuple[Image.Image, dict]:
    with fits.open(fits_path) as hdul:
        raw = np.asarray(hdul[0].data, dtype=np.float32)
        hdr = hdul[0].header
        wcs2d = WCS(hdr).celestial

    bands = [hdr.get(f"BAND{k}", "?") for k in range(raw.shape[0])]
    bmap = {b: raw[k].copy() for k, b in enumerate(bands)}
    g = bmap["g"]
    r = bmap["r"]
    i_band = bmap.get("i")
    z = bmap["z"]
    h, w = g.shape

    for arr in (g, r, z):
        arr[~np.isfinite(arr)] = 0.0
    if i_band is not None:
        i_band[~np.isfinite(i_band)] = 0.0

    nz_i = float(np.mean(i_band != 0.0)) if i_band is not None else 0.0
    use_i_in_rgb = i_band is not None and nz_i >= 0.9995
    can_heal_with_i = i_band is not None and nz_i >= 0.70

    vg, vr, vz = (g != 0.0), (r != 0.0), (z != 0.0)
    vi = (i_band != 0.0) if can_heal_with_i else None

    if can_heal_with_i and i_band is not None:
        r = _heal_missing_band(r, g, i_band, vr, vg, vi, dilate_iters=5)
        g = _heal_missing_band(g, r, i_band, vg, r != 0.0, vi, dilate_iters=5)
        z = _heal_missing_band(z, i_band, r, vz, vi, r != 0.0, dilate_iters=5)
        if use_i_in_rgb:
            i_band = _heal_missing_band(i_band, r, z, vi, r != 0.0, z != 0.0, dilate_iters=5)
    else:
        r = _heal_missing_band(r, g, z, vr, vg, vz, dilate_iters=5)
        g = _heal_missing_band(g, r, z, vg, r != 0.0, vz, dilate_iters=5)
        z = _heal_missing_band(z, r, g, vz, r != 0.0, g != 0.0, dilate_iters=5)

    g, r, i_band, z = _heal_saturated_core(g, r, i_band if use_i_in_rgb else None, z)

    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    rad_norm = np.hypot((xx - cx) / (w * 0.5), (yy - cy) / (h * 0.5))
    outer_mask = rad_norm > 0.78

    sky_g, sig_g = _estimate_sky(g, outer_mask)
    sky_r, sig_r = _estimate_sky(r, outer_mask)
    sky_z, sig_z = _estimate_sky(z, outer_mask)
    g_sub = np.maximum(0.0, g - sky_g)
    r_sub = np.maximum(0.0, r - sky_r)
    z_sub = np.maximum(0.0, z - sky_z)

    is_north_bass = float(item["dec_deg"]) > 32.3 and not can_heal_with_i
    if is_north_bass:
        gn = g_sub * 1.92
        rn = r_sub * 1.46
        zn = z_sub * 1.02
        noise_lin = float(np.median([sig_g * 1.92, sig_r * 1.46, sig_z * 1.02]))
    else:
        gn = g_sub * 2.38
        rn = r_sub * 1.34
        zn = z_sub * 0.76
        noise_lin = float(np.median([sig_g * 2.38, sig_r * 1.34, sig_z * 0.76]))

    gn, rn, zn = _suppress_horizontal_bleed_streaks(gn, rn, zn, noise_lin)

    if use_i_in_rgb and i_band is not None:
        sky_i, _ = _estimate_sky(i_band, outer_mask)
        inorm = np.maximum(0.0, i_band - sky_i) * 0.94
        _, inorm, _ = _suppress_horizontal_bleed_streaks(gn, inorm, zn, noise_lin)
        R = 0.24 * zn + 0.44 * inorm + 0.32 * rn
        G = 0.58 * rn + 0.42 * gn
        B = 1.00 * gn
    else:
        R = (0.36 * zn + 0.64 * rn) if is_north_bass else (0.40 * zn + 0.60 * rn)
        G = (0.50 * rn + 0.50 * gn) if is_north_bass else (0.56 * rn + 0.44 * gn)
        B = 1.00 * gn

    morph = _normalize_morph_type(item.get("morph_type")).upper()
    is_irregular = morph.startswith(("IB", "IM", "I", "SM")) and not morph.startswith(("SAB", "SA", "SB"))
    if is_north_bass and not is_irregular:
        inner = rad_norm < 0.38
        lum_tmp = 0.2126 * R + 0.7152 * G + 0.0722 * B
        p80 = float(np.percentile(lum_tmp[inner], 80))
        p99 = float(np.percentile(lum_tmp[inner], 99))
        core_ring = inner & (lum_tmp >= max(p80, 0.05)) & (lum_tmp <= max(p99, 0.10))
        if np.count_nonzero(core_ring) >= 30:
            rm = float(np.median(R[core_ring]))
            gm = float(np.median(G[core_ring]))
            bm = float(np.median(B[core_ring]))
            if rm > 1e-4 and gm > 1e-4 and bm > 1e-4:
                if rm < 1.03 * gm:
                    boost_r = min(1.38, (1.03 * gm) / rm)
                    R = R * boost_r
                if bm > 0.96 * gm:
                    trim_b = max(0.76, (0.94 * gm) / bm)
                    B = B * trim_b

    # Universal SCNR green-cast protection
    rb_avg = 0.5 * (R + B)
    rb_max = np.maximum(R, B)
    excess_g = np.maximum(0.0, G - np.maximum(rb_avg * 1.03, rb_max * 1.00))
    G = G - 0.90 * excess_g

    rgb_lin = np.stack([R, G, B], axis=-1)

    lum_lin = 0.2126 * R + 0.7152 * G + 0.0722 * B
    star_suppressed = median_filter(lum_lin, size=7)
    diffuse_fine = gaussian_filter(star_suppressed, sigma=3.0)
    diffuse_broad = gaussian_filter(star_suppressed, sigma=9.0)

    d_outer = diffuse_fine[outer_mask]
    d_med = float(np.percentile(d_outer, 45))
    d_mad = float(np.median(np.abs(d_outer - d_med))) * 1.4826
    d_sig = max(d_mad, noise_lin * 0.35, 1e-4)

    thresh = d_med + max(3.2 * d_sig, 0.009)
    above = (diffuse_fine > thresh) | (diffuse_broad > d_med + max(2.4 * d_sig, 0.007))
    seed_r = max(8, min(h, w) // 24)
    above[(yy - cy) ** 2 + (xx - cx) ** 2 <= seed_r ** 2] = True
    labeled, _ = label(above)
    center_lbl = labeled[int(round(cy)), int(round(cx))]
    gal_bin = binary_fill_holes(labeled == center_lbl)
    gal_bin = binary_dilation(gal_bin, iterations=max(5, min(h, w) // 52))
    gal_mask = gaussian_filter(gal_bin.astype(np.float32), sigma=max(8.0, min(h, w) / 42.0))
    gal_mask = smoothstep(gal_mask / 0.65)

    edge_px = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32)
    edge_fade = smoothstep(edge_px / max(28.0, min(h, w) * 0.10))
    radial_fade = 1.0 - smoothstep((rad_norm - 0.64) / 0.34)
    footprint = gal_mask * edge_fade * radial_fade

    # Suppress foreground/background field stars in the outer diffuse halo so no sharp
    # circular speckle rim forms where the galaxy fades into the Sky Atlas starfield.
    core_protect = smoothstep(1.0 - np.hypot((xx - cx) / (w * 0.09), (yy - cy) / (h * 0.09)))
    spike_ratio = (lum_lin - star_suppressed) / np.maximum(star_suppressed + 0.025, 0.025)
    outer_halo = 1.0 - smoothstep((diffuse_fine - (d_med + 10.0 * d_sig)) / max(32.0 * d_sig, 0.11))
    faint_rim = 1.0 - smoothstep((diffuse_fine - (d_med + 3.0 * d_sig)) / max(10.0 * d_sig, 0.04))
    star_clip = np.maximum(
        smoothstep((spike_ratio - 1.35) / 1.8) * outer_halo,
        smoothstep((spike_ratio - 0.55) / 1.2) * faint_rim,
    ) * (1.0 - core_protect)
    if np.any(star_clip > 0.01):
        rgb_med = np.stack([median_filter(rgb_lin[:, :, c], size=7) for c in range(3)], axis=-1)
        star_clip_soft = np.clip(gaussian_filter(star_clip, sigma=1.8) * 1.65, 0.0, 1.0)
        rgb_lin = rgb_lin * (1.0 - star_clip_soft[..., None]) + rgb_med * star_clip_soft[..., None]

    I = np.mean(rgb_lin, axis=-1)
    in_gal = (gal_mask > 0.5) & (I > d_med + 2.0 * d_sig)
    gal_area_frac = float(np.mean(in_gal))
    if np.count_nonzero(in_gal) > 100:
        gal_p996 = float(np.percentile(I[in_gal], 99.6))
        gal_p70 = float(np.percentile(I[in_gal], 70.0))
        gal_p30 = float(np.percentile(I[in_gal], 30.0))
    else:
        gal_p996 = float(np.percentile(I, 99.7))
        gal_p70 = float(np.percentile(I, 92.0))
        gal_p30 = float(np.percentile(I, 80.0))

    is_elliptical = morph.startswith(("E", "S0", "SA0", "SB0", "SAB0")) and gal_area_frac > 0.30
    pedestal = max(d_med * 0.65, (2.2 if is_elliptical else 1.5) * d_sig, 0.003)
    I_pos = np.maximum(0.0, I - pedestal)

    soft_scale = 1.25 if is_elliptical else 0.72
    soft = max(0.020, min(0.11, gal_p30 * soft_scale + gal_p70 * (0.18 if is_elliptical else 0.12)))
    white = max(gal_p996 * 1.16, soft * 14.0, 0.35)
    stretched_I = np.arcsinh(I_pos / soft) / np.arcsinh(white / soft)
    stretched_I = np.clip(stretched_I, 0.0, 1.0)

    gamma = 1.32 if is_elliptical else 1.17
    stretched_I = 0.95 * (stretched_I ** gamma)

    scale = stretched_I / np.maximum(I, 1e-6)
    out = rgb_lin * scale[..., None]

    max_ch = np.max(out, axis=-1, keepdims=True)
    over = np.maximum(0.0, max_ch - 0.88) / 0.45
    sat_blend = np.clip(over, 0.0, 0.72)
    lum_out = (out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))[..., None]
    out = out * (1.0 - sat_blend) + lum_out * sat_blend
    out = np.where(out > 0.91, 0.91 + 0.06 * np.tanh((out - 0.91) / 0.14), out)

    diffuse_gate = smoothstep((diffuse_fine - (d_med + 1.1 * d_sig)) / max(4.8 * d_sig, 0.016))
    dust_protect = smoothstep(gaussian_filter(gal_bin.astype(np.float32), sigma=3.0) / 0.75)
    gate = np.maximum(diffuse_gate, dust_protect * 0.85)

    sat_gain = 0.95 if is_elliptical else 1.10
    lum_f = (out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))[..., None]
    out = lum_f + sat_gain * (out - lum_f)
    out = np.clip(out, 0.0, 1.0) * (footprint * gate)[..., None]

    out_img = np.flipud(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8))

    fits_corners = [(-0.5, h - 0.5), (w - 0.5, h - 0.5), (w - 0.5, -0.5), (-0.5, -0.5)]
    sky_corners = []
    for fx, fy in fits_corners:
        sc = wcs2d.pixel_to_world(fx, fy)
        sky_corners.append((round(float(sc.ra.deg), 6), round(float(sc.dec.deg), 6)))

    lum_u8 = out_img.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    nz = lum_u8[lum_u8 > 2]
    edge_max = int(max(out_img[0].max(), out_img[-1].max(), out_img[:, 0].max(), out_img[:, -1].max()))
    stats = {
        "size": [w, h],
        "use_i": use_i_in_rgb,
        "is_north": is_north_bass,
        "corners": sky_corners,
        "max_lum": round(float(lum_u8.max()), 1),
        "p99_lum": round(float(np.percentile(lum_u8, 99)), 1),
        "nz_med": round(float(np.median(nz)) if len(nz) else 0.0, 1),
        "nz_frac": round(float(len(nz)) / float(h * w), 3),
        "edge_max": edge_max,
    }
    return Image.fromarray(out_img), stats


def build_archive(
    selection_json: Path,
    raw_fits_dir: Path,
    output_zip: Path,
    preview_dir: Path | None = None,
    limit: int = 50,
    merge_existing: Path | None = None,
) -> list[dict]:
    from io import BytesIO

    payload_in = json.loads(selection_json.read_text(encoding="utf-8"))
    selected_raw = payload_in.get("selected") if "selected" in payload_in else payload_in.get("objects", [])

    existing_objects: list[dict] = []
    existing_blobs: dict[str, bytes] = {}
    existing_ngcs: set[str] = set()
    if merge_existing is not None and merge_existing.is_file():
        with zipfile.ZipFile(merge_existing, "r") as zf_in:
            old_manifest = json.loads(zf_in.read("manifest.json").decode("utf-8"))
            for obj in old_manifest.get("objects", ()):
                fname = str(obj["filename"])
                existing_objects.append(obj)
                existing_blobs[fname] = zf_in.read(fname)
                existing_ngcs.add(str(obj["ngc"]))

    clean_items = [
        item
        for item in selected_raw
        if item["ngc"] not in EXCLUDED_SURVEY_DEFECTS and item["ngc"] not in existing_ngcs
    ][:limit]
    if len(clean_items) != limit:
        raise RuntimeError(f"Expected {limit} clean new DESI galaxies, found {len(clean_items)}")

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    manifest_objects: list[dict] = list(existing_objects)
    records: list[dict] = []
    thumbs: list[tuple[str, Image.Image]] = []

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for fname, blob in existing_blobs.items():
            zf.writestr(fname, blob)

        for idx, item in enumerate(clean_items, 1):
            ngc = item["ngc"]
            slug = ngc.lower().replace(" ", "")
            fpath = raw_fits_dir / f"{slug}.fits"
            im, stats = process_desi_fits(fpath, item)

            member_name = f"desi_ngc/{slug}.jpg"
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=91, subsampling=2, optimize=True)
            jpg_bytes = buf.getvalue()
            zf.writestr(member_name, jpg_bytes)

            if preview_dir is not None:
                (preview_dir / f"{slug}.jpg").write_bytes(jpg_bytes)

            keys: list[list[str]] = [["NGC", ngc]]
            for m_key in item.get("messier", ()):
                keys.append(["Messier", m_key])
            if item.get("messier"):
                keys.append(["Messier", ngc])
            for comp_cat, comp_name in SHARED_COMPANIONS.get(ngc, ()):
                keys.append([comp_cat, comp_name])
            # Preserve order while deduplicating any repeated key pair.
            deduped_keys: list[list[str]] = []
            seen_keys: set[tuple[str, str]] = set()
            for pair in keys:
                key_t = (pair[0], pair[1])
                if key_t not in seen_keys:
                    seen_keys.add(key_t)
                    deduped_keys.append(pair)

            manifest_objects.append({
                "ngc": ngc,
                "messier": list(item.get("messier", ())),
                "magnitude": round(float(item["magnitude"]), 2),
                "filename": member_name,
                "corners": [list(pt) for pt in stats["corners"]],
                "keys": deduped_keys,
            })

            kb = len(jpg_bytes) / 1024.0
            mtag = item["messier"][0] if item.get("messier") else ""
            rank = len(existing_objects) + idx
            lbl = f"#{rank} {ngc}" + (f" ({mtag})" if mtag else "") + f" m={item['magnitude']:.1f}"
            print(
                f"[{idx:3d}/{limit}] {ngc:9s} {mtag:4s} {stats['size'][0]}px  {kb:5.1f}KB  "
                f"max={stats['max_lum']:5.1f}  p99={stats['p99_lum']:5.1f}  "
                f"nzmed={stats['nz_med']:4.1f}  edge={stats['edge_max']}"
            )
            records.append({**item, "slug": slug, "kb": round(kb, 1), **stats})
            thumbs.append((lbl, im.resize((220, 220), Image.Resampling.LANCZOS)))

        manifest = {
            "version": 1,
            "source": "DESI Legacy Imaging Surveys DR10",
            "credit": "Legacy Surveys / D. Lang (Perimeter Institute)",
            "credit_url": "https://www.legacysurvey.org/acknowledgment/",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "count": len(manifest_objects),
            "objects": manifest_objects,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))

    tmp_zip.replace(output_zip)

    if preview_dir is not None:
        for sheet_idx, start in enumerate(range(0, len(thumbs), 25), 1):
            chunk = thumbs[start : start + 25]
            cols, rows = 5, (len(chunk) + 4) // 5
            cell_w, cell_h = 224, 244
            sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (12, 18, 28))
            draw = ImageDraw.Draw(sheet)
            for k, (lbl, thumb) in enumerate(chunk):
                r_i, c_i = divmod(k, cols)
                x0, y0 = c_i * cell_w + 2, r_i * cell_h + 2
                sheet.paste(thumb, (x0, y0))
                draw.text((x0 + 4, y0 + 223), lbl, fill=(210, 228, 245))
            sheet.save(preview_dir / f"desi_batch_sheet_{sheet_idx}.jpg", quality=92)
        (preview_dir / "desi_batch_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(
        f"\nBuilt {output_zip} ({output_zip.stat().st_size / 1024:.1f} KB, "
        f"{len(manifest_objects)} galaxies total: {len(existing_objects)} preserved + {len(clean_items)} added)"
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection_json", type=Path)
    parser.add_argument("raw_fits_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("photometry_app/data/sky_atlas_desi_ngc.zip"),
    )
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--merge-existing",
        type=Path,
        default=None,
        help="Optional existing ZIP archive whose entries are preserved before appending new galaxies.",
    )
    args = parser.parse_args()
    build_archive(
        args.selection_json,
        args.raw_fits_dir,
        args.output,
        args.preview_dir,
        args.limit,
        args.merge_existing,
    )


if __name__ == "__main__":
    main()
