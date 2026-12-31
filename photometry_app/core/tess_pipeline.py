"""Stateless TESS Full-Frame Image (FFI) true differential photometry & exoplanet vetting pipeline.

Reads exact pixel tiles directly from NASA/STScI public AWS S3 TESS FFI cubes
(``https://stpubdata.s3.amazonaws.com/tess/public/mast/``) via deterministic HTTPS
Range requests—zero AWS credentials, zero MAST TESScut throttling, and bit-exact
SHA-256 verification across independent volunteers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import time
from typing import Callable

from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from research_server.tess_fits import _ByteRangeReader, _read_header_at, _round_fits, _wcs_from_row_or_header
from research_server.tess_work import tess_signal_in_range
import batman
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

PIPELINE_VERSION = "cast-tess-diff-v1"
FOLLOWUP_VERSION = "cast-tess-followup-v1"
STPUBDATA_ROOT = "https://stpubdata.s3.amazonaws.com/tess/public/mast/"
TESS_PIXEL_SCALE_ARCSEC = 21.0
R_SUN_TO_R_EARTH = 109.07637
R_JUP_TO_R_EARTH = 11.20898

# Standard SPOC hard quality mask:
# 1=AttitudeTweak, 2=SafeMode, 4=CoarsePoint, 8=EarthPoint, 16=Argabrightening,
# 32=Desat/MomentumDump, 128=ManualExclude, 256=Discontinuity,
# 512=ImpulsiveOutlier, 2048=StrayLight.
TESS_QUALITY_BAD_MASK = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 256 | 512 | 2048


def _mad(values: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 0.0
    med = float(np.median(vals))
    sigma = float(1.4826 * np.median(np.abs(vals - med)))
    return med, sigma


def fetch_tess_tile(
    manifest: dict,
    *,
    source_url: str | Path | None = None,
    session=None,
    before_write: Callable | None = None,
    checkpoint: Callable | None = None,
    workers: int = 4,
) -> dict:
    """Fetch an exact spatial tile from a static 4D TESS FFI cube via byte-range requests.

    Returns dict with keys:
      flux: (n_cadences, ny, nx) float32
      err: (n_cadences, ny, nx) float32
      time_bjd: (n_cadences,) float64
      exptime_s: (n_cadences,) float64
      quality: (n_cadences,) uint32
      wcs: astropy.wcs.WCS (full-CCD reference WCS)
      tile_sha256: deterministic SHA-256 hex string of HDU2 + ordered tile bytes
      cube_shape: (n_planes, n_cadences, nx_full, ny_full)
      x0, x1, y0, y1: pixel bounds in full-CCD coordinates
    """
    url = source_url or manifest["url"]
    x0, x1 = int(manifest["x0"]), int(manifest["x1"])
    y0, y1 = int(manifest["y0"]), int(manifest["y1"])
    sector = int(manifest["sector"])
    camera = int(manifest["camera"])
    ccd = int(manifest["ccd"])

    reader = _ByteRangeReader(url, session=session, before_write=before_write)
    if checkpoint:
        checkpoint("Reading TESS cube metadata", 6)

    hdr0, off1, raw0 = _read_header_at(reader, 0)
    hdr1, data1_off, raw1 = _read_header_at(reader, off1)

    if int(hdr1.get("BITPIX", 0)) != -32 or int(hdr1.get("NAXIS", 0)) != 4:
        raise ValueError("TESS cube HDU1 must be a 4D float32 image")
    n_planes = int(hdr1["NAXIS1"])
    n_cadences = int(hdr1["NAXIS2"])
    nx_full = int(hdr1["NAXIS3"])
    ny_full = int(hdr1["NAXIS4"])
    # Reject cubes outside the report protocol before requesting any tile rows.
    if n_planes not in (1, 2) or not 10 <= n_cadences <= 50_000:
        raise ValueError("Unsupported TESS cube plane or cadence dimensions")
    if not (0 <= x0 < x1 <= nx_full and 0 <= y0 < y1 <= ny_full):
        raise ValueError("Tile pixel bounds exceed TESS FFI cube dimensions")

    # Verify sector/camera/ccd if present in primary header
    for k, expected in (("SECTOR", sector), ("CAMERA", camera), ("CCD", ccd)):
        if k in hdr0 and int(hdr0[k]) != expected:
            raise ValueError(f"TESS cube {k} mismatch ({hdr0[k]} != {expected})")

    hdu1_nbytes = n_planes * n_cadences * nx_full * ny_full * 4
    off2 = data1_off + _round_fits(hdu1_nbytes)
    hdr2, data2_off, raw2 = _read_header_at(reader, off2)
    if str(hdr2.get("XTENSION", "")).strip().upper() != "BINTABLE":
        raise ValueError("Expected BINTABLE cadence metadata in TESS cube HDU2")
    tbl_row_bytes = int(hdr2["NAXIS1"])
    tbl_rows = int(hdr2["NAXIS2"])
    pcount = int(hdr2.get("PCOUNT", 0))
    if tbl_rows != n_cadences:
        raise ValueError(f"Cadence table row mismatch ({tbl_rows} != {n_cadences})")
    tbl_nbytes = _round_fits(tbl_row_bytes * tbl_rows + pcount)
    if not 0 < tbl_nbytes <= 64 * 1024 * 1024:
        raise ValueError("Unexpected TESS table size")
    raw2_data = reader.read_range(data2_off, tbl_nbytes)

    # Parse HDU2 binary table in memory via minimal PrimaryHDU + HDU2
    primary_stub = fits.PrimaryHDU().header.tostring().encode("ascii")
    primary_stub += b" " * (_round_fits(len(primary_stub)) - len(primary_stub))
    with fits.open(io.BytesIO(primary_stub + raw2 + raw2_data), memmap=False) as hdul:
        table = hdul[1].data
        names = set(table.columns.names)
        bjd_off = (
            (np.asarray(table["BJDREFI"], dtype=float) if "BJDREFI" in names else 2457000.0)
            + (np.asarray(table["BJDREFF"], dtype=float) if "BJDREFF" in names else 0.0)
        )
        if "TSTART" in names and "TSTOP" in names:
            tstart = np.asarray(table["TSTART"], dtype=float)
            tstop = np.asarray(table["TSTOP"], dtype=float)
            time_bjd = 0.5 * (tstart + tstop) + bjd_off
            exptime_s = np.maximum(1.0, (tstop - tstart) * 86400.0)
        elif "TIME" in names:
            time_bjd = np.asarray(table["TIME"], dtype=float) + bjd_off
            dt_med = float(np.median(np.diff(time_bjd))) * 86400.0 if len(time_bjd) > 1 else 1800.0
            exptime_s = np.full(n_cadences, max(1.0, dt_med), dtype=float)
        else:
            raise ValueError("Missing TSTART/TSTOP/TIME columns in TESS cube table")
        if "DQUALITY" in names:
            quality = np.asarray(table["DQUALITY"], dtype=np.uint32)
        elif "QUALITY" in names:
            quality = np.asarray(table["QUALITY"], dtype=np.uint32)
        else:
            quality = np.zeros(n_cadences, dtype=np.uint32)
        good_rows = np.flatnonzero(np.isfinite(time_bjd) & ((quality & TESS_QUALITY_BAD_MASK) == 0))
        ref_idx = int(good_rows[len(good_rows) // 2]) if len(good_rows) else (n_cadences // 2)
        wcs = _wcs_from_row_or_header(table[ref_idx], names, hdr1)

    # Fetch contiguous row ranges for y in [y0, y1)
    nx_t = x1 - x0
    ny_t = y1 - y0
    row_bytes = nx_t * n_cadences * n_planes * 4
    row_jobs = [
        (y - y0, data1_off + (y * nx_full + x0) * n_cadences * n_planes * 4)
        for y in range(y0, y1)
    ]

    if checkpoint:
        checkpoint(f"Downloading TESS pixel tile ({nx_t}x{ny_t}, {n_cadences} cadences)", 14)

    raw_rows: list[bytes | None] = [None] * ny_t
    if reader.is_http and workers > 1 and ny_t > 2:
        # Use per-thread Range reads while keeping deterministic order for hashing
        def _fetch_row(item):
            idx, byte_off = item
            return idx, reader.read_range(byte_off, row_bytes)

        max_w = max(1, min(int(workers), 4))
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            done = 0
            for idx, chunk in pool.map(_fetch_row, row_jobs):
                raw_rows[idx] = chunk
                done += 1
                if checkpoint and done % max(1, ny_t // 6) == 0:
                    checkpoint(f"Downloading TESS pixel tile ({done}/{ny_t} rows)", 14 + int(30 * done / ny_t))
    else:
        for idx, byte_off in row_jobs:
            raw_rows[idx] = reader.read_range(byte_off, row_bytes)
            if checkpoint and (idx + 1) % max(1, ny_t // 4) == 0:
                checkpoint(f"Downloading TESS pixel tile ({idx + 1}/{ny_t} rows)", 14 + int(30 * (idx + 1) / ny_t))

    hasher = hashlib.sha256()
    hasher.update(f"tess-tile-v1:{sector}:{camera}:{ccd}:{x0}:{x1}:{y0}:{y1}:{n_planes}:{n_cadences}\n".encode("ascii"))
    hasher.update(raw2_data)
    tile_arr = np.empty((ny_t, nx_t, n_cadences, n_planes), dtype=np.float32)
    for idx, chunk in enumerate(raw_rows):
        assert chunk is not None
        hasher.update(chunk)
        tile_arr[idx] = np.frombuffer(chunk, dtype=">f4").reshape((nx_t, n_cadences, n_planes))

    # Transpose to (n_cadences, ny_t, nx_t)
    flux_cube = np.ascontiguousarray(tile_arr[..., 0].transpose(2, 0, 1))
    if n_planes == 2:
        err_cube = np.ascontiguousarray(tile_arr[..., 1].transpose(2, 0, 1))
    else:
        err_cube = np.sqrt(np.maximum(np.abs(flux_cube), 1.0)).astype(np.float32)

    return dict(
        flux=flux_cube,
        err=err_cube,
        time_bjd=time_bjd,
        exptime_s=exptime_s,
        quality=quality,
        wcs=wcs,
        tile_sha256=hasher.hexdigest(),
        cube_shape=(n_planes, n_cadences, nx_full, ny_full),
        x0=x0, x1=x1, y0=y0, y1=y1,
    )


def _subpixel_aperture_weights(cx: float, cy: float, radius: float, ny: int, nx: int, *, oversample: int = 5):
    """Exact oversampled circular aperture weights (ys, xs, weights)."""
    x_lo = max(0, int(math.floor(cx - radius - 1.0)))
    x_hi = min(nx, int(math.ceil(cx + radius + 2.0)))
    y_lo = max(0, int(math.floor(cy - radius - 1.0)))
    y_hi = min(ny, int(math.ceil(cy + radius + 2.0)))
    if x_hi <= x_lo or y_hi <= y_lo:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    ox, oy = np.meshgrid(sub, sub)
    ox = ox.ravel()
    oy = oy.ravel()
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    dx = (xx[..., None] + ox[None, None, :]) - cx
    dy = (yy[..., None] + oy[None, None, :]) - cy
    frac = np.mean((dx * dx + dy * dy) <= (radius * radius), axis=-1)
    mask = frac > 0
    return yy[mask], xx[mask], frac[mask]


def _subtract_2d_background(
    flux: np.ndarray,
    good_cadences: np.ndarray,
    star_xy: np.ndarray,
    star_tmag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract clipped 2D planar sky background per cadence after masking bright star footprints."""
    n_cad, ny, nx = flux.shape
    yy, xx = np.mgrid[:ny, :nx]
    bg_mask = np.ones((ny, nx), dtype=bool)
    for (sx, sy), mag in zip(star_xy, star_tmag):
        r_mask = 2.6 if mag < 12.5 else (2.0 if mag < 14.5 else 1.5)
        bg_mask &= ((xx - sx) ** 2 + (yy - sy) ** 2) > (r_mask * r_mask)
    if int(bg_mask.sum()) < max(12, int(0.10 * ny * nx)):
        # Very crowded field: fall back to faintest 35% pixels in median image
        med_img = np.nanmedian(flux[good_cadences], axis=0)
        thresh = np.nanpercentile(med_img, 35)
        bg_mask = np.isfinite(med_img) & (med_img <= thresh)

    bx = xx[bg_mask].astype(float) - nx / 2.0
    by = yy[bg_mask].astype(float) - ny / 2.0
    design = np.column_stack([np.ones_like(bx), bx, by])
    fx_grid = xx.astype(float) - nx / 2.0
    fy_grid = yy.astype(float) - ny / 2.0

    cleaned = flux.copy()
    sky_level = np.full(n_cad, np.nan, dtype=float)
    for t in np.flatnonzero(good_cadences):
        frame = flux[t]
        vals = frame[bg_mask]
        ok = np.isfinite(vals)
        if int(ok.sum()) < 6:
            med = float(np.nanmedian(frame)) if np.isfinite(frame).any() else 0.0
            cleaned[t] = frame - med
            sky_level[t] = med
            continue
        v_ok = vals[ok]
        med, sig = _mad(v_ok)
        keep = ok.copy()
        if sig > 0:
            keep[ok] = np.abs(v_ok - med) <= 3.0 * sig
        if int(keep.sum()) >= 6:
            coef, *_ = np.linalg.lstsq(design[keep], vals[keep], rcond=None)
            plane = coef[0] + coef[1] * fx_grid + coef[2] * fy_grid
            cleaned[t] = frame - plane.astype(np.float32)
            sky_level[t] = float(coef[0])
        else:
            cleaned[t] = frame - med
            sky_level[t] = med
    return cleaned, sky_level


def _track_jitter(
    cleaned: np.ndarray,
    good_cadences: np.ndarray,
    star_xy: np.ndarray,
    star_tmag: np.ndarray,
    star_contam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure rigid sub-pixel tile pointing jitter per cadence from bright isolated reference stars."""
    n_cad, ny, nx = cleaned.shape
    dx = np.zeros(n_cad, dtype=float)
    dy = np.zeros(n_cad, dtype=float)
    cand = [
        i for i in range(len(star_xy))
        if 3.0 <= star_xy[i, 0] <= nx - 4.0 and 3.0 <= star_xy[i, 1] <= ny - 4.0
        and star_contam[i] <= 0.35 and star_tmag[i] <= 14.5
    ]
    cand.sort(key=lambda i: star_tmag[i])
    refs = cand[:20]
    if len(refs) < 3:
        return dx, dy

    good_idx = np.flatnonzero(good_cadences)
    shifts_x = np.full((len(refs), len(good_idx)), np.nan, dtype=float)
    shifts_y = np.full((len(refs), len(good_idx)), np.nan, dtype=float)
    for r_i, s_idx in enumerate(refs):
        sx, sy = star_xy[s_idx]
        ix, iy = int(round(sx)), int(round(sy))
        x1, x2 = max(0, ix - 2), min(nx, ix + 3)
        y1, y2 = max(0, iy - 2), min(ny, iy + 3)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        sub = cleaned[good_idx, y1:y2, x1:x2]
        pos = np.maximum(np.nan_to_num(sub, nan=0.0), 0.0)
        tot = pos.sum(axis=(1, 2))
        ok = tot > 0
        if int(ok.sum()) < 5:
            continue
        cx = np.full(len(good_idx), np.nan)
        cy = np.full(len(good_idx), np.nan)
        cx[ok] = (pos[ok] * xx[None, :, :]).sum(axis=(1, 2)) / tot[ok]
        cy[ok] = (pos[ok] * yy[None, :, :]).sum(axis=(1, 2)) / tot[ok]
        shifts_x[r_i] = cx - np.nanmedian(cx)
        shifts_y[r_i] = cy - np.nanmedian(cy)

    med_dx = np.nanmedian(shifts_x, axis=0)
    med_dy = np.nanmedian(shifts_y, axis=0)
    med_dx = np.where(np.isfinite(med_dx), np.clip(med_dx, -1.5, 1.5), 0.0)
    med_dy = np.where(np.isfinite(med_dy), np.clip(med_dy, -1.5, 1.5), 0.0)
    dx[good_idx] = med_dx
    dy[good_idx] = med_dy
    return dx, dy


def _extract_star_series(
    cleaned: np.ndarray,
    err_cube: np.ndarray,
    good_cadences: np.ndarray,
    star_xy: np.ndarray,
    jitter_x: np.ndarray,
    jitter_y: np.ndarray,
) -> dict:
    """Extract tight (1.5 px) and standard (2.5 px) apertures + per-cadence flux errors."""
    n_cad, ny, nx = cleaned.shape
    n_stars = len(star_xy)
    good_idx = np.flatnonzero(good_cadences)
    n_good = len(good_idx)

    flux_tight = np.full((n_stars, n_good), np.nan, dtype=float)
    err_tight = np.full((n_stars, n_good), np.nan, dtype=float)
    flux_wide = np.full((n_stars, n_good), np.nan, dtype=float)
    err_wide = np.full((n_stars, n_good), np.nan, dtype=float)
    peak_flux = np.zeros(n_stars, dtype=float)

    sub_flux = cleaned[good_idx]
    sub_err2 = np.square(np.maximum(err_cube[good_idx], 1e-3))
    jx = jitter_x[good_idx]
    jy = jitter_y[good_idx]
    jitter_amp = float(max(np.ptp(jx), np.ptp(jy))) if n_good else 0.0

    for s_idx, (sx, sy) in enumerate(star_xy):
        if not (1.5 <= sx <= nx - 2.5 and 1.5 <= sy <= ny - 2.5):
            continue
        if jitter_amp < 0.04:
            # Fast stationary subpixel aperture path when pointing jitter is negligible
            for radius, out_f, out_e in ((1.5, flux_tight, err_tight), (2.5, flux_wide, err_wide)):
                ys, xs, w = _subpixel_aperture_weights(sx, sy, radius, ny, nx)
                if len(w) == 0:
                    continue
                vals = sub_flux[:, ys, xs]
                e2 = sub_err2[:, ys, xs]
                valid = np.isfinite(vals)
                wsum = (valid * w[None, :]).sum(axis=1)
                full_w = float(w.sum())
                ok = wsum >= 0.85 * full_w
                f = np.where(valid, vals, 0.0) @ w
                e = np.sqrt(np.where(valid, e2, 0.0) @ (w * w))
                out_f[s_idx, ok] = f[ok] * (full_w / wsum[ok])
                out_e[s_idx, ok] = e[ok]
        else:
            # Quantize jitter to 0.05 px bins to reuse subpixel masks cleanly & rapidly
            keys = np.round(np.column_stack([jx, jy]) * 20.0).astype(int)
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
            for u_i, (qx, qy) in enumerate(uniq):
                rows = np.flatnonzero(inv == u_i)
                cx = sx + qx / 20.0
                cy = sy + qy / 20.0
                for radius, out_f, out_e in ((1.5, flux_tight, err_tight), (2.5, flux_wide, err_wide)):
                    ys, xs, w = _subpixel_aperture_weights(cx, cy, radius, ny, nx)
                    if len(w) == 0:
                        continue
                    vals = sub_flux[rows][:, ys, xs]
                    e2 = sub_err2[rows][:, ys, xs]
                    valid = np.isfinite(vals)
                    wsum = (valid * w[None, :]).sum(axis=1)
                    full_w = float(w.sum())
                    ok = wsum >= 0.85 * full_w
                    f = np.where(valid, vals, 0.0) @ w
                    e = np.sqrt(np.where(valid, e2, 0.0) @ (w * w))
                    out_f[s_idx, rows[ok]] = f[ok] * (full_w / wsum[ok])
                    out_e[s_idx, rows[ok]] = e[ok]

        ix, iy = int(round(sx)), int(round(sy))
        if 0 <= iy < ny and 0 <= ix < nx:
            peak_flux[s_idx] = float(np.nanpercentile(sub_flux[:, iy, ix], 95))

    return dict(
        good_idx=good_idx,
        flux_tight=flux_tight,
        err_tight=err_tight,
        flux_wide=flux_wide,
        err_wide=err_wide,
        peak_flux=peak_flux,
    )


def _huber_ensemble_weights(comp_norm: np.ndarray, *, max_weight: float = 0.25) -> np.ndarray:
    """3-step Huber-IRLS comparison ensemble weighting with 25% weight cap (Discover V3 core)."""
    n_comp = comp_norm.shape[0]
    if n_comp == 0:
        return np.array([], dtype=float)
    if n_comp == 1:
        return np.array([1.0], dtype=float)
    # Initial inverse-variance weights from robust scatter
    scatters = np.array([max(_mad(row)[1], 1e-4) for row in comp_norm], dtype=float)
    w = 1.0 / np.square(scatters)
    w /= w.sum()
    cap = max(max_weight, 1.0 / n_comp)
    for _ in range(3):
        # Project onto capped simplex
        for _p in range(6):
            over = w > cap
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = ~over
            if under.any() and w[under].sum() > 0:
                w[under] += excess * (w[under] / w[under].sum())
            else:
                w /= w.sum()
                break
        ref = np.sum(np.where(np.isfinite(comp_norm), comp_norm, 1.0) * w[:, None], axis=0)
        resid = comp_norm - ref[None, :]
        rms = np.array([max(_mad(r)[1], 1e-4) for r in resid], dtype=float)
        med_rms = float(np.median(rms))
        huber = np.where(rms <= 1.5 * med_rms, 1.0, (1.5 * med_rms) / rms)
        w = huber / np.square(rms)
        w /= w.sum()
    return w


def _rotation_detrend(time_bjd: np.ndarray, flux: np.ndarray, *, window_days: float = 1.5) -> np.ndarray:
    """Transit-preserving sliding robust median baseline removing slow stellar rotation."""
    n = len(time_bjd)
    if n < 15:
        return flux.copy()
    dt_med = float(np.median(np.diff(time_bjd)))
    if not np.isfinite(dt_med) or dt_med <= 0:
        return flux.copy()
    win = max(9, int(round(window_days / dt_med)) | 1)
    win = min(win, max(9, (n // 3) | 1))
    # First pass median smooth
    base = median_filter(flux, size=win, mode="nearest")
    resid = flux - base
    _, sig = _mad(resid)
    if sig > 0:
        # Mask >2.5 sigma downward transit dips before recomputing baseline
        clean = flux.copy()
        dips = resid < -2.5 * sig
        if dips.any() and not dips.all():
            good = np.flatnonzero(~dips)
            clean[dips] = np.interp(time_bjd[dips], time_bjd[good], flux[good])
        base = median_filter(clean, size=win, mode="nearest")
    return flux / np.maximum(base, 1e-4)


def _pont_red_noise(time_bjd: np.ndarray, flux: np.ndarray, bin_hours: float = 2.0) -> tuple[float, float]:
    """Return (white_sigma, red_sigma_at_transit_scale) using Pont et al. binning."""
    _, white = _mad(flux)
    white = max(white, 1e-5)
    dt_h = float(np.median(np.diff(time_bjd))) * 24.0 if len(time_bjd) > 1 else 0.5
    n_bin = max(1, int(round(bin_hours / max(dt_h, 0.05))))
    if n_bin <= 1 or len(flux) < 8 * n_bin:
        return white, white
    trimmed = flux[:(len(flux) // n_bin) * n_bin].reshape(-1, n_bin)
    binned = np.nanmedian(trimmed, axis=1)
    _, sig_bin = _mad(binned)
    expected_white = white / math.sqrt(n_bin)
    return white, max(sig_bin, expected_white)


def _differential_detrend_tile(
    time_bjd: np.ndarray,
    flux_mat: np.ndarray,
    err_mat: np.ndarray,
    star_xy: np.ndarray,
    star_tmag: np.ndarray,
    star_contam: np.ndarray,
    *,
    planet_filters: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Apply ensemble photometry, with optional planet-specific filtering."""
    n_stars, n_t = flux_mat.shape
    norm_raw = np.full_like(flux_mat, np.nan)
    norm_err = np.full_like(err_mat, np.nan)
    meds = np.zeros(n_stars, dtype=float)
    raw_mad = np.full(n_stars, np.inf, dtype=float)
    valid_star = np.zeros(n_stars, dtype=bool)

    for i in range(n_stars):
        f = flux_mat[i]
        ok = np.isfinite(f) & (f > 0)
        if int(ok.sum()) < max(20, int(0.45 * n_t)):
            continue
        m, s = _mad(f[ok])
        if m <= 0:
            continue
        meds[i] = m
        raw_mad[i] = s / m
        norm_raw[i] = f / m
        norm_err[i] = np.where(np.isfinite(err_mat[i]) & (err_mat[i] > 0), err_mat[i] / m, s / m)
        valid_star[i] = True

    # Identify global quiet pool for SysRem/PCA common modes
    quiet_pool = [
        i for i in range(n_stars)
        if valid_star[i] and star_contam[i] <= 0.45 and raw_mad[i] < 0.03
    ]
    quiet_pool.sort(key=lambda i: raw_mad[i])

    # Build up to 3 common-mode basis vectors from quiet stars (after dividing by median ensemble)
    cbvs = np.zeros((0, n_t), dtype=float)
    # A variable target can enter the global PCA basis and suppress its own
    # eclipses differently in each aperture. Keep only leave-one-out ensemble
    # correction for the stellar survey.
    if planet_filters and len(quiet_pool) >= 6:
        q_idx = quiet_pool[:min(24, len(quiet_pool))]
        q_mat = norm_raw[q_idx].copy()
        for r in range(q_mat.shape[0]):
            bad = ~np.isfinite(q_mat[r])
            q_mat[r, bad] = 1.0
        q_centered = q_mat - np.median(q_mat, axis=1, keepdims=True)
        # Clip >4 sigma outliers before SVD so a planet in one star doesn't leak into CBV
        q_sig = np.maximum(1.4826 * np.median(np.abs(q_centered), axis=1, keepdims=True), 1e-4)
        q_clipped = np.clip(q_centered, -4.0 * q_sig, 4.0 * q_sig)
        try:
            _, _, vt = np.linalg.svd(q_clipped, full_matrices=False)
            cbvs = vt[:min(3, vt.shape[0])]
        except np.linalg.LinAlgError:
            cbvs = np.zeros((0, n_t), dtype=float)

    detrended = np.full_like(flux_mat, np.nan)
    det_err = np.full_like(err_mat, np.nan)
    diag = [dict(ok=False, n_comp=0, white_ppm=0.0, red_ppm=0.0) for _ in range(n_stars)]

    for i in range(n_stars):
        if not valid_star[i]:
            continue
        # Leave-one-out comparison stars inside same tile, >= 2.5 px away
        comps = [
            j for j in quiet_pool
            if j != i and math.hypot(star_xy[j, 0] - star_xy[i, 0], star_xy[j, 1] - star_xy[i, 1]) >= 2.5
        ]
        # Prefer brightness-matched quiet stars
        comps.sort(key=lambda j: (abs(star_tmag[j] - star_tmag[i]) * 0.4 + raw_mad[j] * 100.0))
        comps = comps[:20]
        f_i = norm_raw[i].copy()
        e_i = norm_err[i].copy()
        ok = np.isfinite(f_i)
        if len(comps) >= 2:
            c_mat = norm_raw[comps]
            w = _huber_ensemble_weights(c_mat, max_weight=0.25)
            # Weighted average using available comparison stars per cadence
            c_valid = np.isfinite(c_mat)
            w_eff = (c_valid * w[:, None]).sum(axis=0)
            c_flux = np.where(c_valid, c_mat, 0.0).T @ w
            good_c = w_eff > 0.3
            ref = np.ones(n_t, dtype=float)
            ref[good_c] = c_flux[good_c] / w_eff[good_c]
            f_diff = f_i / np.maximum(ref, 1e-3)
        else:
            f_diff = f_i.copy()

        # Fill isolated NaNs cleanly before CBV + rotation detrend
        ok = np.isfinite(f_diff)
        if int(ok.sum()) < max(20, int(0.45 * n_t)):
            continue
        t_ok = time_bjd[ok]
        y_ok = f_diff[ok]
        e_ok = e_i[ok]

        # Self-gated common-mode (SysRem/PCA) projection on out-of-dip points
        if len(cbvs) > 0:
            y_med, y_sig = _mad(y_ok)
            inlier = np.abs(y_ok - y_med) <= 3.0 * max(y_sig, 1e-4)
            if int(inlier.sum()) >= 20:
                basis = cbvs[:, ok].T
                design = np.column_stack([np.ones(len(y_ok)), basis])
                coef, *_ = np.linalg.lstsq(design[inlier], y_ok[inlier], rcond=None)
                model = design @ coef
                cand_y = y_ok / np.maximum(model, 0.1)
                if _mad(cand_y)[1] < 0.98 * y_sig:
                    y_ok = cand_y

        y_rot = _rotation_detrend(t_ok, y_ok, window_days=1.5) if planet_filters else y_ok
        white, red = _pont_red_noise(t_ok, y_rot, bin_hours=2.0)
        detrended[i, ok] = y_rot
        det_err[i, ok] = np.maximum(e_ok, white)
        diag[i] = dict(
            ok=True,
            n_comp=len(comps),
            white_ppm=round(white * 1e6, 1),
            red_ppm=round(red * 1e6, 1),
            white=white,
            red=red,
        )

    return detrended, det_err, diag


def _single_transit_search(
    t: np.ndarray,
    y: np.ndarray,
    white_sig: float,
    red_sig: float,
    *,
    durations_h: tuple[float, ...] = (1.5, 2.5, 4.0, 6.0, 8.5, 11.0),
) -> dict | None:
    """Matched-filter box dip search for isolated single transits (gap-guarded)."""
    n = len(t)
    if n < 30:
        return None
    dt_med = float(np.median(np.diff(t)))
    if dt_med <= 0:
        return None
    best = None
    best_snr = 0.0
    for dur_h in durations_h:
        dur_d = dur_h / 24.0
        half = 0.5 * dur_d
        k = max(3, int(round(dur_d / dt_med)))
        if k >= n // 3:
            continue
        # Step across candidate centers every ~max(1, k // 4) cadences
        step = max(1, k // 4)
        for center_idx in range(k, n - k, step):
            tc = t[center_idx]
            in_m = np.abs(t - tc) <= half
            n_in = int(in_m.sum())
            if n_in < max(3, int(0.65 * k)):
                continue
            # Require clean baseline on BOTH sides of the dip (no big sector downlink gap!)
            left_m = (t >= tc - 2.5 * dur_d) & (t < tc - 0.7 * dur_d)
            right_m = (t > tc + 0.7 * dur_d) & (t <= tc + 2.5 * dur_d)
            if int(left_m.sum()) < max(3, k // 2) or int(right_m.sum()) < max(3, k // 2):
                continue
            # Reject single-cadence cosmic-ray/outlier artifacts: require >= 3 points below -1.2 sigma
            base = float(np.median(y[left_m | right_m]))
            dip_pts = base - y[in_m]
            if int((dip_pts > 1.2 * white_sig).sum()) < max(3, int(0.45 * n_in)):
                continue
            depth = float(np.median(dip_pts))
            if depth <= 0:
                continue
            # Red-noise-scaled uncertainty across transit duration (Pont et al. 2006)
            eff_err = max(red_sig * math.sqrt(2.0 / dur_h), white_sig / math.sqrt(n_in))
            snr = depth / max(eff_err, 1e-6)
            if snr > best_snr:
                best_snr = snr
                best = dict(
                    kind="single",
                    period_days=0.0,
                    t0_bjd=float(tc),
                    duration_hours=float(dur_h),
                    depth_ppm=float(depth * 1e6),
                    red_snr=float(snr),
                    n_transits=1,
                )
    return best


def _periodic_bls_search(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    white_sig: float,
    red_sig: float,
) -> dict | None:
    """Box Least Squares periodic transit search with red-noise SNR scaling."""
    span = float(t[-1] - t[0])
    if len(t) < 40 or span < 2.0:
        return None
    max_per = min(13.5, 0.49 * span)
    if max_per <= 0.55:
        return None
    durations = np.array([d for d in (0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.34) if d < 0.22 * max_per])
    if len(durations) == 0:
        return None
    # Clip upward flares/spikes above +4 sigma so they never bias BLS out-of-transit mean
    y_bls = np.minimum(y, 1.0 + 4.0 * white_sig)
    bls = BoxLeastSquares(t, y_bls, dy=e)
    periods = bls.autoperiod(durations, minimum_period=0.42, maximum_period=max_per, frequency_factor=2.0)
    if len(periods) > 2500:
        periods = np.linspace(0.42, max_per, 2500)
    res = bls.power(periods, durations, objective="snr", oversample=5)
    if not np.isfinite(res.power).any():
        return None
    idx = int(np.nanargmax(res.power))
    per = float(res.period[idx])
    t0 = float(res.transit_time[idx])
    dur_d = float(res.duration[idx])
    if not (dur_d > 0 and per > 0):
        return None

    # Count distinct observed transits with >= 2 in-transit cadences AND real individual dip support
    cycles = np.round((t - t0) / per).astype(int)
    in_tr = np.abs((t - t0) - cycles * per) <= 0.5 * dur_d
    out_tr = ~in_tr
    n_in = int(in_tr.sum())
    if n_in < 4 or int(out_tr.sum()) < 10:
        return None
    base = float(np.median(y[out_tr]))
    depth = float(base - np.median(y[in_tr]))
    if not (math.isfinite(depth) and depth > 0):
        return None
    real_cycles = 0
    for cyc in np.unique(cycles[in_tr]):
        cm = in_tr & (cycles == cyc)
        nc = int(cm.sum())
        if nc < 2:
            continue
        c_depth = float(base - np.median(y[cm]))
        if c_depth > max(1.8 * white_sig / math.sqrt(nc), 0.25 * depth):
            real_cycles += 1
    if real_cycles < 2:
        return None
    n_transits = real_cycles

    # Red-noise-corrected SNR over all supported transits
    dur_h = dur_d * 24.0
    per_tr_err = max(red_sig * math.sqrt(2.0 / dur_h), white_sig / math.sqrt(max(1, n_in / n_transits)))
    red_snr = depth / max(per_tr_err / math.sqrt(n_transits), 1e-6)
    return dict(
        kind="periodic",
        period_days=per,
        t0_bjd=t0,
        duration_hours=dur_h,
        depth_ppm=float(depth * 1e6),
        red_snr=float(red_snr),
        n_transits=n_transits,
    )


def _search_one_curve(t: np.ndarray, y: np.ndarray, e: np.ndarray, white_sig: float, red_sig: float) -> dict | None:
    per = _periodic_bls_search(t, y, e, white_sig, red_sig)
    sng = _single_transit_search(t, y, white_sig, red_sig)
    if per and sng:
        # Prefer periodic when it has strong support (>= 7.0) and comparable/higher SNR
        if per["red_snr"] >= 7.0 and per["red_snr"] >= 0.85 * sng["red_snr"]:
            return per
        return sng if sng["red_snr"] > per["red_snr"] else per
    return per or sng


def _difference_image_centroid(
    t: np.ndarray,
    cleaned_cube: np.ndarray,
    good_idx: np.ndarray,
    cand: dict,
    sx: float,
    sy: float,
) -> tuple[float, float]:
    """Compute per-transit local (out-of-transit minus in-transit) difference image centroid shift.

    Subtracting immediate flanking out-of-transit frames around each individual transit
    cancels slow spacecraft pointing jitter and thermal drift (Bryson et al. 2013).
    """
    ny, nx = cleaned_cube.shape[1], cleaned_cube.shape[2]
    ix, iy = int(round(sx)), int(round(sy))
    x1, x2 = max(0, ix - 3), min(nx, ix + 4)
    y1, y2 = max(0, iy - 3), min(ny, iy + 4)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 0.0, 0.0

    per = float(cand["period_days"])
    t0 = float(cand["t0_bjd"])
    dur_d = max(0.02, float(cand["duration_hours"]) / 24.0)
    if cand["kind"] == "periodic" and per > 0:
        cycles = np.round((t - t0) / per).astype(int)
        centers = [t0 + int(c) * per for c in np.unique(cycles)]
    else:
        centers = [t0]

    per_transit_diffs = []
    for tc in centers:
        dt_c = t - tc
        in_m = np.abs(dt_c) <= 0.5 * dur_d
        out_m = (np.abs(dt_c) > 0.9 * dur_d) & (np.abs(dt_c) <= 3.0 * dur_d)
        if int(in_m.sum()) < 2 or int(out_m.sum()) < 4:
            continue
        in_stamp = np.nanmedian(cleaned_cube[good_idx[in_m], y1:y2, x1:x2], axis=0)
        out_stamp = np.nanmedian(cleaned_cube[good_idx[out_m], y1:y2, x1:x2], axis=0)
        per_transit_diffs.append(out_stamp - in_stamp)

    if not per_transit_diffs:
        return 0.0, 0.0

    stack = np.asarray(per_transit_diffs, dtype=float)
    diff = np.nanmedian(stack, axis=0)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    rad_mask = ((xx - sx) ** 2 + (yy - sy) ** 2) <= 3.0 ** 2
    valid_diff = np.where(rad_mask & np.isfinite(diff), diff, 0.0)
    peak = float(valid_diff.max())
    if peak <= 0:
        return 0.0, 0.0
    pos = np.where(valid_diff >= 0.25 * peak, valid_diff, 0.0)
    total = float(pos.sum())
    if total <= 0:
        return 0.0, 0.0
    cx = float((pos * xx).sum() / total)
    cy = float((pos * yy).sum() / total)
    offset_px = math.hypot(cx - sx, cy - sy)
    if len(per_transit_diffs) >= 2:
        diff_std = np.nanstd(stack, axis=0) / math.sqrt(len(per_transit_diffs))
        sig_flux = float(np.sqrt(np.nansum(np.where(rad_mask, diff_std ** 2, 0.0))))
        snr_diff = total / max(sig_flux, 1e-6)
    else:
        bg_vals = diff[rad_mask & (valid_diff < 0.15 * peak)]
        _, bg_sig = _mad(bg_vals)
        snr_diff = total / max(bg_sig * math.sqrt(max(1, int((pos > 0).sum()))), 1e-6)
    err_px = max(0.08, 1.2 / max(snr_diff, 0.5))
    return round(offset_px * TESS_PIXEL_SCALE_ARCSEC, 2), round(offset_px / err_px, 2)


def _fit_physical_transit(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    exptime_s: np.ndarray,
    cand: dict,
    r_star_rsun: float,
) -> dict:
    """Fit quadratic limb-darkened batman transit model for Rp/Rs, impact parameter, and radius."""
    per = cand["period_days"] if cand["kind"] == "periodic" and cand["period_days"] > 0 else max(30.0, float(t[-1] - t[0]) * 1.5)
    t0 = cand["t0_bjd"]
    dur_d = max(0.02, cand["duration_hours"] / 24.0)
    depth0 = max(1e-4, min(0.5, cand["depth_ppm"] / 1e6))
    rp0 = math.sqrt(depth0)
    # Focus fit on ±2.5 transit durations around transits
    phase_dt = ((t - t0 + 0.5 * per) % per) - 0.5 * per if cand["kind"] == "periodic" else (t - t0)
    near = np.abs(phase_dt) <= 2.5 * dur_d
    if int(near.sum()) < 8:
        rp_rearth = rp0 * r_star_rsun * R_SUN_TO_R_EARTH
        return dict(rp_over_rs=round(rp0, 4), impact_b=0.4, rp_rearth=round(rp_rearth, 2),
                    rp_rjup=round(rp_rearth / R_JUP_TO_R_EARTH, 3), fit_ok=False)

    tn = phase_dt[near]
    yn = y[near]
    en = np.maximum(e[near], 1e-4)
    exp_d = float(np.median(exptime_s[near])) / 86400.0
    a_init = max(2.5, per / (math.pi * dur_d))

    params = batman.TransitParams()
    params.t0 = 0.0
    params.per = per
    params.rp = rp0
    params.a = a_init
    params.inc = math.degrees(math.acos(min(0.95, 0.35 / a_init)))
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = "quadratic"
    params.u = [0.35, 0.25]
    supersample = 5 if exp_d > 0.005 else 1
    model = batman.TransitModel(params, tn, supersample_factor=supersample, exp_time=max(exp_d, 1e-4))

    def residuals(p):
        dt0, rp, b_val, a_val = p
        params.t0 = float(dt0)
        params.rp = float(rp)
        params.a = float(a_val)
        cos_i = min(0.995, max(0.0, float(b_val) / max(float(a_val), 1.05)))
        params.inc = math.degrees(math.acos(cos_i))
        lc = model.light_curve(params)
        return (yn - lc) / en

    try:
        sol = least_squares(
            residuals,
            x0=[0.0, rp0, 0.35, a_init],
            bounds=([-0.3 * dur_d, 0.005, 0.0, 1.5], [0.3 * dur_d, 0.75, 0.99, max(200.0, a_init * 4.0)]),
            max_nfev=80,
        )
        rp_fit = float(sol.x[1])
        b_fit = float(sol.x[2])
        fit_ok = bool(sol.success)
    except Exception:
        rp_fit, b_fit, fit_ok = rp0, 0.4, False

    rp_rearth = rp_fit * r_star_rsun * R_SUN_TO_R_EARTH
    return dict(
        rp_over_rs=round(rp_fit, 4),
        impact_b=round(b_fit, 3),
        rp_rearth=round(rp_rearth, 2),
        rp_rjup=round(rp_rearth / R_JUP_TO_R_EARTH, 3),
        fit_ok=fit_ok,
    )


def _vet_candidate(
    t: np.ndarray,
    y_tight: np.ndarray,
    e_tight: np.ndarray,
    y_wide: np.ndarray,
    exptime_s: np.ndarray,
    good_idx: np.ndarray,
    cleaned_cube: np.ndarray,
    star: dict,
    sx: float,
    sy: float,
    cand: dict,
    inv_snr: float,
    white_sig: float,
    red_sig: float,
    bad_times: np.ndarray,
) -> dict:
    """Run all 6 on-device TESS vetting checks (odd/even, secondary, physical fit, centroid, aperture, gap)."""
    per = cand["period_days"]
    t0 = cand["t0_bjd"]
    dur_d = max(0.02, cand["duration_hours"] / 24.0)
    reasons = []

    if cand["kind"] == "periodic" and per > 0:
        cycles = np.round((t - t0) / per).astype(int)
        dt_phase = (t - t0) - cycles * per
        in_tr = np.abs(dt_phase) <= 0.5 * dur_d
        out_tr = (np.abs(dt_phase) > 1.0 * dur_d) & (np.abs(dt_phase) <= 3.5 * dur_d)
        # 1. Odd vs Even depth check
        odd_m = in_tr & ((cycles % 2) != 0)
        even_m = in_tr & ((cycles % 2) == 0)
        odd_even_sigma = 0.0
        if int(odd_m.sum()) >= 2 and int(even_m.sum()) >= 2:
            d_odd = 1.0 - float(np.median(y_tight[odd_m]))
            d_even = 1.0 - float(np.median(y_tight[even_m]))
            se = math.hypot(white_sig / math.sqrt(int(odd_m.sum())), white_sig / math.sqrt(int(even_m.sum())))
            odd_even_sigma = abs(d_odd - d_even) / max(se, 1e-6)
            if odd_even_sigma > 3.5 and abs(d_odd - d_even) > 0.25 * max(d_odd, d_even, 1e-4):
                reasons.append("odd_even_mismatch")
        # 2. Secondary eclipse check around phase 0.5
        sec_dt = ((t - (t0 + 0.5 * per) + 0.5 * per) % per) - 0.5 * per
        sec_m = np.abs(sec_dt) <= 0.5 * dur_d
        secondary_sigma = 0.0
        if int(sec_m.sum()) >= 3:
            sec_depth = 1.0 - float(np.median(y_tight[sec_m]))
            sec_err = max(red_sig / math.sqrt(max(1, cand["n_transits"])), white_sig / math.sqrt(int(sec_m.sum())))
            secondary_sigma = max(0.0, sec_depth / max(sec_err, 1e-6))
            if secondary_sigma > 3.5 and sec_depth > 0.25 * (cand["depth_ppm"] / 1e6):
                reasons.append("secondary_eclipse")
    else:
        in_tr = np.abs(t - t0) <= 0.5 * dur_d
        out_tr = (np.abs(t - t0) > 1.0 * dur_d) & (np.abs(t - t0) <= 3.5 * dur_d)
        odd_even_sigma = 0.0
        secondary_sigma = 0.0

    # 3. Physical transit model fit
    r_star = float(star.get("r_star") or 1.0)
    if not (0.08 <= r_star <= 50.0):
        r_star = 1.0
    fit = _fit_physical_transit(t, y_tight, e_tight, exptime_s, cand, r_star)
    if fit["rp_rjup"] > 2.2:
        reasons.append("stellar_companion_radius")
    elif fit["impact_b"] > 0.95 and fit["rp_rjup"] > 1.5:
        reasons.append("v_shaped_grazing")

    # 4. In-transit vs Out-of-transit Difference Image Centroid Shift (per-transit local baseline)
    centroid_arcsec, centroid_sigma = _difference_image_centroid(
        t, cleaned_cube, good_idx, cand, sx, sy,
    )
    if centroid_arcsec > 12.0 and centroid_sigma > 3.5:
        reasons.append("off_target_centroid")

    # 5. Tight (1.5 px) vs Wide (2.5 px) Aperture Depth Consistency
    aperture_ratio = 1.0
    if np.isfinite(y_wide[in_tr]).sum() >= 3 and np.isfinite(y_wide[out_tr]).sum() >= 6:
        d_tight = float(np.nanmedian(y_tight[out_tr]) - np.nanmedian(y_tight[in_tr]))
        d_wide = float(np.nanmedian(y_wide[out_tr]) - np.nanmedian(y_wide[in_tr]))
        if d_tight > 1e-5:
            aperture_ratio = d_wide / d_tight
            if not 0.0 <= aperture_ratio <= 100.0:
                reasons.append("inconsistent_aperture_depth")
            if aperture_ratio > 1.55 and (d_wide - d_tight) > 3.0 * white_sig / math.sqrt(max(1, int(in_tr.sum()))):
                reasons.append("aperture_blend")

    # 6. Momentum-dump / quality-gap proximity
    near_gap = False
    if len(bad_times) > 0 and int(in_tr.sum()) > 0:
        t_in = t[in_tr]
        nearest = np.min(np.abs(t_in[:, None] - bad_times[None, :]), axis=1)
        if float((nearest <= 1.0 / 24.0).mean()) > 0.40:
            near_gap = True
            reasons.append("near_quality_gap")

    asymmetry = cand["red_snr"] / max(inv_snr, 2.5)
    if asymmetry < 1.5:
        reasons.append("inverted_control_asymmetry")

    return dict(
        odd_even_sigma=round(float(odd_even_sigma), 2),
        secondary_sigma=round(float(secondary_sigma), 2),
        centroid_offset_arcsec=float(centroid_arcsec),
        centroid_sigma=float(centroid_sigma),
        aperture_depth_ratio=round(float(aperture_ratio), 3),
        near_gap=near_gap,
        inv_snr=round(float(inv_snr), 2),
        asymmetry=round(float(asymmetry), 2),
        **fit,
        quality=len(reasons) == 0,
        vetting_flags=reasons[:6],
    )


def _save_candidate_evidence(output: Path, cand: dict, t: np.ndarray, y: np.ndarray) -> None:
    """Persist lightweight local phase/light-curve evidence for volunteer inspection."""
    stamps_dir = output / "candidates"
    stamps_dir.mkdir(parents=True, exist_ok=True)
    stem = f"tic_{cand['tic_id']}"
    np.savez_compressed(
        stamps_dir / f"{stem}.npz",
        time_bjd=t.astype(np.float64),
        flux=y.astype(np.float32),
    )


@dataclass
class TilePhotometry:
    tile_sha256: str
    time: np.ndarray
    exposure: np.ndarray
    bad_times: np.ndarray
    cleaned: np.ndarray
    good_idx: np.ndarray
    star_xy: np.ndarray
    tight: np.ndarray
    error: np.ndarray
    wide: np.ndarray
    diagnostics: list[dict]
    jitter_rms_px: float


def measure_tess_tile(
    batch: dict,
    *,
    planet_filters: bool,
    source_url: str | Path | None = None,
    session=None,
    before_write: Callable | None = None,
    checkpoint: Callable | None = None,
    frame_workers: Callable | None = None,
) -> TilePhotometry:
    """Extract both apertures once, preserving the mapping to original image cadences."""
    workers = frame_workers() if callable(frame_workers) else 4

    cube = fetch_tess_tile(
        batch, source_url=source_url, session=session,
        before_write=before_write, checkpoint=checkpoint, workers=workers,
    )
    time_bjd = cube["time_bjd"]
    exptime_s = cube["exptime_s"]
    quality = cube["quality"]
    flux_cube = cube["flux"]
    err_cube = cube["err"]
    wcs = cube["wcs"]
    x0, y0 = cube["x0"], cube["y0"]

    # Step 1: Cadence quality & extreme scattered-light masking
    frame_meds = np.nanmedian(flux_cube.reshape(len(flux_cube), -1), axis=1)
    med_sky, mad_sky = _mad(frame_meds[(quality & TESS_QUALITY_BAD_MASK) == 0])
    sky_ok = np.isfinite(frame_meds)
    if mad_sky > 0:
        sky_ok &= (frame_meds - med_sky) <= 6.0 * mad_sky
    good_cadences = np.isfinite(time_bjd) & ((quality & TESS_QUALITY_BAD_MASK) == 0) & sky_ok
    if int(good_cadences.sum()) < 25:
        raise ValueError("Insufficient usable TESS cadences in tile")
    bad_times = time_bjd[~good_cadences & np.isfinite(time_bjd)]

    stars = list(batch["stars"])
    ra_arr = np.array([s["ra"] for s in stars], dtype=float)
    dec_arr = np.array([s["dec"] for s in stars], dtype=float)
    px_full, py_full = wcs.world_to_pixel_values(ra_arr, dec_arr)
    star_xy = np.column_stack([px_full - x0, py_full - y0])
    star_tmag = np.array([s["tmag"] for s in stars], dtype=float)
    star_contam = np.array([s["contam"] for s in stars], dtype=float)

    if checkpoint:
        checkpoint("Cleaning background and tracking spacecraft jitter", 48)
    cleaned, _ = _subtract_2d_background(flux_cube, good_cadences, star_xy, star_tmag)
    jx, jy = _track_jitter(cleaned, good_cadences, star_xy, star_tmag, star_contam)

    if checkpoint:
        checkpoint("Extracting multi-aperture star photometry", 58)
    ext = _extract_star_series(cleaned, err_cube, good_cadences, star_xy, jx, jy)
    t_good = time_bjd[ext["good_idx"]]
    exp_good = exptime_s[ext["good_idx"]]

    if checkpoint:
        checkpoint("Running differential photometry and SysRem detrending" if planet_filters
                   else "Measuring stellar differential photometry", 68)
    det_tight, err_tight, diag_tight = _differential_detrend_tile(
        t_good, ext["flux_tight"], ext["err_tight"], star_xy, star_tmag, star_contam,
        planet_filters=planet_filters,
    )
    det_wide, _, _ = _differential_detrend_tile(
        t_good, ext["flux_wide"], ext["err_wide"], star_xy, star_tmag, star_contam,
        planet_filters=planet_filters,
    )
    idx = ext["good_idx"]
    return TilePhotometry(
        tile_sha256=cube["tile_sha256"], time=t_good, exposure=exp_good, bad_times=bad_times,
        cleaned=cleaned, good_idx=idx, star_xy=star_xy, tight=det_tight, error=err_tight,
        wide=det_wide, diagnostics=diag_tight,
        jitter_rms_px=round(float(math.hypot(np.std(jx[idx]), np.std(jy[idx]))), 4),
    )


def analyse_tess_tile(
    batch: dict,
    output: Path,
    *,
    source_url: str | Path | None = None,
    session=None,
    before_write: Callable | None = None,
    checkpoint: Callable | None = None,
    frame_workers: Callable | None = None,
) -> dict:
    """Run true image-level differential photometry & transit search on one TESS FFI tile."""
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    tile = measure_tess_tile(
        batch, planet_filters=True, source_url=source_url, session=session,
        before_write=before_write, checkpoint=checkpoint, frame_workers=frame_workers,
    )
    stars = batch["stars"]
    t_good, exp_good = tile.time, tile.exposure
    det_tight, err_tight, det_wide = tile.tight, tile.error, tile.wide
    diag_tight, star_xy = tile.diagnostics, tile.star_xy

    if not math.isfinite(tile.jitter_rms_px) or not (0.0 <= tile.jitter_rms_px <= 10.0):
        raise ValueError("Insufficient usable TESS cadences in tile")

    if checkpoint:
        checkpoint("Searching for repeating transits, single dips, and inverted controls", 78)
    candidates = []
    inverted_hits = 0
    stars_measured = 0
    red_ppms = []

    for i, star in enumerate(stars):
        d = diag_tight[i]
        if not d["ok"]:
            continue
        stars_measured += 1
        red_ppm = float(d["red_ppm"])
        if math.isfinite(red_ppm) and 0.0 <= red_ppm <= 1_000_000.0:
            red_ppms.append(red_ppm)
        if not star.get("own", True):
            continue  # Overlap border star used as comparison only; owned by neighboring tile
        ok = np.isfinite(det_tight[i])
        ti = t_good[ok]
        yi = det_tight[i, ok]
        ei = err_tight[i, ok]
        expi = exp_good[ok]
        yw = det_wide[i, ok]
        white_sig, red_sig = d["white"], d["red"]

        # Inverted-flux null control (upside-down light curve, clipping inverted downward transits)
        y_inv = np.minimum(2.0 - yi, 1.0 + 3.5 * white_sig)
        inv_hit = _search_one_curve(ti, y_inv, ei, white_sig, red_sig)
        inv_snr = float(inv_hit["red_snr"]) if inv_hit else 0.0

        hit = _search_one_curve(ti, yi, ei, white_sig, red_sig)
        if inv_hit:
            inv_thresh = 7.5 if inv_hit["kind"] == "periodic" else 8.5
            down_snr = float(hit["red_snr"]) if hit else 0.0
            if inv_snr >= inv_thresh and inv_snr >= 1.5 * max(down_snr, 2.5):
                inverted_hits += 1

        if not hit:
            continue
        thresh = 7.5 if hit["kind"] == "periodic" else 8.5
        if hit["red_snr"] < thresh:
            continue

        vet = _vet_candidate(
            ti, yi, ei, yw, expi, tile.good_idx[ok], tile.cleaned, star,
            float(star_xy[i, 0]), float(star_xy[i, 1]),
            hit, inv_snr, white_sig, red_sig, tile.bad_times,
        )
        entry = dict(
            tic_id=int(star["tic_id"]),
            ra_deg=round(float(star["ra"]), 6),
            dec_deg=round(float(star["dec"]), 6),
            tmag=round(float(star["tmag"]), 3),
            r_star_rsun=round(float(star.get("r_star") or 1.0), 3),
            teff_k=int(round(float(star.get("teff") or 5700))),
            contam=round(float(star.get("contam") or 0.0), 4),
            kind=hit["kind"],
            period_days=round(float(hit["period_days"]), 6),
            t0_bjd=round(float(hit["t0_bjd"]), 6),
            duration_hours=round(float(hit["duration_hours"]), 3),
            depth_ppm=round(float(hit["depth_ppm"]), 1),
            red_snr=round(float(hit["red_snr"]), 2),
            n_transits=int(hit["n_transits"]),
            n_comp=int(d["n_comp"]),
            red_noise_ppm=float(d["red_ppm"]),
            **vet,
        )
        if vet["quality"]:
            _save_candidate_evidence(output, entry, ti, yi)
        # Preserve the curve for inspection, but never rank an outlier ahead of
        # a usable detection when selecting the 64 candidates for this tile.
        if not tess_signal_in_range(entry):
            entry["quality"] = False
            entry["vetting_flags"] = [*entry["vetting_flags"], "measurement_out_of_range"]
        candidates.append(entry)

    candidates.sort(key=lambda c: (not c["quality"], -c["red_snr"]))
    candidates = candidates[:64]
    for idx, c in enumerate(candidates, 1):
        c["id"] = f"tess-{idx:03d}"

    return dict(
        id=batch["id"],
        engine=PIPELINE_VERSION,
        sector=int(batch["sector"]),
        camera=int(batch["camera"]),
        ccd=int(batch["ccd"]),
        tile_sha256=tile.tile_sha256,
        n_cadences_total=len(tile.cleaned),
        n_cadences_good=int(len(t_good)),
        span_days=round(float(t_good[-1] - t_good[0]), 4),
        stars_catalog=len(stars),
        stars_measured=int(stars_measured),
        median_red_ppm=round(float(np.median(red_ppms)) if red_ppms else 0.0, 1),
        jitter_rms_px=tile.jitter_rms_px,
        inverted_hits=int(inverted_hits),
        candidates=candidates,
        seconds=round(time.monotonic() - started, 3),
    )


def analyse_tess_followup(
    batch: dict,
    output: Path,
    *,
    source_url: str | Path | None = None,
    session=None,
    before_write: Callable | None = None,
    checkpoint: Callable | None = None,
    frame_workers: Callable | None = None,
) -> dict:
    """Targeted multi-sector TESS FFI differential photometry follow-up for one candidate TIC star."""
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    workers = frame_workers() if callable(frame_workers) else 4

    cube = fetch_tess_tile(
        batch, source_url=source_url, session=session,
        before_write=before_write, checkpoint=checkpoint, workers=workers,
    )
    time_bjd = cube["time_bjd"]
    exptime_s = cube["exptime_s"]
    quality = cube["quality"]
    flux_cube = cube["flux"]
    err_cube = cube["err"]
    wcs = cube["wcs"]
    x0, y0 = cube["x0"], cube["y0"]
    n_cad = flux_cube.shape[0]

    frame_meds = np.nanmedian(flux_cube.reshape(n_cad, -1), axis=1)
    med_sky, mad_sky = _mad(frame_meds[(quality & TESS_QUALITY_BAD_MASK) == 0])
    sky_ok = np.isfinite(frame_meds) & ((frame_meds - med_sky) <= 6.0 * max(mad_sky, 1e-6))
    good_cadences = np.isfinite(time_bjd) & ((quality & TESS_QUALITY_BAD_MASK) == 0) & sky_ok
    if int(good_cadences.sum()) < 25:
        raise ValueError("Insufficient usable TESS cadences in follow-up cutout")
    bad_times = time_bjd[~good_cadences & np.isfinite(time_bjd)]

    stars = list(batch["stars"])
    target_tic = int(batch["target_tic"])
    t_idx = next((i for i, s in enumerate(stars) if int(s["tic_id"]) == target_tic), None)
    if t_idx is None:
        raise ValueError("Target TIC missing from follow-up star list")

    ra_arr = np.array([s["ra"] for s in stars], dtype=float)
    dec_arr = np.array([s["dec"] for s in stars], dtype=float)
    px_full, py_full = wcs.world_to_pixel_values(ra_arr, dec_arr)
    star_xy = np.column_stack([px_full - x0, py_full - y0])
    star_tmag = np.array([s["tmag"] for s in stars], dtype=float)
    star_contam = np.array([s["contam"] for s in stars], dtype=float)

    if checkpoint:
        checkpoint("Cleaning follow-up TESS cutout", 52)
    cleaned, _ = _subtract_2d_background(flux_cube, good_cadences, star_xy, star_tmag)
    jx, jy = _track_jitter(cleaned, good_cadences, star_xy, star_tmag, star_contam)
    ext = _extract_star_series(cleaned, err_cube, good_cadences, star_xy, jx, jy)
    t_good = time_bjd[ext["good_idx"]]
    exp_good = exptime_s[ext["good_idx"]]

    if checkpoint:
        checkpoint("Measuring differential light curve in follow-up sector", 70)
    det_tight, err_tight, diag_tight = _differential_detrend_tile(
        t_good, ext["flux_tight"], ext["err_tight"], star_xy, star_tmag, star_contam,
    )
    det_wide, _, _ = _differential_detrend_tile(
        t_good, ext["flux_wide"], ext["err_wide"], star_xy, star_tmag, star_contam,
    )
    d = diag_tight[t_idx]
    jitter_rms_px = round(float(math.hypot(np.std(jx[ext["good_idx"]]), np.std(jy[ext["good_idx"]]))), 4)
    if (
        not d["ok"]
        or not math.isfinite(float(d["red_ppm"]))
        or not (0.0 <= float(d["red_ppm"]) <= 1_000_000.0)
        or not math.isfinite(jitter_rms_px)
        or not (0.0 <= jitter_rms_px <= 10.0)
    ):
        raise ValueError("Follow-up target star could not be measured cleanly")

    ok = np.isfinite(det_tight[t_idx])
    ti, yi, ei, expi, yw = t_good[ok], det_tight[t_idx, ok], err_tight[t_idx, ok], exp_good[ok], det_wide[t_idx, ok]
    white_sig, red_sig = d["white"], d["red"]
    pred = batch["prediction"]
    pred_per = float(pred["period_days"])
    pred_t0 = float(pred["t0_bjd"])
    pred_dur_h = float(pred["duration_hours"])
    pred_depth_ppm = float(pred["depth_ppm"])

    if checkpoint:
        checkpoint("Testing predicted transit ephemeris and phase controls", 85)

    supported = False
    cand_list = []
    fup_meta: dict = {}

    if pred_per > 0:
        dur_d = max(0.02, pred_dur_h / 24.0)
        cycles = np.round((ti - pred_t0) / pred_per).astype(int)
        dt_phase = (ti - pred_t0) - cycles * pred_per
        in_tr = np.abs(dt_phase) <= 0.5 * dur_d
        out_tr = (np.abs(dt_phase) > 1.0 * dur_d) & (np.abs(dt_phase) <= 3.5 * dur_d)
        n_in = int(in_tr.sum())
        uniq_c, cnts = np.unique(cycles[in_tr], return_counts=True) if n_in else (np.array([]), np.array([]))
        n_transits = int((cnts >= 2).sum())
        if n_in >= 3 and n_transits >= 1 and int(out_tr.sum()) >= 6:
            depth = float(np.median(yi[out_tr]) - np.median(yi[in_tr]))
            per_tr_err = max(red_sig * math.sqrt(max(1.0, 2.0 / pred_dur_h)), white_sig / math.sqrt(max(1, n_in / n_transits)))
            snr = depth / max(per_tr_err / math.sqrt(n_transits), 1e-6)
            # 64 phase-shifted null controls across the period
            ctrl_snrs = []
            for k_shift in range(1, 65):
                t_shift = pred_t0 + pred_per * (k_shift / 65.0)
                c_dt = ((ti - t_shift + 0.5 * pred_per) % pred_per) - 0.5 * pred_per
                if abs(((t_shift - pred_t0 + 0.5 * pred_per) % pred_per) - 0.5 * pred_per) < 1.5 * dur_d:
                    continue
                cm = np.abs(c_dt) <= 0.5 * dur_d
                if int(cm.sum()) >= 3:
                    cd = float(np.median(yi[~cm]) - np.median(yi[cm]))
                    ctrl_snrs.append(cd / max(per_tr_err / math.sqrt(max(1, n_transits)), 1e-6))
            rank = int(sum(1 for s in ctrl_snrs if s >= snr) + 1)
            depth_ratio = (depth * 1e6) / max(pred_depth_ppm, 1.0)
            hit = dict(
                kind="periodic", period_days=pred_per, t0_bjd=pred_t0,
                duration_hours=pred_dur_h, depth_ppm=max(0.0, depth * 1e6),
                red_snr=max(0.0, snr), n_transits=n_transits,
            )
            inv_hit = _search_one_curve(ti, np.minimum(2.0 - yi, 1.0 + 3.5 * white_sig), ei, white_sig, red_sig)
            inv_snr = float(inv_hit["red_snr"]) if inv_hit else 0.0
            vet = _vet_candidate(
                ti, yi, ei, yw, expi, ext["good_idx"][ok], cleaned, stars[t_idx],
                float(star_xy[t_idx, 0]), float(star_xy[t_idx, 1]),
                hit, inv_snr, white_sig, red_sig, bad_times,
            )
            supported = bool(snr >= 5.0 and rank <= 2 and 0.45 <= depth_ratio <= 1.9 and vet["quality"])
            fup_meta = dict(
                mode="ephemeris",
                supported=supported,
                measured_depth_ppm=round(depth * 1e6, 1),
                depth_ratio=round(depth_ratio, 3),
                red_snr=round(snr, 2),
                phase_rank=rank,
                n_controls=len(ctrl_snrs),
                n_transits=n_transits,
            )
            if supported:
                star = stars[t_idx]
                entry = dict(
                    id="tess-001",
                    tic_id=target_tic,
                    ra_deg=round(float(star["ra"]), 6),
                    dec_deg=round(float(star["dec"]), 6),
                    tmag=round(float(star["tmag"]), 3),
                    r_star_rsun=round(float(star.get("r_star") or 1.0), 3),
                    teff_k=int(round(float(star.get("teff") or 5700))),
                    contam=round(float(star.get("contam") or 0.0), 4),
                    kind="periodic",
                    period_days=round(pred_per, 6),
                    t0_bjd=round(pred_t0, 6),
                    duration_hours=round(pred_dur_h, 3),
                    depth_ppm=round(depth * 1e6, 1),
                    red_snr=round(snr, 2),
                    n_transits=n_transits,
                    n_comp=int(d["n_comp"]),
                    red_noise_ppm=float(d["red_ppm"]),
                    **vet,
                )
                cand_list.append(entry)
                _save_candidate_evidence(output, entry, ti, yi)
        else:
            fup_meta = dict(
                mode="ephemeris", supported=False, measured_depth_ppm=0.0,
                depth_ratio=0.0, red_snr=0.0, phase_rank=999, n_controls=0, n_transits=0,
            )
    else:
        # Single-transit follow-up: search follow-up sector for another matching transit dip
        hit = _single_transit_search(ti, yi, white_sig, red_sig)
        inv_hit = _single_transit_search(ti, np.minimum(2.0 - yi, 1.0 + 3.5 * white_sig), white_sig, red_sig)
        inv_snr = float(inv_hit["red_snr"]) if inv_hit else 0.0
        if hit and hit["red_snr"] >= 6.5:
            depth_ratio = hit["depth_ppm"] / max(pred_depth_ppm, 1.0)
            dur_ratio = hit["duration_hours"] / max(pred_dur_h, 0.5)
            vet = _vet_candidate(
                ti, yi, ei, yw, expi, ext["good_idx"][ok], cleaned, stars[t_idx],
                float(star_xy[t_idx, 0]), float(star_xy[t_idx, 1]),
                hit, inv_snr, white_sig, red_sig, bad_times,
            )
            supported = bool(0.45 <= depth_ratio <= 1.9 and 0.45 <= dur_ratio <= 2.2 and vet["quality"])
            fup_meta = dict(
                mode="single_search",
                supported=supported,
                measured_depth_ppm=round(hit["depth_ppm"], 1),
                depth_ratio=round(depth_ratio, 3),
                red_snr=round(hit["red_snr"], 2),
                phase_rank=1 if supported else 999,
                n_controls=1,
                n_transits=1,
            )
            if supported:
                star = stars[t_idx]
                entry = dict(
                    id="tess-001",
                    tic_id=target_tic,
                    ra_deg=round(float(star["ra"]), 6),
                    dec_deg=round(float(star["dec"]), 6),
                    tmag=round(float(star["tmag"]), 3),
                    r_star_rsun=round(float(star.get("r_star") or 1.0), 3),
                    teff_k=int(round(float(star.get("teff") or 5700))),
                    contam=round(float(star.get("contam") or 0.0), 4),
                    kind="single",
                    period_days=0.0,
                    t0_bjd=round(hit["t0_bjd"], 6),
                    duration_hours=round(hit["duration_hours"], 3),
                    depth_ppm=round(hit["depth_ppm"], 1),
                    red_snr=round(hit["red_snr"], 2),
                    n_transits=1,
                    n_comp=int(d["n_comp"]),
                    red_noise_ppm=float(d["red_ppm"]),
                    **vet,
                )
                cand_list.append(entry)
                _save_candidate_evidence(output, entry, ti, yi)
        else:
            fup_meta = dict(
                mode="single_search", supported=False, measured_depth_ppm=0.0,
                depth_ratio=0.0, red_snr=0.0, phase_rank=999, n_controls=1, n_transits=0,
            )

    return dict(
        id=batch["id"],
        engine=FOLLOWUP_VERSION,
        sector=int(batch["sector"]),
        camera=int(batch["camera"]),
        ccd=int(batch["ccd"]),
        tile_sha256=cube["tile_sha256"],
        n_cadences_total=int(n_cad),
        n_cadences_good=int(len(t_good)),
        span_days=round(float(t_good[-1] - t_good[0]), 4),
        stars_catalog=len(stars),
        stars_measured=sum(1 for item in diag_tight if item["ok"]),
        median_red_ppm=float(d["red_ppm"]),
        jitter_rms_px=jitter_rms_px,
        inverted_hits=0,
        followup=fup_meta,
        candidates=cand_list,
        seconds=round(time.monotonic() - started, 3),
    )
