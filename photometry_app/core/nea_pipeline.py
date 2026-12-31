"""Stateless blind NEA synthetic tracking and fixed-prediction follow-up pipeline.

Extracted from CAst's NEA Discovery v3 verification workflow so Research Network
workers can execute DECam (W84) and ZTF (I41) NEA campaigns cleanly inside any
isolated scratch directory with full checkpointing, storage guards and local
evidence archival.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import warnings

from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    minimum_filter,
    uniform_filter,
)
from scipy.optimize import minimize
from scipy.special import ndtr

from photometry_app.core import nea_tracking_v3 as engine
from photometry_app.core.discovery_screening import query_field

iers.conf.auto_download = False

PIPELINE_VERSION = "cast-nea-track-v1"
FOLLOWUP_VERSION = "cast-nea-followup-v1"


def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timezone required")
    return dt.astimezone(UTC)


def _mad(values) -> tuple[float, float]:
    med = np.nanmedian(values)
    return float(med), float(1.482602 * np.nanmedian(np.abs(values - med)))


def _sky_distance_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    return math.hypot(((ra1 - ra2 + 180.0) % 360.0 - 180.0) * math.cos(math.radians(dec1)), dec1 - dec2) * 3600.0


def _read_decam(path: Path, frame: dict) -> dict:
    with fits.open(path, memmap=False) as hd:
        hd.verify("exception")
        if len(hd) != 2 or hd[1].name != frame["chip"]:
            raise ValueError("Expected primary and requested DECam detector extension")
        p = hd[0].header
        h = hd[1].header
        if (
            str(p.get("TIMESYS", "")).strip() != "UTC"
            or int(p["EXPNUM"]) != int(frame["expnum"])
            or str(p["FILTER"]).split()[0] != frame["band"]
        ):
            raise ValueError("Unexpected DECam exposure metadata")
        exp = float(p["EXPTIME"])
        start = datetime.fromisoformat(str(p["DATE-OBS"]).removesuffix("Z")).replace(tzinfo=UTC)
        mid = start + timedelta(seconds=exp / 2.0)
        mid_jd = 2440587.5 + mid.timestamp() / 86400.0
        expected_mid = float(frame["obsjd"]) + float(frame["exptime"]) / 172800.0
        if abs((mid_jd - expected_mid) * 86400.0) > 1.0 or abs(exp - float(frame["exptime"])) > 0.2:
            raise ValueError("DECam exposure midpoint or duration mismatch")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FITSFixedWarning)
            wcs = WCS(h).celestial
        scale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
        data = hd[1].data.astype(np.float32, copy=True)
        if data.ndim != 2 or not 0.245 < scale < 0.28 or float(np.isfinite(data).mean()) < 0.98:
            raise ValueError("Invalid DECam detector pixels or scale")
        ny, nx = data.shape
        samples = np.array([[nx / 2, ny / 2], [20, 20], [nx - 21, ny - 21], [20, ny - 21], [nx - 21, 20]])
        angles = wcs.all_pix2world(samples, 0)
        diff = wcs.all_world2pix(angles, 0) - samples
        if not np.isfinite(diff).all() or float(np.abs(diff).max()) > 0.02:
            raise ValueError("DECam WCS round-trip failed")
        fwhm = float(h.get("FWHM", frame.get("seeing", 0.0)) or 0.0)
        if not np.isfinite(fwhm) or not 1.0 < fwhm < 16.0:
            raise ValueError("DECam FWHM unavailable or invalid")
        zp = float(p.get("MAGZERO", 0.0) or 0.0)
        if int(p.get("PHOTFLAG", 0) or 0) != 0 or not 12.0 < zp < 40.0:
            zp = 0.0
        return dict(
            data=data, wcs=wcs, utc=mid.isoformat(), midjd=mid_jd,
            scale=scale, zp=zp, fwhm=fwhm, exp=exp,
        )


def _read_ztf(path: Path, frame: dict) -> dict:
    data, hdr = fits.getdata(path, header=True, memmap=False)
    if abs(float(hdr["OBSJD"]) - float(frame["obsjd"])) > 1e-5 or abs(float(hdr["EXPTIME"]) - float(frame["exptime"])) > 0.2:
        raise ValueError("ZTF exposure metadata mismatch")
    exp = float(hdr["EXPTIME"])
    if "SHUTOPEN" in hdr and "SHUTCLSD" in hdr:
        t0, t1 = (Time(hdr[k], format="isot", scale="utc") for k in ("SHUTOPEN", "SHUTCLSD"))
        if abs((t1 - t0).sec - exp) > 2.0:
            raise ValueError("ZTF shutter duration mismatch")
        mid = (t0 + (t1 - t0) * 0.5).to_datetime(timezone=UTC)
        mid_jd = 2440587.5 + mid.timestamp() / 86400.0
    else:
        mid_jd = float(hdr["OBSJD"]) + exp / 172800.0
        mid = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=mid_jd - 2440587.5)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FITSFixedWarning)
        wcs = WCS(hdr).celestial
    scale = float(hdr.get("PIXSCALE", np.mean(proj_plane_pixel_scales(wcs)) * 3600.0))
    seeing = float(frame.get("seeing", hdr.get("SEEING", 2.0)))
    fwhm = max(1.2, min(16.0, seeing / scale))
    return dict(
        data=np.asarray(data, dtype=np.float32), wcs=wcs, utc=mid.isoformat(),
        midjd=mid_jd, scale=scale, zp=float(hdr.get("MAGZP", 25.0)), fwhm=fwhm, exp=exp,
    )


def read_frame(path: Path, frame: dict, observer: str) -> dict:
    if observer == "W84":
        return _read_decam(path, frame)
    if observer == "I41":
        return _read_ztf(path, frame)
    raise ValueError(f"Unsupported observer {observer}")


def _stars(image: np.ndarray, threshold: float = 25.0, upper: float = 400.0) -> np.ndarray:
    smooth = gaussian_filter(np.nan_to_num(image), 1.3)
    med, noise = _mad(smooth[::5, ::5])
    mask = (smooth > med + threshold * noise) & (smooth < med + upper * noise) & (maximum_filter(smooth, 11) == smooth)
    if upper > 400:
        mask &= image < 35000
    y, x = np.nonzero(mask)
    keep = (x > 24) & (y > 24) & (x < image.shape[1] - 24) & (y < image.shape[0] - 24)
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(smooth[y[idx], x[idx]])[::-1][:900]]
    return np.stack([x[idx], y[idx]], axis=-1) if len(idx) else np.empty((0, 2), dtype=float)


def _centroids(image: np.ndarray, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(guess):
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float)
    g = np.rint(guess).astype(int)
    y, x = np.mgrid[-7:8, -7:8]
    patch = image[np.clip(g[:, 1, None, None] + y, 0, image.shape[0] - 1),
                  np.clip(g[:, 0, None, None] + x, 0, image.shape[1] - 1)]
    sub = patch - np.median(patch[:, x * x + y * y >= 42], axis=1)[:, None, None]
    sub[:, x * x + y * y > 36] = 0.0
    total = sub.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = g + np.stack([(sub * x).sum((1, 2)), (sub * y).sum((1, 2))], axis=1) / total[:, None]
    return xy, total


def _align(image: np.ndarray, wcs: WCS, ref: WCS, shape: tuple[int, int], refstars) -> tuple[np.ndarray, dict]:
    xy0, v0 = refstars
    x, y = xy0.T
    approx = np.stack(wcs.world_to_pixel_values(*ref.pixel_to_world_values(x, y)), axis=-1)
    xy, v = _centroids(image, approx)
    ok = (
        (v > 0) & (v0 > 0)
        & (np.linalg.norm(xy - approx, axis=1) < 1.7)
        & (approx[:, 0] > 15) & (approx[:, 1] > 15)
        & (approx[:, 0] < image.shape[1] - 15) & (approx[:, 1] < image.shape[0] - 15)
    )
    if int(ok.sum()) < 10:
        raise ValueError("Few registration stars")
    delta = xy - approx
    train = ok & (np.arange(len(delta)) % 2 == 0)
    if int(train.sum()) < 4 or int((ok & ~train).sum()) < 4:
        raise ValueError("Registration hold-out check unavailable")
    off = np.median(delta[train], axis=0)
    dist = np.linalg.norm(delta[ok & ~train] - off, axis=1)
    if float(np.median(dist)) > 1.0:
        raise ValueError("Poor relative registration")
    scale = float(np.median(v0[ok] / v[ok]))
    if not 0.1 < scale < 10.0:
        raise ValueError("Photometric scaling failed")
    h, w = shape
    step = 32
    gy, gx = np.mgrid[0:h + step:step, 0:w + step:step]
    xx, yy = wcs.world_to_pixel_values(*ref.pixel_to_world_values(gx, gy))
    dx, dy = xx - gx + off[0], yy - gy + off[1]
    ty, tx = np.mgrid[16:h:step, 16:w:step]
    cx, cy = wcs.world_to_pixel_values(*ref.pixel_to_world_values(tx, ty))
    err = np.hypot(
        map_coordinates(dx, (ty / step, tx / step), order=1) + tx - cx - off[0],
        map_coordinates(dy, (ty / step, tx / step), order=1) + ty - cy - off[1],
    )
    if not np.isfinite(err).all() or float(err.max()) > 0.05:
        raise ValueError(f"WCS interpolation outside tolerance ({float(np.nanmax(err)):.4f})")
    out = np.empty(shape, dtype=np.float32)
    for j in range(0, h, 192):
        py, px = np.mgrid[j:min(j + 192, h), :w].astype(np.float32)
        ids = (py / step, px / step)
        px += map_coordinates(dx, ids, order=1)
        py += map_coordinates(dy, ids, order=1)
        out[j:j + len(py)] = map_coordinates(image, (py, px), order=1, cval=np.nan) * scale
    return out, dict(
        wcs_interpolation_max=float(err.max()),
        offset=[float(off[0]), float(off[1])],
        n_stars=int(ok.sum()),
        holdout_n=int(len(dist)),
        holdout_median_px=float(np.median(dist)),
        holdout_p90_px=float(np.percentile(dist, 90)),
        phot_scale=scale,
    )


def prepare_cube(batch: dict, paths: list[Path], *, workers: int = 3, checkpoint=None):
    """Read, star-align, background-clean, and validate a single-sequence cube."""
    start = time.perf_counter()

    def load_one(i: int):
        f = read_frame(paths[i], batch["frames"][i], batch["observer"])
        arr = f.pop("data")
        wcs = f.pop("wcs")
        bg, noise = _mad(arr[::6, ::6])
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("Invalid background variance")
        arr -= bg
        f.update(sky=bg, noise=noise)
        return arr, wcs, f

    arr0, ref, row0 = load_one(0)
    shape = arr0.shape
    xy, flux = _centroids(arr0, _stars(arr0))
    good = (flux > 0) & np.isfinite(xy).all(axis=1)
    if int(good.sum()) < 15:
        xy, flux = _centroids(arr0, _stars(arr0, threshold=12.0, upper=800.0))
        good = (flux > 0) & np.isfinite(xy).all(axis=1)
    if int(good.sum()) < 12:
        raise ValueError("Insufficient reference stars")
    fixed = (xy[good], flux[good])
    row0["registration"] = dict(phot_scale=1.0, n_stars=int(good.sum()), holdout_median_px=0.0, wcs_interpolation_max=0.0)
    cube = np.empty((len(paths), *shape), dtype=np.float32)
    cube[0] = arr0
    refs = [None] + [ref.deepcopy() for _ in paths[1:]]

    def align_one(i: int):
        raw, wcs, info = load_one(i)
        aligned, reg = _align(raw, wcs, refs[i], shape, fixed)
        cube[i] = aligned
        info["registration"] = reg
        return info

    max_workers = max(1, min(int(workers), len(paths) - 1, 3))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = [row0] + list(pool.map(align_one, range(1, len(paths))))

    dt = np.array([(_parse_utc(r["utc"]) - _parse_utc(row0["utc"])).total_seconds() for r in rows], dtype=float)
    if np.any(np.diff(dt) <= 0):
        raise ValueError("Time sequence is not strictly increasing")
    if float(np.ptp([r["scale"] for r in rows])) > 0.01:
        raise ValueError("Detector pixel scale mismatch")
    valid = np.all(np.isfinite(cube), axis=0)
    valid = minimum_filter(valid, 9)
    valid[:10] = valid[-10:] = valid[:, :10] = valid[:, -10:] = False
    common = float(valid.mean())
    if common < 0.13:
        raise ValueError("Insufficient common image area")
    for arr, info in zip(cube, rows):
        if checkpoint:
            checkpoint()
        arr[~valid] = 0.0
        smooth = uniform_filter(np.clip(arr, -4.0 * info["noise"], 4.0 * info["noise"]), size=81)
        arr -= smooth
    hold = np.arange(1, len(rows) - 1, 3)
    if len(hold) < 2:
        hold = np.array([1, len(rows) - 2])
    train = np.setdiff1d(np.arange(len(rows)), hold)
    meta = dict(
        fields=rows,
        scale=row0["scale"],
        shape=list(shape),
        span_s=float(dt[-1] - dt[0]),
        train=train.tolist(),
        hold=hold.tolist(),
        center=list(map(float, ref.pixel_to_world_values(shape[1] / 2.0, shape[0] / 2.0))),
        corners=np.asarray(
            ref.pixel_to_world_values([0, 0, shape[1] - 1, shape[1] - 1], [0, shape[0] - 1, shape[0] - 1, 0])
        ).T.tolist(),
        common=common,
        reference_stars=int(good.sum()),
        max_holdout_median_px=max(float(r["registration"]["holdout_median_px"]) for r in rows),
        max_wcs_interp_px=max(float(r["registration"]["wcs_interpolation_max"]) for r in rows),
        prepare_seconds=time.perf_counter() - start,
    )
    return cube, valid, meta, ref, dt


def build_difference(cube: np.ndarray, valid: np.ndarray, meta: dict, train_idx: list[int]):
    """Build static median template strictly from training frames only."""
    fwhm = np.array([f["fwhm"] for f in meta["fields"]], dtype=float)
    target = float(np.percentile(fwhm[train_idx], 80))
    data = cube.copy()
    for i in range(len(data)):
        sigma = math.sqrt(max(0.0, target ** 2 - fwhm[i] ** 2)) / 2.355
        if sigma > 0.45:
            gaussian_filter(data[i], sigma, output=data[i])
    template = np.empty(valid.shape, dtype=np.float32)
    for y in range(0, len(valid), 160):
        template[y:y + 160] = np.median(data[train_idx, y:y + 160], axis=0)
    bright = np.maximum(gaussian_filter(template, 1.1), 0.0)
    halo = maximum_filter(bright, size=max(3, 2 * int(0.7 * target) + 1))
    wider = maximum_filter(bright, size=max(5, 2 * int(2.5 * target) + 1))
    penalty = np.maximum.reduce([0.22 * bright, 0.11 * halo, 0.017 * wider])
    sigmas = []
    for a in data:
        a -= template
        m, s = _mad(a[::5, ::5][valid[::5, ::5]])
        if not 0.001 < s < 1e7:
            raise ValueError("Invalid difference noise")
        sigmas.append(s)
        a -= m
        a /= np.hypot(s, penalty)
        wide = int(2 * math.ceil(1.7 * target) + 1)
        a -= uniform_filter(np.clip(a, -5.0, 5.0), size=wide)
        np.clip(a, -12.0, 12.0, out=a)
        a[~valid] = np.nan
    return data, template, np.maximum(fwhm, target), sigmas


def _block(data: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return data
    z, h, w = data.shape
    return data[:, :h // factor * factor, :w // factor * factor].reshape(z, h // factor, factor, w // factor, factor).sum((2, 4)) / np.float32(factor)


def build_plans(meta: dict) -> list[dict]:
    """Generate multiscale NEA speed-band plans covering 10-3,600 arcsec/hour."""
    n = len(meta["fields"])
    scale = float(meta["scale"])
    wide = scale > 0.65
    spec = (
        [(1, 10, 220, 1600, 2.2), (2, 180, 730, 1100, 2.0), (3, 650, 1800, 720, 2.0), (5, 1600, 3600, 540, 1.9)]
        if wide
        else [(2, 10, 170, 1900, 2.75), (3, 145, 600, 1210, 2.4), (5, 525, 1600, 815, 2.1), (8, 1400, 3600, 645, 2.0)]
    )
    times = np.array([(_parse_utc(q["utc"]) - _parse_utc(meta["fields"][0]["utc"])).total_seconds() for q in meta["fields"]])
    plans = []
    diag = math.hypot(*meta["shape"])
    for b, lo, hi, dur, step in spec:
        starts = np.arange(n)
        lengths = np.searchsorted(times, times + dur, side="right") - starts
        i = int(np.argmax(lengths))
        ix = np.arange(i, i + int(lengths[i]))
        if len(ix) < 6:
            ix = np.arange(n)[np.argsort(np.abs(times - np.median(times)))[:min(n, 6)]]
            ix.sort()
        hold = ix[1:-1:3]
        if len(hold) < 2 and len(ix) >= 4:
            hold = ix[[1, -2]]
        train = np.setdiff1d(ix, hold)
        span = float(np.ptp(times[ix]))
        if span <= 0 or len(train) < 3 or len(hold) < 2:
            continue
        max_possible = math.floor(0.97 * diag * 3600.0 * scale / span)
        hi_use = min(hi, max_possible)
        if hi_use <= lo:
            continue
        plans.append(dict(
            bin=b, min_rate=lo, max_rate=hi_use, requested_grid_step=step,
            train=train.tolist(), hold=hold.tolist(), span=span,
        ))
    return plans


def _line_response(image, xy, tangent, normal, along, across, length, sigma):
    radius = np.ceil(np.abs(tangent) * (length * 0.5 + along[-1]) + across[-1] + 4.0 * sigma).astype(int)
    low = np.maximum(np.floor(xy).astype(int) - radius, 0)
    high = np.minimum(np.ceil(xy).astype(int) + radius + 1, image.shape[::-1])
    y, x = np.mgrid[low[1]:high[1], low[0]:high[0]]
    dx, dy = x.ravel() - xy[0], y.ravel() - xy[1]
    s = dx * tangent[0] + dy * tangent[1]
    h = dx * normal[0] + dy * normal[1]
    sub = (np.abs(h) < across[-1] + 4.0 * sigma) & (np.abs(s) < along[-1] + length / 2.0 + 4.0 * sigma)
    d = s[sub][None, :] - along[:, None]
    ends = ndtr((d + length / 2.0) / sigma) - ndtr((d - length / 2.0) / sigma)
    core = np.exp(-0.5 * ((h[sub][None, :] - across[:, None]) / sigma) ** 2)
    values = image[y, x].ravel()[sub]
    valid = np.isfinite(values)
    norm2 = (ends ** 2) @ (core ** 2).T
    ok = (ends * valid) @ core.T
    dots = (ends * np.where(valid, values, 0.0)) @ core.T
    mass = length * math.sqrt(2.0 * math.pi) * sigma
    return np.where(ok >= 0.8 * mass, dots / np.sqrt(np.maximum(norm2, 1e-8)), -30.0)


def _refine_long_trail(seed, data, times, exposure, *, fwhm=0.56):
    t = np.array(times, dtype=float)
    span = float(np.ptp(t))
    t = (t - t.min()) / span - 0.5
    v = np.array([seed["vx"], seed["vy"]], dtype=float)
    pos = np.array([seed["x"], seed["y"]], dtype=float)
    tangent = v / np.linalg.norm(v)
    normal = np.array([-tangent[1], tangent[0]])
    length = np.linalg.norm(v) * np.asarray(exposure, dtype=float)
    sigma = math.hypot(fwhm / 2.35482, 1.0 / math.sqrt(12.0))
    n = int(math.ceil(0.56 * float(np.median(length)) * 2.0))
    along = np.arange(-n, n + 1) * 0.5
    m = 12
    across = np.arange(-m, m + 1) * 0.125
    curves = np.array([
        _line_response(im, pos + tj * span * v, tangent, normal, along, across, ln, sigma)
        for im, tj, ln in zip(data, t, np.broadcast_to(length, t.shape))
    ])
    left, right = 0.5 - t[:, None], 0.5 + t[:, None]
    ids = np.arange(len(data))[:, None]

    def evaluate(a, b):
        i = n + (left * a[0] + right * a[1]) * 2.0
        j = m + (left * b[0] + right * b[1]) * 8.0
        return map_coordinates(curves, np.broadcast_arrays(ids, i, j), order=1, mode="nearest")

    a, b = np.zeros(2), np.zeros(2)
    for _ in range(2):
        for transverse, axis in ((True, across), (False, along)):
            grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1)
            scores = evaluate(a, grid) if transverse else evaluate(grid, b)
            obj = np.clip(scores, -6.0, 7.0).sum(axis=0) - 0.35 * ((grid / axis[-1]) ** 2).sum(axis=0)
            optimum = grid[:, int(np.argmax(obj))]
            if transverse:
                b = optimum
            else:
                a = optimum
    delta = a[:, None] * tangent + b[:, None] * normal
    x, y = pos + delta.mean(axis=0)
    vx, vy = v + (delta[1] - delta[0]) / span
    z = np.clip(evaluate(a, b)[:, 0], -6.0, 7.0)
    return dict(
        x=float(x), y=float(y), vx=float(vx), vy=float(vy),
        score=float(seed["score"]), fit=float(z.sum() / math.sqrt(len(z))),
        support=int(np.sum(z > 1)), minimum_half=float(min(z[::2].sum(), z[1::2].sum())),
    )


def _refine_long_trails(candidates, data, times_s, exposure_s, fwhm_px, plan):
    if plan["min_rate"] < 500 or not candidates:
        return candidates
    width = float(np.median(fwhm_px))
    duration = float(np.median(exposure_s))
    min_length = max(4.0, 3.0 * width)
    lengths = [math.hypot(c["vx"], c["vy"]) * duration for c in candidates]
    if max(lengths) < min_length:
        return candidates
    norm = np.empty(data.shape, dtype=np.float32)
    for im, dst in zip(data, norm):
        step = max(1, int(math.sqrt(im.size / 200_000)))
        sub = im[::step, ::step]
        sample = sub[np.isfinite(sub)]
        if len(sample) < 16:
            return candidates
        med, scale = _mad(sample)
        if not np.isfinite(scale) or scale <= 0:
            return candidates
        np.subtract(im, med, out=dst)
        dst /= scale
    support_floor = max(3, math.ceil(0.42 * len(times_s)))
    eligible = []
    out = {}
    for i, (raw, length) in enumerate(zip(candidates, lengths)):
        if length < min_length or raw["support"] < support_floor or raw["leave_brightest_out"] < 3.5:
            out[i] = raw
            continue
        adj = _refine_long_trail(raw, norm, times_s, exposure_s, fwhm=width)
        if adj["fit"] < 7.0 or adj["support"] < support_floor or adj["minimum_half"] < 2.5:
            eligible.append(dict(raw, i=i, fit=-1.0 / max(0.001, raw["score"]), fallback=True))
        else:
            eligible.append(dict(adj, i=i))
    kept = []
    span = float(np.ptp(times_s))
    for s in sorted(eligible, key=lambda x: -x["fit"]):
        v = np.array([s["vx"], s["vy"]])
        tangent = v / np.linalg.norm(v)
        normal = np.array([-tangent[1], tangent[0]])
        for prev in kept:
            diff = np.array([prev["x"] - s["x"], prev["y"] - s["y"]])
            dv = np.array([prev["vx"], prev["vy"]]) - v
            ends = diff + np.array([[-0.5], [0.5]]) * span * dv
            if (
                np.max(np.abs(ends @ normal)) <= max(1.5, 1.6 * width)
                and np.max(np.abs(ends @ tangent)) <= max(2.0, 0.65 * duration * np.linalg.norm(v))
            ):
                break
        else:
            kept.append(s)
    for winner in kept:
        i = winner["i"]
        out[i] = dict(candidates[i], **{k: winner[k] for k in ("x", "y", "vx", "vy")})
    return [out[i] for i in sorted(out)]


def _rowscores(x, y, vx, vy, ts, ex, smooth, ids):
    dist = math.hypot(vx, vy) * max(ex[i] for i in ids)
    j = max(1, int(math.ceil(dist / 1.6)))
    along = (np.arange(j) + 0.5) / j - 0.5
    out = []
    for i in ids:
        t = ts[i] + ex[i] * along[:, None]
        vals = map_coordinates(smooth[i], [np.atleast_1d(y) + vy * t, np.atleast_1d(x) + vx * t], order=1, cval=np.nan)
        out.append(np.mean(vals, axis=0))
    return np.array(out)


def _check_seed(seed, plan, t, ex, smooth, fw, ref, scale, idx_train, idx_hold, rng):
    b = plan["bin"]
    half = plan["span"] / 2.0
    x = (seed["x"] + 0.5) * b - 0.5
    y = (seed["y"] + 0.5) * b - 0.5
    vx = seed["vx"] * b
    vy = seed["vy"] * b
    length = math.hypot(vx, vy) * float(np.median(ex))
    radius = max(float(b), fw / 2.0)
    dx, dy = rng.uniform(-230.0, 230.0, (2, 768))
    keep = np.hypot(dx, dy) > max(22.0, fw * 4.0 + length / 2.0)
    dx, dy = dx[keep][:512], dy[keep][:512]
    ids = idx_train + idx_hold
    values = _rowscores(x + dx, y + dy, vx, vy, t, ex, smooth, ids)
    usable = np.isfinite(values).all(axis=0)
    if int(usable.sum()) < 64:
        return dict(passed=False, reason="edge controls")
    med = np.median(values[:, usable], axis=1)
    std = 1.482602 * np.median(np.abs(values[:, usable] - med[:, None]), axis=1)
    if (std <= 1e-5).any():
        return dict(passed=False, reason="flat comparison")
    n = len(idx_train)

    def adjust(v):
        return x + v[0] * radius, y + v[1] * radius, vx + v[2] * radius / half, vy + v[3] * radius / half

    def loss(v):
        flux = _rowscores(*adjust(v), t, ex, smooth, idx_train)[:, 0]
        if not np.isfinite(flux).all():
            return 1e4
        s = (flux - med[:n]) / std[:n]
        return float(-np.sum(np.arcsinh(s / 5.0) * 5.0) + 0.03 * np.dot(v, v))

    v0 = np.zeros(4)
    cost0 = loss(v0)
    opt = minimize(loss, v0, method="L-BFGS-B", bounds=[(-1.6, 1.6)] * 4, options={"eps": 0.025, "maxiter": 12, "maxls": 6})
    a, c, u, v = adjust(opt.x if opt.fun < cost0 else v0)
    vals = _rowscores(np.r_[0.0, dx] + a, np.r_[0.0, dy] + c, u, v, t, ex, smooth, ids)
    ok = np.isfinite(vals).all(axis=0)
    if not ok[0] or int(ok.sum()) < 65:
        return dict(passed=False, reason="masked")
    z = np.clip((vals[:, ok] - med[:, None]) / std[:, None], -40.0, 80.0)
    q = np.clip(z, -6.0, 7.0)
    train_score = q[:n].sum(axis=0) / math.sqrt(n)
    hold_vec = q[n:].sum(axis=0) / math.sqrt(len(idx_hold))
    held = float((hold_vec[0] - np.median(hold_vec[1:])) / max(1.0, _mad(hold_vec[1:])[1]))
    controls = int((hold_vec[1:] >= hold_vec[0]).sum())
    sn = q[:, 0]
    train_good = int((sn[:n] > 1.0).sum())
    held_good = int((sn[n:] > 0.8).sum())
    independent = held >= 3.5 and controls <= 1 and held_good >= max(2, math.ceil(len(idx_hold) * 0.5))
    supported = train_good >= max(3, math.ceil(0.5 * n)) and float(train_score[0]) >= 6.0 and min(float(sn[:n:2].sum()), float(sn[1:n:2].sum())) >= 2.5
    passed = bool(independent and supported)
    xp = a + u * t[ids]
    yp = c + v * t[ids]
    ras, decs = ref.pixel_to_world_values(xp, yp)
    ra, dec = map(float, ref.pixel_to_world_values(a, c))
    r1, d1 = map(float, ref.pixel_to_world_values(a + u, c + v))
    return dict(
        x=float(a), y=float(c), vx=float(u), vy=float(v),
        speed=float(math.hypot(u, v) * scale * 3600.0),
        ra=ra % 360.0, dec=dec,
        east=float(((r1 - ra + 180.0) % 360.0 - 180.0) * math.cos(math.radians(dec)) * 3600.0 ** 2),
        north=float((d1 - dec) * 3600.0 ** 2),
        train=float(train_score[0]), held=held,
        held_rank=controls + 1, comparisons=int(ok.sum() - 1),
        support=train_good, held_support=held_good, passed=passed,
        reason="review" if passed else ("independent support" if not independent else "training support"),
        path=[
            dict(i=int(idx), x=float(xx), y=float(yy), ra=float(rr) % 360.0, dec=float(dd), score=float(w), held=bool(j >= n))
            for j, (idx, xx, yy, rr, dd, w) in enumerate(zip(ids, xp, yp, ras, decs, z[:, 0]))
        ],
    )


def _examine_band(cube, valid, meta, ref, dt, plan, number, *, scramble=False, backend="cuda",
                  cap=240, threshold=6.95, checkpoint=None, gpu_pace=None):
    rng = np.random.default_rng(30677 + number)
    tr = plan["train"]
    ho = plan["hold"]
    ex = np.array([e["exp"] for e in meta["fields"]], dtype=float)
    t = dt.copy()
    if scramble:
        perm = np.array(tr)
        for _ in range(100):
            perm = rng.permutation(tr)
            if abs(float(np.corrcoef(dt[tr], dt[perm])[0, 1])) < 0.4 and int(np.sum(perm == tr)) <= 1:
                break
        t[tr] = dt[perm]
        t[ho] = dt[np.roll(ho, 1)]
    b = plan["bin"]
    unit = float(meta["scale"]) * b
    res, _, fw, _ = build_difference(cube, valid, meta, tr)
    data = _block(res[tr], b)
    grid = engine.trail_velocity_grid(
        t[tr], unit, plan["min_rate"], plan["max_rate"],
        step_px=plan["requested_grid_step"], exposure_s=ex[tr], radial_fraction=0.55,
    )
    fwhm = np.maximum(fw[tr] / b, 0.9)
    result = engine.search(
        data, t[tr], grid, fwhm=fwhm, exposure_s=ex[tr], backend=backend,
        threshold=threshold, max_candidates=cap, checkpoint=checkpoint, gpu_pace=gpu_pace,
    )
    candidates = result.pop("candidates")
    result.update(
        grid=plan, scramble=scramble, grid_hash=hashlib.sha256(grid.tobytes()).hexdigest(),
        n_raw=len(candidates), n_validated=0, candidates=[], capped=len(candidates) >= cap,
    )
    if plan["min_rate"] >= 500 and float(meta["scale"]) < 5.0 and candidates:
        candidates = _refine_long_trails(candidates, data, t[tr], ex[tr], fw[tr] / b, plan)
    if not candidates:
        return result, res
    t_rel = t - result["t_ref"]
    smooth = {}
    for idx in tr + ho:
        arr = res[idx]
        sig = max(0.7, float(fw[idx]) / 2.355)
        sm = gaussian_filter(np.nan_to_num(arr), sig)
        sm[~np.isfinite(arr)] = np.nan
        smooth[idx] = sm
    for j, seed in enumerate(candidates):
        if checkpoint and j % 32 == 0:
            checkpoint()
        row = dict(index=j, initial={k: seed[k] for k in ("x", "y", "vx", "vy", "score", "support", "leave_brightest_out")})
        if seed["support"] < max(3, math.ceil(0.42 * len(tr))) or seed["leave_brightest_out"] < 3.5:
            row.update(passed=False, reason="single frame or sparse")
        else:
            row.update(_check_seed(seed, plan, t_rel, ex, smooth, float(np.median(fw[tr])), ref, float(meta["scale"]), tr, ho, rng))
        result["candidates"].append(row)
        result["n_validated"] += int(bool(row["passed"]))
    return result, res


def _assemble(reports: list[dict]) -> list[dict]:
    detections = []
    for j, rep in enumerate(reports):
        for cand in rep["candidates"]:
            if cand.get("passed"):
                detections.append(dict(cand, band_index=j, tref=float(rep["t_ref"]), dt=float(rep["grid"]["span"])))
    unique = []
    for row in sorted(detections, key=lambda c: -(c["train"] + c["held"])):
        def distance(other):
            t0 = max(row["tref"] - 0.5 * row["dt"], other["tref"] - 0.5 * other["dt"])
            t1 = min(row["tref"] + 0.5 * row["dt"], other["tref"] + 0.5 * other["dt"])
            if t0 >= t1:
                return 1e9
            return max(
                math.hypot(*(row[p] + row["v" + p] * (ts - row["tref"]) - other[p] - other["v" + p] * (ts - other["tref"]) for p in ("x", "y")))
                for ts in (t0, t1)
            )
        if all(distance(prev) > max(5.0, min(20.0, 0.03 * row["speed"])) for prev in unique):
            unique.append(row)
    return unique


def _extract_stamps(row: dict, residual: np.ndarray, science: np.ndarray | None, meta: dict):
    pts = sorted(row["path"], key=lambda p: p["i"])
    native = int(np.clip(16 + math.hypot(row["vx"], row["vy"]) * meta["fields"][0]["exp"] * 0.55, 19, 100))
    size = native * 2 + 1
    stamps, calibrated, deltas = [], [], []
    for p in pts:
        x, y = int(round(p["x"])), int(round(p["y"]))
        stamp = np.full((size, size), np.nan, dtype=np.float32)
        x1, x2 = max(0, x - native), min(residual.shape[2], x + native + 1)
        y1, y2 = max(0, y - native), min(residual.shape[1], y + native + 1)
        sy, sx = y1 - y + native, x1 - x + native
        stamp[sy:sy + y2 - y1, sx:sx + x2 - x1] = residual[p["i"], y1:y2, x1:x2]
        if science is not None:
            cut = np.full_like(stamp, np.nan)
            cut[sy:sy + y2 - y1, sx:sx + x2 - x1] = science[p["i"], y1:y2, x1:x2]
            calibrated.append(cut)
        stamps.append(stamp)
        deltas.append([p["x"] - x, p["y"] - y])
    return np.array(stamps, dtype=np.float32), (np.array(calibrated, dtype=np.float32) if calibrated else None), np.array(deltas, dtype=float), [p["i"] for p in pts]


def profile_track(stamps: np.ndarray, offsets: np.ndarray, ids: list[int], meta: dict, row: dict) -> dict:
    """Transverse & rim morphology check from NEA Discovery v3."""
    p = sorted(row["path"], key=lambda q: q["i"])
    fw = float(np.median([meta["fields"][j]["fwhm"] for j in ids]))
    speed = math.hypot(row["vx"], row["vy"])
    if speed < 1e-8:
        return dict(pass_quality=False, reason=["stationary"], rim_ratio=1.0)
    u, v = row["vx"] / speed, row["vy"] / speed
    coord = np.arange(-6, 7) * 0.25
    c = stamps.shape[1] // 2
    times, weights, contrast, edges = [], [], [], []
    for k, ii in enumerate(ids):
        rate = meta["fields"][ii]["exp"] * speed
        q = (np.linspace(-0.5, 0.5, int(math.ceil(rate)) + 2) * rate)[None, :]
        across = (coord * fw)[:, None]
        xx = c + offsets[k, 0] + q * u - across * v
        yy = c + offsets[k, 1] + q * v + across * u
        sm = gaussian_filter(np.nan_to_num(stamps[k]), max(0.7, fw / 2.355))
        scores = map_coordinates(sm, [yy, xx], order=1, cval=np.nan)
        phi = np.arange(16) * math.pi / 8.0
        xc, yc = c + offsets[k, 0], c + offsets[k, 1]
        along = np.sign(np.cos(phi)) * rate * 0.5 + 1.42 * fw * np.cos(phi)
        side = 1.42 * fw * np.sin(phi)
        rim = map_coordinates(sm, [yc + along * v + side * u, xc + along * u - side * v], order=1, cval=np.nan)
        baseline = float(np.nanmedian(rim))
        core = float(np.mean(scores[6]))
        rms = max(_mad(sm[::2, ::2])[1], 0.035)
        contrast.append((core - baseline) / rms)
        edges.append((float(np.nanpercentile(rim, 87)) - baseline) / max(core - baseline, rms))
        times.append(np.mean(scores, axis=1))
        weights.append(float(_mad(sm[::2, ::2])[1]))
    mat = np.array(times)
    if not np.isfinite(mat).all() or min(weights) <= 0:
        return dict(pass_quality=False, reason=["bad profile"], rim_ratio=1.0)
    mat /= np.array(weights)[:, None]
    bg = np.median(mat[:, [0, 1, 11, 12]], axis=1)
    rel = mat - bg[:, None]
    rel /= np.maximum(1.0, np.max(np.abs(rel), axis=1) / 6.0)[:, None]
    hold = np.array([bool(t["held"]) for t in p])
    centered = rel[:, 6]
    mean = rel.mean(0)
    sides = [float(mean[2]), float(mean[10])]
    parts = [float(seg.sum() / math.sqrt(len(seg))) for seg in np.array_split(centered, 3) if len(seg)]
    z = np.clip([s["score"] for s in p], -6.0, 6.0)
    z3 = [float(seg.sum() / math.sqrt(len(seg))) for seg in np.array_split(z, 3) if len(seg)]
    problems = []
    if abs(float(coord[int(np.argmax(mean))])) > 0.5 or float(mean[6]) < 0.65 * float(mean.max()):
        problems.append("off center")
    if float(np.mean(centered > 0)) < 0.74 or (hold.any() and float(centered[hold].mean()) <= 0):
        problems.append("inconsistent core")
    if (parts and min(parts) <= 0) or (z3 and min(z3) < 1.2):
        problems.append("time imbalance")
    if float(mean[6]) <= 0 or max(sides) > 0.8 * float(mean[6]):
        problems.append("broad or asymmetric")
    if speed * row["dt"] < 2.5 * fw:
        problems.append("short displacement")
    if row["held"] < 4.5 or row["train"] < 7.0:
        problems.append("marginal support")
    cv = np.clip(contrast, -5.0, 6.0)
    balance = [float(seg.sum() / math.sqrt(len(seg))) for seg in np.array_split(cv, 3) if len(seg)]
    rim_ratio = float(np.median(edges))
    if (balance and min(balance) < 1.65) or rim_ratio > 0.80:
        problems.append("weak contrast or extended")
    if hold.any() and float(cv[hold].sum() / math.sqrt(int(hold.sum()))) < 3.0:
        problems.append("low held contrast")
    if (~hold).any() and float(cv[~hold].sum() / math.sqrt(int((~hold).sum()))) < 5.0:
        problems.append("low train contrast")
    if float(np.median(centered)) < 0.65:
        problems.append("low transverse contrast")
    return dict(pass_quality=not problems, reason=problems, rim_ratio=rim_ratio)


def _save_stamp_bundle(output: Path, tag: str, row: dict, stamps: np.ndarray, calibrated: np.ndarray | None,
                       deltas: np.ndarray, ids: list[int], meta: dict) -> None:
    try:
        from PIL import Image, ImageDraw
        pts = sorted(row["path"], key=lambda p: p["i"])
        ncols = min(6, len(pts))
        image = Image.new("RGB", (ncols * 144, 55 + ((len(pts) + ncols - 1) // ncols) * 171), "#101d2e")
        pen = ImageDraw.Draw(image)
        pen.text((10, 8), f"{tag}   {row['speed']:.1f} \"/h   train {row['train']:.1f}   held {row['held']:.1f}", fill="white")
        for idx, (stamp, p) in enumerate(zip(stamps, pts)):
            y = 50 + (idx // ncols) * 171
            x = (idx % ncols) * 144
            w = np.nan_to_num(gaussian_filter(np.nan_to_num(stamp), 1.1))
            img = Image.fromarray(np.uint8(np.clip(82 + 50 * w, 0, 255))).resize((140, 140), Image.Resampling.BILINEAR)
            image.paste(img, (x, y))
            for a in (-1, 1):
                pen.line((x + 70, y + 70 + 21 * a, x + 70, y + 70 + 30 * a), fill="#ffcc5c", width=2)
            pen.text((x + 5, y + 145), meta["fields"][p["i"]]["utc"][11:19] + f"  {p['score']:+.1f}", fill="#56f5ea" if p["held"] else "white")
        image.save(output / f"{tag}.png")
    except Exception:
        pass
    payload = dict(residual=stamps, offset=deltas, indices=np.array(ids, dtype=np.int32))
    if calibrated is not None:
        payload["registered"] = calibrated
    np.savez_compressed(output / f"{tag}.npz", **payload)


def _skybot_cone(batch: dict, meta: dict, output: Path) -> dict:
    cache = output / "skybot_nea.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf8") as fh:
            data = json.load(fh)
        if data.get("queries") and all(q.get("ok") for q in data["queries"]):
            return data
    t0 = _parse_utc(meta["fields"][0]["utc"])
    mid = t0 + timedelta(seconds=meta["span_s"] / 2.0)
    ra_c, dec_c = meta["center"]
    corner_rad = max(_sky_distance_arcsec(ra_c, dec_c, r, d) for r, d in meta["corners"]) / 3600.0
    radius_deg = min(1.5, max(0.35, corner_rad + 0.12))
    data = query_field([mid], observatory_code=batch["observer"], center_ra_deg=ra_c, center_dec_deg=dec_c, radius_deg=radius_deg)
    tmp = cache.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8") as fh:
        json.dump(data, fh, allow_nan=False)
    tmp.replace(cache)
    return data


def screen_track_skybot(track: dict, skybot_rows: list[dict], epoch_offset_s: float) -> tuple[str, str]:
    """Speed- and uncertainty-scaled SkyBoT match at field midpoint."""
    dt_h = (epoch_offset_s - track["tref"]) / 3600.0
    ra = (track["ra"] + dt_h * track["east"] / (3600.0 * max(0.05, math.cos(math.radians(track["dec"]))))) % 360.0
    dec = track["dec"] + dt_h * track["north"] / 3600.0
    matches = []
    for obj in skybot_rows:
        dist = _sky_distance_arcsec(ra, dec, obj["ra_deg"], obj["dec_deg"])
        dx = obj.get("dra_cosdec_arcsec_per_hour")
        dy = obj.get("ddec_arcsec_per_hour")
        rv = None if dx is None or dy is None else math.hypot(track["east"] - dx, track["north"] - dy)
        err = obj.get("error_arcsec")
        rate_ok = rv is not None and rv < max(12.0, 0.17 * track["speed"])
        tight = rate_ok and dist < max(3.0, track["speed"] * 0.006) and (err is not None and err < 10.0)
        near = dist <= max(10.0, 0.025 * track["speed"]) or (err and dist <= 3.0 * err and (rate_ok or dist < 60.0))
        if tight:
            matches.append((0, dist, obj["name"]))
        elif near:
            matches.append((1, dist, obj["name"]))
    if not matches:
        return "unmatched", ""
    matches.sort()
    tier, _, name = matches[0]
    return ("known" if tier == 0 else "possible"), str(name)[:128]


def analyse_nea(
    batch: dict,
    paths: list[Path],
    output: Path,
    *,
    backend: str = "cuda",
    checkpoint=None,
    frame_workers=None,
    gpu_pace=None,
    gpu_arch: str = "",
    catalog_source=None,
) -> dict:
    """Run full blind NEA multiscale synthetic tracking + controls + vetting."""
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)

    def tick(stage: str | None = None, percent: int | None = None):
        if checkpoint is None:
            return
        if stage is not None and percent is not None:
            checkpoint(stage, percent)

    tick("Aligning images", 50)
    workers = frame_workers() if callable(frame_workers) else 3
    cube, valid, meta, ref, dt = prepare_cube(batch, paths, workers=workers)
    plans = build_plans(meta)
    if not plans:
        raise ValueError("No valid NEA velocity plans for sequence")

    results, nulls, band_residuals = [], [], {}
    total_passes = len(plans) * 2
    step_i = 0
    for i, plan in enumerate(plans):
        for fake, store in ((False, results), (True, nulls)):
            pct = 55 + int(32 * step_i / max(1, total_passes))
            label = (
                f"Running time-shuffled control {i + 1} of {len(plans)}"
                if fake
                else f"Scanning speed band {i + 1} of {len(plans)} ({plan['min_rate']}–{plan['max_rate']}″/h)"
            )
            tick(label, pct)
            rep, res = _examine_band(
                cube, valid, meta, ref, dt, plan, i,
                scramble=fake, backend=backend, gpu_pace=gpu_pace,
            )
            store.append(rep)
            if not fake:
                band_residuals[i] = res
            step_i += 1

    tick("Checking track shape and SkyBoT", 89)
    tracks = _assemble(results)
    null_tracks = _assemble(nulls)
    skybot = (catalog_source or _skybot_cone)(batch, meta, output)
    queries = skybot.get("queries", [])
    coverage = sum(1 for q in queries if q.get("ok"))
    sky_rows = queries[0].get("predictions", []) if coverage else []
    epoch_offset_s = meta["span_s"] / 2.0
    t0_jd = float(meta["fields"][0]["midjd"])

    null_quality_by_band = {i: 0 for i in range(len(plans))}
    null_quality_total = 0
    for idx, row in enumerate(null_tracks[:100]):
        stamps, _, deltas, ids = _extract_stamps(row, band_residuals[row["band_index"]], None, meta)
        q = profile_track(stamps, deltas, ids, meta, row)
        if q["pass_quality"]:
            null_quality_total += 1
            null_quality_by_band[row["band_index"]] += 1

    vetted_tracks = []
    for idx, row in enumerate(tracks[:256]):
        stamps, cal, deltas, ids = _extract_stamps(row, band_residuals[row["band_index"]], cube, meta)
        q = profile_track(stamps, deltas, ids, meta, row)
        if coverage:
            status, name = screen_track_skybot(row, sky_rows, epoch_offset_s)
        else:
            status, name = "unverified", ""
        if idx < 100 and (q["pass_quality"] or status != "known"):
            _save_stamp_bundle(output, f"nea_{idx + 1:03d}", row, stamps, cal, deltas, ids, meta)
        pts = sorted(row["path"], key=lambda p: p["i"])
        vetted_tracks.append(dict(
            band_index=int(row["band_index"]),
            status=status,
            name=name,
            quality=bool(q["pass_quality"]),
            quality_reasons=list(q["reason"])[:4],
            epoch_jd_utc=t0_jd + float(row["tref"]) / 86400.0,
            ra_deg=float(row["ra"]),
            dec_deg=float(row["dec"]),
            east_as_h=float(row["east"]),
            north_as_h=float(row["north"]),
            speed_as_h=float(row["speed"]),
            train_score=float(row["train"]),
            held_score=float(row["held"]),
            held_rank=int(row["held_rank"]),
            comparisons=int(row["comparisons"]),
            support=int(row["support"]),
            held_support=int(row["held_support"]),
            rim_ratio=float(q["rim_ratio"]),
            points=[
                [int(p["i"]), float(p["ra"]), float(p["dec"]), float(p["x"]), float(p["y"]), float(p["score"]), bool(p["held"])]
                for p in pts
            ],
        ))

    vetted_tracks.sort(key=lambda t: (not (t["quality"] and t["status"] == "unmatched"), not t["quality"], -(t["train_score"] + t["held_score"])))
    for i, t in enumerate(vetted_tracks, 1):
        t["id"] = f"nea-{i:03d}"

    pass_summaries = []
    for i, (r, n_rep) in enumerate(zip(results, nulls)):
        g = r["grid"]
        pass_summaries.append(dict(
            band_index=i,
            bin=int(g["bin"]),
            min_rate=int(g["min_rate"]),
            max_rate=int(g["max_rate"]),
            grid_hash=str(r["grid_hash"]),
            trials=int(r["trials"]),
            n_raw=int(r["n_raw"]),
            capped=bool(r["capped"]),
            n_validated=int(r["n_validated"]),
            n_null_raw=int(n_rep["n_raw"]),
            n_null_validated=int(n_rep["n_validated"]),
            n_null_quality=int(null_quality_by_band[i]),
            elapsed_s=round(float(r["elapsed_s"]), 3),
        ))

    return dict(
        id=batch["id"],
        engine=PIPELINE_VERSION,
        backend=str(results[0]["backend"]),
        gpu_arch=gpu_arch,
        coverage=int(coverage),
        raw_shuffled=len(null_tracks),
        quality_shuffled=int(null_quality_total),
        registration=dict(
            common_valid_frac=round(float(meta["common"]), 4),
            ref_stars=int(meta["reference_stars"]),
            max_holdout_median_px=round(float(meta["max_holdout_median_px"]), 4),
            max_wcs_interp_px=round(float(meta["max_wcs_interp_px"]), 5),
        ),
        passes=pass_summaries,
        tracks=vetted_tracks,
        seconds=round(time.monotonic() - started, 3),
    )


def _evaluate_fixed_path(scores: np.ndarray, ids: list[int], *, held: bool) -> dict:
    s = scores[ids]
    s = s[np.isfinite(s[:, 0])]
    if len(s) < (2 if held else 4):
        return dict(n=len(s), passed=False, score=0.0, rank=999, positive=0, paths=0, reason="few measurements")
    ok = np.isfinite(s).all(axis=0)
    if not ok[0] or int(ok.sum()) < 65:
        return dict(n=len(s), passed=False, score=0.0, rank=999, positive=0, paths=int(ok.sum()), reason="masked prediction")
    s = s[:, ok]
    med = np.median(s[:, 1:], axis=1)
    noise = 1.4826 * np.median(np.abs(s[:, 1:] - med[:, None]), axis=1)
    if not (noise > 0).all():
        return dict(n=len(s), passed=False, score=0.0, rank=999, positive=0, paths=int(s.shape[1]), reason="local scale failed")
    z = np.clip((s - med[:, None]) / noise[:, None], -5.0, 7.0)
    path = z.sum(axis=0)
    ref, scale = _mad(path[1:])
    if not scale > 0:
        return dict(n=len(s), passed=False, score=0.0, rank=999, positive=0, paths=int(s.shape[1]), reason="flat local distribution")
    score = float((path[0] - ref) / scale)
    pos = int((z[:, 0] > 0.5).sum())
    rank = int((path[1:] >= path[0]).sum() + 1)
    passed = score >= (3.4 if held else 4.2) and rank <= max(1, int(0.01 * len(path))) and pos >= math.ceil(0.6 * len(z))
    return dict(n=len(s), positive=pos, score=score, rank=rank, paths=int(s.shape[1]), passed=bool(passed))


def analyse_nea_followup(batch: dict, paths: list[Path], output: Path, *, checkpoint=None, frame_workers=None,
                         catalog_source=None) -> dict:
    """Fixed-prediction NEA follow-up check (CPU or GPU) against offset sky controls."""
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        checkpoint("Aligning follow-up images", 55)
    workers = frame_workers() if callable(frame_workers) else 3
    cube, valid, meta, ref, dt = prepare_cube(batch, paths, workers=workers)
    train_idx = meta["train"]
    hold_idx = meta["hold"]
    if checkpoint:
        checkpoint("Testing predicted NEA trajectory", 75)
    rr, _, widths, _ = build_difference(cube, valid, meta, train_idx)
    ny, nx = cube.shape[1:]
    dirs = np.array([(x, y) for y in range(-72, 73, 6) for x in range(-72, 73, 6) if 17 ** 2 < x * x + y * y < 73 ** 2])
    offsets = np.vstack([[0, 0], dirs])
    sky = np.array([[f["prediction"]["ra"], f["prediction"]["dec"]] for f in batch["frames"]], dtype=float)
    coords = np.array(ref.world_to_pixel_values(sky[:, 0], sky[:, 1])).T
    rate = np.gradient(coords, dt, axis=0)
    scores = np.full((len(paths), len(offsets)), np.nan, dtype=float)
    frame_snr = []
    for i, (x, y) in enumerate(coords):
        if not (8 < x < nx - 9 and 8 < y < ny - 9):
            frame_snr.append(0.0)
            continue
        xi, yi = int(round(x)), int(round(y))
        if not valid[yi, xi]:
            frame_snr.append(0.0)
            continue
        x1, x2 = max(0, xi - 90), min(nx, xi + 91)
        y1, y2 = max(0, yi - 90), min(ny, yi + 91)
        stamp = np.full((181, 181), np.nan, dtype=np.float32)
        stamp[y1 - yi + 90:y2 - yi + 90, x1 - xi + 90:x2 - xi + 90] = rr[i, y1:y2, x1:x2]
        sigma = max(0.7, float(widths[i]) / 2.355)
        smooth = gaussian_filter(np.nan_to_num(stamp), sigma)
        smooth[~np.isfinite(stamp)] = np.nan
        trail = rate[i] * meta["fields"][i]["exp"]
        h = max(1, math.ceil(float(np.linalg.norm(trail))))
        pts = offsets[None, :, :] + np.array([x - xi, y - yi]) + 90.0 + (((np.arange(h) + 0.5) / h) - 0.5)[:, None, None] * trail
        sampled = map_coordinates(smooth, pts[..., ::-1].transpose(2, 0, 1), order=1, cval=np.nan)
        scores[i] = sampled.mean(axis=0)
        valid_off = scores[i, 1:][np.isfinite(scores[i, 1:])]
        if len(valid_off) > 16 and np.isfinite(scores[i, 0]):
            m, s = _mad(valid_off)
            frame_snr.append(float((scores[i, 0] - m) / max(s, 1e-4)))
        else:
            frame_snr.append(0.0)

    train_eval = _evaluate_fixed_path(scores, train_idx, held=False)
    hold_eval = _evaluate_fixed_path(scores, hold_idx, held=True)
    supported = bool(train_eval["passed"] and hold_eval["passed"])
    skybot = (catalog_source or _skybot_cone)(batch, meta, output)
    coverage = sum(1 for q in skybot.get("queries", []) if q.get("ok"))
    t_mid_jd = float(meta["fields"][0]["midjd"]) + meta["span_s"] / 172800.0
    mid_idx = len(paths) // 2
    tracks = []
    if supported:
        ra0, dec0 = float(sky[mid_idx, 0]) % 360.0, float(sky[mid_idx, 1])
        east = float(((sky[-1, 0] - sky[0, 0] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(dec0)) * 3600.0 / max(meta["span_s"] / 3600.0, 1e-4))
        north = float((sky[-1, 1] - sky[0, 1]) * 3600.0 / max(meta["span_s"] / 3600.0, 1e-4))
        speed = math.hypot(east, north)
        status, name = (
            screen_track_skybot(
                dict(tref=meta["span_s"] / 2.0, ra=ra0, dec=dec0, east=east, north=north, speed=speed),
                skybot["queries"][0].get("predictions", []), meta["span_s"] / 2.0,
            )
            if coverage else ("unverified", "")
        )
        tracks.append(dict(
            id="nea-001", band_index=0, status=status, name=name, quality=True, quality_reasons=[],
            epoch_jd_utc=t_mid_jd, ra_deg=ra0, dec_deg=dec0, east_as_h=east, north_as_h=north, speed_as_h=speed,
            train_score=float(train_eval["score"]), held_score=float(hold_eval["score"]),
            held_rank=int(hold_eval["rank"]), comparisons=int(hold_eval["paths"] - 1),
            support=int(train_eval["positive"]), held_support=int(hold_eval["positive"]), rim_ratio=0.35,
            points=[
                [i, float(sky[i, 0]) % 360.0, float(sky[i, 1]), float(coords[i, 0]), float(coords[i, 1]),
                 float(frame_snr[i]), i in hold_idx]
                for i in range(len(paths))
            ],
        ))
    return dict(
        id=batch["id"],
        engine=FOLLOWUP_VERSION,
        backend="cpu",
        gpu_arch="",
        coverage=int(coverage),
        raw_shuffled=0,
        quality_shuffled=0,
        registration=dict(
            common_valid_frac=round(float(meta["common"]), 4),
            ref_stars=int(meta["reference_stars"]),
            max_holdout_median_px=round(float(meta["max_holdout_median_px"]), 4),
            max_wcs_interp_px=round(float(meta["max_wcs_interp_px"]), 5),
        ),
        passes=[dict(
            band_index=0, bin=1, min_rate=0, max_rate=3600,
            grid_hash=hashlib.sha256(b"nea-followup-fixed-v1").hexdigest(),
            trials=int(len(offsets)), n_raw=1, capped=False, n_validated=int(supported),
            n_null_raw=0, n_null_validated=0, n_null_quality=0, elapsed_s=round(time.monotonic() - started, 3),
        )],
        followup=dict(
            train_score=float(train_eval["score"]),
            held_score=float(hold_eval["score"]),
            held_rank=int(hold_eval["rank"]),
            train_positive=int(train_eval["positive"]),
            held_positive=int(hold_eval["positive"]),
            supported=supported,
        ),
        tracks=tracks,
        seconds=round(time.monotonic() - started, 3),
    )
