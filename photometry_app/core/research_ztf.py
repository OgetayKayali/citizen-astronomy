"""ZTF survey processing for a single assigned field."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import gzip
import hashlib
import json
import time
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from photometry_app.core import discovery, discovery_v2
from photometry_app.core.discovery_screening import query_field, screen_from_report


def log(*msg):
    print(datetime.now(UTC).isoformat(timespec="seconds"), *msg, flush=True)


def epochs(batch):
    return [Time(f["obsjd"], format="jd", scale="utc").to_datetime(timezone=UTC)
            + timedelta(seconds=f["exptime"]/2) for f in batch["frames"]]


def catalog(batch, output):
    cache = output / "skybot.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf8") as stream:
            data = json.load(stream)
        if all(q["ok"] for q in data["queries"]):
            return data
    data = query_field(epochs(batch), observatory_code=batch["observer"],
                       center_ra_deg=batch["ra"], center_dec_deg=batch["dec"], radius_deg=.70)
    log("SkyBoT coverage", [len(q["predictions"]) for q in data["queries"]])
    temp = cache.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False)
    temp.replace(cache)
    return data


def regrid(data, wcs, ref, shape):
    """Interpolate WCS displacements, verifying off-grid accuracy before use."""
    step = 32
    h, w = shape
    y, x = np.mgrid[0:h+step:step, 0:w+step:step]
    xx, yy = wcs.world_to_pixel_values(*ref.pixel_to_world_values(x, y))
    dx, dy = xx-x, yy-y
    ty, tx = np.mgrid[16:h:step, 16:w:step]
    cx, cy = wcs.world_to_pixel_values(*ref.pixel_to_world_values(tx, ty))
    test = (ty/step, tx/step)
    err = np.hypot(map_coordinates(dx, test, order=1)+tx-cx, map_coordinates(dy, test, order=1)+ty-cy)
    if not np.isfinite(err).all() or err.max() > .03:
        raise ValueError("Inaccurate WCS interpolation")
    aligned = np.empty(shape, dtype=np.float32)
    for j in range(0, h, 256):
        y, x = np.mgrid[j:min(j+256,h), :w].astype(np.float32)
        idx = (y/step, x/step)
        x += map_coordinates(dx, idx, order=1)
        y += map_coordinates(dy, idx, order=1)
        aligned[j:j+256] = map_coordinates(data, (y, x), order=1, cval=np.nan)
    return aligned, float(err.max())


def prepare(batch, paths, *, workers=3):
    ref_header = fits.getheader(paths[0])
    shape = (ref_header["NAXIS2"], ref_header["NAXIS1"])
    ref = WCS(ref_header).celestial

    def read(i):
        data, hdr = fits.getdata(paths[i], header=True)
        f = batch["frames"][i]
        if abs(hdr["OBSJD"] - f["obsjd"]) > 1e-6 or hdr["EXPTIME"] != f["exptime"]:
            raise ValueError("Image time disagrees with metadata")
        data = data.astype(np.float32)
        data -= np.nanmedian(data[::5, ::5])
        data *= 10**(.4 * (ref_header["MAGZP"] - hdr["MAGZP"]))
        if not i:
            return data, 0.
        return regrid(data, WCS(hdr).celestial, WCS(ref_header).celestial, shape)

    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        frames, errors = zip(*pool.map(read, range(len(paths))))
    mask = np.zeros(shape, dtype=bool)
    for frame in frames:
        mask |= ~np.isfinite(frame)
    for frame in frames:
        frame[mask] = 0.
    background = np.empty(shape, np.float32)
    for j in range(0, shape[0], 128):
        background[j:j+128] = np.median([d[j:j+128] for d in frames], axis=0)
    for d in frames:
        d -= background
    return frames, background, ref, {"mask_sha256": hashlib.sha256(np.packbits(mask)).hexdigest(),
                                      "max_wcs_interpolation_error_px": max(errors),
                                      "common_valid_fraction": float(1-mask.mean()),
                                      "pixel_scale": float(ref_header["PIXSCALE"])}


def extract(frames, background, paths, times, mode, fwhm, threshold, limit, *, workers=3):
    def find(i):
        return discovery._detect_residual_sources(
            frames[i], source_path=paths[i], frame_index=i, observation_time=times[i],
            next_detection_id=1, excluded_positions=(), detection_sigma=threshold,
            detection_fwhm=fwhm, edge_margin_px=16, detector_mode=mode,
            max_residuals_per_frame=limit, template=background)
    with ThreadPoolExecutor(max_workers=min(workers, len(frames))) as pool:
        return list(pool.map(find, range(len(paths))))


def serialize(candidates, ref, prefix):
    tracks = {}
    for n, c in enumerate(candidates):
        observations = []
        for d in c.frame_detections:
            ra, dec = ref.pixel_to_world_values(d.x, d.y)
            observations.append(dict(i=int(d.frame_index), utc=d.observation_time.isoformat(),
                                     x=d.x, y=d.y, ra=float(ra), dec=float(dec), snr=d.local_snr))
        tracks[f"{prefix}-{n+1:03}"] = dict(speed=c.motion_arcsec_per_hour, rms=c.fit_rms_px,
                                           observations=observations)
    return tracks


def decisions(tracks, report):
    inputs = {key: [(datetime.fromisoformat(o["utc"]), o["ra"], o["dec"]) for o in v["observations"]]
              for key, v in tracks.items()}
    return screen_from_report(inputs, report, match_arcsec=3.)["tracks"]


def reference_objects(report, ref, shape):
    """Denominator independent of detections. Use only central, in-field predictions."""
    n = len(report["queries"])
    if not all(q["ok"] for q in report["queries"]):
        return {}
    by_name = {}
    for query in report["queries"]:
        p = query["predictions"]
        x, y = ref.world_to_pixel_values([v["ra_deg"] for v in p], [v["dec_deg"] for v in p])
        for obj, a, b in zip(p, x, y):
            if 60 <= a < shape[1]-60 and 60 <= b < shape[0]-60:
                by_name.setdefault(obj["name"], []).append(obj["magnitude"])
    return {name: float(np.median(mags)) for name, mags in by_name.items()
            if len(mags) == n and None not in mags}


def render(tracks, frames, output):
    """Small derived residual montages for follow-up, never full science images."""
    from PIL import Image
    count = 0
    for key, t in tracks.items():
        if t["screen"]["status"] == "known" or not key.startswith("deep"):
            continue
        stamps = []
        for o in t["observations"]:
            x, y = round(o["x"]), round(o["y"])
            patch = frames[o["i"]][y-12:y+13, x-12:x+13]
            med, noise = discovery_v2._noise(patch)
            stamps.append(np.clip((patch-med)/max(noise, .001)*25+70, 0, 255))
        strip = Image.fromarray(np.hstack(stamps).astype("uint8"))
        strip.resize((strip.width*3, strip.height*3), Image.Resampling.NEAREST).save(output / (key+".png"))
        count += 1
        if count >= 100:
            break


def shuffle_rows(rows, times, seed):
    """Permute the detections while retaining chronological time and frame metadata."""
    order = np.random.default_rng(seed).permutation(len(rows))
    return [[replace(point, frame_index=i, observation_time=times[i]) for point in rows[j]]
            for i,j in enumerate(order)]


def reduction_record(report, rows, threshold, limit):
    """Keep reproducible comparison data in the local evidence, outside the wire report."""
    digest = hashlib.sha256()
    for frame in rows:
        digest.update(len(frame).to_bytes(4,"big"))
        digest.update(np.asarray([(p.x,p.y,p.local_snr) for p in frame],dtype="<f8").tobytes())
    catalog_bytes = json.dumps(report,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    return dict(profile="ztf-v2-line-filter-1",threshold=threshold,peak_limit=limit,
                peaks_sha256=digest.hexdigest(),catalog_sha256=hashlib.sha256(catalog_bytes).hexdigest(),
                saturated_frames=[i for i,f in enumerate(rows) if len(f)>=limit],
                weakest_snr=[min((float(p.local_snr) for p in f),default=None) for f in rows])


def analyse(batch, output, paths, benchmark=False, threshold=3.5, limit=3400, *,
            checkpoint=None, frame_workers=None, catalog_source=None):
    times = epochs(batch)
    lookup = catalog_source or catalog
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        # Interactive checkpoints must be quiescent, including catalog traffic.
        if checkpoint is None:
            future = pool.submit(lookup, batch, output)
        else:
            checkpoint("Checking SkyBoT coverage", 50)
            report = lookup(batch, output)
            checkpoint("Aligning images", 58)
        frames, bg, ref, stats = prepare(batch, paths, workers=frame_workers() if frame_workers else 3)
        stats["prepare_seconds"] = time.monotonic()-started
        log("Registered", stats)
        tracks, metrics = {}, {}
        fwhm = float(np.median([f["seeing"] for f in batch["frames"]]))
        settings = dict(pixel_scale_arcsec_per_pixel=stats["pixel_scale"],
                        min_seed_displacement_px=1.5, min_motion_px_per_hour=12/stats["pixel_scale"],
                        max_motion_px_per_hour=180/stats["pixel_scale"])
        modes = [("deep", "v2", threshold, limit)]
        if benchmark:
            modes += [("standard", "v2", 5., 24), ("legacy", "point", 5., 24)]
        for label, mode, cut, cap in modes:
            if checkpoint:
                checkpoint("Detecting sources", 68)
            start = time.monotonic()
            rows = extract(frames, bg, paths, times, mode, fwhm, cut, cap,
                           workers=frame_workers() if frame_workers else 3)
            counts = [len(r) for r in rows]
            log(label, "peaks", counts)
            if label == "deep":
                deep_rows = rows
                settings.update(min_motion_px_per_hour=4/stats["pixel_scale"],
                                max_motion_px_per_hour=115/stats["pixel_scale"])
            else:
                settings.update(min_motion_px_per_hour=12/stats["pixel_scale"],
                                max_motion_px_per_hour=180/stats["pixel_scale"])
            linker = discovery_v2.link if mode == "v2" else discovery._link_moving_candidates
            if checkpoint:
                checkpoint("Linking candidate tracks", 78)
            candidates = linker(rows, frame_times=times, minimum_candidate_frames=3, **settings)
            if label != "deep":
                candidates = [c for c in discovery._rank_and_number_candidates(candidates) if c.fit_rms_px <= .9]
            tracks.update(serialize(candidates, ref, label))
            timing = time.monotonic()-start
            log(label, "tracks", len(candidates), "seconds", round(timing, 2))
            if checkpoint:
                checkpoint("Running shuffled control", 86)
            shuffled = shuffle_rows(rows,times,int(batch["frames"][0]["filefracday"]))
            null = linker(shuffled, frame_times=times, minimum_candidate_frames=3, **settings)
            if label != "deep":
                null = [c for c in discovery._rank_and_number_candidates(null) if c.fit_rms_px <= .9]
            metrics[label] = dict(threshold=cut, cap=cap, peak_counts=counts, seconds=timing,
                                  tracks=len(candidates), shuffled=len(null), null_method="permute_rows", **settings)
            log(label, "null", len(null))
        if checkpoint is None:
            report = future.result()
        else:
            checkpoint("Screening tracks", 93)
    known = reference_objects(report, ref, bg.shape)
    matches = decisions(tracks, report)
    for key, result in matches.items():
        tracks[key]["screen"] = result
    for label, metric in metrics.items():
        checks = [s for key, s in matches.items() if key.startswith(label+"-")]
        metric["status"] = dict(Counter(s["status"] for s in checks))
        names = {s["name"] for s in checks if s["status"] == "known"}
        metric["recovered"] = sorted(names)
        log(label, metric["status"], "V<=20", len(names & {k for k,v in known.items() if v <= 20}),
            "/", sum(v <= 20 for v in known.values()))
    render(tracks, frames, output)
    return dict(id=batch["id"], finished=True, processed=datetime.now(UTC).isoformat(),
                reduction=reduction_record(report,deep_rows,threshold,limit),
                coverage=sum(q["ok"] for q in report["queries"]), fwhm=fwhm, registration=stats,
                references=known, metrics=metrics, tracks=tracks, seconds=time.monotonic()-started)
