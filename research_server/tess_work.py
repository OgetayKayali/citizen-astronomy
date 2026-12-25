"""TESS FFI manifests and v3 transit and v4 binary report validation (stdlib only)."""
from __future__ import annotations

import json
import math
import re

TESS_ENGINE = "cast-tess-diff-v1"
EB_ENGINE = "cast-tess-eb-v1"
TESS_SURVEYS = (TESS_ENGINE, EB_ENGINE)
TESS_FOLLOWUP = "cast-tess-followup-v1"
TESS_ENGINES = (TESS_ENGINE, TESS_FOLLOWUP)
STPUBDATA = "https://stpubdata.s3.amazonaws.com/tess/public/mast/"

TESS_TILE_BATCH = re.compile(r"^tess_s([0-9]{4})_c([1-4])_d([1-4])_x([0-9]{4})_y([0-9]{4})$")
TESS_FUP_BATCH = re.compile(r"^tessfup_s([0-9]{4})_tic([0-9]{1,12})_([0-9a-f]{32})$")
TESS_CUBE_URL = re.compile(
    r"^https://stpubdata\.s3\.amazonaws\.com/tess/public/mast/"
    r"tess-s([0-9]{4})-([1-4])-([1-4])(?:-([1-9]))?-cube\.fits$"
)
TESS_CAND_ID = re.compile(r"^tess-[0-9]{3}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid numeric value")
    return float(value)


def _number(value, low: float, high: float) -> float:
    value = _finite_number(value)
    if not low <= value <= high:
        raise ValueError("Invalid numeric value")
    return value


def _whole(value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid integer value")
    return value


def cube_url(sector: int, camera: int, ccd: int, part: str = "") -> str:
    _whole(sector, 1, 9999)
    _whole(camera, 1, 4)
    _whole(ccd, 1, 4)
    if part not in ("", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
        raise ValueError("Invalid TESS cube part")
    suffix = f"-{part}" if part else ""
    return f"{STPUBDATA}tess-s{sector:04d}-{camera}-{ccd}{suffix}-cube.fits"


def is_tess_manifest(unit) -> bool:
    if not isinstance(unit, dict):
        return False
    bid = unit.get("id")
    return isinstance(bid, str) and bool(TESS_TILE_BATCH.fullmatch(bid) or TESS_FUP_BATCH.fullmatch(bid))


def is_tess_followup(unit) -> bool:
    return isinstance(unit, dict) and unit.get("kind") == "tess_followup"


def _expand_stars(raw_stars, *, min_stars: int, max_stars: int) -> list[dict]:
    if not isinstance(raw_stars, list) or not min_stars <= len(raw_stars) <= max_stars:
        raise ValueError(f"Expected {min_stars} to {max_stars} catalog stars")
    seen: set[int] = set()
    out: list[dict] = []
    for row in raw_stars:
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError("Invalid compact TESS star tuple")
        tic_id, ra, dec, tmag, r_star, teff, contam, own = row
        tic = _whole(tic_id, 1, 999_999_999_999)
        if tic in seen:
            raise ValueError("Duplicate TIC star in tile manifest")
        seen.add(tic)
        own_i = _whole(own, 0, 1)
        out.append(dict(
            tic_id=tic,
            ra=_number(ra, 0.0, 360.0),
            dec=_number(dec, -90.0, 90.0),
            tmag=_number(tmag, 0.0, 21.0),
            r_star=_number(r_star, 0.05, 200.0),
            teff=_whole(teff, 1500, 50000),
            contam=_number(contam, 0.0, 100.0),
            own=bool(own_i),
        ))
    return out


def expand_tess(unit: dict) -> dict:
    """Validate compact TESS FFI tile manifest and reconstruct static AWS S3 cube URL."""
    if not isinstance(unit, dict):
        raise ValueError("Invalid TESS batch")
    if is_tess_followup(unit):
        return expand_tess_followup(unit)
    if set(unit) != {"id", "sector", "camera", "ccd", "part", "x0", "x1", "y0", "y1", "ra", "dec", "stars"}:
        raise ValueError("Invalid TESS tile fields")
    bid = unit["id"]
    m = isinstance(bid, str) and TESS_TILE_BATCH.fullmatch(bid)
    if not m:
        raise ValueError("Invalid TESS tile batch identifier")
    sector = _whole(unit["sector"], 1, 9999)
    camera = _whole(unit["camera"], 1, 4)
    ccd = _whole(unit["ccd"], 1, 4)
    x0 = _whole(unit["x0"], 0, 2120)
    x1 = _whole(unit["x1"], 16, 2136)
    y0 = _whole(unit["y0"], 0, 2062)
    y1 = _whole(unit["y1"], 16, 2078)
    if (sector, camera, ccd, x0, y0) != (int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5])):
        raise ValueError("TESS tile ID does not match coordinates")
    if not (16 <= x1 - x0 <= 64 and 16 <= y1 - y0 <= 64):
        raise ValueError("TESS tile size must be 16 to 64 pixels per side")
    part = unit["part"]
    url = cube_url(sector, camera, ccd, part)
    stars = _expand_stars(unit["stars"], min_stars=3, max_stars=450)
    if not any(s["own"] for s in stars):
        raise ValueError("TESS tile must own at least one target star")
    return dict(
        id=bid,
        sector=sector,
        camera=camera,
        ccd=ccd,
        part=part,
        x0=x0, x1=x1, y0=y0, y1=y1,
        ra=_number(unit["ra"], 0.0, 360.0),
        dec=_number(unit["dec"], -90.0, 90.0),
        url=url,
        stars=stars,
    )


def expand_tess_followup(unit: dict) -> dict:
    """Validate compact TESS multi-sector follow-up manifest and reconstruct S3 cube URL."""
    required = {"id", "kind", "sector", "camera", "ccd", "part", "x0", "x1", "y0", "y1", "target_tic", "prediction", "stars"}
    if not isinstance(unit, dict) or set(unit) != required or unit.get("kind") != "tess_followup":
        raise ValueError("Invalid TESS follow-up unit")
    bid = unit["id"]
    m = isinstance(bid, str) and TESS_FUP_BATCH.fullmatch(bid)
    if not m:
        raise ValueError("Invalid TESS follow-up batch identifier")
    sector = _whole(unit["sector"], 1, 9999)
    camera = _whole(unit["camera"], 1, 4)
    ccd = _whole(unit["ccd"], 1, 4)
    target_tic = _whole(unit["target_tic"], 1, 999_999_999_999)
    if (sector, target_tic) != (int(m[1]), int(m[2])):
        raise ValueError("TESS follow-up ID mismatch")
    x0 = _whole(unit["x0"], 0, 2125)
    x1 = _whole(unit["x1"], 11, 2136)
    y0 = _whole(unit["y0"], 0, 2067)
    y1 = _whole(unit["y1"], 11, 2078)
    if not (11 <= x1 - x0 <= 32 and 11 <= y1 - y0 <= 32):
        raise ValueError("TESS follow-up cutout must be 11 to 32 pixels per side")
    part = unit["part"]
    url = cube_url(sector, camera, ccd, part)
    pred = unit["prediction"]
    if not isinstance(pred, list) or len(pred) != 4:
        raise ValueError("Invalid TESS follow-up prediction tuple")
    period_days = _number(pred[0], 0.0, 2000.0)
    t0_bjd = _number(pred[1], 2457000.0, 2480000.0)
    duration_hours = _number(pred[2], 0.3, 48.0)
    depth_ppm = _number(pred[3], 50.0, 500000.0)
    stars = _expand_stars(unit["stars"], min_stars=3, max_stars=80)
    if not any(s["tic_id"] == target_tic for s in stars):
        raise ValueError("Target TIC missing from follow-up stars")
    return dict(
        id=bid,
        kind="tess_followup",
        sector=sector,
        camera=camera,
        ccd=ccd,
        part=part,
        x0=x0, x1=x1, y0=y0, y1=y1,
        target_tic=target_tic,
        url=url,
        prediction=dict(
            period_days=period_days,
            t0_bjd=t0_bjd,
            duration_hours=duration_hours,
            depth_ppm=depth_ppm,
        ),
        stars=stars,
    )


def compact_tess(batch: dict) -> dict:
    """Strip local metadata and verify strict S3 URL reconstruction."""
    if not isinstance(batch, dict):
        raise ValueError("Invalid TESS batch")
    if is_tess_followup(batch):
        raise ValueError("TESS follow-up batches are created automatically by the server")
    url = batch.get("url")
    if url is not None:
        m = isinstance(url, str) and TESS_CUBE_URL.fullmatch(url)
        if not m:
            raise ValueError("TESS cube URL must point to public STScI stpubdata S3")
        sector, camera, ccd, part = int(m[1]), int(m[2]), int(m[3]), m[4] or ""
    else:
        sector = _whole(batch["sector"], 1, 9999)
        camera = _whole(batch["camera"], 1, 4)
        ccd = _whole(batch["ccd"], 1, 4)
        part = batch.get("part", "")
    stars_in = batch["stars"]
    if not isinstance(stars_in, list):
        raise ValueError("Invalid stars array")
    stars_compact = []
    for s in stars_in:
        if isinstance(s, list):
            stars_compact.append(list(s))
        elif isinstance(s, dict):
            stars_compact.append([
                int(s["tic_id"]), float(s["ra"]), float(s["dec"]), float(s["tmag"]),
                float(s["r_star"]), int(s["teff"]), float(s["contam"]), int(bool(s.get("own", True))),
            ])
        else:
            raise ValueError("Invalid star entry")
    unit = dict(
        id=batch["id"],
        sector=sector,
        camera=camera,
        ccd=ccd,
        part=part,
        x0=int(batch["x0"]),
        x1=int(batch["x1"]),
        y0=int(batch["y0"]),
        y1=int(batch["y1"]),
        ra=float(batch["ra"]),
        dec=float(batch["dec"]),
        stars=stars_compact,
    )
    expanded = expand_tess(unit)
    if url is not None and expanded["url"] != url:
        raise ValueError("TESS cube URL mismatch")
    return unit


# Binary Star Survey v4 uses the TESS tile transport but its own science payload.
# This module also loads in the stdlib-only desktop bridge and server.
EB_VERSION = 4
EB_EVENT = ("t0_bjd", "duration_hours", "depth_ppm", "snr", "events")
EB_ALIAS_FLAGS = {"reject": "period_alias", "review": "alias_review", "insufficient": "alias_check_insufficient"}
EB_LOCATIONS = ("target", "neighbor", "confused", "inconsistent", "unmatched", "unavailable")
EB_OTHER_STATUSES = ("single_train", "ambiguous_half_period", "sinusoidal")
EB_FIT_FLAGS = {
    "shared_eclipse_times", "unresolved_blend", "no_differential_check", "fit_at_bound",
} | {
    name + "_" + flag
    for name in ("primary", "secondary")
    for flag in ("centroid_unavailable", "off_target", "uncertain_position", "local_minimum_unverified",
                 "aperture_check", "trend_sensitive", "depth_out_of_range")
}


def _eb_fields(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError("Unexpected binary report fields")


def _eb_summary(science, stars):
    sample = []
    for hit in science["candidates"]:
        if hit["shortlist"]:
            star = stars[hit["tic_id"]]
            primary = hit["primary"]
            sample.append([star["ra"], star["dec"], primary["depth_ppm"], primary["snr"]])
    return dict(tracks=len(science["candidates"]), unmatched=len(sample),
                coverage=science["targets_searched"], shuffled=0, sample=sample[:10])


def eb_report(result, unit, assignment):
    """Keep the full fit and light curves local. Send evidence for all hypotheses."""
    if result["period_search"] != "vetted_v4" or result["alias_policy"] != "repeat_v2":
        raise ValueError("Expected vetted binary search")
    science = {k: result[k] for k in ("engine", "id", "sector", "camera", "ccd", "tile_sha256",
                                      "n_cadences_good", "targets_owned", "targets_searched")}
    science.update(version=EB_VERSION, assignment=str(assignment), skipped_tics=sorted(result["skipped_tics"]),
                   candidates=[])
    for fit in sorted(result["candidates"], key=lambda h: h["tic_id"]):
        location = fit["localization"]
        hit = dict(tic_id=fit["tic_id"], period_days=fit["period_days"], status=fit["status"],
                   alias=fit["alias_check"]["decision"], location=location["status"],
                   source_tic=location["source_tic"], flags=sorted(set(fit["flags"])))
        for name in ("primary", "secondary"):
            event = fit[name]
            hit[name] = {k: event[k] for k in EB_EVENT} if event else None
            # Keep pathological fits in the audit, never promote them as physical depths.
            if event and event["depth_ppm"] > 1_000_000:
                hit["flags"].append(name + "_depth_out_of_range")
        hit["flags"].sort()
        hit["shortlist"] = bool(fit["shortlist"] and not hit["flags"])
        science["candidates"].append(hit)
    stars = {s["tic_id"]: s for s in expand_tess(unit)["stars"]}
    report = dict(science=science, **_eb_summary(science, stars))
    return validate_eb_report(report, unit, assignment)


def _check_eb_hit(hit, catalog, available, cadences):
    _eb_fields(hit, ("tic_id", "period_days", "status", "alias", "location", "source_tic",
                     "flags", "shortlist", "primary", "secondary"))
    tic = _whole(hit["tic_id"], 1, 999_999_999_999)
    if tic not in available:
        raise ValueError("Repeated, skipped or unowned TIC")
    available.remove(tic)
    period = _number(hit["period_days"], .1, 12.)
    status, alias, location = hit["status"], hit["alias"], hit["location"]
    if (status not in ("paired", *EB_OTHER_STATUSES)
            or alias not in ("pass", *EB_ALIAS_FLAGS) or location not in EB_LOCATIONS):
        raise ValueError("Unknown binary classification")
    source = hit["source_tic"]
    if location in ("target", "neighbor"):
        if (_whole(source, 1, 999_999_999_999) not in catalog or
                (source == tic) != (location == "target")):
            raise ValueError("Inconsistent eclipse source")
    elif source is not None:
        raise ValueError("Unresolved source must be empty")
    flags = hit["flags"]
    if (not isinstance(flags, list) or len(flags) > 32
            or any(not isinstance(f, str) for f in flags)
            or flags != sorted(set(flags))):
        raise ValueError("Invalid binary flags")
    required = set()
    if status != "paired":
        required.add(status)
    if alias != "pass":
        required.add(EB_ALIAS_FLAGS[alias])
    if location != "target":
        required.add("source_" + location)
    if catalog[tic]["contam"] > .45:
        required.add("crowded")
    if set(flags) - EB_FIT_FLAGS != required:
        raise ValueError("Inconsistent binary vetting flags")
    first, second = hit["primary"], hit["secondary"]
    if (status == "paired" and second is None) or (status == "single_train" and second is not None):
        raise ValueError("Inconsistent eclipse pair")
    for name, event in (("primary", first), ("secondary", second)):
        if name == "secondary" and event is None:
            continue
        _eb_fields(event, EB_EVENT)
        _number(event["t0_bjd"], 2_450_000, 2_500_000)
        _number(event["duration_hours"], .00001, period * 12)
        _number(event["snr"], 5, 1e15)
        _whole(event["events"], 2, cadences // 2)
        depth = _number(event["depth_ppm"], 1e-12, 1e12)
        if (depth > 1_000_000) != (name + "_depth_out_of_range" in flags):
            raise ValueError("Inconsistent depth flag")
    # The pipeline labels the deeper eclipse primary, even if its S/N is lower.
    if first["snr"] < 8 and (not second or second["snr"] < 8):
        raise ValueError("No significant eclipse train")
    if second:
        if second["depth_ppm"] > first["depth_ppm"]:
            raise ValueError("Eclipses out of depth order")
        separation = abs(math.remainder(second["t0_bjd"] - first["t0_bjd"], period))
        if separation * 24 < .5 * (first["duration_hours"] + second["duration_hours"]):
            raise ValueError("Overlapping eclipse centers")
    if hit["shortlist"] is not (not flags):
        raise ValueError("Inconsistent binary shortlist")


def validate_eb_report(data, unit, assignment):
    """Bind an untrusted v4 payload to the stored lease and recompute its summary."""
    if not isinstance(unit, dict) or is_tess_followup(unit) or assignment is None:
        raise ValueError("Missing binary survey lease")
    batch = expand_tess(unit)
    _eb_fields(data, ("tracks", "unmatched", "coverage", "shuffled", "sample", "science"))
    s = data["science"]
    _eb_fields(s, ("version", "assignment", "engine", "id", "sector", "camera", "ccd", "tile_sha256",
                   "n_cadences_good", "targets_owned", "targets_searched", "skipped_tics", "candidates"))
    if (s["engine"] != EB_ENGINE or s["assignment"] != str(assignment) or s["id"] != batch["id"]
            or not isinstance(s["tile_sha256"], str) or not SHA256.fullmatch(s["tile_sha256"])):
        raise ValueError("Wrong binary survey assignment or tile")
    _whole(s["version"], EB_VERSION, EB_VERSION)
    for key in ("sector", "camera", "ccd"):
        _whole(s[key], batch[key], batch[key])
    catalog = {star["tic_id"]: star for star in batch["stars"]}
    owned = {tic for tic, star in catalog.items() if star["own"]}
    cadences = _whole(s["n_cadences_good"], 25, 50_000)
    _whole(s["targets_owned"], len(owned), len(owned))
    searched = _whole(s["targets_searched"], 0, len(owned))
    skipped = s["skipped_tics"]
    if not isinstance(skipped, list) or len(skipped) != len(owned) - searched:
        raise ValueError("Inconsistent binary coverage")
    for tic in skipped:
        if _whole(tic, 1, 999_999_999_999) not in owned:
            raise ValueError("Invalid skipped TIC")
        owned.remove(tic)
    if not isinstance(s["candidates"], list) or len(s["candidates"]) > searched:
        raise ValueError("Invalid binary candidate list")
    for hit in s["candidates"]:
        _check_eb_hit(hit, catalog, owned, cadences)
    summary = _eb_summary(s, catalog)
    for key in ("coverage", "tracks", "unmatched", "shuffled"):
        _whole(data[key], summary[key], summary[key])
    if data["sample"] != summary["sample"] or any(type(v) not in (int, float)
                                               for row in data["sample"] for v in row):
        raise ValueError("Invalid binary review sample")
    if len(json.dumps(data, allow_nan=False)) > 900_000:
        raise ValueError("Binary report too large")
    return data


_TESS_SIGNAL_LIMITS = {
    "period_days": (0.0, 2000.0),
    "t0_bjd": (2457000.0, 2480000.0),
    "duration_hours": (0.2, 48.0),
    "n_transits": (1, 500),
    "n_comp": (0, 500),
    "depth_ppm": (10.0, 900000.0),
    "red_snr": (0.0, 10000.0),
    "red_noise_ppm": (0.0, 1_000_000.0),
    "odd_even_sigma": (0.0, 1000.0),
    "secondary_sigma": (0.0, 1000.0),
    "centroid_offset_arcsec": (0.0, 500.0),
    "centroid_sigma": (0.0, 1000.0),
    "aperture_depth_ratio": (0.0, 100.0),
    "inv_snr": (0.0, 10000.0),
    "asymmetry": (0.0, 10000.0),
    "rp_over_rs": (0.0, 2.0),
    "impact_b": (0.0, 2.0),
    "rp_rearth": (0.0, 5000.0),
    "rp_rjup": (0.0, 500.0),
}

_TESS_FOLLOWUP_LIMITS = {
    "measured_depth_ppm": (-500000.0, 900000.0),
    "depth_ratio": (-50.0, 100.0),
    "red_snr": (-1000.0, 10000.0),
}


def _measurements_in_range(record, limits):
    # Check every value. A finite outlier must not hide a malformed field.
    in_range = True
    for field, (low, high) in limits.items():
        if not low <= _finite_number(record[field]) <= high:
            in_range = False
    return in_range


def tess_signal_in_range(cand: dict) -> bool:
    if not _measurements_in_range(cand, _TESS_SIGNAL_LIMITS):
        return False
    if cand["kind"] == "periodic":
        return cand["period_days"] >= 0.2
    return cand["period_days"] == 0.0


def tess_followup_in_range(followup: dict) -> bool:
    return _measurements_in_range(followup, _TESS_FOLLOWUP_LIMITS)


def tess_candidate_in_range(cand: dict) -> bool:
    """Return False only for finite signal outliers. Malformed records still raise."""
    expected = {
        "id", "tic_id", "ra_deg", "dec_deg", "tmag", "r_star_rsun", "teff_k", "contam",
        "kind", "near_gap", "fit_ok", "quality", "vetting_flags", *_TESS_SIGNAL_LIMITS,
    }
    if not isinstance(cand, dict) or set(cand) != expected:
        raise ValueError("Invalid TESS candidate schema")
    if not isinstance(cand["id"], str) or not TESS_CAND_ID.fullmatch(cand["id"]):
        raise ValueError("Invalid TESS candidate ID")
    _whole(cand["tic_id"], 1, 999_999_999_999)
    _number(cand["ra_deg"], 0.0, 360.0)
    _number(cand["dec_deg"], -90.0, 90.0)
    _number(cand["tmag"], 0.0, 21.0)
    _number(cand["r_star_rsun"], 0.05, 200.0)
    _whole(cand["teff_k"], 1500, 50000)
    _number(cand["contam"], 0.0, 100.0)
    if cand["kind"] not in ("periodic", "single"):
        raise ValueError("Invalid TESS candidate kind")
    if type(cand["n_transits"]) is not int or type(cand["n_comp"]) is not int:
        raise ValueError("Invalid TESS candidate counts")
    if type(cand["near_gap"]) is not bool or type(cand["fit_ok"]) is not bool or type(cand["quality"]) is not bool:
        raise ValueError("Invalid TESS candidate boolean flag")
    flags = cand["vetting_flags"]
    if not isinstance(flags, list) or len(flags) > 8 or any(not isinstance(f, str) or len(f) > 48 for f in flags):
        raise ValueError("Invalid TESS vetting flags")
    return tess_signal_in_range(cand)


def validate_tess_report(report: dict, expected_stars: int | None = None, *, followup: bool = False) -> dict:
    """Strictly validate a science v3 TESS differential photometry or follow-up report."""
    expected_keys = {"tracks", "unmatched", "coverage", "shuffled", "sample", "science"}
    if followup:
        expected_keys.add("followup")
    if not isinstance(report, dict) or set(report) != expected_keys:
        raise ValueError("Invalid TESS report fields")

    tracks_n = _whole(report["tracks"], 0, 64)
    unmatched_n = _whole(report["unmatched"], 0, tracks_n)
    coverage = _whole(report["coverage"], 0, 500)
    shuffled = _whole(report["shuffled"], 0, 500)
    sample = report["sample"]
    if not isinstance(sample, list) or len(sample) > min(10, unmatched_n):
        raise ValueError("Invalid TESS sample list")
    for row in sample:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Invalid TESS sample entry")
        _number(row[0], 0.0, 360.0)
        _number(row[1], -90.0, 90.0)
        _number(row[2], 0.0, 900000.0)
        _number(row[3], 0.0, 10000.0)

    sci = report["science"]
    sci_keys = {
        "version", "engine", "tile_sha256", "sector", "camera", "ccd",
        "n_cadences_total", "n_cadences_good", "span_days",
        "stars_catalog", "stars_measured", "median_red_ppm", "jitter_rms_px",
        "inverted_hits", "candidates",
    }
    if not isinstance(sci, dict) or set(sci) != sci_keys:
        raise ValueError("Invalid TESS science payload")
    if sci["version"] != 3 or sci["engine"] != (TESS_FOLLOWUP if followup else TESS_ENGINE):
        raise ValueError("Unsupported TESS science version or engine")
    if not isinstance(sci["tile_sha256"], str) or not SHA256.fullmatch(sci["tile_sha256"]):
        raise ValueError("Invalid TESS tile digest")
    _whole(sci["sector"], 1, 9999)
    _whole(sci["camera"], 1, 4)
    _whole(sci["ccd"], 1, 4)
    n_tot = _whole(sci["n_cadences_total"], 10, 50000)
    _whole(sci["n_cadences_good"], 10, n_tot)
    _number(sci["span_days"], 0.1, 120.0)
    stars_cat = _whole(sci["stars_catalog"], 3, 450)
    if expected_stars is not None and stars_cat != expected_stars:
        raise ValueError("Catalog star count does not match manifest")
    stars_meas = _whole(sci["stars_measured"], 0, stars_cat)
    if coverage != stars_meas:
        raise ValueError("Coverage must equal stars_measured")
    _number(sci["median_red_ppm"], 0.0, 1_000_000.0)
    _number(sci["jitter_rms_px"], 0.0, 10.0)
    inv_hits = _whole(sci["inverted_hits"], 0, stars_cat)
    if shuffled != inv_hits:
        raise ValueError("Shuffled count must equal inverted_hits")

    cands = sci["candidates"]
    if not isinstance(cands, list) or len(cands) != tracks_n:
        raise ValueError("Candidate count mismatch")
    seen_ids: set[str] = set()
    quality_n = 0
    for c in cands:
        if not tess_candidate_in_range(c):
            raise ValueError("TESS candidate measurement outside report limits")
        if c["id"] in seen_ids:
            raise ValueError("Duplicate TESS candidate ID")
        seen_ids.add(c["id"])
        if c["quality"]:
            quality_n += 1
    if quality_n != unmatched_n:
        raise ValueError("Unmatched count must equal quality-passing candidate count")

    if followup:
        fup = report["followup"]
        fkeys = {"mode", "supported", "measured_depth_ppm", "depth_ratio", "red_snr", "phase_rank", "n_controls", "n_transits"}
        if not isinstance(fup, dict) or set(fup) != fkeys:
            raise ValueError("Invalid TESS follow-up metadata")
        if fup["mode"] not in ("ephemeris", "single_search") or type(fup["supported"]) is not bool:
            raise ValueError("Invalid TESS follow-up mode")
        if not tess_followup_in_range(fup):
            raise ValueError("TESS follow-up measurement outside report limits")
        _whole(fup["phase_rank"], 1, 10000)
        _whole(fup["n_controls"], 0, 10000)
        _whole(fup["n_transits"], 0, 500)
    return report
