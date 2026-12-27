"""Multi-Observatory Solar Comet & Asteroid Survey manifests and science v6 validation (stdlib only).

Reconstructs strict allowlisted HTTPS URLs from compact validated archive keys across:
  - SOHO LASCO C2 & C3 (NRL Level 0.5 FITS)
  - GOES-19 CCOR-1 (NOAA AWS S3 L2/L3 FITS)
  - NASA PUNCH (SDAC L3 CNN NFI & L2/L3 CTM/CAM mosaics)
  - STEREO-A & STEREO-B SECCHI (COR2, HI1, HI2 L0 FITS)
  - Parker Solar Probe WISPR (NRL L3 FITS)
  - Solar Orbiter SoloHI (ESA SOAR L2 FITS)
"""
from __future__ import annotations

import json
import math
import re
from uuid import UUID

SOLAR_ENGINE = "cast-solar-survey-v1"
SOLAR_FOLLOWUP = "cast-solar-followup-v1"
SOLAR_ENGINES = (SOLAR_ENGINE, SOLAR_FOLLOWUP)
SOLAR_VERSION = 6
SOLAR_HARDWARE = "CPU_OR_GPU"
MAX_REPORT_BYTES = 900_000

SOLAR_INSTRUMENTS = (
    "soho_c2",
    "soho_c3",
    "goes19_ccor1",
    "goes19_ccor1_l3",
    "punch_nfi",
    "punch_ctm",
    "punch_cam",
    "stereo_a_cor2",
    "stereo_b_cor2",
    "stereo_a_hi1",
    "stereo_b_hi1",
    "stereo_a_hi2",
    "stereo_b_hi2",
    "psp_wispr",
    "solo_solohi",
)

OBSERVATORY_BY_INSTRUMENT = {
    "soho_c2": "SOHO",
    "soho_c3": "SOHO",
    "goes19_ccor1": "GOES-19",
    "goes19_ccor1_l3": "GOES-19",
    "punch_nfi": "PUNCH",
    "punch_ctm": "PUNCH",
    "punch_cam": "PUNCH",
    "stereo_a_cor2": "STEREO-A",
    "stereo_b_cor2": "STEREO-B",
    "stereo_a_hi1": "STEREO-A",
    "stereo_b_hi1": "STEREO-B",
    "stereo_a_hi2": "STEREO-A",
    "stereo_b_hi2": "STEREO-B",
    "psp_wispr": "PSP",
    "solo_solohi": "SolarOrbiter",
}

SOLAR_OBJECT_CLASSES = ("kreutz_like", "non_kreutz_comet", "asteroid_like", "unclassified")
SOLAR_STATUSES = (
    "unmatched",
    "known_planet",
    "known_comet",
    "previously_reported",
    "possible_known_comet",
    "known_catalog",
    "unverified",
)

_INST_ALT = "|".join(re.escape(i) for i in SOLAR_INSTRUMENTS)
SOLAR_SURVEY_BATCH = re.compile(rf"^sol_({_INST_ALT})_([0-9]{{8}})_([0-9]{{4}})_([a-z0-9]{{2,16}})$")
SOLAR_FUP_BATCH = re.compile(rf"^solfup_({_INST_ALT})_([0-9a-f]{{32}})$")
SOLAR_CAND_ID = re.compile(r"^sol-(?:fup-)?[0-9]{3}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
GRID_HASH = re.compile(r"^[0-9a-f]{16}$")

# Strict per-instrument archive frame key regexes (zero arbitrary URLs or traversal)
_SOHO_KEY = re.compile(r"^[0-9]{6}/[0-9]{7,9}$")
_CCOR1_L2_KEY = re.compile(r"^[0-9]{4}/[0-9]{2}/[0-9]{2}/CCOR1_2_[0-9]{8}T[0-9]{6}_V[0-9]{2}_[A-Z0-9]{1,8}\.fits$")
_CCOR1_L3_KEY = re.compile(r"^[0-9]{4}/[0-9]{2}/[0-9]{2}/CCOR1_3_[0-9]{8}T[0-9]{6}_V[0-9]{2}_[A-Z0-9]{1,8}\.fits$")
_PUNCH_KEY = re.compile(r"^[23]/(CNN|CTM|CAM)/[0-9]{4}/[0-9]{2}/[0-9]{2}/PUNCH_L[23]_(CNN|CTM|CAM)_[0-9]{14}_v[0-9a-z]{1,6}\.fits$")
_STEREO_KEY = re.compile(r"^[0-9]{8}/[0-9]{8}_[0-9]{6}_[a-z0-9]{4}[AB]\.fts$")
_WISPR_KEY = re.compile(r"^orbit[0-9]{2}/[0-9]{8}/psp_L3_wispr_[0-9]{8}T[0-9]{6}_V[0-9]{1,2}_[0-9]{4}\.fits$")
_SOLOHI_KEY = re.compile(r"^solo_L2_solohi-[1-4][a-z]{2}_[0-9]{8}T[0-9]{6}$")

SOLAR_SCIENCE_KEYS = (
    "version",
    "engine",
    "assignment",
    "id",
    "instrument",
    "observatory",
    "backend",
    "coarse_factor",
    "n_velocities",
    "grid_hash",
    "hashes",
    "epoch_start_jd",
    "epoch_end_jd",
    "center_ra_deg",
    "center_dec_deg",
    "scale_as",
    "common_valid_frac",
    "star_subtracted",
    "raw_shuffled",
    "candidates",
)

SOLAR_CANDIDATE_KEYS = (
    "id",
    "epoch_jd_utc",
    "ra_deg",
    "dec_deg",
    "east_as_h",
    "north_as_h",
    "speed_as_h",
    "x_px",
    "y_px",
    "vx_px_h",
    "vy_px_h",
    "gravity_alpha",
    "r_rsun",
    "pa_deg",
    "vr_rsun_h",
    "vt_rsun_h",
    "n_used",
    "support_n",
    "full_score",
    "train_score",
    "held_score",
    "lbo_score",
    "odd_score",
    "even_score",
    "rim_ratio",
    "fwhm_px",
    "controls_tested",
    "controls_as_strong",
    "max_control_score",
    "object_class",
    "status",
    "name",
    "quality",
    "points",
)

SOLAR_FOLLOWUP_KEYS = (
    "supported",
    "in_bounds",
    "predicted_ra_deg",
    "predicted_dec_deg",
    "offset_arcsec",
    "full_score",
    "held_score",
    "controls_as_strong",
)


def _finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid numeric value")
    return float(value)


def _number(value, low: float, high: float) -> float:
    val = _finite_number(value)
    if not low <= val <= high:
        raise ValueError("Numeric value out of range")
    return val


def _whole(value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid integer value")
    return value


def _fields(obj, expected, label: str = "Solar payload") -> None:
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"Unexpected {label} fields")


def is_solar_manifest(unit) -> bool:
    if not isinstance(unit, dict):
        return False
    if unit.get("kind") == "solar_followup":
        return True
    bid = unit.get("id")
    return isinstance(bid, str) and bool(SOLAR_SURVEY_BATCH.fullmatch(bid) or SOLAR_FUP_BATCH.fullmatch(bid))


def is_solar_followup(unit) -> bool:
    return isinstance(unit, dict) and unit.get("kind") == "solar_followup"


def frame_url(instrument: str, frame_key: str) -> str:
    """Deterministically reconstruct an allowlisted mission HTTPS FITS URL from (instrument, frame_key)."""
    if instrument not in OBSERVATORY_BY_INSTRUMENT or not isinstance(frame_key, str):
        raise ValueError("Invalid solar instrument or frame key")
    if instrument == "soho_c2":
        if not _SOHO_KEY.fullmatch(frame_key):
            raise ValueError("Invalid SOHO C2 frame key")
        yymmdd, num = frame_key.split("/")
        return f"https://lasco-www.nrl.navy.mil/lz/level_05/{yymmdd}/c2/{num}.fts"
    if instrument == "soho_c3":
        if not _SOHO_KEY.fullmatch(frame_key):
            raise ValueError("Invalid SOHO C3 frame key")
        yymmdd, num = frame_key.split("/")
        return f"https://lasco-www.nrl.navy.mil/lz/level_05/{yymmdd}/c3/{num}.fts"
    if instrument == "goes19_ccor1":
        if not _CCOR1_L2_KEY.fullmatch(frame_key):
            raise ValueError("Invalid GOES-19 CCOR-1 L2 frame key")
        return f"https://noaa-nesdis-swfo-ccor-1-pds.s3.amazonaws.com/SWFO/GOES-19/CCOR-1/ccor1-l2/{frame_key}"
    if instrument == "goes19_ccor1_l3":
        if not _CCOR1_L3_KEY.fullmatch(frame_key):
            raise ValueError("Invalid GOES-19 CCOR-1 L3 frame key")
        return f"https://noaa-nesdis-swfo-ccor-1-pds.s3.amazonaws.com/SWFO/GOES-19/CCOR-1/ccor1-l3/{frame_key}"
    if instrument in ("punch_nfi", "punch_ctm", "punch_cam"):
        m = _PUNCH_KEY.fullmatch(frame_key)
        if not m or m.group(1) != m.group(2):
            raise ValueError("Invalid PUNCH frame key")
        expected_prod = {"punch_nfi": "CNN", "punch_ctm": "CTM", "punch_cam": "CAM"}[instrument]
        if m.group(1) != expected_prod:
            raise ValueError("PUNCH product does not match instrument")
        return f"https://umbra.nascom.nasa.gov/punch/{frame_key}"
    if instrument.startswith("stereo_"):
        if not _STEREO_KEY.fullmatch(frame_key):
            raise ValueError("Invalid STEREO SECCHI frame key")
        sc = "a" if instrument.startswith("stereo_a_") else "b"
        sc_upper = sc.upper()
        if not frame_key.endswith(f"{sc_upper}.fts"):
            raise ValueError("STEREO spacecraft suffix mismatch")
        cam = instrument.split("_")[-1]
        cam_dir = {"cor2": "cor2", "hi1": "hi_1", "hi2": "hi_2"}[cam]
        return f"https://stereo-ssc.nascom.nasa.gov/pub/ins_data/secchi/L0/{sc}/img/{cam_dir}/{frame_key}"
    if instrument == "psp_wispr":
        if not _WISPR_KEY.fullmatch(frame_key):
            raise ValueError("Invalid PSP WISPR frame key")
        return f"https://wispr.nrl.navy.mil/data/rel/fits/L3/{frame_key}"
    if instrument == "solo_solohi":
        if not _SOLOHI_KEY.fullmatch(frame_key):
            raise ValueError("Invalid Solar Orbiter SoloHI data_item_id")
        return (
            "https://soar.esac.esa.int/soar-sl-tap/data"
            f"?product_type=SCIENCE&RETRIEVAL_TYPE=PRODUCT&data_item_id={frame_key}"
        )
    raise ValueError("Unsupported solar instrument")


def is_allowed_solar_url(url: str) -> bool:
    """Fast allowlist predicate used by research_images.download()."""
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    patterns = (
        r"^https://lasco-www\.nrl\.navy\.mil/lz/level_05/[0-9]{6}/c[23]/[0-9]{7,9}\.fts$",
        r"^https://noaa-nesdis-swfo-ccor-1-pds\.s3\.amazonaws\.com/SWFO/GOES-19/CCOR-1/ccor1-l[23]/[0-9]{4}/[0-9]{2}/[0-9]{2}/CCOR1_[23]_[0-9]{8}T[0-9]{6}_V[0-9]{2}_[A-Z0-9]{1,8}\.fits$",
        r"^https://umbra\.nascom\.nasa\.gov/punch/[23]/(CNN|CTM|CAM)/[0-9]{4}/[0-9]{2}/[0-9]{2}/PUNCH_L[23]_(CNN|CTM|CAM)_[0-9]{14}_v[0-9a-z]{1,6}\.fits$",
        r"^https://stereo-ssc\.nascom\.nasa\.gov/pub/ins_data/secchi/L0/[ab]/img/(cor2|hi_1|hi_2)/[0-9]{8}/[0-9]{8}_[0-9]{6}_[a-z0-9]{4}[AB]\.fts$",
        r"^https://wispr\.nrl\.navy\.mil/data/rel/fits/L3/orbit[0-9]{2}/[0-9]{8}/psp_L3_wispr_[0-9]{8}T[0-9]{6}_V[0-9]{1,2}_[0-9]{4}\.fits$",
        r"^https://soar\.esac\.esa\.int/soar-sl-tap/data\?product_type=SCIENCE&RETRIEVAL_TYPE=PRODUCT&data_item_id=solo_L2_solohi-[1-4][a-z]{2}_[0-9]{8}T[0-9]{6}$",
    )
    return any(re.fullmatch(p, url) for p in patterns)


def _expand_frames(instrument: str, raw_frames, *, min_frames: int = 6, max_frames: int = 36) -> list[dict]:
    if not isinstance(raw_frames, list) or not min_frames <= len(raw_frames) <= max_frames:
        raise ValueError(f"Expected {min_frames} to {max_frames} solar FITS frames")
    seen: set[str] = set()
    out: list[dict] = []
    first_jd = last_jd = None
    for row in raw_frames:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Invalid compact solar frame tuple")
        fkey, obsjd, exptime = row
        if not isinstance(fkey, str) or fkey in seen:
            raise ValueError("Invalid or duplicate solar frame key")
        seen.add(fkey)
        jd = _number(obsjd, 2450000.0, 2470000.0)
        exp = _number(exptime, 0.0, 7200.0)
        if last_jd is not None and jd <= last_jd:
            raise ValueError("Solar frames must be strictly increasing in time")
        if first_jd is None:
            first_jd = jd
        elif jd - first_jd > 2.5:
            raise ValueError("Solar batch time span exceeds 2.5 days")
        last_jd = jd
        url = frame_url(instrument, fkey)
        out.append({"key": fkey, "obsjd": jd, "exptime": exp, "url": url})
    return out


def solar_windows(frames, win_size, stride):
    """Shared observing-gap and overlap rules for new work and offline proposals."""
    if win_size < 6 or not 1 <= stride <= win_size:
        raise ValueError("Invalid window or stride")
    frames = sorted(frames, key=lambda r: r[1])
    dedup: list[tuple[str, float, float]] = []
    last_jd = -1.0
    for key, jd, exp in frames:
        if jd > last_jd + 1e-6:
            dedup.append((key, jd, exp))
            last_jd = jd
    if len(dedup) < 6:
        return

    dts = sorted(dedup[i + 1][1] - dedup[i][1] for i in range(len(dedup) - 1))
    med_dt = dts[len(dts) // 2] if dts else 0.01
    gap_limit = max(0.05, 4.5 * med_dt)  # days
    runs: list[list[tuple[str, float, float]]] = [[dedup[0]]]
    for item in dedup[1:]:
        if item[1] - runs[-1][-1][1] > gap_limit:
            runs.append([item])
        else:
            runs[-1].append(item)

    for run in runs:
        if len(run) < 6:
            continue
        starts: list[int] = []
        idx = 0
        while idx + 6 <= len(run):
            starts.append(idx)
            if idx + win_size >= len(run):
                break
            idx += stride
        # Tail-align final window if 1..5 trailing frames were left uncovered after the last full stride
        if starts:
            last_end = min(len(run), starts[-1] + win_size)
            if last_end < len(run):
                tail_start = max(0, len(run) - win_size)
                if tail_start > starts[-1] and len(run) - tail_start >= 6:
                    starts.append(tail_start)

        for st in starts:
            chunk = run[st:st + win_size]
            if len(chunk) < 6 or (chunk[-1][1] - chunk[0][1]) > 2.4:
                continue
            yield chunk


def expand_solar(unit: dict) -> dict:
    """Validate and expand a compact solar survey or follow-up manifest."""
    if not isinstance(unit, dict):
        raise ValueError("Invalid solar batch")
    if is_solar_followup(unit):
        return expand_solar_followup(unit)
    _fields(unit, ("id", "instrument", "frames"), "solar survey batch")
    bid = unit["id"]
    instrument = unit["instrument"]
    m = isinstance(bid, str) and SOLAR_SURVEY_BATCH.fullmatch(bid)
    if not m or instrument not in OBSERVATORY_BY_INSTRUMENT or m.group(1) != instrument:
        raise ValueError("Invalid solar batch identifier or instrument")
    frames = _expand_frames(instrument, unit["frames"], min_frames=6, max_frames=36)
    return {
        "id": bid,
        "instrument": instrument,
        "observatory": OBSERVATORY_BY_INSTRUMENT[instrument],
        "frames": frames,
    }


def expand_solar_followup(unit: dict) -> dict:
    """Validate and expand a cross-observatory fixed-prediction solar follow-up manifest."""
    _fields(unit, ("id", "kind", "instrument", "prediction", "frames"), "solar follow-up batch")
    if unit.get("kind") != "solar_followup":
        raise ValueError("Expected solar_followup kind")
    bid = unit["id"]
    instrument = unit["instrument"]
    m = isinstance(bid, str) and SOLAR_FUP_BATCH.fullmatch(bid)
    if not m or instrument not in OBSERVATORY_BY_INSTRUMENT or m.group(1) != instrument:
        raise ValueError("Invalid solar follow-up identifier or instrument")
    pred = unit["prediction"]
    if not isinstance(pred, list) or len(pred) != 6:
        raise ValueError("Invalid solar follow-up prediction tuple")
    p_jd = _number(pred[0], 2450000.0, 2470000.0)
    p_ra = _number(pred[1], 0.0, 360.0)
    p_dec = _number(pred[2], -90.0, 90.0)
    p_east = _number(pred[3], -30000.0, 30000.0)
    p_north = _number(pred[4], -30000.0, 30000.0)
    p_rad = _number(pred[5], 10.0, 7200.0)
    frames = _expand_frames(instrument, unit["frames"], min_frames=6, max_frames=36)
    return {
        "id": bid,
        "kind": "solar_followup",
        "instrument": instrument,
        "observatory": OBSERVATORY_BY_INSTRUMENT[instrument],
        "prediction": {
            "epoch_jd_utc": p_jd,
            "ra_deg": p_ra,
            "dec_deg": p_dec,
            "east_as_h": p_east,
            "north_as_h": p_north,
            "radius_arcsec": p_rad,
        },
        "frames": frames,
    }


def compact_solar(batch: dict) -> dict:
    """Convert an expanded or queue-builder solar batch dict into compact validated wire JSON."""
    if not isinstance(batch, dict):
        raise ValueError("Invalid solar archive batch")
    instrument = str(batch.get("instrument") or "")
    frames = batch.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing solar frames")
    compact_frames = []
    for f in frames:
        if isinstance(f, list) and len(f) == 3:
            compact_frames.append([str(f[0]), float(f[1]), float(f[2])])
        elif isinstance(f, dict):
            compact_frames.append([str(f["key"]), float(f["obsjd"]), float(f.get("exptime", 0.0))])
        else:
            raise ValueError("Invalid solar frame entry")
    unit = {"id": str(batch["id"]), "instrument": instrument, "frames": compact_frames}
    expanded = expand_solar(unit)
    for orig, exp in zip(frames, expanded["frames"]):
        if isinstance(orig, dict) and orig.get("url") and orig["url"] != exp["url"]:
            raise ValueError("Solar archive URL mismatch")
    return unit


def build_solar_report(result: dict, assignment_id: str | UUID, *, followup: bool = False) -> dict:
    """Build and validate a wire-ready science v6 report from solar_survey output."""
    aid = str(UUID(str(assignment_id)))
    cands = list(result.get("candidates") or [])
    unmatched = [
        [float(c["ra_deg"]), float(c["dec_deg"]), float(c["speed_as_h"]), float(c["full_score"])]
        for c in cands if c.get("quality") and c.get("status") == "unmatched"
    ]
    report: dict = {
        "tracks": len(cands),
        "unmatched": len(unmatched),
        "coverage": int(result["coverage"]),
        "shuffled": int(result["quality_shuffled"]),
        "sample": unmatched[:10],
        "science": {
            "version": SOLAR_VERSION,
            "engine": SOLAR_FOLLOWUP if followup else SOLAR_ENGINE,
            "assignment": aid,
            "id": str(result["id"]),
            "instrument": str(result["instrument"]),
            "observatory": str(result["observatory"]),
            "backend": str(result["backend"]),
            "coarse_factor": int(result["coarse_factor"]),
            "n_velocities": int(result["n_velocities"]),
            "grid_hash": str(result["grid_hash"]),
            "hashes": list(result["hashes"]),
            "epoch_start_jd": float(result["epoch_start_jd"]),
            "epoch_end_jd": float(result["epoch_end_jd"]),
            "center_ra_deg": float(result["center_ra_deg"]),
            "center_dec_deg": float(result["center_dec_deg"]),
            "scale_as": float(result["scale_as"]),
            "common_valid_frac": float(result["common_valid_frac"]),
            "star_subtracted": bool(result["star_subtracted"]),
            "raw_shuffled": int(result["raw_shuffled"]),
            "candidates": cands,
        },
    }
    if followup:
        report["followup"] = dict(result["followup"])
    return validate_solar_report(report, len(result["hashes"]), assignment=aid, followup=followup)


def validate_solar_report(
    data: dict,
    frame_count: int,
    *,
    unit: dict | None = None,
    assignment: str | UUID | None = None,
    followup: bool = False,
) -> dict:
    """Strictly validate a bounded science v6 solar comet/asteroid survey report (< 900 KB)."""
    expected_top = {"tracks", "unmatched", "coverage", "shuffled", "sample", "science"}
    if followup:
        expected_top.add("followup")
    _fields(data, expected_top, "solar report")

    tracks_n = _whole(data["tracks"], 0, 64)
    unmatched_n = _whole(data["unmatched"], 0, tracks_n)
    _whole(data["coverage"], 0, 1)
    _whole(data["shuffled"], 0, 1000)

    sample = data["sample"]
    if not isinstance(sample, list) or len(sample) != min(10, unmatched_n):
        raise ValueError("Solar sample count mismatch")
    for pt in sample:
        if not isinstance(pt, list) or len(pt) != 4:
            raise ValueError("Invalid solar sample point")
        _number(pt[0], 0.0, 360.0)
        _number(pt[1], -90.0, 90.0)
        _number(pt[2], 0.0, 30000.0)
        _number(pt[3], -100.0, 1000.0)

    sci = data["science"]
    _fields(sci, SOLAR_SCIENCE_KEYS, "solar science")
    if sci["version"] != SOLAR_VERSION:
        raise ValueError("Expected solar science version 6")
    expected_engine = SOLAR_FOLLOWUP if followup else SOLAR_ENGINE
    if sci["engine"] != expected_engine:
        raise ValueError("Solar engine mismatch")
    try:
        aid_norm = str(UUID(str(sci["assignment"])))
    except ValueError as exc:
        raise ValueError("Invalid solar assignment UUID") from exc
    if assignment is not None and aid_norm != str(UUID(str(assignment))):
        raise ValueError("Solar report assignment UUID mismatch")
    instrument = sci["instrument"]
    if instrument not in OBSERVATORY_BY_INSTRUMENT:
        raise ValueError("Unsupported solar instrument in report")
    if sci["observatory"] != OBSERVATORY_BY_INSTRUMENT[instrument]:
        raise ValueError("Solar observatory mismatch")
    if unit is not None:
        if sci["id"] != unit.get("id") or instrument != unit.get("instrument"):
            raise ValueError("Solar report does not match unit manifest")
    if sci["backend"] not in ("cuda", "cpu"):
        raise ValueError("Invalid solar backend")
    _whole(sci["coarse_factor"], 1, 4)
    _whole(sci["n_velocities"], 0, 200_000)
    if not isinstance(sci["grid_hash"], str) or not GRID_HASH.fullmatch(sci["grid_hash"]):
        raise ValueError("Invalid solar grid hash")
    hashes = sci["hashes"]
    if (
        not isinstance(hashes, list) or len(hashes) != frame_count
        or not all(isinstance(h, str) and SHA256.fullmatch(h) for h in hashes)
        or len(set(hashes)) != frame_count
    ):
        raise ValueError("Invalid solar image SHA-256 fingerprints")
    t0 = _number(sci["epoch_start_jd"], 2450000.0, 2470000.0)
    t1 = _number(sci["epoch_end_jd"], 2450000.0, 2470000.0)
    if t1 <= t0:
        raise ValueError("Invalid solar epoch span")
    _number(sci["center_ra_deg"], 0.0, 360.0)
    _number(sci["center_dec_deg"], -90.0, 90.0)
    _number(sci["scale_as"], 0.5, 1000.0)
    _number(sci["common_valid_frac"], 0.0, 1.0)
    if type(sci["star_subtracted"]) is not bool:
        raise ValueError("Invalid star_subtracted flag")
    _whole(sci["raw_shuffled"], 0, 10000)

    cands = sci["candidates"]
    if not isinstance(cands, list) or len(cands) != tracks_n:
        raise ValueError("Solar candidate count mismatch")
    seen_ids: set[str] = set()
    derived_unmatched: list[list[float]] = []
    for c in cands:
        _fields(c, SOLAR_CANDIDATE_KEYS, "solar candidate")
        cid = c["id"]
        if not isinstance(cid, str) or not SOLAR_CAND_ID.fullmatch(cid) or cid in seen_ids:
            raise ValueError("Invalid or duplicate solar candidate ID")
        seen_ids.add(cid)
        _number(c["epoch_jd_utc"], 2450000.0, 2470000.0)
        _number(c["ra_deg"], 0.0, 360.0)
        _number(c["dec_deg"], -90.0, 90.0)
        _number(c["east_as_h"], -30000.0, 30000.0)
        _number(c["north_as_h"], -30000.0, 30000.0)
        _number(c["speed_as_h"], 0.0, 30000.0)
        _number(c["x_px"], -100.0, 10000.0)
        _number(c["y_px"], -100.0, 10000.0)
        _number(c["vx_px_h"], -10000.0, 10000.0)
        _number(c["vy_px_h"], -10000.0, 10000.0)
        _number(c["gravity_alpha"], 0.0, 3.0)
        _number(c["r_rsun"], 0.0, 600.0)
        _number(c["pa_deg"], 0.0, 360.0)
        _number(c["vr_rsun_h"], -50.0, 50.0)
        _number(c["vt_rsun_h"], -50.0, 50.0)
        _whole(c["n_used"], 1, frame_count)
        _whole(c["support_n"], 0, frame_count)
        _number(c["full_score"], -100.0, 1000.0)
        _number(c["train_score"], -100.0, 1000.0)
        _number(c["held_score"], -100.0, 1000.0)
        _number(c["lbo_score"], -100.0, 1000.0)
        _number(c["odd_score"], -100.0, 1000.0)
        _number(c["even_score"], -100.0, 1000.0)
        _number(c["rim_ratio"], -50.0, 50.0)
        _number(c["fwhm_px"], 0.0, 100.0)
        _whole(c["controls_tested"], 0, 5000)
        _whole(c["controls_as_strong"], 0, c["controls_tested"])
        _number(c["max_control_score"], -100.0, 1000.0)
        if c["object_class"] not in SOLAR_OBJECT_CLASSES:
            raise ValueError("Invalid solar object_class")
        if c["status"] not in SOLAR_STATUSES:
            raise ValueError("Invalid solar screening status")
        name = c["name"]
        if not isinstance(name, str) or not name.isprintable() or len(name) > 128:
            raise ValueError("Invalid solar candidate name")
        if type(c["quality"]) is not bool:
            raise ValueError("Invalid solar quality flag")
        pts = c["points"]
        if not isinstance(pts, list) or not 3 <= len(pts) <= frame_count:
            raise ValueError("Invalid solar astrometric points")
        prev = -1
        for pt in pts:
            if not isinstance(pt, list) or len(pt) != 7 or type(pt[0]) is not int or not prev < pt[0] < frame_count:
                raise ValueError("Invalid solar point frame index")
            prev = pt[0]
            _number(pt[1], 0.0, 360.0)
            _number(pt[2], -90.0, 90.0)
            _number(pt[3], -100.0, 10000.0)
            _number(pt[4], -100.0, 10000.0)
            _number(pt[5], -1000.0, 10000.0)
            if type(pt[6]) is not bool:
                raise ValueError("Invalid solar point held flag")
        if c["quality"] and c["status"] == "unmatched":
            derived_unmatched.append([
                float(c["ra_deg"]), float(c["dec_deg"]),
                float(c["speed_as_h"]), float(c["full_score"]),
            ])

    if len(derived_unmatched) != unmatched_n or derived_unmatched[:10] != sample:
        raise ValueError("Solar summary does not match quality unmatched candidates")

    if followup:
        fup = data["followup"]
        _fields(fup, SOLAR_FOLLOWUP_KEYS, "solar follow-up")
        if type(fup["supported"]) is not bool or type(fup["in_bounds"]) is not bool:
            raise ValueError("Invalid solar follow-up boolean flag")
        _number(fup["predicted_ra_deg"], 0.0, 360.0)
        _number(fup["predicted_dec_deg"], -90.0, 90.0)
        _number(fup["offset_arcsec"], 0.0, 100000.0)
        _number(fup["full_score"], -100.0, 1000.0)
        _number(fup["held_score"], -100.0, 1000.0)
        _whole(fup["controls_as_strong"], 0, 5000)

    if len(json.dumps(data, allow_nan=False)) > MAX_REPORT_BYTES:
        raise ValueError("Solar scientific payload too large")
    return data
