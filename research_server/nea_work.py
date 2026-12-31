"""Shared NEA campaign manifest & report codec. Rebuilds archive URLs from validated IDs."""
from __future__ import annotations

import base64
from datetime import datetime, timedelta
import hashlib
import json
import math
import re
from uuid import UUID
import zlib

if __package__:
    from . import oc_work, solar_work, tess_work, ztf_work
else:
    import oc_work
    import solar_work
    import tess_work
    import ztf_work

NEA_ENGINE = "cast-nea-track-v1"
NEA_FOLLOWUP = "cast-nea-followup-v1"
TESS_ENGINE = tess_work.TESS_ENGINE
EB_ENGINE = tess_work.EB_ENGINE
TESS_FOLLOWUP = tess_work.TESS_FOLLOWUP
OC_ENGINE = oc_work.OC_ENGINE
OC_FOLLOWUP = oc_work.OC_FOLLOWUP
SOLAR_ENGINE = solar_work.SOLAR_ENGINE
SOLAR_FOLLOWUP = solar_work.SOLAR_FOLLOWUP
SURVEY_ENGINES = (ztf_work.ENGINE, NEA_ENGINE, *tess_work.TESS_SURVEYS, OC_ENGINE, SOLAR_ENGINE)
FOLLOWUP_ENGINES = (ztf_work.RECOVERY, NEA_FOLLOWUP, TESS_FOLLOWUP, OC_FOLLOWUP, SOLAR_FOLLOWUP)
ALL_ENGINES = (*SURVEY_ENGINES, *FOLLOWUP_ENGINES)
ASTEROID_ENGINES = (ztf_work.ENGINE, ztf_work.RECOVERY, NEA_ENGINE, NEA_FOLLOWUP)

# Changing a reduction default requires a new profile and a matching replay path.
REPLAY_PROFILES = {
    ztf_work.ENGINE: dict(profile="ztf-v2-line-filter-1", threshold=3.5, peak_limit=3400, match_arcsec=3,
                          min_motion_as_h=4, max_motion_as_h=115, shuffle_seed="first_filefracday"),
    ztf_work.RECOVERY: dict(profile="split-stack-v1", threshold=3.1, peak_limit=250, match_arcsec=3,
                            min_frames=5, min_motion_px_h=4, max_motion_px_h=100, max_rms=.65),
    NEA_ENGINE: dict(profile="nea-blind-v1"),
    NEA_FOLLOWUP: dict(profile="nea-prediction-v1"),
}
_COLUMNS = ("name", "ra_deg", "dec_deg", "magnitude", "error_arcsec",
            "dra_cosdec_arcsec_per_hour", "ddec_arcsec_per_hour")
_MAX_CATALOG = 8_000_000


def report_digest(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_replay(engine, assignment, unit, catalog, worker_version):
    """Only serialize scientific inputs. Never copy errors, tickets, URLs or request parameters."""
    snapshot = None
    if catalog is not None:
        field = catalog["field"]
        queries = [[q["epoch_utc"], q["ok"], [[p[k] for k in _COLUMNS] for p in q["predictions"]]]
                   for q in catalog["queries"]]
        snapshot = [field["observatory_code"], field["center_ra_deg"], field["center_dec_deg"],
                    field["radius_deg"], queries]
    raw = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > _MAX_CATALOG:
        raise ValueError("Catalog exceeds replay limit")
    return dict(version=1, engine=engine, assignment=str(assignment), manifest=unit, worker_version=worker_version,
                settings=REPLAY_PROFILES[engine].copy(), skybot=base64.b64encode(zlib.compress(raw)).decode("ascii"),
                sha256=hashlib.sha256(raw).hexdigest())


def replay_catalog(report, unit, engine, assignment):
    """Restore immutable screening inputs from the original, pre-review report."""
    try:
        return _decode_replay(report, unit, engine, assignment)
    except (TypeError, AttributeError, IndexError, KeyError, RecursionError, OverflowError, zlib.error) as exc:
        raise ValueError("Malformed asteroid replay") from exc


def _decode_replay(report, unit, engine, assignment):
    replay = report["replay"]
    if (engine not in ASTEROID_ENGINES or not isinstance(replay, dict)
            or set(replay) != {"version", "worker_version", "engine", "assignment", "manifest", "settings",
                               "skybot", "sha256"}
            or type(replay["version"]) is not int or replay["version"] != 1
            or not re.fullmatch(r"[0-9][0-9A-Za-z.+-]{0,39}", replay["worker_version"])
            or replay["assignment"] != str(UUID(str(assignment))) or replay["engine"] != engine
            or replay["manifest"] != unit or replay["settings"] != REPLAY_PROFILES[engine]
            or not isinstance(replay["skybot"], str) or len(replay["skybot"]) > 990_000):
        raise ValueError("Wrong asteroid replay assignment or reduction")
    nea = engine in (NEA_ENGINE, NEA_FOLLOWUP)
    batch = expand_nea(unit) if nea else ztf_work.expand(unit)
    if (engine == NEA_FOLLOWUP) != is_nea_followup(unit) or (engine == ztf_work.RECOVERY) != ("station" in unit):
        raise ValueError("Wrong asteroid replay manifest")
    stream = zlib.decompressobj()
    raw = stream.decompress(base64.b64decode(replay["skybot"], validate=True), _MAX_CATALOG + 1)
    if (not stream.eof or stream.unused_data or len(raw) > _MAX_CATALOG
            or hashlib.sha256(raw).hexdigest() != replay["sha256"]):
        raise ValueError("Invalid catalog size or checksum")
    snapshot = json.loads(raw)
    if snapshot is None and engine == ztf_work.RECOVERY and not report["tracks"] and not report["coverage"]:
        return None  # No tracks, so the recovery did not run a catalog query.
    if not isinstance(snapshot, list) or len(snapshot) != 5:
        raise ValueError("Missing catalog")
    observer, ra, dec, radius, queries = snapshot
    frames = batch["frames"]
    epochs = [f["obsjd"] + f["exptime"] / 172800 for f in frames]
    if nea:
        epochs = [(epochs[0] + epochs[-1]) / 2]
    elif (ra, dec, radius) != (batch["ra"], batch["dec"], .70):
        raise ValueError("Wrong ZTF cone")
    if observer != batch["observer"] or not isinstance(queries, list) or len(queries) != len(epochs):
        raise ValueError("Wrong catalog observer or epoch count")
    field = dict(observatory_code=observer, center_ra_deg=_number(ra, 0, 360),
                 center_dec_deg=_number(dec, -90, 90), radius_deg=_number(radius, .35, 1.5), padding_arcsec=120.)
    restored = []
    for query, expected in zip(queries, epochs):
        if not isinstance(query, list) or len(query) != 3:
            raise ValueError("Invalid catalog query")
        stamp, ok, rows = query
        epoch = datetime.fromisoformat(stamp)
        if (epoch.utcoffset() != timedelta(0) or stamp != epoch.isoformat()
                or abs(epoch.timestamp() - (expected-2440587.5)*86400) > (3 if nea else .002)
                or type(ok) is not bool or not isinstance(rows, list) or bool(rows) != ok):
            raise ValueError("Invalid catalog epoch or coverage")
        predictions, names = [], set()
        for values in rows:
            if not isinstance(values, list) or len(values) != len(_COLUMNS):
                raise ValueError("Invalid SkyBoT row")
            name, x, y, mag, err, dx, dy = values
            if not isinstance(name, str) or not 0 < len(name) <= 128 or not name.isprintable() or name in names:
                raise ValueError("Invalid SkyBoT identity")
            names.add(name)
            _number(x, 0, 360)
            _number(y, -90, 90)
            for v in (mag, err, dx, dy):
                if v is not None:
                    _number(v, -1e10, 1e10)
            if err is not None and err < 0:
                raise ValueError("Invalid catalog error")
            predictions.append(dict(zip(_COLUMNS, values)))
        restored.append(dict(epoch_utc=stamp, ok=ok, predictions=predictions))
    if sum(q["ok"] for q in restored) != report["coverage"]:
        raise ValueError("Catalog coverage differs from original report")
    data = dict(schema="cast.skybot.v2", field=field, queries=restored)
    return dict(data, tracks={}, catalog_sha256=report_digest(data))

NOIRLAB = "https://astroarchive.noirlab.edu/api/retrieve/"
DECAM_BATCH = re.compile(r"decam_([0-9]{5,9})_([0-9]{5,9})_([ns][0-9]{1,2})")
ZTF_NEA_BATCH = re.compile(r"ztf_([0-9]{8})_[a-z0-9_]{4,80}")
NEA_FUP_BATCH = re.compile(r"neafup_(I41|W84)_([0-9]{8})_[0-9a-f]{32}")
DECAM_CHIP = re.compile(r"^[NS][0-9]{1,2}$")
DECAM_BANDS = ("g", "r", "i", "z", "VR", "Y", "w", "u")
ZTF_BANDS = ("zg", "zr", "zi")


def _number(x, low, high):
    if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError("Invalid numeric field")
    return x


def is_nea_manifest(unit) -> bool:
    return isinstance(unit, dict) and (unit.get("observer") in ("W84", "I41") or unit.get("kind") == "nea_followup")


def is_nea_followup(unit) -> bool:
    return isinstance(unit, dict) and unit.get("kind") == "nea_followup"


def expand_nea(unit: dict) -> dict:
    """Reconstruct validated IRSA or single-HDU NOIRLab URLs from compact NEA instructions."""
    if not isinstance(unit, dict):
        raise ValueError("Invalid NEA batch")
    if unit.get("kind") == "nea_followup":
        return expand_nea_followup(unit)
    observer = unit.get("observer")
    if observer == "W84":
        return _expand_decam(unit)
    if observer == "I41":
        return _expand_ztf_nea(unit)
    raise ValueError("Unsupported NEA observer")


def _expand_decam(unit: dict) -> dict:
    if set(unit) != {"id", "observer", "chip", "band", "ra", "dec", "frames"}:
        raise ValueError("Invalid DECam NEA batch fields")
    bid = unit["id"]
    chip = unit["chip"]
    band = unit["band"]
    frames = unit["frames"]
    m = isinstance(bid, str) and DECAM_BATCH.fullmatch(bid)
    if not m or not isinstance(chip, str) or not DECAM_CHIP.fullmatch(chip) or chip.lower() != m[3]:
        raise ValueError("Invalid DECam batch identifier or chip")
    if band not in DECAM_BANDS:
        raise ValueError("Invalid DECam filter band")
    if not isinstance(frames, list) or not 6 <= len(frames) <= 24:
        raise ValueError("Expected 6 to 24 DECam frames")
    out = dict(
        id=bid, observer="W84", chip=chip, band=band,
        ra=_number(unit["ra"], 0, 360), dec=_number(unit["dec"], -90, 90), frames=[],
    )
    seen = set()
    first_jd = last_jd = None
    for f in frames:
        if not isinstance(f, list) or len(f) != 6:
            raise ValueError("Invalid DECam frame tuple")
        md5, hdu_idx, expnum, obsjd, exptime, seeing = f
        if not isinstance(md5, str) or not re.fullmatch("[0-9a-f]{32}", md5):
            raise ValueError("Invalid DECam archive md5")
        if type(hdu_idx) is not int or not 1 <= hdu_idx <= 70:
            raise ValueError("Invalid DECam HDU index")
        if type(expnum) is not int or not 1 <= expnum <= 999_999_999:
            raise ValueError("Invalid DECam exposure number")
        _number(obsjd, 2456000.0, 2465000.0)
        _number(exptime, 5.0, 600.0)
        _number(seeing, 0.5, 16.0)
        key = (md5, hdu_idx)
        if key in seen:
            raise ValueError("Duplicate DECam frame")
        seen.add(key)
        if last_jd is not None and obsjd <= last_jd:
            raise ValueError("DECam frames must be strictly increasing in time")
        if first_jd is None:
            first_jd = obsjd
        elif obsjd - first_jd > 0.30:
            raise ValueError("DECam sequence exceeds single-night span")
        last_jd = obsjd
        url = f"{NOIRLAB}{md5}/?hdus=0,{hdu_idx}"
        out["frames"].append(dict(
            md5sum=md5, idx=hdu_idx, expnum=expnum, chip=chip, band=band,
            obsjd=obsjd, exptime=exptime, seeing=seeing, url=url,
        ))
    return out


def _expand_ztf_nea(unit: dict) -> dict:
    if set(unit) != {"id", "observer", "ra", "dec", "frames"}:
        raise ValueError("Invalid ZTF NEA batch fields")
    bid = unit["id"]
    frames = unit["frames"]
    m = isinstance(bid, str) and ZTF_NEA_BATCH.fullmatch(bid)
    if not m or not isinstance(frames, list) or not 6 <= len(frames) <= 24:
        raise ValueError("Expected 6 to 24 ZTF NEA frames")
    day = m[1]
    jd0 = datetime.strptime(day, "%Y%m%d").toordinal() + 1721424.5
    out = dict(
        id=bid, observer="I41",
        ra=_number(unit["ra"], 0, 360), dec=_number(unit["dec"], -90, 90), frames=[],
    )
    seen = set()
    last_jd = 0.0
    for f in frames:
        if not isinstance(f, list) or len(f) != 8:
            raise ValueError("Invalid ZTF NEA frame tuple")
        stamp, field, band, ccd, qid, obsjd, exptime, seeing = f
        if not isinstance(stamp, str) or not re.fullmatch(r"[0-9]{14}", stamp):
            raise ValueError("Invalid ZTF filefracday")
        if type(field) is not int or not 1 <= field <= 999999:
            raise ValueError("Invalid ZTF field")
        if band not in ZTF_BANDS:
            raise ValueError("Invalid ZTF band")
        if type(ccd) is not int or not 1 <= ccd <= 16 or type(qid) is not int or not 1 <= qid <= 4:
            raise ValueError("Invalid ZTF detector")
        _number(obsjd, jd0 - 0.5, jd0 + 1.5)
        _number(exptime, 1.0, 600.0)
        _number(seeing, 0.1, 20.0)
        fday = stamp[:8]
        fjd = datetime.strptime(fday, "%Y%m%d").toordinal() + 1721424.5
        if abs(obsjd - fjd - int(stamp[8:]) / 1e6) > 0.002 or obsjd <= last_jd:
            raise ValueError("Invalid ZTF timestamp or ordering")
        key = (stamp, field, band, ccd, qid)
        if key in seen:
            raise ValueError("Duplicate ZTF frame")
        seen.add(key)
        last_jd = obsjd
        frac = stamp[8:]
        fname = f"ztf_{stamp}_{field:06d}_{band}_c{ccd:02d}_o_q{qid}_sciimg.fits"
        url = f"{ztf_work.PRODUCTS}{fday[:4]}/{fday[4:]}/{frac}/{fname}"
        out["frames"].append(dict(
            filefracday=stamp, field=field, filtercode=band, ccdid=ccd, qid=qid,
            obsjd=obsjd, exptime=exptime, seeing=seeing, url=url,
        ))
    return out


def expand_nea_followup(unit: dict) -> dict:
    """Reconstruct single-chip DECam or ZTF cutout URLs for NEA fixed-prediction follow-up."""
    if not isinstance(unit, dict) or set(unit) != {"id", "kind", "observer", "chip", "band", "frames"}:
        raise ValueError("Invalid NEA follow-up unit")
    bid = unit["id"]
    station = unit["observer"]
    m = isinstance(bid, str) and NEA_FUP_BATCH.fullmatch(bid)
    frames = unit["frames"]
    if not m or m[1] != station or not isinstance(frames, list) or not 6 <= len(frames) <= 16:
        raise ValueError("Invalid NEA follow-up batch")
    chip = unit["chip"]
    band = unit["band"]
    if station == "W84":
        if not isinstance(chip, str) or not DECAM_CHIP.fullmatch(chip) or band not in DECAM_BANDS:
            raise ValueError("Invalid DECam follow-up chip or band")
    else:
        if chip != "" or band not in ZTF_BANDS:
            raise ValueError("Invalid ZTF follow-up metadata")
    jd0 = datetime.strptime(m[2], "%Y%m%d").toordinal() + 1721424.5
    rows, seen = [], set()
    for f in frames:
        if not isinstance(f, list) or len(f) != 9:
            raise ValueError("Invalid NEA follow-up frame")
        key, aux, expnum, obsjd, exptime, seeing, ra, dec, radius = f
        if not isinstance(key, str):
            raise ValueError("Invalid exposure key")
        _number(obsjd, jd0 - 0.5, jd0 + 1.5)
        _number(exptime, 1.0, 600.0)
        _number(seeing, 0.1, 16.0)
        _number(ra, 0.0, 360.0)
        _number(dec, -90.0, 90.0)
        _number(radius, 0.0, 600.0)
        if key in seen or (rows and obsjd <= rows[-1]["obsjd"]):
            raise ValueError("Duplicate or unordered follow-up frame")
        seen.add(key)
        if station == "W84":
            if not re.fullmatch("[0-9a-f]{32}", key) or type(aux) is not int or not 1 <= aux <= 70:
                raise ValueError("Invalid DECam follow-up exposure")
            if type(expnum) is not int or not 1 <= expnum <= 999_999_999:
                raise ValueError("Invalid DECam exposure number")
            url = f"{NOIRLAB}{key}/?hdus=0,{aux}"
            rows.append(dict(
                md5sum=key, idx=aux, expnum=expnum, chip=chip, band=band,
                obsjd=obsjd, exptime=exptime, seeing=seeing, url=url,
                prediction=dict(ra=ra, dec=dec, radius_arcsec=radius),
            ))
        else:
            z = re.fullmatch(r"([0-9]{14})_([0-9]{6})_(z[gri])_(c(?:0[1-9]|1[0-6]))_(q[1-4])", key)
            if not z or aux != 0 or expnum != 0:
                raise ValueError("Invalid ZTF follow-up exposure")
            stamp, field, fband, ccd, quad = z.groups()
            url = (
                f"{ztf_work.PRODUCTS}{stamp[:4]}/{stamp[4:8]}/{stamp[8:]}/"
                f"ztf_{stamp}_{field}_{fband}_{ccd}_o_{quad}_sciimg.fits"
            )
            rows.append(dict(
                filefracday=stamp, obsjd=obsjd, exptime=exptime, seeing=seeing, url=url,
                prediction=dict(ra=ra, dec=dec, radius_arcsec=radius),
            ))
    mid = rows[len(rows) // 2]["prediction"]
    return dict(id=bid, kind="nea_followup", observer=station, chip=chip, band=band,
                ra=mid["ra"], dec=mid["dec"], frames=rows)


def compact_nea(batch: dict) -> dict:
    """Convert a local DECam or ZTF NEA archive JSON entry into compact validated instructions."""
    if not isinstance(batch, dict):
        raise ValueError("Invalid NEA archive entry")
    observer = batch.get("observer")
    frames = batch.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing frames")
    if observer == "W84":
        chip = batch.get("chip") or frames[0].get("chip")
        band = batch.get("band") or frames[0].get("band")
        compact_frames = []
        for f in frames:
            exp = float(f.get("exptime", f.get("exposure")))
            if "obsjd" in f:
                obsjd = float(f["obsjd"])
            elif "utc" in f:
                dt = datetime.fromisoformat(str(f["utc"]).replace("Z", "+00:00"))
                obsjd = 2440587.5 + dt.timestamp() / 86400.0 - exp / 172800.0
            else:
                raise ValueError("Missing DECam timestamp")
            seeing = float(f.get("seeing", f.get("fwhm", 4.0)))
            compact_frames.append([
                str(f["md5sum"]), int(f["idx"]), int(f.get("expnum", f.get("EXPNUM"))),
                obsjd, exp, seeing,
            ])
        unit = dict(
            id=str(batch["id"]), observer="W84", chip=str(chip), band=str(band),
            ra=float(batch["ra"]), dec=float(batch["dec"]), frames=compact_frames,
        )
        actual = expand_nea(unit)
        if any(a.get("url") != b["url"] for a, b in zip(frames, actual["frames"])):
            raise ValueError("Expected original NOIRLab single-HDU DECam URLs")
        return unit
    if observer == "I41":
        compact_frames = [
            [
                str(f["filefracday"]), int(f["field"]), str(f["filtercode"]),
                int(f["ccdid"]), int(f["qid"]), float(f["obsjd"]),
                float(f["exptime"]), float(f["seeing"]),
            ]
            for f in frames
        ]
        unit = dict(
            id=str(batch["id"]), observer="I41",
            ra=float(batch["ra"]), dec=float(batch["dec"]), frames=compact_frames,
        )
        actual = expand_nea(unit)
        if any(a.get("url") != b["url"] for a, b in zip(frames, actual["frames"])):
            raise ValueError("Expected original IRSA ZTF science image URLs")
        return unit
    raise ValueError("Expected W84 (DECam) or I41 (ZTF) NEA archive batch")


def validate_nea_report(data: dict, frame_count: int, *, followup: bool = False) -> dict:
    """Validate bounded NEA science v2 report (< 990 KB)."""
    keys = {"tracks", "unmatched", "coverage", "shuffled", "sample", "science"}
    if followup:
        keys.add("followup")
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("Invalid NEA report fields")
    for k in ("tracks", "unmatched", "coverage", "shuffled"):
        if type(data[k]) is not int or not 0 <= data[k] <= 1_000_000:
            raise ValueError("Invalid NEA summary count")
    if data["unmatched"] > data["tracks"] or data["coverage"] > max(1, frame_count):
        raise ValueError("Inconsistent NEA counts")
    sample = data["sample"]
    if not isinstance(sample, list) or len(sample) != min(10, data["unmatched"]):
        raise ValueError("Missing NEA candidate sample")
    for pt in sample:
        if not isinstance(pt, list) or len(pt) != 4:
            raise ValueError("Invalid NEA sample point")
        for val, bounds in zip(pt, ((0, 360), (-90, 90), (0, 20000), (-100, 10000))):
            _number(val, *bounds)

    sci = data["science"]
    expected_sci = {"version", "engine", "backend", "gpu_arch", "hashes", "registration", "passes", "tracks", "raw_shuffled"}
    if not isinstance(sci, dict) or set(sci) != expected_sci:
        raise ValueError("Invalid NEA science payload fields")
    if sci["version"] != 2 or sci["engine"] != (NEA_FOLLOWUP if followup else NEA_ENGINE):
        raise ValueError("Unsupported NEA science version or engine")
    if sci["backend"] not in ("cuda", "cpu"):
        raise ValueError("Invalid NEA backend")
    if not isinstance(sci["gpu_arch"], str) or not re.fullmatch(r"|sm_[0-9]{2,3}", sci["gpu_arch"]):
        raise ValueError("Invalid GPU architecture tag")
    if type(sci["raw_shuffled"]) is not int or not 0 <= sci["raw_shuffled"] <= 100_000:
        raise ValueError("Invalid raw shuffled count")
    hashes = sci["hashes"]
    if (
        not isinstance(hashes, list) or len(hashes) != frame_count
        or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
        or len(set(hashes)) != frame_count
    ):
        raise ValueError("Invalid NEA image fingerprints")
    reg = sci["registration"]
    if not isinstance(reg, dict) or set(reg) != {"common_valid_frac", "ref_stars", "max_holdout_median_px", "max_wcs_interp_px"}:
        raise ValueError("Invalid registration summary")
    _number(reg["common_valid_frac"], 0.0, 1.0)
    if type(reg["ref_stars"]) is not int or not 0 <= reg["ref_stars"] <= 100_000:
        raise ValueError("Invalid reference star count")
    _number(reg["max_holdout_median_px"], 0.0, 20.0)
    _number(reg["max_wcs_interp_px"], 0.0, 5.0)

    passes = sci["passes"]
    if not isinstance(passes, list) or not 1 <= len(passes) <= 8:
        raise ValueError("Invalid speed-band pass list")
    pass_keys = {
        "band_index", "bin", "min_rate", "max_rate", "grid_hash", "trials",
        "n_raw", "capped", "n_validated", "n_null_raw", "n_null_validated", "n_null_quality", "elapsed_s",
    }
    for idx, p in enumerate(passes):
        if not isinstance(p, dict) or set(p) != pass_keys:
            raise ValueError("Invalid pass summary")
        if p["band_index"] != idx or type(p["bin"]) is not int or not 1 <= p["bin"] <= 16:
            raise ValueError("Invalid pass index or binning")
        if type(p["min_rate"]) is not int or type(p["max_rate"]) is not int or not 0 <= p["min_rate"] <= p["max_rate"] <= 20000:
            raise ValueError("Invalid pass rate bounds")
        if not isinstance(p["grid_hash"], str) or not re.fullmatch("[0-9a-f]{64}", p["grid_hash"]):
            raise ValueError("Invalid pass grid hash")
        if type(p["capped"]) is not bool:
            raise ValueError("Invalid pass capped flag")
        for ck in ("trials", "n_raw", "n_validated", "n_null_raw", "n_null_validated", "n_null_quality"):
            if type(p[ck]) is not int or p[ck] < 0:
                raise ValueError("Invalid pass count")
        _number(p["elapsed_s"], 0.0, 7200.0)

    tracks = sci["tracks"]
    if not isinstance(tracks, list) or len(tracks) != data["tracks"] or len(tracks) > 256:
        raise ValueError("Invalid NEA track count")
    track_keys = {
        "id", "band_index", "status", "name", "quality", "quality_reasons",
        "epoch_jd_utc", "ra_deg", "dec_deg", "east_as_h", "north_as_h", "speed_as_h",
        "train_score", "held_score", "held_rank", "comparisons", "support", "held_support",
        "rim_ratio", "points",
    }
    ids, unmatched = set(), []
    for t in tracks:
        if not isinstance(t, dict) or set(t) != track_keys:
            raise ValueError("Invalid NEA track")
        tid = t["id"]
        if not isinstance(tid, str) or not re.fullmatch(r"nea-[0-9]{3,6}", tid) or tid in ids:
            raise ValueError("Invalid NEA track ID")
        ids.add(tid)
        if type(t["band_index"]) is not int or not 0 <= t["band_index"] < len(passes):
            raise ValueError("Invalid track band index")
        if t["status"] not in ("unmatched", "possible", "known", "unverified"):
            raise ValueError("Invalid screening status")
        name = t["name"]
        if not isinstance(name, str) or not name.isprintable() or len(name) > 128 or (bool(name) != (t["status"] in ("known", "possible"))):
            raise ValueError("Invalid catalog designation")
        if type(t["quality"]) is not bool or not isinstance(t["quality_reasons"], list) or len(t["quality_reasons"]) > 8:
            raise ValueError("Invalid quality diagnostics")
        if not all(isinstance(r, str) and len(r) <= 48 and r.isprintable() for r in t["quality_reasons"]):
            raise ValueError("Invalid quality reason")
        _number(t["epoch_jd_utc"], 2456000.0, 2465000.0)
        _number(t["ra_deg"], 0.0, 360.0)
        _number(t["dec_deg"], -90.0, 90.0)
        _number(t["east_as_h"], -20000.0, 20000.0)
        _number(t["north_as_h"], -20000.0, 20000.0)
        _number(t["speed_as_h"], 0.0, 20000.0)
        _number(t["train_score"], -100.0, 10000.0)
        _number(t["held_score"], -100.0, 10000.0)
        if type(t["held_rank"]) is not int or not 1 <= t["held_rank"] <= 10000:
            raise ValueError("Invalid held rank")
        if type(t["comparisons"]) is not int or not 0 <= t["comparisons"] <= 10000:
            raise ValueError("Invalid comparison count")
        if type(t["support"]) is not int or not 0 <= t["support"] <= frame_count:
            raise ValueError("Invalid support count")
        if type(t["held_support"]) is not int or not 0 <= t["held_support"] <= frame_count:
            raise ValueError("Invalid held support count")
        _number(t["rim_ratio"], -50.0, 50.0)
        pts = t["points"]
        if not isinstance(pts, list) or not 3 <= len(pts) <= frame_count:
            raise ValueError("Invalid track point count")
        prev = -1
        for pt in pts:
            if not isinstance(pt, list) or len(pt) != 7 or type(pt[0]) is not int or not prev < pt[0] < frame_count:
                raise ValueError("Invalid track frame index")
            prev = pt[0]
            for val, bounds in zip(pt[1:6], ((0, 360), (-90, 90), (-1000, 10000), (-1000, 10000), (-1e6, 1e6))):
                _number(val, *bounds)
            if type(pt[6]) is not bool:
                raise ValueError("Invalid held flag on point")
        if t["quality"] and t["status"] == "unmatched":
            unmatched.append([t["ra_deg"], t["dec_deg"], t["speed_as_h"], t["held_score"]])
    if len(unmatched) != data["unmatched"] or unmatched[:10] != sample:
        raise ValueError("NEA summary does not match quality unmatched tracks")

    if followup:
        fup = data["followup"]
        if not isinstance(fup, dict) or set(fup) != {
            "train_score", "held_score", "held_rank", "train_positive", "held_positive", "supported"
        }:
            raise ValueError("Invalid NEA follow-up evidence")
        _number(fup["train_score"], -100.0, 10000.0)
        _number(fup["held_score"], -100.0, 10000.0)
        if type(fup["held_rank"]) is not int or not 1 <= fup["held_rank"] <= 10000:
            raise ValueError("Invalid follow-up rank")
        if type(fup["train_positive"]) is not int or type(fup["held_positive"]) is not int:
            raise ValueError("Invalid follow-up positive counts")
        if type(fup["supported"]) is not bool:
            raise ValueError("Invalid follow-up supported flag")

    if len(json.dumps(data, allow_nan=False)) > 990_000:
        raise ValueError("NEA scientific payload too large")
    return data


def expand_any(unit: dict, engine: str | None = None) -> dict:
    if engine == SOLAR_ENGINE and solar_work.is_solar_followup(unit):
        raise ValueError("Solar survey requires a survey batch")
    if engine == SOLAR_FOLLOWUP and not solar_work.is_solar_followup(unit):
        raise ValueError("Solar follow-up requires a follow-up batch")
    if engine in solar_work.SOLAR_ENGINES or solar_work.is_solar_manifest(unit):
        return solar_work.expand_solar(unit)
    if engine == OC_ENGINE and oc_work.is_oc_followup(unit):
        raise ValueError("O-C survey requires a survey batch")
    if engine == OC_FOLLOWUP and not oc_work.is_oc_followup(unit):
        raise ValueError("O-C follow-up requires a follow-up batch")
    if engine in oc_work.OC_ENGINES or oc_work.is_oc_manifest(unit):
        return oc_work.expand_oc(unit)
    if engine == EB_ENGINE and tess_work.is_tess_followup(unit):
        raise ValueError("Binary Star Survey requires a survey tile")
    if engine in (*tess_work.TESS_SURVEYS, TESS_FOLLOWUP) or tess_work.is_tess_manifest(unit):
        return tess_work.expand_tess(unit)
    if engine in (NEA_ENGINE, NEA_FOLLOWUP) or is_nea_manifest(unit):
        return expand_nea(unit)
    return ztf_work.expand(unit)


def compact_any(batch: dict, engine: str | None = None) -> dict:
    if engine == SOLAR_ENGINE or solar_work.is_solar_manifest(batch):
        return solar_work.compact_solar(batch)
    if engine == OC_ENGINE or oc_work.is_oc_manifest(batch):
        return oc_work.compact_oc(batch)
    if engine in tess_work.TESS_SURVEYS or tess_work.is_tess_manifest(batch):
        return tess_work.compact_tess(batch)
    if engine == NEA_ENGINE:
        return compact_nea(batch)
    if engine == ztf_work.ENGINE:
        return ztf_work.compact(batch)
    if isinstance(batch, dict) and batch.get("observer") == "W84":
        return compact_nea(batch)
    return ztf_work.compact(batch)


def validate_any_report(data: dict, frame_count: int, *, engine: str, science: bool = False,
                        unit=None, assignment=None) -> dict:
    if isinstance(data, dict) and "replay" in data:
        if (engine not in ASTEROID_ENGINES or (not science and engine in (ztf_work.ENGINE, ztf_work.RECOVERY))
                or not isinstance(unit, dict)
                or frame_count != len(unit.get("frames", ())) or len(json.dumps(data, allow_nan=False)) > 990_000):
            raise ValueError("Unexpected or oversized replay")
        original = data.copy()
        original.pop("replay")
        validate_any_report(original, frame_count, engine=engine, science=True, unit=unit, assignment=assignment)
        replay_catalog(data, unit, engine, assignment)
        return data
    if engine in solar_work.SOLAR_ENGINES:
        return solar_work.validate_solar_report(
            data, frame_count, unit=unit, assignment=assignment, followup=(engine == SOLAR_FOLLOWUP)
        )
    if engine in oc_work.OC_ENGINES:
        return oc_work.validate_oc_report(data, unit, assignment, followup=(engine == OC_FOLLOWUP))
    if engine == EB_ENGINE:
        return tess_work.validate_eb_report(data, unit, assignment)
    if engine in (TESS_ENGINE, TESS_FOLLOWUP):
        return tess_work.validate_tess_report(data, frame_count, followup=(engine == TESS_FOLLOWUP))
    if engine in (NEA_ENGINE, NEA_FOLLOWUP):
        return validate_nea_report(data, frame_count, followup=(engine == NEA_FOLLOWUP))
    return ztf_work.validate_report(data, frame_count, science=science, recovery=(engine == ztf_work.RECOVERY))
