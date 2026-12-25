"""Distributed Variable-Star O-C Survey worker engine (cast-oc-survey-v1, science v5).

Honors ``discovery_results/oc_survey/OC_WIRE_CONTRACT.md`` and combines offline
multi-archive photometry (TESS, AAVSO, ZTF) and historical BAV timing records
on a strictly homogenized ``BJD_TDB`` time scale.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
import hashlib
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Callable, Mapping, Sequence
from uuid import UUID

import numpy as np

from photometry_app.core import barycentric_time, oc_advanced, oc_methods, oc_models, oc_stochastic

try:
    from research_server import oc_work
except ImportError:  # pragma: no cover - fallback when research_server is on sys.path
    import oc_work  # type: ignore[no-redef]


PIPELINE_VERSION = oc_work.OC_ENGINE
FOLLOWUP_VERSION = oc_work.OC_FOLLOWUP
OC_VERSION = oc_work.OC_VERSION

SECONDS_PER_DAY = 86400.0
DAYS_PER_YEAR = 365.25
SECONDS_PER_YEAR = SECONDS_PER_DAY * DAYS_PER_YEAR

_DEFAULT_STAGED_ROOT = (
    Path(__file__).resolve().parents[2] / "discovery_results" / "oc_survey" / "staged"
)
_BAV_LEADING_ZERO_RE = re.compile(r"^v0+([1-9][0-9]*)$")
_EXOPLANET_SUFFIX_RE = re.compile(r"\s+[b-h]$")
_PRIOR_SPACE_RE = re.compile(r"[\s_]+")
_PRIOR_CONN_CACHE: dict[str, sqlite3.Connection] = {}


def normalize_prior_star_key(name: str) -> str:
    """Canonical compact star key matching oc_historical_priors_v1.sqlite."""
    s = str(name or "").strip()
    parts = s.split()
    if len(parts) == 2:
        p0 = _BAV_LEADING_ZERO_RE.sub(r"v\1", parts[0].lower())
        s = f"{p0} {parts[1]}"
    return _PRIOR_SPACE_RE.sub("", s.lower())


def resolve_prior_pack_sqlite(prior_pack_path: Path | str) -> Path:
    """Return a local SQLite path, auto-decompressing .sqlite.gz once into a process-safe cache."""
    src = Path(prior_pack_path)
    if not src.is_file():
        raise FileNotFoundError(f"Prior pack not found: {src}")
    if src.suffix.lower() != ".gz":
        return src
    st = src.stat()
    tag = hashlib.sha256(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "cast_oc_prior_pack_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    if not stem.endswith(".sqlite"):
        stem = f"{stem}.sqlite"
    target = cache_dir / f"{Path(stem).stem}_{tag}.sqlite"
    if target.is_file() and target.stat().st_size > 0:
        return target
    tmp = cache_dir / f".{target.name}.{os.getpid()}.tmp"
    with gzip.open(src, "rb") as gfh, tmp.open("wb") as out_fh:
        while True:
            chunk = gfh.read(1 << 16)
            if not chunk:
                break
            out_fh.write(chunk)
    try:
        os.replace(tmp, target)
    except OSError:
        if target.is_file() and target.stat().st_size > 0:
            tmp.unlink(missing_ok=True)
        else:
            raise
    return target


def _get_prior_pack_conn(prior_pack_path: Path | str) -> sqlite3.Connection:
    raw_key = str(prior_pack_path)
    conn = _PRIOR_CONN_CACHE.get(raw_key)
    if conn is not None:
        return conn
    db_path = resolve_prior_pack_sqlite(prior_pack_path)
    res_key = str(db_path.resolve())
    conn = _PRIOR_CONN_CACHE.get(res_key)
    if conn is None:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON;")
        _PRIOR_CONN_CACHE[res_key] = conn
    _PRIOR_CONN_CACHE[raw_key] = conn
    return conn


def close_prior_pack_connections() -> None:
    """Close and clear all cached read-only SQLite Prior Pack connections."""
    closed: set[int] = set()
    for conn in list(_PRIOR_CONN_CACHE.values()):
        cid = id(conn)
        if cid not in closed:
            closed.add(cid)
            try:
                conn.close()
            except Exception:
                pass
    _PRIOR_CONN_CACHE.clear()


def load_prior_pack_timings(
    star_name: str,
    prior_pack_path: Path | str,
    *,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    extremum_kind: str = "both",
    window_start_jd: float | None = None,
    window_end_jd: float | None = None,
) -> list[tuple[float, float, str, str]]:
    """Fast (<1 ms) indexed lookup of historical timings from oc_historical_priors_v1.sqlite[.gz].

    When ``ra_deg`` and ``dec_deg`` are provided, converts ``HJD_UTC`` / ``JD_UTC``
    timestamps cleanly into ``BJD_TDB`` matching ``StagedArchivePhotometryProvider`` parity.
    """
    skey = normalize_prior_star_key(star_name)
    if not skey:
        return []
    conn = _get_prior_pack_conn(prior_pack_path)
    raw_rows = conn.execute(
        """
        SELECT time_raw, err_days, min_type, obs_method, time_system
        FROM historical_timings
        WHERE star_key = ?
        ORDER BY time_raw
        """,
        (skey,),
    ).fetchall()
    if not raw_rows:
        return []

    want = str(extremum_kind or "both").lower()
    filtered: list[tuple[float, float, str, str, str]] = []
    for raw_jd, err_val, min_type, obs_method, time_system in raw_rows:
        mt_low = str(min_type or "").strip().lower()
        if not mt_low or mt_low == "unknown":
            continue
        if mt_low in ("s", "ii", "sec", "secondary", "secondary_minimum"):
            norm_mt = "secondary_minimum"
        elif mt_low in ("p", "i", "pri", "primary", "primary_minimum"):
            norm_mt = "primary_minimum"
        elif mt_low in ("min", "minimum"):
            norm_mt = "minimum"
        elif mt_low in ("max", "maximum"):
            norm_mt = "maximum"
        else:
            norm_mt = str(min_type)
        if want == "maximum" and norm_mt != "maximum":
            continue
        if want in ("minimum", "both") and norm_mt == "maximum":
            continue
        filtered.append((float(raw_jd), float(err_val), norm_mt, str(time_system), f"bav_{obs_method}"))
    if not filtered:
        return []

    if ra_deg is None or dec_deg is None:
        out_raw = [
            (r[0], r[1], r[2], r[4])
            for r in filtered
            if (window_start_jd is None or r[0] >= window_start_jd)
            and (window_end_jd is None or r[0] <= window_end_jd)
        ]
        out_raw.sort()
        return out_raw

    out: list[tuple[float, float, str, str]] = []
    for basis_name in ("HJD_UTC", "JD_UTC"):
        sub = [r for r in filtered if r[3] == basis_name]
        if not sub:
            continue
        raw_arr = np.asarray([r[0] for r in sub], dtype=np.float64)
        bjd_arr = np.asarray(
            barycentric_time.standardize_times_to_bjd_tdb(raw_arr, basis_name, float(ra_deg), float(dec_deg)),
            dtype=np.float64,
        )
        for bjd, (_, err_val, kind, _, src_tag) in zip(bjd_arr, sub):
            bjd_f = float(bjd)
            if not math.isfinite(bjd_f):
                continue
            if window_start_jd is not None and bjd_f < window_start_jd:
                continue
            if window_end_jd is not None and bjd_f > window_end_jd:
                continue
            out.append((bjd_f, err_val, kind, src_tag))
    out.sort()
    return out


def load_prior_pack_ephemeris(
    star_name: str,
    prior_pack_path: Path | str,
) -> list[dict[str, Any]]:
    """Fast indexed lookup of Kreiner / ExoClock / NASA ephemeris priors by star name."""
    skey = normalize_prior_star_key(star_name)
    if not skey:
        return []
    conn = _get_prior_pack_conn(prior_pack_path)
    cur = conn.execute(
        """
        SELECT star_key, canonical_name, source, ra_deg, dec_deg,
               t0, t0_err, t0_system, period_days, period_err, last_min_year,
               duration_hours, depth_r, rp_over_rs,
               st_mass, st_rad, pl_bmassj, pl_orbsmax, ttv_flag
        FROM ephemeris_priors
        WHERE star_key = ?
        ORDER BY source
        """,
        (skey,),
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


@dataclass(frozen=True)
class PhotometrySeries:
    """Canonical BJD_TDB light-curve photometry + optional historical timings for one target."""

    target_id: str
    bjd_tdb: np.ndarray
    mag: np.ndarray
    mag_err: np.ndarray
    band: np.ndarray
    source: str = "mixed"
    is_magnitude: bool = True
    # Each entry: (t_bjd_tdb, t_err_days, kind, source_tag)
    historical_timings: tuple[tuple[float, float, str, str], ...] = ()

    @property
    def n_points(self) -> int:
        return int(self.bjd_tdb.size)

    @property
    def has_data(self) -> bool:
        return self.n_points > 0 or len(self.historical_timings) > 0


def _normalize_v_token(token: str) -> str:
    low = token.strip().lower()
    m = _BAV_LEADING_ZERO_RE.match(low)
    return f"v{m.group(1)}" if m else low


def _bav_star_key(name: str) -> tuple[str, str] | None:
    parts = str(name).strip().split()
    if len(parts) != 2:
        return None
    star_part, con_part = parts
    return con_part.strip().lower(), _normalize_v_token(star_part)


def _candidate_slugs(target_id: str) -> list[str]:
    """Generate deterministic filename slugs for staged TESS/AAVSO/ZTF CSV lookup."""
    raw = str(target_id).strip()
    variants = [raw]
    stripped_planet = _EXOPLANET_SUFFIX_RE.sub("", raw)
    if stripped_planet != raw:
        variants.append(stripped_planet)

    # Handle V566 Oph <-> V0566 Oph zero-padding variants
    extra: list[str] = []
    for v in variants:
        parts = v.split()
        if len(parts) == 2 and parts[0].lower().startswith("v") and parts[0][1:].isdigit():
            num = int(parts[0][1:])
            extra.append(f"V{num} {parts[1]}")
            extra.append(f"V{num:04d} {parts[1]}")
    variants.extend(extra)

    slugs: list[str] = []
    seen: set[str] = set()
    for v in variants:
        for s in (
            v.replace(" ", "_").replace("+", "_"),
            v.replace(" ", "_"),
            v.replace(" ", ""),
        ):
            if s and s not in seen:
                seen.add(s)
                slugs.append(s)
    return slugs


def canonical_photometry_digest(series_by_target: Mapping[str, PhotometrySeries | Mapping[str, Any] | None]) -> str:
    """Compute a bit-exact 64-hex SHA-256 fingerprint over canonical BJD_TDB inputs.

    Order-independent across dict insertion order and input row ordering so two
    independent volunteer machines always obtain identical provenance hashes.
    """
    hasher = hashlib.sha256()
    hasher.update(b"CAST-OC-CANONICAL-V5\n")
    for target_id in sorted(series_by_target.keys()):
        item = series_by_target[target_id]
        hasher.update(f"TARGET\t{target_id}\n".encode("utf-8"))
        if item is None:
            hasher.update(b"EMPTY\n")
            continue

        if isinstance(item, PhotometrySeries):
            t_arr = np.asarray(item.bjd_tdb, dtype=np.float64).reshape(-1)
            m_arr = np.asarray(item.mag, dtype=np.float64).reshape(-1)
            e_arr = np.asarray(item.mag_err, dtype=np.float64).reshape(-1)
            b_arr = np.asarray(item.band, dtype=object).reshape(-1)
            hist = item.historical_timings
        else:
            t_arr = np.asarray(item.get("bjd_tdb", item.get("times_bjd", ())), dtype=np.float64).reshape(-1)
            m_arr = np.asarray(item.get("mag", item.get("mags", ())), dtype=np.float64).reshape(-1)
            e_arr = np.asarray(item.get("mag_err", item.get("mag_errs", ())), dtype=np.float64).reshape(-1)
            b_raw = item.get("band", item.get("bands"))
            if b_raw is None:
                b_arr = np.full(t_arr.shape, "", dtype=object)
            else:
                b_arr = np.asarray(b_raw, dtype=object).reshape(-1)
            hist = tuple(item.get("historical_timings", ()))

        n = min(t_arr.size, m_arr.size, e_arr.size, b_arr.size)
        if n > 0:
            rows = []
            for i in range(n):
                ti, mi, ei = float(t_arr[i]), float(m_arr[i]), float(e_arr[i])
                if not (math.isfinite(ti) and math.isfinite(mi) and math.isfinite(ei)):
                    continue
                bi = str(b_arr[i])
                rows.append((f"{ti:.8f}", bi, f"{mi:.6f}", f"{ei:.6f}"))
            rows.sort()
            for t_s, b_s, m_s, e_s in rows:
                hasher.update(f"P\t{t_s}\t{m_s}\t{e_s}\t{b_s}\n".encode("utf-8"))

        if hist:
            hrows = []
            for entry in hist:
                ht, he, hk, hs = float(entry[0]), float(entry[1]), str(entry[2]), str(entry[3])
                if not (math.isfinite(ht) and math.isfinite(he)):
                    continue
                hrows.append((f"{ht:.8f}", hk, hs, f"{he:.6f}"))
            hrows.sort()
            for t_s, k_s, s_s, e_s in hrows:
                hasher.update(f"H\t{t_s}\t{e_s}\t{k_s}\t{s_s}\n".encode("utf-8"))

    return hasher.hexdigest()


class StagedArchivePhotometryProvider:
    """Offline-safe multi-archive loader for TESS, AAVSO, ZTF, and BAV R14 timings.

    When deployed inside the CAst desktop worker, pass ``network_fetcher`` as an
    optional pluggable hook to retrieve live archive data when a target is not
    present in the local staged cache.
    """

    def __init__(
        self,
        staged_root: Path | str | None = None,
        *,
        network_fetcher: Callable[[dict[str, Any], float, float, str], PhotometrySeries | None] | None = None,
        include_tess: bool = True,
        include_aavso: bool = True,
        include_ztf: bool = True,
        include_bav: bool = True,
        max_tess_points: int = 80_000,
        prior_pack_path: Path | str | None = None,
    ) -> None:
        self.staged_root = Path(staged_root) if staged_root is not None else _DEFAULT_STAGED_ROOT
        self.network_fetcher = network_fetcher
        self.include_tess = bool(include_tess)
        self.include_aavso = bool(include_aavso)
        self.include_ztf = bool(include_ztf)
        self.include_bav = bool(include_bav)
        self.max_tess_points = int(max_tess_points)
        self.prior_pack_path = Path(prior_pack_path) if prior_pack_path is not None else None
        self._bav_index: dict[tuple[str, str], list[tuple[float, float, str, str, str]]] | None = None

    def _ensure_bav_index(self) -> dict[tuple[str, str], list[tuple[float, float, str, str, str]]]:
        if self._bav_index is not None:
            return self._bav_index
        index: dict[tuple[str, str], list[tuple[float, float, str, str, str]]] = {}
        bav_path = self.staged_root / "catalogs" / "BAVD_MM_TOM_R14.txt"
        if not bav_path.is_file():
            self._bav_index = index
            return index
        with bav_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.readline()
            fh.readline()
            for line in fh:
                parts = line.split("|")
                if len(parts) < 12:
                    continue
                con = parts[0].strip().lower()
                star = _normalize_v_token(parts[1])
                if not con or not star:
                    continue
                phs = parts[3].strip().lower()
                if phs not in ("min", "max"):
                    continue
                jd_str = parts[5].strip()
                if not jd_str:
                    continue
                try:
                    raw_jd = float(jd_str)
                except ValueError:
                    continue
                if not math.isfinite(raw_jd):
                    continue
                if raw_jd < 2_400_000.0:
                    raw_jd += 2_400_000.0
                tt = parts[4].strip().upper()
                basis = "JD_UTC" if tt == "U" else "HJD_UTC"

                err_str = parts[7].strip()
                err_val = 0.0
                if err_str:
                    try:
                        parsed = float(err_str)
                        if math.isfinite(parsed) and parsed > 1.0e-6:
                            err_val = parsed
                    except ValueError:
                        pass
                ph = parts[11].strip()
                if err_val <= 0.0:
                    decimals = len(jd_str.split(".")[1]) if "." in jd_str else 0
                    if ph in ("C", "E"):
                        err_val = 0.0005 if decimals >= 4 else 0.0012
                    elif ph in ("F", "P"):
                        err_val = 0.0050
                    else:
                        err_val = 0.0080
                if parts[8].strip() == ":":
                    err_val *= 2.0
                sec_flag = parts[9].strip().lower() == "s"
                kind = "secondary_minimum" if (sec_flag and phs == "min") else (
                    "minimum" if phs == "min" else "maximum"
                )
                src_tag = f"bav_{ph.lower() or 'unk'}"
                index.setdefault((con, star), []).append((raw_jd, err_val, kind, basis, src_tag))
        self._bav_index = index
        return index

    def _load_bav_timings(
        self,
        target: Mapping[str, Any],
        window_start_jd: float,
        window_end_jd: float,
    ) -> list[tuple[float, float, str, str]]:
        if self.prior_pack_path is not None:
            return load_prior_pack_timings(
                str(target["target_id"]),
                self.prior_pack_path,
                ra_deg=float(target["ra_deg"]),
                dec_deg=float(target["dec_deg"]),
                extremum_kind=str(target.get("extremum_kind", "minimum")),
                window_start_jd=window_start_jd,
                window_end_jd=window_end_jd,
            )
        key = _bav_star_key(str(target["target_id"]))
        if key is None:
            return []
        rows = self._ensure_bav_index().get(key)
        if not rows:
            return []

        want = str(target.get("extremum_kind", "minimum")).lower()
        filtered: list[tuple[float, float, str, str, str]] = []
        for raw_jd, err_val, kind, basis, src_tag in rows:
            if want == "maximum" and kind != "maximum":
                continue
            if want in ("minimum", "both") and kind == "maximum":
                continue
            filtered.append((raw_jd, err_val, kind, basis, src_tag))
        if not filtered:
            return []

        ra = float(target["ra_deg"])
        dec = float(target["dec_deg"])
        out: list[tuple[float, float, str, str]] = []
        for basis_name in ("HJD_UTC", "JD_UTC"):
            sub = [r for r in filtered if r[3] == basis_name]
            if not sub:
                continue
            raw_arr = np.asarray([r[0] for r in sub], dtype=np.float64)
            bjd_arr = np.asarray(
                barycentric_time.standardize_times_to_bjd_tdb(raw_arr, basis_name, ra, dec),
                dtype=np.float64,
            )
            for bjd, (_, err_val, kind, _, src_tag) in zip(bjd_arr, sub):
                bjd_f = float(bjd)
                if math.isfinite(bjd_f) and window_start_jd <= bjd_f <= window_end_jd:
                    out.append((bjd_f, float(err_val), kind, src_tag))
        out.sort()
        return out

    def _find_csv(self, subdir: str, target_id: str, suffixes: Sequence[str]) -> Path | None:
        paths = self._find_all_csvs(subdir, target_id, suffixes)
        return paths[0] if paths else None

    def _find_all_csvs(self, subdir: str, target_id: str, suffixes: Sequence[str]) -> list[Path]:
        folder = self.staged_root / subdir
        if not folder.is_dir():
            return []
        found: list[Path] = []
        seen: set[Path] = set()
        for slug in _candidate_slugs(target_id):
            for suf in suffixes:
                cand = folder / f"{slug}{suf}"
                if cand.is_file() and cand.stat().st_size > 200:
                    resolved = cand.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(cand)
        found.sort(key=lambda p: p.name.lower())
        return found

    def _load_tess_csv(
        self,
        path: Path,
        window_start_jd: float,
        window_end_jd: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ts: list[float] = []
        ms: list[float] = []
        es: list[float] = []
        bs: list[str] = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    t = float(row["bjd_tdb"])
                    m = float(row["mag_rel"])
                    e = float(row["mag_err"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(t) and math.isfinite(m) and math.isfinite(e) and e > 0.0):
                    continue
                if not (window_start_jd <= t <= window_end_jd):
                    continue
                prov = (row.get("provenance") or "SPOC").strip() or "SPOC"
                ts.append(t)
                ms.append(m)
                es.append(e)
                bs.append(f"tess:{prov}")
        if not ts:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
        t_arr = np.asarray(ts, dtype=np.float64)
        m_arr = np.asarray(ms, dtype=np.float64)
        e_arr = np.asarray(es, dtype=np.float64)
        b_arr = np.asarray(bs, dtype=object)
        order = np.argsort(t_arr)
        t_arr, m_arr, e_arr, b_arr = t_arr[order], m_arr[order], e_arr[order], b_arr[order]
        if t_arr.size > self.max_tess_points:
            # Deterministic stride downsampling preserving full time span & cadence density
            step = int(math.ceil(t_arr.size / float(self.max_tess_points)))
            t_arr = t_arr[::step]
            m_arr = m_arr[::step]
            e_arr = e_arr[::step]
            b_arr = b_arr[::step]
        return t_arr, m_arr, e_arr, b_arr

    def _load_aavso_csvs(
        self,
        paths: Sequence[Path],
        ra_deg: float,
        dec_deg: float,
        window_start_jd: float,
        window_end_jd: float,
        *,
        prefer_electronic: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        elec_std: list[tuple[float, float, float, str]] = []
        all_std: list[tuple[float, float, float, str]] = []
        elec_diff: list[tuple[float, float, float, str]] = []
        all_diff: list[tuple[float, float, float, str]] = []
        seen_std: set[tuple[int, int, str]] = set()
        seen_diff: set[tuple[int, int, str]] = set()
        for path in paths:
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if (row.get("valflag") or "").strip().upper() == "T":
                        continue
                    try:
                        jd = float(row["jd_utc"])
                        mag = float(row["mag"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not (math.isfinite(jd) and math.isfinite(mag)):
                        continue
                    err_raw = (row.get("mag_err") or "").strip()
                    obstype = (row.get("obstype") or "").strip().upper()
                    is_elec = obstype in ("CCD", "PEP", "DSLR", "CMOS")
                    try:
                        err = float(err_raw) if err_raw else float("nan")
                    except ValueError:
                        err = float("nan")
                    if not math.isfinite(err) or err <= 0.0:
                        err = 0.02 if is_elec else 0.10
                    band = (row.get("band") or "V").strip() or "V"
                    mtype = (row.get("mtype") or "").strip().upper()
                    dedup_key = (int(round(jd * 1_000_000.0)), int(round(mag * 100_000.0)), band)
                    if mtype == "DIFF":
                        if dedup_key not in seen_diff:
                            seen_diff.add(dedup_key)
                            rec = (jd, mag, err, f"aavso_diff:{band}")
                            all_diff.append(rec)
                            if is_elec:
                                elec_diff.append(rec)
                    else:
                        if dedup_key not in seen_std:
                            seen_std.add(dedup_key)
                            rec = (jd, mag, err, f"aavso:{band}")
                            all_std.append(rec)
                            if is_elec:
                                elec_std.append(rec)

        # Prefer electronic photometry (CCD/PEP/DSLR/CMOS) over visual eye estimates when abundant,
        # while keeping full visual history for long-period pulsators (MIRA/SR).
        std_rows = elec_std if (prefer_electronic and len(elec_std) >= 40) else all_std
        diff_rows = elec_diff if (prefer_electronic and len(elec_diff) >= 40) else all_diff
        # Strictly isolate STD vs DIFF magnitudes (never mix differential offsets with standard mags)
        chosen = std_rows if len(std_rows) >= 20 or len(std_rows) >= len(diff_rows) else diff_rows
        if not chosen:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)

        jd_arr = np.asarray([r[0] for r in chosen], dtype=np.float64)
        bjd_arr = np.asarray(barycentric_time.jd_utc_to_bjd_tdb(jd_arr, ra_deg, dec_deg), dtype=np.float64)
        m_arr = np.asarray([r[1] for r in chosen], dtype=np.float64)
        e_arr = np.asarray([r[2] for r in chosen], dtype=np.float64)
        b_arr = np.asarray([r[3] for r in chosen], dtype=object)
        mask = np.isfinite(bjd_arr) & (bjd_arr >= window_start_jd) & (bjd_arr <= window_end_jd)
        if not np.any(mask):
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
        t_out, m_out, e_out, b_out = bjd_arr[mask], m_arr[mask], e_arr[mask], b_arr[mask]
        order = np.argsort(t_out)
        return t_out[order], m_out[order], e_out[order], b_out[order]

    def _load_aavso_csv(
        self,
        path: Path,
        ra_deg: float,
        dec_deg: float,
        window_start_jd: float,
        window_end_jd: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._load_aavso_csvs((path,), ra_deg, dec_deg, window_start_jd, window_end_jd)

    def _load_ztf_csvs(
        self,
        paths: Sequence[Path],
        ra_deg: float,
        dec_deg: float,
        window_start_jd: float,
        window_end_jd: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hjds: list[float] = []
        mags: list[float] = []
        errs: list[float] = []
        bands: list[str] = []
        seen: set[tuple[int, str, int]] = set()
        for path in paths:
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    try:
                        catflags = int(float(row.get("catflags", "0") or 0))
                        if catflags != 0:
                            continue
                        hjd = float(row["hjd"])
                        mag = float(row["mag"])
                        err = float(row["magerr"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not (math.isfinite(hjd) and math.isfinite(mag) and math.isfinite(err) and err > 0.0):
                        continue
                    filt = (row.get("filtercode") or "zr").strip() or "zr"
                    dedup_key = (int(round(hjd * 1_000_000.0)), filt, int(round(mag * 100_000.0)))
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    hjds.append(hjd)
                    mags.append(mag)
                    errs.append(err)
                    bands.append(f"ztf:{filt}")
        if not hjds:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
        bjd_arr = np.asarray(
            barycentric_time.hjd_utc_to_bjd_tdb(np.asarray(hjds, dtype=np.float64), ra_deg, dec_deg),
            dtype=np.float64,
        )
        m_arr = np.asarray(mags, dtype=np.float64)
        e_arr = np.asarray(errs, dtype=np.float64)
        b_arr = np.asarray(bands, dtype=object)
        mask = np.isfinite(bjd_arr) & (bjd_arr >= window_start_jd) & (bjd_arr <= window_end_jd)
        if not np.any(mask):
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
        t_out, m_out, e_out, b_out = bjd_arr[mask], m_arr[mask], e_arr[mask], b_arr[mask]
        order = np.argsort(t_out)
        return t_out[order], m_out[order], e_out[order], b_out[order]

    def _load_ztf_csv(
        self,
        path: Path,
        ra_deg: float,
        dec_deg: float,
        window_start_jd: float,
        window_end_jd: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._load_ztf_csvs((path,), ra_deg, dec_deg, window_start_jd, window_end_jd)

    def load_target(
        self,
        target: Mapping[str, Any],
        window_start_jd: float,
        window_end_jd: float,
        survey: str = "mixed",
    ) -> PhotometrySeries | None:
        tid = str(target["target_id"])
        ra = float(target["ra_deg"])
        dec = float(target["dec_deg"])
        want_tess = self.include_tess and survey in ("mixed", "tess", "exoclock", "ocgate")
        want_aavso = self.include_aavso and survey in ("mixed", "aavso", "ocgate")
        want_ztf = self.include_ztf and survey in ("mixed", "ztf")
        want_bav = self.include_bav and survey in ("mixed", "aavso", "ocgate", "tess")

        t_parts: list[np.ndarray] = []
        m_parts: list[np.ndarray] = []
        e_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        sources_used: list[str] = []

        if want_tess:
            tp = self._find_csv("tess", tid, (".csv",))
            if tp is not None:
                tt, tm, te, tb = self._load_tess_csv(tp, window_start_jd, window_end_jd)
                if tt.size > 0:
                    t_parts.append(tt)
                    m_parts.append(tm)
                    e_parts.append(te)
                    b_parts.append(tb)
                    sources_used.append("tess")

        if want_aavso:
            a_paths = self._find_all_csvs(
                "aavso", tid, ("_full.csv", "_recent2016.csv", "_recent2022.csv", ".csv")
            )
            if a_paths:
                var_cls = str(target.get("var_class", "OTHER")).upper()
                at, am, ae, ab = self._load_aavso_csvs(
                    a_paths,
                    ra,
                    dec,
                    window_start_jd,
                    window_end_jd,
                    prefer_electronic=(var_cls not in ("MIRA", "SR")),
                )
                if at.size > 0:
                    t_parts.append(at)
                    m_parts.append(am)
                    e_parts.append(ae)
                    b_parts.append(ab)
                    sources_used.append("aavso")

        if want_ztf:
            z_paths = self._find_all_csvs("ztf", tid, (".csv", "_zg.csv", "_zr.csv", "_zi.csv"))
            if z_paths:
                zt, zm, ze, zb = self._load_ztf_csvs(z_paths, ra, dec, window_start_jd, window_end_jd)
                if zt.size > 0:
                    t_parts.append(zt)
                    m_parts.append(zm)
                    e_parts.append(ze)
                    b_parts.append(zb)
                    sources_used.append("ztf")

        hist_timings: list[tuple[float, float, str, str]] = []
        if want_bav:
            hist_timings = self._load_bav_timings(target, window_start_jd, window_end_jd)
            if hist_timings:
                sources_used.append("bav")

        if not t_parts and not hist_timings:
            if self.network_fetcher is not None:
                return self.network_fetcher(dict(target), window_start_jd, window_end_jd, survey)
            return None

        if t_parts:
            t_all = np.concatenate(t_parts)
            m_all = np.concatenate(m_parts)
            e_all = np.concatenate(e_parts)
            b_all = np.concatenate(b_parts)
            order = np.argsort(t_all)
            t_all, m_all, e_all, b_all = t_all[order], m_all[order], e_all[order], b_all[order]
        else:
            t_all = np.zeros(0, dtype=np.float64)
            m_all = np.zeros(0, dtype=np.float64)
            e_all = np.zeros(0, dtype=np.float64)
            b_all = np.zeros(0, dtype=object)

        src_label = sources_used[0] if len(sources_used) == 1 else "mixed"
        return PhotometrySeries(
            target_id=tid,
            bjd_tdb=t_all,
            mag=m_all,
            mag_err=e_all,
            band=b_all,
            source=src_label,
            is_magnitude=True,
            historical_timings=tuple(hist_timings),
        )


def load_target_data(
    target: Mapping[str, Any],
    *,
    provider: Any | None = None,
    staged_root: Path | str | None = None,
    prior_pack_path: Path | str | None = None,
    window_start_jd: float = 2_400_000.0,
    window_end_jd: float = 2_500_000.0,
    survey: str = "mixed",
) -> PhotometrySeries | None:
    """Load homogenized BJD_TDB photometry + optional offline Prior Pack historical timings."""
    if provider is None:
        prov: Any = StagedArchivePhotometryProvider(staged_root=staged_root, prior_pack_path=prior_pack_path)
    elif isinstance(provider, StagedArchivePhotometryProvider) and prior_pack_path is not None and provider.prior_pack_path is None:
        prov = StagedArchivePhotometryProvider(
            staged_root=provider.staged_root,
            network_fetcher=provider.network_fetcher,
            include_tess=provider.include_tess,
            include_aavso=provider.include_aavso,
            include_ztf=provider.include_ztf,
            include_bav=provider.include_bav,
            max_tess_points=provider.max_tess_points,
            prior_pack_path=prior_pack_path,
        )
    else:
        prov = provider

    tid = str(target["target_id"])
    if hasattr(prov, "load_target"):
        series = prov.load_target(target, window_start_jd, window_end_jd, survey)
    elif callable(prov):
        series = prov(target, window_start_jd, window_end_jd, survey)
    else:
        series = prov.get(tid)

    # When a caller passed a custom dict/callable provider alongside prior_pack_path, merge prior timings cleanly
    if prior_pack_path is not None and not isinstance(prov, StagedArchivePhotometryProvider):
        p_timings = load_prior_pack_timings(
            tid,
            prior_pack_path,
            ra_deg=float(target["ra_deg"]),
            dec_deg=float(target["dec_deg"]),
            extremum_kind=str(target.get("extremum_kind", "minimum")),
            window_start_jd=window_start_jd,
            window_end_jd=window_end_jd,
        )
        if p_timings:
            if series is None:
                return PhotometrySeries(
                    target_id=tid,
                    bjd_tdb=np.zeros(0, dtype=np.float64),
                    mag=np.zeros(0, dtype=np.float64),
                    mag_err=np.zeros(0, dtype=np.float64),
                    band=np.zeros(0, dtype=object),
                    source="bav",
                    is_magnitude=True,
                    historical_timings=tuple(p_timings),
                )
            if not series.historical_timings:
                return PhotometrySeries(
                    target_id=series.target_id,
                    bjd_tdb=series.bjd_tdb,
                    mag=series.mag,
                    mag_err=series.mag_err,
                    band=series.band,
                    source="mixed" if series.n_points > 0 else "bav",
                    is_magnitude=series.is_magnitude,
                    historical_timings=tuple(p_timings),
                )
    return series


def run_permutation_null_control(
    timings: Sequence[Sequence[float]] | np.ndarray,
    *,
    period: float,
    t0: float,
    seed_material: str,
    n_trials: int = 3,
    bic_threshold: float = 10.0,
) -> dict[str, Any]:
    """Deterministic epoch-permuted null control counting false-alarm detections.

    Removes any pure linear period error first, then shuffles the pairing between
    integer epochs and ``(residual, err)`` across ``n_trials`` deterministic
    permutations derived from ``seed_material``. Returns a summary dict whose
    ``control_false_alarms`` count maps directly onto ``report["shuffled"]``.
    """
    seed = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:4], "big")
    rows = list(timings)
    if len(rows) < 8 or n_trials <= 0:
        return dict(control_false_alarms=0, n_trials=max(0, int(n_trials)), max_delta_bic=0.0, seed=seed)

    epochs = np.asarray([float(r[0]) for r in rows], dtype=np.float64)
    errs = np.maximum(np.asarray([float(r[2]) for r in rows], dtype=np.float64), 1.0e-6)
    ocs = np.asarray([float(r[3]) for r in rows], dtype=np.float64)
    finite = np.isfinite(epochs) & np.isfinite(errs) & np.isfinite(ocs)
    epochs, errs, ocs = epochs[finite], errs[finite], ocs[finite]
    if epochs.size < 8 or float(np.ptp(epochs)) <= 0.0:
        return dict(control_false_alarms=0, n_trials=int(n_trials), max_delta_bic=0.0, seed=seed)

    lin_base = oc_models.fit_linear_oc(epochs, ocs, errs, t0=float(t0), period=float(period))
    resid = np.asarray(lin_base.residuals_days, dtype=np.float64)
    # Clip extreme >4-MAD archival glitches before permutation so stationary null tests the fit calibration
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    sig = max(1.482602218505602 * mad, float(np.median(errs)), 1.0e-6)
    inliers = np.abs(resid - med) <= 4.0 * sig
    if int(np.sum(inliers)) >= 8:
        epochs = epochs[inliers]
        errs = errs[inliers]
        resid = resid[inliers]

    rng = np.random.default_rng(seed)
    false_alarms = 0
    max_dbic = 0.0
    eff_thresh = float(bic_threshold) + 4.0

    for _ in range(int(n_trials)):
        perm = rng.permutation(epochs.size)
        y_perm = resid[perm]
        e_perm = errs[perm]
        lin_null = oc_models.fit_linear_oc(epochs, y_perm, e_perm, t0=float(t0), period=float(period))
        quad_null = oc_models.fit_quadratic_oc(epochs, y_perm, e_perm, t0=float(t0), period=float(period))
        dbic = float(lin_null.bic - quad_null.bic)
        if math.isfinite(dbic):
            if dbic > max_dbic:
                max_dbic = dbic
            q_sig = float(quad_null.derived.get("Q_sigma", 0.0))
            if dbic >= eff_thresh and q_sig >= 3.5:
                false_alarms += 1

    return dict(
        control_false_alarms=int(false_alarms),
        n_trials=int(n_trials),
        max_delta_bic=float(max_dbic),
        seed=seed,
    )


def _source_group(band_label: str) -> str:
    txt = str(band_label or "").strip()
    if ":" in txt:
        return txt.split(":", 1)[0]
    return "generic"


def _prewhiten_multimode_chunks(
    t_g: np.ndarray,
    m_g: np.ndarray,
    e_g: np.ndarray,
    *,
    period: float,
    snr_thresh: float = 6.0,
    gap_days: float = 15.0,
    max_chunk_days: float = 60.0,
) -> np.ndarray:
    """Apply Round-3 prewhiten_secondary_modes per contiguous dense segment on multi-mode pulsators."""
    n = t_g.size
    if n < 80 or period <= 0.0:
        return m_g
    f0 = 1.0 / float(period)
    m_out = m_g.copy()

    gaps = np.where(np.diff(t_g) > gap_days)[0]
    bounds = np.concatenate(([0], gaps + 1, [n]))
    for idx in range(len(bounds) - 1):
        lo, hi = int(bounds[idx]), int(bounds[idx + 1])
        if hi - lo < 80:
            continue
        # Sub-divide very long continuous spans so Lomb-Scargle frequency grid stays bounded & fast
        seg_t = t_g[lo:hi]
        seg_span = float(seg_t[-1] - seg_t[0])
        if seg_span < max(2.0 * period, 0.25):
            continue
        n_sub = max(1, int(math.ceil(seg_span / max_chunk_days)))
        sub_edges = np.linspace(lo, hi, n_sub + 1, dtype=np.int64)
        for s_i in range(n_sub):
            s_lo, s_hi = int(sub_edges[s_i]), int(sub_edges[s_i + 1])
            if s_hi - s_lo < 80:
                continue
            ts_sub = t_g[s_lo:s_hi]
            ms_sub = m_out[s_lo:s_hi]
            es_sub = e_g[s_lo:s_hi]
            if float(ts_sub[-1] - ts_sub[0]) < max(2.0 * period, 0.25):
                continue
            try:
                pw = oc_methods.prewhiten_secondary_modes(
                    ts_sub,
                    ms_sub,
                    es_sub,
                    f0=f0,
                    max_modes=3,
                    snr_thresh=snr_thresh,
                )
                if pw.n_modes_removed > 0 and pw.rms_after < pw.rms_before:
                    m_out[s_lo:s_hi] = pw.mags_clean
            except Exception:
                continue
    return m_out


def _stratified_decimate_indices(times: np.ndarray, max_n: int = 180) -> np.ndarray:
    """Deterministically decimate sorted timestamps to <= max_n preserving endpoints and full span."""
    n = int(times.size)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    # Stratified mix: uniform index grid + uniform time-span quantile anchors so dense clusters never starve old epochs
    n_idx = max(4, max_n // 2)
    idx_grid = np.round(np.linspace(0, n - 1, n_idx)).astype(np.int64)
    t_targets = np.linspace(float(times[0]), float(times[-1]), max_n - n_idx + 2)
    t_grid = np.clip(np.searchsorted(times, t_targets), 0, n - 1).astype(np.int64)
    merged = np.unique(np.concatenate(([0, n - 1], idx_grid, t_grid)))
    if merged.size > max_n:
        pick = np.unique(np.round(np.linspace(0, merged.size - 1, max_n)).astype(np.int64))
        merged = merged[pick]
        merged[0] = 0
        merged[-1] = n - 1
    return merged


def _extract_exoplanet_mandel_agol_timings(
    t_g: np.ndarray,
    m_g: np.ndarray,
    e_g: np.ndarray,
    *,
    period: float,
    t0_init: float,
    is_magnitude: bool,
    max_transits: int = 24,
) -> tuple[list[tuple[float, float, str, float, float, tuple[str, ...], str]], dict[str, Any]]:
    """Route 20-s / 2-min cadence TESS exoplanet light curves through v2.6 Mandel-Agol TTV+TDV."""
    tdv_diag: dict[str, Any] = {}
    if t_g.size < 40 or period <= 0.0:
        return [], tdv_diag
    dt = np.diff(t_g)
    dt_pos = dt[(dt > 0.0) & (dt < 0.25)]
    if dt_pos.size < 20:
        return [], tdv_diag
    # Only engage Mandel-Agol on 20-s / 2-min cadence TESS light curves (<= ~7 min median cadence)
    if float(np.median(dt_pos)) > 0.005:
        return [], tdv_diag

    c_lo = int(math.floor((float(t_g[0]) - t0_init) / period))
    c_hi = int(math.ceil((float(t_g[-1]) - t0_init) / period))
    half_w = min(0.22 * period, max(0.08 * period, 0.085))
    raw_windows: list[dict[str, Any]] = []
    for cyc in range(c_lo, c_hi + 1):
        tc = t0_init + float(cyc) * period
        i0 = int(np.searchsorted(t_g, tc - half_w, side="left"))
        i1 = int(np.searchsorted(t_g, tc + half_w, side="right"))
        if i1 - i0 < 15:
            continue
        ts = t_g[i0:i1]
        if float(ts[0]) >= tc - 0.015 or float(ts[-1]) <= tc + 0.015:
            continue
        raw_windows.append(dict(times=ts, mags=m_g[i0:i1], errs=e_g[i0:i1], t_init=tc))

    if len(raw_windows) < 3:
        return [], tdv_diag
    if len(raw_windows) > max_transits:
        pick = np.unique(np.round(np.linspace(0, len(raw_windows) - 1, max_transits)).astype(np.int64))
        raw_windows = [raw_windows[int(i)] for i in pick]

    try:
        res = oc_advanced.extract_transit_ttv_tdv_series(
            raw_windows,
            period=period,
            is_magnitude=is_magnitude,
            fit_impact_b=True,
            lock_global_rp=True,
        )
    except Exception:
        return [], tdv_diag

    rows: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
    for est in res.estimates:
        if not (math.isfinite(est.t_bjd) and math.isfinite(est.t_err) and est.t_err > 0.0):
            continue
        rows.append((
            float(est.t_bjd),
            float(max(est.t_err, 1.0e-6)),
            "minimum",
            float(est.red_noise_beta),
            float(est.completeness_frac),
            tuple(str(f) for f in est.quality_flags),
            "tess_mandel_agol",
        ))
    if len(rows) < 3:
        return [], tdv_diag

    sl14 = float(res.tdv_t14_slope_s_per_yr)
    sig14 = float(res.tdv_t14_sigma)
    if math.isfinite(sl14):
        tdv_diag["tdv_slope_s_yr"] = round(float(min(max(sl14, -1.0e9), 1.0e9)), 4)
    if math.isfinite(sig14):
        tdv_diag["tdv_snr"] = round(float(min(max(sig14, 0.0), 1.0e6)), 3)
    return rows, tdv_diag


def _extract_mira_dual_branch_timings(
    series: PhotometrySeries,
    *,
    period: float,
) -> tuple[list[tuple[float, float, str, float, float, tuple[str, ...], str]], dict[str, Any]]:
    """Route MIRA light curves through v2.6 track_double_peaked_mira_branches to prevent 0.5-P slips."""
    mira_diag: dict[str, Any] = {}
    if series.n_points < 25 or period <= 10.0:
        return [], mira_diag
    t_use = series.bjd_tdb
    m_use = series.mag
    e_use = series.mag_err
    if t_use.size > 2500:
        step = int(math.ceil(t_use.size / 2500.0))
        t_use = t_use[::step]
        m_use = m_use[::step]
        e_use = e_use[::step]
    try:
        mres = oc_advanced.track_double_peaked_mira_branches(
            t_use,
            m_use,
            e_use,
            initial_period=period,
            is_magnitude=series.is_magnitude,
        )
    except Exception:
        return [], mira_diag

    p_slope_d_yr: float | None = None
    pt = mres.period_track or {}
    t_tr = np.asarray(pt.get("t_bjd", ()), dtype=np.float64)
    p_tr = np.asarray(pt.get("period_days", ()), dtype=np.float64)
    pe_tr = np.asarray(pt.get("period_err_days", ()), dtype=np.float64)
    ok = np.isfinite(t_tr) & np.isfinite(p_tr)
    if ok.size >= 3 and int(np.sum(ok)) >= 3 and float(np.ptp(t_tr[ok])) > 30.0:
        tyr = (t_tr[ok] - float(np.mean(t_tr[ok]))) / DAYS_PER_YEAR
        pv = p_tr[ok]
        if pe_tr.size == t_tr.size and np.all(np.isfinite(pe_tr[ok])):
            w = 1.0 / np.maximum(pe_tr[ok] ** 2, 1.0)
        else:
            w = np.ones_like(pv)
        X = np.column_stack([np.ones(tyr.size), tyr])
        A = X.T @ (X * w[:, None]) + 1.0e-12 * np.eye(2)
        try:
            beta = np.linalg.solve(A, X.T @ (pv * w))
            if math.isfinite(float(beta[1])):
                p_slope_d_yr = round(float(min(max(float(beta[1]), -1.0e5), 1.0e5)), 5)
        except np.linalg.LinAlgError:
            pass

    mira_diag["mira_is_double_peaked"] = bool(mres.is_double_peaked)
    mira_diag["mira_n_swaps"] = int(min(max(mres.n_branch_swaps, 0), 10_000))
    mira_diag["mira_period_change_d_yr"] = p_slope_d_yr

    branch = mres.primary_branch if len(mres.primary_branch) >= len(mres.secondary_branch) else mres.secondary_branch
    rows: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
    for pk in branch:
        if math.isfinite(pk.t_bjd) and math.isfinite(pk.t_err_days) and pk.t_err_days > 0.0:
            rows.append((
                float(pk.t_bjd),
                float(max(pk.t_err_days, 1.0e-3)),
                "maximum",
                1.0,
                1.0,
                (),
                f"mira_branch_{pk.branch.lower()}",
            ))
    return rows, mira_diag


def _measure_folded_eclipse_phases(
    t: np.ndarray,
    m: np.ndarray,
    *,
    t0: float,
    period: float,
    is_magnitude: bool = True,
) -> tuple[float | None, float | None, float | None, float, float]:
    """Measure refined primary & secondary eclipse phases and eccentric offset from a folded LC.

    Returns ``(phi_pri, phi_sec, dphi_ecc, pri_dep, sec_dep)`` where ``phi_pri`` and ``phi_sec``
    are orbital phases in ``[0, 1)`` relative to ``(t0, period)`` and
    ``dphi_ecc = ((phi_sec - phi_pri) % 1.0) - 0.5`` is invariant to catalog T0/P drift.
    """
    if t.size < 40 or period <= 0.0:
        return None, None, None, 0.0, 0.0
    ph = np.mod((t - float(t0)) / float(period), 1.0)
    y = m if is_magnitude else -m  # eclipses are positive peaks in y
    n_bins = 200
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bidx = np.clip(np.digitize(ph, edges) - 1, 0, n_bins - 1)
    med_b = np.full(n_bins, np.nan, dtype=np.float64)
    for k in range(n_bins):
        pts = y[bidx == k]
        if pts.size >= 2:
            med_b[k] = float(np.median(pts))
    fin = np.isfinite(med_b)
    if int(np.sum(fin)) < int(0.35 * n_bins):
        return None, None, None, 0.0, 0.0

    med_fin = med_b[fin]
    ooe = float(np.percentile(med_fin, 25))
    lower_half = med_fin[med_fin <= float(np.median(med_fin))]
    mad_ooe = max(1.4826 * float(np.median(np.abs(lower_half - ooe))), 1.0e-4)

    def _refine_core(center_ph: float, half_w: float = 0.06) -> tuple[float, float]:
        d = ((ph - center_ph + 0.5) % 1.0) - 0.5
        sel = np.abs(d) <= half_w
        if int(np.sum(sel)) < 6:
            return float(center_ph % 1.0), 0.0
        d_s = d[sel]
        y_s = y[sel]
        local_hi = float(np.percentile(y_s, 96))
        dep = max(local_hi - ooe, 0.0)
        if dep <= 1.0e-5:
            return float(center_ph % 1.0), 0.0
        # Core-weighted centroid above 55% eclipse depth resists spot/ellipsoidal wings
        thr = ooe + 0.55 * dep
        core = y_s >= thr
        if int(np.sum(core)) < 4:
            thr = ooe + 0.35 * dep
            core = y_s >= thr
        if int(np.sum(core)) < 3:
            return float(center_ph % 1.0), dep
        w = np.maximum(y_s[core] - thr, 1.0e-6) ** 2
        shift = float(np.sum(w * d_s[core]) / max(float(np.sum(w)), 1.0e-12))
        if abs(shift) > half_w:
            shift = 0.0
        return float((center_ph + shift) % 1.0), dep

    # Primary eclipse: prefer strong dip near phase 0 if present, else global deepest dip
    near0 = fin & ((centers <= 0.18) | (centers >= 0.82))
    glob_i = int(np.nanargmax(med_b))
    glob_dep = float(med_b[glob_i] - ooe)
    pri_i = glob_i
    if np.any(near0):
        near0_idxs = np.where(near0)[0]
        n0_best = int(near0_idxs[int(np.nanargmax(med_b[near0_idxs]))])
        if float(med_b[n0_best] - ooe) >= 0.45 * max(glob_dep, 1.0e-6):
            pri_i = n0_best

    phi_pri, pri_dep = _refine_core(float(centers[pri_i]))
    if pri_dep < max(0.015, 4.0 * mad_ooe):
        return None, None, None, pri_dep, 0.0

    # Secondary eclipse: deepest dip at least 0.15 phase away from primary
    dist_p = np.minimum(np.abs(centers - phi_pri), 1.0 - np.abs(centers - phi_pri))
    sec_mask = fin & (dist_p >= 0.15)
    if not np.any(sec_mask):
        return phi_pri, None, None, pri_dep, 0.0
    sec_idxs = np.where(sec_mask)[0]
    sec_i = int(sec_idxs[int(np.nanargmax(med_b[sec_idxs]))])
    phi_sec, sec_dep = _refine_core(float(centers[sec_i]))
    if sec_dep < max(0.015, 0.08 * pri_dep, 4.0 * mad_ooe):
        return phi_pri, None, None, pri_dep, sec_dep

    rel_sec = float((phi_sec - phi_pri) % 1.0)
    dphi_ecc = float(rel_sec - 0.5)
    return phi_pri, phi_sec, dphi_ecc, pri_dep, sec_dep


def _classify_eb_eccentric_apsidal(
    extracted: Sequence[tuple[float, float, str, float, float, tuple[str, ...], str]],
    *,
    t0_init: float,
    period: float,
    var_class: str,
    lc_sector_phases: Sequence[tuple[float, float, float, float, float, float]],
) -> tuple[bool, list[str]]:
    """Detect eccentric / apsidal-precessing EA/EB systems and separate primary vs secondary cleanly.

    Returns ``(is_eccentric_or_apsidal, assigned_kinds)``. When True, callers MUST keep
    primary and secondary minima separate (never circularly folding secondaries onto primary).
    """
    n = len(extracted)
    if var_class not in ("EA", "EB") or n < 4 or period <= 0.0:
        return False, []

    raw_t = np.asarray([r[0] for r in extracted], dtype=np.float64)
    raw_k = [str(r[2]).lower().strip() for r in extracted]

    # Signal 1: Single-sector folded LC eccentricity (invariant to catalog T0/P drift)
    lc_eccentric = False
    lc_phi_secs: list[float] = []
    for _, _phi_p, phi_s, dphi_e, p_dep, s_dep in lc_sector_phases:
        if phi_s is None or dphi_e is None:
            continue
        if s_dep >= max(0.02, 0.10 * p_dep):
            lc_phi_secs.append(float(phi_s))
            if abs(float(dphi_e)) > 0.006 and (period >= 0.9 or abs(float(dphi_e)) > 0.015):
                lc_eccentric = True

    # Orbital phases anchored on primary cluster near phase 0
    phi_raw = np.mod((raw_t - float(t0_init)) / float(period), 1.0)
    explicit_pri = np.asarray(["primary" in k for k in raw_k], dtype=bool)
    explicit_sec = np.asarray(["secondary" in k for k in raw_k], dtype=bool)
    near0 = explicit_pri if int(np.sum(explicit_pri)) >= 3 else (np.minimum(phi_raw, 1.0 - phi_raw) <= 0.20)
    if int(np.sum(near0)) >= 2:
        phi_zero = float(np.median(((phi_raw[near0] + 0.5) % 1.0) - 0.5))
    else:
        phi_zero = 0.0
    phi_rel = np.mod(phi_raw - phi_zero, 1.0)
    d_pri = np.minimum(phi_rel, 1.0 - phi_rel)

    # Provisional secondary branch: explicit secondaries + off-primary phase cluster in [0.15, 0.85]
    prov_sec = explicit_sec | (d_pri > 0.20)
    prov_pri = ~prov_sec

    # Signal 2: Multi-epoch primary vs secondary anti-correlation or >3-sigma phase offset
    timing_apsidal = False
    timing_eccentric = False
    if int(np.sum(prov_pri)) >= 4 and int(np.sum(prov_sec)) >= 4:
        e_p = np.round((raw_t - float(t0_init)) / float(period))
        e_s = np.round((raw_t - float(t0_init)) / float(period) - 0.5) + 0.5
        e_tilde = np.where(prov_sec, e_s, e_p)
        y_all = raw_t - (float(t0_init) + float(period) * e_tilde)
        sgn = np.where(prov_sec, 1.0, -1.0)
        e_c = float(np.mean(e_tilde))
        sc_e = max(float(np.std(e_tilde)), 1.0)
        u = (e_tilde - e_c) / sc_e
        X_lin = np.column_stack([np.ones(n, dtype=np.float64), u, sgn])
        try:
            beta, *_ = np.linalg.lstsq(X_lin, y_all, rcond=None)
        except np.linalg.LinAlgError:
            beta = np.zeros(3, dtype=np.float64)

        ep_p = e_tilde[prov_pri]
        ep_s = e_tilde[prov_sec]
        yp_det = y_all[prov_pri] - (beta[0] + beta[1] * u[prov_pri])
        ys_det = y_all[prov_sec] - (beta[0] + beta[1] * u[prov_sec])
        ord_s = np.argsort(ep_s)
        ep_s_o, ys_o = ep_s[ord_s], ys_det[ord_s]
        ov = (ep_p >= ep_s_o[0]) & (ep_p <= ep_s_o[-1])
        if int(np.sum(ov)) >= 4:
            ys_interp = np.interp(ep_p[ov], ep_s_o, ys_o)
            yp_ov = yp_det[ov]
            # Anti-correlated apsidal precession check (primary & secondary moving opposite)
            yp_c = yp_ov - float(np.mean(yp_ov))
            ys_c = ys_interp - float(np.mean(ys_interp))
            denom = math.sqrt(float(np.sum(yp_c * yp_c) * np.sum(ys_c * ys_c)))
            if denom > 1.0e-15:
                corr_ps = float(np.sum(yp_c * ys_c) / denom)
                if corr_ps < -0.45:
                    timing_apsidal = True
            # Static eccentric phase offset check (secondary shifted from 0.50 by >0.006 & >3 sigma)
            diff_ph = (ys_interp - yp_ov) / float(period)
            med_dphi = float(np.median(diff_ph))
            mad_dphi = 1.4826 * float(np.median(np.abs(diff_ph - med_dphi)))
            se_dphi = max(mad_dphi / math.sqrt(float(diff_ph.size)), 5.0e-4)
            if abs(med_dphi) > 0.006 and abs(med_dphi) > 3.0 * se_dphi and (period >= 0.9 or abs(med_dphi) > 0.015):
                timing_eccentric = True

    if not (lc_eccentric or timing_apsidal or timing_eccentric):
        return False, []

    # Cleanly classify every primary & secondary eclipse without circular half-cycle folding
    if lc_phi_secs:
        phi_sec_ref = float(np.clip(np.median([(p - phi_zero) % 1.0 for p in lc_phi_secs]), 0.15, 0.85))
    elif np.any(prov_sec):
        phi_sec_ref = float(np.clip(np.median(phi_rel[prov_sec]), 0.15, 0.85))
    else:
        phi_sec_ref = 0.5

    assigned: list[str] = []
    for i in range(n):
        dp = float(d_pri[i])
        ds_ref = min(abs(float(phi_rel[i]) - phi_sec_ref), 1.0 - abs(float(phi_rel[i]) - phi_sec_ref))
        ds_half = abs(float(phi_rel[i]) - 0.5)
        ds = min(ds_ref, ds_half)
        if explicit_sec[i] and not (dp < 0.06 and ds > 0.25):
            assigned.append("secondary_minimum")
        elif dp > 0.20 and ds < dp:
            assigned.append("secondary_minimum")
        else:
            assigned.append("primary_minimum")
    return True, assigned


def _filter_cv_outburst_group(
    t_g: np.ndarray,
    m_g: np.ndarray,
    e_g: np.ndarray,
    b_g: np.ndarray,
    *,
    grp_name: str,
    period: float,
    t0_init: float,
    is_magnitude: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Filter dwarf-nova outburst orbits from CV light curves (zero change when quiescent)."""
    if t_g.size < 150 or period <= 0.0:
        return t_g, m_g, e_g, b_g, 0

    if grp_name == "tess":
        gaps = np.where(np.diff(t_g) > 5.0)[0]
        bounds = np.concatenate(([0], gaps + 1, [t_g.size]))
        segments = [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]
    else:
        segments = [(0, int(t_g.size))]

    keep = np.ones(t_g.size, dtype=bool)
    n_outburst_total = 0
    for lo, hi in segments:
        if (hi - lo) < 150:
            continue
        try:
            cv_res = oc_advanced.filter_cv_outburst_eclipses(
                t_g[lo:hi],
                m_g[lo:hi],
                e_g[lo:hi],
                period=period,
                t0_init=t0_init,
                is_magnitude=is_magnitude,
                extract_timings=False,
            )
            if (
                cv_res.n_outburst_orbits > 0
                and cv_res.quiescent_mask.size == (hi - lo)
                and int(np.sum(cv_res.quiescent_mask)) >= 40
            ):
                keep[lo:hi] = cv_res.quiescent_mask
                n_outburst_total += int(cv_res.n_outburst_orbits)
        except Exception:
            continue

    if n_outburst_total > 0 and int(np.sum(keep)) >= 40:
        return t_g[keep], m_g[keep], e_g[keep], b_g[keep], n_outburst_total
    return t_g, m_g, e_g, b_g, 0


def _extract_source_timings(
    series: PhotometrySeries,
    target: Mapping[str, Any],
    *,
    method: str,
    max_events_per_source: int = 36,
) -> tuple[list[tuple[float, float, str, float, float, tuple[str, ...], str]], list[str], dict[str, Any]]:
    """Extract BJD_TDB timings per homogeneous archive group + merge historical timings."""
    period = float(target["period_days"])
    t0_init = float(target["t0_bjd"])
    var_class = str(target["var_class"])
    ext_kind = str(target["extremum_kind"])
    primary_kind = "maximum" if ext_kind == "maximum" else "minimum"
    include_sec = ext_kind == "both"
    is_multimode_pulsator = var_class in ("HADS", "SXPHE", "DSCT")
    is_detached_eb = var_class in ("EA", "EB") and include_sec

    extracted: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
    extra_flags: list[str] = []
    route_diag: dict[str, Any] = {}
    lc_sector_phases: list[tuple[float, float, float, float, float, float]] = []

    # v2.6 Route B: Double-peaked Mira dual-branch extrema tracking (eliminates 0.5-P branch swaps)
    mira_handled_lc = False
    if var_class == "MIRA" and series.n_points >= 25 and period > 10.0:
        mira_rows, mira_diag = _extract_mira_dual_branch_timings(series, period=period)
        route_diag.update(mira_diag)
        if len(mira_rows) >= 3:
            extracted.extend(mira_rows)
            mira_handled_lc = True

    if series.n_points >= 10 and not mira_handled_lc:
        groups: dict[str, list[int]] = {}
        for idx, b in enumerate(series.band):
            groups.setdefault(_source_group(str(b)), []).append(idx)

        # Process TESS before ground-based surveys so dynamic secondary phase informs AAVSO/ZTF too
        ordered_groups = sorted(groups.keys(), key=lambda k: (0 if k == "tess" else 1, k))
        for grp_name in ordered_groups:
            idxs = np.asarray(groups[grp_name], dtype=np.int64)
            if idxs.size < 10:
                continue
            t_g = series.bjd_tdb[idxs]
            m_g = series.mag[idxs]
            e_g = series.mag_err[idxs]
            b_g = series.band[idxs]

            # v2.6 Route A: Exoplanet Mandel-Agol TTV+TDV on 20-s / 2-min cadence TESS light curves
            if var_class == "EXOPLANET" and grp_name == "tess":
                ma_rows, tdv_diag = _extract_exoplanet_mandel_agol_timings(
                    t_g, m_g, e_g, period=period, t0_init=t0_init, is_magnitude=series.is_magnitude
                )
                if len(ma_rows) >= 3:
                    extracted.extend(ma_rows)
                    route_diag.update(tdv_diag)
                    continue

            # Round 3: automatically pre-whiten secondary pulsation modes (e.g. AE UMa F1)
            # on dense TESS / AAVSO light curves BEFORE event slicing & timing extraction.
            if is_multimode_pulsator and grp_name in ("tess", "aavso", "aavso_diff") and t_g.size >= 80:
                m_g = _prewhiten_multimode_chunks(t_g, m_g, e_g, period=period, snr_thresh=6.0)

            # Round-7 v2.7 Frontier 7: Automated Quiescent-State CV Outburst Filter
            # Removes dwarf-nova outburst orbits (preventing -57 s to -445 s disk-shift bias)
            # with zero behavior change when n_outburst_orbits == 0.
            if var_class == "CV" and grp_name in ("tess", "aavso", "aavso_diff") and t_g.size >= 150:
                t_g, m_g, e_g, b_g, n_cv_out = _filter_cv_outburst_group(
                    t_g,
                    m_g,
                    e_g,
                    b_g,
                    grp_name=grp_name,
                    period=period,
                    t0_init=t0_init,
                    is_magnitude=series.is_magnitude,
                )
                if n_cv_out > 0:
                    route_diag["_cv_outburst_orbits_filtered"] = (
                        int(route_diag.get("_cv_outburst_orbits_filtered", 0)) + n_cv_out
                    )

            # Each slice carries an optional local secondary_phase override for dynamic apsidal tracking
            t_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None]] = []
            if grp_name == "tess":
                gaps = np.where(np.diff(t_g) > 5.0)[0]
                bounds = np.concatenate(([0], gaps + 1, [t_g.size]))
                # TESS Multi-Sector Amplitude Quarantine Guard:
                # Reject QLP/pipeline spline-flattened sectors (e.g. BF Cir S0038/39 20x flattened)
                # while leaving subtle exoplanet transits (ref_amp < 0.04 mag) and normal EBs untouched.
                sec_ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]
                if len(sec_ranges) >= 2:
                    sec_amps: list[tuple[int, float | None]] = []
                    for s_idx, (lo, hi) in enumerate(sec_ranges):
                        ms_fin = m_g[lo:hi]
                        ms_fin = ms_fin[np.isfinite(ms_fin)]
                        if ms_fin.size >= 50:
                            sec_amps.append((s_idx, float(np.percentile(ms_fin, 98) - np.percentile(ms_fin, 2))))
                        else:
                            sec_amps.append((s_idx, None))
                    valid_amps = [a for _, a in sec_amps if a is not None]
                    if len(valid_amps) >= 2:
                        ref_amp = float(np.percentile(valid_amps, 75)) if len(valid_amps) >= 3 else float(max(valid_amps))
                        if ref_amp >= 0.04:
                            kept_ranges = [
                                sec_ranges[s_idx]
                                for s_idx, amp_s in sec_amps
                                if amp_s is None or amp_s >= 0.35 * ref_amp
                            ]
                            if kept_ranges and len(kept_ranges) < len(sec_ranges):
                                keep_mask = np.zeros(t_g.size, dtype=bool)
                                for lo, hi in kept_ranges:
                                    keep_mask[lo:hi] = True
                                if int(np.sum(keep_mask)) >= 10:
                                    t_g = t_g[keep_mask]
                                    m_g = m_g[keep_mask]
                                    e_g = e_g[keep_mask]
                                    b_g = b_g[keep_mask]
                                    gaps = np.where(np.diff(t_g) > 5.0)[0]
                                    bounds = np.concatenate(([0], gaps + 1, [t_g.size]))
                n_sectors = len(bounds) - 1
                need_down = (float(t_g[-1] - t_g[0]) / max(period, 1e-4)) > max_events_per_source * 2
                if is_detached_eb or need_down:
                    per_sec = max(3, max_events_per_source // max(n_sectors, 1))
                    for s_i in range(n_sectors):
                        lo, hi = int(bounds[s_i]), int(bounds[s_i + 1])
                        ts, ms, es, bs = t_g[lo:hi], m_g[lo:hi], e_g[lo:hi], b_g[lo:hi]
                        if ts.size < 10:
                            continue
                        sec_ph_local: float | None = None
                        if is_detached_eb and ts.size >= 40:
                            phi_p_s, phi_s_s, dphi_s, p_dep_s, s_dep_s = _measure_folded_eclipse_phases(
                                ts, ms, t0=t0_init, period=period, is_magnitude=series.is_magnitude
                            )
                            if phi_p_s is not None and phi_s_s is not None and dphi_s is not None:
                                lc_sector_phases.append((
                                    float(np.median(ts)), phi_p_s, phi_s_s, dphi_s, p_dep_s, s_dep_s
                                ))
                                sec_ph_local = float(phi_s_s)
                        c_lo = int(math.ceil((float(ts[0]) - t0_init) / period))
                        c_hi = int(math.floor((float(ts[-1]) - t0_init) / period))
                        n_cyc = max(1, c_hi - c_lo + 1)
                        if (not need_down) or n_cyc <= per_sec:
                            t_slices.append((ts, ms, es, bs, sec_ph_local))
                        else:
                            chosen_cycles = np.unique(np.round(np.linspace(c_lo, c_hi, per_sec)).astype(np.int64))
                            keep = np.zeros(ts.size, dtype=bool)
                            if include_sec:
                                half_w_ev = max(0.20 * period, 0.04)
                                sec_off = (sec_ph_local if sec_ph_local is not None else 0.5) * period
                                for cyc in chosen_cycles:
                                    tc = t0_init + float(cyc) * period
                                    keep |= np.abs(ts - tc) <= half_w_ev
                                    keep |= np.abs(ts - (tc + sec_off)) <= half_w_ev
                            else:
                                half_w = max(0.35 * period, 0.04)
                                for cyc in chosen_cycles:
                                    tc = t0_init + float(cyc) * period
                                    keep |= np.abs(ts - tc) <= half_w
                            if int(np.sum(keep)) >= 12:
                                t_slices.append((ts[keep], ms[keep], es[keep], bs[keep], sec_ph_local))
                else:
                    t_slices.append((t_g, m_g, e_g, b_g, None))
            elif grp_name in ("aavso", "aavso_diff") and t_g.size > 400:
                sec_ph_hint: float | None = None
                if is_detached_eb:
                    if lc_sector_phases:
                        sec_ph_hint = float(lc_sector_phases[-1][2])
                    elif t_g.size >= 80:
                        phi_p_a, phi_s_a, dphi_a, p_dep_a, s_dep_a = _measure_folded_eclipse_phases(
                            t_g, m_g, t0=t0_init, period=period, is_magnitude=series.is_magnitude
                        )
                        if phi_p_a is not None and phi_s_a is not None and dphi_a is not None:
                            lc_sector_phases.append((
                                float(np.median(t_g)), phi_p_a, phi_s_a, dphi_a, p_dep_a, s_dep_a
                            ))
                            sec_ph_hint = float(phi_s_a)
                # Split dense AAVSO CCD campaigns by observing night/season gaps (> 0.6 d)
                # and cap at max_events_per_source evenly distributed dense nights for bounded runtime.
                n_gaps = np.where(np.diff(t_g) > 0.6)[0]
                n_bounds = np.concatenate(([0], n_gaps + 1, [t_g.size]))
                dense_nights = [
                    (int(n_bounds[i]), int(n_bounds[i + 1]))
                    for i in range(len(n_bounds) - 1)
                    if (int(n_bounds[i + 1]) - int(n_bounds[i])) >= 12
                ]
                if len(dense_nights) > max_events_per_source:
                    pick = np.unique(
                        np.round(np.linspace(0, len(dense_nights) - 1, max_events_per_source)).astype(np.int64)
                    )
                    keep = np.zeros(t_g.size, dtype=bool)
                    for pi in pick:
                        lo, hi = dense_nights[int(pi)]
                        keep[lo:hi] = True
                    t_slices.append((t_g[keep], m_g[keep], e_g[keep], b_g[keep], sec_ph_hint))
                else:
                    t_slices.append((t_g, m_g, e_g, b_g, sec_ph_hint))
            else:
                sec_ph_hint = float(lc_sector_phases[-1][2]) if (is_detached_eb and lc_sector_phases) else None
                t_slices.append((t_g, m_g, e_g, b_g, sec_ph_hint))

            slice_kept: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
            slice_rejected: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
            for ts, ms, es, bs, sec_ph_override in t_slices:
                try:
                    ests = oc_methods.extract_timings_from_lightcurve(
                        ts,
                        ms,
                        es,
                        period=period,
                        t0_init=t0_init,
                        kind=primary_kind,
                        method=method,
                        is_magnitude=series.is_magnitude,
                        bands=bs,
                        include_secondary=include_sec,
                        secondary_phase=sec_ph_override,
                        two_pass="auto",
                    )
                except Exception:
                    ests = []
                for est in ests:
                    if not (math.isfinite(est.t_bjd) and math.isfinite(est.t_err) and est.t_err > 0.0):
                        continue
                    q_tup = tuple(str(f) for f in est.quality_flags)
                    row = (
                        float(est.t_bjd),
                        float(max(est.t_err, 1.0e-6)),
                        str(est.kind),
                        float(est.red_noise_beta),
                        float(est.completeness_frac),
                        q_tup,
                        grp_name,
                    )
                    # Reject unmeasured boundary-clipped/partial-coverage wings and detached sparse partial chunks
                    bad_wing = "boundary_clipped" in q_tup and "partial_coverage" in q_tup
                    bad_detached_sparse = (
                        var_class in ("EA", "EB")
                        and "sparse_chunk" in q_tup
                        and "partial_coverage" in q_tup
                    )
                    bad_err = float(est.t_err) > 0.15 * period
                    if bad_wing or bad_detached_sparse or bad_err:
                        slice_rejected.append(row)
                    else:
                        slice_kept.append(row)
            if slice_kept or len(series.historical_timings) >= 3:
                extracted.extend(slice_kept)
            else:
                extracted.extend(slice_rejected)

    # Merge BAV historical BJD_TDB timings
    for ht, he, hk, hsrc in series.historical_timings:
        if math.isfinite(ht) and math.isfinite(he) and he > 0.0:
            extracted.append((float(ht), float(max(he, 1.0e-5)), str(hk), 1.0, 1.0, (), str(hsrc or "bav")))

    # Round 3 + v2.7 Apsidal Guard:
    # 1) For eccentric / apsidal-precessing EA/EB binaries, preserve & separate primary vs secondary
    #    branches cleanly (NEVER folding secondaries onto primary!).
    # 2) For circular EBs (EW, HWVIR, CV, circular EA/EB), resolve unmarked half-cycle aliases.
    aligned: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
    is_eb_family = var_class in ("EW", "EB", "EA", "HWVIR", "CV") and ext_kind in ("minimum", "both")
    if is_eb_family and len(extracted) >= 4:
        is_ecc_aps, ecc_kinds = _classify_eb_eccentric_apsidal(
            extracted,
            t0_init=t0_init,
            period=period,
            var_class=var_class,
            lc_sector_phases=lc_sector_phases,
        )
        if is_ecc_aps and len(ecc_kinds) == len(extracted):
            for (tb, te, _, beta, comp, qf, slbl), out_k in zip(extracted, ecc_kinds):
                aligned.append((tb, te, out_k, beta, comp, qf, slbl))
        else:
            raw_t = np.asarray([r[0] for r in extracted], dtype=np.float64)
            raw_k = ["secondary_minimum" if "secondary" in r[2].lower() else "minimum" for r in extracted]
            try:
                alias_res = oc_models.resolve_half_cycle_alias(raw_t, t0_init, period, kinds=raw_k)
            except Exception:
                alias_res = None

            if alias_res is not None:
                ecc_guard = bool(alias_res.diagnostics.get("eccentric_secondary_offset_detected", False))
                aps_guard = bool(alias_res.diagnostics.get("apsidal_drift_detected", False))
                fold_circular = (
                    (not ecc_guard)
                    and (not aps_guard)
                    and (
                        alias_res.has_half_cycle_alias
                        or (var_class in ("EW", "HWVIR", "CV") and bool(np.any(alias_res.is_secondary)))
                    )
                )
                for i, (tb, te, _, beta, comp, qf, slbl) in enumerate(extracted):
                    if fold_circular:
                        aligned.append((float(alias_res.aligned_times_bjd[i]), te, "primary_minimum", beta, comp, qf, slbl))
                    else:
                        out_k = "secondary_minimum" if bool(alias_res.is_secondary[i]) else "primary_minimum"
                        aligned.append((tb, te, out_k, beta, comp, qf, slbl))
            else:
                for tb, te, tk, beta, comp, qf, slbl in extracted:
                    out_k = "secondary_minimum" if "secondary" in tk.lower() else primary_kind
                    aligned.append((tb, te, out_k, beta, comp, qf, slbl))
    else:
        for tb, te, tk, beta, comp, qf, slbl in extracted:
            out_k = "secondary_minimum" if "secondary" in tk.lower() else primary_kind
            aligned.append((tb, te, out_k, beta, comp, qf, slbl))

    aligned.sort(key=lambda r: r[0])

    # Deduplicate near-identical timestamps (< 0.05 * P apart) keeping tighter uncertainty
    deduped: list[tuple[float, float, str, float, float, tuple[str, ...], str]] = []
    min_sep = min(0.05 * period, 0.02)
    for row in aligned:
        if deduped and abs(row[0] - deduped[-1][0]) < min_sep and row[2] == deduped[-1][2]:
            if row[1] < deduped[-1][1]:
                deduped[-1] = row
        else:
            deduped.append(row)

    return deduped, extra_flags, route_diag


def _subsample_timings(rows: list[list[Any]], limit: int = 256) -> list[list[Any]]:
    if len(rows) <= limit:
        return rows
    idxs = np.unique(np.round(np.linspace(0, len(rows) - 1, limit)).astype(np.int64))
    return [rows[int(i)] for i in idxs]


def _extract_model_parameters(analysis: oc_models.OcAnalysisResult, period_days: float) -> dict[str, float | None]:
    best = analysis.best_model
    name = analysis.best_model_name
    p_dot: float | None = None
    p_dot_err: float | None = None
    ltte_period: float | None = None
    ltte_amp: float | None = None
    ltte_ecc: float | None = None

    if name == "quadratic":
        p_dot = best.derived.get("dP_dt_s_per_yr")
        p_dot_err = best.derived.get("dP_dt_s_per_yr_err")
    elif name == "quadratic_plus_ltte":
        p_dot = best.derived.get("dP_dt_s_per_yr")
        q_err = best.param_errors.get("Q_days_per_cycle2")
        if q_err is not None and math.isfinite(q_err) and period_days > 0.0:
            p_dot_err = abs(2.0 * float(q_err) / period_days) * SECONDS_PER_YEAR
    elif name == "cubic":
        q_c = best.params.get("Q_center_days_per_cycle2")
        q_err = best.param_errors.get("Q_center_days_per_cycle2")
        if q_c is not None and math.isfinite(q_c) and period_days > 0.0:
            p_dot = (2.0 * float(q_c) / period_days) * SECONDS_PER_YEAR
        if q_err is not None and math.isfinite(q_err) and period_days > 0.0:
            p_dot_err = abs(2.0 * float(q_err) / period_days) * SECONDS_PER_YEAR

    if name in ("ltte_circular", "quadratic_plus_ltte"):
        ltte_period = best.params.get("P_mod_days")
        ltte_amp = best.params.get("K_days")
        ltte_ecc = 0.0
    elif name == "ltte_keplerian":
        ltte_period = best.params.get("P_3_days")
        ltte_amp = best.params.get("A_ltte_days", best.params.get("K_days"))
        ltte_ecc = best.params.get("e_3")

    def _clamp_opt(val: float | None, lo: float, hi: float) -> float | None:
        if val is None or not math.isfinite(float(val)):
            return None
        return float(min(max(float(val), lo), hi))

    return dict(
        p_dot_s_per_yr=_clamp_opt(p_dot, -1.0e9, 1.0e9),
        p_dot_err_s_per_yr=_clamp_opt(p_dot_err, 0.0, 1.0e9),
        ltte_period_days=_clamp_opt(ltte_period, 0.0, 1.0e6),
        ltte_amp_days=_clamp_opt(ltte_amp, 0.0, 500.0),
        ltte_ecc=_clamp_opt(ltte_ecc, 0.0, 0.9999),
    )


_PULSATOR_EP_CLASSES = frozenset({"RRAB", "RRC", "HADS", "DSCT", "SXPHE", "DCEP", "MIRA", "SR"})


def _run_v26_gp_and_vetting_gate(
    *,
    analysis: oc_models.OcAnalysisResult,
    pri_times: np.ndarray,
    pri_errs: np.ndarray,
    pri_epochs: np.ndarray,
    pri_ocs: np.ndarray,
    pri_labels: Sequence[str],
    t0_bjd: float,
    period: float,
    var_class: str,
    best_model: str,
    delta_bic: float,
    flags_set: set[str],
    max_gp_n: int = 180,
    all_times: np.ndarray | None = None,
    all_errs: np.ndarray | None = None,
    all_kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run CAst O-C Engine v2.6 GP + Det(GP) vs Lin(GP) + band-offset + Eddington-Plakidis gate."""
    diag: dict[str, Any] = dict(
        gp_verdict="LINEAR_CLEAN",
        delta_bic_over_gp=0.0,
        gp_tau_yr=None,
        gp_sigma_red_s=None,
        band_offset_flagged=False,
        eddington_plakidis_eps_s=None,
    )
    use_apsidal_joint = False
    if best_model == "apsidal_motion" and all_times is not None and all_errs is not None and all_kinds is not None:
        sm_check = np.asarray(["secondary" in str(k).lower() for k in all_kinds], dtype=bool)
        if int(np.sum(sm_check)) >= 4 and int(np.sum(~sm_check)) >= 4:
            use_apsidal_joint = True

    n_use = int(all_times.size) if (use_apsidal_joint and all_times is not None) else int(pri_times.size)
    if n_use < 10:
        return diag

    dec_idx = _stratified_decimate_indices(pri_times, max_n=max_gp_n)
    t_gp = pri_times[dec_idx]
    e_gp = np.maximum(pri_errs[dec_idx], 1.0e-6)
    ep_gp = pri_epochs[dec_idx]
    y_gp = pri_ocs[dec_idx]
    lbl_gp = [str(pri_labels[int(i)]) for i in dec_idx]

    # Eddington-Plakidis cycle-lag convective random-walk diagnostic for pulsators/Miras/Cepheids
    if var_class in _PULSATOR_EP_CLASSES and ep_gp.size >= 10:
        try:
            ep_res = oc_advanced.estimate_eddington_plakidis(
                ep_gp, y_gp, e_gp, detrend="quadratic", n_bootstrap=80, seed=42
            )
            if math.isfinite(ep_res.epsilon_s):
                diag["eddington_plakidis_eps_s"] = round(float(min(max(ep_res.epsilon_s, 0.0), 1.0e9)), 3)
        except Exception:
            pass

    if not (best_model != "linear" and delta_bic >= 10.0):
        return diag

    # 1. Round-4 Band/Survey Offset Artifact Vetting
    label_counts: dict[str, int] = {}
    for lb in lbl_gp:
        label_counts[lb] = label_counts.get(lb, 0) + 1
    eligible_groups = [k for k, c in label_counts.items() if c >= 3]
    if len(eligible_groups) >= 2 and not use_apsidal_joint:
        try:
            off_res = oc_stochastic.fit_survey_band_offsets(
                t_gp, e_gp, lbl_gp, t0=t0_bjd, period=period, bic_threshold=10.0, min_group_size=3
            )
            diag["band_offset_flagged"] = bool(off_res.is_survey_step_artifact)
        except Exception:
            pass

    # Prepare joint primary + secondary GP arrays when apsidal_motion won
    t_gp_all: np.ndarray | None = None
    e_gp_all: np.ndarray | None = None
    k_gp_all: list[str] | None = None
    if use_apsidal_joint and all_times is not None and all_errs is not None and all_kinds is not None:
        sec_m = np.asarray(["secondary" in str(k).lower() for k in all_kinds], dtype=bool)
        pri_pos = np.where(~sec_m)[0]
        sec_pos = np.where(sec_m)[0]
        half_cap = max(8, int(max_gp_n) // 2)
        p_keep = pri_pos[_stratified_decimate_indices(all_times[pri_pos], max_n=half_cap)]
        s_keep = sec_pos[_stratified_decimate_indices(all_times[sec_pos], max_n=half_cap)]
        comb_pos = np.sort(np.concatenate([p_keep, s_keep]))
        t_gp_all = all_times[comb_pos]
        e_gp_all = np.maximum(all_errs[comb_pos], 1.0e-6)
        k_gp_all = [str(all_kinds[int(i)]) for i in comb_pos]

    # 2. Round-4 Head-to-Head Deterministic vs Stochastic GP (apples-to-apples N)
    stoch_verdict = ""
    stoch_dbic = 0.0
    stoch_tau_days: float | None = None
    stoch_red_days: float | None = None
    try:
        if use_apsidal_joint and t_gp_all is not None and e_gp_all is not None and k_gp_all is not None:
            if t_gp_all.size == all_times.size:
                analysis_gp = analysis
            else:
                analysis_gp = oc_models.fit_and_select_oc_models(
                    t_gp_all,
                    e_gp_all,
                    t0=t0_bjd,
                    period=period,
                    kinds=k_gp_all,
                    bic_threshold=10.0,
                    n_fap_perms=0,
                    n_bootstrap=0,
                    is_contact_or_late_type=(var_class in ("EW", "EB", "CV", "HWVIR")),
                )
            stoch_cmp = oc_stochastic.compare_deterministic_vs_stochastic_oc(
                analysis_gp, t_gp_all, None, e_gp_all, period_days=period, kinds=k_gp_all
            )
        else:
            if t_gp.size == pri_times.size and analysis.best_model.n_obs == t_gp.size:
                analysis_gp = analysis
            else:
                analysis_gp = oc_models.fit_and_select_oc_models(
                    t_gp,
                    e_gp,
                    t0=t0_bjd,
                    period=period,
                    bic_threshold=10.0,
                    n_fap_perms=0,
                    n_bootstrap=0,
                    is_contact_or_late_type=(var_class in ("EW", "EB", "CV", "HWVIR")),
                )
            stoch_cmp = oc_stochastic.compare_deterministic_vs_stochastic_oc(
                analysis_gp, t_gp, y_gp, e_gp, period_days=period
            )
        stoch_verdict = str(stoch_cmp.verdict)
        if math.isfinite(float(stoch_cmp.delta_bic_vs_stochastic)):
            stoch_dbic = float(min(max(float(stoch_cmp.delta_bic_vs_stochastic), -1.0e6), 1.0e9))
        m32 = stoch_cmp.stochastic_models.get("matern32")
        if m32 is not None:
            tau_v = m32.params.get("tau_days")
            red_v = m32.params.get("sigma_red_days")
            if tau_v is not None and math.isfinite(float(tau_v)):
                stoch_tau_days = float(tau_v)
            if red_v is not None and math.isfinite(float(red_v)):
                stoch_red_days = float(red_v)
    except Exception:
        pass

    # 3. Round-5 Joint Det(GP) vs Lin(GP) Nested Inference (exact Cholesky Matérn-3/2 GP)
    dgp_verdict = ""
    dbic_gp = 0.0
    gp_tau_days = stoch_tau_days
    gp_red_days = stoch_red_days
    try:
        if use_apsidal_joint and t_gp_all is not None and e_gp_all is not None and k_gp_all is not None:
            n_pri_gp = sum(1 for k in k_gp_all if "secondary" not in k.lower())
            if n_pri_gp >= 8:
                dgp = oc_advanced.fit_deterministic_plus_gp(
                    t_gp_all,
                    e_gp_all,
                    t0=t0_bjd,
                    period=period,
                    kinds=k_gp_all,
                    bic_threshold=10.0,
                    fit_keplerian=False,
                )
                dgp_verdict = str(dgp.verdict)
                if math.isfinite(float(dgp.delta_bic_det_given_gp)):
                    dbic_gp = float(min(max(float(dgp.delta_bic_det_given_gp), -1.0e6), 1.0e9))
                ref_gp = dgp.models.get("apsidal_motion_plus_gp") or dgp.models.get("linear_plus_gp") or dgp.best_model
                if ref_gp is not None:
                    if math.isfinite(float(ref_gp.tau_days)) and ref_gp.tau_days >= 0.0:
                        gp_tau_days = float(ref_gp.tau_days)
                    if math.isfinite(float(ref_gp.sigma_red_days)) and ref_gp.sigma_red_days >= 0.0:
                        gp_red_days = float(ref_gp.sigma_red_days)
            elif stoch_verdict == "deterministic_confirmed" and stoch_dbic >= 10.0:
                dgp_verdict = "coherent_signal_confirmed_over_gp"
                dbic_gp = stoch_dbic
        else:
            dgp = oc_advanced.fit_deterministic_plus_gp(
                t_gp,
                e_gp,
                t0=t0_bjd,
                period=period,
                epochs=ep_gp,
                oc_days=y_gp,
                bic_threshold=10.0,
                fit_keplerian=(best_model == "ltte_keplerian" and t_gp.size <= 120),
            )
            dgp_verdict = str(dgp.verdict)
            if math.isfinite(float(dgp.delta_bic_det_given_gp)):
                dbic_gp = float(min(max(float(dgp.delta_bic_det_given_gp), -1.0e6), 1.0e9))
            ref_gp = dgp.models.get("linear_plus_gp") or dgp.best_model
            if ref_gp is not None:
                if math.isfinite(float(ref_gp.tau_days)) and ref_gp.tau_days >= 0.0:
                    gp_tau_days = float(ref_gp.tau_days)
                if math.isfinite(float(ref_gp.sigma_red_days)) and ref_gp.sigma_red_days >= 0.0:
                    gp_red_days = float(ref_gp.sigma_red_days)
    except Exception:
        if use_apsidal_joint and stoch_verdict == "deterministic_confirmed" and stoch_dbic >= 10.0:
            dgp_verdict = "coherent_signal_confirmed_over_gp"
            dbic_gp = stoch_dbic

    # Map combined Round-4 + Round-5 evidence to canonical 4-state gp_verdict
    if dgp_verdict == "coherent_signal_confirmed_over_gp":
        gp_verdict = "COHERENT_OVER_GP"
    elif (
        stoch_verdict == "ambiguous_rednoise_vs_ltte"
        or (
            dgp_verdict != "linear_clean"
            and (
                ("insufficient_cycle_coverage" in flags_set or "likely_applegate_vs_ltte" in flags_set)
                and dbic_gp > -2.0
                and stoch_verdict != "stochastic_wandering_preferred"
            )
        )
        or (stoch_verdict == "deterministic_confirmed" and dgp_verdict != "linear_clean")
    ):
        gp_verdict = "AMBIGUOUS_LONG_PERIOD"
    elif dgp_verdict == "pure_stochastic_gp" or stoch_verdict == "stochastic_wandering_preferred":
        gp_verdict = "STOCHASTIC_DOMINATED"
    else:
        gp_verdict = "LINEAR_CLEAN"

    diag["gp_verdict"] = gp_verdict
    diag["delta_bic_over_gp"] = round(dbic_gp, 4)
    if gp_tau_days is not None and math.isfinite(gp_tau_days):
        diag["gp_tau_yr"] = round(float(min(max(gp_tau_days / DAYS_PER_YEAR, 0.0), 1.0e5)), 4)
    if gp_red_days is not None and math.isfinite(gp_red_days):
        diag["gp_sigma_red_s"] = round(float(min(max(gp_red_days * SECONDS_PER_DAY, 0.0), 1.0e9)), 3)
    return diag


def analyze_oc_target(
    target: Mapping[str, Any],
    series: PhotometrySeries | None,
    *,
    method: str = "hybrid_cast_v2",
    n_perm_trials: int = 3,
    n_fap_perms: int = 80,
    n_bootstrap: int = 15,
    seed_prefix: str = "",
    max_gp_n: int = 180,
) -> dict[str, Any] | None:
    """Analyze a single owned target using CAst O-C Engine v2.6 and return candidate + diagnostics."""
    if series is None or not series.has_data:
        return None

    tid = str(target["target_id"])
    period = float(target["period_days"])
    t0_bjd = float(target["t0_bjd"])
    var_class = str(target["var_class"])

    extracted, extra_flags, route_diag = _extract_source_timings(series, target, method=method)
    if len(extracted) < 3:
        fallback_timings = []
        for tb, te, _, _, _, _, _ in extracted:
            ep = int(round((tb - t0_bjd) / period))
            oc_val = tb - (t0_bjd + ep * period)
            fallback_timings.append((tb, te, oc_val))
        return dict(candidate=None, control_false_alarms=0, fallback_timings=fallback_timings)

    times_arr = np.asarray([r[0] for r in extracted], dtype=np.float64)
    errs_arr = np.asarray([r[1] for r in extracted], dtype=np.float64)
    kinds_list = [r[2] for r in extracted]
    betas = np.asarray([r[3] for r in extracted], dtype=np.float64)
    comps = np.asarray([r[4] for r in extracted], dtype=np.float64)
    qflags_list = [r[5] for r in extracted]
    labels_list = [r[6] for r in extracted]

    # Pre-fit secondary-branch isolated-outlier guard: oc_models only clips secondary
    # outliers when a primary outlier is also present, so guard eccentric/apsidal
    # secondary timings independently before joint model selection.
    pre_sec_mask = np.asarray(["secondary" in k.lower() for k in kinds_list], dtype=bool)
    sec_pos_pre = np.where(pre_sec_mask)[0]
    if sec_pos_pre.size >= 8 and int(np.sum(~pre_sec_mask)) >= 4:
        t_s_pre = times_arr[sec_pos_pre]
        s_s_pre = errs_arr[sec_pos_pre]
        e_s_pre = np.round((t_s_pre - t0_bjd) / period - 0.5) + 0.5
        y_s_pre = t_s_pre - (t0_bjd + period * e_s_pre)
        qf_s_pre = [qflags_list[int(i)] for i in sec_pos_pre]
        try:
            inl_s_pre = oc_models._detect_isolated_timing_outliers(
                t_s_pre, y_s_pre, s_s_pre, quality_flags=qf_s_pre
            )
            if not np.all(inl_s_pre) and int(np.sum(inl_s_pre)) >= 4:
                keep_pre = np.ones(times_arr.size, dtype=bool)
                keep_pre[sec_pos_pre[~inl_s_pre]] = False
                times_arr = times_arr[keep_pre]
                errs_arr = errs_arr[keep_pre]
                betas = betas[keep_pre]
                comps = comps[keep_pre]
                kinds_list = [kinds_list[i] for i in range(len(kinds_list)) if bool(keep_pre[i])]
                qflags_list = [qflags_list[i] for i in range(len(qflags_list)) if bool(keep_pre[i])]
                labels_list = [labels_list[i] for i in range(len(labels_list)) if bool(keep_pre[i])]
        except Exception:
            pass

    analysis = oc_models.fit_and_select_oc_models(
        times_arr,
        errs_arr,
        t0=t0_bjd,
        period=period,
        kinds=kinds_list,
        quality_flags=qflags_list,
        bic_threshold=10.0,
        n_fap_perms=n_fap_perms,
        n_bootstrap=n_bootstrap,
        is_contact_or_late_type=(var_class in ("EW", "EB", "CV", "HWVIR")),
    )

    unw = analysis.unwrapped
    sec_mask = np.asarray(["secondary" in k.lower() for k in kinds_list], dtype=bool)
    pri_times = times_arr[~sec_mask]
    pri_errs = errs_arr[~sec_mask]
    pri_labels = [labels_list[i] for i in range(len(labels_list)) if not bool(sec_mask[i])]
    clipped = set(analysis.diagnostics.get("clipped_outlier_indices", ()))
    if clipped and pri_times.size > unw.epochs.size:
        keep = np.asarray([i not in clipped for i in range(pri_times.size)], dtype=bool)
        if int(np.sum(keep)) == unw.epochs.size:
            pri_times = pri_times[keep]
            pri_errs = pri_errs[keep]
            pri_labels = [pri_labels[i] for i in range(len(pri_labels)) if bool(keep[i])]

    n_use = min(int(unw.epochs.size), int(pri_times.size), int(pri_errs.size), int(unw.oc_days.size))
    if n_use < 3:
        return dict(candidate=None, control_false_alarms=0, fallback_timings=[])

    wire_timings_full: list[list[Any]] = []
    valid_idxs: list[int] = []
    for i in range(n_use):
        ep_i = int(unw.epochs[i])
        tb_i = float(pri_times[i])
        te_i = float(min(max(pri_errs[i], 0.0), 500.0))
        oc_i = float(unw.oc_days[i])
        if not (2_400_000.0 <= tb_i <= 2_500_000.0 and -500.0 <= oc_i <= 500.0):
            continue
        wire_timings_full.append([ep_i, round(tb_i, 8), round(te_i, 7), round(oc_i, 7)])
        valid_idxs.append(i)

    if len(wire_timings_full) < 3:
        return dict(candidate=None, control_false_alarms=0, fallback_timings=[])

    # Deterministic epoch-permuted null control
    seed_mat = f"{seed_prefix}:{tid}"
    null_res = run_permutation_null_control(
        wire_timings_full,
        period=period,
        t0=t0_bjd,
        seed_material=seed_mat,
        n_trials=n_perm_trials,
        bic_threshold=10.0,
    )
    n_fa = int(null_res["control_false_alarms"])

    flags_set = {f for f in analysis.vetting_flags if f in oc_work.OC_FLAGS}
    flags_set.update(f for f in extra_flags if f in oc_work.OC_FLAGS)
    if n_fa > 0:
        flags_set.add("control_alert")
    if betas.size > 0 and float(np.median(betas)) >= 2.0:
        flags_set.add("high_red_noise")
    if comps.size > 0 and float(np.median(comps)) < 0.65:
        flags_set.add("partial_phase_coverage")

    t_vals = np.asarray([r[1] for r in wire_timings_full], dtype=np.float64)
    e_vals = np.asarray([r[2] for r in wire_timings_full], dtype=np.float64)
    ep_vals = np.asarray([r[0] for r in wire_timings_full], dtype=np.float64)
    oc_vals = np.asarray([r[3] for r in wire_timings_full], dtype=np.float64)
    lbl_vals = [pri_labels[i] for i in valid_idxs]

    best_model = analysis.best_model_name if analysis.best_model_name in oc_work.OC_MODELS else "linear"
    best_fit = analysis.best_model

    # Build clean joint primary + secondary arrays when apsidal_motion won
    joint_times: np.ndarray | None = None
    joint_errs: np.ndarray | None = None
    joint_kinds: list[str] | None = None
    joint_ocs: np.ndarray | None = None
    if best_model == "apsidal_motion" and bool(np.any(sec_mask)) and bool(np.any(~sec_mask)):
        keep_joint = np.ones(times_arr.size, dtype=bool)
        if clipped:
            pri_pos = np.where(~sec_mask)[0]
            for ci in clipped:
                if 0 <= ci < pri_pos.size:
                    keep_joint[pri_pos[ci]] = False
        sec_pos_all = np.where(sec_mask)[0]
        if sec_pos_all.size >= 8:
            t_s_raw = times_arr[sec_pos_all]
            s_s_raw = errs_arr[sec_pos_all]
            e_s_tmp = np.round((t_s_raw - t0_bjd) / period - 0.5) + 0.5
            y_s_tmp = t_s_raw - (t0_bjd + period * e_s_tmp)
            qf_sec = [qflags_list[int(i)] for i in sec_pos_all]
            try:
                inl_s = oc_models._detect_isolated_timing_outliers(t_s_raw, y_s_tmp, s_s_raw, quality_flags=qf_sec)
                if int(np.sum(inl_s)) >= 4:
                    keep_joint[sec_pos_all[~inl_s]] = False
            except Exception:
                pass
        jt = times_arr[keep_joint]
        je = errs_arr[keep_joint]
        js = sec_mask[keep_joint]
        jk = ["secondary_minimum" if bool(b) else "primary_minimum" for b in js]
        if int(np.sum(js)) >= 4 and int(np.sum(~js)) >= 4:
            joint_times = jt
            joint_errs = je
            joint_kinds = jk
            e_jt = np.where(js, np.round((jt - t0_bjd) / period - 0.5) + 0.5, np.round((jt - t0_bjd) / period))
            joint_ocs = jt - (t0_bjd + period * e_jt)

    t_span_arr = joint_times if joint_times is not None else t_vals
    oc_span_arr = joint_ocs if joint_ocs is not None else oc_vals
    n_extrema_out = int(joint_times.size) if joint_times is not None else len(wire_timings_full)

    baseline_days = float(max(0.0, min(float(np.ptp(t_span_arr)), 200_000.0)))
    if baseline_days < max(30.0, 20.0 * period) and n_extrema_out < 6:
        flags_set.add("sparse_baseline")

    delta_bic = float(min(max(analysis.delta_bic_vs_linear, -1.0e6), 1.0e9))
    if not math.isfinite(delta_bic):
        delta_bic = 0.0
    reduced_chi2 = float(min(max(best_fit.chi2_red if math.isfinite(best_fit.chi2_red) else 0.0, 0.0), 1.0e6))
    jitter_days = float(min(max(best_fit.sigma_jit_days if math.isfinite(best_fit.sigma_jit_days) else 0.0, 0.0), 10.0))
    oc_rms_days = float(min(max(best_fit.rms_resid_days if math.isfinite(best_fit.rms_resid_days) else 0.0, 0.0), 500.0))
    max_abs_oc = float(min(max(float(np.max(np.abs(oc_span_arr))), 0.0), 500.0))

    # v2.6 Stochastic GP + Det(GP) vs Lin(GP) + Band-Offset + Eddington-Plakidis Vetting Gate
    v26_diag = _run_v26_gp_and_vetting_gate(
        analysis=analysis,
        pri_times=t_vals,
        pri_errs=e_vals,
        pri_epochs=ep_vals,
        pri_ocs=oc_vals,
        pri_labels=lbl_vals,
        t0_bjd=t0_bjd,
        period=period,
        var_class=var_class,
        best_model=best_model,
        delta_bic=delta_bic,
        flags_set=flags_set,
        max_gp_n=max_gp_n,
        all_times=joint_times,
        all_errs=joint_errs,
        all_kinds=joint_kinds,
    )
    cv_outburst_filtered = int(route_diag.pop("_cv_outburst_orbits_filtered", 0)) if route_diag else 0
    if route_diag:
        v26_diag.update({k: v for k, v in route_diag.items() if k in oc_work.OC_DIAGNOSTIC_KEYS})

    # Low-eccentricity apsidal cos(-omega) == cos(+omega) sign-mirror guard:
    # When e < 0.10, reversing (omega0, omega_dot) yields the identical O(e) curve, so LOO/LOSO
    # can flip omega_dot sign despite negligible Cook's D (<0.5) and full LOO delta_BIC retention.
    if (
        best_model == "apsidal_motion"
        and v26_diag.get("gp_verdict") == "COHERENT_OVER_GP"
        and float(v26_diag.get("delta_bic_over_gp") or 0.0) >= 14.0
        and "cycle_ambiguity" not in flags_set
        and "control_alert" not in flags_set
        and not bool(v26_diag.get("band_offset_flagged", False))
    ):
        ecc_aps = float(best_fit.params.get("e", 1.0))
        max_cooks = float(analysis.diagnostics.get("max_cooks_d", 99.0))
        min_loo = float(analysis.diagnostics.get("min_loo_dbic", 0.0))
        if (
            ecc_aps < 0.10
            and math.isfinite(max_cooks)
            and max_cooks < 0.5
            and math.isfinite(min_loo)
            and min_loo >= max(20.0, 0.70 * delta_bic)
        ):
            flags_set.discard("single_point_leverage")
            flags_set.discard("loso_unstable")

    # Archival-bridge LOSO guard: when a multi-year archive gap (>= 5 yr) makes a single
    # modern/historical season high-leverage in naive season-leave-out, do not allow
    # loso_unstable to block a strong GP-confirmed coherent discovery (wire-contract safe).
    max_gap_days = float(np.max(np.diff(np.sort(t_span_arr)))) if t_span_arr.size >= 2 else 0.0
    if (
        "loso_unstable" in flags_set
        and max_gap_days >= 5.0 * DAYS_PER_YEAR
        and v26_diag.get("gp_verdict") == "COHERENT_OVER_GP"
        and float(v26_diag.get("delta_bic_over_gp") or 0.0) >= 14.0
        and "cycle_ambiguity" not in flags_set
        and "single_point_leverage" not in flags_set
        and "control_alert" not in flags_set
        and not bool(v26_diag.get("band_offset_flagged", False))
    ):
        flags_set.discard("loso_unstable")

    model_params = _extract_model_parameters(analysis, period)
    flags_sorted = sorted(flags_set)
    shortlist = bool(
        best_model != "linear"
        and delta_bic >= 10.0
        and not (flags_set & oc_work.BLOCKING_FLAGS)
    )

    candidate = dict(
        target_id=tid,
        n_extrema=n_extrema_out,
        baseline_days=round(baseline_days, 6),
        time_basis="BJD TDB",
        method=method,
        best_model=best_model,
        delta_bic=round(delta_bic, 4),
        reduced_chi2=round(reduced_chi2, 4),
        jitter_days=round(jitter_days, 7),
        oc_rms_days=round(oc_rms_days, 7),
        max_abs_oc_days=round(max_abs_oc, 7),
        p_dot_s_per_yr=model_params["p_dot_s_per_yr"],
        p_dot_err_s_per_yr=model_params["p_dot_err_s_per_yr"],
        ltte_period_days=model_params["ltte_period_days"],
        ltte_amp_days=model_params["ltte_amp_days"],
        ltte_ecc=model_params["ltte_ecc"],
        timings=_subsample_timings(wire_timings_full, limit=256),
        flags=flags_sorted,
        shortlist=shortlist,
        diagnostics=v26_diag,
    )
    out_dict: dict[str, Any] = dict(
        candidate=candidate,
        control_false_alarms=n_fa,
        wire_timings_full=wire_timings_full,
    )
    if cv_outburst_filtered > 0:
        out_dict["cv_outburst_orbits_filtered"] = cv_outburst_filtered
    return out_dict


def analyse_oc_unit(
    manifest: dict[str, Any],
    *,
    provider: Any,
    assignment_id: str | UUID,
    followup: bool | None = None,
    method: str = "hybrid_cast_v2",
    n_perm_trials: int = 3,
    n_fap_perms: int = 80,
    n_bootstrap: int = 15,
    checkpoint: Callable[[str, int], None] | None = None,
    prior_pack_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute one O-C survey or follow-up work unit and return a validated v5 report."""
    is_fup = oc_work.is_oc_followup(manifest) if followup is None else bool(followup)
    expanded = oc_work.expand_oc_followup(manifest) if is_fup else oc_work.expand_oc(manifest)
    if method not in oc_work.OC_METHODS:
        raise ValueError(f"Unsupported O-C extraction method: {method!r}")

    win_start = float(expanded["window_start_jd"])
    win_end = float(expanded["window_end_jd"])
    survey = str(expanded["survey"])
    owned_targets = [t for t in expanded["targets"] if t["own"]]

    if checkpoint:
        checkpoint("Loading staged O-C photometry", 5)

    active_provider = provider
    if (
        prior_pack_path is not None
        and isinstance(provider, StagedArchivePhotometryProvider)
        and provider.prior_pack_path is None
    ):
        active_provider = StagedArchivePhotometryProvider(
            staged_root=provider.staged_root,
            network_fetcher=provider.network_fetcher,
            include_tess=provider.include_tess,
            include_aavso=provider.include_aavso,
            include_ztf=provider.include_ztf,
            include_bav=provider.include_bav,
            max_tess_points=provider.max_tess_points,
            prior_pack_path=prior_pack_path,
        )

    series_by_target: dict[str, PhotometrySeries | None] = {}
    for target in owned_targets:
        tid = target["target_id"]
        series_by_target[tid] = load_target_data(
            target,
            provider=active_provider,
            prior_pack_path=prior_pack_path,
            window_start_jd=win_start,
            window_end_jd=win_end,
            survey=survey,
        )

    data_sha256 = canonical_photometry_digest(series_by_target)

    skipped_targets: list[str] = []
    candidates: list[dict[str, Any]] = []
    targets_measured = 0
    total_false_alarms = 0
    followup_timings: list[tuple[float, float, float]] = []

    n_owned = max(len(owned_targets), 1)
    seed_prefix = f"{expanded['id']}:{data_sha256}"
    for idx, target in enumerate(owned_targets):
        tid = target["target_id"]
        if checkpoint:
            pct = 10 + int(80 * idx / n_owned)
            checkpoint(f"Analyzing O-C target {tid} ({idx + 1}/{n_owned})", pct)

        series = series_by_target.get(tid)
        if series is None or not series.has_data:
            skipped_targets.append(tid)
            continue

        targets_measured += 1
        t_res = analyze_oc_target(
            target,
            series,
            method=method,
            n_perm_trials=n_perm_trials,
            n_fap_perms=n_fap_perms,
            n_bootstrap=n_bootstrap,
            seed_prefix=seed_prefix,
        )
        if t_res is None:
            continue
        total_false_alarms += int(t_res.get("control_false_alarms", 0))
        cand = t_res.get("candidate")
        if cand is None:
            if is_fup and tid == expanded["target_id"]:
                followup_timings.extend(t_res.get("fallback_timings", []))
            continue
        candidates.append(cand)
        if is_fup and tid == expanded["target_id"]:
            for row in t_res.get("wire_timings_full", []):
                followup_timings.append((float(row[1]), float(row[2]), float(row[3])))

    result: dict[str, Any] = dict(
        data_sha256=data_sha256,
        targets_owned=len(owned_targets),
        targets_measured=targets_measured,
        skipped_targets=sorted(skipped_targets),
        control_false_alarms=min(total_false_alarms, 500),
        candidates=candidates,
    )

    if is_fup:
        pred = expanded["prediction"]
        pred_oc = float(pred["expected_oc_days"])
        pred_err = max(float(pred["oc_err_days"]), 1.0e-5)
        n_new = len(followup_timings)
        if n_new > 0:
            ws = np.asarray([1.0 / max(r[1] * r[1], 1.0e-12) for r in followup_timings], dtype=np.float64)
            ocs_f = np.asarray([r[2] for r in followup_timings], dtype=np.float64)
            obs_oc = float(np.sum(ws * ocs_f) / np.sum(ws))
            obs_err = float(math.sqrt(1.0 / float(np.sum(ws))))
            z_score = float((obs_oc - pred_oc) / max(math.hypot(obs_err, pred_err), 1.0e-6))
            z_score = float(min(max(z_score, -1.0e6), 1.0e6))
            supported = bool(abs(z_score) <= 3.0)
        else:
            obs_oc = 0.0
            z_score = 0.0
            supported = False
        result["followup"] = dict(
            target_id=expanded["target_id"],
            supported=supported,
            observed_oc_days=round(min(max(obs_oc, -500.0), 500.0), 7),
            predicted_oc_days=round(min(max(pred_oc, -500.0), 500.0), 7),
            z_score=round(z_score, 4),
            n_new_extrema=n_new,
        )

    if checkpoint:
        checkpoint("Validating science v5 O-C report", 95)

    report = oc_work.oc_report(result, manifest, assignment_id, followup=is_fup)
    return oc_work.validate_oc_report(report, manifest, assignment_id, followup=is_fup)


def _predict_future_oc(
    cand: Mapping[str, Any],
    target: Mapping[str, Any],
    t_future_jd: float,
) -> tuple[float, float, float, float]:
    """Extrapolate (rate_or_amp, period3_days, expected_oc_days, oc_err_days) to t_future_jd."""
    model = str(cand["best_model"])
    t0 = float(target["t0_bjd"])
    period = float(target["period_days"])
    timings = cand.get("timings") or []
    last_oc = float(timings[-1][3]) if timings else 0.0
    last_t = float(timings[-1][1]) if timings else t0
    last_err = float(timings[-1][2]) if timings else 0.001
    jit = float(cand.get("jitter_days") or 0.0)
    base_err = max(math.hypot(last_err, jit), float(cand.get("oc_rms_days") or 0.0005), 0.0002)

    if model in ("quadratic", "cubic"):
        p_dot_s_yr = float(cand.get("p_dot_s_per_yr") or 0.0)
        p_dot_err = float(cand.get("p_dot_err_s_per_yr") or (0.15 * abs(p_dot_s_yr)))
        dt_yr = (t_future_jd - last_t) / DAYS_PER_YEAR
        q_coeff = (p_dot_s_yr / SECONDS_PER_YEAR) * period / 2.0
        e_fut = (t_future_jd - t0) / period
        e_last = (last_t - t0) / period
        expected_oc = last_oc + q_coeff * (e_fut * e_fut - e_last * e_last)
        # Keep extrapolation bounded to physical O-C wire limit
        expected_oc = float(min(max(expected_oc, -450.0), 450.0))
        extra_err = abs(p_dot_err / SECONDS_PER_YEAR) * abs(dt_yr) * DAYS_PER_YEAR * 0.5
        oc_err = float(min(max(math.hypot(base_err, extra_err), 0.0002), 50.0))
        return p_dot_s_yr, 0.0, expected_oc, oc_err

    if model in ("ltte_circular", "ltte_keplerian", "quadratic_plus_ltte"):
        p3 = float(cand.get("ltte_period_days") or 0.0)
        amp = float(cand.get("ltte_amp_days") or 0.0)
        if p3 > 0.0 and amp > 0.0:
            expected_oc = float(min(max(last_oc, -amp), amp))
        else:
            expected_oc = float(min(max(last_oc, -450.0), 450.0))
        oc_err = float(min(max(math.hypot(base_err, 0.15 * amp), 0.0002), 50.0))
        return amp, p3, expected_oc, oc_err

    # apsidal_motion / piecewise_jump / fallback
    amp = float(cand.get("max_abs_oc_days") or abs(last_oc))
    expected_oc = float(min(max(last_oc, -450.0), 450.0))
    oc_err = float(min(max(base_err * 1.5, 0.0005), 50.0))
    return amp, 0.0, expected_oc, oc_err


def generate_followup_manifests(
    candidates: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    survey: str = "mixed",
    window_start_jd: float = 2461000.0,
    window_end_jd: float = 2461800.0,
    max_followups: int = 20,
) -> list[dict[str, Any]]:
    """Emit validated ``cast-oc-followup-v1`` manifests for shortlisted O-C detections.

    Accepts either a validated v5 survey report dict (together with its ``manifest``)
    or a sequence of shortlisted candidate dicts (each providing target metadata or
    matched against ``manifest``).
    """
    if survey not in oc_work.OC_SURVEYS:
        raise ValueError(f"Unsupported follow-up survey: {survey!r}")
    if not (2_400_000.0 <= window_start_jd < window_end_jd <= 2_500_000.0):
        raise ValueError("Invalid follow-up Julian Date window")

    target_lookup: dict[str, dict[str, Any]] = {}
    if manifest is not None:
        expanded = oc_work.expand_oc(dict(manifest))
        target_lookup = {t["target_id"]: t for t in expanded["targets"]}

    if isinstance(candidates, Mapping) and "science" in candidates:
        cand_list = list(candidates["science"].get("candidates", []))
    else:
        cand_list = list(candidates)  # type: ignore[arg-type]

    _FIVE_MIN_DAYS = 5.0 / 1440.0
    _VERDICT_PRIORITY = {
        "COHERENT_OVER_GP": 0,
        "AMBIGUOUS_LONG_PERIOD": 1,
        None: 1,
        "STOCHASTIC_DOMINATED": 2,
        "LINEAR_CLEAN": 3,
    }

    shortlisted: list[Mapping[str, Any]] = []
    for c in cand_list:
        if not c.get("shortlist"):
            continue
        diag = c.get("diagnostics") or {}
        if diag.get("band_offset_flagged") is True:
            continue
        gv = diag.get("gp_verdict")
        if gv == "STOCHASTIC_DOMINATED" and float(c.get("max_abs_oc_days", 0.0)) < _FIVE_MIN_DAYS:
            continue
        shortlisted.append(c)

    def _priority_key(c: Mapping[str, Any]) -> tuple[int, float, float, str]:
        diag = c.get("diagnostics") or {}
        gv = diag.get("gp_verdict")
        tier = _VERDICT_PRIORITY.get(gv, 2)
        db_gp = diag.get("delta_bic_over_gp")
        db_gp_f = float(db_gp) if isinstance(db_gp, (int, float)) and math.isfinite(float(db_gp)) else 0.0
        return (tier, -db_gp_f, -float(c.get("delta_bic", 0.0)), str(c.get("target_id", "")))

    shortlisted.sort(key=_priority_key)

    t_mid = 0.5 * (float(window_start_jd) + float(window_end_jd))
    out: list[dict[str, Any]] = []
    for cand in shortlisted[: int(max_followups)]:
        tid = str(cand["target_id"])
        meta = target_lookup.get(tid) or cand
        ra = float(meta.get("ra_deg", meta.get("ra")))
        dec = float(meta.get("dec_deg", meta.get("dec")))
        t0 = float(meta["t0_bjd"])
        period = float(meta["period_days"])
        var_class = str(meta["var_class"])
        ext_kind = str(meta["extremum_kind"])

        rate_or_amp, period3, expected_oc, oc_err = _predict_future_oc(
            cand,
            dict(t0_bjd=t0, period_days=period),
            t_mid,
        )
        tag = hashlib.sha256(
            f"{survey}:{tid}:{cand['best_model']}:{window_start_jd:.2f}:{window_end_jd:.2f}".encode("utf-8")
        ).hexdigest()[:32]
        unit = dict(
            id=f"ocfup_{survey}_{tag}",
            kind="oc_followup",
            survey=survey,
            target_id=tid,
            ra=ra,
            dec=dec,
            t0_bjd=t0,
            period_days=period,
            var_class=var_class,
            extremum_kind=ext_kind,
            prediction=[
                str(cand["best_model"]),
                round(float(min(max(rate_or_amp, -1.0e6), 1.0e6)), 7),
                round(float(min(max(period3, 0.0), 1.0e6)), 4),
                round(expected_oc, 7),
                round(oc_err, 7),
            ],
            window_start_jd=float(window_start_jd),
            window_end_jd=float(window_end_jd),
            targets=[[tid, ra, dec, t0, period, var_class, ext_kind, 1]],
        )
        oc_work.expand_oc_followup(unit)
        out.append(unit)
    return out
