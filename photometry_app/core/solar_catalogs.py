"""Offline ephemerides, known sungrazer/reported catalogs, and SkyBoT screening
for the CAst Multi-Observatory Solar Comet & Asteroid Survey.
"""
from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from astropy.time import Time
import numpy as np

from photometry_app.core import discovery_screening

AU_KM = 149_597_870.7
RSUN_KM = 695_700.0
GM_SUN_KM3_S2 = 1.32712440018e11
# J2000 mean obliquity of the ecliptic (IAU 1976 / 2006)
OBLIQUITY_J2000_RAD = math.radians(23.43929111111111)
# IAU 2015 Carrington solar north pole in ICRF/J2000
SOLAR_POLE_RA_RAD = math.radians(286.13)
SOLAR_POLE_DEC_RAD = math.radians(63.87)
SOLAR_POLE_VEC = np.array([
    math.cos(SOLAR_POLE_DEC_RAD) * math.cos(SOLAR_POLE_RA_RAD),
    math.cos(SOLAR_POLE_DEC_RAD) * math.sin(SOLAR_POLE_RA_RAD),
    math.sin(SOLAR_POLE_DEC_RAD),
], dtype=float)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DE440S_PATH = DATA_DIR / "sky_atlas_de440s.bsp"
KNOWN_COMETS_PATH = DATA_DIR / "solar_known_comets.json"

PLANET_SPECS = (
    ("Mercury", 1, 199, "mercury"),
    ("Venus", 2, 299, "venus"),
    ("Mars", 4, 4, "mars"),
    ("Jupiter", 5, 5, "jupiter"),
    ("Saturn", 6, 6, "saturn"),
    ("Uranus", 7, 7, "uranus"),
    ("Neptune", 8, 8, "neptune"),
)


@lru_cache(maxsize=1)
def _load_de440s():
    if not DE440S_PATH.is_file():
        return None
    try:
        from jplephem.spk import SPK
        return SPK.open(str(DE440S_PATH))
    except Exception:
        return None


def _hae_to_icrf_km(hae_km: np.ndarray) -> np.ndarray:
    """Rotate Heliocentric Aries Ecliptic (J2000) vector into ICRF equatorial J2000."""
    c = math.cos(OBLIQUITY_J2000_RAD)
    s = math.sin(OBLIQUITY_J2000_RAD)
    x, y, z = float(hae_km[0]), float(hae_km[1]), float(hae_km[2])
    return np.array([x, c * y - s * z, s * y + c * z], dtype=float)


def _body_heliocentric_icrf_km(jd_tdb: float, body_name: str, bary_id: int, target_id: int) -> np.ndarray:
    """Return heliocentric ICRF (J2000 equatorial) position in km for a solar-system body."""
    spk = _load_de440s()
    if spk is not None:
        seg0 = spk[0, 10]
        if seg0.start_jd <= jd_tdb <= seg0.end_jd:
            sun = spk[0, 10].compute(jd_tdb)
            if bary_id == 10:
                return np.zeros(3, dtype=float)
            if bary_id == 3 and target_id == 399:
                pos = spk[0, 3].compute(jd_tdb) + spk[3, 399].compute(jd_tdb)
            elif bary_id in (1, 2) and target_id != bary_id:
                pos = spk[0, bary_id].compute(jd_tdb) + spk[bary_id, target_id].compute(jd_tdb)
            else:
                pos = spk[0, bary_id].compute(jd_tdb)
            return np.asarray(pos - sun, dtype=float)
    # Offline Astropy analytical fallback (covers 1996-2050 without downloads)
    t = Time(jd_tdb, format="jd", scale="tdb")
    with solar_system_ephemeris.set("builtin"):
        sun_xyz = get_body_barycentric("sun", t).xyz.to_value("km")
        if body_name == "sun":
            return np.zeros(3, dtype=float)
        body_xyz = get_body_barycentric(body_name, t).xyz.to_value("km")
    return np.asarray(body_xyz - sun_xyz, dtype=float)


def earth_heliocentric_icrf_km(jd_utc: float) -> np.ndarray:
    """Earth heliocentric ICRF position in km."""
    jd_tdb = float(Time(jd_utc, format="jd", scale="utc").tdb.jd)
    return _body_heliocentric_icrf_km(jd_tdb, "earth", 3, 399)


def spacecraft_heliocentric_icrf_km(
    jd_utc: float,
    hae_xyz_km: Sequence[float] | None = None,
    *,
    l1_offset: bool = False,
) -> np.ndarray:
    """Spacecraft heliocentric ICRF position in km.

    Uses FITS HAE_OBS vector when present; otherwise defaults to Earth (or Sun-Earth L1).
    """
    if hae_xyz_km is not None and len(hae_xyz_km) == 3 and all(math.isfinite(float(v)) for v in hae_xyz_km):
        vec = _hae_to_icrf_km(np.asarray(hae_xyz_km, dtype=float))
        if np.linalg.norm(vec) > 1.0e6:
            return vec
    earth = earth_heliocentric_icrf_km(jd_utc)
    if l1_offset:
        # Sun-Earth L1 sits ~0.01 AU (~1.5e6 km) sunward of Earth.
        return earth * 0.99
    return earth


def vector_to_radec(vec_km: np.ndarray) -> tuple[float, float]:
    """Convert 3D ICRF vector to (ra_deg, dec_deg)."""
    norm = float(np.linalg.norm(vec_km))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("Invalid ICRF vector")
    x, y, z = vec_km / norm
    ra = math.degrees(math.atan2(y, x)) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, float(z)))))
    return ra, dec


def sun_apparent_geometry(
    jd_utc: float,
    hae_xyz_km: Sequence[float] | None = None,
    *,
    l1_offset: bool = False,
) -> dict[str, float]:
    """Return Sun apparent ICRF (ra_deg, dec_deg), distance (km), angular radius (arcsec),
    and solar north-pole position angle p_angle_deg (East of Celestial North).
    """
    obs_helio = spacecraft_heliocentric_icrf_km(jd_utc, hae_xyz_km, l1_offset=l1_offset)
    to_sun = -obs_helio
    dsun_km = float(np.linalg.norm(to_sun))
    ra_deg, dec_deg = vector_to_radec(to_sun)
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    east = np.array([-math.sin(ra_r), math.cos(ra_r), 0.0], dtype=float)
    north = np.array([
        -math.sin(dec_r) * math.cos(ra_r),
        -math.sin(dec_r) * math.sin(ra_r),
        math.cos(dec_r),
    ], dtype=float)
    p_angle_deg = math.degrees(math.atan2(float(SOLAR_POLE_VEC @ east), float(SOLAR_POLE_VEC @ north)))
    rsun_arcsec = math.degrees(math.asin(min(0.999, RSUN_KM / dsun_km))) * 3600.0
    return {
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "dsun_km": dsun_km,
        "rsun_arcsec": rsun_arcsec,
        "p_angle_deg": p_angle_deg,
    }


def planet_positions_for_observer(
    jd_utc: float,
    hae_xyz_km: Sequence[float] | None = None,
    *,
    l1_offset: bool = False,
) -> list[dict[str, float | str]]:
    """Return apparent ICRF (RA, Dec) and distance for Mercury–Neptune as seen from the spacecraft."""
    jd_tdb = float(Time(jd_utc, format="jd", scale="utc").tdb.jd)
    obs_helio = spacecraft_heliocentric_icrf_km(jd_utc, hae_xyz_km, l1_offset=l1_offset)
    out: list[dict[str, float | str]] = []
    for name, bary_id, target_id, ast_name in PLANET_SPECS:
        body_helio = _body_heliocentric_icrf_km(jd_tdb, ast_name, bary_id, target_id)
        rel = body_helio - obs_helio
        ra_deg, dec_deg = vector_to_radec(rel)
        out.append({
            "name": name,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "distance_au": float(np.linalg.norm(rel)) / AU_KM,
        })
    return out


def sky_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle angular distance in arcseconds."""
    d1, d2 = math.radians(dec1), math.radians(dec2)
    s = math.sin((d1 - d2) * 0.5) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(math.radians(ra1 - ra2) * 0.5) ** 2
    return 7200.0 * math.degrees(math.asin(math.sqrt(min(1.0, max(0.0, s)))))


@lru_cache(maxsize=4)
def load_known_sungrazer_catalog(path: str | None = None) -> list[dict[str, Any]]:
    """Load bundled offline snapshot of confirmed Sungrazer comets and public reports."""
    src = Path(path) if path else KNOWN_COMETS_PATH
    if not src.is_file():
        return []
    try:
        payload = json.loads(src.read_text(encoding="utf-8"))
        entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
        return list(entries) if isinstance(entries, list) else []
    except Exception:
        return []


def match_known_sungrazer(
    epoch_jd_utc: float,
    ra_deg: float,
    dec_deg: float,
    *,
    x_px: float | None = None,
    y_px: float | None = None,
    instrument: str = "",
    catalog: Sequence[Mapping[str, Any]] | None = None,
    time_tol_days: float = 0.75,
    ang_tol_arcsec: float = 1800.0,
) -> dict[str, Any] | None:
    """Check whether a candidate coincides in time & position with a known or reported sungrazer."""
    entries = load_known_sungrazer_catalog() if catalog is None else catalog
    if not entries:
        return None
    best = None
    best_metric = float("inf")
    for entry in entries:
        ejd = entry.get("jd_utc")
        if ejd is None:
            continue
        dt = abs(float(ejd) - float(epoch_jd_utc))
        # Entries with exact positional tracks use tighter 0.35-day window; date-only entries use 0.75-day.
        has_pos = entry.get("ra_deg") is not None and entry.get("dec_deg") is not None
        has_px = entry.get("x_px") is not None and entry.get("y_px") is not None
        limit_dt = 0.35 if (has_pos or has_px) else time_tol_days
        if dt > limit_dt:
            continue
        if has_pos:
            sep = sky_separation_arcsec(ra_deg, dec_deg, float(entry["ra_deg"]), float(entry["dec_deg"]))
            if sep <= ang_tol_arcsec and sep < best_metric:
                best_metric = sep
                best = {
                    "status": str(entry.get("status") or "known_comet"),
                    "name": str(entry.get("name") or entry.get("id") or "SOHO/Sungrazer"),
                    "family": str(entry.get("family") or ""),
                    "sep_arcsec": round(sep, 1),
                }
        elif has_px and x_px is not None and y_px is not None and (
            not entry.get("instrument") or entry.get("instrument") == instrument
        ):
            # Compare pixel coordinate on same instrument (e.g. Chang 54 reported C2 candidates)
            pdist = math.hypot(float(entry["x_px"]) - float(x_px), float(entry["y_px"]) - float(y_px))
            if pdist <= 45.0 and pdist < best_metric:
                best_metric = pdist
                best = {
                    "status": str(entry.get("status") or "previously_reported"),
                    "name": str(entry.get("name") or entry.get("id") or "Reported candidate"),
                    "family": str(entry.get("family") or ""),
                    "sep_px": round(pdist, 1),
                }
        elif best is None and dt <= 0.35 and str(entry.get("instrument", "")) in ("", instrument):
            # Date-only confirmed sungrazer hit: flag as possible match only if same day & family
            # (Caller can decide whether to treat date-only match as 'possible' vs 'known'.)
            best = {
                "status": "possible_known_comet",
                "name": str(entry.get("name") or "Known Sungrazer (date match)"),
                "family": str(entry.get("family") or ""),
                "dt_hours": round(dt * 24.0, 2),
            }
    return best


def classify_solar_object(
    *,
    r_rsun: float,
    pa_deg: float,
    vr_rsun_h: float,
    vt_rsun_h: float,
    speed_as_h: float,
    day_of_year: float,
) -> str:
    """Heuristic physical class tag for a moving solar/heliospheric candidate.

    - kreutz_like: inward-moving sungrazer within the seasonal Kreutz approach corridor
      (projected solar south/southwest-to-southeast seasonal swing, inward radial motion,
      high heliocentric-projected speed).
    - non_kreutz_comet: inward/outward fast near-Sun mover outside the Kreutz corridor
      (Meyer, Marsden, Kracht, Machholz-complex, sporadic sungrazer/sunskirter).
    - asteroid_like: slower heliocentric/ecliptic mover (typically >10 R_sun / >2.5 deg
      elongation, modest sky-plane rate < 300 arcsec/h or predominantly tangential/ecliptic).
    """
    # Seasonal Kreutz approach PA in helioprojective coordinates (degrees CCW from Solar North):
    # Kreutz perihelion sits near ecliptic longitude ~283 deg (June = South-West ~210 deg,
    # Dec = South-East ~150 deg, with ~+/-40 deg breadth across sub-fragments).
    kreutz_center_pa = 180.0 + 32.0 * math.sin(2.0 * math.pi * (day_of_year - 75.0) / 365.25)
    dpa = abs((pa_deg - kreutz_center_pa + 180.0) % 360.0 - 180.0)
    total_v_rsun_h = math.hypot(vr_rsun_h, vt_rsun_h)
    # Near-Sun fast movers (inside ~35 R_sun)
    if r_rsun <= 35.0 and total_v_rsun_h >= 0.12:
        # Inward motion toward Sun (vr < -0.05 R_sun/h)
        if vr_rsun_h < -0.05 and dpa <= 48.0 and total_v_rsun_h >= 0.18:
            return "kreutz_like"
        return "non_kreutz_comet"
    # Wide-field heliospheric imagers (HI1, HI2, PUNCH WFI, WISPR, SoloHI) or outer C3
    if speed_as_h <= 280.0 and r_rsun >= 10.0:
        return "asteroid_like"
    if total_v_rsun_h >= 0.10:
        return "non_kreutz_comet"
    return "unclassified"


def screen_tracks_skybot(
    tracks: Sequence[dict[str, Any]],
    *,
    epoch_jd_utc: float,
    field_ra_deg: float,
    field_dec_deg: float,
    radius_deg: float,
    observer_code: str = "500",
    match_arcsec: float = 300.0,
) -> tuple[bool, dict[str, tuple[str, str]]]:
    """Optional SkyBoT cone screen for Earth-vicinity spacecraft (SOHO=249, GOES-19/PUNCH=500).

    Uses compact 0.25-deg per-candidate cones to avoid ecliptic timeouts near the Sun.
    Returns (covered: bool, verdicts: {track_id: (status, name)}).
    Never raises on network outage — returns (False, {}) so callers handle offline mode cleanly.
    """
    if not tracks:
        return True, {}
    import requests

    verdicts: dict[str, tuple[str, str]] = {}
    covered_all = True
    cone_deg = max(0.20, min(0.35, float(radius_deg)))
    with requests.Session() as session:
        for t in tracks[:12]:
            ra_t = float(t["ra_deg"]) % 360.0
            dec_t = float(t["dec_deg"])
            params = {
                "-ra": f"{ra_t:.6f}",
                "-dec": f"{dec_t:.6f}",
                "-rd": f"{cone_deg:.4f}",
                "-ep": f"{float(epoch_jd_utc):.8f}",
                "-observer": str(observer_code),
                "-filter": 0,
                "-objFilter": "111",
                "-refsys": "EQJ2000",
                "-output": "basic",
                "-mime": "votable",
                "-from": "CAst",
            }
            try:
                resp = session.get(discovery_screening._URL, params=params, timeout=(8, 15))
                resp.raise_for_status()
                _, preds = discovery_screening._parse_cone(resp.content, params)
                best_sep = float("inf")
                best_name = ""
                for obj in preds:
                    sep = sky_separation_arcsec(ra_t, dec_t, float(obj["ra_deg"]), float(obj["dec_deg"]))
                    if sep < best_sep:
                        best_sep = sep
                        best_name = str(obj.get("name") or "")
                if best_sep <= match_arcsec and best_name:
                    verdicts[t["id"]] = ("known_catalog", best_name)
                else:
                    verdicts[t["id"]] = ("unmatched", "")
            except Exception:
                covered_all = False
                verdicts[t["id"]] = ("unverified", "")
    return covered_all, verdicts
