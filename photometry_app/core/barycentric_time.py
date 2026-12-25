"""Offline barycentric time conversions (JD/HJD/MJD -> BJD_TDB).

Follows Eastman, Siverd & Gaudi (2010, PASP 122, 935) using Astropy's built-in
solar-system ephemeris and strictly offline IERS settings (zero network calls).
"""

from __future__ import annotations

from typing import Sequence
import warnings

from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.exceptions import AstropyWarning
import numpy as np

try:
    from erfa import ErfaWarning
except Exception:  # pragma: no cover - fallback if erfa warning class unavailable
    ErfaWarning = UserWarning  # type: ignore[misc, assignment]


MJD_OFFSET = 2400000.5
BTJD_OFFSET = 2457000.0
RJD_OFFSET = 2400000.0
GAIA_TCB_EPOCH_OFFSET = 2455197.5  # Gaia J2010.0 BJD_TCB reference epoch
IAU_T0_TAI_JD = 2443144.5003725    # 1977 Jan 1.0 TAI (IAU 2006 Res. B3)
IAU_LB_RATE = 1.550519768e-8       # 1 - d(TDB)/d(TCB)
IAU_TDB0_SECONDS = -6.55e-5
SECONDS_PER_DAY = 86400.0

_GEOCENTER = EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m)


def _normalize_basis(time_basis: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in str(time_basis or "").strip().lower())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def _resolve_location(location: EarthLocation | tuple[float, float, float] | None) -> EarthLocation:
    if location is None:
        return _GEOCENTER
    if isinstance(location, EarthLocation):
        return location
    if isinstance(location, (tuple, list)) and len(location) == 3:
        lon_deg, lat_deg, height_m = location
        return EarthLocation(lon=float(lon_deg) * u.deg, lat=float(lat_deg) * u.deg, height=float(height_m) * u.m)
    raise TypeError("location must be an astropy EarthLocation, (lon_deg, lat_deg, height_m) tuple, or None.")


def _as_float_array(values: float | int | np.ndarray | Sequence[float]) -> tuple[np.ndarray, bool]:
    is_scalar = np.ndim(values) == 0
    arr = np.asarray(values, dtype=np.float64)
    if is_scalar:
        arr = arr.reshape(1)
    return arr, is_scalar


def _format_output(result: np.ndarray, is_scalar: bool) -> float | np.ndarray:
    if is_scalar:
        return float(result[0])
    return result


def _offline_context():
    return iers.conf.set_temp("auto_download", False)


def _offline_light_travel_time(
    times: Time,
    target: SkyCoord,
    site: EarthLocation,
    *,
    kind: str,
):
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            return times.light_travel_time(target, location=site, kind=kind, ephemeris="builtin")


def _offline_tdb_jd(times: Time) -> np.ndarray:
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            return np.asarray(times.tdb.jd, dtype=np.float64)


def jd_utc_to_bjd_tdb(
    jd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Convert geocentric/topocentric JD_UTC to BJD_TDB (vectorized, offline)."""
    arr, is_scalar = _as_float_array(jd_utc)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return _format_output(out, is_scalar)

    site = _resolve_location(location)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    valid = arr[finite_mask]

    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            t_utc = Time(valid, format="jd", scale="utc")
            ltt_bary = t_utc.light_travel_time(target, location=site, kind="barycentric", ephemeris="builtin")
            bjd = np.asarray((t_utc.tdb + ltt_bary).jd, dtype=np.float64)

    out[finite_mask] = bjd
    return _format_output(out, is_scalar)


def mjd_utc_to_bjd_tdb(
    mjd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Convert MJD_UTC (JD - 2400000.5) to BJD_TDB."""
    arr, is_scalar = _as_float_array(mjd_utc)
    jd = arr + MJD_OFFSET
    result = jd_utc_to_bjd_tdb(jd, ra_deg, dec_deg, location=location)
    if is_scalar:
        return float(np.asarray(result).reshape(-1)[0])
    return np.asarray(result, dtype=np.float64)


def hjd_utc_to_bjd_tdb(
    hjd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Convert HJD_UTC to BJD_TDB by inverting heliocentric delay then applying barycentric TDB."""
    arr, is_scalar = _as_float_array(hjd_utc)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return _format_output(out, is_scalar)

    site = _resolve_location(location)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    valid = arr[finite_mask]

    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            t_helio = Time(valid, format="jd", scale="utc")
            t_obs = t_helio
            for _ in range(3):
                ltt_helio = t_obs.light_travel_time(target, location=site, kind="heliocentric", ephemeris="builtin")
                t_obs = t_helio - ltt_helio
            ltt_bary = t_obs.light_travel_time(target, location=site, kind="barycentric", ephemeris="builtin")
            bjd = np.asarray((t_obs.tdb + ltt_bary).jd, dtype=np.float64)

    out[finite_mask] = bjd
    return _format_output(out, is_scalar)


def hjd_tt_to_bjd_tdb(
    hjd_tt: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Convert HJD_TT (or HJD_TDB) to BJD_TDB (pure barycentric-minus-heliocentric offset)."""
    arr, is_scalar = _as_float_array(hjd_tt)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return _format_output(out, is_scalar)

    site = _resolve_location(location)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    valid = arr[finite_mask]

    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            t_helio = Time(valid, format="jd", scale="tt")
            t_obs = t_helio
            for _ in range(3):
                ltt_helio = t_obs.light_travel_time(target, location=site, kind="heliocentric", ephemeris="builtin")
                t_obs = t_helio - ltt_helio
            ltt_bary = t_obs.light_travel_time(target, location=site, kind="barycentric", ephemeris="builtin")
            bjd = np.asarray((t_obs.tdb + ltt_bary).jd, dtype=np.float64)

    out[finite_mask] = bjd
    return _format_output(out, is_scalar)


def bjd_utc_to_bjd_tdb(
    bjd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Convert BJD_UTC to BJD_TDB (leap seconds + 32.184 s + relativistic TDB-TT)."""
    arr, is_scalar = _as_float_array(bjd_utc)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return _format_output(out, is_scalar)

    site = _resolve_location(location)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    valid = arr[finite_mask]

    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ErfaWarning)
            warnings.simplefilter("ignore", category=AstropyWarning)
            warnings.simplefilter("ignore", category=iers.IERSDegradedAccuracyWarning)
            t_bary_utc = Time(valid, format="jd", scale="utc")
            t_obs = t_bary_utc
            for _ in range(3):
                ltt_bary = t_obs.light_travel_time(target, location=site, kind="barycentric", ephemeris="builtin")
                t_obs = t_bary_utc - ltt_bary
            ltt_bary = t_obs.light_travel_time(target, location=site, kind="barycentric", ephemeris="builtin")
            bjd = np.asarray((t_obs.tdb + ltt_bary).jd, dtype=np.float64)

    out[finite_mask] = bjd
    return _format_output(out, is_scalar)


def gaia_tcb_to_bjd_tdb(
    jd_tcb: float | int | np.ndarray | Sequence[float],
    *,
    is_gaia_offset: bool = False,
) -> float | np.ndarray:
    """Convert BJD_TCB (e.g., Gaia DR3 epoch photometry) to BJD_TDB using IAU 2006 Res. B3.

    Applies the exact linear TCB->TDB rate:
      BJD_TDB = JD_TCB - 1.550519768e-8 * (JD_TCB - 2443144.5003725) - 6.55e-5 / 86400
    which accounts for Gaia's systematic -19.2 s (2016) to -23.5 s (2025) TCB offset.
    Set `is_gaia_offset=True` if input times are Gaia J2010.0 offsets (BJD_TCB - 2455197.5).
    """
    arr, is_scalar = _as_float_array(jd_tcb)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return _format_output(out, is_scalar)

    full_tcb = arr[finite_mask] + (GAIA_TCB_EPOCH_OFFSET if is_gaia_offset else 0.0)
    delta_days = -IAU_LB_RATE * (full_tcb - IAU_T0_TAI_JD) + (IAU_TDB0_SECONDS / SECONDS_PER_DAY)
    out[finite_mask] = full_tcb + delta_days
    return _format_output(out, is_scalar)


def gaia_epoch_to_bjd_tdb(
    gaia_tcb_days: float | int | np.ndarray | Sequence[float],
) -> float | np.ndarray:
    """Convert Gaia J2010.0 epoch photometry times (BJD_TCB - 2455197.5) directly to BJD_TDB."""
    return gaia_tcb_to_bjd_tdb(gaia_tcb_days, is_gaia_offset=True)


def bjd_tdb_minus_hjd_utc_days(
    hjd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Return (BJD_TDB - HJD_UTC) in days."""
    arr, is_scalar = _as_float_array(hjd_utc)
    bjd = np.asarray(hjd_utc_to_bjd_tdb(arr, ra_deg, dec_deg, location=location), dtype=np.float64)
    delta = bjd - arr
    return _format_output(delta, is_scalar)


def bjd_tdb_minus_hjd_utc_seconds(
    hjd_utc: float | int | np.ndarray | Sequence[float],
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Return (BJD_TDB - HJD_UTC) in seconds (~65-70 s TT-UTC plus up to +/-4 s barycentric offset)."""
    delta_days = bjd_tdb_minus_hjd_utc_days(hjd_utc, ra_deg, dec_deg, location=location)
    if np.ndim(delta_days) == 0:
        return float(delta_days) * SECONDS_PER_DAY
    return np.asarray(delta_days, dtype=np.float64) * SECONDS_PER_DAY


def standardize_times_to_bjd_tdb(
    times: float | int | np.ndarray | Sequence[float],
    time_basis: str,
    ra_deg: float,
    dec_deg: float,
    location: EarthLocation | tuple[float, float, float] | None = None,
) -> float | np.ndarray:
    """Standardize timestamps from common astronomical bases into BJD_TDB.

    Supported bases (case-insensitive, spaces/hyphens/underscores normalized):
      - JD, JD_UTC -> jd_utc_to_bjd_tdb
      - MJD, MJD_UTC -> mjd_utc_to_bjd_tdb
      - RJD, RJD_UTC -> (RJD + 2400000.0) as JD_UTC -> BJD_TDB
      - HJD, HJD_UTC -> hjd_utc_to_bjd_tdb
      - HMJD, HMJD_UTC -> (HMJD + 2400000.5) as HJD_UTC -> BJD_TDB
      - HJD_TT, HJD_TDB -> hjd_tt_to_bjd_tdb
      - BJD_UTC -> bjd_utc_to_bjd_tdb
      - BJD_TCB, TCB -> gaia_tcb_to_bjd_tdb (IAU 2006 Res. B3 rate)
      - GAIA_BJD_TCB, GAIA_TCB, GAIA_TCB_OFFSET -> gaia_tcb_to_bjd_tdb (auto-adds 2455197.5 if < 100000)
      - BJD_TDB, BJD_TT, BJD -> already BJD_TDB (identity; BJD_TT differs by <2 ms)
      - BTJD, TESS_BTJD -> BTJD + 2457000.0
      - BMJD_TDB, BMJD -> BMJD + 2400000.5
    """
    basis = _normalize_basis(time_basis)
    arr, is_scalar = _as_float_array(times)

    if basis in {"jd", "jd_utc", "jdutc", "utc_jd"}:
        res = jd_utc_to_bjd_tdb(arr, ra_deg, dec_deg, location=location)
    elif basis in {"mjd", "mjd_utc", "mjdutc"}:
        res = mjd_utc_to_bjd_tdb(arr, ra_deg, dec_deg, location=location)
    elif basis in {"rjd", "rjd_utc"}:
        res = jd_utc_to_bjd_tdb(arr + RJD_OFFSET, ra_deg, dec_deg, location=location)
    elif basis in {"hjd", "hjd_utc", "hjdutc"}:
        res = hjd_utc_to_bjd_tdb(arr, ra_deg, dec_deg, location=location)
    elif basis in {"hmjd", "hmjd_utc", "hmjdutc"}:
        res = hjd_utc_to_bjd_tdb(arr + MJD_OFFSET, ra_deg, dec_deg, location=location)
    elif basis in {"hjd_tt", "hjd_tdb", "hjdtt", "hjdtdb"}:
        res = hjd_tt_to_bjd_tdb(arr, ra_deg, dec_deg, location=location)
    elif basis in {"bjd_utc", "bjdutc"}:
        res = bjd_utc_to_bjd_tdb(arr, ra_deg, dec_deg, location=location)
    elif basis in {"bjd_tcb", "bjdtcb", "tcb", "jd_tcb"}:
        res = gaia_tcb_to_bjd_tdb(arr, is_gaia_offset=False)
    elif basis in {"gaia_bjd_tcb", "gaia_tcb", "gaia_tcb_offset", "gaia_epoch_tcb"}:
        finite = arr[np.isfinite(arr)]
        is_offset = (basis in {"gaia_tcb_offset", "gaia_epoch_tcb"}) or (finite.size > 0 and float(np.nanmedian(finite)) < 100000.0)
        res = gaia_tcb_to_bjd_tdb(arr, is_gaia_offset=is_offset)
    elif basis in {"bjd_tdb", "bjdtdb", "bjd_tt", "bjdtt", "bjd"}:
        res = arr.copy()
    elif basis in {"btjd", "tess_btjd", "tess_bjd", "bjd_2457000"}:
        res = arr + BTJD_OFFSET
    elif basis in {"bmjd", "bmjd_tdb"}:
        res = arr + MJD_OFFSET
    else:
        raise ValueError(
            f"Unsupported or ambiguous time_basis={time_basis!r}. "
            "Use one of JD_UTC, MJD_UTC, HJD_UTC, HMJD_UTC, HJD_TT, BJD_UTC, BJD_TCB, GAIA_BJD_TCB, BJD_TDB, BTJD."
        )

    res_arr = np.asarray(res, dtype=np.float64)
    return _format_output(res_arr, is_scalar)
