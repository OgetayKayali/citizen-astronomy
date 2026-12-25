"""Topocentric catalog checks for CAst asteroid/comet discovery v2.

Supply astrometric J2000 positions in degrees and aware exposure midpoints.
Only 'unmatched' tracks passed the catalog screen. Even these need independent
checks before a discovery claim. SkyBoT has finite coverage, updates weekly,
and some poorly determined orbits have errors exceeding the search padding.

Service and definitions: https://ssp.imcce.fr/webservices/skybot/api/conesearch/
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
import hashlib
import json
import math
import re
import threading
import time
import xml.etree.ElementTree as ET

from astropy.time import Time
import requests


_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
_PAD_ARCSEC = 120.0
_SCHEMA = "cast.skybot.v2"
Tracks = Mapping[str, Sequence[tuple[datetime, float, float]]]


def _utc(epoch: datetime) -> str:
    if not isinstance(epoch, datetime) or epoch.utcoffset() is None:
        raise ValueError("Expected a timezone-aware exposure midpoint")
    return epoch.astimezone(UTC).isoformat()


def _coordinates(ra: float, dec: float) -> tuple[float, float]:
    ra, dec = float(ra), float(dec)
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("Invalid celestial coordinates")
    return ra, dec


def _separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    # Great-circle distance in arcseconds, also valid across the RA wrap.
    s = math.sin(math.radians(dec1 - dec2) / 2) ** 2
    s += math.cos(math.radians(dec1)) * math.cos(math.radians(dec2)) * math.sin(math.radians(ra1 - ra2) / 2) ** 2
    return 7200.0 * math.degrees(math.asin(math.sqrt(min(1.0, s))))


def _optional_float(value: str) -> float | None:
    if value in {"", "-", "--", "null", "n/a"}:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _unit_vector(ra: float, dec: float) -> tuple[float, float, float]:
    ra, dec = math.radians(ra), math.radians(dec)
    return math.cos(ra) * math.cos(dec), math.sin(ra) * math.cos(dec), math.sin(dec)


def _prediction(row: dict[str, str]) -> dict:
    ra, dec = _coordinates(row["_raj2000"], row["_decj2000"])
    number = row["num"] if row["num"] not in {"", "-", "--"} else None
    name = row["name"]
    if name in {"", "-", "--"} and not number:
        raise ValueError("Missing object identity")
    error = _optional_float(row["errpos"])
    magnitude = _optional_float(row["magV"])
    if row["class"].startswith("Comet") and magnitude == 0.0:
        # The service can return a 0.00 placeholder even for a faint comet.
        magnitude = None
    return {
        "name": f"({number}) {name}" if number else name,
        "number": number,
        "object_class": row["class"],
        "ra_deg": ra,
        "dec_deg": dec,
        "magnitude": magnitude,
        "error_arcsec": error if error is not None and error >= 0 else None,
        "dra_cosdec_arcsec_per_hour": _optional_float(row["dracosdec"]),
        "ddec_arcsec_per_hour": _optional_float(row["ddec"]),
    }


def _parse_cone(content: bytes, params: dict) -> tuple[str, list[dict]]:
    """A successful HTTP response can contain errors or a geocentric fallback."""
    root = ET.fromstring(content)
    info = root.findall(".//{*}INFO")
    statuses = [item.get("value") for item in info if item.get("name") == "QUERY_STATUS"]
    if not statuses or any(value != "OK" for value in statuses):
        # An empty SkyBoT cone has an ERROR and lacks the observer echo.
        # Do not infer a successful exclusion from it.
        messages = [item.text for item in info if item.get("name") == "QUERY_STATUS" and item.text]
        raise ValueError(f"SkyBoT statuses {statuses} {' '.join(messages)[:200]}")
    meta = {node.get("ID"): node.get("value") for node in [*info, *root.findall(".//{*}PARAM")] if node.get("ID")}
    if meta["observer"] != params["-observer"] or meta["refsys"] != "EQJ2000" or float(meta["filter"]) != 0:
        raise ValueError("Wrong observer, reference frame or position-error filter")
    for key, expected, tol in (
        ("reqEpoch", params["-ep"], 1e-7),
        ("fovRA", params["-ra"], 1e-7),
        ("fovDEC", params["-dec"], 1e-7),
        ("fovSR", float(params["-rd"]) * 3600, 0.01),
    ):
        if not math.isclose(float(meta[key]), float(expected), rel_tol=0, abs_tol=tol):
            raise ValueError(f"Wrong {key} in SkyBoT response")
    tables = root.findall(".//{*}TABLE")
    if len(tables) != 1:
        raise ValueError("Expected a single SkyBoT table")
    table = tables[0]
    columns = {node.attrib["ID"]: node.get("unit") for node in table.findall("{*}FIELD")}
    if columns.get("_raj2000") != "deg" or columns.get("_decj2000") != "deg" or columns.get("errpos") != "arcsec":
        raise ValueError("Unexpected SkyBoT coordinate units")
    predictions = []
    for tr in table.findall("./{*}DATA/{*}TABLEDATA/{*}TR"):
        cells = [(td.text or "").strip() for td in tr.findall("{*}TD")]
        predictions.append(_prediction(dict(zip(columns, cells, strict=True))))
    if not predictions or len(predictions) != int(table.attrib["nrows"]):
        raise ValueError("Empty or truncated SkyBoT table")
    if len({p["name"] for p in predictions}) != len(predictions):
        raise ValueError("Duplicate SkyBoT identity")
    return meta["ticket"], predictions


def _checksum(report: dict) -> str:
    # Track results are recomputed. Protect the reused query data against
    # accidental truncation or mixing fields when loading saved JSON.
    data = {key: report[key] for key in ("schema", "field", "queries")}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _observatory_code(value: str) -> str:
    code = value.strip().upper()
    if not re.fullmatch("[A-Z0-9][0-9]{2}", code) or code == "500":
        raise ValueError("Supply the actual three-character MPC observatory code for the field")
    return code


def query_field(
    epochs: Iterable[datetime],
    *,
    observatory_code: str,
    center_ra_deg: float,
    center_dec_deg: float,
    radius_deg: float,
) -> dict:
    """Fetch one unfiltered SkyBoT cone per distinct epoch. Save as JSON for replay."""
    code = _observatory_code(observatory_code)
    center_ra_deg, center_dec_deg = _coordinates(center_ra_deg, center_dec_deg)
    radius_deg = float(radius_deg)
    padded = radius_deg + _PAD_ARCSEC / 3600
    if not (0 < radius_deg and padded <= 10):
        raise ValueError("Field radius plus screening margin must be in (0, 10] deg")
    field = {
        "observatory_code": code,
        "center_ra_deg": center_ra_deg,
        "center_dec_deg": center_dec_deg,
        "radius_deg": radius_deg,
        "padding_arcsec": _PAD_ARCSEC,
        "service": _URL,
    }
    queries = []
    with requests.Session() as session:
        for epoch in sorted({_utc(t) for t in epochs}):
            params = {
                "-ra": f"{center_ra_deg:.10f}", "-dec": f"{center_dec_deg:.10f}", "-rd": f"{padded:.10f}",
                "-ep": f"{Time(datetime.fromisoformat(epoch)).utc.jd:.10f}",
                # The API ignores the legacy -loc keyword and returns code 500.
                "-observer": code, "-filter": 0, "-objFilter": "111",
                "-refsys": "EQJ2000", "-output": "basic", "-mime": "votable", "-from": "CAst",
            }
            query = {"epoch_utc": epoch, "params": params, "ok": False, "predictions": []}
            queries.append(query)
            for attempt in range(4):
                query["retrieved_utc"] = datetime.now(UTC).isoformat()
                try:
                    response = session.get(_URL, params=params, timeout=(10, 45))
                    response.raise_for_status()
                    ticket, predictions = _parse_cone(response.content, params)
                except requests.RequestException as exc:
                    status = exc.response.status_code if exc.response is not None else None
                    if attempt < 3 and (status is None or status in (429, 500, 502, 503, 504)):
                        retry_after = exc.response.headers.get("Retry-After", "") if exc.response is not None else ""
                        wait = (2, 5, 10)[attempt]
                        if retry_after.isdigit():
                            wait = max(wait, min(30, int(retry_after)))
                        time.sleep(wait)
                        continue
                    query["error"] = str(exc)[:500]
                except (ValueError, KeyError, TypeError, ET.ParseError) as exc:
                    msg = str(exc).lower()
                    if attempt < 3 and any(
                        m in msg
                        for m in (
                            "connection closed",
                            "connection reset",
                            "connection refused",
                            "timed out",
                            "temporarily unavailable",
                            "resource temporarily",
                            "too many",
                            "service unavailable",
                            "broken pipe",
                            "try again",
                        )
                    ):
                        time.sleep((2, 5, 10)[attempt])
                        continue
                    query["error"] = f"Invalid catalog response ({exc})"
                else:
                    query.update(ok=True, ticket=ticket, predictions=predictions)
                break
    report = {"schema": _SCHEMA, "field": field, "queries": queries, "tracks": {}}
    report["catalog_sha256"] = _checksum(report)
    return report


def _screen_one(points: Sequence, field: dict, queries: dict, match_arcsec: float) -> dict:
    result = {"status": "unverified", "name": None, "residuals_arcsec": [], "epochs_utc": []}
    try:
        observations = sorted((_utc(t), *_coordinates(ra, dec)) for t, ra, dec in points)
    except (ValueError, TypeError) as exc:
        return dict(result, reason=str(exc))
    epochs = [epoch for epoch, _, _ in observations]
    result["epochs_utc"] = epochs
    if len(epochs) < 3 or len(set(epochs)) != len(epochs):
        return dict(result, reason="Need at least three distinct exposure midpoints with no duplicates")

    plausible = set()
    direct = []
    distances = []
    for epoch, ra, dec in observations:
        query = queries.get(epoch)
        if not query or not query["ok"]:
            return dict(result, reason=f"Missing catalog coverage at {epoch}")
        if _separation(ra, dec, field["center_ra_deg"], field["center_dec_deg"]) > 3600 * field["radius_deg"]:
            return dict(result, reason=f"Outside field at {epoch}")
        offsets = {}
        for p in query["predictions"]:
            d = _separation(ra, dec, p["ra_deg"], p["dec_deg"])
            offsets[p["name"]] = d
            err = p["error_arcsec"]
            # Never report a recovery on a wide uncertainty overlap alone.
            # Limit the veto to the common angular margin covered at every epoch.
            veto = _PAD_ARCSEC if err is None else min(_PAD_ARCSEC, match_arcsec + 3 * err)
            if d <= veto:
                plausible.add(p["name"])
        distances.append(offsets)
        direct.append({name for name, d in offsets.items() if d <= match_arcsec})
    matches = set.intersection(*direct)
    if len(matches) == 1:
        name = matches.pop()
        # A slow track can pass through every match circle in the wrong
        # direction. Compare its end-to-end displacement to the ephemeris.
        residual_vectors = []
        for epoch, ra, dec in (observations[0], observations[-1]):
            p = next(p for p in queries[epoch]["predictions"] if p["name"] == name)
            predicted = _unit_vector(p["ra_deg"], p["dec_deg"])
            residual_vectors.append([a - b for a, b in zip(_unit_vector(ra, dec), predicted)])
        drift = 3600 * math.degrees(math.dist(*residual_vectors))
        result["displacement_error_arcsec"] = drift
        if drift <= match_arcsec:
            return dict(result, status="known", name=name, residuals_arcsec=[d[name] for d in distances])
    if plausible:
        return dict(
            result, status="ambiguous", reason="Partial, uncertain, inconsistent or non-unique catalog association",
            possible_matches={name: [d.get(name) for d in distances] for name in sorted(plausible)},
        )
    return dict(result, status="unmatched", reason="No SkyBoT counterpart within screening limits")


def screen_from_report(tracks: Tracks, report: dict, *, match_arcsec: float = 5.0) -> dict:
    """Replay a saved cone report without network access, using its original site and field."""
    if not 0 < match_arcsec <= _PAD_ARCSEC:
        raise ValueError("Match tolerance must be positive and within screening padding")
    if report.get("schema") != _SCHEMA or report.get("catalog_sha256") != _checksum(report):
        raise ValueError("Incompatible or damaged SkyBoT report. Query the field again.")
    queries = {q["epoch_utc"]: q for q in report["queries"]}
    results = {
        label: _screen_one(points, report["field"], queries, match_arcsec)
        for label, points in tracks.items()
    }
    return dict(report, match_arcsec=match_arcsec, tracks=results)


def screen_tracks(
    tracks: Tracks,
    *,
    observatory_code: str,
    center_ra_deg: float,
    center_dec_deg: float,
    radius_deg: float,
    match_arcsec: float = 5.0,
) -> dict:
    """Screen all tracks in one field and return the reusable catalog and decisions."""
    epochs = (t for points in tracks.values() for t, _, _ in points)
    report = query_field(
        epochs, observatory_code=observatory_code, center_ra_deg=center_ra_deg,
        center_dec_deg=center_dec_deg, radius_deg=radius_deg,
    )
    return screen_from_report(tracks, report, match_arcsec=match_arcsec)


# JPL asks callers to cache results, serialize requests and back off on
# failure. This check is for a shortlist after screening, never a field scan.
_JPL_URL = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
_JPL_AGENT = "CAst-Asteroid-Comet-Discovery/2.0 (+https://github.com/OgetayKayali/citizen-astronomy/issues)"
_jpl_lock = threading.Lock()
_jpl_resume = 0.0


def _sexagesimal(degrees: float, *, ra: bool) -> str:
    # JPL uses hyphens for units and M for a negative declination.
    ticks = round(abs(degrees) * 360000 / (15 if ra else 1))
    if ra:
        ticks %= 24 * 360000
    units, remainder = divmod(ticks, 360000)
    minutes, seconds = divmod(remainder, 6000)
    return f"{'M' if degrees < 0 else ''}{units:02d}-{minutes:02d}-{seconds / 100:05.2f}"


@lru_cache(maxsize=128)
def _jpl_fetch(params: tuple, utc_day: str, read_timeout: int = 420) -> tuple[str, bytes]:
    """The UTC day limits reuse to the current day. Cache only immutable response bytes."""
    global _jpl_resume
    if time.monotonic() < _jpl_resume:
        raise ValueError("JPL in backoff after a previous failure")
    try:
        response = requests.get(
            _JPL_URL, params=dict(params), headers={"User-Agent": _JPL_AGENT}, timeout=(15, read_timeout),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        retry = exc.response.headers.get("Retry-After", "") if exc.response is not None else ""
        _jpl_resume = time.monotonic() + max(120, int(retry) if retry.isdigit() else 0)
        raise
    return datetime.now(UTC).isoformat(), response.content


def _jpl_nearest(response: dict, params: dict) -> tuple[float | None, str | None]:
    signature = response["signature"]
    if signature["version"] != "1.1" or signature["source"] != "NASA/JPL Small-Body Identification API":
        raise ValueError("Unknown JPL SB_IDENT response version or source")
    if response.get("error"):
        raise ValueError("JPL error or warning")
    warning = response.get("warning")
    empty_warning = isinstance(warning, str) and warning.strip().lower() == "no matching records"
    if warning and not empty_warning:
        raise ValueError("JPL error or warning")
    for key, value in params.items():
        echoed = response["summary"][key]
        if key in ("obs-time", "fov-ra-hwidth", "fov-dec-hwidth"):
            if math.isclose(float(echoed), float(value), rel_tol=0, abs_tol=1e-8):
                continue
        if echoed != value:
            raise ValueError(f"Mismatched JPL {key}")
    if empty_warning:
        if response.get("data_second_pass") or response.get("n_second_pass") not in (None, 0):
            raise ValueError("Incomplete JPL second-pass data")
        return None, None
    count = response["n_second_pass"]
    rows = response.get("data_second_pass", [])
    if type(count) is not int or not isinstance(rows, list) or count != len(rows):
        raise ValueError("Incomplete JPL second-pass data")
    if not count:
        return None, None
    columns = response["fields_second"]
    matches = []
    for row in rows:
        obj = dict(zip(columns, row, strict=True))
        residual = float(obj['Dist. from center Norm (")'])
        name = obj["Object name"].strip()
        if not name or not math.isfinite(residual) or residual < 0:
            raise ValueError("Invalid JPL second-pass row")
        matches.append((residual, name))
    return min(matches)


def jpl_veto(
    points: Sequence[tuple[datetime, float, float]], *, observatory_code: str, veto_arcsec: float = 15.0,
) -> dict:
    """One independent, two-pass JPL SB_IDENT veto at a shortlist track's middle epoch.

    A nearby object is grounds for review, not a multi-epoch identification.
    Capture this dict alongside the SkyBoT report. Use only for sparse follow-up
    and serialize all JPL API traffic, even across processes.
    https://ssd-api.jpl.nasa.gov/doc/sb_ident.html
    """
    result = {"service": _JPL_URL, "status": "unverified", "veto_arcsec": veto_arcsec,
              "name": None, "residual_arcsec": None}
    try:
        code = _observatory_code(observatory_code)
        ordered = sorted((_utc(t), *_coordinates(ra, dec)) for t, ra, dec in points)
        if len(ordered) < 3 or len({t for t, _, _ in ordered}) != len(ordered):
            raise ValueError("Need at least three distinct exposure midpoints with no duplicates")
        epoch, ra, dec = ordered[len(ordered) // 2]
        if not 0 < veto_arcsec <= 120 or abs(dec) > 85:
            raise ValueError("JPL shortlist veto covers radii up to 120 arcsec and |Dec| <= 85 deg")
        params = {
            "mpc-code": code, "obs-time": f"{Time(datetime.fromisoformat(epoch)).utc.jd:.10f}",
            "fov-ra-center": _sexagesimal(ra, ra=True), "fov-dec-center": _sexagesimal(dec, ra=False),
            "fov-ra-hwidth": f"{max(.06, (veto_arcsec + 2) / 3600 / math.cos(math.radians(dec))):.5f}",
            "fov-dec-hwidth": "0.06000", "two-pass": "true", "mag-required": "false",
            "suppress-first-pass": "true", "req-elem": "false",
        }
        result.update(epoch_utc=epoch, ra_deg=ra, dec_deg=dec, params=params)
        with _jpl_lock:
            retrieved, raw = _jpl_fetch(tuple(params.items()), datetime.now(UTC).date().isoformat())
        response = json.loads(raw)
        residual, name = _jpl_nearest(response, params)
        # SB_IDENT reports a rounded distance to the rounded center. Allow
        # 0.2 arcsec to cover this quantization at the boundary.
        status = "veto" if residual is not None and residual <= veto_arcsec + 0.2 else "unmatched"
        result.update(status=status, name=name, residual_arcsec=residual, retrieved_utc=retrieved, response=response)
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
        result["error"] = str(exc)[:500]
    return result
