"""Explicit JPL comet lookup and local, site-independent Horizons trajectories.

https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html
https://ssd.jpl.nasa.gov/horizons/manual.html (observer quantities 9 and 27)
"""
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from io import StringIO
import json
import logging
import math
from pathlib import Path
import re
import tempfile
from threading import Lock
from zipfile import BadZipFile

import numpy as np
import requests
from scipy.interpolate import make_interp_spline
from skyfield.vectorlib import VectorFunction

SBDB = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
DATA = Path(__file__).resolve().parents[1] / "data"
# 2019-12-25 through 2041-01-08 TDB, including light-time and spline margins.
START_JD = 2458842.5
END_JD = 2466527.5
PREFIX = "sky_atlas_comet_"
INCLUDED = (1000036, 1000012, 1000068, 1003913, 1004093)
_API_LOCK = Lock()  # JPL asks clients to submit only one request at a time.
LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Comet:
    spkid: int
    designation: str
    name: str
    solution: str = ""
    m1: float | None = None
    k1: float | None = None
    fetched: str = ""
    path: Path | None = None

    def matches(self, query):
        # Match C/2023 A3, 2023A3, 67P, discovery names and fragments.
        key = _key(query)
        return not query.strip() or bool(key and (key in _key(self.name) or key in _key(self.designation)))

    @property
    def filename(self):
        return f"{PREFIX}{self.spkid}.npz"


def _key(text):
    return re.sub(r"[\s()/\-']", "", text.casefold())


def user_directory():
    from .settings import _app_state_path
    return _app_state_path().parent / "sky_atlas_comets"


def _request(url, params):
    with _API_LOCK:
        try:
            response = requests.get(url, params=params, timeout=(10, 60))
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise ValueError("Check your connection and try again. Saved orbits remain available.") from exc
    if payload.get("error"):
        raise ValueError("JPL could not supply this orbit. " + str(payload["error"])[:160])
    return payload


def query_catalog():
    """One compact comet-only catalog. All subsequent filtering is local."""
    fields = ["spkid", "pdes", "full_name"]
    result = _request(SBDB, {"sb-kind": "c", "fields": ",".join(fields)})
    if result.get("fields") != fields or not result.get("data"):
        raise ValueError("JPL returned an incomplete comet catalog.")
    return tuple(Comet(int(code), des.strip(), name.strip()) for code, des, name in result["data"]
                 if code and des and name)


def find_comets(catalog, query):
    key = _key(query)
    return sorted((entry for entry in catalog if entry.matches(query)),
                  key=lambda c: (_key(c.designation) != key, not _key(c.name).startswith(key), -c.spkid))


def _vectors(comet, start, end, minutes):
    params = {
        "format": "json", "COMMAND": f"'DES={int(comet.spkid)};CAP'",
        "EPHEM_TYPE": "VECTORS", "CENTER": "'500@10'", "REF_PLANE": "FRAME",
        "OUT_UNITS": "AU-D", "VEC_TABLE": "1", "VEC_CORR": "NONE", "CSV_FORMAT": "YES",
        "START_TIME": f"'JD{start}'", "STOP_TIME": f"'JD{end}'", "STEP_SIZE": f"'{minutes} m'",
    }
    text = _request(HORIZONS, params)["result"]
    header, _, rows = text.partition("$$SOE")
    rows, end_mark, _ = rows.partition("$$EOE")
    target = re.search(r"Target body name:\s*(.+?)\s+\{source:\s*([^}]+)\}", header)
    if not end_mark or not target or not all(v in header for v in (
            "Center body name: Sun (10)", "Reference frame : ICRF", "Output units    : AU-D",
            "Output type     : GEOMETRIC", "JDTDB", "Comet physical")):
        raise ValueError(f"No complete 2020–2040 comet orbit returned for {comet.name}.")
    # SPK ID is authoritative. Still guard against a mismatched designation.
    if not re.search(r"(?<!\w)" + re.escape(comet.designation) + r"(?![\w-])", target[1], re.I):
        raise ValueError(f"Unexpected JPL target {target[1]} for {comet.name}.")

    def coefficient(key):
        match = re.search(r"\b" + key + r"=\s*([^\s]+)", header)
        if not match or match[1] == "n.a.":
            return None
        value = float(match[1])
        return value if math.isfinite(value) else None

    orbit = replace(comet, solution=target[2].strip(), m1=coefficient("M1"), k1=coefficient("k1"))
    data = np.loadtxt(StringIO(rows), delimiter=",", usecols=(0, 2, 3, 4))
    expected = start + np.arange(round((end-start)*1440/minutes) + 1) * minutes / 1440
    if (data.shape != (len(expected), 4) or not np.all(np.isfinite(data))
            or not np.allclose(data[:, 0], expected, atol=2e-8, rtol=0)):
        raise ValueError("Incomplete or invalid Horizons position samples.")
    return orbit, data


def fetch_orbit(comet):
    """Get geometric ICRF positions, never site coordinates or wrapped angles."""
    info, data = _vectors(comet, START_JD, END_JD, 720)
    # Resolve fast perihelion motion. Keep several extra days on both
    # sides of each dense interval for the degree-seven spline.
    radius = np.linalg.norm(data[:, 1:], axis=1)
    near = np.flatnonzero(radius < .25)
    if near.size:
        parts = []
        first = 0
        for group in np.split(near, np.where(np.diff(near) > 12)[0] + 1):
            lo, hi = max(first, group[0]-5), min(len(data)-1, group[-1]+5)
            minutes = 5 if np.min(radius[group]) < .05 else 60
            updated, dense = _vectors(comet, data[lo, 0], data[hi, 0], minutes)
            if updated.solution != info.solution:
                raise ValueError("The JPL orbit changed during retrieval. Please refresh.")
            parts.extend((data[first:lo], dense))
            first = hi+1
        data = np.concatenate([*parts, data[first:]])
    return replace(info, fetched=datetime.now(UTC).isoformat(timespec="seconds"), path=None), data


def save_orbit(info, data, directory):
    """Commit only a successful download. A failed refresh preserves the old file."""
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / info.filename
    metadata = json.dumps(asdict(replace(info, path=None)), allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        temp = Path(output.name)
    try:
        with temp.open("wb") as output:
            np.savez_compressed(output, metadata=metadata, vectors=data)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return replace(info, path=dest)


def installed_comets(directory=None):
    """Personal updates override the bundled solution by permanent SPK ID."""
    result = {}
    for root in (DATA, directory if directory is not None else user_directory()):
        for path in sorted(root.glob(PREFIX + "*.npz")):
            try:
                with np.load(path, allow_pickle=False) as archive:
                    info = replace(Comet(**json.loads(str(archive["metadata"]))), path=path)
                if info.filename != path.name or not info.solution or not info.name:
                    raise ValueError("Inconsistent comet metadata")
                result[info.spkid] = info
            except (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile):
                LOG.warning("Ignoring unreadable comet entry %s", path, exc_info=True)
    return tuple(result.values())


@lru_cache(maxsize=32)
def trajectory(comet):
    with np.load(comet.path, allow_pickle=False) as archive:
        table = archive["vectors"]
    if (table.ndim != 2 or len(table) < 8 or table.shape[1] != 4 or table[0, 0] != START_JD
            or table[-1, 0] != END_JD or np.max(np.diff(table[:, 0])) > .5):
        raise ValueError("Invalid comet trajectory coverage")
    return _Trajectory(comet.spkid, table)


class _Trajectory(VectorFunction):
    """Skyfield observes this from the same topocentric observer as planets."""
    center = 10

    def __init__(self, code, data):
        self.target = code
        self.spline = make_interp_spline(data[:, 0]-START_JD, data[:, 1:], k=7)

    def _at(self, t):
        days = (t.whole - START_JD) + t.tdb_fraction
        if np.any(days < 0) or np.any(days > END_JD - START_JD):
            raise ValueError("Time outside comet trajectory")
        return self.spline(days).T, self.spline(days, nu=1).T, None, None
