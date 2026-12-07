"""Known transit predictions and passband coefficients used by folder photometry."""
from __future__ import annotations

import csv
import json
import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.interpolate import RegularGridInterpolator

from .models import CatalogStar

DATA = Path(__file__).resolve().parents[1] / "data"
EXOCLOCK = "https://www.exoclock.space/database/planets_json"


@lru_cache(maxsize=2)
def _sky_catalog(path, modified):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = payload["planets"]
    coordinates = SkyCoord([p["ra_j2000"] for p in rows], [p["dec_j2000"] for p in rows],
                           unit=(u.hourangle, u.deg))
    return rows, coordinates, payload["retrieved"]


@lru_cache(maxsize=8)
def _catalog_file(cache, today):
    bundled = DATA / "exoclock_transits.json"
    saved = cache / "exoclock_transits.json"
    for path in (saved, bundled):
        try:
            rows, _, stamp = _sky_catalog(path, path.stat().st_mtime_ns)
            if path == saved and "depth_r_mmag" not in rows[0]:
                continue  # Older caches predate the observing planner.
            if date.fromisoformat(stamp) + timedelta(days=14) >= today:
                return path
            break
        except (OSError, ValueError, TypeError, KeyError):
            continue
    else:
        raise ValueError("The bundled transit catalog could not be read.")
    try:
        response = requests.get(EXOCLOCK, timeout=(3, 8))
        response.raise_for_status()
        fields = rows[0].keys()
        updated = [{key: planet.get(key) for key in fields} for planet in response.json().values()]
        if not updated or any(not p.get("name") or not p.get("period_days") or not p.get("t0_bjd_tdb")
                              for p in updated):
            return path
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".json", mode="w", encoding="utf-8", delete=False) as f:
            tmp = Path(f.name)
            json.dump(dict(retrieved=today.isoformat(), planets=updated), f)
        try:
            _sky_catalog(tmp, tmp.stat().st_mtime_ns)
            tmp.replace(saved)
        finally:
            tmp.unlink(missing_ok=True)
        return saved
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return path


def transit_catalog(cache):
    path = _catalog_file(cache, date.today())
    return _sky_catalog(path, path.stat().st_mtime_ns)


def field_transits(field, cache):
    """Match planet names as well as positions so neighbouring hosts stay distinct."""
    rows, coords, stamp = transit_catalog(cache)
    center = SkyCoord(field.center_ra_deg, field.center_dec_deg, unit="deg")
    planets = list(field.exoplanets)
    by_name = {re.sub(r"[^a-z0-9]", "", p.name.lower()): p for p in planets}
    for index in np.flatnonzero(center.separation(coords).deg <= field.radius_deg):
        params = rows[index]
        name = params["name"]
        ra, dec = coords[index].ra.deg, coords[index].dec.deg
        star = by_name.get(re.sub(r"[^a-z0-9]", "", name.lower()))
        if star is None or coords[index].separation(SkyCoord(star.ra_deg, star.dec_deg, unit="deg")).arcsec > 10:
            star = CatalogStar("exoclock", name, name, float(ra), float(dec), params["v_mag"], False, "exoplanet")
            planets.append(star)
        star.metadata.update(host_name=params["star"], planet_name=name, transit_parameters=dict(params),
                             transit_catalog_date=stamp, transit_catalog_source=EXOCLOCK, orbital_period_days=params["period_days"],
                             transit_duration_hours=params["duration_hours"])
    return planets


@lru_cache(maxsize=1)
def _limb_grid():
    grid = {}
    with (DATA / "transit_limb_darkening.csv").open() as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        for r in rows:
            grid.setdefault(r["filter"], {})[float(r["teff"]), float(r["logg"])] = (float(r["u1"]), float(r["u2"]))
    return grid


CLEAR_FILTERS = {"c", "clear", "cv", "cr", "l", "lum", "luminance", "unfiltered"}


def limb_coefficients(band, temperature, gravity):
    from .standard_magnitude import normalize_photometric_band
    name = str(band).strip().lower().replace("′", "'")
    if name in CLEAR_FILTERS or name in {"kp", "kepler"}:
        key = "Kp"
    elif name in {c + suffix for c in "ugriz" for suffix in ("'", "*")}:
        key = name[0] + "*"
    else:
        standard = normalize_photometric_band(name.replace("sdss", "sloan"))
        key = standard[1].lower() + "*" if standard and standard.startswith("S") else standard
    table = _limb_grid().get(key)
    if table is None:
        raise ValueError(f"The {band} filter has no calibrated stellar brightness profile.")
    temperatures = sorted({key[0] for key in table})
    gravities = sorted({key[1] for key in table})
    if temperature is None or gravity is None or not (temperatures[0] <= temperature <= temperatures[-1]
                                                       and gravities[0] <= gravity <= gravities[-1]):
        raise ValueError("The star is outside the supported temperature or surface-gravity range.")
    values = [[table[t, g] for g in gravities] for t in temperatures]
    return RegularGridInterpolator((temperatures, gravities), values)([[temperature, gravity]])[0].tolist()
