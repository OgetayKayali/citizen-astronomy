"""Turn measured host apertures into single-event CAst transit reports."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from .image_io import read_header
from .scanner import parse_observation_timestamp
from .transit_catalog import CLEAR_FILTERS, EXOCLOCK, limb_coefficients
from .transit_fit import fit_transit
from .transit_plot import TRANSIT_PLOT_LAYOUT, save_transit_figures


def transit_input_signature(planets, rows, settings):
    hosts = {p.metadata.get("measured_source_id") for p in planets} - {None}
    inputs = [(str(r.file_path), r.source_id, r.filter_name, r.flux, r.comparison_reference_flux,
               r.differential_magnitude_error, r.excluded_from_analysis, r.is_saturated, r.comparison_source_ids,
               r.exposure_seconds, str(r.observation_time), r.exclusion_reasons)
              for r in rows if r.source_id in hosts and not r.is_reference]
    state = [sorted(inputs, key=lambda v: (v[0], v[1])), [p.metadata for p in planets],
             settings.theme, settings.custom_theme_colors, settings.observer_name, settings.telescope,
             settings.camera, settings.site_name, settings.observation_timezone, settings.observing_site_latitude_deg,
             settings.observing_site_longitude_deg, settings.observing_site_elevation_m]
    return sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


def _frame(row, settings):
    header = read_header(row.file_path)
    seconds = row.duration_seconds
    if seconds is None or seconds <= 0:
        raise ValueError("Missing exposure length")
    scale = str(header.get("TIMESYS", "UTC")).strip().lower()
    if scale not in {"utc", "tai", "tt"}:
        raise ValueError("Unknown image clock")
    ref = str(header.get("TREFPOS", "TOPOCENTER")).strip().upper()
    if ref not in {"TOPOCENTER", "TOPOCENTRIC"}:
        raise ValueError("Image time is already corrected to another location")
    for key, fraction in (("DATE-AVG", 0), ("MJD-AVG", 0), ("DATE-OBS", .5),
                          ("MJD-OBS", .5), ("DATE-END", -.5), ("MJD-END", -.5)):
        if key not in header:
            continue
        if key.startswith("MJD"):
            instant = Time(float(header[key]), format="mjd", scale=scale)
        elif scale == "utc":
            timezone_name = "UTC" if "TIMESYS" in header else settings.observation_timezone
            dt = parse_observation_timestamp(header[key], timezone_name)
            if dt is None:
                raise ValueError("Unreadable exposure timestamp")
            instant = Time(dt)
        else:
            instant = Time(header[key], scale=scale)
        utc = (instant + (fraction * seconds) * u.s).utc
        break
    else:
        raise ValueError("No image timestamp")
    if all(k in header for k in ("OBSGEO-X", "OBSGEO-Y", "OBSGEO-Z")):
        location = EarthLocation.from_geocentric(*(float(header[k]) for k in ("OBSGEO-X", "OBSGEO-Y", "OBSGEO-Z")), unit=u.m)
        site_source = "image"
    else:
        longitude = header.get("OBSGEO-L", header.get("SITELONG"))
        latitude = header.get("OBSGEO-B", header.get("SITELAT"))
        elevation = header.get("OBSGEO-H", header.get("SITEELEV", 0))
        site_source = "image"
        if longitude is None or latitude is None:
            longitude, latitude = settings.observing_site_longitude_deg, settings.observing_site_latitude_deg
            elevation = settings.observing_site_elevation_m or 0
            site_source = "CAst observing site"
        if longitude is None or latitude is None:
            # Earth's radius / c bounds this timing approximation at 22 ms.
            location = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
            site_source = "Earth center (site unknown)"
        else:
            location = EarthLocation.from_geodetic(longitude, latitude, float(elevation) * u.m)
    air = next((header[k] for k in ("AIRMASS", "SECZ", "SECAIRM", "AIRMAS") if k in header), None)
    try:
        air = float(air)
    except (TypeError, ValueError):
        air = np.nan
    equipment = {k: str(header.get(k, "")).strip() for k in ("OBSERVER", "TELESCOP", "INSTRUME", "OBSERVAT")}
    return utc, seconds, location, air, key, site_source, equipment


def _save(record, directory, settings, rows, excluded):
    directory.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]+", "-", f"{record['planet']['name']}-{record['filter']}-{record['date']}").strip(".")
    final = directory / f"{name}-{uuid4().hex[:10]}"
    with TemporaryDirectory(dir=directory) as staging:
        stage = Path(staging) / "report"
        stage.mkdir()
        save_transit_figures(record, stage, settings.theme, settings.custom_theme_colors)
        with (stage / "Measurements.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "midpoint_utc", "bjd_tdb", "exposure_s", "phase", "relative_flux", "relative_flux_error",
                             "baseline", "normalized_flux", "error", "expected", "fit", "residual", "airmass",
                             "comparison_stars", "excluded_reason"])
            fit = record["fit"]
            for i, frame in enumerate(rows):
                writer.writerow([frame["file"], frame["utc"], frame["bjd"], frame["seconds"], fit["phase"][i],
                                 frame["flux"], frame["error"], fit["trend"][i], fit["normalized"][i],
                                 fit["uncertainty"][i], fit["expected"][i], fit["model"][i] if fit["fitted"] else "",
                                 fit["residuals"][i] if fit["fitted"] else "", frame["airmass"],
                                 ", ".join(frame["comparisons"]), ""])
            for filename, reason in excluded:
                writer.writerow([filename] + [""] * 14 + [reason])
        (stage / "Fit.json").write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf-8")
        stage.rename(final)
    return str(final / "Transit.png")


def _analyze_run(planet, band, frames, rejected, settings, directory, cancel):
    params = planet.metadata["transit_parameters"]
    limb = limb_coefficients(band, params["teff"], params["logg"])
    t, flux, error, seconds, air = (np.array([f[k] for f in frames], dtype=float)
                                    for k in ("bjd", "flux", "error", "seconds", "airmass"))
    fit = fit_transit(t, flux, error, seconds, air, params, limb, cancel)
    equipment = frames[0]["equipment"]
    record = dict(planet=params, catalog=planet.metadata.get("transit_catalog_source", EXOCLOCK), catalog_date=planet.metadata["transit_catalog_date"],
                  filter=band, date=frames[0]["utc"][:10], start_utc=frames[0]["utc"], span_hours=float(np.ptp(t)*24),
                  target_radec_deg=[planet.ra_deg, planet.dec_deg],
                  midpoints_utc=[f["utc"] for f in frames],
                  observer=equipment["OBSERVER"] or settings.observer_name,
                  telescope=equipment["TELESCOP"] or settings.telescope, camera=equipment["INSTRUME"] or settings.camera,
                  site=equipment["OBSERVAT"] or settings.site_name, exposures=seconds.tolist(), fit=fit,
                  geocentric_timing=any(f["site_deg_m"] is None for f in frames),
                  timing=[{k: frame[k] for k in ("file", "time_key", "site_source", "site_deg_m")} for frame in frames],
                  limb_coefficients=limb, limb_source="Claret & Bloemen 2011, ATLAS, solar metallicity, xi=2 km/s",
                  broadband_approximation=band.lower().strip() in CLEAR_FILTERS,
                  intervals="68% profile likelihood, conditional on fixed orbit and limb darkening; independent residuals",
                  prediction_uncertainty="Epoch and period propagated assuming zero covariance",
                  model_version=version("batman-package"))
    message = fit["message"]
    if fit["fitted"]:
        message = f"The star dimmed by about {100 * fit['depth']:.2f}%."
        fit_error_min = max(fit["mid_errors_days"]) * 1440
        offset = fit["oc_min"]
        if fit["predicted_unc_min"] is not None and abs(offset) <= 2*np.hypot(fit_error_min, fit["predicted_unc_min"]):
            message += " Its midpoint agrees with the prediction within the timing uncertainty."
        else:
            direction = "later" if offset > 0 else "earlier"
            message += f" The fitted midpoint was {abs(offset):.1f} minutes {direction} than predicted."
        if fit["message"] != "Transit measured.":
            message += fit["message"].removeprefix("Transit measured.")
    image = _save(record, directory, settings, frames, rejected)
    return dict(name=f"{planet.name} · {band} · {record['date']}", filter=band, message=message, plot_layout=TRANSIT_PLOT_LAYOUT,
                image=image, fit_path=str(Path(image).with_name("Fit.json")))


def make_transit_reports(planets, measurements, settings, directory, progress, cancel=lambda: None):
    results = []
    hosts = {p.metadata.get("measured_source_id") for p in planets} - {None}
    groups = defaultdict(list)
    for row in measurements:
        if row.source_id in hosts and not row.is_reference:
            groups[row.source_id, row.filter_name or "Unknown"].append(row)
    for planet in planets:
        source = planet.metadata.get("measured_source_id")
        if not source:
            continue
        first_result = len(results)
        host_catalog = planet.metadata.get("measured_source_catalog")
        matching = {}
        for (sid, band), rows in groups.items():
            if sid == source:
                host_rows = [r for r in rows if not host_catalog or r.catalog == host_catalog]
                if host_rows:
                    matching[band] = host_rows
        if not matching:
            results.append(dict(name=planet.name, message="No usable host-star measurements were found.", image=""))
        for band, rows in matching.items():
            progress(f"Checking {planet.name} for a transit in {band}.")
            coord = SkyCoord(planet.ra_deg, planet.dec_deg, unit="deg")
            frames, rejected, times, sites, airs = [], [], [], [], []
            for row in rows:
                cancel()
                try:
                    if row.is_saturated or row.excluded_from_analysis:
                        raise ValueError(", ".join(row.exclusion_reasons) or "Frame excluded")
                    if not (row.flux and row.comparison_reference_flux and row.differential_magnitude_error):
                        raise ValueError("Missing comparison brightness or measurement uncertainty")
                    flux = row.flux / row.comparison_reference_flux
                    error = flux * np.log(10) / 2.5 * row.differential_magnitude_error
                    if not np.all(np.isfinite([flux, error])) or min(flux, error) <= 0:
                        raise ValueError("Invalid relative brightness or uncertainty")
                    utc, sec, site, air, key, site_source, equipment = _frame(row, settings)
                    times.append(utc)
                    sites.append(site)
                    airs.append(air)
                    frames.append(dict(file=str(row.file_path), utc=utc.isot, seconds=float(sec), flux=float(flux),
                                       error=float(error), comparisons=row.comparison_source_ids, time_key=key,
                                       site_source=site_source, equipment=equipment,
                                       site_deg_m=None if site_source.startswith("Earth center") else
                                       [site.lon.deg, site.lat.deg, site.height.to_value(u.m)]))
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    rejected.append((str(row.file_path), str(exc), row.observation_time))
            if not frames:
                reason = rejected[0][1] if rejected else "No measured frames"
                results.append(dict(name=f"{planet.name} · {band}", filter=band, message=reason, image=""))
                continue
            locations = EarthLocation.from_geocentric(*[u.Quantity([getattr(s, axis) for s in sites])
                                                         for axis in "xyz"])
            utc = Time([t.jd for t in times], format="jd", scale="utc", location=locations)
            with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
                bjds = (utc.tdb + utc.light_travel_time(coord)).jd
                airs = np.array(airs)
                missing = ~np.isfinite(airs) | (airs < 1)
                airs[missing] = np.nan
                compute = missing & np.array([f["site_deg_m"] is not None for f in frames])
                if compute.any():
                    alt = coord.transform_to(AltAz(obstime=utc[compute], location=locations[compute]))
                    airs[compute] = np.where(alt.alt.deg > 0, alt.secz.value, np.nan)
            for frame, bjd, air in zip(frames, bjds, airs):
                frame.update(bjd=float(bjd), airmass=float(air) if np.isfinite(air) else None)
            frames.sort(key=lambda f: f["bjd"])
            params = planet.metadata["transit_parameters"]
            runs = []
            last_cycle = None
            for frame in frames:
                cycle = round((frame["bjd"] - params["t0_bjd_tdb"]) / params["period_days"])
                if not runs or last_cycle != cycle or frame["bjd"] - runs[-1][-1]["bjd"] > .25:
                    runs.append([])
                runs[-1].append(frame)
                last_cycle = cycle
            run_exclusions = [[] for run in runs]
            bounds = [(Time(run[0]["utc"]).jd, Time(run[-1]["utc"]).jd) for run in runs]
            for path, reason, when in rejected:
                if when is None and len(runs) > 1:
                    continue
                jd = Time(when).jd if when is not None else bounds[0][0]
                nearest = min(range(len(runs)), key=lambda i: max(bounds[i][0]-jd, jd-bounds[i][1], 0))
                run_exclusions[nearest].append((path, reason))
            siblings = [p.metadata["transit_parameters"] for p in planets if p is not planet
                        and p.metadata.get("measured_source_id") == source]
            for run, exclusions in zip(runs, run_exclusions):
                cancel()
                usable = []
                for frame in run:
                    for other in siblings:
                        period = other["period_days"]
                        delta = (frame["bjd"] - other["t0_bjd_tdb"] + period/2) % period - period/2
                        if abs(delta) <= other["duration_hours"]/48 + frame["seconds"]/172800:
                            exclusions.append((frame["file"], f"Overlaps the predicted transit of {other['name']}"))
                            break
                    else:
                        usable.append(frame)
                if not usable:
                    results.append(dict(name=f"{planet.name} · {band}", filter=band, message="A second planet overlapped this observation.", image=""))
                    continue
                try:
                    results.append(_analyze_run(planet, band, usable, exclusions, settings, directory, cancel))
                except (ValueError, OSError, TypeError, np.linalg.LinAlgError) as exc:
                    results.append(dict(name=f"{planet.name} · {band}", filter=band, message=str(exc), image=""))
        if host_catalog is None:
            catalogs = {r.catalog for host_rows in matching.values() for r in host_rows}
            host_catalog = catalogs.pop() if len(catalogs) == 1 else None
        for item in results[first_result:]:
            item["planet_key"] = f"{planet.catalog}:{planet.source_id}"
            if host_catalog:
                item["host_key"] = f"{host_catalog}:{source}"
    signature = transit_input_signature(planets, measurements, settings)
    for item in results:
        item["input_signature"] = signature
    return results
