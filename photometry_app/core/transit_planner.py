"""Predict observable portions of known transits for one observing site."""
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import ceil, floor, hypot

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, TETE, get_sun
from astropy.time import Time
from astropy.utils import iers

from .transit_catalog import transit_catalog
from .variable_ephemeris import _observer_location, _resolve_timezone


SUN_LIMIT = -12.0  # End of nautical twilight


@dataclass(frozen=True)
class TransitWindow:
    name: str
    coordinates: str
    ra_deg: float
    dec_deg: float
    start: datetime
    mid: datetime
    end: datetime
    visible_start: datetime
    visible_end: datetime
    full: bool
    max_altitude: float
    magnitude: float | None
    depth_mmag: float | None
    min_aperture_mm: float | None
    timing_error_min: float | None

    @property
    def dip_percent(self):
        if self.depth_mmag is None:
            return None
        return 100 * -np.expm1(-self.depth_mmag * np.log(10) / 2500)


def _visible_spans(seconds, star_margin, dark_margin):
    """Intersect the two linearly interpolated visibility limits in each segment."""
    spans = []
    for index in range(len(seconds) - 1):
        a, b = seconds[index:index + 2]
        left, right = a, b
        for margin in (star_margin, dark_margin):
            y0, y1 = margin[index:index + 2]
            if y0 < 0 and y1 < 0:
                right = left
                break
            if (y0 < 0) != (y1 < 0):
                crossing = a + (b - a) * y0 / (y0 - y1)
                if y0 < 0:
                    left = max(left, crossing)
                else:
                    right = min(right, crossing)
        if left < right:
            if spans and spans[-1][1] == left:
                spans[-1] = (spans[-1][0], right)
            else:
                spans.append((left, right))
    return spans


def plan_transits(*, first_date: date, nights, timezone_name, latitude_deg, longitude_deg,
                  elevation_m, min_altitude_deg, cache_dir, now=None, cancelled=lambda: False):
    location = _observer_location(latitude_deg, longitude_deg, elevation_m)
    if location is None:
        raise ValueError("Set your observing latitude and longitude in Settings to find visible transits.")
    if not 1 <= nights <= 7:
        raise ValueError("Choose one to seven nights.")
    zone = _resolve_timezone(timezone_name)
    now = (now or datetime.now(UTC)).astimezone(zone)
    start = datetime.combine(first_date, time(12), zone)
    end = datetime.combine(first_date + timedelta(days=nights), time(12), zone)
    if first_date == now.date():
        start = now  # Includes the remaining hours of darkness before dawn.
    rows, coords, stamp = transit_catalog(cache_dir)
    start_sec, end_sec = start.timestamp(), end.timestamp()
    bounds = Time([start_sec, end_sec], format="unix").tdb.jd
    indices, cycles, centers = [], [], []
    right_ascensions, declinations = coords.ra.deg, coords.dec.deg
    for index, row in enumerate(rows):
        period, epoch, duration = (row.get(k) for k in ("period_days", "t0_bjd_tdb", "duration_hours"))
        if not (period and epoch and duration and period > duration / 24 > 0):
            continue
        if 90 - abs(latitude_deg - declinations[index]) < min_altitude_deg - 1:
            continue
        # Allow for half the transit plus the Earth's barycentric light-time correction.
        pad = duration / 48 + .007
        first, last = ceil((bounds[0]-pad-epoch)/period), floor((bounds[1]+pad-epoch)/period)
        for cycle in range(first, last + 1):
            indices.append(index)
            cycles.append(cycle)
            centers.append(epoch + period * cycle)
    if not centers or cancelled():
        return [], stamp

    seconds = np.linspace(start_sec, end_sec, ceil((end_sec-start_sec)/300) + 1)
    grid = Time(seconds, format="unix", location=location)
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        bary = Time(centers, format="jd", scale="tdb", location=location)
        # A single inverse light-time iteration is accurate to well under a second.
        mid_times = (bary - bary.light_travel_time(coords[indices])).utc.unix
        sun_alt = get_sun(grid).transform_to(AltAz(obstime=grid, location=location)).alt.deg
        sidereal = np.unwrap(grid.sidereal_time("apparent").rad)
        apparent = coords.transform_to(TETE(obstime=grid[len(grid)//2]))
    sin_lat, cos_lat = np.sin(location.lat.rad), np.cos(location.lat.rad)
    ra, dec = apparent.ra.rad, apparent.dec.rad
    events = []
    def local(seconds):
        return datetime.fromtimestamp(seconds, zone)

    for index, cycle, mid in zip(indices, cycles, mid_times):
        if cancelled():
            return [], stamp
        row = rows[index]
        half = row["duration_hours"] * 1800
        ingress, egress = mid - half, mid + half
        left, right = max(ingress, start_sec), min(egress, end_sec)
        if right <= left:
            continue
        lo, hi = np.searchsorted(seconds, [left, right], side="left")
        times = np.unique(np.r_[left, seconds[lo:hi], right])
        dark = SUN_LIMIT - np.interp(times, seconds, sun_alt)
        if np.max(dark) < 0:
            continue
        hour_angle = np.interp(times, seconds, sidereal) - ra[index]
        altitude = np.rad2deg(np.arcsin(np.clip(sin_lat*np.sin(dec[index])
                                  + cos_lat*np.cos(dec[index])*np.cos(hour_angle), -1, 1)))
        for a, b in _visible_spans(times, altitude - min_altitude_deg, dark):
            if b - a < 60:  # The schedule displays whole minutes.
                continue
            inside = np.r_[a, times[(times > a) & (times < b)], b]
            timing_error = None
            if row.get("t0_unc") is not None and row.get("period_unc") is not None:
                timing_error = hypot(row["t0_unc"], cycle * row["period_unc"]) * 1440
            inches = row.get("min_telescope_inches")
            events.append(TransitWindow(
                row["name"], f"{row['ra_j2000']}  {row['dec_j2000']}",
                float(right_ascensions[index]), float(declinations[index]),
                local(ingress), local(mid), local(egress), local(a), local(b),
                a == ingress and b == egress, float(np.max(np.interp(inside, times, altitude))),
                row.get("v_mag"), row.get("depth_r_mmag"), inches * 25.4 if inches else None,
                timing_error))
    events.sort(key=lambda event: event.visible_start.timestamp())
    return events, stamp
