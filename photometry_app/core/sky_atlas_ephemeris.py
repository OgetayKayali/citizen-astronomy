"""Offline observer-dependent planet and satellite positions for Sky Atlas."""
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import hashlib
import json
import logging
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.interpolate import CubicSpline

from .sky_atlas_bodies import BODIES, PLANETS, Body, comet_body
from .sky_atlas_comets import trajectory
from .sky_atlas_frames import horizon_matrix, timescale
from .sky_atlas_orientation import has_orientation, orientation_samples, viewing_geometry

DATA = Path(__file__).resolve().parents[1] / "data"
AU_KM = 149597870.7
START = datetime(2020, 1, 1, tzinfo=UTC).timestamp()
END = datetime(2041, 1, 1, tzinfo=UTC).timestamp()
LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MoonShadow:
    """Axis intercept on the planet's sky plane, in equatorial radii, pole up."""
    x: float
    y: float
    radius: float
    penumbra: float


@dataclass(frozen=True, slots=True)
class BodyState:
    body: Body
    ra_deg: float
    dec_deg: float
    altitude: float
    azimuth: float
    distance_km: float
    diameter_arcsec: float
    magnitude: float | None
    phase: float
    sun_pa: float
    pole_pa: float
    latitude: float
    rotation: float  # east longitude at disk center, radians
    approximate: bool
    east_arcsec: float = 0.
    north_arcsec: float = 0.
    occulted: bool = False
    transiting: bool = False
    eclipsed: bool = False
    partial: bool = False
    zenith_pa: float = 0.  # position angle of local up, measured north through east
    oriented: bool = True
    emission_time: float | None = None  # UTC timestamp of reflected light at the body
    shadows: tuple[MoonShadow, ...] = ()
    heliocentric_au: float | None = None
    gas_pa: float | None = None  # projected anti-solar direction, north through east
    dust_pa: float | None = None  # projected negative heliocentric velocity

    def as_object(self):
        return self.body.as_object(self.ra_deg, self.dec_deg, self.magnitude)

    @property
    def illumination(self):
        return (1 + math.cos(self.phase)) * .5

    @property
    def separation(self):
        return math.hypot(self.east_arcsec, self.north_arcsec)

    @property
    def status(self):
        parts = []
        if self.occulted:
            parts.append("Behind " + BODIES[self.body.parent_id].name)
        elif self.transiting:
            parts.append("In transit")
        elif self.partial:
            parts.append("Partly hidden")
        if self.eclipsed:
            parts.append("In eclipse")
        if self.altitude < 0:
            parts.append("Below horizon")
        return " · ".join(parts)


def _unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def _minor_magnitude(body, xyz, sunlight):
    """Approximate visual magnitude from distance and solar phase angle."""
    distances = np.linalg.norm(xyz, axis=1) * np.linalg.norm(sunlight, axis=1)
    cosine = np.clip(-np.einsum("ij,ij->i", xyz, sunlight) / distances, -1., 1.)
    base = body.absolute_magnitude + 5 * np.log10(distances / AU_KM**2)
    angle = np.arccos(cosine)
    # Linear small-phase fits to Horizons quantities 9, 19, 20 and 24 at
    # monthly epochs in 2026. Earth's view spans under two degrees here.
    if body.id == 999:
        return base + .041 * np.degrees(angle)
    if body.id == 901:
        return base
    # Bowell H,G model for the remaining minor planets.
    tangent = np.tan(.5 * angle)
    phase = ((1 - body.slope) * np.exp(-3.33 * tangent**.63)
             + body.slope * np.exp(-1.87 * tangent**1.22))
    return base - 2.5 * np.log10(phase)


def _tangent(v):
    east = _unit(np.stack((-v[..., 1], v[..., 0], np.zeros_like(v[..., 0])), axis=-1))
    return east, np.cross(v, east)


def _apparent_coordinates(local, latitude_deg):
    """Apparent RA (up to a common sidereal angle) and Dec of date in radians.

    Undo the site's latitude rotation on the airless east/north/up directions.
    The sidereal angle cancels in the satellite-minus-parent RA difference.
    """
    phi = math.radians(latitude_deg)
    s, c = math.sin(phi), math.cos(phi)
    east, north, up = local.T
    return np.arctan2(east, c*up - s*north), np.arcsin(np.clip(c*north + s*up, -1., 1.))


def _moon_state(moon, planet, offset, projected, relative, toward_sun, sun_distance):
    # Test the limb in the same ICRF tangent plane as the rendered pole.
    # The tabulated apparent X/Y offsets use a different north reference.
    east, north = projected
    s, c = math.sin(planet.pole_pa), math.cos(planet.pole_pa)
    ratio = math.hypot(math.sin(planet.latitude), planet.body.polar_ratio * math.cos(planet.latitude))
    r = planet.diameter_arcsec / 2
    x, y = east*c - north*s, (east*s + north*c) / ratio
    radial = math.hypot(x, y)
    # Convert the stretched ellipse radius back to a distance normal to the
    # limb near contact, where the finite moon diameter matters.
    limb_distance = (radial - r) * radial / math.hypot(x, y/ratio) if radial else -r
    behind = moon.distance_km > planet.distance_km
    # A moon's center can be in the umbra even when it clears the disk.
    # The cone narrows according to the distance from the planet to the Sun.
    depth = -float(relative @ toward_sun)
    perp = math.sqrt(max(0., float(relative @ relative) - depth * depth))
    shadow = planet.body.radius_km - depth * (695700. - planet.body.radius_km) / sun_distance
    return replace(moon, east_arcsec=offset[0], north_arcsec=offset[1],
                   occulted=behind and limb_distance < -moon.diameter_arcsec / 2,
                   partial=behind and abs(limb_distance) <= moon.diameter_arcsec / 2,
                   transiting=not behind and limb_distance < moon.diameter_arcsec / 2,
                   eclipsed=depth > 0 and perp < shadow)


def _cast_shadow(planet, moon, relative, toward_sun, sun_distance, direction, east, north):
    """A shadow can cross the disk before or after the moon itself."""
    depth = float(relative @ toward_sun)
    if depth <= 0:
        return planet
    radius = planet.body.radius_km
    spread = depth * 695700. / sun_distance
    if relative @ relative - depth**2 > (radius + moon.body.radius_km + spread)**2:
        return planet
    # Project the anti-solar ray into the same pole-up frame as the raster.
    # All the primaries with moons are exterior to Earth's orbit.
    step = (relative @ direction) / (toward_sun @ direction)
    point = (relative - step * toward_sun) / radius
    s, c = math.sin(planet.pole_pa), math.cos(planet.pole_pa)
    e, n = float(point @ east), float(point @ north)
    cast = MoonShadow(-e*c + n*s, e*s + n*c, moon.body.radius_km/radius, spread/radius)
    return replace(planet, shadows=planet.shadows + (cast,))


def _comet_angle(vector, east, north):
    x, y = float(vector @ east), float(vector @ north)
    if math.hypot(x, y) <= 1.e-10 * np.linalg.norm(vector):
        return None
    return math.atan2(x, y) % math.tau


class SampleWindow:
    """Interpolate vectors across a short time window, never wrapped angles."""
    def __init__(self, site, seconds, bodies, approximate, samples, velocities=None):
        self.site = site
        self.start, self.end = seconds[0], seconds[-1]
        self.bodies = bodies
        self.oriented = tuple(has_orientation(b) for b in bodies)
        self._has_moons = any(body.parent_id for body in bodies)
        self.approximate = approximate
        self.comet_velocities = {code: CubicSpline(seconds, velocity, extrapolate=False)
                                 for code, velocity in (velocities or {}).items()}
        angles = orientation_samples(bodies, seconds, np.linalg.norm(samples[..., :3], axis=-1))
        self.spline = CubicSpline(seconds, np.concatenate((samples, angles), axis=-1), extrapolate=False)

    def at(self, utc):
        seconds = utc.timestamp()
        if not self.start <= seconds <= self.end:
            raise ValueError("Time outside the sampled window")
        samples = self.spline(seconds)
        pos, apparent, sun, mag = (samples[:, :3], samples[:, 3:6], samples[:, 6:9], samples[:, 9])
        direction = _unit(pos)
        horizon = horizon_matrix(utc, *self.site[:2])
        local = _unit(apparent) @ horizon.T
        east, north = _tangent(direction)
        zenith_pa = np.arctan2(east @ horizon[2], north @ horizon[2])
        sun_distance = np.linalg.norm(sun, axis=1)
        toward_sun = sun / sun_distance[:, None]
        def dot(v, w):
            return np.einsum("ij,ij->i", v, w)
        ra = np.degrees(np.arctan2(direction[:, 1], direction[:, 0])) % 360
        dec = np.degrees(np.arcsin(direction[:, 2]))
        alt = np.degrees(np.arcsin(np.clip(local[:, 2], -1, 1)))
        az = np.degrees(np.arctan2(local[:, 0], local[:, 1])) % 360
        distance = np.linalg.norm(pos, axis=1)
        phase = np.arccos(np.clip(-dot(toward_sun, direction), -1, 1))
        sun_pa = np.arctan2(dot(toward_sun, east), dot(toward_sun, north))
        poles, longitude = viewing_geometry(samples[:, 10:13], direction)
        pole_pa = np.arctan2(dot(poles, east), dot(poles, north))
        latitude = np.arcsin(np.clip(-dot(poles, direction), -1, 1))
        if self._has_moons:
            ra_date, dec_date = _apparent_coordinates(local, self.site[0])
        states = {}
        indices = {}
        for i, body in enumerate(self.bodies):
            state = BodyState(body, float(ra[i]), float(dec[i]), float(alt[i]), float(az[i]),
                              float(distance[i]), 7200 * math.degrees(math.asin(body.radius_km / distance[i])),
                              float(mag[i]) if mag[i] < 90 else None, float(phase[i]), float(sun_pa[i]),
                              float(pole_pa[i]), float(latitude[i]), float(longitude[i]),
                              body.id in self.approximate, zenith_pa=float(zenith_pa[i]),
                              oriented=self.oriented[i], emission_time=seconds-float(distance[i])/299792.458)
            if body.comet:
                # Interpolate vectors before projection. Wrapped position
                # angles can turn rapidly at a crossing of the orbital plane.
                velocity = self.comet_velocities[body.id](seconds)
                r = float(sun_distance[i] / AU_KM)
                m1, k1 = body.comet.m1, body.comet.k1
                magnitude = None
                if m1 is not None and k1 is not None:
                    magnitude = m1 + 5 * math.log10(state.distance_km / AU_KM) + k1 * math.log10(r)
                state = replace(state, magnitude=magnitude, heliocentric_au=r,
                                gas_pa=_comet_angle(-sun[i], east[i], north[i]),
                                dust_pa=_comet_angle(-velocity, east[i], north[i]))
            if body.parent_id:
                p = indices[body.parent_id]
                delta = pos[i] - pos[p]
                # Horizons observer quantity 6 uses signed apparent RA/Dec
                # differences of date, including the parent's cos(Dec) factor.
                dra = math.remainder(ra_date[i] - ra_date[p], math.tau)
                offset = (3600 * math.degrees(dra * math.cos(dec_date[p])),
                          3600 * math.degrees(dec_date[i] - dec_date[p]))
                scale = 3600 * math.degrees(1.) / distance[i]
                projected = ((delta @ east[p]) * scale, (delta @ north[p]) * scale)
                planet = states[body.parent_id]
                state = _moon_state(state, planet, offset, projected, delta,
                                    toward_sun[p], float(sun_distance[p]))
                states[body.parent_id] = _cast_shadow(planet, state, delta, toward_sun[p], float(sun_distance[p]),
                                                      direction[p], east[p], north[p])
            states[body.id] = state
            indices[body.id] = i
        return states


class PlanetEphemeris:
    """One reader per sampling worker. Open and validate each data file once."""
    def __init__(self, directory=DATA, *, comets=()):
        self.directory = Path(directory)
        self.comets = tuple(comets)
        self.files = []
        self.systems = set()
        self.loaded = False

    def close(self):
        for kernel in self.files:
            kernel.close()
        self.files.clear()
        self.systems.clear()
        self.loaded = False

    def _load(self):
        if self.loaded:
            return
        from skyfield.api import load_file
        self.loaded = True
        try:
            entries = json.loads((self.directory / "sky_atlas_ephemeris.json").read_text("utf8"))["kernels"]
            if not isinstance(entries, list):
                raise ValueError("invalid kernel list")
        except (OSError, ValueError, KeyError, TypeError):
            LOG.warning("Atlas ephemeris unavailable. Using approximate positions.")
            return
        for item in entries:
            try:
                path = self.directory / item["file"]
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                        raise ValueError("checksum mismatch")
                kernel = load_file(str(path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                LOG.warning("Cannot load atlas ephemeris entry %s: %s", item, exc)
                continue
            if self.files:
                self.files[0].segments.extend(kernel.segments)
            self.files.append(kernel)
            self.systems.update(segment.target for segment in kernel.segments)
        # All satellite chains need the common DE file. Never let the first
        # satellite file stand in for it if the base entry is absent.
        if not {1, 2, 3, 4, 5, 6, 7, 8, 10, 399}.issubset(self.systems):
            self.close()
            self.loaded = True

    def _target(self, body):
        if body.id in self.systems:
            return body.id
        # A planetary barycenter is an approximate substitute for a missing
        # planet center. It cannot stand in for the planet's moons.
        if body in PLANETS and body.id // 100 in self.systems:
            return body.id // 100
        return None

    def sample(self, utc, site, *, moons=True, step=300, span=14400):
        """Evaluate a cubic interpolation window on a fixed UTC lattice."""
        if step <= 0 or span < 0:
            raise ValueError("Expected a positive step and nonnegative span")
        anchor = utc.timestamp()
        lower = math.floor(anchor / step) * step - span
        seconds = np.arange(lower, lower + 2*span + 2*step, step, dtype=float)
        covered = START <= anchor < END
        if covered:
            self._load()
            seconds = seconds[(seconds >= START - step) & (seconds <= END + step)]
        else:
            seconds = seconds[seconds <= START + step] if anchor < START else seconds[seconds >= END - step]
        dates = [datetime.fromtimestamp(t, UTC) for t in seconds]
        if not covered or not self.files:
            window = self._fallback(dates, seconds, site)
            if anchor < START:
                window.end = min(window.end, math.nextafter(START, -math.inf))
            elif anchor >= END:
                window.start = max(window.start, END)
            return window
        from skyfield.api import wgs84
        from skyfield.magnitudelib import planetary_magnitude
        t = timescale().from_datetimes(dates)
        kernel = self.files[0]
        observer = (kernel[399] + wgs84.latlon(*site)).at(t)
        sun = kernel[10].at(t).xyz.km.T
        samples, bodies, approx = [], [], set()
        for body in BODIES.values():
            code = self._target(body)
            if code is None or (body.parent_id and (not moons or body.parent_id not in self.systems)):
                continue
            if code != body.id:
                approx.add(body.id)
            target = observer.observe(kernel[code])
            xyz = target.xyz.km.T
            sunlight = sun - observer.xyz.km.T - xyz
            mag = np.full(len(seconds), 99.)
            if body.absolute_magnitude is not None:
                mag = _minor_magnitude(body, xyz, sunlight)
            elif not body.parent_id:
                mag = np.nan_to_num(planetary_magnitude(target), nan=99.)
            # Solar deflection and annual/diurnal aberration on the altitude path.
            apparent = target.apparent(deflectors=(10,)).xyz.km.T
            samples.append(np.column_stack((xyz, apparent, sunlight, mag)))
            bodies.append(body)
        velocities = {}
        for comet in self.comets:
            try:
                orbit = trajectory(comet)
                barycentric = kernel[10] + orbit
                target = observer.observe(barycentric)
                # Velocity relative to the Sun at emission, not apparent
                # motion across the sky (which includes Earth's velocity).
                emitted = t.ts.tdb_jd(t.whole, t.tdb_fraction - target.light_time)
                # Horizons quantity 19 includes both legs of the light
                # path. Observe the Sun from the comet at the reflection time.
                reflected = barycentric.at(emitted)
                sunlight = reflected.observe(kernel[10]).xyz.km.T
                apparent = target.apparent(deflectors=(10,)).xyz.km.T
                row = np.column_stack((target.xyz.km.T, apparent, sunlight, np.full(len(seconds), 99.)))
                if not np.isfinite(row).all():
                    raise ValueError("Non-finite samples")
                velocities[comet.spkid] = orbit.at(emitted).velocity.km_per_s.T
                samples.append(row)
                bodies.append(comet_body(comet))
            except (OSError, EOFError, ValueError, KeyError, IndexError, BadZipFile):
                LOG.warning("Cannot evaluate %s", comet.name, exc_info=True)
        # Padding supports interpolation up to the boundary. Do not expose it
        # as additional verified coverage to the caller.
        window = SampleWindow(site, seconds, bodies, approx, np.stack(samples, axis=1), velocities)
        window.start = max(window.start, START)
        window.end = min(window.end, math.nextafter(END, -math.inf))
        return window

    def _fallback(self, dates, seconds, site):
        from astropy import units as u
        from astropy.coordinates import EarthLocation, get_body, get_body_barycentric
        from astropy.time import Time
        from astropy.utils import iers
        loc = EarthLocation.from_geodetic(site[1], site[0], site[2])
        t = Time(dates)
        with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
            earth = get_body_barycentric("earth", t, ephemeris="builtin")
            observer = earth + loc.get_gcrs_posvel(t)[0]
            sun = get_body_barycentric("sun", t, ephemeris="builtin")
            samples = []
            for body in PLANETS:
                # get_body supplies apparent GCRS. Recover the light-time
                # corrected barycentric position for the catalog path so that
                # the star-field rotation does not apply aberration twice.
                apparent = get_body(body.name.lower(), t, loc, ephemeris="builtin")
                target = apparent.icrs.cartesian
                xyz = (target - observer).xyz.to_value(u.km).T
                sunlight = (sun - target).xyz.to_value(u.km).T
                samples.append(np.column_stack((xyz, apparent.cartesian.xyz.to_value(u.km).T,
                                                sunlight, np.full(len(dates), 99.))))
        return SampleWindow(site, seconds, PLANETS, {b.id for b in PLANETS}, np.stack(samples, axis=1))


def altitude_track(body, dates, site):
    """Sample an entire card in the chart worker without using canvas caches."""
    provider = PlanetEphemeris()
    try:
        seconds = np.array([date.timestamp() for date in dates])
        if not len(seconds):
            return np.empty(0)
        if START <= seconds.min() and seconds.max() < END:
            provider._load()
        code = provider._target(body)
        if code is not None or (body.comet and provider.files):
            from skyfield.api import wgs84
            t = timescale().from_datetimes(dates)
            kernel = provider.files[0]
            observer = (kernel[399] + wgs84.latlon(*site)).at(t)
            if body.comet:
                try:
                    target = kernel[10] + trajectory(body.comet)
                except (OSError, EOFError, ValueError, KeyError, IndexError, BadZipFile):
                    return None
            else:
                target = kernel[code]
            return observer.observe(target).apparent(deflectors=(10,)).altaz()[0].degrees
        if body.parent_id or body.mpc_number or body.comet:
            return None
        from astropy.coordinates import AltAz, EarthLocation, get_body
        from astropy.time import Time
        from astropy.utils import iers
        loc = EarthLocation.from_geodetic(site[1], site[0], site[2])
        with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
            time = Time(dates)
            return get_body(body.name.lower(), time, loc, ephemeris="builtin").transform_to(
                AltAz(obstime=time, location=loc)).alt.deg
    finally:
        provider.close()
