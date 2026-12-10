"""Clear-sky solar geometry, zenith luminance and display lighting for Sky Atlas."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass(frozen=True)
class Sun:
    ra: float
    dec: float
    radius: float
    direction: tuple[float, float, float]
    altitude: float


@lru_cache(maxsize=8)
def _orbit(minute):
    # Meeus, Astronomical Algorithms, ch. 25. Apparent ecliptic longitude
    # and true obliquity give equatorial coordinates of date for atlas GMST.
    t = (minute / 1440 + 2440587.5 - 2451545) / 36525
    mean_lon = (280.46646 + t*(36000.76983 + .0003032*t)) % 360
    anomaly = math.radians((357.52911 + t*(35999.05029 - .0001537*t)) % 360)
    center = ((1.914602 - t*(.004817 + .000014*t))*math.sin(anomaly)
              + (.019993 - .000101*t)*math.sin(2*anomaly) + .000289*math.sin(3*anomaly))
    node = math.radians(125.04 - 1934.136*t)
    lon = math.radians(mean_lon + center - .00569 - .00478*math.sin(node))
    obliquity = math.radians(23.439291 - .0130042*t + .00256*math.cos(node))
    eccentricity = .016708634 - t*(.000042037 + .0000001267*t)
    distance = 1.000001018*(1-eccentricity**2)/(1+eccentricity*math.cos(anomaly+math.radians(center)))
    return (math.cos(lon), math.cos(obliquity)*math.sin(lon), math.sin(obliquity)*math.sin(lon)), distance


def solar_position(when, matrix):
    eq, distance = _orbit(math.floor(when.timestamp()/60))
    east, north, up = (sum(a*b for a, b in zip(row, eq)) for row in matrix)
    up -= math.radians(8.794/3600)/distance  # horizontal solar parallax
    length = math.hypot(east, north, up)
    direction = (east/length, north/length, up/length)
    x, y, z = (sum(a*b for a, b in zip(row, direction)) for row in zip(*matrix))
    return Sun(math.degrees(math.atan2(y, x)) % 360, math.degrees(math.asin(min(1,max(-1,z)))),
               .26656/distance, direction, math.degrees(math.asin(direction[2])))


def night_luminance(bortle):
    # Representative zenith V magnitudes per square arcsecond. Bortle classes
    # are observational descriptions, so these are model presets.
    mag = (21.98, 21.85, 21.65, 21.25, 20.45, 19.65, 18.95, 18.2, 17.2)[bortle-1]
    return 108000 * 10**(-.4*mag)


def solar_luminance(alt):
    """Solar contribution to zenith luminance (cd/m²), clear sky."""
    if alt <= -18:
        return 0.
    # Patat et al. 2006, Table 1, V band, fit valid at depression 5–15°.
    # Remove the natural floor before adding artificial skyglow separately.
    depression = min(15., max(5., -alt)) - 5
    mag = 11.84 + 1.518*depression - .057*depression**2
    twilight = max(0., 108000*10**(-.4*mag) - night_luminance(1))
    if alt < -15:
        return twilight*((alt+18)/3)**2
    if alt <= -5:
        return twilight
    # Preetham, Shirley & Smits 1999, zenith luminance at clear-sky turbidity 2.
    t = 2.
    theta = math.radians(90-max(0., alt))
    chi = (4/9-t/120)*(math.pi-2*theta)
    day = 1000*((4.0453*t-4.971)*math.tan(chi)-.2155*t+2.4192)
    if alt < 0:
        return twilight*(day/twilight)**((alt+5)/5)
    return day


def solar_transmission(alt):
    """Beer–Lambert extinction at representative red, green and blue wavelengths."""
    h = max(0., alt)
    mass = 1/(math.sin(math.radians(h))+.50572*(h+6.07995)**-1.6364)
    return tuple(math.exp(-mass*tau) for tau in (.051, .097, .185))


@dataclass(frozen=True)
class Lighting:
    solar: float
    night_fraction: float
    magnitude_loss: float
    terrain_gain: tuple[float, float, float]


def lighting(alt, bortle, atmosphere):
    sun = solar_luminance(alt) if atmosphere else 0.
    night = night_luminance(bortle)
    fraction = night/(sun+night)
    # The existing atlas magnitude curve is calibrated to class 3. Use one
    # reference for the daylight contrast threshold at every site.
    loss = 1.25*math.log10(1 + sun/night_luminance(3))
    diffuse = min(1., math.log1p(sun*40)/math.log1p(2000*40))
    direct = max(0., math.sin(math.radians(alt)))**.45
    transmission = solar_transmission(alt) if atmosphere else (1.,1.,1.)
    # Subpixel lighting changes should not invalidate a stationary software
    # panorama on every tick of the simulation clock.
    # The low Sun warms the diffuse field light through sunset. As twilight
    # luminance falls, the cool night exposure gradually takes over.
    warmth = math.exp(-(max(0., alt)/12)**2)
    ambient_rgb = (1.6 + .85*warmth, 1.55 - .12*warmth, 1.65 - .55*warmth)
    floor = (.40, .45, .53) if atmosphere else (1., 1., 1.)
    gain = tuple(round(128 * (low + diffuse*ambient + direct*beam*tr)) / 128
                 for low, ambient, beam, tr in zip(floor,ambient_rgb,(2.3,2.,1.6),transmission))
    return Lighting(sun, fraction, loss, gain)


def daylight_rgb(up, cos_sun, altitude, light, exposure_gain=1.):
    """Display RGB from a clear-sky single-scattering approximation (float32 fast path)."""
    mu = np.clip(np.asarray(up, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    cosine = np.clip(np.asarray(cos_sun, dtype=np.float32), np.float32(-1.0), np.float32(1.0))
    # Rayleigh phase and wavelength dependence, plus forward aerosol scattering.
    rayleigh = np.float32(0.75) * (np.float32(1.0) + cosine * cosine)
    g = np.float32(0.76)
    g2 = g * g
    denom = np.maximum(np.float32(1.0e-6), np.float32(1.0) + g2 - (np.float32(2.0) * g) * cosine)
    aerosol = (np.float32(1.0) - g2) / (denom * np.sqrt(denom))
    horizon = np.exp(mu * np.float32(-5.0))
    solar_color = np.asarray(solar_transmission(altitude), dtype=np.float32)
    solar_color = solar_color / np.maximum(solar_color.max(), np.float32(1.0e-7))
    log_solar = np.log(np.maximum(solar_color, np.float32(1.0e-7)))
    reddening = np.float32(math.exp(-max(0., altitude) / 10.))
    # Twilight has blue multiply scattered light even after direct sunlight vanishes.
    blue = np.array([(0.46 / 0.65) ** 4, (0.46 / 0.55) ** 4, 1.0], dtype=np.float32)
    # At grazing incidence both the incoming and the outgoing optical paths
    # redden the circumsolar horizon. Shorter paths overhead stay blue.
    forward = np.exp(np.float32(-3.0) * (np.float32(1.0) - cosine))
    grazing = np.float32(math.exp(-(max(0., altitude) / 12.) ** 2)) * np.exp(mu * np.float32(-4.0))
    path = (grazing * (np.float32(0.2) + np.float32(0.8) * forward))[..., None]
    solar_path = np.exp(path * log_solar)
    solar_path2 = solar_path * solar_path
    solar_path3 = solar_path2 * solar_path
    radiance = (rayleigh * (np.float32(0.62) + np.float32(0.45) * horizon))[..., None] * blue * solar_path3
    radiance += (np.float32(0.035) + np.float32(0.22) * horizon)[..., None] * (np.float32(0.4) + np.float32(0.6) * solar_color)
    beam = solar_color * solar_path2
    cos_half = (cosine + np.float32(1.0)) * np.float32(0.5)
    cos_half3 = cos_half * cos_half * cos_half
    radiance += (np.float32(0.045) * aerosol + horizon * (np.float32(0.3) + np.float32(3.3) * reddening) * cos_half3)[..., None] * beam
    # A narrow aerosol lobe keeps the brightest warm sky tied to the
    # solar direction even when the disk itself is outside the viewport.
    aureole = np.exp((cosine - np.float32(1.0)) * np.float32(1.0 / 0.014)) * np.float32(math.exp(-max(0., -altitude) / 2.))
    radiance += (np.float32(2.1) * aureole)[..., None] * beam
    # Log-like exposure adaptation across the day/night luminance range.
    exposure = np.float32(min(1.05, 0.093 * math.log1p(light.solar * 65.)) * exposure_gain)
    exposed = radiance * exposure
    mapped = np.maximum(np.float32(0.0), exposed / (np.float32(1.0) + exposed))
    return np.rint(np.float32(255.0) * np.power(mapped, np.float32(1.0 / 2.2))).clip(0, 255).astype(np.uint8)


@dataclass(frozen=True)
class TerrainSkylight:
    heading: tuple[float, float]
    sunward: tuple[float, float, float]
    opposite: tuple[float, float, float]
    saturation: float
    haze: float


def terrain_skylight(sun, light):
    # Sample the same displayed sky just above the ridges at both bearings.
    # Quantize subpixel changes for the stationary software-render cache.
    day = min(1., math.log1p(light.solar*40)/math.log1p(2000*40))
    saturation = round(128*(.22+.78*day))/128
    haze = round(256*.26*(1-light.night_fraction))/256
    if haze == 0.:
        return TerrainSkylight((0., 0.), (0.,)*3, (0.,)*3, saturation, 0.)
    east, north, up = sun.direction
    horizontal = math.hypot(east, north)
    heading = tuple(round(v/max(1e-9,horizontal), 3) for v in (east,north))
    height = math.radians(2.)
    cosine = up*math.sin(height) + horizontal*math.cos(height)*np.array([1., -1.])
    colors = daylight_rgb(math.sin(height), cosine, sun.altitude, light)/255.
    return TerrainSkylight(heading, tuple(colors[0]), tuple(colors[1]), saturation, haze)
