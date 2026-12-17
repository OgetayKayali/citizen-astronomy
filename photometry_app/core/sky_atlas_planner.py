"""Astronomical planning engine for Sky Atlas's "Tonight's Best Targets" planner.

Computes local observing-night darkness windows, lunar illumination/phase/position,
fast vectorized ERFA/NumPy target altitudes across thousands of deep-sky objects,
catalog deduplication, Bortle/Moon/FOV-aware scoring, and compact sparkline curves.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, time, timedelta
import math
import re

import erfa
import numpy as np

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.sky_atlas_object_filters import (
    SKY_ATLAS_OBJECT_GROUP_BY_KEY,
    SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY,
    classify_sky_atlas_object,
)
from photometry_app.core.variable_ephemeris import _resolve_timezone
from photometry_app.ui.sky_atlas_deep_sky_images import (
    DESI_NGC_ARCHIVE_FILENAME,
    DeepSkyImage,
    deep_sky_image_for_object,
)

# ---------------------------------------------------------------------------
# Public constants & dataclasses (API contract)
# ---------------------------------------------------------------------------

DEFAULT_PLANNER_DSO_SUBTYPES: frozenset[str] = frozenset(
    subtype_key
    for group_key in ("galaxies", "nebulae", "clusters")
    if group_key in SKY_ATLAS_OBJECT_GROUP_BY_KEY
    for subtype_key in SKY_ATLAS_OBJECT_GROUP_BY_KEY[group_key].subtype_keys
)

_STAR_SUBTYPES: frozenset[str] = frozenset(
    SKY_ATLAS_OBJECT_GROUP_BY_KEY["stars"].subtype_keys
    if "stars" in SKY_ATLAS_OBJECT_GROUP_BY_KEY
    else ()
)

_STANDALONE_SUBTYPE_LABELS: dict[str, str] = {
    "galaxy_spiral": "Spiral Galaxy",
    "galaxy_elliptical": "Elliptical Galaxy",
    "galaxy_lenticular": "Lenticular Galaxy",
    "galaxy_irregular": "Irregular Galaxy",
    "galaxy_other": "Galaxy",
    "nebula_emission": "Emission Nebula",
    "nebula_reflection": "Reflection Nebula",
    "nebula_dark": "Dark Nebula",
    "nebula_planetary": "Planetary Nebula",
    "nebula_snr": "Supernova Remnant",
    "nebula_other": "Diffuse Nebula",
    "cluster_open": "Open Cluster",
    "cluster_globular": "Globular Cluster",
    "cluster_nebula": "Cluster + Nebula",
    "cluster_asterism": "Asterism & Star Cloud",
    "star_single": "Star",
    "star_multiple": "Double / Multiple Star",
    "other_unclassified": "Deep Sky Object",
}

_UNVERIFIED_GENERIC_TYPES: frozenset[str] = frozenset({"", "-", "?", "Deep Sky Object"})

_SPARKLINE_POINT_COUNT = 32
_DEDUP_RADIUS_ARCMIN = 2.5
_DEDUP_DEC_BIN_DEG = 0.05  # 3.0 arcmin (> 2.5 arcmin -> +/-1 bin guarantees full coverage)
_DEDUP_MAX_CHORD_SQ = (2.0 * math.sin(math.radians(_DEDUP_RADIUS_ARCMIN / 60.0) * 0.5)) ** 2

_VALID_SORT_MODES: frozenset[str] = frozenset(
    {"best", "peak_alt", "transit", "longest_window", "brightest", "fov_fit"}
)
_FOV_FIT_TIER: dict[str, int] = {
    "Ideal fit": 0,
    "Good fit": 1,
    "Tight / Mosaic": 2,
    "Wide field": 3,
    "": 4,
}


@dataclass(frozen=True, slots=True)
class PlannerNightWindow:
    night_start_utc: datetime
    night_end_utc: datetime
    dark_start_utc: datetime | None
    dark_end_utc: datetime | None
    twilight_mode: str  # "astronomical" | "nautical" | "civil" | "daylight"
    dark_hours: float
    moon_illumination: float  # 0.0..1.0 at mid-dark (or midnight)
    moon_phase_name: str
    moon_max_altitude_deg: float
    sample_times_utc: tuple[datetime, ...]
    sun_altitudes_deg: tuple[float, ...]
    moon_altitudes_deg: tuple[float, ...]
    dark_mask: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class SkyAtlasPlannerCriteria:
    min_altitude_deg: float = 30.0
    min_dark_window_hours: float = 0.5
    min_moon_separation_deg: float = 0.0
    enabled_subtypes: frozenset[str] | None = None  # None -> DEFAULT_PLANNER_DSO_SUBTYPES
    imaged_only: bool = False
    fov_width_arcmin: float | None = None
    fov_height_arcmin: float | None = None
    fov_fit_only: bool = False
    bortle_class: int = 3
    sort_mode: str = "best"  # "best" | "peak_alt" | "transit" | "longest_window" | "brightest" | "fov_fit"
    limit: int = 60
    include_stars: bool = False


@dataclass(frozen=True, slots=True)
class PlannedTarget:
    sky_object: SkyAtlasObject
    subtype_key: str
    group_key: str
    subtype_label: str
    has_photo: bool
    score: float                  # 0.0..100.0
    peak_altitude_deg: float
    transit_time_utc: datetime | None
    window_start_utc: datetime | None
    window_end_utc: datetime | None
    observable_hours: float
    current_altitude_deg: float
    moon_separation_deg: float
    moon_interference: str        # "Clear" | "Low" | "Moderate" | "High"
    angular_size_arcmin: float | None
    fov_fill_ratio: float | None
    fov_fit_label: str            # "Ideal fit" | "Good fit" | "Tight / Mosaic" | "Wide field" | ""
    dark_altitude_curve: tuple[float, ...]


# ---------------------------------------------------------------------------
# Curated major-axis angular sizes (arcmin) for all 110 Messier objects plus
# prominent NGC / IC / Caldwell / Barnard / Sharpless showpieces
# ---------------------------------------------------------------------------

_CURATED_ANGULAR_SIZE_ARCMIN: dict[str, float] = {
    # All 110 Messier objects
    "M1": 6.0,
    "M2": 16.0,
    "M3": 18.0,
    "M4": 36.0,
    "M5": 23.0,
    "M6": 25.0,
    "M7": 80.0,
    "M8": 90.0,
    "M9": 12.0,
    "M10": 20.0,
    "M11": 14.0,
    "M12": 16.0,
    "M13": 20.0,
    "M14": 11.0,
    "M15": 18.0,
    "M16": 35.0,
    "M17": 45.0,
    "M18": 9.0,
    "M19": 17.0,
    "M20": 28.0,
    "M21": 13.0,
    "M22": 32.0,
    "M23": 27.0,
    "M24": 90.0,
    "M25": 32.0,
    "M26": 15.0,
    "M27": 8.0,
    "M28": 11.2,
    "M29": 7.0,
    "M30": 12.0,
    "M31": 178.0,
    "M32": 8.7,
    "M33": 70.8,
    "M34": 35.0,
    "M35": 28.0,
    "M36": 12.0,
    "M37": 24.0,
    "M38": 21.0,
    "M39": 32.0,
    "M40": 0.8,
    "M41": 38.0,
    "M42": 85.0,
    "M43": 20.0,
    "M44": 95.0,
    "M45": 110.0,
    "M46": 27.0,
    "M47": 30.0,
    "M48": 54.0,
    "M49": 10.2,
    "M50": 16.0,
    "M51": 11.2,
    "M52": 13.0,
    "M53": 13.0,
    "M54": 12.0,
    "M55": 19.0,
    "M56": 8.8,
    "M57": 1.4,
    "M58": 5.9,
    "M59": 5.4,
    "M60": 7.4,
    "M61": 6.5,
    "M62": 15.0,
    "M63": 12.6,
    "M64": 10.0,
    "M65": 9.8,
    "M66": 9.1,
    "M67": 30.0,
    "M68": 11.0,
    "M69": 9.8,
    "M70": 8.0,
    "M71": 7.2,
    "M72": 6.6,
    "M73": 2.8,
    "M74": 10.5,
    "M75": 6.8,
    "M76": 2.7,
    "M77": 7.1,
    "M78": 8.0,
    "M79": 9.6,
    "M80": 10.0,
    "M81": 26.9,
    "M82": 11.2,
    "M83": 12.9,
    "M84": 6.5,
    "M85": 7.1,
    "M86": 8.9,
    "M87": 8.3,
    "M88": 6.9,
    "M89": 5.1,
    "M90": 9.5,
    "M91": 5.4,
    "M92": 14.0,
    "M93": 22.0,
    "M94": 11.2,
    "M95": 7.4,
    "M96": 7.6,
    "M97": 3.4,
    "M98": 9.8,
    "M99": 5.4,
    "M100": 7.4,
    "M101": 28.8,
    "M102": 6.5,
    "M103": 6.0,
    "M104": 8.7,
    "M105": 5.4,
    "M106": 18.6,
    "M107": 13.0,
    "M108": 8.7,
    "M109": 7.6,
    "M110": 21.9,
    # Prominent NGC / Caldwell / Messier-counterpart showpieces
    "NGC 55": 32.4,
    "NGC 104": 30.9,    # 47 Tucanae
    "NGC 185": 11.7,
    "NGC 205": 21.9,    # M110
    "NGC 221": 8.7,     # M32
    "NGC 224": 178.0,   # M31
    "NGC 246": 4.6,     # Skull Nebula
    "NGC 247": 21.4,
    "NGC 253": 27.5,    # Sculptor Galaxy
    "NGC 281": 35.0,    # Pacman Nebula
    "NGC 292": 320.0,   # Small Magellanic Cloud
    "NGC 300": 21.9,
    "NGC 457": 20.0,    # Owl / ET Cluster
    "NGC 598": 70.8,    # M33
    "NGC 663": 16.0,
    "NGC 752": 50.0,
    "NGC 869": 30.0,    # Double Cluster (h Per)
    "NGC 884": 30.0,    # Double Cluster (chi Per)
    "NGC 891": 13.5,    # Silver Sliver Galaxy
    "NGC 1097": 9.3,
    "NGC 1232": 7.4,
    "NGC 1300": 6.2,
    "NGC 1316": 12.0,   # Fornax A
    "NGC 1333": 6.0,
    "NGC 1365": 11.2,   # Great Barred Spiral
    "NGC 1499": 145.0,  # California Nebula
    "NGC 1532": 12.6,
    "NGC 1952": 6.0,    # M1
    "NGC 1976": 85.0,   # M42
    "NGC 1977": 20.0,   # Running Man Nebula
    "NGC 1982": 20.0,   # M43
    "NGC 2024": 30.0,   # Flame Nebula
    "NGC 2070": 40.0,   # Tarantula Nebula
    "NGC 2174": 40.0,   # Monkey Head Nebula
    "NGC 2237": 80.0,   # Rosette Nebula
    "NGC 2238": 80.0,
    "NGC 2239": 80.0,
    "NGC 2244": 24.0,   # Rosette Cluster
    "NGC 2261": 2.0,    # Hubble's Variable Nebula
    "NGC 2264": 40.0,   # Christmas Tree / Cone Nebula
    "NGC 2359": 8.0,    # Thor's Helmet
    "NGC 2362": 8.0,
    "NGC 2392": 0.8,    # Eskimo Nebula
    "NGC 2403": 21.9,
    "NGC 2516": 30.0,
    "NGC 2547": 20.0,
    "NGC 2683": 9.3,    # UFO Galaxy
    "NGC 2841": 8.1,
    "NGC 2903": 12.6,
    "NGC 3031": 26.9,   # M81
    "NGC 3034": 11.2,   # M82
    "NGC 3115": 7.2,    # Spindle Galaxy
    "NGC 3132": 1.4,    # Eight-Burst Nebula
    "NGC 3184": 7.4,
    "NGC 3242": 1.4,    # Ghost of Jupiter
    "NGC 3372": 120.0,  # Carina Nebula
    "NGC 3521": 11.0,
    "NGC 3532": 55.0,   # Wishing Well Cluster
    "NGC 3628": 14.8,   # Hamburger Galaxy
    "NGC 3766": 12.0,
    "NGC 4038": 5.2,    # Antennae Galaxies
    "NGC 4039": 3.1,
    "NGC 4214": 8.5,
    "NGC 4244": 16.6,
    "NGC 4449": 6.2,
    "NGC 4490": 6.3,    # Cocoon Galaxy
    "NGC 4559": 10.7,
    "NGC 4565": 15.9,   # Needle Galaxy
    "NGC 4594": 8.7,    # M104 Sombrero
    "NGC 4631": 15.5,   # Whale Galaxy
    "NGC 4656": 15.1,   # Hockey Stick Galaxy
    "NGC 4725": 10.7,
    "NGC 4755": 10.0,   # Jewel Box Cluster
    "NGC 4945": 20.0,
    "NGC 5033": 10.7,
    "NGC 5128": 25.7,   # Centaurus A
    "NGC 5139": 36.3,   # Omega Centauri
    "NGC 5194": 11.2,   # M51 Whirlpool
    "NGC 5195": 5.8,
    "NGC 5236": 12.9,   # M83
    "NGC 5457": 28.8,   # M101 Pinwheel
    "NGC 5866": 6.5,    # M102
    "NGC 5907": 12.8,   # Knife Edge Galaxy
    "NGC 6188": 20.0,   # Fighting Dragons of Ara
    "NGC 6205": 20.0,   # M13
    "NGC 6231": 15.0,
    "NGC 6302": 3.0,    # Bug Nebula
    "NGC 6334": 40.0,   # Cat's Paw Nebula
    "NGC 6357": 40.0,   # Lobster Nebula
    "NGC 6514": 28.0,   # M20 Trifid
    "NGC 6523": 90.0,   # M8 Lagoon
    "NGC 6543": 0.4,    # Cat's Eye Nebula
    "NGC 6611": 35.0,   # M16 Eagle
    "NGC 6618": 45.0,   # M17 Omega
    "NGC 6720": 1.4,    # M57 Ring
    "NGC 6744": 20.0,
    "NGC 6822": 15.5,   # Barnard's Galaxy
    "NGC 6826": 0.5,    # Blinking Planetary
    "NGC 6853": 8.0,    # M27 Dumbbell
    "NGC 6888": 18.0,   # Crescent Nebula
    "NGC 6946": 11.5,   # Fireworks Galaxy
    "NGC 6960": 70.0,   # Western Veil Nebula
    "NGC 6992": 60.0,   # Eastern Veil Nebula
    "NGC 6995": 12.0,   # Eastern Veil extension
    "NGC 7000": 120.0,  # North America Nebula
    "NGC 7009": 0.7,    # Saturn Nebula
    "NGC 7023": 18.0,   # Iris Nebula
    "NGC 7293": 16.0,   # Helix Nebula
    "NGC 7331": 10.5,   # Deer Lick Group
    "NGC 7380": 25.0,   # Wizard Nebula
    "NGC 7635": 15.0,   # Bubble Nebula
    "NGC 7662": 0.6,    # Blue Snowball
    "NGC 7789": 16.0,   # Caroline's Rose
    "NGC 7814": 5.5,    # Little Sombrero
    # Prominent IC showpieces
    "IC 342": 21.4,
    "IC 405": 37.0,     # Flaming Star Nebula
    "IC 410": 40.0,     # Tadpole Nebula
    "IC 434": 60.0,     # Horsehead emission backdrop
    "IC 443": 50.0,     # Jellyfish Nebula
    "IC 1318": 180.0,   # Sadr Region
    "IC 1396": 170.0,   # Elephant's Trunk Nebula
    "IC 1805": 150.0,   # Heart Nebula
    "IC 1848": 150.0,   # Soul Nebula
    "IC 2118": 180.0,   # Witch Head Nebula
    "IC 2177": 120.0,   # Seagull Nebula
    "IC 2602": 100.0,   # Southern Pleiades
    "IC 2944": 75.0,    # Running Chicken Nebula
    "IC 4592": 150.0,   # Blue Horsehead Nebula
    "IC 4604": 60.0,    # Rho Ophiuchi cloud complex
    "IC 4665": 70.0,
    "IC 5067": 60.0,    # Pelican Nebula
    "IC 5070": 60.0,    # Pelican Nebula
    "IC 5146": 12.0,    # Cocoon Nebula
    # Prominent Barnard, Sharpless, and Local showpieces
    "BARNARD 33": 8.0,  # Horsehead Nebula
    "SH2-101": 16.0,    # Tulip Nebula
    "SH2-129": 140.0,   # Flying Bat Nebula
    "SH2-155": 50.0,    # Cave Nebula
    "SH2-240": 180.0,   # Spaghetti Nebula
    "SH2-308": 40.0,    # Dolphin Head Nebula
    "MELOTTE 25": 330.0,  # Hyades
    "MELOTTE 111": 275.0, # Coma Star Cluster
    "HYADES": 330.0,
    "LARGE MAGELLANIC CLOUD": 645.0,
    "LMC": 645.0,
    "SMALL MAGELLANIC CLOUD": 320.0,
    "SMC": 320.0,
}

# ---------------------------------------------------------------------------
# Meeus Ch. 47 lunar ephemeris constants (matching moon_system.py without Qt)
# ---------------------------------------------------------------------------

_EARTH_EQUATORIAL_RADIUS_KM = 6378.137
_EARTH_FLATTENING = 1.0 / 298.257223563
_EARTH_E2 = _EARTH_FLATTENING * (2.0 - _EARTH_FLATTENING)

_MEEUS_MOON_LR_TERMS: tuple[tuple[int, int, int, int, int, int], ...] = (
    (0, 0, 1, 0, 6288774, -20905355),
    (2, 0, -1, 0, 1274027, -3699111),
    (2, 0, 0, 0, 658314, -2955968),
    (0, 0, 2, 0, 213618, -569925),
    (0, 1, 0, 0, -185116, 48888),
    (0, 0, 0, 2, -114332, -3149),
    (2, 0, -2, 0, 58793, 246158),
    (2, -1, -1, 0, 57066, -152138),
    (2, 0, 1, 0, 53322, -170733),
    (2, -1, 0, 0, 45758, -204586),
    (0, 1, -1, 0, -40923, -129620),
    (1, 0, 0, 0, -34720, 108743),
    (0, 1, 1, 0, -30383, 104755),
    (2, 0, 0, -2, 15327, 10321),
    (0, 0, 1, 2, -12528, 0),
    (0, 0, 1, -2, 10980, 79661),
    (4, 0, -1, 0, 10675, -34782),
    (0, 0, 3, 0, 10034, -23210),
    (4, 0, -2, 0, 8548, -21636),
    (2, 1, -1, 0, -7888, 24208),
    (2, 1, 0, 0, -6766, 30824),
    (1, 0, -1, 0, -5163, -8379),
    (1, 1, 0, 0, 4987, -16675),
    (2, -1, 1, 0, 4036, -12831),
    (2, 0, 2, 0, 3994, -10445),
    (4, 0, 0, 0, 3861, -11650),
    (2, 0, -3, 0, 3665, 14403),
    (0, 1, -2, 0, -2689, -7003),
    (2, 0, -1, 2, -2602, 0),
    (2, -1, -2, 0, 2390, 10056),
    (1, 0, 1, 0, -2348, 6322),
    (2, -2, 0, 0, 2236, -9884),
    (0, 1, 2, 0, -2120, 5751),
    (0, 2, 0, 0, -2069, 0),
    (2, -2, -1, 0, 2048, -4950),
    (2, 0, 1, -2, -1773, 4130),
    (2, 0, 0, 2, -1595, 0),
    (4, -1, -1, 0, 1215, -3958),
    (0, 0, 2, 2, -1110, 0),
    (3, 0, -1, 0, -892, 3258),
    (2, 1, 1, 0, -810, 2616),
    (4, -1, -2, 0, 759, -1897),
    (0, 2, -1, 0, -713, -2117),
    (2, 2, -1, 0, -700, 2354),
    (2, 1, -2, 0, 691, 0),
    (2, -1, 0, -2, 596, 0),
    (4, 0, 1, 0, 549, -1423),
    (0, 0, 4, 0, 537, -1117),
    (4, -1, 0, 0, 520, -1571),
    (1, 0, -2, 0, -487, -1739),
)

_MEEUS_MOON_B_TERMS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 0, 0, 1, 5128122),
    (0, 0, 1, 1, 280602),
    (0, 0, 1, -1, 277693),
    (2, 0, 0, -1, 173237),
    (2, 0, -1, 1, 55413),
    (2, 0, -1, -1, 46271),
    (2, 0, 0, 1, 32573),
    (0, 0, 2, 1, 17198),
    (2, 0, 1, -1, 9266),
    (0, 0, 2, -1, 8822),
    (2, -1, 0, -1, 8216),
    (2, 0, -2, -1, 4324),
    (2, 0, 1, 1, 4200),
    (2, 1, 0, -1, -3359),
    (2, -1, -1, 1, 2463),
    (2, -1, 0, 1, 2211),
    (2, -1, -1, -1, 2065),
    (0, 1, -1, -1, -1870),
    (4, 0, -1, -1, 1828),
    (0, 1, 0, 1, -1794),
    (0, 0, 0, 3, -1749),
    (0, 1, -1, 1, -1565),
    (1, 0, 0, 1, -1491),
    (0, 1, 1, 1, -1475),
    (0, 1, 1, -1, -1410),
    (0, 1, 0, -1, -1344),
    (1, 0, 0, -1, -1335),
    (0, 0, 3, 1, 1107),
    (4, 0, 0, -1, 1021),
    (4, 0, -1, 1, 833),
)

_MEEUS_LR_MAT = np.array(
    [(d, m, mp, f) for d, m, mp, f, _cl, _cr in _MEEUS_MOON_LR_TERMS],
    dtype=np.float64,
)
_MEEUS_LR_E_POW = np.array(
    [abs(m) for _d, m, _mp, _f, _cl, _cr in _MEEUS_MOON_LR_TERMS],
    dtype=np.int64,
)
_MEEUS_LR_CL = np.array(
    [cl for _d, _m, _mp, _f, cl, _cr in _MEEUS_MOON_LR_TERMS],
    dtype=np.float64,
)
_MEEUS_LR_CR = np.array(
    [cr for _d, _m, _mp, _f, _cl, cr in _MEEUS_MOON_LR_TERMS],
    dtype=np.float64,
)
_MEEUS_B_MAT = np.array(
    [(d, m, mp, f) for d, m, mp, f, _cb in _MEEUS_MOON_B_TERMS],
    dtype=np.float64,
)
_MEEUS_B_E_POW = np.array(
    [abs(m) for _d, m, _mp, _f, _cb in _MEEUS_MOON_B_TERMS],
    dtype=np.int64,
)
_MEEUS_B_CB = np.array(
    [cb for _d, _m, _mp, _f, cb in _MEEUS_MOON_B_TERMS],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Canonical identifier helpers
# ---------------------------------------------------------------------------

_CANONICAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:MESSIER|M)\s*0*(\d+)\b", re.IGNORECASE), "M{0}"),
    (re.compile(r"^NGC\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "NGC {0}"),
    (re.compile(r"^IC\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "IC {0}"),
    (re.compile(r"^BARNARD\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "BARNARD {0}"),
    (re.compile(r"^B\s*0*(\d+)$", re.IGNORECASE), "BARNARD {0}"),
    (re.compile(r"^(?:SH\s*2|SH2|SHARPLESS)\s*-?\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "SH2-{0}"),
    (re.compile(r"^MELOTTE\s*0*(\d+)\b", re.IGNORECASE), "MELOTTE {0}"),
)

_BARE_CATALOG_ID_RE = re.compile(
    r"^(?:M|MESSIER|NGC|IC|VDB|V\s*DB|LDN|LBN|BARNARD|B|SH\s*2|SH2|SHARPLESS|RCW|HASH|PN\s*G|MELOTTE|MEL|COLLINDER|CR|STOCK|TRUMPLER|TR|RUPRECHT|BERKELEY|BE|ABELL|PK|UGC|PGC|ESO|MCG|ARP|C)\s*-?\s*\d+[A-Za-z0-9.+\-]*$",
    re.IGNORECASE,
)


_MESSIER_TO_NGC_IC: dict[str, str] = {
    "M1": "NGC 1952", "M2": "NGC 7089", "M3": "NGC 5272", "M4": "NGC 6121",
    "M5": "NGC 5904", "M6": "NGC 6405", "M7": "NGC 6475", "M8": "NGC 6523",
    "M9": "NGC 6333", "M10": "NGC 6254", "M11": "NGC 6705", "M12": "NGC 6218",
    "M13": "NGC 6205", "M14": "NGC 6402", "M15": "NGC 7078", "M16": "NGC 6611",
    "M17": "NGC 6618", "M18": "NGC 6613", "M19": "NGC 6273", "M20": "NGC 6514",
    "M21": "NGC 6531", "M22": "NGC 6656", "M23": "NGC 6494", "M25": "IC 4725",
    "M26": "NGC 6694", "M27": "NGC 6853", "M28": "NGC 6626", "M29": "NGC 6913",
    "M30": "NGC 7099", "M31": "NGC 224", "M32": "NGC 221", "M33": "NGC 598",
    "M34": "NGC 1039", "M35": "NGC 2168", "M36": "NGC 1960", "M37": "NGC 2099",
    "M38": "NGC 1912", "M39": "NGC 7092", "M41": "NGC 2287", "M42": "NGC 1976",
    "M43": "NGC 1982", "M44": "NGC 2632", "M46": "NGC 2437", "M47": "NGC 2422",
    "M48": "NGC 2548", "M49": "NGC 4472", "M50": "NGC 2323", "M51": "NGC 5194",
    "M52": "NGC 7654", "M53": "NGC 5024", "M54": "NGC 6715", "M55": "NGC 6809",
    "M56": "NGC 6779", "M57": "NGC 6720", "M58": "NGC 4579", "M59": "NGC 4621",
    "M60": "NGC 4649", "M61": "NGC 4303", "M62": "NGC 6266", "M63": "NGC 5055",
    "M64": "NGC 4826", "M65": "NGC 3623", "M66": "NGC 3627", "M67": "NGC 2682",
    "M68": "NGC 4590", "M69": "NGC 6637", "M70": "NGC 6681", "M71": "NGC 6838",
    "M72": "NGC 6981", "M73": "NGC 6994", "M74": "NGC 628", "M75": "NGC 6864",
    "M76": "NGC 650", "M77": "NGC 1068", "M78": "NGC 2068", "M79": "NGC 1904",
    "M80": "NGC 6093", "M81": "NGC 3031", "M82": "NGC 3034", "M83": "NGC 5236",
    "M84": "NGC 4374", "M85": "NGC 4382", "M86": "NGC 4406", "M87": "NGC 4486",
    "M88": "NGC 4501", "M89": "NGC 4552", "M90": "NGC 4569", "M91": "NGC 4548",
    "M92": "NGC 6341", "M93": "NGC 2447", "M94": "NGC 4736", "M95": "NGC 3351",
    "M96": "NGC 3368", "M97": "NGC 3587", "M98": "NGC 4192", "M99": "NGC 4254",
    "M100": "NGC 4321", "M101": "NGC 5457", "M102": "NGC 5866", "M103": "NGC 581",
    "M104": "NGC 4594", "M105": "NGC 3379", "M106": "NGC 4258", "M107": "NGC 6171",
    "M108": "NGC 3556", "M109": "NGC 3992", "M110": "NGC 205",
}
_NGC_IC_TO_MESSIER: dict[str, str] = {ngc: messier for messier, ngc in _MESSIER_TO_NGC_IC.items()}


def _extract_canonical_ids(name: str, aliases: tuple[str, ...]) -> tuple[str, ...]:
    """Extract normalized canonical catalog IDs (M/NGC/IC/Barnard/Sh2/Melotte) with M<->NGC cross-links."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in (name, *aliases):
        text = str(raw or "").strip()
        if not text:
            continue
        upper = text.upper()
        if upper in ("HYADES", "LARGE MAGELLANIC CLOUD", "LMC", "SMALL MAGELLANIC CLOUD", "SMC"):
            if upper not in seen:
                seen.add(upper)
                found.append(upper)
            continue
        first = upper[0]
        if first not in ("M", "N", "I", "B", "S"):
            continue
        for pattern, template in _CANONICAL_PATTERNS:
            match = pattern.match(text)
            if match is None:
                continue
            token = template.format(match.group(1).upper())
            if token not in seen:
                seen.add(token)
                found.append(token)
            counterpart = _MESSIER_TO_NGC_IC.get(token) or _NGC_IC_TO_MESSIER.get(token)
            if counterpart is not None and counterpart not in seen:
                seen.add(counterpart)
                found.append(counterpart)
            break
    return tuple(found)


def _has_common_name(sky_object: SkyAtlasObject) -> bool:
    """True when sky_object.name carries a human-readable common name (not just a bare catalog number)."""
    name = str(sky_object.name or "").strip()
    if not name:
        return False
    return _BARE_CATALOG_ID_RE.match(name) is None


# ---------------------------------------------------------------------------
# Angular size estimation
# ---------------------------------------------------------------------------

def _angular_separation_deg(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    cos_sep = (
        math.sin(dec1) * math.sin(dec2)
        + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))


def _asset_angular_span_arcmin(asset: DeepSkyImage) -> float | None:
    corners = getattr(asset, "corners", ())
    if len(corners) != 4:
        return None
    try:
        (r0, d0), (r1, d1), (r2, d2), (r3, d3) = corners
        side_a = 0.5 * (
            _angular_separation_deg(float(r0), float(d0), float(r1), float(d1))
            + _angular_separation_deg(float(r2), float(d2), float(r3), float(d3))
        )
        side_b = 0.5 * (
            _angular_separation_deg(float(r1), float(d1), float(r2), float(d2))
            + _angular_separation_deg(float(r3), float(d3), float(r0), float(d0))
        )
    except (TypeError, ValueError):
        return None
    span_arcmin = max(side_a, side_b) * 60.0
    if not math.isfinite(span_arcmin) or span_arcmin <= 0.0:
        return None
    scale = 0.46 if getattr(asset, "archive", None) == DESI_NGC_ARCHIVE_FILENAME else 0.80
    return round(span_arcmin * scale, 2)


def estimate_target_angular_size_arcmin(
    sky_object: SkyAtlasObject,
    asset: DeepSkyImage | None = None,
) -> float | None:
    """Return estimated major-axis angular size (arcmin) or ``None`` if unknown."""
    canonical_ids = _extract_canonical_ids(sky_object.name, sky_object.aliases)
    for token in canonical_ids:
        size = _CURATED_ANGULAR_SIZE_ARCMIN.get(token)
        if size is not None:
            return size
    if asset is not None:
        return _asset_angular_span_arcmin(asset)
    return None


# ---------------------------------------------------------------------------
# Fast vectorized ERFA + Meeus ephemeris for the observing night
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _NightEphemeris:
    window: PlannerNightWindow
    pnm_mid: np.ndarray            # (3, 3) GCRS -> true-of-date
    zen: np.ndarray                # (S, 3) zenith unit vectors in true-of-date
    zen_now: np.ndarray            # (3,)   zenith unit vector at observation_time_utc
    moon_topo_date: np.ndarray     # (S, 3) topocentric Moon unit vectors in true-of-date
    sun_alts_arr: np.ndarray       # (S,)
    moon_alts_arr: np.ndarray      # (S,)
    dark_mask_arr: np.ndarray      # (S,) bool
    dark_threshold_deg: float | None  # -18, -12, -6, 0, or None (lowest-sun 6h fallback)
    dark_segments: tuple[tuple[datetime, datetime], ...]
    step_seconds: float
    latitude_rad: float
    longitude_rad: float
    ee_mid: float


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _utc_datetimes_to_jd_tt(
    utc_datetimes: Sequence[datetime],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(utc_datetimes)
    years = np.empty(count, dtype=np.int32)
    months = np.empty(count, dtype=np.int32)
    days = np.empty(count, dtype=np.int32)
    hours = np.empty(count, dtype=np.int32)
    minutes = np.empty(count, dtype=np.int32)
    seconds = np.empty(count, dtype=np.float64)
    for idx, dt in enumerate(utc_datetimes):
        utc_dt = _as_utc(dt)
        years[idx] = utc_dt.year
        months[idx] = utc_dt.month
        days[idx] = utc_dt.day
        hours[idx] = utc_dt.hour
        minutes[idx] = utc_dt.minute
        seconds[idx] = utc_dt.second + utc_dt.microsecond * 1.0e-6
    u1, u2 = erfa.dtf2d("UTC", years, months, days, hours, minutes, seconds)
    t1, t2 = erfa.utctai(u1, u2)
    tt1, tt2 = erfa.taitt(t1, t2)
    return u1, u2, tt1, tt2


def _moon_phase_name_from_elongation_deg(phase_lon_deg: float) -> str:
    angle = float(phase_lon_deg) % 360.0
    if angle < 15.0 or angle >= 345.0:
        return "New Moon"
    if angle < 78.0:
        return "Waxing Crescent"
    if angle < 102.0:
        return "First Quarter"
    if angle < 165.0:
        return "Waxing Gibbous"
    if angle < 195.0:
        return "Full Moon"
    if angle < 258.0:
        return "Waning Gibbous"
    if angle < 282.0:
        return "Last Quarter"
    return "Waning Crescent"


def _extract_threshold_segments(
    sample_times: tuple[datetime, ...],
    values: np.ndarray,
    threshold: float,
    step_seconds: float,
) -> tuple[tuple[datetime, datetime], ...]:
    """Return contiguous (start_utc, end_utc) intervals where values <= threshold."""
    n = len(sample_times)
    if n < 2:
        return ()
    segments: list[tuple[datetime, datetime]] = []
    seg_start: datetime | None = None
    if float(values[0]) <= threshold:
        seg_start = sample_times[0]

    for i in range(n - 1):
        v0 = float(values[i])
        v1 = float(values[i + 1])
        in0 = v0 <= threshold
        in1 = v1 <= threshold
        if in0 and in1:
            if seg_start is None:
                seg_start = sample_times[i]
        elif (not in0) and in1:
            denom = v1 - v0
            frac = 0.0 if abs(denom) < 1.0e-12 else max(0.0, min(1.0, (threshold - v0) / denom))
            seg_start = sample_times[i] + timedelta(seconds=step_seconds * frac)
        elif in0 and (not in1):
            denom = v1 - v0
            frac = 1.0 if abs(denom) < 1.0e-12 else max(0.0, min(1.0, (threshold - v0) / denom))
            seg_end = sample_times[i] + timedelta(seconds=step_seconds * frac)
            if seg_start is not None and seg_end > seg_start:
                segments.append((seg_start, seg_end))
            seg_start = None

    if seg_start is not None and sample_times[-1] > seg_start:
        segments.append((seg_start, sample_times[-1]))
    return tuple(segments)


def _compute_night_ephemeris(
    latitude_deg: float,
    longitude_deg: float,
    elevation_m: float,
    observation_time_utc: datetime,
    timezone_name: str = "UTC",
    sample_count: int = 97,
) -> _NightEphemeris:
    obs_utc = _as_utc(observation_time_utc)
    zone = _resolve_timezone(timezone_name)
    local_now = obs_utc.astimezone(zone)
    night_day = local_now.date() - timedelta(days=int(local_now.hour < 12))
    night_start_utc = datetime.combine(night_day, time(12, 0), tzinfo=zone).astimezone(UTC)
    night_end_utc = datetime.combine(night_day + timedelta(days=1), time(12, 0), tzinfo=zone).astimezone(UTC)

    n = max(5, int(sample_count))
    duration_seconds = max(60.0, (night_end_utc - night_start_utc).total_seconds())
    step_seconds = duration_seconds / float(n - 1)
    sample_times = tuple(
        night_start_utc + timedelta(seconds=step_seconds * idx)
        for idx in range(n)
    )

    # Batch ERFA UTC -> TT for all sample times + observation_time_utc in one pass
    u1_all, u2_all, tt1_all, tt2_all = _utc_datetimes_to_jd_tt((*sample_times, obs_utc))
    u1, u2 = u1_all[:n], u2_all[:n]
    tt1, tt2 = tt1_all[:n], tt2_all[:n]
    u1_now, u2_now = float(u1_all[n]), float(u2_all[n])
    tt1_now, tt2_now = float(tt1_all[n]), float(tt2_all[n])

    mid = n // 2
    pnm_mid = np.asarray(erfa.pnm06a(tt1[mid], tt2[mid]), dtype=np.float64)
    ee_mid = float(erfa.ee06a(tt1[mid], tt2[mid]))
    gast = erfa.gmst06(u1, u2, tt1, tt2) + ee_mid

    phi = math.radians(float(latitude_deg))
    lon_rad = math.radians(float(longitude_deg))
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)

    lst = gast + lon_rad
    clst, slst = np.cos(lst), np.sin(lst)
    zen = np.stack(
        (cos_phi * clst, cos_phi * slst, np.full(n, sin_phi, dtype=np.float64)),
        axis=1,
    )

    lst_now = float(erfa.gmst06(u1_now, u2_now, tt1_now, tt2_now)) + ee_mid + lon_rad
    zen_now = np.array(
        (cos_phi * math.cos(lst_now), cos_phi * math.sin(lst_now), sin_phi),
        dtype=np.float64,
    )

    # Sun unit vectors via 3-anchor ERFA epv00 (<1e-4 deg interpolation error over 24h)
    anchor_idx = np.array((0, mid, n - 1), dtype=np.intp)
    pvh_anchors, _ = erfa.epv00(tt1[anchor_idx], tt2[anchor_idx])
    sun_anchors = -np.asarray(pvh_anchors["p"], dtype=np.float64)
    t_frac = np.linspace(0.0, 2.0, n, dtype=np.float64)
    low_mask = t_frac <= 1.0
    sun_gcrs = np.empty((n, 3), dtype=np.float64)
    w0 = t_frac[low_mask, None]
    sun_gcrs[low_mask] = sun_anchors[0] * (1.0 - w0) + sun_anchors[1] * w0
    w1 = (t_frac[~low_mask] - 1.0)[:, None]
    sun_gcrs[~low_mask] = sun_anchors[1] * (1.0 - w1) + sun_anchors[2] * w1
    sun_gcrs /= np.linalg.norm(sun_gcrs, axis=1, keepdims=True)
    sun_date = sun_gcrs @ pnm_mid.T
    sun_alts = np.degrees(np.arcsin(np.clip(np.einsum("ni,ni->n", sun_date, zen), -1.0, 1.0)))

    # Vectorized Meeus Ch. 47 + ERFA topocentric Moon position, altitude, and phase
    T = ((tt1 - 2451545.0) + tt2) / 36525.0
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T

    Lp = np.mod(218.3164477 + 481267.88123421 * T - 0.0015786 * T2 + T3 / 538841.0 - T4 / 65194000.0, 360.0)
    D = np.mod(297.8501921 + 445267.1114034 * T - 0.0018819 * T2 + T3 / 545868.0 - T4 / 113065000.0, 360.0)
    M = np.mod(357.5291092 + 35999.0502909 * T - 0.0001536 * T2 + T3 / 24490000.0, 360.0)
    Mp = np.mod(134.9633964 + 477198.8675055 * T + 0.0087414 * T2 + T3 / 69699.0 - T4 / 14712000.0, 360.0)
    F = np.mod(93.2720950 + 483202.0175233 * T - 0.0036539 * T2 - T3 / 3526000.0 + T4 / 863310000.0, 360.0)
    A1 = np.deg2rad(np.mod(119.75 + 131.849 * T, 360.0))
    A2 = np.deg2rad(np.mod(53.09 + 479264.290 * T, 360.0))
    A3 = np.deg2rad(np.mod(313.45 + 481266.484 * T, 360.0))
    E = 1.0 - 0.002516 * T - 0.0000074 * T2

    angles = np.stack((D, M, Mp, F), axis=1)
    lr_args = np.deg2rad(angles @ _MEEUS_LR_MAT.T)
    e_lr = np.power(E[:, None], _MEEUS_LR_E_POW[None, :])
    sl = (
        3958.0 * np.sin(A1)
        + 1962.0 * np.sin(np.deg2rad(Lp - F))
        + 318.0 * np.sin(A2)
        + (np.sin(lr_args) * e_lr) @ _MEEUS_LR_CL
    )
    sr = (np.cos(lr_args) * e_lr) @ _MEEUS_LR_CR

    b_args = np.deg2rad(angles @ _MEEUS_B_MAT.T)
    e_b = np.power(E[:, None], _MEEUS_B_E_POW[None, :])
    sb = (
        -2235.0 * np.sin(np.deg2rad(Lp))
        + 382.0 * np.sin(A3)
        + 175.0 * np.sin(A1 - np.deg2rad(F))
        + 175.0 * np.sin(A1 + np.deg2rad(F))
        + 127.0 * np.sin(np.deg2rad(Lp - Mp))
        - 115.0 * np.sin(np.deg2rad(Lp + Mp))
        + (np.sin(b_args) * e_b) @ _MEEUS_B_CB
    )

    lon = np.deg2rad(Lp + sl * 1.0e-6)
    lat = np.deg2rad(sb * 1.0e-6)
    dist_km = 385000.56 + sr * 1.0e-3

    dpsi, deps = erfa.nut00b(tt1[mid], tt2[mid])
    eps = float(erfa.obl06(tt1[mid], tt2[mid])) + float(deps)
    lon_app = lon + float(dpsi)
    cl, sln = np.cos(lon_app), np.sin(lon_app)
    cb, sbn = np.cos(lat), np.sin(lat)
    ce, se = math.cos(eps), math.sin(eps)

    x_date = dist_km * cb * cl
    y_date = dist_km * (cb * sln * ce - sbn * se)
    z_date = dist_km * (cb * sln * se + sbn * ce)

    geo_norm = np.maximum(1.0, dist_km)
    moon_geo_date = np.stack((x_date / geo_norm, y_date / geo_norm, z_date / geo_norm), axis=1)

    n_rad = _EARTH_EQUATORIAL_RADIUS_KM / math.sqrt(1.0 - _EARTH_E2 * sin_phi * sin_phi)
    elev_km = float(elevation_m) * 1.0e-3
    rho_c = (n_rad + elev_km) * cos_phi
    rho_s = (n_rad * (1.0 - _EARTH_E2) + elev_km) * sin_phi
    tx = x_date - rho_c * clst
    ty = y_date - rho_c * slst
    tz = z_date - rho_s
    topo_dist = np.maximum(1.0, np.sqrt(tx * tx + ty * ty + tz * tz))
    moon_topo_date = np.stack((tx / topo_dist, ty / topo_dist, tz / topo_dist), axis=1)
    moon_alts = np.degrees(np.arcsin(np.clip(np.einsum("ni,ni->n", moon_topo_date, zen), -1.0, 1.0)))

    # Select darkest available twilight regime (astronomical -> nautical -> civil -> daylight)
    dark_threshold_deg: float | None = None
    twilight_mode = "daylight"
    dark_mask = np.zeros(n, dtype=bool)
    for mode_name, threshold in (
        ("astronomical", -18.0),
        ("nautical", -12.0),
        ("civil", -6.0),
    ):
        candidate_mask = sun_alts <= threshold
        if int(np.count_nonzero(candidate_mask)) >= 2:
            twilight_mode = mode_name
            dark_threshold_deg = threshold
            dark_mask = candidate_mask
            break

    dark_segments: tuple[tuple[datetime, datetime], ...]
    if dark_threshold_deg is not None:
        dark_segments = _extract_threshold_segments(sample_times, sun_alts, dark_threshold_deg, step_seconds)
    else:
        below_horizon = sun_alts <= 0.0
        if int(np.count_nonzero(below_horizon)) >= 2:
            dark_threshold_deg = 0.0
            dark_mask = below_horizon
            dark_segments = _extract_threshold_segments(sample_times, sun_alts, 0.0, step_seconds)
        else:
            # Midnight-sun fallback: 6h window centered on lowest Sun altitude
            min_sun_idx = int(np.argmin(sun_alts))
            half_span = max(1, int(round((3.0 * 3600.0) / step_seconds)))
            span = min(n - 1, 2 * half_span)
            lo = max(0, min_sun_idx - half_span)
            hi = lo + span
            if hi >= n:
                hi = n - 1
                lo = max(0, hi - span)
            dark_mask[lo : hi + 1] = True
            dark_segments = ((sample_times[lo], sample_times[hi]),)

    if dark_segments:
        primary_dark = max(dark_segments, key=lambda seg: (seg[1] - seg[0]).total_seconds())
        dark_start_utc, dark_end_utc = primary_dark
        dark_hours = sum((seg[1] - seg[0]).total_seconds() for seg in dark_segments) / 3600.0
    else:
        dark_start_utc, dark_end_utc = None, None
        dark_hours = 0.0

    # Evaluate Moon illumination and phase name at mid-dark (or midnight fallback)
    dark_indices = np.flatnonzero(dark_mask)
    if dark_indices.size > 0:
        ref_idx = int(dark_indices[dark_indices.size // 2])
        moon_max_alt = float(np.max(moon_alts[dark_indices]))
    else:
        ref_idx = mid
        moon_max_alt = float(np.max(moon_alts))

    cos_elong = float(np.clip(np.dot(moon_geo_date[ref_idx], sun_date[ref_idx]), -1.0, 1.0))
    moon_illumination = max(0.0, min(1.0, 0.5 * (1.0 - cos_elong)))

    sx, sy, sz = (
        float(sun_date[ref_idx, 0]),
        float(sun_date[ref_idx, 1]),
        float(sun_date[ref_idx, 2]),
    )
    sun_ecl_lon = math.atan2(sy * ce + sz * se, sx)
    phase_lon_deg = math.degrees(float(lon_app[ref_idx]) - sun_ecl_lon) % 360.0
    moon_phase_name = _moon_phase_name_from_elongation_deg(phase_lon_deg)

    window = PlannerNightWindow(
        night_start_utc=night_start_utc,
        night_end_utc=night_end_utc,
        dark_start_utc=dark_start_utc,
        dark_end_utc=dark_end_utc,
        twilight_mode=twilight_mode,
        dark_hours=round(dark_hours, 4),
        moon_illumination=round(moon_illumination, 4),
        moon_phase_name=moon_phase_name,
        moon_max_altitude_deg=round(moon_max_alt, 2),
        sample_times_utc=sample_times,
        sun_altitudes_deg=tuple(round(float(val), 2) for val in sun_alts),
        moon_altitudes_deg=tuple(round(float(val), 2) for val in moon_alts),
        dark_mask=tuple(bool(flag) for flag in dark_mask),
    )

    return _NightEphemeris(
        window=window,
        pnm_mid=pnm_mid,
        zen=zen,
        zen_now=zen_now,
        moon_topo_date=moon_topo_date,
        sun_alts_arr=sun_alts,
        moon_alts_arr=moon_alts,
        dark_mask_arr=dark_mask,
        dark_threshold_deg=dark_threshold_deg,
        dark_segments=dark_segments,
        step_seconds=step_seconds,
        latitude_rad=phi,
        longitude_rad=lon_rad,
        ee_mid=ee_mid,
    )


def compute_planner_night_window(
    latitude_deg: float,
    longitude_deg: float,
    elevation_m: float,
    observation_time_utc: datetime,
    timezone_name: str = "UTC",
    sample_count: int = 97,
) -> PlannerNightWindow:
    """Compute local noon-to-noon night window, darkness mask, and Moon conditions."""
    return _compute_night_ephemeris(
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        elevation_m=elevation_m,
        observation_time_utc=observation_time_utc,
        timezone_name=timezone_name,
        sample_count=sample_count,
    ).window


# ---------------------------------------------------------------------------
# Candidate filtering & catalog deduplication
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _CandidateEntry:
    sky_object: SkyAtlasObject
    subtype_key: str
    group_key: str
    canonical_ids: tuple[str, ...]
    asset: DeepSkyImage | None
    has_photo: bool
    ux: float
    uy: float
    uz: float
    priority: tuple[int, int, int, int, int, float, int]


_CATALOG_PRIORITY: dict[str, int] = {
    "messier": 5,
    "local": 4,
    "bright": 4,
    "ngc": 3,
    "ic": 2,
    "barnard": 2,
    "sharpless": 2,
    "vdb": 2,
    "rcw": 1,
    "lbn": 1,
    "ldn": 1,
    "hash pn": 1,
}


_DIRECT_MESSIER_RE = re.compile(r"^(?:MESSIER|M)\s*0*\d+\b", re.IGNORECASE)


def _has_direct_messier_id(sky_object: SkyAtlasObject) -> bool:
    if sky_object.catalog.casefold() == "messier":
        return True
    for raw in (sky_object.name, *sky_object.aliases):
        text = str(raw or "").strip()
        if text and text[0].upper() == "M" and _DIRECT_MESSIER_RE.match(text) is not None:
            return True
    return False


def _dedup_priority(
    sky_object: SkyAtlasObject,
    canonical_ids: tuple[str, ...],
    has_photo: bool,
) -> tuple[int, int, int, int, int, float, int]:
    is_messier = int(_has_direct_messier_id(sky_object))
    has_name = int(_has_common_name(sky_object))
    cat_rank = _CATALOG_PRIORITY.get(sky_object.catalog.casefold(), 1)
    has_mag = int(sky_object.magnitude is not None)
    mag_bonus = -float(sky_object.magnitude) if sky_object.magnitude is not None else -99.0
    return (
        is_messier,
        has_name,
        cat_rank,
        int(has_photo),
        has_mag,
        mag_bonus,
        len(sky_object.aliases),
    )


def _filter_and_deduplicate_candidates(
    objects: Sequence[SkyAtlasObject],
    criteria: SkyAtlasPlannerCriteria,
    enabled_subtypes: frozenset[str],
    image_lookup: Callable[[SkyAtlasObject], DeepSkyImage | None],
) -> list[_CandidateEntry]:
    raw_entries: list[_CandidateEntry] = []
    include_stars = bool(criteria.include_stars)

    for obj in objects:
        # Fast path: skip field stars immediately unless include_stars is enabled
        if obj.object_type == "Star" and obj.catalog != "Solar System":
            if not include_stars:
                continue
            if not (obj.searchable or obj.label_visible or obj.designation_label):
                continue

        ra_deg = obj.ra_deg
        dec_deg = obj.dec_deg
        if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
            continue

        subtype_key = classify_sky_atlas_object(obj)
        subtype_meta = SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY.get(subtype_key)
        if subtype_meta is None:
            continue
        group_key = subtype_meta.group_key

        if group_key == "solar_system":
            continue
        if group_key == "stars":
            if not include_stars:
                continue
            if not (obj.searchable or obj.label_visible or obj.designation_label):
                continue
        if (
            subtype_key == "other_unclassified"
            and obj.magnitude is None
            and str(obj.object_type or "").strip() in _UNVERIFIED_GENERIC_TYPES
        ):
            continue
        if subtype_key not in enabled_subtypes:
            continue

        canonical_ids = _extract_canonical_ids(obj.name, obj.aliases)
        asset = image_lookup(obj)
        has_photo = asset is not None

        ra_rad = math.radians(float(ra_deg))
        dec_rad = math.radians(float(dec_deg))
        cos_dec = math.cos(dec_rad)
        ux = cos_dec * math.cos(ra_rad)
        uy = cos_dec * math.sin(ra_rad)
        uz = math.sin(dec_rad)

        raw_entries.append(
            _CandidateEntry(
                sky_object=obj,
                subtype_key=subtype_key,
                group_key=group_key,
                canonical_ids=canonical_ids,
                asset=asset,
                has_photo=has_photo,
                ux=ux,
                uy=uy,
                uz=uz,
                priority=_dedup_priority(obj, canonical_ids, has_photo),
            )
        )

    if not raw_entries:
        return []

    # Sort descending by priority so the best catalog representative claims each sky object first.
    raw_entries.sort(key=lambda item: item.priority, reverse=True)

    kept: list[_CandidateEntry] = []
    id_to_index: dict[str, int] = {}
    spatial_bins: dict[tuple[str, int], list[int]] = {}

    for entry in raw_entries:
        matched_idx: int | None = None
        for token in entry.canonical_ids:
            hit = id_to_index.get(token)
            if hit is not None:
                matched_idx = hit
                break

        dec_bin = int(math.floor(float(entry.sky_object.dec_deg) / _DEDUP_DEC_BIN_DEG))
        if matched_idx is None:
            ux, uy, uz = entry.ux, entry.uy, entry.uz
            gk = entry.group_key
            for neighbor_bin in (dec_bin - 1, dec_bin, dec_bin + 1):
                bucket = spatial_bins.get((gk, neighbor_bin))
                if not bucket:
                    continue
                for idx in bucket:
                    other = kept[idx]
                    dx = ux - other.ux
                    if abs(dx) > 0.0008:
                        continue
                    dy = uy - other.uy
                    if abs(dy) > 0.0008:
                        continue
                    dz = uz - other.uz
                    if dx * dx + dy * dy + dz * dz <= _DEDUP_MAX_CHORD_SQ:
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    break

        if matched_idx is not None:
            winner = kept[matched_idx]
            # Preserve photo availability and brighter magnitude from merged duplicate
            if entry.has_photo and not winner.has_photo:
                winner.has_photo = True
                winner.asset = entry.asset
            elif winner.asset is None and entry.asset is not None:
                winner.asset = entry.asset

            entry_mag = entry.sky_object.magnitude
            winner_mag = winner.sky_object.magnitude
            if entry_mag is not None and (winner_mag is None or entry_mag < winner_mag):
                winner.sky_object = replace(winner.sky_object, magnitude=entry_mag)

            for token in entry.canonical_ids:
                id_to_index.setdefault(token, matched_idx)
            continue

        new_idx = len(kept)
        kept.append(entry)
        for token in entry.canonical_ids:
            id_to_index[token] = new_idx
        spatial_bins.setdefault((entry.group_key, dec_bin), []).append(new_idx)

    if criteria.imaged_only:
        kept = [entry for entry in kept if entry.has_photo]

    return kept


# ---------------------------------------------------------------------------
# Observable window, peak/transit refinement, Moon interference, FOV & scoring
# ---------------------------------------------------------------------------

def _linear_le_interval(v0: float, v1: float, threshold: float) -> tuple[float, float] | None:
    """Return normalized [u_lo, u_hi] in [0, 1] where (1-u)*v0 + u*v1 <= threshold."""
    in0 = v0 <= threshold
    in1 = v1 <= threshold
    if in0 and in1:
        return (0.0, 1.0)
    if (not in0) and (not in1):
        return None
    denom = v1 - v0
    if abs(denom) < 1.0e-12:
        return (0.0, 1.0) if in0 else None
    cross = max(0.0, min(1.0, (threshold - v0) / denom))
    return (0.0, cross) if in0 else (cross, 1.0)


_SIN_ALT_FLOOR = math.sin(math.radians(10.0))
_SIN_ALT_SAT = math.sin(math.radians(75.0))


def _vectorized_observable_windows_and_peaks(
    ephem: _NightEphemeris,
    surv_sin_alts: np.ndarray,
    surv_alts: np.ndarray,
    min_altitude_deg: float,
) -> tuple[
    np.ndarray,              # peak_alt_arr (M,)
    np.ndarray,              # transit_offset_sec_arr (M,) relative to sample_times[0]
    np.ndarray,              # peak_sample_idx_arr (M,)
    np.ndarray,              # obs_hours_arr (M,)
    np.ndarray,              # moon_max_obs_arr (M,)
    np.ndarray,              # active_step_i (K,)
    np.ndarray,              # u_lo (M, K)
    np.ndarray,              # u_hi (M, K)
    np.ndarray,              # valid_steps (M, K) bool
]:
    """Fully vectorized dark-window observable duration, peak altitude, and transit time."""
    sample_times = ephem.window.sample_times_utc
    sun_alts = ephem.sun_alts_arr
    moon_alts = ephem.moon_alts_arr
    dark_mask = ephem.dark_mask_arr
    dark_thresh = ephem.dark_threshold_deg
    step_sec = ephem.step_seconds
    n = len(sample_times)
    m_count = surv_alts.shape[0]

    # 1. Identify sample steps overlapping darkness
    step_i_list: list[int] = []
    d_lo_list: list[float] = []
    d_hi_list: list[float] = []
    for i in range(n - 1):
        if dark_thresh is not None:
            iv = _linear_le_interval(float(sun_alts[i]), float(sun_alts[i + 1]), dark_thresh)
        else:
            iv = (0.0, 1.0) if (dark_mask[i] and dark_mask[i + 1]) else None
        if iv is not None and iv[1] > iv[0] + 1.0e-9:
            step_i_list.append(i)
            d_lo_list.append(iv[0])
            d_hi_list.append(iv[1])

    if step_i_list:
        active_step_i = np.array(step_i_list, dtype=np.intp)
        d_lo = np.array(d_lo_list, dtype=np.float64)[None, :]
        d_hi = np.array(d_hi_list, dtype=np.float64)[None, :]

        a0 = surv_alts[:, active_step_i]
        a1 = surv_alts[:, active_step_i + 1]
        in0 = a0 >= min_altitude_deg
        in1 = a1 >= min_altitude_deg
        denom = a1 - a0
        safe_denom = np.where(np.abs(denom) > 1.0e-12, denom, 1.0)
        cross = np.clip((min_altitude_deg - a0) / safe_denom, 0.0, 1.0)

        alt_lo = np.where(in0, 0.0, np.where(in1, cross, 1.0))
        alt_hi = np.where(in1, 1.0, np.where(in0, cross, 0.0))

        u_lo = np.maximum(d_lo, alt_lo)
        u_hi = np.minimum(d_hi, alt_hi)
        frac = np.maximum(0.0, u_hi - u_lo)
        valid_steps = frac > 1.0e-9
        obs_hours_arr = np.sum(frac, axis=1) * (step_sec / 3600.0)

        m0 = moon_alts[active_step_i][None, :]
        m1 = moon_alts[active_step_i + 1][None, :]
        m_step_max = np.maximum(m0 + (m1 - m0) * u_lo, m0 + (m1 - m0) * u_hi)
        moon_max_obs_arr = np.max(np.where(valid_steps, m_step_max, -90.0), axis=1)
    else:
        active_step_i = np.empty(0, dtype=np.intp)
        u_lo = np.empty((m_count, 0), dtype=np.float64)
        u_hi = np.empty((m_count, 0), dtype=np.float64)
        valid_steps = np.empty((m_count, 0), dtype=bool)
        obs_hours_arr = np.zeros(m_count, dtype=np.float64)
        moon_max_obs_arr = np.full(m_count, -90.0, dtype=np.float64)

    # 2. Vectorized dark peak altitude + quadratic refinement in sin(altitude)
    dark_indices = np.flatnonzero(dark_mask)
    dark_sin = surv_sin_alts[:, dark_indices]
    best_local = np.argmax(dark_sin, axis=1)
    peak_sample_idx_arr = dark_indices[best_local]
    best_sin = dark_sin[np.arange(m_count), best_local].copy()
    transit_offset_sec = peak_sample_idx_arr.astype(np.float64) * step_sec

    # Quadratic interior refinement at each candidate's highest dark sample
    interior = (peak_sample_idx_arr > 0) & (peak_sample_idx_arr < n - 1)
    if np.any(interior):
        rows = np.flatnonzero(interior)
        idx = peak_sample_idx_arr[rows]
        a = surv_sin_alts[rows, idx - 1]
        b = surv_sin_alts[rows, idx]
        c = surv_sin_alts[rows, idx + 1]
        denom_q = a - 2.0 * b + c
        concave = (b >= a) & (b >= c) & (denom_q < -1.0e-12)
        if np.any(concave):
            c_rows = rows[concave]
            c_idx = idx[concave]
            ca, cb, cc = a[concave], b[concave], c[concave]
            cd = denom_q[concave]
            delta = 0.5 * (ca - cc) / cd
            cand_offset = (c_idx.astype(np.float64) + delta) * step_sec
            cand_sin = np.clip(cb - 0.25 * (ca - cc) * delta, -1.0, 1.0)
            in_dark = np.zeros(c_rows.shape[0], dtype=bool)
            t0 = sample_times[0]
            for seg_start, seg_end in ephem.dark_segments:
                s0 = (seg_start - t0).total_seconds()
                s1 = (seg_end - t0).total_seconds()
                in_dark |= (cand_offset >= s0) & (cand_offset <= s1)
            accept = (np.abs(delta) < 1.0) & in_dark & (cand_sin > best_sin[c_rows])
            if np.any(accept):
                acc_rows = c_rows[accept]
                best_sin[acc_rows] = cand_sin[accept]
                transit_offset_sec[acc_rows] = cand_offset[accept]

    # Check exact dark-segment boundary endpoints (handles targets peaking right at dusk/dawn)
    t0 = sample_times[0]
    for seg_start, seg_end in ephem.dark_segments:
        for boundary in (seg_start, seg_end):
            b_sec = (boundary - t0).total_seconds()
            f_idx = b_sec / step_sec
            i0 = max(0, min(n - 2, int(math.floor(f_idx))))
            frac_b = max(0.0, min(1.0, f_idx - i0))
            b_sin = surv_sin_alts[:, i0] * (1.0 - frac_b) + surv_sin_alts[:, i0 + 1] * frac_b
            better = b_sin > best_sin
            if np.any(better):
                best_sin[better] = b_sin[better]
                transit_offset_sec[better] = b_sec
                peak_sample_idx_arr[better] = min(n - 1, max(0, int(round(f_idx))))

    peak_alt_arr = np.degrees(np.arcsin(np.clip(best_sin, -1.0, 1.0)))
    return (
        peak_alt_arr,
        transit_offset_sec,
        peak_sample_idx_arr,
        obs_hours_arr,
        moon_max_obs_arr,
        active_step_i,
        u_lo,
        u_hi,
        valid_steps,
    )


def _extract_longest_observable_run(
    sample_times: tuple[datetime, ...],
    step_seconds: float,
    active_step_i: np.ndarray,
    u_lo_row: np.ndarray,
    u_hi_row: np.ndarray,
    valid_row: np.ndarray,
) -> tuple[datetime | None, datetime | None]:
    """Extract the longest contiguous (window_start_utc, window_end_utc) for one target."""
    valid_pos = np.flatnonzero(valid_row)
    if valid_pos.size == 0:
        return None, None

    # Fast path (99.9% of targets): single contiguous observable run
    first_k = int(valid_pos[0])
    last_k = int(valid_pos[-1])
    if valid_pos.size == (last_k - first_k + 1):
        # Verify no interior step discontinuity (e.g. non-adjacent steps or gap inside a step)
        contiguous = True
        for pos in range(first_k, last_k):
            if (
                int(active_step_i[pos + 1]) != int(active_step_i[pos]) + 1
                or float(u_hi_row[pos]) < 1.0 - 1.0e-6
                or float(u_lo_row[pos + 1]) > 1.0e-6
            ):
                contiguous = False
                break
        if contiguous:
            t_start = sample_times[int(active_step_i[first_k])] + timedelta(
                seconds=step_seconds * float(u_lo_row[first_k])
            )
            t_end = sample_times[int(active_step_i[last_k])] + timedelta(
                seconds=step_seconds * float(u_hi_row[last_k])
            )
            return t_start, t_end

    # General multi-run fallback (e.g. polar winter circumpolar lower-culmination dip)
    runs: list[tuple[datetime, datetime]] = []
    cur_start: datetime | None = None
    cur_end: datetime | None = None
    for pos in valid_pos:
        k = int(pos)
        step_idx = int(active_step_i[k])
        t_lo = sample_times[step_idx] + timedelta(seconds=step_seconds * float(u_lo_row[k]))
        t_hi = sample_times[step_idx] + timedelta(seconds=step_seconds * float(u_hi_row[k]))
        if cur_start is None:
            cur_start, cur_end = t_lo, t_hi
        elif cur_end is not None and abs((t_lo - cur_end).total_seconds()) <= 1.0:
            cur_end = t_hi
        else:
            if cur_end is not None:
                runs.append((cur_start, cur_end))
            cur_start, cur_end = t_lo, t_hi
    if cur_start is not None and cur_end is not None:
        runs.append((cur_start, cur_end))
    if not runs:
        return None, None
    return max(runs, key=lambda pair: (pair[1] - pair[0]).total_seconds())


def _classify_moon_interference(
    moon_illumination: float,
    moon_max_alt_obs: float,
    moon_separation_deg: float,
) -> str:
    if moon_max_alt_obs <= -2.0 or moon_illumination < 0.10:
        return "Clear"
    if moon_separation_deg < 25.0 and moon_illumination >= 0.35:
        return "High"
    if moon_illumination >= 0.75 and moon_separation_deg < 55.0 and moon_max_alt_obs >= 10.0:
        return "High"
    if moon_illumination >= 0.85 and moon_separation_deg < 80.0 and moon_max_alt_obs >= 20.0:
        return "High"
    alt_factor = max(0.15, min(1.0, (moon_max_alt_obs + 2.0) / 32.0))
    glare = moon_illumination * alt_factor * (0.45 + 1.15 * math.exp(-moon_separation_deg / 45.0))
    if glare >= 0.65:
        return "High"
    if glare >= 0.35:
        return "Moderate"
    if glare >= 0.14:
        return "Low"
    return "Clear"


def _evaluate_fov_fit(
    angular_size_arcmin: float | None,
    fov_width_arcmin: float | None,
    fov_height_arcmin: float | None,
) -> tuple[float | None, str]:
    if (
        angular_size_arcmin is None
        or fov_width_arcmin is None
        or fov_height_arcmin is None
        or fov_width_arcmin <= 0.0
        or fov_height_arcmin <= 0.0
    ):
        return None, ""
    fov_long = max(float(fov_width_arcmin), float(fov_height_arcmin))
    ratio = float(angular_size_arcmin) / fov_long
    if 0.25 <= ratio <= 0.80:
        label = "Ideal fit"
    elif (0.10 <= ratio < 0.25) or (0.80 < ratio <= 1.05):
        label = "Good fit"
    elif ratio > 1.05:
        label = "Tight / Mosaic"
    else:
        label = "Wide field"
    return round(ratio, 4), label


def _score_target(
    *,
    entry: _CandidateEntry,
    peak_altitude_deg: float,
    observable_hours: float,
    dark_hours: float,
    moon_illumination: float,
    moon_max_alt_obs: float,
    moon_separation_deg: float,
    angular_size_arcmin: float | None,
    fov_fill_ratio: float | None,
    fov_fit_label: str,
    fov_configured: bool,
    bortle_class: int,
) -> float:
    bortle = max(1, min(9, int(bortle_class)))
    lp_factor = max(0.0, (bortle - 4) / 5.0)  # 0.0 for Bortle 1..4 -> 1.0 at Bortle 9

    # 1. Inverse-airmass altitude quality (0..1): reflects real atmospheric extinction
    sin_alt = math.sin(math.radians(max(5.0, min(90.0, peak_altitude_deg))))
    alt_norm = max(0.0, min(1.0, (sin_alt - _SIN_ALT_FLOOR) / (_SIN_ALT_SAT - _SIN_ALT_FLOOR))) ** 0.75

    # 2. Observable window duration quality (0..1): saturates smoothly around 4.5-5h
    dur_abs = min(1.0, observable_hours / 4.5) ** 0.75
    dur_rel = min(1.0, observable_hours / max(1.0, dark_hours))
    window_norm = 0.82 * dur_abs + 0.18 * dur_rel

    # 3. Magnitude & Bortle suitability (0..1)
    raw_mag = entry.sky_object.magnitude
    if raw_mag is not None:
        eff_mag = float(raw_mag)
    elif angular_size_arcmin is not None or entry.has_photo:
        eff_mag = 8.5
    else:
        eff_mag = 12.5

    mag_comfort = 12.0 - 0.55 * (bortle - 1)  # B1: 12.0, B3: 10.9, B8: 8.15, B9: 7.6
    mag_bright = 3.5
    if eff_mag <= mag_bright:
        mag_norm = 1.0
    elif eff_mag <= mag_comfort:
        t = (eff_mag - mag_bright) / max(0.5, mag_comfort - mag_bright)
        mag_norm = 1.0 - 0.42 * t
    else:
        over = eff_mag - mag_comfort
        falloff_span = max(2.2, 4.5 - 0.22 * (bortle - 1))
        mag_norm = max(0.04, 0.58 * math.exp(-1.55 * over / falloff_span))

    subtype = entry.subtype_key
    group = entry.group_key
    if group in ("clusters", "stars") and subtype != "cluster_nebula":
        lp_mod = 0.18 * lp_factor
    elif subtype == "nebula_planetary":
        lp_mod = 0.16 * lp_factor
    elif subtype in ("nebula_emission", "cluster_nebula"):
        lp_mod = 0.10 * lp_factor
    elif subtype == "nebula_snr":
        lp_mod = 0.04 * lp_factor
    elif group == "galaxies":
        lp_mod = -0.22 * lp_factor - (0.12 * lp_factor if eff_mag > 9.5 else 0.0)
    elif subtype in ("nebula_dark", "nebula_reflection"):
        lp_mod = -0.28 * lp_factor
    else:
        lp_mod = -0.06 * lp_factor
    bortle_mag_norm = max(0.0, min(1.0, mag_norm + lp_mod))

    # 4. Moon separation & glare quality (0..1)
    if moon_max_alt_obs <= -2.0 or moon_illumination < 0.08:
        moon_norm = 1.0
    else:
        alt_factor = max(0.15, min(1.0, (moon_max_alt_obs + 2.0) / 32.0))
        moon_impact = moon_illumination * alt_factor
        sep_norm = max(0.0, min(1.0, (moon_separation_deg - 10.0) / 90.0))
        if group == "galaxies" or subtype in ("nebula_dark", "nebula_reflection"):
            sens = 1.15
        elif group == "clusters" or subtype == "nebula_planetary":
            sens = 0.75
        else:
            sens = 0.85
        penalty = min(1.0, moon_impact * sens * (1.0 - 0.85 * sep_norm))
        moon_norm = max(0.0, 1.0 - penalty)

    # 5. Subtle showpiece / curated tie-breaker (0..1)
    is_messier = entry.priority[0] == 1
    has_name = entry.priority[1] == 1
    showpiece_pts = 0.0
    if is_messier:
        showpiece_pts += 0.45
    if has_name:
        showpiece_pts += 0.25
    if entry.has_photo:
        showpiece_pts += 0.25
    if angular_size_arcmin is not None:
        showpiece_pts += 0.05
    showpiece_norm = min(1.0, showpiece_pts)

    if fov_configured:
        if fov_fill_ratio is None:
            fov_norm = 0.35
        elif fov_fit_label == "Ideal fit":
            log_err = abs(math.log(max(fov_fill_ratio, 1.0e-4) / 0.50))
            fov_norm = max(0.82, 1.0 - 0.25 * log_err)
        elif fov_fit_label == "Good fit":
            log_err = abs(math.log(max(fov_fill_ratio, 1.0e-4) / 0.50))
            fov_norm = max(0.52, 0.80 - 0.18 * log_err)
        elif fov_fit_label == "Tight / Mosaic":
            fov_norm = max(0.20, 0.45 / max(1.0, fov_fill_ratio))
        else:  # Wide field
            fov_norm = max(0.10, min(0.35, 3.0 * fov_fill_ratio))

        raw_score = (
            26.0 * alt_norm
            + 18.0 * window_norm
            + 22.0 * bortle_mag_norm
            + 13.0 * moon_norm
            + 13.0 * fov_norm
            + 8.0 * showpiece_norm
        )
    else:
        raw_score = (
            28.0 * alt_norm
            + 20.0 * window_norm
            + 27.0 * bortle_mag_norm
            + 16.0 * moon_norm
            + 9.0 * showpiece_norm
        )

    return round(max(0.0, min(100.0, raw_score)), 2)


def _compute_sparkline_zeniths(ephem: _NightEphemeris, count: int = _SPARKLINE_POINT_COUNT) -> np.ndarray:
    """Compute observer zenith unit vectors in true-of-date frame for the compact sparkline."""
    win = ephem.window
    if win.dark_start_utc is not None and win.dark_end_utc is not None:
        curve_start = max(win.night_start_utc, win.dark_start_utc - timedelta(hours=1))
        curve_end = min(win.night_end_utc, win.dark_end_utc + timedelta(hours=1))
    else:
        curve_start = win.night_start_utc
        curve_end = win.night_end_utc
    if (curve_end - curve_start).total_seconds() < 60.0:
        curve_start, curve_end = win.night_start_utc, win.night_end_utc

    span_sec = max(60.0, (curve_end - curve_start).total_seconds())
    times = tuple(
        curve_start + timedelta(seconds=span_sec * idx / float(count - 1))
        for idx in range(count)
    )
    u1, u2, tt1, tt2 = _utc_datetimes_to_jd_tt(times)
    gast = erfa.gmst06(u1, u2, tt1, tt2) + ephem.ee_mid
    lst = gast + ephem.longitude_rad
    cos_phi, sin_phi = math.cos(ephem.latitude_rad), math.sin(ephem.latitude_rad)
    return np.stack(
        (cos_phi * np.cos(lst), cos_phi * np.sin(lst), np.full(count, sin_phi, dtype=np.float64)),
        axis=1,
    )


def _sort_key_for_mode(sort_mode: str) -> Callable[[PlannedTarget], tuple]:
    mode = sort_mode if sort_mode in _VALID_SORT_MODES else "best"
    if mode == "peak_alt":
        return lambda t: (-t.peak_altitude_deg, -t.score, t.sky_object.name.casefold())
    if mode == "transit":
        return lambda t: (
            t.transit_time_utc is None,
            t.transit_time_utc.timestamp() if t.transit_time_utc is not None else float("inf"),
            -t.score,
            t.sky_object.name.casefold(),
        )
    if mode == "longest_window":
        return lambda t: (-t.observable_hours, -t.score, t.sky_object.name.casefold())
    if mode == "brightest":
        return lambda t: (
            t.sky_object.magnitude is None,
            float(t.sky_object.magnitude) if t.sky_object.magnitude is not None else float("inf"),
            -t.score,
            t.sky_object.name.casefold(),
        )
    if mode == "fov_fit":
        def _fov_key(t: PlannedTarget) -> tuple:
            tier = _FOV_FIT_TIER.get(t.fov_fit_label, 4)
            dist = (
                abs(math.log(max(t.fov_fill_ratio, 1.0e-4) / 0.50))
                if t.fov_fill_ratio is not None
                else float("inf")
            )
            return (tier, dist, -t.score, t.sky_object.name.casefold())

        return _fov_key
    return lambda t: (-t.score, -t.peak_altitude_deg, t.sky_object.name.casefold())


# ---------------------------------------------------------------------------
# Main planner entrypoint
# ---------------------------------------------------------------------------

def plan_tonight_targets(
    objects: Sequence[SkyAtlasObject],
    *,
    latitude_deg: float,
    longitude_deg: float,
    elevation_m: float = 0.0,
    observation_time_utc: datetime,
    timezone_name: str = "UTC",
    criteria: SkyAtlasPlannerCriteria | None = None,
    imaged_lookup: Callable[[SkyAtlasObject], DeepSkyImage | None] | None = None,
) -> tuple[PlannerNightWindow, tuple[PlannedTarget, ...]]:
    """Plan and rank the best deep-sky targets for the active observing night."""
    crit = criteria if criteria is not None else SkyAtlasPlannerCriteria()
    ephem = _compute_night_ephemeris(
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        elevation_m=elevation_m,
        observation_time_utc=observation_time_utc,
        timezone_name=timezone_name,
    )
    window = ephem.window

    if crit.limit <= 0 or not objects:
        return window, ()

    if crit.enabled_subtypes is None:
        enabled_subtypes = (
            DEFAULT_PLANNER_DSO_SUBTYPES | _STAR_SUBTYPES
            if crit.include_stars
            else DEFAULT_PLANNER_DSO_SUBTYPES
        )
    else:
        enabled_subtypes = frozenset(crit.enabled_subtypes)
    if not enabled_subtypes:
        return window, ()

    lookup_fn = imaged_lookup if imaged_lookup is not None else deep_sky_image_for_object
    candidates = _filter_and_deduplicate_candidates(objects, crit, enabled_subtypes, lookup_fn)
    if not candidates:
        return window, ()

    # Fast vectorized altitude evaluation across all candidates in one BLAS pass
    obj_gcrs = np.array([(c.ux, c.uy, c.uz) for c in candidates], dtype=np.float64)
    obj_date = obj_gcrs @ ephem.pnm_mid.T  # (M, 3)
    sin_alts_all = np.clip(obj_date @ ephem.zen.T, -1.0, 1.0)  # (M, S)

    dark_indices = np.flatnonzero(ephem.dark_mask_arr)
    if dark_indices.size == 0:
        return window, ()

    min_alt = float(crit.min_altitude_deg)
    min_window_hours = max(0.0, float(crit.min_dark_window_hours))
    # Coarse altitude pre-filter with 1.5° safety margin for sub-sample culmination peaks
    coarse_sin_floor = math.sin(math.radians(max(-90.0, min_alt - 1.5)))
    peak_dark_sin = np.max(sin_alts_all[:, dark_indices], axis=1)
    surviving_indices = np.flatnonzero(peak_dark_sin >= coarse_sin_floor)
    if surviving_indices.size == 0:
        return window, ()

    surv_obj_date = obj_date[surviving_indices]
    surv_sin_alts = sin_alts_all[surviving_indices]
    surv_alts = np.degrees(np.arcsin(surv_sin_alts))
    surv_current_alts = np.degrees(np.arcsin(np.clip(surv_obj_date @ ephem.zen_now, -1.0, 1.0)))

    fov_configured = (
        crit.fov_width_arcmin is not None
        and crit.fov_height_arcmin is not None
        and crit.fov_width_arcmin > 0.0
        and crit.fov_height_arcmin > 0.0
    )
    enforce_moon_sep = (
        crit.min_moon_separation_deg > 0.0
        and window.moon_max_altitude_deg > -2.0
        and window.moon_illumination >= 0.15
    )

    (
        peak_alt_arr,
        transit_offset_arr,
        peak_sample_idx_arr,
        obs_hours_arr,
        moon_max_obs_arr,
        active_step_i,
        u_lo_mat,
        u_hi_mat,
        valid_steps_mat,
    ) = _vectorized_observable_windows_and_peaks(ephem, surv_sin_alts, surv_alts, min_alt)

    # Vectorized topocentric Moon separation at each target's dark peak moment
    moon_vecs = ephem.moon_topo_date[peak_sample_idx_arr]
    cos_moon_arr = np.clip(np.einsum("mi,mi->m", surv_obj_date, moon_vecs), -1.0, 1.0)
    moon_sep_arr = np.degrees(np.arccos(cos_moon_arr))

    keep_mask = (peak_alt_arr >= min_alt) & (obs_hours_arr + 1.0e-6 >= min_window_hours)
    if enforce_moon_sep:
        keep_mask &= moon_sep_arr >= float(crit.min_moon_separation_deg)

    passing_local = np.flatnonzero(keep_mask)
    if passing_local.size == 0:
        return window, ()

    t_origin = window.sample_times_utc[0]
    preliminary: list[tuple[int, PlannedTarget]] = []

    for local_pos_val in passing_local:
        local_pos = int(local_pos_val)
        entry = candidates[int(surviving_indices[local_pos])]
        peak_alt = float(peak_alt_arr[local_pos])
        obs_hours = float(obs_hours_arr[local_pos])
        moon_max_alt_obs = float(moon_max_obs_arr[local_pos])
        moon_sep_deg = float(moon_sep_arr[local_pos])

        angular_size = estimate_target_angular_size_arcmin(entry.sky_object, entry.asset)
        fov_fill_ratio, fov_fit_label = _evaluate_fov_fit(
            angular_size, crit.fov_width_arcmin, crit.fov_height_arcmin
        )
        if crit.fov_fit_only and fov_configured and fov_fit_label not in ("Ideal fit", "Good fit"):
            continue

        transit_utc = t_origin + timedelta(seconds=float(transit_offset_arr[local_pos]))
        win_start, win_end = _extract_longest_observable_run(
            window.sample_times_utc,
            ephem.step_seconds,
            active_step_i,
            u_lo_mat[local_pos],
            u_hi_mat[local_pos],
            valid_steps_mat[local_pos],
        )
        if win_start is None and obs_hours <= 0.0 and min_window_hours == 0.0:
            win_start = win_end = transit_utc

        moon_interference = _classify_moon_interference(
            window.moon_illumination, moon_max_alt_obs, moon_sep_deg
        )

        score = _score_target(
            entry=entry,
            peak_altitude_deg=peak_alt,
            observable_hours=obs_hours,
            dark_hours=window.dark_hours,
            moon_illumination=window.moon_illumination,
            moon_max_alt_obs=moon_max_alt_obs,
            moon_separation_deg=moon_sep_deg,
            angular_size_arcmin=angular_size,
            fov_fill_ratio=fov_fill_ratio,
            fov_fit_label=fov_fit_label,
            fov_configured=fov_configured,
            bortle_class=crit.bortle_class,
        )

        subtype_label = _STANDALONE_SUBTYPE_LABELS.get(
            entry.subtype_key,
            SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY[entry.subtype_key].label,
        )

        preliminary.append(
            (
                local_pos,
                PlannedTarget(
                    sky_object=entry.sky_object,
                    subtype_key=entry.subtype_key,
                    group_key=entry.group_key,
                    subtype_label=subtype_label,
                    has_photo=entry.has_photo,
                    score=score,
                    peak_altitude_deg=round(peak_alt, 2),
                    transit_time_utc=transit_utc,
                    window_start_utc=win_start,
                    window_end_utc=win_end,
                    observable_hours=round(obs_hours, 3),
                    current_altitude_deg=round(float(surv_current_alts[local_pos]), 2),
                    moon_separation_deg=round(moon_sep_deg, 1),
                    moon_interference=moon_interference,
                    angular_size_arcmin=angular_size,
                    fov_fill_ratio=fov_fill_ratio,
                    fov_fit_label=fov_fit_label,
                    dark_altitude_curve=(),
                ),
            )
        )

    if not preliminary:
        return window, ()

    key_fn = _sort_key_for_mode(crit.sort_mode)
    preliminary.sort(key=lambda pair: key_fn(pair[1]))
    top_pairs = preliminary[: int(crit.limit)]

    # Vectorized exact 32-point sparkline curves for only the top returned targets
    zen_curve = _compute_sparkline_zeniths(ephem, count=_SPARKLINE_POINT_COUNT)
    top_obj_date = np.stack([surv_obj_date[local_pos] for local_pos, _ in top_pairs], axis=0)
    curve_alts = np.degrees(np.arcsin(np.clip(top_obj_date @ zen_curve.T, -1.0, 1.0)))

    results = tuple(
        replace(
            target,
            dark_altitude_curve=tuple(round(float(val), 2) for val in curve_alts[idx]),
        )
        for idx, (_local_pos, target) in enumerate(top_pairs)
    )
    return window, results
