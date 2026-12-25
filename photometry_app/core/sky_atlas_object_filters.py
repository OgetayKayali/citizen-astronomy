"""Hierarchical object-type filter taxonomy and fast classification for Sky Atlas.

Models Sky Atlas labels and markers into complete, non-overlapping groups and
subtypes inspired by Sky Explorer, leaving no catalog object unclassified:

- Galaxies (Spiral, Elliptical, Lenticular, Irregular, Other / Unclassified)
- Nebulae (Emission, Reflection, Dark, Planetary, Supernova Remnant, Diffuse / Other)
- Star Clusters (Open Cluster, Globular Cluster, Cluster + Nebula, Asterism & Star Cloud)
- Stars (Named & Catalog Stars, Double & Multiple Stars)
- Solar System (Sun, Earth's Moon, Planets, Planetary moons, Small bodies)
- Other / Unclassified
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import gzip
from importlib import resources
import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photometry_app.core.sky_atlas import SkyAtlasObject


@dataclass(frozen=True, slots=True)
class SkyAtlasObjectSubtype:
    key: str
    group_key: str
    label: str
    description: str
    icon_key: str
    color: str
    bit_index: int

    @property
    def bit_mask(self) -> int:
        return 1 << self.bit_index


@dataclass(frozen=True, slots=True)
class SkyAtlasObjectGroup:
    key: str
    label: str
    description: str
    icon_key: str
    color: str
    subtypes: tuple[SkyAtlasObjectSubtype, ...]

    @property
    def subtype_keys(self) -> tuple[str, ...]:
        return tuple(sub.key for sub in self.subtypes)

    @property
    def bit_mask(self) -> int:
        mask = 0
        for sub in self.subtypes:
            mask |= sub.bit_mask
        return mask

    @property
    def has_expandable_subtypes(self) -> bool:
        return len(self.subtypes) > 1


def _build_taxonomy() -> tuple[SkyAtlasObjectGroup, ...]:
    bit = 0

    def subtype(
        key: str,
        group_key: str,
        label: str,
        description: str,
        icon_key: str,
        color: str,
    ) -> SkyAtlasObjectSubtype:
        nonlocal bit
        item = SkyAtlasObjectSubtype(
            key=key,
            group_key=group_key,
            label=label,
            description=description,
            icon_key=icon_key,
            color=color,
            bit_index=bit,
        )
        bit += 1
        return item

    return (
        SkyAtlasObjectGroup(
            key="galaxies",
            label="Galaxies",
            description="External galaxies grouped by Hubble morphological type.",
            icon_key="galaxies",
            color="#d7bcff",
            subtypes=(
                subtype(
                    "galaxy_spiral",
                    "galaxies",
                    "Spiral",
                    "Spiral and barred spiral galaxies (Sa–Sm, SA, SAB, SB).",
                    "galaxy_spiral",
                    "#d7bcff",
                ),
                subtype(
                    "galaxy_elliptical",
                    "galaxies",
                    "Elliptical",
                    "Elliptical and compact elliptical galaxies (E0–E7, cE).",
                    "galaxy_elliptical",
                    "#c9a8fa",
                ),
                subtype(
                    "galaxy_lenticular",
                    "galaxies",
                    "Lenticular",
                    "Disk galaxies without spiral arms (S0, SB0).",
                    "galaxy_lenticular",
                    "#dfc7ff",
                ),
                subtype(
                    "galaxy_irregular",
                    "galaxies",
                    "Irregular",
                    "Irregular and starburst galaxies (Irr, Im, I0).",
                    "galaxy_irregular",
                    "#e4b8f0",
                ),
                subtype(
                    "galaxy_other",
                    "galaxies",
                    "Other / Unclassified",
                    "Galaxies without a cataloged morphological class.",
                    "galaxy_other",
                    "#bca8dd",
                ),
            ),
        ),
        SkyAtlasObjectGroup(
            key="nebulae",
            label="Nebulae",
            description="Emission, reflection, dark, planetary, and remnant nebulae.",
            icon_key="nebulae",
            color="#8de4d2",
            subtypes=(
                subtype(
                    "nebula_emission",
                    "nebulae",
                    "Emission",
                    "Ionized HII regions and emission nebulae (Sharpless, RCW, Orion, Lagoon).",
                    "nebula_emission",
                    "#ff9bb5",
                ),
                subtype(
                    "nebula_reflection",
                    "nebulae",
                    "Reflection",
                    "Dust clouds scattering nearby starlight (VdB, M78, Iris, Merope).",
                    "nebula_reflection",
                    "#8cc8ff",
                ),
                subtype(
                    "nebula_dark",
                    "nebulae",
                    "Dark",
                    "Light-blocking dust clouds and dark lanes (Barnard, LDN, Horsehead).",
                    "nebula_dark",
                    "#9aa7bc",
                ),
                subtype(
                    "nebula_planetary",
                    "nebulae",
                    "Planetary",
                    "Glowing shells shed by evolved stars (HASH PN, M27, M57).",
                    "nebula_planetary",
                    "#72f0d4",
                ),
                subtype(
                    "nebula_snr",
                    "nebulae",
                    "Supernova Remnant",
                    "Expanding shockwave shells left by supernovae (Crab, Veil).",
                    "nebula_snr",
                    "#ffb878",
                ),
                subtype(
                    "nebula_other",
                    "nebulae",
                    "Diffuse / Other",
                    "Lynds Bright Nebulae (LBN) and unclassified diffuse nebulae.",
                    "nebula_other",
                    "#8de4d2",
                ),
            ),
        ),
        SkyAtlasObjectGroup(
            key="clusters",
            label="Star Clusters",
            description="Open clusters, globular clusters, nebulous clusters, and asterisms.",
            icon_key="clusters",
            color="#f6d28f",
            subtypes=(
                subtype(
                    "cluster_open",
                    "clusters",
                    "Open Cluster",
                    "Loose groups of young stars (Pleiades, Hyades, Beehive).",
                    "cluster_open",
                    "#f6d28f",
                ),
                subtype(
                    "cluster_globular",
                    "clusters",
                    "Globular Cluster",
                    "Dense spherical halo star clusters (M13, Omega Centauri).",
                    "cluster_globular",
                    "#f3be6b",
                ),
                subtype(
                    "cluster_nebula",
                    "clusters",
                    "Cluster + Nebula",
                    "Star clusters embedded in nebulosity (NGC C+N).",
                    "cluster_nebula",
                    "#d7d996",
                ),
                subtype(
                    "cluster_asterism",
                    "clusters",
                    "Asterism & Star Cloud",
                    "Named star patterns, associations, and star clouds (M24, M73).",
                    "cluster_asterism",
                    "#e8d5a8",
                ),
            ),
        ),
        SkyAtlasObjectGroup(
            key="stars",
            label="Stars",
            description="Star labels and cataloged double/multiple star markers (sky starfield stays visible).",
            icon_key="stars",
            color="#b7d9ff",
            subtypes=(
                subtype(
                    "star_single",
                    "stars",
                    "Named & Catalog Stars",
                    "Labels for bright and cataloged stars, plus NGC single-star entries.",
                    "star_single",
                    "#b7d9ff",
                ),
                subtype(
                    "star_multiple",
                    "stars",
                    "Double & Multiple Stars",
                    "Double, binary, and triple/multiple star systems (M40, NGC D*/***).",
                    "star_multiple",
                    "#9bc5f8",
                ),
            ),
        ),
        SkyAtlasObjectGroup(
            key="solar_system",
            label="Solar System",
            description="The Sun, Earth's Moon, planets, their moons, and smaller bodies.",
            icon_key="solar_system",
            color="#f5c8a8",
            subtypes=(
                subtype(
                    "solar_sun",
                    "solar_system",
                    "Sun",
                    "Solar label and marker.",
                    "solar_sun",
                    "#ffd97d",
                ),
                subtype(
                    "solar_moon",
                    "solar_system",
                    "Earth's Moon",
                    "Label and marker for Earth's Moon.",
                    "solar_moon",
                    "#e6e1c8",
                ),
                subtype(
                    "solar_planet",
                    "solar_system",
                    "Planets",
                    "Mercury, Venus, Mars, Jupiter, Saturn, Uranus, and Neptune.",
                    "solar_planet",
                    "#f5c8a8",
                ),
                subtype(
                    "solar_satellite",
                    "solar_system",
                    "Planetary moons",
                    "Moons of Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto.",
                    "solar_satellite",
                    "#adcdf3",
                ),
                subtype(
                    "solar_comet",
                    "solar_system",
                    "Comets",
                    "Included and saved comets with estimated tail directions.",
                    "solar_comet",
                    "#a0ebd8",
                ),
                subtype(
                    "solar_other",
                    "solar_system",
                    "Dwarf planets & small bodies",
                    "Pluto, Ceres, Eris, Haumea, Makemake, Vesta, Pallas, Juno, and Hygiea.",
                    "solar_other",
                    "#b5d9c1",
                ),
            ),
        ),
        SkyAtlasObjectGroup(
            key="other",
            label="Other / Unclassified",
            description="Unclassified deep-sky entries, extragalactic knots, and unverified catalog listings.",
            icon_key="other",
            color="#b5cadc",
            subtypes=(
                subtype(
                    "other_unclassified",
                    "other",
                    "Other / Unclassified",
                    "Remaining catalog objects not matched to a specific sky class.",
                    "other_unclassified",
                    "#b5cadc",
                ),
            ),
        ),
    )


SKY_ATLAS_OBJECT_GROUPS: tuple[SkyAtlasObjectGroup, ...] = _build_taxonomy()
SKY_ATLAS_OBJECT_GROUP_BY_KEY: dict[str, SkyAtlasObjectGroup] = {
    group.key: group for group in SKY_ATLAS_OBJECT_GROUPS
}
SKY_ATLAS_OBJECT_SUBTYPES: tuple[SkyAtlasObjectSubtype, ...] = tuple(
    sub for group in SKY_ATLAS_OBJECT_GROUPS for sub in group.subtypes
)
SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY: dict[str, SkyAtlasObjectSubtype] = {
    sub.key: sub for sub in SKY_ATLAS_OBJECT_SUBTYPES
}
ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS: frozenset[str] = frozenset(SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY)
SUBTYPE_BIT_BY_KEY: dict[str, int] = {sub.key: sub.bit_mask for sub in SKY_ATLAS_OBJECT_SUBTYPES}
ALL_SKY_ATLAS_OBJECT_SUBTYPES_MASK: int = (1 << len(SKY_ATLAS_OBJECT_SUBTYPES)) - 1

_CANONICAL_ID_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:MESSIER|M)\s*0*(\d+)\b", re.IGNORECASE), "M{0}"),
    (re.compile(r"^NGC\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "NGC {0}"),
    (re.compile(r"^IC\s*0*(\d+[A-Za-z]?)\b", re.IGNORECASE), "IC {0}"),
)

_GALAXY_SUBTYPE_KEY_MAP: dict[str, str] = {
    "spiral": "galaxy_spiral",
    "elliptical": "galaxy_elliptical",
    "lenticular": "galaxy_lenticular",
    "irregular": "galaxy_irregular",
    "other": "galaxy_other",
}
_NEBULA_SUBTYPE_KEY_MAP: dict[str, str] = {
    "emission": "nebula_emission",
    "reflection": "nebula_reflection",
    "dark": "nebula_dark",
    "planetary": "nebula_planetary",
    "snr": "nebula_snr",
    "other": "nebula_other",
}
_CLUSTER_SUBTYPE_KEY_MAP: dict[str, str] = {
    "open": "cluster_open",
    "globular": "cluster_globular",
    "nebula": "cluster_nebula",
    "asterism": "cluster_asterism",
}
_STAR_SUBTYPE_KEY_MAP: dict[str, str] = {
    "single": "star_single",
    "multiple": "star_multiple",
}
_SUBTYPE_DISPLAY_TYPE_LABEL: dict[str, str] = {
    "galaxy_spiral": "Galaxy",
    "galaxy_elliptical": "Galaxy",
    "galaxy_lenticular": "Galaxy",
    "galaxy_irregular": "Galaxy",
    "galaxy_other": "Galaxy",
    "nebula_emission": "Emission Nebula",
    "nebula_reflection": "Reflection Nebula",
    "nebula_dark": "Dark Nebula",
    "nebula_planetary": "Planetary Nebula",
    "nebula_snr": "Supernova Remnant",
    "nebula_other": "Nebula",
    "cluster_open": "Open Cluster",
    "cluster_globular": "Globular Cluster",
    "cluster_nebula": "Cluster with Nebulosity",
    "cluster_asterism": "Asterism",
    "star_single": "Single Star",
    "star_multiple": "Double Star",
}
_NGC_RAW_CODE_LABELS: dict[str, str] = {
    "OC": "Open Cluster",
    "GC": "Globular Cluster",
    "GB": "Globular Cluster",
    "PL": "Planetary Nebula",
    "GX": "Galaxy",
    "NB": "Nebula",
    "C+N": "Cluster with Nebulosity",
    "CL+N": "Cluster with Nebulosity",
    "AST": "Asterism",
    "*": "Single Star",
    "*?": "Single Star",
    "D*": "Double Star",
    "D*?": "Double Star",
    "***": "Multiple Star",
}
_GENERIC_OBJECT_TYPE_KEYS: frozenset[str] = frozenset(
    {"", "-", "?", "kt", "deep sky object", "object"}
)
_GALAXY_REFINED_TYPE_LABELS: dict[str, str] = {
    "galaxy_spiral": "Spiral Galaxy",
    "galaxy_elliptical": "Elliptical Galaxy",
    "galaxy_lenticular": "Lenticular Galaxy",
    "galaxy_irregular": "Irregular Galaxy",
}
_RESOLVED_SUBTYPE_TYPE_LABELS: dict[str, str] = {
    **_GALAXY_REFINED_TYPE_LABELS,
    "galaxy_other": "Galaxy",
    "nebula_emission": "Emission Nebula",
    "nebula_reflection": "Reflection Nebula",
    "nebula_dark": "Dark Nebula",
    "nebula_planetary": "Planetary Nebula",
    "nebula_snr": "Supernova Remnant",
    "nebula_other": "Nebula",
    "cluster_open": "Open Cluster",
    "cluster_globular": "Globular Cluster",
    "cluster_nebula": "Cluster + Nebula",
    "cluster_asterism": "Asterism",
    "star_single": "Star",
    "star_multiple": "Double Star",
    "solar_sun": "Sun",
    "solar_moon": "Moon",
    "solar_planet": "Planet",
    "solar_satellite": "Planetary Moon",
    "solar_other": "Solar System",
    "solar_comet": "Comet",
    "other_unclassified": "Deep Sky Object",
}


@lru_cache(maxsize=1)
def _load_packaged_object_subtype_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """Load offline canonical-ID -> subtype lookups for galaxies, nebulae, clusters, and stars."""
    try:
        resource = resources.files("photometry_app").joinpath("data/sky_atlas_object_subtypes.json.gz")
        with resource.open("rb") as raw_stream, gzip.open(raw_stream, "rt", encoding="utf-8") as text_stream:
            payload = json.load(text_stream)
    except (OSError, EOFError, FileNotFoundError, json.JSONDecodeError):
        return {}, {}, {}, {}

    def _unpack(section: str, key_map: dict[str, str]) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for sub_name, identifiers in (payload.get(section) or {}).items():
            subtype_key = key_map.get(str(sub_name).strip().casefold())
            if subtype_key is None:
                continue
            for identifier in identifiers or ():
                lookup[str(identifier).strip().upper()] = subtype_key
        return lookup

    return (
        _unpack("galaxy", _GALAXY_SUBTYPE_KEY_MAP),
        _unpack("nebula", _NEBULA_SUBTYPE_KEY_MAP),
        _unpack("cluster", _CLUSTER_SUBTYPE_KEY_MAP),
        _unpack("star", _STAR_SUBTYPE_KEY_MAP),
    )


def _lookup_resolved_generic_subtype(name: str, aliases: tuple[str, ...]) -> str | None:
    galaxy_table, nebula_table, cluster_table, star_table = _load_packaged_object_subtype_tables()
    keys = _extract_canonical_catalog_keys(name, aliases)
    if not keys:
        return None
    for table in (galaxy_table, nebula_table, cluster_table, star_table):
        if not table:
            continue
        for key in keys:
            hit = table.get(key)
            if hit is not None:
                return hit
    return None


def resolve_sky_atlas_object_type(
    name: str,
    raw_object_type: str,
    aliases: tuple[str, ...] = (),
) -> str:
    """Resolve cryptic NGC 2000.0 codes and generic/unverified types using SIMBAD + NED lookups."""
    cleaned = str(raw_object_type or "").strip()
    mapped_code = _NGC_RAW_CODE_LABELS.get(cleaned.upper())
    if mapped_code is not None:
        return mapped_code
    if cleaned.casefold() in _GENERIC_OBJECT_TYPE_KEYS:
        resolved_subtype = _lookup_resolved_generic_subtype(name, aliases)
        if resolved_subtype is not None:
            return _SUBTYPE_DISPLAY_TYPE_LABEL.get(resolved_subtype, cleaned or "Deep Sky Object")
        return "Deep Sky Object" if cleaned in {"", "-", "?"} else cleaned
    return cleaned


def _extract_canonical_catalog_keys(name: str, aliases: tuple[str, ...]) -> tuple[str, ...]:
    keys: list[str] = []
    seen: set[str] = set()
    for raw in (name, *aliases):
        text = str(raw or "").strip()
        if not text:
            continue
        first = text[0].upper()
        if first not in ("M", "N", "I"):
            continue
        for pattern, template in _CANONICAL_ID_PATTERNS:
            match = pattern.match(text)
            if match is None:
                continue
            token = template.format(match.group(1).upper())
            if token not in seen:
                seen.add(token)
                keys.append(token)
            break
    return tuple(keys)


def _lookup_subtype(table: dict[str, str], name: str, aliases: tuple[str, ...]) -> str | None:
    if not table:
        return None
    for key in _extract_canonical_catalog_keys(name, aliases):
        hit = table.get(key)
        if hit is not None:
            return hit
    return None


def classify_sky_atlas_object(sky_object: SkyAtlasObject) -> str:
    """Return the exact Sky Atlas filter subtype key for ``sky_object``.

    Every possible SkyAtlasObject deterministically maps to one of the keys in
    ``ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS`` so no object is ever orphaned.
    """
    if sky_object.object_type == "Star" and sky_object.catalog != "Solar System":
        return "star_single"
    return _classify_fields(
        sky_object.name,
        sky_object.object_type,
        sky_object.catalog,
        sky_object.aliases,
    )


@lru_cache(maxsize=16384)
def _classify_fields(
    name: str,
    object_type: str,
    catalog: str,
    aliases: tuple[str, ...],
) -> str:
    kind_cf = str(object_type or "").strip().casefold()
    catalog_cf = str(catalog or "").strip().casefold()
    name_cf = str(name or "").strip().casefold()

    # 1. Solar System first (note: Sun carries object_type="Star" + catalog="Solar System")
    if catalog_cf == "solar system" or kind_cf in {
        "natural satellite",
        "planetary moon",
        "moon",
        "sun",
        "planet",
        "dwarf planet",
        "asteroid",
        "comet",
        "asteroid/comet",
    }:
        aliases_cf = {alias.strip().casefold() for alias in aliases}
        if name_cf == "sun" or kind_cf == "sun" or "sol" in aliases_cf:
            return "solar_sun"
        if name_cf in {"moon", "luna", "earth's moon", "earth’s moon"} or "luna" in aliases_cf:
            return "solar_moon"
        if kind_cf == "planet":
            return "solar_planet"
        if kind_cf == "comet":
            return "solar_comet"
        if kind_cf in {"natural satellite", "planetary moon", "moon"} or kind_cf.startswith("moon of "):
            return "solar_satellite"
        return "solar_other"

    # 2. Fast path for ordinary field stars (Hipparcos, Tycho-2, Gaia DR3, Bright Star)
    if kind_cf in {"star", "*", "*?"}:
        return "star_single"

    # 3. Double & multiple stars
    if (
        kind_cf in {"d*", "d*?", "***", "**", "**?", "sb*", "double star", "binary star", "multiple star", "binary/multiple star"}
        or "double star" in kind_cf
        or "binary" in kind_cf
        or "multiple star" in kind_cf
    ):
        return "star_multiple"

    # 4. Other star subtypes (variable stars, white/brown dwarfs, YSOs, emission-line stars)
    if (
        kind_cf in {"variable star", "white dwarf", "brown dwarf", "emission-line star", "young stellar object"}
        or ("star" in kind_cf and "cloud" not in kind_cf and "forming" not in kind_cf and "cluster" not in kind_cf)
    ):
        return "star_single"

    # 5. Galaxies (refined via offline Hubble morphology table)
    if (
        kind_cf in {"galaxy", "galaxies", "gx", "g", "g?", "quasar", "blazar", "agn", "active galactic nucleus", "seyfert galaxy"}
        or "galax" in kind_cf
    ):
        if "spiral" in kind_cf:
            return "galaxy_spiral"
        if "elliptical" in kind_cf:
            return "galaxy_elliptical"
        if "lenticular" in kind_cf:
            return "galaxy_lenticular"
        if "irregular" in kind_cf:
            return "galaxy_irregular"
        galaxy_table, _nebula_table, _cluster_table, _star_table = _load_packaged_object_subtype_tables()
        refined = _lookup_subtype(galaxy_table, name, aliases)
        return refined if refined is not None else "galaxy_other"

    # 6. Star Clusters & Asterisms (check Cluster+Nebula before generic Nebulae)
    if kind_cf in {"c+n", "cl+n", "cluster with nebulosity", "cluster + nebula"} or (
        "cluster" in kind_cf and "nebul" in kind_cf
    ):
        return "cluster_nebula"
    if kind_cf in {"gb", "gc", "glc", "globular cluster"} or "globular" in kind_cf:
        return "cluster_globular"
    if kind_cf in {"oc", "opc", "cl*", "open cluster", "cluster", "star cluster"} or "open cluster" in kind_cf:
        return "cluster_open"
    if (
        kind_cf in {"ast", "asterism", "star cloud", "association", "as*", "stellar stream", "moving group"}
        or "asterism" in kind_cf
        or "star cloud" in kind_cf
        or "association" in kind_cf
    ):
        return "cluster_asterism"

    # 7. Nebulae (Planetary, Supernova Remnant, Dark, Reflection, Emission, Diffuse/Other)
    if kind_cf in {"pl", "pn", "pn?", "planetary nebula"} or "planetary" in kind_cf:
        return "nebula_planetary"
    if kind_cf in {"snr", "sr?", "supernova remnant"} or "supernova" in kind_cf or "remnant" in kind_cf:
        return "nebula_snr"
    if (
        kind_cf in {"dne", "dark nebula", "dark cloud", "molecular cloud", "moc", "glb"}
        or "dark nebula" in kind_cf
        or "dark cloud" in kind_cf
        or "molecular cloud" in kind_cf
        or catalog_cf in {"ldn", "barnard"}
    ):
        return "nebula_dark"
    if (
        kind_cf in {"rne", "rfn", "reflection nebula"}
        or "reflection" in kind_cf
        or catalog_cf == "vdb"
    ):
        return "nebula_reflection"
    if (
        kind_cf in {"hii", "hii region", "emo", "emn", "emission nebula", "star-forming region", "sfr", "hh", "herbig-haro object"}
        or "emission" in kind_cf
        or "hii" in kind_cf
        or "star-forming" in kind_cf
        or catalog_cf in {"sharpless", "rcw"}
    ):
        return "nebula_emission"
    if kind_cf in {"nebula", "nb", "neb", "gne", "bright nebula"} or "nebula" in kind_cf:
        _galaxy_table, nebula_table, _cluster_table, _star_table = _load_packaged_object_subtype_tables()
        refined = _lookup_subtype(nebula_table, name, aliases)
        return refined if refined is not None else "nebula_other"

    # 8. Generic / unverified catalog entries ('-', '?', 'Deep Sky Object', 'KT', 'Object'):
    # resolve via authoritative offline SIMBAD + NED classifications so real galaxies,
    # nebulae, clusters, and stars are never stranded in Other / Unclassified.
    if kind_cf in _GENERIC_OBJECT_TYPE_KEYS:
        resolved = _lookup_resolved_generic_subtype(name, aliases)
        if resolved is not None:
            return resolved

    # 9. Catch-all: Other / Unclassified (zero objects left out)
    return "other_unclassified"


def classify_sky_atlas_object_bit(sky_object: SkyAtlasObject) -> int:
    """Return the integer bitmask for ``sky_object``'s subtype."""
    return SUBTYPE_BIT_BY_KEY[classify_sky_atlas_object(sky_object)]


def normalize_enabled_object_subtypes(
    enabled_subtypes: Iterable[str] | None,
) -> frozenset[str]:
    """Return a normalized frozenset of valid subtype keys (``None`` -> all enabled)."""
    if enabled_subtypes is None:
        return ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
    return frozenset(key for key in enabled_subtypes if key in SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY)


def object_subtypes_bitmask(enabled_subtypes: Iterable[str] | None) -> int:
    """Convert an enabled-subtypes collection to a fast integer bitmask."""
    if enabled_subtypes is None:
        return ALL_SKY_ATLAS_OBJECT_SUBTYPES_MASK
    mask = 0
    for key in enabled_subtypes:
        bit = SUBTYPE_BIT_BY_KEY.get(key)
        if bit is not None:
            mask |= bit
    return mask


def is_unverified_historical_entry(sky_object: SkyAtlasObject) -> bool:
    """Return True for historical unverified/nonexistent generic catalog entries (e.g. blank NGC rows)."""
    return (
        sky_object.magnitude is None
        and str(sky_object.object_type or "").strip().casefold() in _GENERIC_OBJECT_TYPE_KEYS
        and classify_sky_atlas_object(sky_object) == "other_unclassified"
    )


def resolved_sky_atlas_object_type_label(sky_object: SkyAtlasObject) -> str:
    """Return a clean human-readable object type label for Search results and info cards."""
    if is_unverified_historical_entry(sky_object):
        return "Unverified / Historical"

    raw = str(sky_object.object_type or "").strip()
    raw_cf = raw.casefold()

    mapped_code = _NGC_RAW_CODE_LABELS.get(raw.upper())
    if mapped_code is not None:
        if mapped_code == "Galaxy":
            return _GALAXY_REFINED_TYPE_LABELS.get(classify_sky_atlas_object(sky_object), "Galaxy")
        return mapped_code

    if raw_cf in _GENERIC_OBJECT_TYPE_KEYS:
        subtype = classify_sky_atlas_object(sky_object)
        return _RESOLVED_SUBTYPE_TYPE_LABELS.get(subtype, "Deep Sky Object")

    if raw_cf in {"galaxy", "galaxies"}:
        subtype = classify_sky_atlas_object(sky_object)
        return _GALAXY_REFINED_TYPE_LABELS.get(subtype, raw or "Galaxy")

    return raw


def filter_sky_atlas_search_results(
    objects: Sequence[SkyAtlasObject],
    *,
    enabled_subtypes: frozenset[str] | Iterable[str] | None = None,
    imaged_only: bool = False,
    imaged_predicate: Callable[[SkyAtlasObject], bool] | None = None,
    hide_unverified: bool = False,
) -> tuple[SkyAtlasObject, ...]:
    """Filter Sky Atlas search/browse objects by subtype set, photo availability, and unverified status."""
    subtype_mask: int | None = None
    if enabled_subtypes is not None:
        normalized_mask = object_subtypes_bitmask(enabled_subtypes)
        if normalized_mask != ALL_SKY_ATLAS_OBJECT_SUBTYPES_MASK:
            subtype_mask = normalized_mask

    check_imaged = bool(imaged_only) and imaged_predicate is not None
    check_unverified = bool(hide_unverified)

    if subtype_mask is None and not check_imaged and not check_unverified:
        return tuple(objects)

    filtered: list[SkyAtlasObject] = []
    for obj in objects:
        if subtype_mask is not None and not (classify_sky_atlas_object_bit(obj) & subtype_mask):
            continue
        if check_unverified and is_unverified_historical_entry(obj):
            continue
        if check_imaged and not imaged_predicate(obj):  # type: ignore[misc]
            continue
        filtered.append(obj)
    return tuple(filtered)


def is_object_filter_active(
    enabled_subtypes: frozenset[str] | int,
    *,
    imaged_only: bool = False,
) -> bool:
    """True when at least one subtype is hidden or ``imaged_only`` is active."""
    if imaged_only:
        return True
    if isinstance(enabled_subtypes, int):
        return (enabled_subtypes & ALL_SKY_ATLAS_OBJECT_SUBTYPES_MASK) != ALL_SKY_ATLAS_OBJECT_SUBTYPES_MASK
    return len(enabled_subtypes) < len(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS)


def sky_atlas_object_filter_summary(
    enabled_subtypes: frozenset[str],
    *,
    imaged_only: bool = False,
) -> str:
    """Concise summary of the active object filter for tooltips and status badges."""
    total = len(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS)
    enabled_count = len(enabled_subtypes)
    if enabled_count >= total:
        return "Imaged only" if imaged_only else "All objects"
    if enabled_count == 0:
        return "None shown"

    active_groups: list[tuple[SkyAtlasObjectGroup, list[SkyAtlasObjectSubtype]]] = []
    for group in SKY_ATLAS_OBJECT_GROUPS:
        selected = [sub for sub in group.subtypes if sub.key in enabled_subtypes]
        if selected:
            active_groups.append((group, selected))

    if len(active_groups) == 1:
        group, selected = active_groups[0]
        if len(selected) == len(group.subtypes):
            base = group.label if imaged_only else f"{group.label} only"
        elif len(selected) == 1:
            base = f"{group.label}: {selected[0].label}"
        elif enabled_subtypes == {"solar_planet", "solar_satellite"}:
            base = "Planets and planetary moons"
        else:
            base = f"{group.label} ({len(selected)}/{len(group.subtypes)})"
    elif all(len(selected) == len(group.subtypes) for group, selected in active_groups) and len(active_groups) <= 2:
        base = ", ".join(group.label for group, _selected in active_groups)
    else:
        base = f"{enabled_count} / {total} types"

    return f"{base} · Imaged" if imaged_only else base


def count_objects_by_subtype(
    objects: Iterable[SkyAtlasObject],
    *,
    include_solar_system_defaults: bool = True,
) -> dict[str, int]:
    """Count loaded objects per subtype key for displaying live counts in the filter panel."""
    counts: dict[str, int] = {key: 0 for key in ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS}
    for obj in objects:
        # For regular field stars, count only stars that can display a label (or NGC '*' markers)
        # so the count reflects filterable star labels rather than millions of background dots.
        kind_cf = obj.object_type.casefold()
        if kind_cf == "star" and obj.catalog != "Solar System":
            if not (obj.label_visible or obj.searchable or obj.designation_label):
                continue
        counts[classify_sky_atlas_object(obj)] += 1
    if include_solar_system_defaults:
        # Live bodies normally bypass the static catalog. A selection or
        # search pin already in the iterable must not increase its count.
        from photometry_app.core.sky_atlas_bodies import MINOR_PLANETS, MOONS, PLANETS
        from photometry_app.core.sky_atlas_comets import INCLUDED

        counts["solar_sun"] = max(counts["solar_sun"], 1)
        counts["solar_moon"] = max(counts["solar_moon"], 1)
        counts["solar_planet"] = max(counts["solar_planet"], len(PLANETS))
        counts["solar_satellite"] = max(counts["solar_satellite"], len(MOONS))
        counts["solar_other"] = max(counts["solar_other"], len(MINOR_PLANETS))
        counts["solar_comet"] = max(counts["solar_comet"], len(INCLUDED))
    return counts
