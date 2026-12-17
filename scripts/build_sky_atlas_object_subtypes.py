"""Build the offline Sky Atlas object classification & subtype table from SIMBAD TAP + NASA/IPAC NED.

Queries canonical Messier, NGC, and IC identifiers from SIMBAD TAP (using
Harvard / CDS / IDIA mirror fallback) plus NASA/IPAC NED ObjectLookup for
unverified/generic NGC 2000.0 entries missing from SIMBAD, mapping:
- Galaxies -> spiral | elliptical | lenticular | irregular | other
- Nebulae  -> emission | reflection | dark | planetary | snr | other
- Clusters -> open | globular | asterism
- Stars    -> single | multiple

Outputs a compact gzipped JSON lookup at
``photometry_app/data/sky_atlas_object_subtypes.json.gz``.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "photometry_app" / "data" / "sky_atlas_object_subtypes.json.gz"

SIMBAD_TAP_ENDPOINTS: tuple[str, ...] = (
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
)
NED_LOOKUP_URL = "https://ned.ipac.caltech.edu/srs/ObjectLookup"

_CANONICAL_ID_PATTERN = re.compile(r"^(NGC|IC|M)\s+0*(\d+[A-Za-z]?)$")

# SIMBAD main otypes grouped by astronomical class for resolving generic/unverified NGC/IC rows.
_SIMBAD_GALAXY_OTYPES: frozenset[str] = frozenset(
    {
        "G",
        "G?",
        "GiG",
        "GiP",
        "GiC",
        "BiC",
        "PaG",
        "GrG",
        "CGG",
        "ClG",
        "SCG",
        "IG",
        "EmG",
        "H2G",
        "LSB",
        "SBG",
        "PoG",
        "rG",
        "AGN",
        "AG?",
        "Sy1",
        "Sy2",
        "SyG",
        "LIN",
        "QSO",
        "Q?",
        "BLL",
        "Bla",
        "Bz?",
        "bCG",
    }
)
_SIMBAD_CLUSTER_OPEN_OTYPES: frozenset[str] = frozenset({"OpC", "Cl*", "Cl?", "C?*"})
_SIMBAD_CLUSTER_GLOBULAR_OTYPES: frozenset[str] = frozenset({"GlC", "Gl?"})
_SIMBAD_CLUSTER_ASTERISM_OTYPES: frozenset[str] = frozenset({"As*", "St*", "MGr"})
_SIMBAD_STAR_MULTIPLE_OTYPES: frozenset[str] = frozenset({"**", "**?", "SB*", "EB*", "mul"})
_SIMBAD_STAR_SINGLE_OTYPES: frozenset[str] = frozenset(
    {
        "*",
        "V*",
        "V*?",
        "No*",
        "WD*",
        "WD?",
        "RG*",
        "AB*",
        "C*",
        "S*",
        "sg*",
        "s*r",
        "s*y",
        "s*b",
        "Be*",
        "Em*",
        "Ae*",
        "WR*",
        "PM*",
        "HV*",
        "Y*O",
        "Y*?",
        "Or*",
        "TT*",
        "LP*",
        "Mi*",
        "RR*",
        "Ce*",
        "dS*",
        "Pu*",
        "HB*",
        "Pe*",
        "BS*",
        "LM*",
        "BD*",
        "HS*",
        "OH*",
        "Er*",
        "Ir*",
        "Ro*",
        "BY*",
        "RS*",
        "CV*",
    }
)

# Curated overrides for well-known Messier / NGC / IC objects where SIMBAD's
# primary catalog label reflects an embedded cluster or an atypical RC3 code.
_CURATED_GALAXY_SUBTYPES: dict[str, str] = {
    "M32": "elliptical",
    "NGC 221": "elliptical",
    "M60": "elliptical",
    "NGC 4649": "elliptical",
    "M82": "irregular",
    "NGC 3034": "irregular",
    "M89": "elliptical",
    "NGC 4552": "elliptical",
    "M104": "spiral",
    "NGC 4594": "spiral",
}

_CURATED_NEBULA_SUBTYPES: dict[str, str] = {
    # Bright Messier & NGC emission nebulae
    "M8": "emission",
    "NGC 6523": "emission",
    "M16": "emission",
    "NGC 6611": "emission",
    "M17": "emission",
    "NGC 6618": "emission",
    "M20": "emission",
    "NGC 6514": "emission",
    "M42": "emission",
    "NGC 1976": "emission",
    "M43": "emission",
    "NGC 1982": "emission",
    "NGC 896": "emission",
    "NGC 1499": "emission",
    "NGC 2024": "emission",
    "NGC 2070": "emission",
    "NGC 2237": "emission",
    "NGC 2238": "emission",
    "NGC 2239": "emission",
    "NGC 2246": "emission",
    "NGC 2359": "emission",
    "NGC 3372": "emission",
    "NGC 6888": "emission",
    "NGC 7000": "emission",
    "NGC 7635": "emission",
    "NGC 7822": "emission",
    "IC 434": "emission",
    "IC 1805": "emission",
    "IC 1848": "emission",
    "IC 5070": "emission",
    # Well-known reflection nebulae
    "M78": "reflection",
    "NGC 1333": "reflection",
    "NGC 1432": "reflection",
    "NGC 1435": "reflection",
    "NGC 1973": "reflection",
    "NGC 1975": "reflection",
    "NGC 1977": "reflection",
    "NGC 2068": "reflection",
    "NGC 2071": "reflection",
    "NGC 7023": "reflection",
    "IC 2118": "reflection",
    # Well-known supernova remnants
    "M1": "snr",
    "NGC 1952": "snr",
    "NGC 6960": "snr",
    "NGC 6974": "snr",
    "NGC 6979": "snr",
    "NGC 6992": "snr",
    "NGC 6995": "snr",
    "IC 443": "snr",
}


def classify_galaxy_morph_type(morph_type: str) -> str | None:
    """Map a SIMBAD Hubble / de Vaucouleurs morphological string or T-type to a coarse subtype."""
    raw = str(morph_type or "").strip()
    if not raw:
        return None
    try:
        t_type = float(raw)
    except ValueError:
        t_type = None
    if t_type is not None:
        if t_type <= -3.5:
            return "elliptical"
        if t_type <= 0.4:
            return "lenticular"
        if t_type < 9.5:
            return "spiral"
        return "irregular"

    cleaned = raw.upper().replace(" ", "")
    cleaned = re.sub(r"^[?]+", "", cleaned)
    cleaned = re.sub(r"^\(R'?\d*\)", "", cleaned)
    cleaned = re.sub(r"^R'?\d*(?=(?:S[AB0O_]|E))", "", cleaned)
    cleaned = cleaned.lstrip("?(")

    if re.match(r"^(?:C|D)E(?![A-Z])|^(?:D)?SPH|^CE\d", cleaned):
        return "elliptical"
    if re.match(r"^D(?:I|IRR)", cleaned):
        return "irregular"
    if re.match(r"^DS[0O]", cleaned):
        return "lenticular"
    if re.match(r"^DS[A-Z]", cleaned):
        return "spiral"

    if re.match(r"^(?:I(?:RR|M|A|B|[0O])|I$|BCD|SM/IM)", cleaned):
        return "irregular"

    if re.match(
        r"^(?:S(?:A|B|AB|_AB|A_B)?(?:\([RS]+\))?[0O]|E[-/]S[0O]|S[0O][-/]E|L(?![A-Z]))",
        cleaned,
    ):
        return "lenticular"

    if not cleaned.startswith("EM") and re.match(r"^(?:E(?:[0-7+\-?/(]|$)|CD)", cleaned):
        return "elliptical"

    if (
        cleaned.startswith("S")
        or re.match(r"^(?:A/S?B|AB[A-D]|AA(?![A-Z]))", cleaned)
        or "SPIRAL" in raw.upper()
    ):
        return "spiral"

    return None


def classify_nebula_simbad_otypes(main_otype: str, alltypes: str) -> str | None:
    """Map SIMBAD main + secondary otypes to a Sky Atlas nebula subtype."""
    codes = {token.strip() for token in ([main_otype] + str(alltypes or "").split("|")) if token.strip()}
    if not codes:
        return None
    if "SNR" in codes or "SR?" in codes:
        return "snr"
    if "PN" in codes or "PN?" in codes:
        return "planetary"
    if "DNe" in codes or "glb" in codes or "MoC" in codes:
        return "dark"
    if "RNe" in codes and "HII" not in codes and "EmO" not in codes:
        return "reflection"
    if codes.intersection({"HII", "EmO", "SFR", "HH", "bub", "sh"}):
        return "emission"
    if "RNe" in codes:
        return "reflection"
    if main_otype in {"GNe", "ISM", "Cld"}:
        return "other"
    return None


def query_simbad_subtypes() -> list[list[object]]:
    adql = """
    SELECT i.id, b.otype, b.morph_type, a.otypes
    FROM ident AS i
    JOIN basic AS b ON i.oidref = b.oid
    LEFT JOIN alltypes AS a ON a.oidref = b.oid
    WHERE i.id LIKE 'NGC %' OR i.id LIKE 'IC %' OR i.id LIKE 'M %'
    """
    last_error: Exception | None = None
    for endpoint in SIMBAD_TAP_ENDPOINTS:
        try:
            print(f"Querying {endpoint} ...", flush=True)
            response = requests.post(
                endpoint,
                data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=120,
                headers={"User-Agent": "CitizenAstronomy-SkyAtlas/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("data", [])
            if rows:
                print(f"  Received {len(rows)} rows from {endpoint}", flush=True)
                return rows
        except Exception as exc:
            print(f"  Failed on {endpoint}: {exc}", flush=True)
            last_error = exc
    raise RuntimeError(f"All SIMBAD TAP endpoints failed: {last_error}")


def query_ned_object_types(identifiers: list[str]) -> dict[str, str]:
    """Query NASA/IPAC NED ObjectLookup for NGC/IC entries missing from SIMBAD."""
    if not identifiers:
        return {}
    print(f"Querying NASA/IPAC NED ObjectLookup for {len(identifiers)} SIMBAD-missing NGC entries...", flush=True)
    session = requests.Session()
    session.headers["User-Agent"] = "CitizenAstronomy-SkyAtlas/1.0"

    def _lookup(identifier: str) -> tuple[str, str]:
        try:
            response = session.get(NED_LOOKUP_URL, params={"name": identifier}, timeout=12)
            if response.status_code != 200:
                return identifier, ""
            pref = response.json().get("Preferred") or {}
            obj_type = str((pref.get("ObjType") or {}).get("Value") or "").strip()
            return identifier, obj_type
        except Exception:
            return identifier, ""

    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for identifier, obj_type in pool.map(_lookup, identifiers):
            if obj_type:
                results[identifier] = obj_type
    print(f"  NED resolved {len(results)} entries", flush=True)
    return results


def _catalog_sort_key(identifier: str) -> tuple[int, int, str]:
    if identifier.startswith("M"):
        prefix_rank, rest = 0, identifier[1:]
    elif identifier.startswith("NGC "):
        prefix_rank, rest = 1, identifier[4:]
    elif identifier.startswith("IC "):
        prefix_rank, rest = 2, identifier[3:]
    else:
        prefix_rank, rest = 3, identifier
    match = re.match(r"^(\d+)(.*)$", rest.strip())
    if match:
        return (prefix_rank, int(match.group(1)), match.group(2))
    return (prefix_rank, 0, rest)


def main() -> int:
    rows = query_simbad_subtypes()
    by_id: dict[str, tuple[str, str, str]] = {}
    for raw_id, otype, morph, alltypes in rows:
        normalized = re.sub(r"\s+", " ", str(raw_id or "").strip())
        match = _CANONICAL_ID_PATTERN.match(normalized)
        if match is None:
            continue
        prefix, number = match.group(1), match.group(2).upper()
        key = f"M{number}" if prefix == "M" else f"{prefix} {number}"
        ot = str(otype or "").strip()
        mt = str(morph or "").strip()
        at = str(alltypes or "").strip()
        prev = by_id.get(key)
        if prev is None or (not prev[1] and mt) or (not prev[2] and at):
            by_id[key] = (ot, mt, at)

    galaxy_map: dict[str, str] = {}
    nebula_map: dict[str, str] = {}
    cluster_map: dict[str, str] = {}
    star_map: dict[str, str] = {}

    for key, (ot, mt, at) in by_id.items():
        gal_sub = classify_galaxy_morph_type(mt)
        if gal_sub is not None:
            galaxy_map[key] = gal_sub
        elif ot in _SIMBAD_GALAXY_OTYPES:
            galaxy_map[key] = "other"

        neb_sub = classify_nebula_simbad_otypes(ot, at)
        if neb_sub is not None:
            nebula_map[key] = neb_sub

        if ot in _SIMBAD_CLUSTER_GLOBULAR_OTYPES:
            cluster_map[key] = "globular"
        elif ot in _SIMBAD_CLUSTER_OPEN_OTYPES:
            cluster_map[key] = "open"
        elif ot in _SIMBAD_CLUSTER_ASTERISM_OTYPES:
            cluster_map[key] = "asterism"
        elif ot in _SIMBAD_STAR_MULTIPLE_OTYPES:
            star_map[key] = "multiple"
        elif ot in _SIMBAD_STAR_SINGLE_OTYPES:
            star_map[key] = "single"

    # Resolve remaining unverified/generic packaged NGC entries via NASA/IPAC NED
    with gzip.open(ROOT / "photometry_app/data/sky_atlas_ngc.json.gz", "rt", encoding="utf-8") as stream:
        ngc_objects = json.load(stream)["objects"]
    generic_missing = [
        obj["name"]
        for obj in ngc_objects
        if obj["type"] in ("-", "?", "Deep Sky Object", "KT")
        and obj["name"] not in galaxy_map
        and obj["name"] not in nebula_map
        and obj["name"] not in cluster_map
        and obj["name"] not in star_map
    ]
    ned_types = query_ned_object_types(generic_missing)
    for key, ned_type in ned_types.items():
        if ned_type in {"G", "GPair", "GTrpl", "GGroup", "GClstr", "QSO", "PofG"}:
            galaxy_map.setdefault(key, "other")
        elif ned_type == "HII":
            nebula_map.setdefault(key, "emission")
        elif ned_type == "PNe":
            nebula_map.setdefault(key, "planetary")
        elif ned_type == "SNR":
            nebula_map.setdefault(key, "snr")
        elif ned_type in {"Neb", "RfN", "DNe"}:
            nebula_map.setdefault(key, "reflection" if ned_type == "RfN" else ("dark" if ned_type == "DNe" else "other"))
        elif ned_type == "GCl":
            cluster_map.setdefault(key, "globular")
        elif ned_type in {"*Cl", "OCl"}:
            cluster_map.setdefault(key, "open")
        elif ned_type == "*Ass":
            cluster_map.setdefault(key, "asterism")
        elif ned_type in {"**", "*Grp"}:
            star_map.setdefault(key, "multiple")
        elif ned_type in {"*", "V*", "WD*"}:
            star_map.setdefault(key, "single")

    galaxy_map.update(_CURATED_GALAXY_SUBTYPES)
    nebula_map.update(_CURATED_NEBULA_SUBTYPES)

    galaxy_grouped = {
        sub: sorted((k for k, v in galaxy_map.items() if v == sub), key=_catalog_sort_key)
        for sub in ("spiral", "elliptical", "lenticular", "irregular", "other")
    }
    nebula_grouped = {
        sub: sorted((k for k, v in nebula_map.items() if v == sub), key=_catalog_sort_key)
        for sub in ("emission", "reflection", "dark", "planetary", "snr", "other")
    }
    cluster_grouped = {
        sub: sorted((k for k, v in cluster_map.items() if v == sub), key=_catalog_sort_key)
        for sub in ("open", "globular", "asterism")
    }
    star_grouped = {
        sub: sorted((k for k, v in star_map.items() if v == sub), key=_catalog_sort_key)
        for sub in ("single", "multiple")
    }

    payload = {
        "schema_version": 2,
        "source": (
            "SIMBAD TAP (CDS/Harvard) morphological & object classifications + "
            "NASA/IPAC NED ObjectLookup for unverified NGC 2000.0 entries + curated bright-object overrides"
        ),
        "galaxy": galaxy_grouped,
        "nebula": nebula_grouped,
        "cluster": cluster_grouped,
        "star": star_grouped,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    with gzip.open(OUTPUT_PATH, "wb", compresslevel=9) as stream:
        stream.write(raw_json)

    print(f"\nWrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes compressed, {len(raw_json):,} bytes raw)")
    print("Galaxy subtypes:", {k: len(v) for k, v in galaxy_grouped.items()})
    print("Nebula subtypes:", {k: len(v) for k, v in nebula_grouped.items()})
    print("Cluster subtypes:", {k: len(v) for k, v in cluster_grouped.items()})
    print("Star subtypes:", {k: len(v) for k, v in star_grouped.items()})
    print("NGC 6580 galaxy subtype:", galaxy_map.get("NGC 6580"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
