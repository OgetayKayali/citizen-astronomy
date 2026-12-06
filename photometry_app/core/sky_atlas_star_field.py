"""Read only the stars needed for a zoomed Sky Atlas field from installed catalogs."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
import json
import logging
import math
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Lock

from ijson import JSONError
try:
    from ijson.backends import yajl2_c as stream_json
except ImportError:
    from ijson.backends import python as stream_json
import numpy as np

from photometry_app.core.sky_atlas import (
    SkyAtlasObject, _angular_separation_deg, _best_available_gaia_npy_cache, _best_available_named_star_catalog_cache,
    _cached_star_from_entry, _gaia_object_from_record, cached_scientific_star_catalog_files,
)
from photometry_app.core.sky_atlas_catalog_storage import sky_atlas_catalog_root

log = logging.getLogger(__name__)
_index_lock = Lock()


@dataclass(frozen=True)
class StarField:
    ra: float
    dec: float
    radius: float
    limit: float

    def padded(self) -> StarField:
        return replace(self, radius=min(180.0, self.radius * 1.4 + 0.5))

    def covers(self, other: StarField) -> bool:
        return self.limit >= other.limit and self.covers_area(other)

    def covers_area(self, other: StarField) -> bool:
        separation = _angular_separation_deg(self.ra, self.dec, other.ra, other.dec)
        return separation + other.radius <= self.radius + 1e-6

    def bounds(self) -> tuple[float, float, list[tuple[float, float]]]:
        dec_min = max(-90.0, self.dec - self.radius)
        dec_max = min(90.0, self.dec + self.radius)
        if dec_min <= -90.0 or dec_max >= 90.0:
            return dec_min, dec_max, [(0.0, 360.0)]
        ratio = math.sin(math.radians(self.radius)) / math.cos(math.radians(self.dec))
        half_ra = math.degrees(math.asin(min(1.0, ratio)))
        west, east = (self.ra - half_ra) % 360, (self.ra + half_ra) % 360
        spans = [(west, east)] if west <= east else [(west, 360.0), (0.0, east)]
        return dec_min, dec_max, spans


def _field_index(source: Path, limit: float) -> Path:
    """Build a disposable lookup index without materializing the all-sky JSON."""
    with _index_lock:
        return _open_or_build_index(source, limit)


def _open_or_build_index(source: Path, limit: float) -> Path:
    target = source.with_suffix(".field.sqlite")
    stat = source.stat()
    signature = f"1:{stat.st_mtime_ns}:{stat.st_size}:{limit}"
    if target.exists():
        try:
            with closing(sqlite3.connect(target)) as db:
                if db.execute("SELECT signature FROM metadata").fetchone() == (signature,):
                    return target
        except sqlite3.DatabaseError:
            pass

    with NamedTemporaryFile(dir=source.parent, suffix=".sqlite", delete=False) as temp:
        stage = Path(temp.name)
    try:
        with closing(sqlite3.connect(stage)) as db, source.open("rb") as stream:
            header = {}
            for key, event, value in stream_json.parse(stream):
                if key in ("schema_version", "maximum_magnitude") and event == "number":
                    header[key] = float(value)
                    if len(header) == 2:
                        break
            if header.get("schema_version") != 1 or header.get("maximum_magnitude") != limit:
                raise ValueError(f"Invalid star catalog header in {source.name}")
            stream.seek(0)
            db.execute("CREATE TABLE stars (band INTEGER, ra REAL, dec REAL, mag REAL, entry TEXT)")
            rows = ((math.floor(item["dec_deg"]), item["ra_deg"], item["dec_deg"], item["magnitude"],
                     json.dumps(item, separators=(",", ":")))
                    for item in stream_json.items(stream, "objects.item", use_float=True)
                    if item.get("magnitude") is not None)
            db.executemany("INSERT INTO stars VALUES (?,?,?,?,?)", rows)
            if db.execute("SELECT 1 FROM stars LIMIT 1").fetchone() is None:
                raise ValueError(f"Empty star catalog in {source.name}")
            db.execute("CREATE INDEX position ON stars(band, ra)")
            db.execute("CREATE TABLE metadata (signature TEXT)")
            db.execute("INSERT INTO metadata VALUES (?)", (signature,))
            db.commit()
        stage.replace(target)
    finally:
        stage.unlink(missing_ok=True)
    return target


def _named_field(path: Path, catalog_limit: float, field: StarField):
    db_path = _field_index(path, catalog_limit)
    south, north, spans = field.bounds()
    with closing(sqlite3.connect(db_path)) as db:
        for band in range(math.floor(south), math.floor(north) + 1):
            for west, east in spans:
                for (entry,) in db.execute(
                    "SELECT entry FROM stars WHERE band=? AND ra BETWEEN ? AND ? "
                    "AND dec BETWEEN ? AND ? AND mag<=?", (band, west, east, south, north, field.limit)
                ):
                    yield _cached_star_from_entry(json.loads(entry))


def _gaia_field(path: Path, field: StarField):
    records = np.load(path, mmap_mode="r", allow_pickle=False)
    south, north, spans = field.bounds()
    in_field = (records["dec_deg"] >= south) & (records["dec_deg"] <= north)
    in_ra = np.zeros(len(records), dtype=bool)
    for west, east in spans:
        in_ra |= (records["ra_deg"] >= west) & (records["ra_deg"] <= east)
    for record in records[in_field & in_ra & (records["magnitude"] <= field.limit)]:
        yield _gaia_object_from_record(record)


def cached_star_field_covers_limit(cache_dir: Path, requested: float) -> bool:
    """Only report an installed depth when every required tier can be read."""
    root = sky_atlas_catalog_root(cache_dir)
    tiers = [("hipparcos", min(requested, 9.5))]
    if requested > 9.5:
        tiers.append(("tycho2", min(requested, 12.5)))
    try:
        if requested > 12.5:
            gaia = _best_available_gaia_npy_cache(root, requested)
            if gaia is None:
                tiers.append(("gaia_dr3", requested))
            elif gaia[1] < requested:
                return False
            else:
                rows = np.load(gaia[0], mmap_mode="r", allow_pickle=False)
                if not len(rows) or not {"source_id", "ra_deg", "dec_deg", "magnitude", "bp_rp"}.issubset(rows.dtype.names or ()):
                    return False
        for catalog, limit in tiers:
            best = _best_available_named_star_catalog_cache(root, catalog, limit)
            if best is None or best[1] < limit:
                return False
            path, depth = best
            _field_index(path, depth)
    except (ValueError, OSError, sqlite3.Error, JSONError, KeyError):
        return False
    return True


def read_cached_star_field(cache_dir: Path, field: StarField) -> tuple[SkyAtlasObject, ...]:
    sources = cached_scientific_star_catalog_files(cache_dir, field.limit)
    catalogs = [_named_field(path, limit, field) for _, path, limit in sources]
    if field.limit > 12.5:
        root = sky_atlas_catalog_root(cache_dir)
        gaia = _best_available_gaia_npy_cache(root, field.limit)
        if gaia:
            catalogs.append(_gaia_field(gaia[0], field))
        else:
            older = _best_available_named_star_catalog_cache(root, "gaia_dr3", field.limit)
            if older:
                catalogs.append(_named_field(older[0], older[1], field))
    stars = []
    aliases = set()
    coordinates = set()
    for catalog in catalogs:
        try:
            for star in catalog:
                key = (round(star.ra_deg, 4), round(star.dec_deg, 4))
                names = {star.name, *star.aliases}
                if key in coordinates or names & aliases:
                    continue
                stars.append(star)
                coordinates.add(key)
                aliases.update(names)
        except (ValueError, OSError, sqlite3.Error, JSONError, KeyError) as exc:
            log.warning("Cannot read a cached Sky Atlas star field: %s", exc)
    return tuple(stars)
