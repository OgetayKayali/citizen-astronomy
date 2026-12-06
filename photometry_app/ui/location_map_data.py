"""Local OpenMapTiles archives and user-initiated, keyless area downloads."""
from __future__ import annotations

import gzip
import io
import math
import sqlite3
import threading
from pathlib import Path
from contextlib import closing
from urllib.parse import urlsplit

import requests
from PySide6.QtCore import QObject, QRunnable, QStandardPaths, Signal

STARTER = Path(__file__).resolve().parents[1] / "data" / "location_map.mbtiles"
MAX_TILE_LEVEL = 14
MERCATOR_LIMIT = 85.0511287798066
TILE_INDEX = "https://tiles.openfreemap.org/planet"
APP_AGENT = "CitizenAstronomy-SkyAtlas/0.1 (offline observing-site picker)"
MAX_PACK_BYTES = 50_000_000
MAX_TILE_BYTES = 8_000_000
SCHEMA = """CREATE TABLE IF NOT EXISTS tiles (
    zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB,
    PRIMARY KEY(zoom_level, tile_column, tile_row)) WITHOUT ROWID"""
SELECT_TILE = "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?"


def world_point(lat: float, lon: float) -> tuple[float, float]:
    # Extend the map linearly beyond the last Mercator tile, retaining polar pins.
    clipped = max(-MERCATOR_LIMIT, min(MERCATOR_LIMIT, lat))
    y = (1 - math.asinh(math.tan(math.radians(clipped))) / math.pi) / 2
    return (lon + 180) / 360, y - (lat - clipped) / (360 * math.cos(math.radians(MERCATOR_LIMIT)))


def coordinates(x: float, y: float) -> tuple[float, float]:
    clipped = min(1.0, max(0.0, y))
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * clipped))))
    lat -= (y - clipped) * 360 * math.cos(math.radians(MERCATOR_LIMIT))
    return max(-90.0, min(90.0, lat)), (x % 1) * 360 - 180


def tile_key(z: int, x: int, y: int) -> tuple[int, int, int]:
    return z, x % (1 << z), (1 << z) - 1 - y  # MBTiles uses bottom-up row numbers.


def area_tiles(lat: float, lon: float) -> list[tuple[int, int, int]]:
    if abs(lat) > MERCATOR_LIMIT:
        raise ValueError("Street maps cover latitudes up to 85.05° north and south.")
    x, y = world_point(lat, lon)
    result = []
    for z in range(4, MAX_TILE_LEVEL + 1):
        count = 1 << z
        cx, cy = int(x * count), min(count - 1, max(0, int(y * count)))
        result.extend((z, (cx + dx) % count, row) for dx in (-1, 0, 1)
                      for row in range(max(0, cy - 1), min(count, cy + 2)))
    return result


def storage_path() -> Path:
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    return Path(folder) / "location-maps" / "areas.mbtiles"


def read_tile_bytes(blob: bytes) -> bytes:
    if blob.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
            blob = stream.read(MAX_TILE_BYTES + 1)
    if len(blob) > MAX_TILE_BYTES:
        raise ValueError("Map tile exceeds the size limit.")
    return blob


class MapArchive:
    def __init__(self, cache_path: Path | None = None):
        self.cache_path = cache_path or storage_path()
        self.base = sqlite3.connect(STARTER.as_uri() + "?mode=ro", uri=True)
        self.local = None
        self.reopen()

    def close(self) -> None:
        self.base.close()
        if self.local is not None:
            self.local.close()

    def areas(self):
        entries = [("Kitt Peak, Arizona", 31.9583, -111.5986)]
        if self.local is not None:
            entries.extend(self.local.execute("SELECT name, latitude, longitude FROM areas ORDER BY name"))
        return entries

    def reopen(self) -> None:
        if self.local is not None:
            self.local.close()
        self.local = None
        if self.cache_path.is_file():
            db = sqlite3.connect(self.cache_path.as_uri() + "?mode=ro", uri=True)
            tables = db.execute("SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('areas', 'tiles')").fetchone()[0]
            if tables == 2:
                self.local = db
            else:
                db.close()

    def tile(self, z: int, x: int, y: int) -> bytes | None:
        for db in (self.local, self.base):
            if db is not None:
                row = db.execute(SELECT_TILE, tile_key(z, x, y)).fetchone()
                if row is not None:
                    return row[0]
        return None

    def has_streets(self, lat: float, lon: float) -> bool:
        if abs(lat) > MERCATOR_LIMIT:
            return False
        x, y = world_point(lat, lon)
        n = 1 << MAX_TILE_LEVEL
        key = tile_key(MAX_TILE_LEVEL, int(x*n), min(n-1, max(0, int(y*n))))
        return any(db is not None and db.execute(
            "SELECT 1 FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?", key
        ).fetchone() for db in (self.local, self.base))


class DownloadSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(bool, str)


class AreaDownload(QRunnable):
    def __init__(self, lat: float, lon: float, cache_path: Path, name: str):
        super().__init__()
        self.name = name
        self.lat, self.lon = lat, lon
        self.cache_path = cache_path
        self.cancel = threading.Event()
        self.signals = DownloadSignals()

    def run(self) -> None:
        try:
            with requests.Session() as client:
                client.headers.update({"User-Agent": APP_AGENT, "Accept-Encoding": "gzip"})
                self._fetch(client)
            self.signals.finished.emit(True, "")
        except Exception as exc:
            self.signals.finished.emit(False, str(exc))

    def _fetch(self, client: requests.Session) -> None:
        from mapbox_vector_tile.Mapbox import vector_tile_pb2

        tiles = area_tiles(self.lat, self.lon)
        with client.get(TILE_INDEX, timeout=(5, 15)) as response:
            response.raise_for_status()
            template = response.json()["tiles"][0]
        url = urlsplit(template)
        if url.scheme != "https" or url.hostname != "tiles.openfreemap.org":
            raise ValueError("The map provider returned an unknown tile host.")
        rows = []
        size = 0
        for index, (z, x, y) in enumerate(tiles):
            if self.cancel.is_set():
                raise InterruptedError("Download cancelled.")
            with client.get(template.format(z=z, x=x, y=y), stream=True, timeout=(5, 15)) as response:
                response.raise_for_status()
                blob = response.raw.read(min(MAX_TILE_BYTES, MAX_PACK_BYTES - size) + 1)
            size += len(blob)
            if size > MAX_PACK_BYTES or len(blob) > MAX_TILE_BYTES:
                raise ValueError("This map area exceeds the provider’s offline download limit.")
            raw = read_tile_bytes(blob)
            vector_tile_pb2.tile.FromString(raw)
            rows.append((*tile_key(z, x, y), blob if blob.startswith(b"\x1f\x8b") else gzip.compress(raw, mtime=0)))
            self.signals.progress.emit(index + 1, len(tiles))
        if self.cancel.is_set():
            raise InterruptedError("Download cancelled.")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.cache_path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(SCHEMA)
            db.execute("CREATE TABLE IF NOT EXISTS areas (name TEXT, latitude REAL, longitude REAL, PRIMARY KEY(latitude, longitude))")
            db.execute("INSERT OR REPLACE INTO areas VALUES(?,?,?)", (self.name, self.lat, self.lon))
            db.executemany("INSERT OR REPLACE INTO tiles VALUES (?,?,?,?)", rows)
