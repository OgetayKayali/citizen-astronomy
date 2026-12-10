"""Disk-backed Gaia fields for deep all-sky downloads."""
from __future__ import annotations

import csv
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests

from photometry_app.core.sky_atlas import (
    _GAIA_FLATHUB_ENDPOINT, _GAIA_STREAM_CONNECT_TIMEOUT_SEC, _GAIA_STREAM_READ_TIMEOUT_SEC,
    _SKY_ATLAS_HTTP_USER_AGENT, _count_gaia_flathub_stars, _gaia_cache_dtype,
    _gaia_object_from_record, _gaia_objects_from_structured_array, _raise_if_catalogue_cancelled,
)


def installed_sections(root: Path, lower: float, limit: float):
    """Yield contiguous completed magnitude sections, preferring a deeper overlap."""
    sections = []
    try:
        entries = list(os.scandir(root))
    except OSError:
        entries = []
    for entry in entries:
        name = entry.name
        if not name.startswith("gaia_tiles_") or not entry.is_dir():
            continue
        if not os.path.isfile(os.path.join(entry.path, "complete")):
            continue
        try:
            start, end = (int(x) / 10 for x in name.split("_")[-2:])
        except ValueError:
            continue
        sections.append((start, -end, Path(entry.path)))
    for start, neg_end, directory in sorted(sections):
        if lower >= limit or start > lower:
            break
        end = -neg_end
        if end > lower:
            yield lower, min(end, limit), directory
            lower = end


def _append_tiles(directory, records):
    stars = np.asarray(records, dtype=_gaia_cache_dtype())
    # Five-degree tiles keep field reads local, including at the RA seam.
    cells = (np.clip(((stars["dec_deg"] + 90) / 5).astype(int), 0, 35) * 72
             + (stars["ra_deg"] / 5).astype(int) % 72)
    order = cells.argsort()
    stars = stars[order]
    ids, starts = np.unique(cells[order], return_index=True)
    for cell, first, last in zip(ids, starts, [*starts[1:], len(stars)]):
        with (directory / f"{cell}.bin").open("ab") as stream:
            stars[first:last].tofile(stream)


def _write_section(directory, lower, upper, progress, cancel):
    count = _count_gaia_flathub_stars(lower, upper)
    if count is None or count <= 0:
        raise RuntimeError("Could not verify the Gaia catalog row count. Retry the download.")
    params = {"fields": "source_id,ra,dec,phot_g_mean_mag,bp_rp",
              "phot_g_mean_mag": f"{lower:.3f},{upper:.3f}"}
    with requests.get(f"{_GAIA_FLATHUB_ENDPOINT}/data/csv", params=params, stream=True,
                      headers={"User-Agent": _SKY_ATLAS_HTTP_USER_AGENT},
                      timeout=(_GAIA_STREAM_CONNECT_TIMEOUT_SEC, _GAIA_STREAM_READ_TIMEOUT_SEC)) as response:
        response.raise_for_status()
        response.encoding = "utf-8"
        rows = csv.DictReader(response.iter_lines(decode_unicode=True))
        seen = 0
        while True:
            _raise_if_catalogue_cancelled(cancel)
            records = []
            before = seen
            for row in islice(rows, 8192):
                mag = float(row["phot_g_mean_mag"])
                if not lower <= mag <= upper:
                    raise ValueError("Gaia returned a star outside the requested magnitude range.")
                seen += 1
                if mag > lower:
                    records.append((int(row["source_id"]), float(row["ra"]), float(row["dec"]),
                                    mag, float(row["bp_rp"] or "nan")))
            if seen == before:
                break
            if records:
                _append_tiles(directory, records)
            if progress:
                progress(f"Downloading Gaia G {lower:.1f}–{upper:.1f}: {seen:,} / {count:,} rows",
                         min(99.9, 100 * seen / count))
    if seen != count:
        raise RuntimeError(f"Incomplete Gaia section: received {seen:,} of {count:,} rows. Retry to continue.")


def ensure_sections(root, lower, limit, progress, cancel):
    while lower < limit:
        _raise_if_catalogue_cancelled(cancel)
        for _, end, _ in installed_sections(root, lower, limit):
            lower = end
        if lower >= limit:
            return
        upper = min(limit, (math.floor(lower * 2) + 1) / 2)
        target = root / f"gaia_tiles_{round(lower * 10)}_{round(upper * 10)}"
        if progress:
            progress(f"Preparing Gaia G {lower:.1f}–{upper:.1f} of {limit:.1f}…", None)
        with TemporaryDirectory(dir=root, prefix=".gaia-") as temp:
            stage = Path(temp) / "section"
            stage.mkdir()
            _write_section(stage, lower, upper, progress, cancel)
            _raise_if_catalogue_cancelled(cancel)
            (stage / "complete").touch()
            try:
                stage.rename(target)
            except OSError:
                if not (target / "complete").is_file():
                    raise
        lower = upper


def read_section(directory, lower, upper, field, *, cancel=None, checkpoint=None):
    south, north, spans = field.bounds()
    for dec in range(min(35, int((south + 90) / 5)), min(35, int((north + 90) / 5)) + 1):
        for west, east in spans:
            for ra in range(int(west / 5), min(71, int(east / 5)) + 1):
                if cancel is not None and cancel.is_set():
                    return
                if checkpoint is not None:
                    checkpoint()
                tile = directory / f"{dec * 72 + ra}.bin"
                if not tile.is_file():
                    continue
                stars = np.memmap(tile, mode="r", dtype=_gaia_cache_dtype())
                mask = ((stars["ra_deg"] >= west) & (stars["ra_deg"] <= east)
                        & (stars["dec_deg"] >= south) & (stars["dec_deg"] <= north)
                        & (stars["magnitude"] > lower) & (stars["magnitude"] <= upper))
                matched = stars[mask]
                if len(matched) == 0:
                    continue
                for idx, star in enumerate(_gaia_objects_from_structured_array(matched)):
                    if idx and (idx & 127) == 0:
                        if cancel is not None and cancel.is_set():
                            return
                        if checkpoint is not None:
                            checkpoint()
                    yield star
