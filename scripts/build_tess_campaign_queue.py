"""Offline deduplicating TESS FFI tile queue builder for large Research Network campaigns.

Tiles each TESS CCD into overlapping pixel tiles (48x48 for 30m/10m sectors, 32x32 for
200s sectors) with frozen, deterministic TIC/Gaia star catalogs so volunteers make zero
external catalog queries and every star is owned by exactly one tile.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "research_server") not in sys.path:
    sys.path.insert(0, str(ROOT / "research_server"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tess_work  # noqa: E402

SCIENCE_X_MIN = 44
SCIENCE_X_MAX = 2092
SCIENCE_Y_MIN = 0
SCIENCE_Y_MAX = 2048


def default_tile_size(sector: int) -> int:
    """Use 32x32 px tiles for 200-second cadence sectors (S56+), 48x48 px for 30m/10m."""
    return 32 if sector >= 56 else 48


def load_completed_tiles(registry_path: Path) -> set[str]:
    """Read already-queued or completed TESS tile IDs so waves never duplicate sky tiles."""
    seen: set[str] = set()
    if not registry_path.is_file():
        return seen
    with registry_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            tid = (row.get("id") or row.get("batch_key") or "").strip()
            status = (row.get("status") or "queued").strip().lower()
            if tid and status in ("queued", "complete", "searched", "ok", ""):
                seen.add(tid)
    return seen


def tile_ccd_catalog(
    *,
    sector: int,
    camera: int,
    ccd: int,
    wcs: WCS,
    catalog_stars: list[dict],
    part: str = "",
    tile_size: int | None = None,
    overlap: int = 6,
    tmag_max: float = 16.0,
    max_contam: float = 2.5,
    min_stars: int = 4,
    max_stars: int = 350,
    x_bounds: tuple[int, int] = (SCIENCE_X_MIN, SCIENCE_X_MAX),
    y_bounds: tuple[int, int] = (SCIENCE_Y_MIN, SCIENCE_Y_MAX),
    completed_ids: set[str] | None = None,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Tile a single TESS CCD into strictly validated, non-double-counted tile manifests.

    Each star inside the science footprint is assigned ``own=1`` in the single tile
    whose inner ownership box contains its pixel position, while remaining ``own=0``
    in neighboring overlap strips so border targets still have full comparison ensembles.
    """
    tsize = tile_size or default_tile_size(sector)
    stride = tsize - overlap
    if not (16 <= tsize <= 64 and 0 <= overlap < tsize // 2):
        raise ValueError("Invalid tile_size or overlap")

    x_lo, x_hi = int(x_bounds[0]), int(x_bounds[1])
    y_lo, y_hi = int(y_bounds[0]), int(y_bounds[1])
    done = completed_ids or set()

    # Filter catalog & project once into full-CCD pixel coordinates
    filtered = [
        s for s in catalog_stars
        if float(s["tmag"]) <= tmag_max and float(s.get("contam", 0.0)) <= max_contam
    ]
    if not filtered:
        return [], dict(tiles_considered=0, kept=0, skipped_prior=0, skipped_sparse=0, total_owned_stars=0)

    ras = np.array([float(s["ra"]) for s in filtered], dtype=float)
    decs = np.array([float(s["dec"]) for s in filtered], dtype=float)
    pxs, pys = wcs.world_to_pixel_values(ras, decs)

    xs_grid = list(range(x_lo, max(x_lo + 1, x_hi - overlap), stride))
    ys_grid = list(range(y_lo, max(y_lo + 1, y_hi - overlap), stride))
    half_ov = overlap / 2.0

    tiles: list[dict] = []
    stats = dict(tiles_considered=0, kept=0, skipped_prior=0, skipped_sparse=0, total_owned_stars=0)

    for iy, y0 in enumerate(ys_grid):
        y1 = min(y_hi, y0 + tsize)
        if y1 - y0 < 16:
            y0 = max(y_lo, y1 - tsize)
        own_y0 = y0 if iy == 0 else y0 + half_ov
        own_y1 = y1 if iy == len(ys_grid) - 1 else y1 - half_ov

        for ix, x0 in enumerate(xs_grid):
            x1 = min(x_hi, x0 + tsize)
            if x1 - x0 < 16:
                x0 = max(x_lo, x1 - tsize)
            own_x0 = x0 if ix == 0 else x0 + half_ov
            own_x1 = x1 if ix == len(xs_grid) - 1 else x1 - half_ov

            stats["tiles_considered"] += 1
            bid = f"tess_s{sector:04d}_c{camera}_d{ccd}_x{x0:04d}_y{y0:04d}"
            if bid in done:
                stats["skipped_prior"] += 1
                continue

            in_tile = np.flatnonzero(
                (pxs >= x0 + 1.5) & (pxs <= x1 - 2.5)
                & (pys >= y0 + 1.5) & (pys <= y1 - 2.5)
            )
            if len(in_tile) < min_stars:
                stats["skipped_sparse"] += 1
                continue

            # Prioritize owned stars and brightest quiet comparison stars up to max_stars
            tile_stars = []
            owned_count = 0
            for idx in in_tile:
                s = filtered[int(idx)]
                px, py = float(pxs[idx]), float(pys[idx])
                is_own = (own_x0 <= px < own_x1) and (own_y0 <= py < own_y1)
                if is_own:
                    owned_count += 1
                tile_stars.append((
                    0 if is_own else 1,
                    float(s["tmag"]),
                    [
                        int(s["tic_id"]),
                        round(float(s["ra"]) % 360.0, 6),
                        round(float(s["dec"]), 6),
                        round(float(s["tmag"]), 3),
                        round(float(s.get("r_star") or 1.0), 3),
                        int(round(float(s.get("teff") or 5700))),
                        round(float(s.get("contam") or 0.0), 4),
                        1 if is_own else 0,
                    ],
                ))
            if owned_count == 0:
                stats["skipped_sparse"] += 1
                continue

            tile_stars.sort(key=lambda item: (item[0], item[1]))
            compact_stars = [item[2] for item in tile_stars[:max_stars]]
            kept_owned = sum(row[7] for row in compact_stars)
            if kept_owned == 0 or len(compact_stars) < min_stars:
                stats["skipped_sparse"] += 1
                continue

            cra, cdec = wcs.pixel_to_world_values(0.5 * (x0 + x1), 0.5 * (y0 + y1))
            unit = dict(
                id=bid,
                sector=int(sector),
                camera=int(camera),
                ccd=int(ccd),
                part=str(part),
                x0=int(x0), x1=int(x1), y0=int(y0), y1=int(y1),
                ra=round(float(cra) % 360.0, 5),
                dec=round(float(cdec), 5),
                stars=compact_stars,
            )
            expanded = tess_work.expand_tess(unit)
            tiles.append(expanded)
            stats["kept"] += 1
            stats["total_owned_stars"] += kept_owned
            if limit and len(tiles) >= limit:
                return tiles, stats

    return tiles, stats


def build_from_json_inputs(
    inputs: list[Path],
    *,
    registry_path: Path = ROOT / "discovery_results" / "tess_campaign" / "tiles.csv",
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Validate and deduplicate pre-generated TESS tile JSON arrays against local registry."""
    done = load_completed_tiles(registry_path)
    seen_ids: set[str] = set()
    kept: list[dict] = []
    stats = dict(total_input=0, kept=0, skipped_duplicate=0, skipped_prior=0, skipped_invalid=0)
    for path in inputs:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON array in {path}")
        for entry in raw:
            stats["total_input"] += 1
            bid = str(entry.get("id", ""))
            if bid in seen_ids:
                stats["skipped_duplicate"] += 1
                continue
            if bid in done:
                stats["skipped_prior"] += 1
                continue
            try:
                compact = tess_work.compact_tess(entry)
                expanded = tess_work.expand_tess(compact)
            except (KeyError, TypeError, ValueError):
                stats["skipped_invalid"] += 1
                continue
            seen_ids.add(bid)
            kept.append(expanded)
            stats["kept"] += 1
            if limit and len(kept) >= limit:
                return kept, stats
    return kept, stats


def fetch_ccd_wcs(sector: int, camera: int, ccd: int, part: str = "") -> tuple[WCS, dict]:
    """Read only the FITS headers & cadence table of a static STScI S3 TESS cube."""
    from photometry_app.core.tess_pipeline import (
        _ByteRangeReader, _read_header_at, _round_fits, _wcs_from_row_or_header,
    )
    url = tess_work.cube_url(sector, camera, ccd, part)
    reader = _ByteRangeReader(url)
    hdr0, off1, _ = _read_header_at(reader, 0)
    hdr1, data1_off, _ = _read_header_at(reader, off1)
    n_planes, n_cad, nx, ny = int(hdr1["NAXIS1"]), int(hdr1["NAXIS2"]), int(hdr1["NAXIS3"]), int(hdr1["NAXIS4"])
    off2 = data1_off + _round_fits(n_planes * n_cad * nx * ny * 4)
    hdr2, data2_off, raw2 = _read_header_at(reader, off2)
    tbl_nbytes = _round_fits(int(hdr2["NAXIS1"]) * int(hdr2["NAXIS2"]) + int(hdr2.get("PCOUNT", 0)))
    raw2_data = reader.read_range(data2_off, tbl_nbytes)
    pstub = fits.PrimaryHDU().header.tostring().encode("ascii")
    pstub += b" " * (_round_fits(len(pstub)) - len(pstub))
    with fits.open(io.BytesIO(pstub + raw2 + raw2_data), memmap=False) as hdul:
        tbl = hdul[1].data
        names = set(tbl.columns.names)
        middle = len(tbl) // 2
        # The midpoint can fall in the downlink gap. Keep the original
        # projection whenever it exists, otherwise use the nearest valid row.
        if {"CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"} <= names:
            usable = np.logical_and.reduce([np.isfinite(tbl[k]) for k in
                                            ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2")])
            if not usable[middle] and usable.any():
                choices = np.flatnonzero(usable)
                middle = int(choices[np.argmin(abs(choices - middle))])
        wcs = _wcs_from_row_or_header(tbl[middle], names, hdr1)
    meta = dict(url=url, sector=sector, camera=camera, ccd=ccd, n_cadences=n_cad, nx=nx, ny=ny)
    return wcs, meta


def fetch_tic_stars_for_box(
    wcs: WCS,
    x_bounds: tuple[int, int],
    y_bounds: tuple[int, int],
    *,
    tmag_max: float = 16.0,
    max_contam: float = 2.5,
) -> list[dict]:
    """Query TIC v8.2 via VizieR ASU-TSV mirrors (CfA -> IDIA -> CDS) for one TESS CCD footprint."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    cra, cdec = wcs.pixel_to_world_values(cx, cy)
    cra, cdec = float(cra) % 360.0, float(cdec)
    corners_ra, corners_dec = wcs.pixel_to_world_values([x0, x0, x1, x1], [y0, y1, y0, y1])
    cosd = max(0.05, math.cos(math.radians(cdec)))
    rad_deg = max(
        math.hypot(((float(ra) - cra + 180.0) % 360.0 - 180.0) * cosd, float(dec) - cdec)
        for ra, dec in zip(corners_ra, corners_dec)
    ) + 0.15

    params = {
        "-source": "IV/39/tic82",
        "-c": f"{cra:.5f} {'+' if cdec >= 0 else ''}{cdec:.5f}",
        "-c.rd": f"{rad_deg:.4f}",
        "-out": "TIC,RAJ2000,DEJ2000,Tmag,Rad,Teff,Rcont",
        "Tmag": f"<={tmag_max:.2f}",
        "-out.max": "unlimited",
    }
    endpoints = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
        "https://vizier.idia.ac.za/viz-bin/asu-tsv",
        "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
    )
    last_err = None
    text = None
    for ep in endpoints:
        try:
            resp = requests.get(
                ep,
                params=params,
                headers={"User-Agent": "CAst-TESS-QueueBuilder/1.0"},
                timeout=(15, 90),
            )
            resp.raise_for_status()
            if "TIC\t" in resp.text:
                text = resp.text
                break
        except Exception as exc:
            last_err = exc
    if text is None:
        raise RuntimeError(f"TIC v8.2 query failed across mirrors: {last_err}")

    stars: list[dict] = []
    seen: set[int] = set()
    data_lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    # Skip header, units, and dashed separator lines (first 3 non-comment lines)
    start_idx = 0
    for i, line in enumerate(data_lines[:6]):
        if line.startswith("---"):
            start_idx = i + 1
            break
    for line in data_lines[start_idx:]:
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        tic = int(parts[0])
        if tic in seen or tic < 1:
            continue
        try:
            ra = float(parts[1]) % 360.0
            dec = float(parts[2])
            tmag = float(parts[3])
        except ValueError:
            continue
        if tmag > tmag_max:
            continue
        try:
            r_val = float(parts[4]) if len(parts) > 4 and parts[4] else 1.0
            r_star = r_val if math.isfinite(r_val) and 0.08 <= r_val <= 150.0 else 1.0
        except ValueError:
            r_star = 1.0
        try:
            t_val = float(parts[5]) if len(parts) > 5 and parts[5] else 5700.0
            teff = int(round(t_val)) if math.isfinite(t_val) and 2000 <= t_val <= 40000 else 5700
        except ValueError:
            teff = 5700
        try:
            c_val = float(parts[6]) if len(parts) > 6 and parts[6] else 0.0
            contam = c_val if math.isfinite(c_val) and 0.0 <= c_val <= 100.0 else 0.0
        except ValueError:
            contam = 0.0
        if contam > max_contam:
            continue
        seen.add(tic)
        stars.append(dict(tic_id=tic, ra=ra, dec=dec, tmag=tmag, r_star=r_star, teff=teff, contam=contam))
    return stars


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="*", type=Path, help="Input TESS tile JSON files (offline dedup mode)")
    ap.add_argument("--sector", type=int, default=None, help="Live S3 metadata mode: TESS sector number")
    ap.add_argument("--camera", type=int, default=4, help="TESS camera (1-4, default 4 = CVZ)")
    ap.add_argument("--ccd", type=int, default=1, help="TESS CCD (1-4)")
    ap.add_argument("--tile-size", type=int, default=None, help="Tile pixel size (16-64)")
    ap.add_argument("--overlap", type=int, default=6, help="Overlap pixels between adjacent tiles")
    ap.add_argument("--tmag-max", type=float, default=16.0, help="Faintest TESS magnitude to include")
    ap.add_argument("--max-contam", type=float, default=2.5, help="Max TIC contamination ratio")
    ap.add_argument("--subbox", type=str, default=None, help="Optional CCD pixel subbox x0,x1,y0,y1")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output deduplicated TESS queue JSON")
    ap.add_argument("--registry", type=Path, default=ROOT / "discovery_results" / "tess_campaign" / "tiles.csv")
    ap.add_argument("--limit", type=int, default=None, help="Maximum tiles to emit")
    args = ap.parse_args()
    if args.sector is not None:
        wcs, meta = fetch_ccd_wcs(args.sector, args.camera, args.ccd)
        if args.subbox:
            x0, x1, y0, y1 = [int(v) for v in args.subbox.split(",")]
            xb, yb = (x0, x1), (y0, y1)
        else:
            xb, yb = (SCIENCE_X_MIN, SCIENCE_X_MAX), (SCIENCE_Y_MIN, SCIENCE_Y_MAX)
        stars = fetch_tic_stars_for_box(wcs, xb, yb, tmag_max=args.tmag_max, max_contam=args.max_contam)
        done = load_completed_tiles(args.registry)
        tiles, stats = tile_ccd_catalog(
            sector=args.sector, camera=args.camera, ccd=args.ccd, wcs=wcs, catalog_stars=stars,
            tile_size=args.tile_size, overlap=args.overlap, tmag_max=args.tmag_max,
            max_contam=args.max_contam, x_bounds=xb, y_bounds=yb, completed_ids=done, limit=args.limit,
        )
        stats.update(meta=meta, tic_stars_queried=len(stars))
    elif args.inputs:
        tiles, stats = build_from_json_inputs(args.inputs, registry_path=args.registry, limit=args.limit)
    else:
        ap.error("Provide input JSON files or --sector")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tiles, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
