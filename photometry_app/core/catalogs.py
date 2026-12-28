from __future__ import annotations



from dataclasses import dataclass

from html import unescape

import json
import math
from pathlib import Path
import re
import threading
from typing import Callable, Sequence



from astroquery.exceptions import TableParseError
from astroquery.simbad import Simbad

from astroquery.vizier import Vizier, conf as vizier_conf

from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

from astropy.coordinates import SkyCoord

from astropy import units as u

import requests



from photometry_app.core.image_io import read_header
from photometry_app.core.models import CatalogStar, FieldCatalog, SolvedField
from photometry_app.core.service_mirrors import (
    FAILOVER_HTTP_STATUSES as _VIZIER_FAILOVER_HTTP_STATUSES,
    VIZIER_MIRROR_SERVERS as _VIZIER_MIRRORS,
    VIZIER_MIRRORS as _VIZIER_MIRROR_POOL,
    query_esa_gaia_dr3_cone,
    query_mast_panstarrs_cone,
    query_noirlab_des_dr1_cone,
    query_simbad_with_fallback,
    query_skymapper_dr4_cone,
    query_vizier_region_with_fallback,
)
from photometry_app.core.wcs import _raise_if_wcs_solve_cancelled, celestial_wcs, validate_wcs

_GAIA_DR3_VIZIER_COLUMNS = (
    "Source",
    "RA_ICRS",
    "DE_ICRS",
    "+Gmag",
    "Plx",
    "e_Plx",
    "pmRA",
    "pmDE",
    "BP-RP",
    "Name",
    "HIP",
    "HD",
    "HR",
    "TYC2",
    "TYC",
    "BD",
    "CD",
    "CPD",
    "SAO",
    "2MASS",
    "AllWISE",
)

_GAIA_TILE_MAX_RADIUS_DEG = 0.35
_GAIA_TILE_RADIUS_MARGIN = 1.12
_GAIA_TILE_MAX_COUNT = 64
_GAIA_TILE_MAX_SPLIT_DEPTH = 2
GAIA_COMPLETENESS_MAGNITUDE = 21.0
DEEP_STAR_OVERLAP_MAGNITUDE = 20.5
PANSTARRS_MIN_DEC_DEG = -30.0
PANSTARRS_COMPLETENESS_MAGNITUDE = 23.0
SKYMAPPER_COMPLETENESS_MAGNITUDE = 21.5
DES_COMPLETENESS_MAGNITUDE = 24.0
DES_STAR_CLASS_MIN = 0.5
DES_GALAXY_CLASS_MAX = DES_STAR_CLASS_MIN
PANSTARRS_EXTENDED_DELTA_MAG = 0.05
DEEP_GALAXY_DEFAULT_MAX_MAGNITUDE = 22.0
_MAX_DEEP_GALAXIES = 2000
DEEP_STAR_MATCH_RADIUS_ARCSEC = 1.5
_PANSTARRS_VIZIER_CATALOG = "II/349/ps1"
_SKYMAPPER_VIZIER_CATALOG = "II/379/smssdr4"
_DES_VIZIER_CATALOG = "II/357/des_dr1"
_PANSTARRS_VIZIER_COLUMNS = ("objID", "RAJ2000", "DEJ2000", "gmag", "rmag", "imag", "rKmag")
_SKYMAPPER_VIZIER_COLUMNS = ("ObjectId", "RAICRS", "DEICRS", "gPSF", "rPSF", "iPSF", "ClassStar")
_DES_VIZIER_COLUMNS = ("DES", "CoadID", "RAJ2000", "DEJ2000", "gmag", "rmag", "imag", "S/Gr")
_DEEP_CATALOG_LABELS = {
    "panstarrs": "Pan-STARRS DR1",
    "skymapper": "SkyMapper DR4",
    "des": "DES DR1",
}
_DEEP_CATALOG_COMPLETENESS = {
    "panstarrs": PANSTARRS_COMPLETENESS_MAGNITUDE,
    "skymapper": SKYMAPPER_COMPLETENESS_MAGNITUDE,
    "des": DES_COMPLETENESS_MAGNITUDE,
}


@dataclass(frozen=True, slots=True)
class GaiaTileOptions:
    max_radius_deg: float = _GAIA_TILE_MAX_RADIUS_DEG
    radius_margin: float = _GAIA_TILE_RADIUS_MARGIN
    max_count: int = _GAIA_TILE_MAX_COUNT
    max_split_depth: int = _GAIA_TILE_MAX_SPLIT_DEPTH

    def cache_token(self) -> str:
        return (
            f"r{float(self.max_radius_deg):.2f}"
            f"-m{float(self.radius_margin):.2f}"
            f"-n{max(1, int(self.max_count))}"
            f"-d{max(0, int(self.max_split_depth))}"
        )


DEFAULT_GAIA_TILE_OPTIONS = GaiaTileOptions()


def deep_star_catalogs_for_declination(dec_deg: float) -> tuple[str, ...]:
    if float(dec_deg) >= PANSTARRS_MIN_DEC_DEG:
        return ("panstarrs",)
    return ("des", "skymapper")


def deep_star_catalog_for_declination(dec_deg: float) -> str:
    return deep_star_catalogs_for_declination(dec_deg)[0]


def _deep_catalog_label(catalog_key: str) -> str:
    return _DEEP_CATALOG_LABELS.get(str(catalog_key), str(catalog_key))


def _faintest_star_magnitude(stars: Sequence[CatalogStar]) -> float | None:
    magnitudes = [
        float(star.magnitude)
        for star in stars
        if star.magnitude is not None and math.isfinite(float(star.magnitude))
    ]
    return max(magnitudes) if magnitudes else None


def _merge_magnitude_limit_stars(
    gaia_stars: Sequence[CatalogStar],
    deep_stars: Sequence[CatalogStar],
    *,
    match_radius_arcsec: float = DEEP_STAR_MATCH_RADIUS_ARCSEC,
) -> list[CatalogStar]:
    if not deep_stars:
        return list(gaia_stars)
    if not gaia_stars:
        return list(deep_stars)
    gaia_coords = SkyCoord(
        ra=[star.ra_deg for star in gaia_stars] * u.deg,
        dec=[star.dec_deg for star in gaia_stars] * u.deg,
    )
    deep_coords = SkyCoord(
        ra=[star.ra_deg for star in deep_stars] * u.deg,
        dec=[star.dec_deg for star in deep_stars] * u.deg,
    )
    _index, separations, _ = deep_coords.match_to_catalog_sky(gaia_coords)
    merged = list(gaia_stars)
    for star, separation in zip(deep_stars, separations):
        if float(separation.to(u.arcsec).value) > float(match_radius_arcsec):
            merged.append(star)
    return merged


def _resolved_gaia_tile_options(options: GaiaTileOptions | None) -> GaiaTileOptions:
    return DEFAULT_GAIA_TILE_OPTIONS if options is None else options


@dataclass(frozen=True, slots=True)
class _GaiaQueryTile:
    center: SkyCoord
    radius_deg: float
    x0: float
    y0: float
    x1: float
    y1: float
    depth: int = 0


def gaia_field_needs_tiles(
    solved_field: SolvedField,
    options: GaiaTileOptions | None = None,
) -> bool:
    tile_options = _resolved_gaia_tile_options(options)
    return float(solved_field.radius_deg) > float(tile_options.max_radius_deg)


def capped_solved_field(solved_field: SolvedField, max_radius_deg: float) -> SolvedField:
    """Shrink *solved_field* to one Gaia cone for a WCS spot-check only.

    Science catalogs (Differential Photometry, HR Diagram, Sky Explorer, Distance
    Map, Transient Finder, Asteroid/Comet) must keep the true image radius and
    tile Gaia when the field is wider than one VizieR cone.
    """
    field_radius = max(1.0e-6, float(solved_field.radius_deg))
    capped_radius = min(field_radius, max(1.0e-6, float(max_radius_deg)))
    if capped_radius >= field_radius - 1e-12:
        return solved_field
    return SolvedField(
        center_ra_deg=float(solved_field.center_ra_deg),
        center_dec_deg=float(solved_field.center_dec_deg),
        radius_deg=capped_radius,
        width=solved_field.width,
        height=solved_field.height,
        wcs_path=solved_field.wcs_path,
    )


def _gaia_row_limit_progress_suffix(
    solved_field: SolvedField,
    row_limit: int | None,
    options: GaiaTileOptions | None = None,
) -> str:
    if row_limit is None:
        return ""
    if gaia_field_needs_tiles(solved_field, options):
        return f", up to {int(row_limit)} row(s) per tile"
    return f", capped at {int(row_limit)} row(s)"


def build_gaia_query_tiles(
    solved_field: SolvedField,
    options: GaiaTileOptions | None = None,
) -> list[_GaiaQueryTile]:
    tile_options = _resolved_gaia_tile_options(options)
    radius_deg = max(1.0e-6, float(solved_field.radius_deg))
    width = max(0, int(solved_field.width or 0))
    height = max(0, int(solved_field.height or 0))
    field_center = SkyCoord(solved_field.center_ra_deg * u.deg, solved_field.center_dec_deg * u.deg)
    if not gaia_field_needs_tiles(solved_field, tile_options):
        return [
            _GaiaQueryTile(
                center=field_center,
                radius_deg=radius_deg,
                x0=0.0,
                y0=0.0,
                x1=float(width or 1),
                y1=float(height or 1),
            )
        ]

    nx, ny = _gaia_tile_grid_counts(width, height, radius_deg, tile_options)
    wcs = _solved_field_celestial_wcs(solved_field)
    tiles: list[_GaiaQueryTile] = []
    for row in range(ny):
        for column in range(nx):
            tiles.append(
                _gaia_query_tile_from_grid(
                    column,
                    row,
                    nx=nx,
                    ny=ny,
                    width=width,
                    height=height,
                    field_radius_deg=radius_deg,
                    field_center=field_center,
                    wcs=wcs,
                    options=tile_options,
                )
            )
    return tiles


def _gaia_tile_grid_counts(
    width: int,
    height: int,
    radius_deg: float,
    options: GaiaTileOptions | None = None,
) -> tuple[int, int]:
    tile_options = _resolved_gaia_tile_options(options)
    tile_span_deg = float(tile_options.max_radius_deg) * math.sqrt(2.0)
    max_count = max(1, int(tile_options.max_count))
    if width <= 0 or height <= 0:
        count = max(1, math.ceil((2.0 * radius_deg) / tile_span_deg))
        return count, count
    diagonal_px = math.hypot(width, height)
    width_deg = 2.0 * radius_deg * width / diagonal_px
    height_deg = 2.0 * radius_deg * height / diagonal_px
    nx = max(1, math.ceil(width_deg / tile_span_deg))
    ny = max(1, math.ceil(height_deg / tile_span_deg))
    while nx * ny > max_count:
        if nx >= ny and nx > 1:
            nx -= 1
        elif ny > 1:
            ny -= 1
        else:
            break
    return nx, ny


def _solved_field_celestial_wcs(solved_field: SolvedField):
    try:
        wcs_path = Path(solved_field.wcs_path)
        if not wcs_path.exists():
            return None
        header = read_header(wcs_path)
        valid, _reasons = validate_wcs(header, wcs_path)
        if not valid:
            return None
        wcs = celestial_wcs(header)
        width = int(solved_field.width or 0)
        height = int(solved_field.height or 0)
        if width > 0 and height > 0:
            center = wcs.pixel_to_world(width / 2.0, height / 2.0)
            field_center = SkyCoord(
                float(solved_field.center_ra_deg) * u.deg,
                float(solved_field.center_dec_deg) * u.deg,
                frame="icrs",
            )
            separation_deg = float(center.separation(field_center).deg)
            agree_limit = max(0.5, float(solved_field.radius_deg) * 0.75)
            if separation_deg > agree_limit:
                return None
        return wcs
    except Exception:
        return None


def _gaia_query_tile_from_grid(
    column: int,
    row: int,
    *,
    nx: int,
    ny: int,
    width: int,
    height: int,
    field_radius_deg: float,
    field_center: SkyCoord,
    wcs,
    depth: int = 0,
    x0: float | None = None,
    y0: float | None = None,
    x1: float | None = None,
    y1: float | None = None,
    options: GaiaTileOptions | None = None,
) -> _GaiaQueryTile:
    tile_options = _resolved_gaia_tile_options(options)
    radius_margin = float(tile_options.radius_margin)
    if width > 0 and height > 0 and (x0 is None or y0 is None or x1 is None or y1 is None):
        x0 = column * width / nx
        x1 = (column + 1) * width / nx
        y0 = row * height / ny
        y1 = (row + 1) * height / ny
    if width > 0 and height > 0 and x0 is not None and y0 is not None and x1 is not None and y1 is not None:
        if wcs is not None:
            center_x = (float(x0) + float(x1)) / 2.0
            center_y = (float(y0) + float(y1)) / 2.0
            ra_deg, dec_deg = wcs.pixel_to_world_values(center_x, center_y)
            center = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg)
            radius_deg = 0.0
            for corner_x, corner_y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                corner_ra, corner_dec = wcs.pixel_to_world_values(float(corner_x), float(corner_y))
                radius_deg = max(
                    radius_deg,
                    float(center.separation(SkyCoord(float(corner_ra) * u.deg, float(corner_dec) * u.deg)).deg),
                )
            return _GaiaQueryTile(
                center=center,
                radius_deg=max(0.02, radius_deg) * radius_margin,
                x0=float(x0),
                y0=float(y0),
                x1=float(x1),
                y1=float(y1),
                depth=depth,
            )
        diagonal_px = math.hypot(width, height)
        width_deg = 2.0 * field_radius_deg * width / diagonal_px
        height_deg = 2.0 * field_radius_deg * height / diagonal_px
        tile_width_deg = abs(float(x1) - float(x0)) / width * width_deg
        tile_height_deg = abs(float(y1) - float(y0)) / height * height_deg
        offset_ra = (((float(x0) + float(x1)) / 2.0) / width - 0.5) * width_deg
        offset_dec = (((float(y0) + float(y1)) / 2.0) / height - 0.5) * height_deg
        center = field_center.spherical_offsets_by(offset_ra * u.deg, offset_dec * u.deg)
        return _GaiaQueryTile(
            center=center,
            radius_deg=max(0.02, 0.5 * math.hypot(tile_width_deg, tile_height_deg)) * radius_margin,
            x0=float(x0),
            y0=float(y0),
            x1=float(x1),
            y1=float(y1),
            depth=depth,
        )

    diagonal_px = math.hypot(max(width, 1), max(height, 1))
    width_deg = 2.0 * field_radius_deg * max(width, 1) / diagonal_px
    height_deg = 2.0 * field_radius_deg * max(height, 1) / diagonal_px
    tile_width_deg = width_deg / nx
    tile_height_deg = height_deg / ny
    offset_ra = ((column + 0.5) - (nx / 2.0)) * tile_width_deg
    offset_dec = ((row + 0.5) - (ny / 2.0)) * tile_height_deg
    center = field_center.spherical_offsets_by(offset_ra * u.deg, offset_dec * u.deg)
    return _GaiaQueryTile(
        center=center,
        radius_deg=max(0.02, 0.5 * math.hypot(tile_width_deg, tile_height_deg)) * radius_margin,
        x0=float(x0 if x0 is not None else column),
        y0=float(y0 if y0 is not None else row),
        x1=float(x1 if x1 is not None else column + 1),
        y1=float(y1 if y1 is not None else row + 1),
        depth=depth,
    )


def _subdivide_gaia_query_tile(
    tile: _GaiaQueryTile,
    solved_field: SolvedField,
    options: GaiaTileOptions | None = None,
) -> list[_GaiaQueryTile]:
    mid_x = (tile.x0 + tile.x1) / 2.0
    mid_y = (tile.y0 + tile.y1) / 2.0
    width = max(0, int(solved_field.width or 0))
    height = max(0, int(solved_field.height or 0))
    field_center = SkyCoord(solved_field.center_ra_deg * u.deg, solved_field.center_dec_deg * u.deg)
    wcs = _solved_field_celestial_wcs(solved_field)
    rects = (
        (tile.x0, tile.y0, mid_x, mid_y),
        (mid_x, tile.y0, tile.x1, mid_y),
        (tile.x0, mid_y, mid_x, tile.y1),
        (mid_x, mid_y, tile.x1, tile.y1),
    )
    return [
        _gaia_query_tile_from_grid(
            0,
            0,
            nx=1,
            ny=1,
            width=width,
            height=height,
            field_radius_deg=float(solved_field.radius_deg),
            field_center=field_center,
            wcs=wcs,
            depth=tile.depth + 1,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            options=options,
        )
        for x0, y0, x1, y1 in rects
    ]


@dataclass(frozen=True)

class LiteraturePeriodResult:

    period_days: float | None = None

    eclipse_duration_hours: float | None = None

    source: str = ""

    epoch_hjd: float | None = None





@dataclass(frozen=True)

class CatalogTargetDetails:

    main_id: str | None = None

    object_type: str | None = None

    spectral_type: str | None = None

    visual_magnitude: float | None = None

    source: str = ""





@dataclass(frozen=True)

class CatalogTargetAtCoordinate:

    main_id: str

    object_type: str | None = None

    ra_deg: float = 0.0

    dec_deg: float = 0.0

    separation_arcsec: float | None = None

    spectral_type: str | None = None

    visual_magnitude: float | None = None

    source: str = "SIMBAD"





class CatalogService:

    def __init__(self, cache_dir: Path) -> None:

        self._cache_dir = cache_dir

        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._preferred_vizier_server = _VIZIER_MIRROR_POOL.preferred(vizier_conf.server)
        self._last_gaia_source = self._preferred_vizier_server



    def query_field_catalog(

        self,

        solved_field: SolvedField,

        *,

        include_gaia: bool = True,

        include_variable_stars: bool = True,

        include_exoplanets: bool = True,

        gaia_max_magnitude: float | None = None,

        gaia_row_cap: int | None = None,

        variable_star_max_magnitude: float | None = None,

        exoplanet_max_magnitude: float | None = None,

        aavso_chart_id: str | None = None,

        gaia_tile_options: GaiaTileOptions | None = None,

        progress_callback: Callable[[str], None] | None = None,

    ) -> FieldCatalog:

        from photometry_app.core.standard_magnitude import (
            catalog_has_band_magnitudes,
            catalog_needs_comparison_identifiers,
            enrich_gaia_stars_with_standard_catalogs,
        )

        cache_path = self._cache_dir / self._field_catalog_cache_key(
            solved_field,
            include_gaia=include_gaia,
            include_variable_stars=include_variable_stars,
            include_exoplanets=include_exoplanets,
            gaia_max_magnitude=gaia_max_magnitude,
            gaia_row_cap=gaia_row_cap,
            variable_star_max_magnitude=variable_star_max_magnitude,
            exoplanet_max_magnitude=exoplanet_max_magnitude,
            gaia_tile_options=gaia_tile_options,
            aavso_chart_id=aavso_chart_id,
        )

        if cache_path.exists():

            try:

                cached_catalog = self._load_cache(cache_path)

                needs_variable_refresh = include_variable_stars and _needs_variable_catalog_refresh(cached_catalog)
                if not needs_variable_refresh:
                    if include_gaia and cached_catalog.gaia_stars and (
                        not catalog_has_band_magnitudes(cached_catalog.gaia_stars)
                        or catalog_needs_comparison_identifiers(cached_catalog.gaia_stars)
                    ):
                        enrich_notes = enrich_gaia_stars_with_standard_catalogs(
                            cached_catalog.gaia_stars,
                            solved_field,
                            aavso_chart_id=aavso_chart_id,
                            mag_limit=gaia_max_magnitude,
                            progress_callback=progress_callback,
                        )
                        self._store_cache(cache_path, cached_catalog)
                        if progress_callback is not None:
                            chart_id = enrich_notes.get("vsp_chart_id")
                            chart_note = f" VSP chart {chart_id}." if chart_id else ""
                            progress_callback(
                                f"Loaded cached field catalog and refreshed band magnitudes: "
                                f"{self._catalog_summary(cached_catalog)}.{chart_note}"
                            )
                    elif progress_callback is not None:
                        progress_callback(f"Loaded cached field catalog: {self._catalog_summary(cached_catalog)}.")
                    return cached_catalog

            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):

                cache_path.unlink(missing_ok=True)



        gaia_stars: list[CatalogStar] = []
        if include_gaia:
            if progress_callback is not None:
                gaia_message = (
                    f"Querying Gaia DR3 for the field at RA {solved_field.center_ra_deg:.5f} deg, "
                    f"Dec {solved_field.center_dec_deg:.5f} deg, radius {solved_field.radius_deg:.4f} deg"
                )
                if gaia_max_magnitude is not None:
                    gaia_message += f", G <= {float(gaia_max_magnitude):.1f}"
                if gaia_row_cap is not None:
                    if gaia_field_needs_tiles(solved_field, gaia_tile_options):
                        gaia_message += f", up to {int(gaia_row_cap)} row(s) per tile"
                    else:
                        gaia_message += f", capped at {int(gaia_row_cap)} row(s)"
                progress_callback(f"{gaia_message}.")
            gaia_stars = self._query_gaia_field(
                solved_field,
                maximum_magnitude=gaia_max_magnitude,
                row_limit=gaia_row_cap,
                progress_callback=progress_callback,
                query_label="Gaia DR3",
                tile_options=gaia_tile_options,
            )
            if progress_callback is not None:
                progress_callback(f"Gaia DR3 lookup complete: {len(gaia_stars)} star(s) returned via {self._last_gaia_source}.")
            enrich_notes = enrich_gaia_stars_with_standard_catalogs(
                gaia_stars,
                solved_field,
                aavso_chart_id=aavso_chart_id,
                mag_limit=gaia_max_magnitude,
                progress_callback=progress_callback,
            )
            chart_id = enrich_notes.get("vsp_chart_id")
            if progress_callback is not None and chart_id and not str(aavso_chart_id or "").strip():
                progress_callback(
                    f"AAVSO VSP returned chart {chart_id}; set Settings → AAVSO Sequence/Chart ID to reuse it."
                )

        variable_stars: list[CatalogStar] = []
        if include_variable_stars:
            if progress_callback is not None:
                variable_message = "Querying VSX for known variable stars in the same field"
                if variable_star_max_magnitude is not None:
                    variable_message += f", max mag <= {float(variable_star_max_magnitude):.1f}"
                progress_callback(f"{variable_message}.")
            vsx_query = self._query_vsx
            if variable_star_max_magnitude is not None:
                vsx_query = lambda center, radius: self._query_vsx_filtered(
                    center,
                    radius,
                    maximum_magnitude=variable_star_max_magnitude,
                )
            variable_stars = self._query_vizier_with_alternate_centers(
                solved_field,
                vsx_query,
                "VSX",
                progress_callback=progress_callback,
            )
            if progress_callback is not None:
                progress_callback(f"VSX lookup complete: {len(variable_stars)} variable star(s) returned via {self._preferred_vizier_server}.")

        exoplanets: list[CatalogStar] = []
        if include_exoplanets:
            if progress_callback is not None:
                progress_callback("Querying the NASA Exoplanet Archive for host stars in the same field.")
            center = SkyCoord(solved_field.center_ra_deg * u.deg, solved_field.center_dec_deg * u.deg)
            radius = solved_field.radius_deg * u.deg
            exoplanets = self._query_exoplanets(center, radius)
            if exoplanet_max_magnitude is not None:
                exoplanets = _filter_catalog_stars_by_maximum_magnitude(exoplanets, exoplanet_max_magnitude)
            if progress_callback is not None:
                progress_callback(f"Exoplanet lookup complete: {len(exoplanets)} host entry/entries returned.")

        catalog = FieldCatalog(

            center_ra_deg=solved_field.center_ra_deg,

            center_dec_deg=solved_field.center_dec_deg,

            radius_deg=solved_field.radius_deg,

            gaia_stars=gaia_stars,

            variable_stars=variable_stars,

            exoplanets=exoplanets,

        )

        self._store_cache(cache_path, catalog)

        if progress_callback is not None:

            progress_callback(f"Catalog lookup complete: {self._catalog_summary(catalog)} cached.")

        return catalog



    def query_gaia_stars(

        self,

        solved_field: SolvedField,

        progress_callback: Callable[[str], None] | None = None,

    ) -> list[CatalogStar]:

        cache_path = self._cache_dir / self._cache_key(solved_field)

        if cache_path.exists():

            try:

                cached_catalog = self._load_cache(cache_path)

                if cached_catalog.gaia_stars:

                    if progress_callback is not None:

                        progress_callback(

                            "Loaded cached Gaia field stars: "

                            f"{len(cached_catalog.gaia_stars)} source(s) for the current solved field."

                        )

                    return list(cached_catalog.gaia_stars)

            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):

                cache_path.unlink(missing_ok=True)



        center = SkyCoord(solved_field.center_ra_deg * u.deg, solved_field.center_dec_deg * u.deg)

        radius = solved_field.radius_deg * u.deg

        if progress_callback is not None:

            progress_callback(

                f"Querying Gaia DR3 for the asteroid/comet field at RA {solved_field.center_ra_deg:.5f} deg, "

                f"Dec {solved_field.center_dec_deg:.5f} deg, radius {solved_field.radius_deg:.4f} deg."

            )

        gaia_stars = self._query_gaia_field(
            solved_field,
            progress_callback=progress_callback,
            query_label="Gaia DR3",
        )

        partial_catalog = FieldCatalog(

            center_ra_deg=solved_field.center_ra_deg,

            center_dec_deg=solved_field.center_dec_deg,

            radius_deg=solved_field.radius_deg,

            gaia_stars=gaia_stars,

        )

        self._store_cache(cache_path, partial_catalog)

        if progress_callback is not None:

            progress_callback(f"Gaia DR3 lookup complete: {len(gaia_stars)} star(s) returned for visible-limit estimation.")

        return gaia_stars



    def query_gaia_stars_limited(

        self,

        solved_field: SolvedField,

        maximum_magnitude: float,

        row_limit: int | None = None,

        progress_callback: Callable[[str], None] | None = None,

        *,

        progress_label: str = "transient-veto field",

        cancel_event: threading.Event | None = None,

    ) -> list[CatalogStar]:

        magnitude_limit = max(-5.0, min(30.0, float(maximum_magnitude)))

        normalized_row_limit = None if row_limit is None else max(1, int(row_limit))

        label = str(progress_label or "transient-veto field").strip() or "transient-veto field"

        cache_path = self._cache_dir / self._gaia_filtered_cache_key(
            solved_field,
            maximum_magnitude=magnitude_limit,
            row_limit=normalized_row_limit,
        )

        if cache_path.exists():

            try:

                cached_catalog = self._load_cache(cache_path)

                if progress_callback is not None:

                    progress_callback(

                        f"Loaded cached Gaia {label} stars: "

                        f"{len(cached_catalog.gaia_stars)} source(s) at G <= {magnitude_limit:.1f}"
                        f"{'' if normalized_row_limit is None else f' with a {normalized_row_limit}-row cap'}"
                        "."

                    )

                return list(cached_catalog.gaia_stars)

            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):

                cache_path.unlink(missing_ok=True)



        if progress_callback is not None:

            progress_callback(

                f"Querying Gaia DR3 for the {label} at RA {solved_field.center_ra_deg:.5f} deg, "

                f"Dec {solved_field.center_dec_deg:.5f} deg, radius {solved_field.radius_deg:.4f} deg, "

                f"G <= {magnitude_limit:.1f}"
                f"{_gaia_row_limit_progress_suffix(solved_field, normalized_row_limit)}"
                "."

            )

        gaia_stars = self._query_gaia_field(
            solved_field,
            maximum_magnitude=magnitude_limit,
            row_limit=normalized_row_limit,
            progress_callback=progress_callback,
            query_label="Gaia DR3",
            cancel_event=cancel_event,
        )

        partial_catalog = FieldCatalog(

            center_ra_deg=solved_field.center_ra_deg,

            center_dec_deg=solved_field.center_dec_deg,

            radius_deg=solved_field.radius_deg,

            gaia_stars=gaia_stars,

        )

        self._store_cache(cache_path, partial_catalog)

        if progress_callback is not None:

            progress_callback(

                f"Gaia DR3 {label} lookup complete: {len(gaia_stars)} star(s) returned at G <= {magnitude_limit:.1f}."

            )

        return gaia_stars

    def query_magnitude_limit_stars(
        self,
        solved_field: SolvedField,
        *,
        start_magnitude: float = -5.0,
        max_magnitude: float = 21.0,
        progress_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[CatalogStar]:
        start_value = max(-5.0, min(30.0, float(start_magnitude)))
        max_value = max(-5.0, min(30.0, float(max_magnitude)))
        if start_value > max_value:
            start_value, max_value = max_value, start_value
        cache_path = self._cache_dir / self._magnitude_limit_cache_key(
            solved_field,
            start_magnitude=start_value,
            max_magnitude=max_value,
        )
        if cache_path.exists():
            try:
                cached_catalog = self._load_cache(cache_path)
                if progress_callback is not None:
                    progress_callback(
                        f"Loaded cached magnitude-limit stars: {len(cached_catalog.gaia_stars)} source(s) "
                        f"from {start_value:.1f} to {max_value:.1f} mag."
                    )
                return list(cached_catalog.gaia_stars)
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                cache_path.unlink(missing_ok=True)

        merged: list[CatalogStar] = []
        gaia_cutoff = min(max_value, GAIA_COMPLETENESS_MAGNITUDE + 0.5)
        if start_value <= gaia_cutoff:
            if progress_callback is not None:
                progress_callback(
                    f"Querying Gaia DR3 for magnitude-limit stars at G <= {gaia_cutoff:.1f}."
                )
            gaia_stars = [
                star
                for star in self.query_gaia_stars_limited(
                    solved_field,
                    gaia_cutoff,
                    progress_callback=progress_callback,
                    progress_label="magnitude-limit field",
                    cancel_event=cancel_event,
                )
                if star.magnitude is not None
                and math.isfinite(float(star.magnitude))
                and start_value <= float(star.magnitude) <= max_value
            ]
            merged.extend(gaia_stars)

        if max_value > DEEP_STAR_OVERLAP_MAGNITUDE:
            deep_min = max(start_value, DEEP_STAR_OVERLAP_MAGNITUDE)
            catalog_keys = deep_star_catalogs_for_declination(solved_field.center_dec_deg)
            used_catalog_key: str | None = None
            for catalog_index, catalog_key in enumerate(catalog_keys):
                catalog_label = _deep_catalog_label(catalog_key)
                if progress_callback is not None:
                    progress_callback(
                        f"Querying {catalog_label} for stars fainter than Gaia "
                        f"({deep_min:.1f} to {max_value:.1f} mag)."
                    )
                try:
                    deep_stars = self._query_deep_field_stars(
                        solved_field,
                        catalog_key=catalog_key,
                        min_magnitude=deep_min,
                        max_magnitude=max_value,
                        progress_callback=progress_callback,
                        cancel_event=cancel_event,
                    )
                except Exception as exc:
                    if catalog_index >= len(catalog_keys) - 1:
                        raise
                    if progress_callback is not None:
                        progress_callback(
                            f"{catalog_label} lookup failed ({summarize_catalog_service_error(exc)}); "
                            f"trying {_deep_catalog_label(catalog_keys[catalog_index + 1])}."
                        )
                    continue
                unique_before = len(merged)
                merged = _merge_magnitude_limit_stars(merged, deep_stars)
                added = len(merged) - unique_before
                faintest_deep = _faintest_star_magnitude(deep_stars)
                if deep_stars:
                    used_catalog_key = catalog_key
                if progress_callback is not None:
                    if not deep_stars:
                        progress_callback(
                            f"{catalog_label} returned no stars from {deep_min:.1f} to {max_value:.1f} mag."
                        )
                    else:
                        faintest_text = (
                            f"; faintest r = {faintest_deep:.1f}" if faintest_deep is not None else ""
                        )
                        progress_callback(
                            f"{catalog_label} returned {len(deep_stars)} star(s){faintest_text}; "
                            f"added {added} new source(s) after matching Gaia."
                        )
                if catalog_key == "des" and deep_stars:
                    break
        else:
            used_catalog_key = None

        partial_catalog = FieldCatalog(
            center_ra_deg=solved_field.center_ra_deg,
            center_dec_deg=solved_field.center_dec_deg,
            radius_deg=solved_field.radius_deg,
            gaia_stars=merged,
        )
        self._store_cache(cache_path, partial_catalog)
        faintest_catalog = _faintest_star_magnitude(merged)
        if progress_callback is not None:
            progress_callback(
                f"Magnitude-limit catalog lookup complete: {len(merged)} star(s) from "
                f"{start_value:.1f} to {max_value:.1f} mag."
            )
            if faintest_catalog is not None and float(max_value) > float(faintest_catalog) + 0.25:
                catalog_key = used_catalog_key or deep_star_catalog_for_declination(solved_field.center_dec_deg)
                catalog_label = _deep_catalog_label(catalog_key)
                completeness = _DEEP_CATALOG_COMPLETENESS.get(catalog_key)
                completeness_text = (
                    f"{catalog_label} typically reaches about {float(completeness):.1f} mag"
                    if completeness is not None
                    else catalog_label
                )
                progress_callback(
                    f"Catalog limit: no catalog stars fainter than {faintest_catalog:.1f} mag were found in this field "
                    f"({completeness_text}; requested {max_value:.1f}). "
                    "Stars you can still see in the image are below this catalog's completeness."
                )
        return merged

    def _query_deep_field_stars(
        self,
        solved_field: SolvedField,
        *,
        catalog_key: str,
        min_magnitude: float,
        max_magnitude: float,
        progress_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[CatalogStar]:
        query_label = _deep_catalog_label(catalog_key)
        return self._query_tiled_catalog_field(
            solved_field,
            lambda center, radius: self._query_deep_catalog_filtered(
                center,
                radius,
                catalog_key=catalog_key,
                min_magnitude=min_magnitude,
                max_magnitude=max_magnitude,
            ),
            query_label,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    def _query_tiled_catalog_field(
        self,
        solved_field: SolvedField,
        query_function: Callable[[SkyCoord, u.Quantity], list[CatalogStar]],
        query_label: str,
        *,
        progress_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[CatalogStar]:
        tiles = build_gaia_query_tiles(solved_field)
        if len(tiles) <= 1:
            _raise_if_wcs_solve_cancelled(cancel_event)
            return self._query_vizier_with_alternate_centers(
                solved_field,
                query_function,
                query_label,
                progress_callback=progress_callback,
            )
        if progress_callback is not None:
            progress_callback(f"Wide field: querying {query_label} in {len(tiles)} tiles.")
        merged: dict[str, CatalogStar] = {}
        pending = list(tiles)
        completed = 0
        planned = len(tiles)
        while pending:
            _raise_if_wcs_solve_cancelled(cancel_event)
            tile = pending.pop(0)
            completed += 1
            if progress_callback is not None:
                progress_callback(
                    f"{query_label} tile {completed}/{planned} "
                    f"(RA {tile.center.ra.deg:.5f} deg, Dec {tile.center.dec.deg:.5f} deg, "
                    f"radius {tile.radius_deg:.4f} deg)."
                )
            for star in query_function(tile.center, tile.radius_deg * u.deg):
                merged.setdefault(f"{star.catalog}:{star.source_id}", star)
        return list(merged.values())

    def _query_deep_catalog_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        catalog_key: str,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if catalog_key == "des":
            return self._query_des_filtered(center, radius, min_magnitude=min_magnitude, max_magnitude=max_magnitude)
        if catalog_key == "skymapper":
            return self._query_skymapper_filtered(center, radius, min_magnitude=min_magnitude, max_magnitude=max_magnitude)
        return self._query_panstarrs_filtered(center, radius, min_magnitude=min_magnitude, max_magnitude=max_magnitude)

    def _query_panstarrs_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        stars: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _PANSTARRS_VIZIER_CATALOG,
                    columns=list(_PANSTARRS_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={"rmag": f"{float(min_magnitude):.3f}..{float(max_magnitude):.3f}"},
                )
                stars = self._panstarrs_stars_from_tables(tables, min_magnitude=min_magnitude, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if stars:
            return stars
        try:
            mast_rows = query_mast_panstarrs_cone(
                center,
                radius,
                min_magnitude=min_magnitude,
                max_magnitude=max_magnitude,
            )
            if mast_rows:
                return self._panstarrs_stars_from_tables([mast_rows], min_magnitude=min_magnitude, max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _query_skymapper_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        stars: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _SKYMAPPER_VIZIER_CATALOG,
                    columns=list(_SKYMAPPER_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={"rPSF": f"{float(min_magnitude):.3f}..{float(max_magnitude):.3f}"},
                )
                stars = self._skymapper_stars_from_tables(tables, min_magnitude=min_magnitude, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if stars:
            return stars
        try:
            sm_rows = query_skymapper_dr4_cone(
                center,
                radius,
                min_magnitude=min_magnitude,
                max_magnitude=max_magnitude,
            )
            if sm_rows:
                return self._skymapper_stars_from_tables([sm_rows], min_magnitude=min_magnitude, max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _query_des_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        stars: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _DES_VIZIER_CATALOG,
                    columns=list(_DES_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={"rmag": f"{float(min_magnitude):.3f}..{float(max_magnitude):.3f}"},
                )
                stars = self._des_stars_from_tables(tables, min_magnitude=min_magnitude, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if stars:
            return stars
        try:
            des_rows = query_noirlab_des_dr1_cone(
                center,
                radius,
                min_magnitude=min_magnitude,
                max_magnitude=max_magnitude,
            )
            if des_rows:
                return self._des_stars_from_tables([des_rows], min_magnitude=min_magnitude, max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _panstarrs_stars_from_tables(
        self,
        tables: object,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        stars: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rmag"))
            if magnitude is None or not (min_magnitude <= float(magnitude) <= max_magnitude):
                continue
            kron_magnitude = _as_float(_row_value(row, "rKmag"))
            if kron_magnitude is not None and (float(magnitude) - float(kron_magnitude)) >= PANSTARRS_EXTENDED_DELTA_MAG:
                continue
            ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "objID") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            g_mag = _as_float(_row_value(row, "gmag"))
            i_mag = _as_float(_row_value(row, "imag"))
            stars.append(
                CatalogStar(
                    catalog="panstarrs-dr1",
                    source_id=source_id,
                    name=f"PS1 {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    metadata={
                        "preferred_display_name": f"PS1 {source_id}",
                        "magnitude_band": "r",
                        "magnitude_system": "PS1",
                        "g_mag": g_mag,
                        "i_mag": i_mag,
                    },
                )
            )
        return stars

    def _skymapper_stars_from_tables(
        self,
        tables: object,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        stars: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rPSF", _row_value(row, "r_psf")))
            if magnitude is not None and not math.isfinite(float(magnitude)):
                magnitude = None
            band = "r"
            if magnitude is None:
                magnitude = _as_float(_row_value(row, "gPSF", _row_value(row, "g_psf")))
                band = "g"
            if magnitude is None or not math.isfinite(float(magnitude)):
                continue
            if not (min_magnitude <= float(magnitude) <= max_magnitude):
                continue
            class_star = _as_float(_row_value(row, "ClassStar"))
            if class_star is not None and math.isfinite(float(class_star)) and float(class_star) < DES_STAR_CLASS_MIN:
                continue
            ra_deg = _as_float(_row_value(row, "RAICRS", _row_value(row, "RAJ2000")))
            if ra_deg is None:
                ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEICRS"))
            if dec_deg is None:
                dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "ObjectId") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            stars.append(
                CatalogStar(
                    catalog="skymapper-dr4",
                    source_id=source_id,
                    name=f"SMSS {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    metadata={
                        "preferred_display_name": f"SMSS {source_id}",
                        "magnitude_band": band,
                        "magnitude_system": "SkyMapper",
                    },
                )
            )
        return stars

    def _des_stars_from_tables(
        self,
        tables: object,
        *,
        min_magnitude: float,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        stars: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rmag"))
            if magnitude is None or not math.isfinite(float(magnitude)):
                continue
            if not (min_magnitude <= float(magnitude) <= max_magnitude):
                continue
            star_class = _as_float(_row_value(row, "S/Gr"))
            if star_class is not None and math.isfinite(float(star_class)) and float(star_class) < DES_STAR_CLASS_MIN:
                continue
            ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "DES") or _row_value(row, "CoadID") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            stars.append(
                CatalogStar(
                    catalog="des-dr1",
                    source_id=source_id,
                    name=f"DES {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    metadata={
                        "preferred_display_name": f"DES {source_id}",
                        "magnitude_band": "r",
                        "magnitude_system": "DES",
                        "star_galaxy": star_class,
                    },
                )
            )
        return stars

    def query_deep_galaxies(
        self,
        solved_field: SolvedField,
        *,
        max_magnitude: float = DEEP_GALAXY_DEFAULT_MAX_MAGNITUDE,
        row_limit: int = _MAX_DEEP_GALAXIES,
        progress_callback: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[CatalogStar]:
        max_value = max(-5.0, min(30.0, float(max_magnitude)))
        catalog_keys = deep_star_catalogs_for_declination(solved_field.center_dec_deg)
        galaxies: list[CatalogStar] = []
        used_catalog_key: str | None = None
        for catalog_index, catalog_key in enumerate(catalog_keys):
            catalog_label = _deep_catalog_label(catalog_key)
            if progress_callback is not None:
                progress_callback(
                    f"Querying {catalog_label} for faint galaxies (r <= {max_value:.1f})."
                )
            try:
                catalog_galaxies = self._query_tiled_catalog_field(
                    solved_field,
                    lambda center, radius, catalog_key=catalog_key: self._query_deep_catalog_galaxies_filtered(
                        center,
                        radius,
                        catalog_key=catalog_key,
                        max_magnitude=max_value,
                    ),
                    catalog_label,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                if catalog_index >= len(catalog_keys) - 1:
                    raise
                if progress_callback is not None:
                    progress_callback(
                        f"{catalog_label} galaxy lookup failed ({summarize_catalog_service_error(exc)}); "
                        f"trying {_deep_catalog_label(catalog_keys[catalog_index + 1])}."
                    )
                continue
            if catalog_galaxies:
                galaxies = catalog_galaxies
                used_catalog_key = catalog_key
                if progress_callback is not None:
                    faintest = _faintest_star_magnitude(catalog_galaxies)
                    faintest_text = f"; faintest r = {faintest:.1f}" if faintest is not None else ""
                    progress_callback(
                        f"{catalog_label} returned {len(catalog_galaxies)} galax{'y' if len(catalog_galaxies) == 1 else 'ies'}"
                        f"{faintest_text}."
                    )
                if catalog_key == "des":
                    break
            elif progress_callback is not None:
                progress_callback(f"{catalog_label} returned no galaxies at r <= {max_value:.1f}.")
        galaxies.sort(
            key=lambda item: (
                item.magnitude is None,
                float(item.magnitude) if item.magnitude is not None else 99.0,
                item.name.lower(),
            )
        )
        limited = galaxies[: max(0, int(row_limit))]
        if progress_callback is not None:
            if not limited:
                catalog_label = _deep_catalog_label(used_catalog_key or catalog_keys[0])
                progress_callback(
                    f"Catalog limit: {catalog_label} has no photometric galaxies at r <= {max_value:.1f} in this field. "
                    "SIMBAD and HyperLEDA only include the brightest named galaxies."
                )
            elif used_catalog_key is not None and len(galaxies) > len(limited):
                progress_callback(
                    f"Showing the brightest {len(limited)} of {len(galaxies)} photometric galaxies."
                )
        return limited

    def _query_deep_catalog_galaxies_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        catalog_key: str,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if catalog_key == "des":
            return self._query_des_galaxies_filtered(center, radius, max_magnitude=max_magnitude)
        if catalog_key == "skymapper":
            return self._query_skymapper_galaxies_filtered(center, radius, max_magnitude=max_magnitude)
        return self._query_panstarrs_galaxies_filtered(center, radius, max_magnitude=max_magnitude)

    def _query_panstarrs_galaxies_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        galaxies: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _PANSTARRS_VIZIER_CATALOG,
                    columns=list(_PANSTARRS_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={"rmag": f"..{float(max_magnitude):.3f}"},
                )
                galaxies = self._panstarrs_galaxies_from_tables(tables, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if galaxies:
            return galaxies
        try:
            mast_rows = query_mast_panstarrs_cone(
                center,
                radius,
                max_magnitude=max_magnitude,
            )
            if mast_rows:
                return self._panstarrs_galaxies_from_tables([mast_rows], max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _query_skymapper_galaxies_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        galaxies: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _SKYMAPPER_VIZIER_CATALOG,
                    columns=list(_SKYMAPPER_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={"rPSF": f"..{float(max_magnitude):.3f}"},
                )
                galaxies = self._skymapper_galaxies_from_tables(tables, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if galaxies:
            return galaxies
        try:
            sm_rows = query_skymapper_dr4_cone(
                center,
                radius,
                max_magnitude=max_magnitude,
            )
            if sm_rows:
                return self._skymapper_galaxies_from_tables([sm_rows], max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _query_des_galaxies_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        last_error: Exception | None = None
        galaxies: list[CatalogStar] = []
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    _DES_VIZIER_CATALOG,
                    columns=list(_DES_VIZIER_COLUMNS),
                    row_limit=-1,
                    column_filters={
                        "rmag": f"..{float(max_magnitude):.3f}",
                        "S/Gr": f"<{DES_GALAXY_CLASS_MAX:.3f}",
                    },
                )
                galaxies = self._des_galaxies_from_tables(tables, max_magnitude=max_magnitude)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        if galaxies:
            return galaxies
        try:
            des_rows = query_noirlab_des_dr1_cone(
                center,
                radius,
                max_magnitude=max_magnitude,
                max_star_class=DES_GALAXY_CLASS_MAX,
            )
            if des_rows:
                return self._des_galaxies_from_tables([des_rows], max_magnitude=max_magnitude)
        except Exception:
            if last_error is not None:
                raise last_error
            return []
        if last_error is not None:
            raise last_error
        return []

    def _panstarrs_galaxies_from_tables(
        self,
        tables: object,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        galaxies: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rmag"))
            if magnitude is None or not math.isfinite(float(magnitude)) or float(magnitude) > max_magnitude:
                continue
            kron_magnitude = _as_float(_row_value(row, "rKmag"))
            if kron_magnitude is None or not math.isfinite(float(kron_magnitude)):
                continue
            if (float(magnitude) - float(kron_magnitude)) < PANSTARRS_EXTENDED_DELTA_MAG:
                continue
            ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "objID") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            galaxies.append(
                CatalogStar(
                    catalog="panstarrs-dr1",
                    source_id=source_id,
                    name=f"PS1 {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    object_type="Galaxy",
                    metadata={
                        "preferred_display_name": f"PS1 {source_id}",
                        "magnitude_band": "r",
                        "magnitude_system": "PS1",
                        "object_class": "galaxy",
                    },
                )
            )
        return galaxies

    def _skymapper_galaxies_from_tables(
        self,
        tables: object,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        galaxies: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rPSF"))
            if magnitude is None:
                magnitude = _as_float(_row_value(row, "r_psf"))
            if magnitude is None or not math.isfinite(float(magnitude)) or float(magnitude) > max_magnitude:
                continue
            class_star = _as_float(_row_value(row, "ClassStar"))
            if class_star is None or not math.isfinite(float(class_star)) or float(class_star) >= DES_GALAXY_CLASS_MAX:
                continue
            ra_deg = _as_float(_row_value(row, "RAICRS"))
            if ra_deg is None:
                ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEICRS"))
            if dec_deg is None:
                dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "ObjectId") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            galaxies.append(
                CatalogStar(
                    catalog="skymapper-dr4",
                    source_id=source_id,
                    name=f"SMSS {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    object_type="Galaxy",
                    metadata={
                        "preferred_display_name": f"SMSS {source_id}",
                        "magnitude_band": "r",
                        "magnitude_system": "SkyMapper",
                        "object_class": "galaxy",
                        "star_galaxy": class_star,
                    },
                )
            )
        return galaxies

    def _des_galaxies_from_tables(
        self,
        tables: object,
        *,
        max_magnitude: float,
    ) -> list[CatalogStar]:
        if not tables:
            return []
        galaxies: list[CatalogStar] = []
        for row in tables[0]:
            magnitude = _as_float(_row_value(row, "rmag"))
            if magnitude is None or not math.isfinite(float(magnitude)) or float(magnitude) > max_magnitude:
                continue
            star_class = _as_float(_row_value(row, "S/Gr"))
            if star_class is None or not math.isfinite(float(star_class)) or float(star_class) >= DES_GALAXY_CLASS_MAX:
                continue
            ra_deg = _as_float(_row_value(row, "RAJ2000"))
            dec_deg = _as_float(_row_value(row, "DEJ2000"))
            source_id = str(_row_value(row, "DES") or _row_value(row, "CoadID") or "").strip()
            if ra_deg is None or dec_deg is None or not source_id:
                continue
            galaxies.append(
                CatalogStar(
                    catalog="des-dr1",
                    source_id=source_id,
                    name=f"DES {source_id}",
                    ra_deg=float(ra_deg),
                    dec_deg=float(dec_deg),
                    magnitude=float(magnitude),
                    is_variable=False,
                    object_type="Galaxy",
                    metadata={
                        "preferred_display_name": f"DES {source_id}",
                        "magnitude_band": "r",
                        "magnitude_system": "DES",
                        "object_class": "galaxy",
                        "star_galaxy": star_class,
                    },
                )
            )
        return galaxies

    def clear_cache(self) -> int:

        removed = 0

        for cache_file in self._cache_dir.glob("*.json"):

            cache_file.unlink(missing_ok=True)

            removed += 1

        return removed



    def _field_catalog_center_prefix(self, solved_field: SolvedField) -> str:
        """Return the RA/Dec filename prefix shared by every cache radius for this field."""
        return (
            f"field_{float(solved_field.center_ra_deg):.5f}_"
            f"{float(solved_field.center_dec_deg):.5f}_"
        ).replace("-", "m")

    def clear_field_cache(self, solved_field: SolvedField) -> int:
        # Photometry stores Gaia at a capped radius and VSX at the full field radius.
        # Match on RA/Dec so clearing the object folder removes both.
        prefix = self._field_catalog_center_prefix(solved_field)
        removed = 0
        for cache_path in self._cache_dir.glob(f"{prefix}*.json"):
            cache_path.unlink(missing_ok=True)
            removed += 1
        return removed

    def _query_vizier_with_alternate_centers(

        self,

        solved_field: SolvedField,

        query_function: Callable[[SkyCoord, u.Quantity], list[CatalogStar]],

        query_label: str,

        *,

        progress_callback: Callable[[str], None] | None = None,

    ) -> list[CatalogStar]:

        radius = solved_field.radius_deg * u.deg

        centers = self._candidate_query_centers(solved_field)

        last_error: Exception | None = None

        for attempt_index, center in enumerate(centers, start=1):

            try:

                return query_function(center, radius)

            except Exception as exc:

                last_error = exc

                if attempt_index >= len(centers):

                    break

                if progress_callback is not None:

                    progress_callback(

                        f"{query_label} lookup failed at one solved-field center; retrying alternate solved-field center {attempt_index + 1} of {len(centers)}."

                    )

        if last_error is not None:

            raise last_error

        return []

    def _query_gaia_field(
        self,
        solved_field: SolvedField,
        *,
        maximum_magnitude: float | None = None,
        row_limit: int | None = None,
        progress_callback: Callable[[str], None] | None = None,
        query_label: str = "Gaia DR3",
        tile_options: GaiaTileOptions | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[CatalogStar]:
        resolved_tile_options = _resolved_gaia_tile_options(tile_options)
        tiles = build_gaia_query_tiles(solved_field, resolved_tile_options)
        if len(tiles) <= 1:
            _raise_if_wcs_solve_cancelled(cancel_event)
            return self._query_vizier_with_alternate_centers(
                solved_field,
                lambda center, radius: self._query_gaia_filtered(
                    center,
                    radius,
                    maximum_magnitude=maximum_magnitude,
                    row_limit=row_limit,
                ),
                query_label,
                progress_callback=progress_callback,
            )

        if progress_callback is not None:
            progress_callback(f"Wide field: querying {query_label} in {len(tiles)} tiles.")

        merged: dict[str, CatalogStar] = {}
        pending = list(tiles)
        completed = 0
        planned = len(tiles)
        while pending:
            _raise_if_wcs_solve_cancelled(cancel_event)
            tile = pending.pop(0)
            completed += 1
            if progress_callback is not None:
                progress_callback(
                    f"{query_label} tile {completed}/{planned} "
                    f"(RA {tile.center.ra.deg:.5f} deg, Dec {tile.center.dec.deg:.5f} deg, "
                    f"radius {tile.radius_deg:.4f} deg)."
                )
            stars = self._query_gaia_filtered(
                tile.center,
                tile.radius_deg * u.deg,
                maximum_magnitude=maximum_magnitude,
                row_limit=row_limit,
            )
            if (
                row_limit is not None
                and len(stars) >= int(row_limit)
                and tile.depth < int(resolved_tile_options.max_split_depth)
            ):
                children = _subdivide_gaia_query_tile(tile, solved_field, resolved_tile_options)
                if progress_callback is not None:
                    progress_callback(
                        f"{query_label} tile hit the {int(row_limit)}-row cap; "
                        f"splitting into {len(children)} smaller tiles."
                    )
                pending[0:0] = children
                planned += len(children)
                continue
            for star in stars:
                merged.setdefault(star.source_id, star)
        return list(merged.values())

    def _candidate_query_centers(self, solved_field: SolvedField) -> tuple[SkyCoord, ...]:

        center = SkyCoord(solved_field.center_ra_deg * u.deg, solved_field.center_dec_deg * u.deg)

        offset_deg = max(float(solved_field.radius_deg) * 0.35, 0.02)

        offset = offset_deg * u.deg

        return (

            center,

            center.spherical_offsets_by(offset, 0.0 * u.deg),

            center.spherical_offsets_by(-offset, 0.0 * u.deg),

            center.spherical_offsets_by(0.0 * u.deg, offset),

            center.spherical_offsets_by(0.0 * u.deg, -offset),

        )

    def _query_gaia(self, center: SkyCoord, radius: u.Quantity) -> list[CatalogStar]:

        return self._query_gaia_filtered(center, radius)



    def _query_gaia_filtered(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        maximum_magnitude: float | None = None,
        row_limit: int | None = None,
    ) -> list[CatalogStar]:

        column_filters: dict[str, str] = {}

        if maximum_magnitude is not None:

            column_filters["Gmag"] = f"<{float(maximum_magnitude):.3f}"

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                tables = self._query_vizier_region(
                    center,
                    radius,
                    "I/355/gaiadr3",
                    columns=list(_GAIA_DR3_VIZIER_COLUMNS),
                    row_limit=-1 if row_limit is None else max(1, int(row_limit)),
                    column_filters=column_filters,
                )
                self._last_gaia_source = self._preferred_vizier_server
                return self._gaia_stars_from_tables(tables)
            except Exception as exc:
                last_error = exc
                if attempt == 0 and _is_vizier_empty_parse_error(exc):
                    continue
                break
        try:
            esa_stars = query_esa_gaia_dr3_cone(
                center,
                radius,
                maximum_magnitude=maximum_magnitude,
                row_limit=row_limit,
            )
        except Exception:
            if last_error is not None:
                raise last_error
            raise
        self._last_gaia_source = "ESA Gaia Archive"
        return esa_stars

    def _query_vizier_region(
        self,
        center: SkyCoord,
        radius: u.Quantity,
        catalog: str,
        *,
        columns: list[str],
        row_limit: int = -1,
        column_filters: dict[str, str] | None = None,
    ) -> object:
        tables, server = query_vizier_region_with_fallback(
            center,
            radius,
            catalog,
            columns=columns,
            row_limit=row_limit,
            column_filters=column_filters,
            vizier_cls=Vizier,
            primary_server=vizier_conf.server,
            preferred_server=self._preferred_vizier_server,
            pass_timeout_kwarg=False,
            pass_column_filters_kwarg=True,
        )
        self._preferred_vizier_server = server
        return tables



    def _gaia_stars_from_tables(self, tables: object) -> list[CatalogStar]:

        if not tables:

            return []

        table = tables[0]

        stars: list[CatalogStar] = []

        for row in table:

            source_id = str(row["Source"])

            preferred_display_name = _preferred_gaia_display_name(row, source_id=source_id)

            magnitude = _as_float(row.get("Gmag"))

            stars.append(

                CatalogStar(

                    catalog="gaia-dr3",

                    source_id=source_id,


                    name=source_id,

                    ra_deg=float(row["RA_ICRS"]),

                    dec_deg=float(row["DE_ICRS"]),

                    magnitude=magnitude,

                    is_variable=False,

                    metadata={

                        "bp_rp": _as_float(row.get("BP-RP")),

                        "parallax_mas": _as_float(row.get("Plx")),

                        "parallax_error_mas": _as_float(row.get("e_Plx")),

                        "pm_ra": _as_float(row.get("pmRA")),

                        "pm_dec": _as_float(row.get("pmDE")),

                        "preferred_display_name": preferred_display_name,
                        "magnitude_band": "G",
                        "magnitude_system": "Gaia",

                    },

                )

            )

        return stars


    def query_variable_stars(self, center_ra_deg: float, center_dec_deg: float, radius_deg: float) -> list[CatalogStar]:
        """Known variable stars from VSX in one cone."""
        return self._query_vsx(SkyCoord(center_ra_deg * u.deg, center_dec_deg * u.deg), radius_deg * u.deg)


    def _query_vsx(self, center: SkyCoord, radius: u.Quantity) -> list[CatalogStar]:

        tables = self._query_vizier_region(center, radius, "B/vsx/vsx", columns=["*"])

        return self._vsx_stars_from_tables(tables)


    def _query_vsx_filtered(self, center: SkyCoord, radius: u.Quantity, maximum_magnitude: float) -> list[CatalogStar]:

        tables = self._query_vizier_region(
            center,
            radius,
            "B/vsx/vsx",
            columns=["*", "+max"],
            column_filters={"max": f"<{float(maximum_magnitude):.3f}"},
        )

        return self._vsx_stars_from_tables(tables)


    def _vsx_stars_from_tables(self, tables: object) -> list[CatalogStar]:

        if not tables:

            return []

        table = tables[0]

        stars: list[CatalogStar] = []

        for row in table:

            source_id = str(row.get("OID", row.get("Name", "unknown")))

            name = str(row.get("Name", source_id))

            magnitude = _as_float(row.get("max"))

            stars.append(

                CatalogStar(

                    catalog="vsx",

                    source_id=source_id,

                    name=name,

                    ra_deg=float(row["RAJ2000"]),

                    dec_deg=float(row["DEJ2000"]),

                    magnitude=magnitude,

                    is_variable=True,

                    metadata={

                        "type": str(row.get("Type", "")).strip(),

                        "period": _as_float(row.get("Period")),

                        "minimum_magnitude": _as_float(row.get("min")),

                    },

                )

            )

        return stars


    def _query_exoplanets(self, center: SkyCoord, radius: u.Quantity) -> list[CatalogStar]:

        try:

            table = NasaExoplanetArchive.query_region(

                table="pscomppars",

                coordinates=center,

                radius=radius,

                cache=False,

            )

        except Exception:

            return []

        if table is None or len(table) == 0:

            return []


        exoplanets: list[CatalogStar] = []

        for row in table:

            host_name = str(_row_value(row, "hostname", "")).strip()

            planet_name = str(_row_value(row, "pl_name", host_name or "unknown")).strip()

            source_id = planet_name or host_name

            if not source_id:

                continue

            ra_deg = _archive_value(row, "ra")
            dec_deg = _archive_value(row, "dec")
            if ra_deg is None or dec_deg is None or abs(dec_deg) > 90:
                continue

            exoplanets.append(

                CatalogStar(

                    catalog="nasa-exoplanet-archive",

                    source_id=source_id,

                    name=planet_name,

                    ra_deg=ra_deg,

                    dec_deg=dec_deg,

                    magnitude=_archive_value(row, "sy_vmag"),

                    is_variable=False,

                    object_type="exoplanet",

                    metadata={

                        "host_name": host_name,

                        "planet_name": planet_name,

                        "discovery_method": str(_row_value(row, "discoverymethod", "")).strip(),

                        "discovery_facility": str(_row_value(row, "disc_facility", "")).strip(),

                        "orbital_period_days": _archive_value(row, "pl_orbper"),

                        "transit_duration_hours": _archive_value(row, "pl_trandur"),

                        "planet_radius_earth": _archive_value(row, "pl_rade"),

                        "planet_mass_earth": _archive_value(row, "pl_bmasse"),

                        "transit_depth_ppm": _archive_value(row, "pl_trandep", 10000.0),
                        "transiting": _archive_value(row, "tran_flag") == 1,
                        "archive_transit_shape": {
                            key: _archive_value(row, column) for key, column in (
                                ("rp_over_rs", "pl_ratror"), ("sma_over_rs", "pl_ratdor"),
                                ("inclination", "pl_orbincl"), ("eccentricity", "pl_orbeccen"),
                                ("periastron", "pl_orblper"), ("teff", "st_teff"), ("logg", "st_logg"))
                        },

                    },

                )

            )

        transiting = {p.name: p for p in exoplanets if p.metadata["transiting"]}
        if transiting:
            try:
                timings = NasaExoplanetArchive.query_region(table="ps", coordinates=center, radius=radius,
                    select="pl_name,pl_refname,pl_tsystemref,pl_tranmid,pl_orbper,pl_tranmiderr1,pl_tranmiderr2,pl_orbpererr1,pl_orbpererr2",
                    cache=False)
            except Exception:
                timings = ()
            for row in timings:
                planet = transiting.get(str(row["pl_name"]).strip())
                if planet is None:
                    continue
                clock = re.sub("[^A-Z]", "", str(row["pl_tsystemref"]).upper())
                epoch, period = _archive_value(row, "pl_tranmid"), _archive_value(row, "pl_orbper")
                if clock != "BJDTDB" or not epoch or not period or period <= 0:
                    continue
                previous = planet.metadata.get("transit_parameters", {})
                if previous.get("t0_bjd_tdb", 0) >= epoch:
                    continue
                shape = dict(planet.metadata["archive_transit_shape"])
                if shape["eccentricity"] == 0:
                    shape["periastron"] = 90.
                duration = planet.metadata["transit_duration_hours"]
                if not duration or any(shape[k] is None for k in shape):
                    continue
                def uncertainty(column):
                    errors = [_archive_value(row, column + suffix) for suffix in ("err1", "err2")]
                    return max((abs(e) for e in errors if e is not None), default=None)
                planet.metadata.update(transit_catalog_source="NASA Exoplanet Archive (PS / PSCompPars)",
                    transit_catalog_date="archive query", transit_parameters=dict(shape, name=planet.name,
                    star=planet.metadata["host_name"], period_days=period, t0_bjd_tdb=epoch,
                    period_unc=uncertainty("pl_orbper"), t0_unc=uncertainty("pl_tranmid"), duration_hours=duration,
                    ephem_parameters_ref=str(row["pl_refname"]), transit_parameters_ref="NASA PSCompPars"))
        return exoplanets


    def _cache_key(self, solved_field: SolvedField) -> str:

        return (

            f"field_{solved_field.center_ra_deg:.5f}_"

            f"{solved_field.center_dec_deg:.5f}_"

            f"{solved_field.radius_deg:.5f}.json"

        ).replace("-", "m")

    def _field_catalog_cache_key(
        self,
        solved_field: SolvedField,
        *,
        include_gaia: bool,
        include_variable_stars: bool,
        include_exoplanets: bool,
        gaia_max_magnitude: float | None,
        gaia_row_cap: int | None,
        variable_star_max_magnitude: float | None,
        exoplanet_max_magnitude: float | None,
        aavso_chart_id: str | None = None,
        gaia_tile_options: GaiaTileOptions | None = None,
    ) -> str:

        from hashlib import sha256
        base_key = self._cache_key(solved_field)
        if include_exoplanets:
            base_key = base_key.removesuffix(".json") + "_exo-v2.json"
        if include_gaia:
            chart = str(aavso_chart_id or "").strip().upper()
            tag = sha256(chart.encode("utf-8")).hexdigest()[:12] if chart else "auto"
            base_key = base_key.removesuffix(".json") + f"_bands-v3-{tag}.json"

        if (
            include_gaia
            and include_variable_stars
            and include_exoplanets
            and gaia_max_magnitude is None
            and gaia_row_cap is None
            and variable_star_max_magnitude is None
            and exoplanet_max_magnitude is None
        ):

            return base_key

        cache_stem = base_key.removesuffix(".json")

        included_layers: list[str] = []

        if include_gaia:

            included_layers.append("gaia")

        if include_variable_stars:

            included_layers.append("vsx")

        if include_exoplanets:

            included_layers.append("exoplanets")

        suffix_parts = ["layers-" + ("-".join(included_layers) if included_layers else "none")]

        if include_gaia and gaia_max_magnitude is not None:

            suffix_parts.append(f"gaia-g{float(gaia_max_magnitude):.2f}")

        if include_gaia and gaia_row_cap is not None:

            suffix_parts.append(f"gaia-n{max(1, int(gaia_row_cap))}")

        if include_gaia and gaia_field_needs_tiles(solved_field, gaia_tile_options):

            suffix_parts.append("gaia-tiles")
            resolved_tile_options = _resolved_gaia_tile_options(gaia_tile_options)
            if resolved_tile_options != DEFAULT_GAIA_TILE_OPTIONS:
                suffix_parts.append(resolved_tile_options.cache_token())

        if include_variable_stars and variable_star_max_magnitude is not None:

            suffix_parts.append(f"vsx-max{float(variable_star_max_magnitude):.2f}")

        if include_exoplanets and exoplanet_max_magnitude is not None:

            suffix_parts.append(f"exo-v{float(exoplanet_max_magnitude):.2f}")

        return f"{cache_stem}_{'_'.join(suffix_parts)}.json"

    def _gaia_filtered_cache_key(
        self,
        solved_field: SolvedField,
        *,
        maximum_magnitude: float,
        row_limit: int | None,
    ) -> str:

        cache_stem = self._cache_key(solved_field).removesuffix(".json")

        suffix = f"_gaia_g{float(maximum_magnitude):.2f}"

        if row_limit is not None:

            suffix += f"_n{max(1, int(row_limit))}_gasc"

        if gaia_field_needs_tiles(solved_field):

            suffix += "_tiles"

        return f"{cache_stem}{suffix}.json"

    def _magnitude_limit_cache_key(
        self,
        solved_field: SolvedField,
        *,
        start_magnitude: float,
        max_magnitude: float,
    ) -> str:
        cache_stem = self._cache_key(solved_field).removesuffix(".json")
        suffix = f"_maglimit_{float(start_magnitude):.2f}_{float(max_magnitude):.2f}"
        if gaia_field_needs_tiles(solved_field):
            suffix += "_tiles"
        catalog_token = "-".join(deep_star_catalogs_for_declination(solved_field.center_dec_deg))
        suffix += f"_{catalog_token}"
        return f"{cache_stem}{suffix}.json"

    def _catalog_summary(self, catalog: FieldCatalog) -> str:

        return (

            f"{len(catalog.gaia_stars)} Gaia stars, "

            f"{len(catalog.variable_stars)} VSX variables, "

            f"and {len(catalog.exoplanets)} exoplanet entries"

        )


    def _load_cache(self, cache_path: Path) -> FieldCatalog:

        payload = json.loads(cache_path.read_text(encoding="utf-8"))

        return FieldCatalog(

            center_ra_deg=payload["center_ra_deg"],

            center_dec_deg=payload["center_dec_deg"],

            radius_deg=payload["radius_deg"],

            gaia_stars=[_catalog_star_from_payload(item) for item in payload.get("gaia_stars", [])],

            variable_stars=[_catalog_star_from_payload(item) for item in payload.get("variable_stars", [])],

            exoplanets=[_catalog_star_from_payload(item) for item in payload.get("exoplanets", [])],

        )


    def _store_cache(self, cache_path: Path, catalog: FieldCatalog) -> None:

        payload = {

            "center_ra_deg": catalog.center_ra_deg,

            "center_dec_deg": catalog.center_dec_deg,

            "radius_deg": catalog.radius_deg,

            "gaia_stars": [_catalog_star_to_payload(item) for item in catalog.gaia_stars],

            "variable_stars": [_catalog_star_to_payload(item) for item in catalog.variable_stars],

            "exoplanets": [_catalog_star_to_payload(item) for item in catalog.exoplanets],

        }

        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _is_vizier_empty_parse_error(error: str | BaseException) -> bool:
    text = " ".join(str(error).split()).casefold()
    return (
        "failed to parse vizier" in text
        or "table_parse_error" in text
        or ("expecting value" in text and "column 1" in text)
    )


def summarize_catalog_service_error(error: str | BaseException) -> str:

    raw_message = " ".join(str(error).split()).strip()

    if not raw_message:

        return "Catalog lookup failed."

    lowered_message = raw_message.lower()

    if raw_message.startswith("Could not reach the VizieR catalog service"):

        return raw_message

    if _is_vizier_empty_parse_error(raw_message):

        return (
            "VizieR returned an empty or unreadable Gaia/VSX response for this field. "
            "Wide or crowded fields can overflow the catalog service; retry after a moment "
            "or reduce the field size."
        )

    vizier_lookup = (

        "vizier.cds.unistra.fr" in lowered_message

        or "vizier.cfa.harvard.edu" in lowered_message

        or "vizier.idia.ac.za" in lowered_message

        or "viz-bin/votable" in lowered_message

        or "i/355/gaiadr3" in lowered_message

        or "b/vsx/vsx" in lowered_message

    )

    if vizier_lookup:

        if "timed out" in lowered_message or "timeout" in lowered_message:

            return (

                "Could not reach the VizieR catalog service for the Gaia/VSX lookup before the request timed out. "

                "Wide fields can take longer; retry after a moment or reduce the field size/magnitude limit."

            )

        if "actively refused" in lowered_message or "failed to establish a new connection" in lowered_message:

            return (

                "Could not reach the VizieR catalog service for the Gaia/VSX lookup because the remote server refused "

                "the connection. Check the network connection or try again later."

            )

        return "Could not reach the VizieR catalog service for the Gaia/VSX lookup. Check the network connection or try again later."

    simbad_lookup = (

        "simbad.cds.unistra.fr" in lowered_message

        or "simbad.harvard.edu" in lowered_message

        or "simbad.cfa.harvard.edu" in lowered_message

        or "simbad.idia.ac.za" in lowered_message

        or "simbad/sim-tap" in lowered_message

        or "capabilities endpoint" in lowered_message

    )

    if simbad_lookup:

        if "timed out" in lowered_message or "timeout" in lowered_message:

            return "Could not reach SIMBAD or its mirrors before the request timed out. Retry after a moment."

        return "Could not reach SIMBAD or its mirrors. Check the network connection or try again later."

    if isinstance(error, requests.RequestException):

        return "A remote catalog service request failed. Check the network connection or try again later."

    return raw_message





def _needs_variable_catalog_refresh(catalog: FieldCatalog) -> bool:

    return bool(catalog.gaia_stars) and not catalog.variable_stars


def _filter_catalog_stars_by_maximum_magnitude(stars: list[CatalogStar], maximum_magnitude: float) -> list[CatalogStar]:

    magnitude_limit = float(maximum_magnitude)

    return [star for star in stars if star.magnitude is not None and float(star.magnitude) <= magnitude_limit]





def _catalog_star_to_payload(star: CatalogStar) -> dict[str, object]:

    return {

        "catalog": star.catalog,

        "source_id": star.source_id,

        "name": star.name,

        "ra_deg": star.ra_deg,

        "dec_deg": star.dec_deg,

        "magnitude": star.magnitude,

        "is_variable": star.is_variable,

        "object_type": star.object_type,

        "metadata": star.metadata,

    }





def _catalog_star_from_payload(payload: dict[str, object]) -> CatalogStar:

    return CatalogStar(

        catalog=str(payload["catalog"]),

        source_id=str(payload["source_id"]),

        name=str(payload["name"]),

        ra_deg=float(payload["ra_deg"]),

        dec_deg=float(payload["dec_deg"]),

        magnitude=_as_float(payload.get("magnitude")),

        is_variable=bool(payload.get("is_variable", False)),

        object_type=str(payload.get("object_type", "star")),

        metadata=dict(payload.get("metadata", {})),

    )





def fetch_catalog_literature_period_result(star: CatalogStar, timeout_seconds: float = 15.0) -> LiteraturePeriodResult | None:

    normalized_catalog = str(star.catalog).strip().lower()

    if normalized_catalog == "vsx":

        return _fetch_vsx_literature_period_result(star, timeout_seconds)

    if normalized_catalog == "nasa-exoplanet-archive":

        period_days = _as_float(star.metadata.get("orbital_period_days"))

        duration_hours = _as_float(star.metadata.get("transit_duration_hours"))

        if period_days is None and duration_hours is None:

            return None

        return LiteraturePeriodResult(

            period_days=period_days,

            eclipse_duration_hours=duration_hours,

            source="NASA Exoplanet Archive",

            epoch_hjd=_as_float(star.metadata.get("transit_epoch_hjd"))
            or _as_float(star.metadata.get("literature_epoch_hjd")),

        )

    return None





def fetch_catalog_target_details(

    ra_deg: float,

    dec_deg: float,

    *,

    timeout_seconds: float = 10.0,

    radius_arcsec: float = 2.0,

) -> CatalogTargetDetails | None:

    try:

        target_coord = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")

    except Exception:

        return None



    result = None

    search_radii_arcsec: list[float] = []

    for candidate_radius in (float(radius_arcsec), 5.0, 10.0):

        normalized_radius = max(0.5, candidate_radius)

        if any(abs(existing_radius - normalized_radius) < 0.01 for existing_radius in search_radii_arcsec):

            continue

        search_radii_arcsec.append(normalized_radius)

    for search_radius_arcsec in search_radii_arcsec:

        try:

            result, _server = query_simbad_with_fallback(
                lambda simbad, query_radius=search_radius_arcsec: simbad.query_region(
                    target_coord,
                    radius=query_radius * u.arcsec,
                ),
                simbad_cls=Simbad,
                votable_fields=("ids", "otype", "sp_type", "V"),
                row_limit=1,
                timeout_seconds=timeout_seconds,
            )

        except Exception:

            continue

        if result is not None and len(result) > 0:

            break

    if result is None or len(result) == 0:

        return None



    row = result[0]

    details = CatalogTargetDetails(

        main_id=_preferred_catalog_identifier(_row_text_value(row, "MAIN_ID"), _row_text_value(row, "IDS")),

        object_type=_row_text_value(row, "OTYPE", "OTYPES"),

        spectral_type=_row_text_value(row, "SP_TYPE", "SPTYPE"),

        visual_magnitude=_row_float_value(row, "FLUX_V", "V", "FLUX_G"),

        source="SIMBAD",

    )

    if (

        details.main_id is None

        and details.object_type is None

        and details.spectral_type is None

        and details.visual_magnitude is None

    ):

        return None

    return details





def fetch_catalog_targets_at_coordinate(

    ra_deg: float,

    dec_deg: float,

    *,

    radius_arcsec: float = 10.0,

    timeout_seconds: float = 10.0,

    row_limit: int = 25,

) -> tuple[CatalogTargetAtCoordinate, ...]:

    try:

        target_coord = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")

    except Exception:

        return ()



    search_radius_arcsec = max(0.5, float(radius_arcsec))

    try:

        # Modern astroquery SIMBAD (TAP) already returns ICRS degrees as ra/dec.
        # Do not request legacy ra(d)/dec(d) formatting fields — they raise ValueError.
        result, _server = query_simbad_with_fallback(
            lambda simbad: simbad.query_region(target_coord, radius=search_radius_arcsec * u.arcsec),
            simbad_cls=Simbad,
            votable_fields=("ids", "otype", "sp_type", "V", "ra", "dec"),
            row_limit=max(1, int(row_limit)),
            timeout_seconds=timeout_seconds,
        )

    except Exception:

        return ()



    if result is None or len(result) == 0:

        return ()



    targets: list[CatalogTargetAtCoordinate] = []

    seen_main_ids: set[str] = set()

    for row in result:

        coordinates = _catalog_row_coordinates_deg(row)

        if coordinates is None:

            continue

        row_ra_deg, row_dec_deg = coordinates

        main_id = _preferred_catalog_identifier(_row_text_value(row, "MAIN_ID"), _row_text_value(row, "IDS"))

        if not main_id:

            continue

        normalized_main_id = main_id.casefold()

        if normalized_main_id in seen_main_ids:

            continue

        seen_main_ids.add(normalized_main_id)

        object_coord = SkyCoord(row_ra_deg * u.deg, row_dec_deg * u.deg, frame="icrs")

        separation_arcsec = float(target_coord.separation(object_coord).arcsec)

        targets.append(

            CatalogTargetAtCoordinate(

                main_id=main_id,

                object_type=_row_text_value(row, "OTYPE", "OTYPES"),

                ra_deg=float(row_ra_deg),

                dec_deg=float(row_dec_deg),

                separation_arcsec=separation_arcsec,

                spectral_type=_row_text_value(row, "SP_TYPE", "SPTYPE"),

                visual_magnitude=_row_float_value(row, "FLUX_V", "V", "FLUX_G"),

                source="SIMBAD",

            )

        )



    targets.sort(key=lambda item: item.separation_arcsec if item.separation_arcsec is not None else float("inf"))

    return tuple(targets)





def _fetch_vsx_literature_period_result(star: CatalogStar, timeout_seconds: float) -> LiteraturePeriodResult | None:

    cached_period = _as_float(star.metadata.get("literature_period_days"))

    if cached_period is None:

        cached_period = _as_float(star.metadata.get("period"))

    cached_duration = _as_float(star.metadata.get("literature_eclipse_duration_hours"))

    cached_epoch = _as_float(star.metadata.get("literature_epoch_hjd"))

    if cached_epoch is None:

        cached_epoch = _as_float(star.metadata.get("epoch_hjd"))

    if cached_epoch is None:

        cached_epoch = _as_float(star.metadata.get("epoch"))

    source_id = str(star.source_id).strip()

    if not source_id:

        if cached_period is None and cached_duration is None:

            return None

        return LiteraturePeriodResult(

            period_days=cached_period,

            eclipse_duration_hours=cached_duration,

            source="VSX cache",

            epoch_hjd=cached_epoch,

        )



    try:

        response = requests.get(

            f"https://vsx.aavso.org/index.php?view=detail.top&oid={source_id}",

            timeout=timeout_seconds,

            headers={"User-Agent": "citizen-photometry/0.1"},

        )

        response.raise_for_status()

        html_text = response.text

    except requests.RequestException:

        if cached_period is None and cached_duration is None:

            return None

        return LiteraturePeriodResult(

            period_days=cached_period,

            eclipse_duration_hours=cached_duration,

            source="VSX cache",

            epoch_hjd=cached_epoch,

        )



    period_value = _extract_vsx_detail_value(html_text, "Period")

    duration_value = _extract_vsx_detail_value(html_text, "Rise/eclipse dur.")

    epoch_value = _extract_vsx_detail_value(html_text, "Epoch")

    period_days = _parse_period_days(period_value) or cached_period

    duration_hours = _parse_vsx_duration_hours(duration_value, period_days) or cached_duration

    epoch_hjd = _parse_epoch_hjd(epoch_value) or cached_epoch

    if period_days is None and duration_hours is None:

        return None

    return LiteraturePeriodResult(

        period_days=period_days,

        eclipse_duration_hours=duration_hours,

        source="VSX",

        epoch_hjd=epoch_hjd,

    )





def _row_text_value(row: object, *column_names: str) -> str | None:

    for column_name in column_names:

        value = _row_value(row, column_name, None)

        if value is None:

            continue

        if getattr(value, "mask", False) is True:

            continue

        if isinstance(value, bytes):

            text = value.decode("utf-8", errors="ignore").strip()

        else:

            text = str(value).strip()

        if not text or text == "--":

            continue

        return text

    return None





def _row_float_value(row: object, *column_names: str) -> float | None:

    for column_name in column_names:

        value = _row_value(row, column_name, None)

        parsed = _as_float(value)

        if parsed is not None:

            return parsed

    return None





def _catalog_row_coordinates_deg(row: object) -> tuple[float, float] | None:

    ra_value = _row_float_value(row, "RA_d", "ra_d", "RA", "ra")

    dec_value = _row_float_value(row, "DEC_d", "dec_d", "DEC", "dec")

    if ra_value is not None and dec_value is not None:

        return float(ra_value), float(dec_value)



    ra_text = _row_text_value(row, "RA", "ra")

    dec_text = _row_text_value(row, "DEC", "dec")

    if ra_text is None or dec_text is None:

        return None



    for unit_pair in ((u.hourangle, u.deg), (u.deg, u.deg)):

        try:

            coordinates = SkyCoord(ra_text, dec_text, unit=unit_pair, frame="icrs")

        except Exception:

            continue

        return float(coordinates.ra.deg), float(coordinates.dec.deg)

    return None





def _preferred_catalog_identifier(main_id: str | None, ids_text: str | None) -> str | None:

    candidates: list[str] = []

    for candidate in (main_id, *_split_catalog_identifiers(ids_text)):

        cleaned_candidate = _clean_catalog_identifier(candidate)

        if cleaned_candidate is None:

            continue

        if cleaned_candidate not in candidates:

            candidates.append(cleaned_candidate)

    if not candidates:

        return None

    preferred_candidates = [candidate for candidate in candidates if not _catalog_identifier_is_generic(candidate)]

    if preferred_candidates:

        candidates = preferred_candidates

    return min(candidates, key=lambda candidate: (_catalog_identifier_priority(candidate), len(candidate), candidate.lower()))


def _preferred_gaia_display_name(row: object, *, source_id: str) -> str | None:

    explicit_name = _clean_catalog_identifier(_row_text_value(row, "Name", "name", "DR3Name", "dr3_name"))

    if explicit_name is not None and not _catalog_identifier_is_generic(explicit_name):

        return explicit_name

    candidate_identifiers: list[str] = []

    for column_name in (
        "HIP",
        "HD",
        "HR",
        "TYC2",
        "TYC",
        "BD",
        "CD",
        "CPD",
        "SAO",
        "RAVE5",
        "APASS9",
        "UCAC4",
        "2MASS",
        "AllWISE",
    ):
        candidate_value = _clean_catalog_identifier(_row_text_value(row, column_name, column_name.lower()))
        if candidate_value is None:
            continue
        if candidate_value not in candidate_identifiers:
            candidate_identifiers.append(candidate_value)

    if not candidate_identifiers:

        return None

    return _preferred_catalog_identifier(None, "|".join(candidate_identifiers))



def _split_catalog_identifiers(ids_text: str | None) -> list[str]:

    if ids_text is None:

        return []

    return [item.strip() for item in ids_text.split("|") if item.strip()]



def _clean_catalog_identifier(identifier: str | None) -> str | None:

    if identifier is None:

        return None

    cleaned_identifier = re.sub(r"\s+", " ", str(identifier).strip())

    if not cleaned_identifier or cleaned_identifier == "--":

        return None

    if cleaned_identifier.upper().startswith("NAME "):

        cleaned_identifier = cleaned_identifier[5:].strip()

    return cleaned_identifier or None



def _catalog_identifier_is_generic(identifier: str) -> bool:

    normalized_identifier = identifier.strip().lower()

    generic_prefixes = (

        "gaia dr",

        "gaia edr",

        "2mass ",

        "wise ",

        "allwise ",

        "apass ",

        "ucac",

        "tic ",

        "tycho-2 ",

        "gsc ",

        "ps1 ",

    )

    return normalized_identifier.startswith(generic_prefixes)



def _catalog_identifier_priority(identifier: str) -> int:

    normalized_identifier = identifier.strip().lower()

    preferred_prefixes = (

        "hd ",

        "hr ",

        "hip ",

        "tyc ",

        "bd",

        "cd",

        "cpd",

        "sao ",

        "v* ",

        "cl* ",

        "* ",

    )

    if normalized_identifier.startswith(preferred_prefixes):

        return 0

    if _catalog_identifier_is_generic(identifier):

        return 20

    return 5





def _extract_vsx_detail_value(html_text: str, label: str) -> str | None:

    pattern = re.compile(

        rf"<td[^>]*class=\"detailtitle\"[^>]*>\s*{re.escape(label)}\s*</td>\s*<td[^>]*class=\"detaildata\"[^>]*>(.*?)</td>",

        flags=re.IGNORECASE | re.DOTALL,

    )

    match = pattern.search(html_text)

    if match is None:

        return None

    cell = re.sub(r"<[^>]+>", " ", match.group(1))

    cell = unescape(cell).replace("\xa0", " ")

    cleaned = " ".join(cell.split())

    return cleaned or None





def _parse_period_days(value: str | None) -> float | None:

    return _parse_unitized_duration(value, default_unit="d", convert_to="d")





def _parse_epoch_hjd(value: str | None) -> float | None:

    if value is None:

        return None

    match = re.search(r"([-+]?\d+(?:\.\d+)?)", str(value))

    if match is None:

        return None

    try:

        epoch_hjd = float(match.group(1))

    except ValueError:

        return None

    if not math.isfinite(epoch_hjd) or epoch_hjd <= 0:

        return None

    return epoch_hjd





def _parse_vsx_duration_hours(value: str | None, period_days: float | None) -> float | None:

    if value is None:

        return None

    parenthetical_match = re.search(r"\(([^()]*)\)", value)

    if parenthetical_match is not None:

        parsed_parenthetical = _parse_unitized_duration(parenthetical_match.group(1), default_unit="d", convert_to="h")

        if parsed_parenthetical is not None:

            return parsed_parenthetical

    direct_duration = _parse_unitized_duration(value, default_unit="h", convert_to="h")

    if direct_duration is not None:

        return direct_duration

    percent_match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*%", value)

    if percent_match is None or period_days is None or period_days <= 0:

        return None

    return (float(percent_match.group(1)) / 100.0) * period_days * 24.0





def _parse_unitized_duration(value: str | None, default_unit: str, convert_to: str) -> float | None:

    if value is None:

        return None

    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?", value)

    if match is None:

        return None

    magnitude = _as_float(match.group(1))

    if magnitude is None:

        return None

    unit = str(match.group(2) or default_unit).strip().lower()

    if unit.startswith("d"):

        value_hours = magnitude * 24.0

    elif unit.startswith("h"):

        value_hours = magnitude

    elif unit.startswith("m"):

        value_hours = magnitude / 60.0

    else:

        return None

    if convert_to == "h":

        return value_hours

    if convert_to == "d":

        return value_hours / 24.0

    return None





def _normalized_column_key(key: object) -> str:
    return "".join(character for character in str(key).strip().lower() if character.isalnum())


def _row_value(row: object, key: str, default: object = None) -> object:

    try:

        return row[key]

    except Exception:

        pass

    try:

        column_names = getattr(row, "colnames", None)

        if column_names is not None:

            normalized_target = _normalized_column_key(key)

            for column_name in column_names:

                if _normalized_column_key(column_name) != normalized_target:

                    continue

                return row[column_name]

    except Exception:

        pass

    return default





def _archive_value(row, column, scale=1.0):
    value = _row_value(row, column)
    number = _as_float(getattr(value, "value", value))
    return number * scale if number is not None and math.isfinite(number) else None


def _as_float(value: object) -> float | None:

    if value is None:

        return None

    try:

        return float(value)

    except (TypeError, ValueError):

        return None

