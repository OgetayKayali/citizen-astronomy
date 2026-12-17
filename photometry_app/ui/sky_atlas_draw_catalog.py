"""Prepare the complete CPU-side state for a Sky Atlas catalog swap."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
import math
from pathlib import Path
from threading import Event
from time import sleep

import numpy as np

from photometry_app.core.sky_atlas import SKY_ATLAS_DEEP_SKY_CATALOG_NAMES, SkyAtlasObject
from photometry_app.core.sky_atlas_object_filters import classify_sky_atlas_object_bit
from photometry_app.core.sky_atlas_star_field import StarField, read_cached_star_field
from photometry_app.ui.sky_atlas_deep_sky_images import deep_sky_image_for_object
from photometry_app.ui.sky_view_star_renderer import StarRenderer


Objects = tuple[SkyAtlasObject, ...]
Bins = dict[tuple[int, int], Objects]


def magnitude_sort_key(value: float | None) -> float:
    try:
        magnitude = float(value)
    except (TypeError, ValueError):
        return 99.0
    return magnitude if math.isfinite(magnitude) else 99.0


def spatial_bin_key(ra: float, dec: float, tile: float) -> tuple[int, int]:
    ra_count = max(1, math.ceil(360 / tile))
    dec_count = max(1, math.ceil(180 / tile))
    return (int((ra % 360) // tile) % ra_count,
            min(dec_count - 1, int((min(90., max(-90., dec)) + 90.) // tile)))


def drawn_objects(catalog: Objects, cap: float, selected: SkyAtlasObject | None) -> Objects:
    return tuple(obj for obj in catalog if obj.object_type.casefold() != "star"
                 or obj.magnitude is None or float(obj.magnitude) <= cap + 1e-6 or obj == selected)


@dataclass(slots=True)
class VectorizedObjectTable:
    """Contiguous NumPy arrays aligned with an ordered ``Objects`` tuple for vectorized culling."""

    objects: Objects
    unit_vectors: np.ndarray
    magnitudes: np.ndarray
    has_magnitude: np.ndarray
    is_star: np.ndarray
    is_dso_catalog: np.ndarray
    subtype_bits: np.ndarray
    has_photo: np.ndarray
    unmeasured_non_star_indices: np.ndarray
    is_sorted_by_magnitude: bool


def build_vectorized_object_table(objects: Objects) -> VectorizedObjectTable:
    """Precompute unit vectors, magnitudes, and type flags once per catalog tuple."""
    count = len(objects)
    if count == 0:
        return VectorizedObjectTable(
            objects=objects,
            unit_vectors=np.empty((0, 3), dtype=np.float64),
            magnitudes=np.empty((0,), dtype=np.float64),
            has_magnitude=np.empty((0,), dtype=bool),
            is_star=np.empty((0,), dtype=bool),
            is_dso_catalog=np.empty((0,), dtype=bool),
            subtype_bits=np.empty((0,), dtype=np.uint32),
            has_photo=np.empty((0,), dtype=bool),
            unmeasured_non_star_indices=np.empty((0,), dtype=np.intp),
            is_sorted_by_magnitude=True,
        )
    ra_deg = np.fromiter((float(obj.ra_deg) for obj in objects), dtype=np.float64, count=count)
    dec_deg = np.fromiter((float(obj.dec_deg) for obj in objects), dtype=np.float64, count=count)
    ra_rad = np.radians(np.mod(ra_deg, 360.0))
    dec_rad = np.radians(np.clip(dec_deg, -90.0, 90.0))
    cos_dec = np.cos(dec_rad)
    unit_vectors = np.empty((count, 3), dtype=np.float64)
    unit_vectors[:, 0] = cos_dec * np.cos(ra_rad)
    unit_vectors[:, 1] = cos_dec * np.sin(ra_rad)
    unit_vectors[:, 2] = np.sin(dec_rad)

    magnitudes = np.fromiter((magnitude_sort_key(obj.magnitude) for obj in objects), dtype=np.float64, count=count)
    has_magnitude = np.fromiter((obj.magnitude is not None for obj in objects), dtype=bool, count=count)
    is_star = np.fromiter((obj.object_type.casefold() == "star" for obj in objects), dtype=bool, count=count)
    dso_cats = SKY_ATLAS_DEEP_SKY_CATALOG_NAMES
    is_dso_catalog = np.fromiter((obj.catalog in dso_cats for obj in objects), dtype=bool, count=count)
    subtype_bits = np.fromiter((classify_sky_atlas_object_bit(obj) for obj in objects), dtype=np.uint32, count=count)
    has_photo = np.fromiter((deep_sky_image_for_object(obj) is not None for obj in objects), dtype=bool, count=count)
    unmeasured_non_star_indices = np.nonzero((~is_star) & (~has_magnitude))[0]
    is_sorted = bool(count <= 1 or np.all(magnitudes[:-1] <= magnitudes[1:]))
    return VectorizedObjectTable(
        objects=objects,
        unit_vectors=unit_vectors,
        magnitudes=magnitudes,
        has_magnitude=has_magnitude,
        is_star=is_star,
        is_dso_catalog=is_dso_catalog,
        subtype_bits=subtype_bits,
        has_photo=has_photo,
        unmeasured_non_star_indices=unmeasured_non_star_indices,
        is_sorted_by_magnitude=is_sorted,
    )


@dataclass(slots=True)
class DrawIndex:
    objects: Objects
    stars: Objects
    overlays: Objects
    object_bins: Bins
    star_bins: Bins
    overlay_bins: Bins
    interactive_bins: Bins
    finite_bins: Bins
    unmeasured_bins: Bins


@dataclass(slots=True)
class CatalogBase:
    catalog: Objects
    index: DrawIndex
    names: set[str]
    coordinates: set[tuple[float, float]]
    cap: float
    selected: SkyAtlasObject | None
    tile: float
    max_static: int
    catalog_order: tuple[tuple[float, str], ...]
    star_order: tuple[tuple[float, str], ...]
    overlay_order: tuple[tuple[float, str], ...]
    vertices: np.ndarray


@dataclass(slots=True)
class PreparedStarField:
    raw: Objects
    members: frozenset[SkyAtlasObject]
    additions: Objects
    catalog: Objects
    index: DrawIndex
    static_stars: Objects
    static_ids: dict[int, int]
    static_limit: float
    vertices: np.ndarray
    arrival_stars: Objects
    arrival_rows: np.ndarray
    arrival_set: frozenset[SkyAtlasObject]

    def vertices_for_fade(self, offsets: dict[SkyAtlasObject, float]) -> np.ndarray:
        if not offsets or not self.arrival_stars:
            return self.vertices
        # A cached field can return during a different fade. Keep the template intact.
        data = self.vertices.copy()
        data[self.arrival_rows, 9] = [offsets.get(star, 1.) for star in self.arrival_stars]
        return data

    def vertices_for_uniform_fade(self, offset: float) -> np.ndarray:
        if not self.arrival_rows.size or offset >= 1.0:
            return self.vertices
        data = self.vertices.copy()
        data[self.arrival_rows, 9] = np.float32(offset)
        return data


def load_draw_catalog(root: Path, field: StarField, base: CatalogBase, cancel: Event,
                      paint_idle: Event | None = None) -> PreparedStarField | None:
    def checkpoint():
        # Prioritize an interactive paint, but keep building even if paints
        # arrive continuously. The UI never waits for this worker.
        if paint_idle is not None and not paint_idle.is_set():
            paint_idle.wait(timeout=0.008)
        elif paint_idle is not None:
            # A zero-duration yield can immediately reacquire the interpreter
            # on Windows while Qt is returning from a native graphics call.
            sleep(0.0005)
        if cancel.is_set():
            raise CancelledError

    try:
        stars = read_cached_star_field(root, field, cancel=cancel, checkpoint=checkpoint)
        if cancel.is_set():
            return None
        return prepare_draw_catalog(stars, base, checkpoint=checkpoint)
    except CancelledError:
        return None


def ordered(objects) -> Objects:
    # Two stable passes avoid allocating a tracked (magnitude, name) tuple per star.
    items = sorted(objects, key=lambda obj: obj.name.casefold())
    items.sort(key=lambda obj: magnitude_sort_key(obj.magnitude))
    return tuple(items)


def draw_order(obj: SkyAtlasObject) -> tuple[float, str]:
    return magnitude_sort_key(obj.magnitude), obj.name.casefold()


def static_stars(stars: Objects, maximum: int) -> tuple[Objects, float]:
    if len(stars) <= maximum:
        return stars, math.inf
    stop = bisect_right(stars, 9.5, key=lambda obj: magnitude_sort_key(obj.magnitude))
    return (stars[:stop] if stop <= maximum else ()), 9.5


def pack_stars(stars: Objects, start: int = 0, *, checkpoint: Callable[[], None] | None = None) -> np.ndarray:
    count = len(stars)
    if checkpoint is None or count <= 2048:
        ids = np.arange(start + 1, start + count + 1, dtype=np.uint32)
        return StarRenderer.pack_ordered_catalog(stars, [magnitude_sort_key(s.magnitude) for s in stars], ids)
    out = np.empty((count, 10), dtype=np.float32)
    chunk_size = 2048
    for offset in range(0, count, chunk_size):
        checkpoint()
        end = min(count, offset + chunk_size)
        chunk = stars[offset:end]
        ids = np.arange(start + offset + 1, start + end + 1, dtype=np.uint32)
        out[offset:end] = StarRenderer.pack_ordered_catalog(
            chunk, [magnitude_sort_key(s.magnitude) for s in chunk], ids
        )
    return out


def build_index(objects: Objects, tile: float, *, checkpoint: Callable[[], None] | None = None) -> DrawIndex:
    all_bins, star_bins, overlay_bins, interactive_bins, finite_bins, unmeasured_bins = {}, {}, {}, {}, {}, {}
    stars, overlays = [], []
    for i, obj in enumerate(objects):
        if checkpoint is not None and i % 256 == 0:
            checkpoint()
        key = spatial_bin_key(obj.ra_deg, obj.dec_deg, tile)
        all_bins.setdefault(key, []).append(obj)
        if obj.object_type.casefold() == "star":
            stars.append(obj)
            star_bins.setdefault(key, []).append(obj)
            if not (obj.searchable or obj.label_visible or obj.selectable):
                continue
            interactive_bins.setdefault(key, []).append(obj)
        else:
            bins = unmeasured_bins if obj.magnitude is None else finite_bins
            bins.setdefault(key, []).append(obj)
        overlays.append(obj)
        overlay_bins.setdefault(key, []).append(obj)

    def freeze(bins):
        return {key: tuple(items) for key, items in bins.items()}

    return DrawIndex(objects, tuple(stars), tuple(overlays), freeze(all_bins), freeze(star_bins),
                     freeze(overlay_bins), freeze(interactive_bins), freeze(finite_bins), freeze(unmeasured_bins))


def prepare_base(objects: Objects, cap: float, selected: SkyAtlasObject | None,
                 tile: float, max_static: int) -> CatalogBase:
    catalog = ordered(objects)
    stars = [obj for obj in catalog if obj.object_type.casefold() == "star"]
    names = {name.casefold() for star in stars for name in (star.name, *star.aliases)}
    coordinates = {(round(star.ra_deg, 4), round(star.dec_deg, 4)) for star in stars}
    index = build_index(drawn_objects(catalog, cap, selected), tile)
    base_stars, _ = static_stars(index.stars, max_static)
    return CatalogBase(catalog, index, names, coordinates, cap, selected, tile, max_static,
                       tuple(map(draw_order, catalog)), tuple(map(draw_order, index.stars)),
                       tuple(map(draw_order, index.overlays)), pack_stars(base_stars))


def merge_objects(base: Objects, extra: Objects, base_order: tuple[tuple[float, str], ...] | None = None) -> Objects:
    if not base or not extra:
        return base or extra
    # The startup stars are the bright prefix of most individual sky bins.
    # Both inputs already use the same magnitude/name ordering.
    last, first = base[-1], extra[0]
    if draw_order(last) <= draw_order(first):
        return base + extra
    if base_order is not None:
        # The global catalog and its overlay/star subsets are shared by every
        # field. Copy their sorted runs intact between incoming field stars.
        merged = []
        pos = 0
        for obj in extra:
            end = bisect_right(base_order, draw_order(obj), lo=pos)
            if end > pos:
                merged.extend(base[pos:end])
                pos = end
            merged.append(obj)
        merged.extend(base[pos:])
        return tuple(merged)
    return ordered((*base, *extra))


def merge_bins(base: Bins, extra: Bins) -> Bins:
    if not extra:
        return base
    result = base.copy()
    for key, stars in extra.items():
        result[key] = merge_objects(base.get(key, ()), stars)
    return result


def prepare_draw_catalog(raw: Objects, base: CatalogBase, *, checkpoint: Callable[[], None] | None = None) -> PreparedStarField:
    new_stars = []
    for start in range(0, len(raw), 256):
        if checkpoint is not None:
            checkpoint()
        for star in raw[start:start + 256]:
            if (round(star.ra_deg, 4), round(star.dec_deg, 4)) in base.coordinates:
                continue
            if star.name.casefold() in base.names or (star.aliases and any(a.casefold() in base.names for a in star.aliases)):
                continue
            new_stars.append(star)
    additions = ordered(new_stars)
    index = base.index
    catalog = merge_objects(base.catalog, additions, base.catalog_order)
    extra_stars = ()
    if additions:
        extra_drawn = drawn_objects(additions, base.cap, base.selected)
        if extra_drawn:
            extra = build_index(extra_drawn, base.tile, checkpoint=checkpoint)
            if checkpoint is not None:
                checkpoint()
            extra_stars = extra.stars
            index = DrawIndex(
                catalog if len(catalog) == len(index.objects) + len(extra.objects) else merge_objects(index.objects, extra.objects),
                merge_objects(index.stars, extra.stars, base.star_order),
                merge_objects(index.overlays, extra.overlays, base.overlay_order),
                merge_bins(index.object_bins, extra.object_bins), merge_bins(index.star_bins, extra.star_bins),
                merge_bins(index.overlay_bins, extra.overlay_bins), merge_bins(index.interactive_bins, extra.interactive_bins),
                merge_bins(index.finite_bins, extra.finite_bins), merge_bins(index.unmeasured_bins, extra.unmeasured_bins),
            )
    if checkpoint is not None:
        checkpoint()
    stars, static_limit = static_stars(index.stars, base.max_static)
    ids = {id(star): i for i, star in enumerate(stars, 1) if star.searchable or star.label_visible or star.selectable}
    # Prefix stars retain their draw IDs and twinkle seeds across the merge.
    prefix = min(len(base.vertices), len(stars))
    if extra_stars:
        prefix = min(prefix, bisect_right(base.star_order, draw_order(extra_stars[0])))
    vertices = base.vertices[:prefix]
    if prefix < len(stars):
        packed_tail = (
            pack_stars(stars[prefix:], prefix)
            if checkpoint is None
            else pack_stars(stars[prefix:], prefix, checkpoint=checkpoint)
        )
        vertices = np.concatenate((vertices, packed_tail))
    if not additions or prefix >= len(stars):
        arrival_rows = np.empty((0,), dtype=np.intp)
        arrival_stars: Objects = ()
    elif prefix == len(base.vertices) and (len(stars) - prefix) == len(extra_stars) and len(extra_stars) == len(additions):
        arrival_rows = np.arange(prefix, len(stars), dtype=np.intp)
        arrival_stars = stars[prefix:]
    else:
        addition_ids = {id(star) for star in additions}
        if checkpoint is not None:
            checkpoint()
        arrival_rows = np.fromiter((i for i in range(prefix, len(stars)) if id(stars[i]) in addition_ids), dtype=np.intp)
        arrival_stars = tuple(stars[i] for i in arrival_rows)
    if checkpoint is not None:
        checkpoint()
    return PreparedStarField(
        raw=raw, members=frozenset(raw), additions=additions, catalog=catalog, index=index,
        static_stars=stars, static_ids=ids, static_limit=static_limit, vertices=vertices,
        arrival_stars=arrival_stars, arrival_rows=arrival_rows, arrival_set=frozenset(arrival_stars),
    )
