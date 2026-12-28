"""What the user has imaged, object by object: names, true frames on the sky, nights, and exposures.

Folders say where files are, not what they show, so images are grouped by the object they name and by where they
point. Everything here comes from the Observation Deck library. No image is opened and nothing is written.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
import math
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from photometry_app.core.deck_science import separation_arcsec
from photometry_app.core.observation_deck import DeckImage, ImageKind, ObservationDeckLibrary, counting_frames, is_trash_folder, path_key
from photometry_app.core.sky_atlas import load_sky_atlas_search_objects


FILTER_ORDER = ("L", "R", "G", "B", "Ha", "OIII", "SII")
OTHER_FILTER = "Other"

_NIGHT_GAP = timedelta(hours=6)
_NAME_RADIUS_DEG = 6.0
_STRAY_SHARE = 0.05
_STRAY_DISTANCE_DEG = 30.0  # Farther than any set of mosaic panels reaches.
_FRAME_KINDS = frozenset(
    {
        ImageKind.LIGHT_SUBFRAME,
        ImageKind.CALIBRATED_LIGHT,
        ImageKind.REGISTERED_LIGHT,
        ImageKind.NORMALIZED_LIGHT,
        ImageKind.INTEGRATION,
    }
)
_GENERIC_NAME = re.compile(
    r"(?:lights?|raws?|subs?|images?|captures?|snapshots?|sessions?|targets?|objects?|fov|unknown|none|n/?a|astro\w*|"
    r"deep ?sky|\d{4}(?:[-_ .]\d{1,2}){0,2}|\d{8}|\d{1,3})",
    re.IGNORECASE,
)
_CATALOG_NAME = re.compile(r"\s*(messier|m|ngc|ic|caldwell|c|sh ?2|barnard|b|abell|arp|ldn|lbn|vdb)[\s_-]*(\d+[a-z]?)\b", re.IGNORECASE)
_CATALOG_LABEL = {"messier": "M", "m": "M", "ngc": "NGC ", "ic": "IC ", "caldwell": "C", "c": "C", "sh2": "Sh2-", "barnard": "B", "b": "B",
                  "abell": "Abell ", "arp": "Arp ", "ldn": "LDN ", "lbn": "LBN ", "vdb": "vdB "}


@dataclass(frozen=True, slots=True)
class DeckFrame:
    """One field of view. Corners follow the stored image: first row and column, then around its edge."""

    ra_deg: float
    dec_deg: float
    width_deg: float
    height_deg: float
    rotation_deg: float
    rows_clockwise: bool
    solved: bool
    setup: str
    image: DeckImage
    image_count: int

    def corner_offsets(self) -> tuple[tuple[float, float], ...]:
        """Corner positions in degrees from the center, as (right, up) on a north-up, east-left chart."""
        angle = math.radians(self.rotation_deg)
        cx, cy = math.cos(angle), math.sin(angle)
        rx, ry = (cy, -cx) if self.rows_clockwise else (-cy, cx)
        half_w, half_h = self.width_deg / 2.0, self.height_deg / 2.0
        return tuple(
            (a * half_w * cx + b * half_h * rx, a * half_w * cy + b * half_h * ry)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        )


@dataclass(frozen=True, slots=True)
class ExposureGroup:
    filter_name: str
    exposure_seconds: float
    count: int

    @property
    def total_seconds(self) -> float:
        return self.exposure_seconds * self.count

    @property
    def text(self) -> str:
        return f"{self.count:,} × {self.exposure_seconds:g} s"


@dataclass(frozen=True, slots=True)
class DeckNight:
    night: date
    object_key: str
    object_name: str
    exposures: tuple[ExposureGroup, ...]
    folders: tuple[Path, ...]

    @property
    def total_seconds(self) -> float:
        return sum(group.total_seconds for group in self.exposures)


@dataclass(frozen=True, slots=True)
class DeckObject:
    key: str
    name: str
    common_name: str
    ra_deg: float | None
    dec_deg: float | None
    constellation: str
    frames: tuple[DeckFrame, ...]
    images: tuple[DeckImage, ...]
    exposures: tuple[ExposureGroup, ...]
    nights: tuple[DeckNight, ...]
    equipment: tuple[str, ...]
    folder: Path
    all_images: tuple[DeckImage, ...]

    @property
    def total_seconds(self) -> float:
        return sum(group.total_seconds for group in self.exposures)

    @property
    def seconds_by_filter(self) -> dict[str, float]:
        return seconds_by_filter(self.exposures)

    @property
    def last_night(self) -> date | None:
        return self.nights[0].night if self.nights else None

    @property
    def first_night(self) -> date | None:
        return self.nights[-1].night if self.nights else None

    def matches(self, text: str) -> bool:
        wanted = _key(text)
        return not wanted or wanted in _key(self.name) or wanted in _key(self.common_name)


def seconds_by_filter(groups: Sequence[ExposureGroup]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for group in groups:
        totals[group.filter_name] += group.total_seconds
    return dict(sorted(totals.items(), key=lambda item: filter_rank(item[0])))


def filter_rank(name: str) -> tuple[int, str]:
    return (FILTER_ORDER.index(name), "") if name in FILTER_ORDER else (len(FILTER_ORDER), name.casefold())


def build_deck_objects(library: ObservationDeckLibrary, *, timezone: str = "UTC") -> tuple[DeckObject, ...]:
    """Every object in the library, most recently imaged first. Excluded images and calibration frames are left out."""
    pool = [image for image in library.counted() if image.kind in _FRAME_KINDS]
    counted = {path_key(image.path) for image in counting_frames(pool)}
    nights = _night_labels(pool, timezone)
    objects = [_build_object(name, common, members, counted, nights) for name, common, members in _group_by_object(pool)]
    named = _with_constellations([item for item in objects if item is not None])
    return tuple(sorted(named, key=lambda item: (-(item.last_night or date.min).toordinal(), item.name.casefold())))


def merged_exposures(objects: Sequence[DeckObject]) -> tuple[ExposureGroup, ...]:
    totals: Counter[tuple[str, float]] = Counter()
    for item in objects:
        for group in item.exposures:
            totals[(group.filter_name, group.exposure_seconds)] += group.count
    return _exposure_groups(totals)


def night_count(objects: Sequence[DeckObject]) -> int:
    return len({night.night for item in objects for night in item.nights})


# Grouping


def _group_by_object(images: Sequence[DeckImage]) -> list[tuple[str, str, list[DeckImage]]]:
    groups: dict[str, list[tuple[str, str, list[DeckImage]]]] = defaultdict(list)
    unnamed: list[DeckImage] = []
    cache: dict[tuple[str | None, str], tuple[str, str] | None] = {}
    for image in images:
        source = (image.object_name, image.target_name)
        if source not in cache:
            cache[source] = _object_name(image)
        found = cache[source]
        if found is None:
            unnamed.append(image)
            continue
        name, common = found
        for _name, _common, members in groups[_key(name)]:
            if _near(members[0], image, _NAME_RADIUS_DEG):
                members.append(image)
                break
        else:
            groups[_key(name)].append((name, common, [image]))
    result = [group for same_name in groups.values() for group in _join_strays(same_name)]
    # Images that name nothing useful join whatever they point at. Without a position either, such as a camera's small
    # JPEG copies, they join the object their folder is named after, or else the one most of the folder shows.
    folders: dict[object, Counter[int]] = defaultdict(Counter)
    for index, (_n, _c, members) in enumerate(result):
        for member in members:
            for folder in _folder_keys(member):
                folders[folder][index] += 1
    for image in sorted(unnamed, key=lambda image: image.ra_deg is None):
        if image.ra_deg is None:
            if is_trash_folder(image.target_name):
                continue  # Deleted files that say nothing about themselves.
            shown = next((folders[key] for key in _folder_keys(image) if key in folders), None)
            home = max(shown, key=lambda index: (_key(result[index][0]) == _key(image.target_name), shown[index])) if shown else None
        else:
            home = next((index for index, (_n, _c, members) in enumerate(result) if _points_into(members[0], image)), None)
        if home is None:
            home = len(result)
            name, common = _name_from_position(image) or (image.target_name, "")
            result.append((name, common, []))
        result[home][2].append(image)
        for folder in _folder_keys(image):
            folders[folder][home] += 1
    return result


def _join_strays(groups: list[tuple[str, str, list[DeckImage]]]) -> list[tuple[str, str, list[DeckImage]]]:
    """A few images far from the rest of their folder, under the same name, have a wrong plate solution."""
    main = max(groups, key=lambda group: len(group[2]))
    folders = {image.target_key for image in main[2]}
    kept = []
    for group in groups:
        few = group is not main and len(group[2]) <= _STRAY_SHARE * len(main[2])
        if few and not _near(main[2][0], group[2][0], _STRAY_DISTANCE_DEG) and all(image.target_key in folders for image in group[2]):
            main[2].extend(group[2])
        else:
            kept.append(group)
    return kept


def _folder_keys(image: DeckImage) -> tuple[object, ...]:
    """The target folder, and its name alone for the same folder on another drive. "Lights" alone could be anyone's."""
    name = " ".join(image.target_name.split()).casefold()
    return (image.target_key,) if _GENERIC_NAME.fullmatch(name) else (image.target_key, name)


def _near(a: DeckImage, b: DeckImage, radius_deg: float) -> bool:
    if a.ra_deg is None or b.ra_deg is None:
        return True
    return separation_arcsec(a.ra_deg, a.dec_deg or 0.0, b.ra_deg, b.dec_deg or 0.0) <= radius_deg * 3600.0


def _points_into(a: DeckImage, b: DeckImage) -> bool:
    if a.ra_deg is None or b.ra_deg is None:
        return False
    return _near(a, b, max(0.1, 0.5 * min(_radius_deg(a), _radius_deg(b))))


def _radius_deg(image: DeckImage) -> float:
    return math.hypot(image.width or 0, image.height or 0) * (image.pixel_scale_arcsec or 0.0) / 7200.0


def _object_name(image: DeckImage) -> tuple[str, str] | None:
    # A folder name counts only when it names a known object. Otherwise the images' position decides.
    for raw, is_folder in ((image.object_name, False), (image.target_name, True)):
        text = " ".join(str(raw or "").replace("_", " ").split())
        if not text or _GENERIC_NAME.fullmatch(text):
            continue
        entry = _catalog().get(_key(text))
        if entry is not None:
            return entry
        match = _CATALOG_NAME.match(text)
        if match is not None:
            label = _CATALOG_LABEL[match.group(1).casefold().replace(" ", "")] + match.group(2).upper()
            return _catalog().get(_key(label), (label, ""))
        if not is_folder:
            return text, ""
    return None


def _name_from_position(image: DeckImage) -> tuple[str, str] | None:
    if image.ra_deg is None or image.dec_deg is None:
        return None
    reach = max(0.1, 0.4 * _radius_deg(image)) * 3600.0
    best = min(
        (
            (item.magnitude if item.magnitude is not None else 99.0, item.name)
            for item in _deep_sky()
            if abs(item.dec_deg - image.dec_deg) * 3600.0 <= reach
            and separation_arcsec(item.ra_deg, item.dec_deg, image.ra_deg, image.dec_deg) <= reach
        ),
        default=None,
    )
    return _catalog().get(_key(best[1])) if best is not None else None


@lru_cache(maxsize=1)
def _deep_sky() -> tuple:
    return tuple(item for item in load_sky_atlas_search_objects(None) if "star" not in item.object_type.casefold() or "cluster" in item.object_type.casefold())


@lru_cache(maxsize=1)
def _catalog() -> dict[str, tuple[str, str]]:
    """Every known alias of a deep-sky object, mapped to its short designation and its common name."""
    names: dict[str, tuple[str, str]] = {}
    for item in _deep_sky():
        aliases = [alias for alias in (item.name, *item.aliases) if alias]
        codes = [_CATALOG_LABEL[m.group(1).casefold().replace(" ", "")] + m.group(2).upper()
                 for alias in aliases if (m := _CATALOG_NAME.fullmatch(alias)) is not None]
        code = min(codes, key=lambda value: (not re.fullmatch(r"M\d+", value), not value.startswith("NGC"), len(value)), default=item.name)
        common = next((alias for alias in aliases if _CATALOG_NAME.match(alias) is None), "")
        if common and not re.match(r"M\d|NGC |IC |C\d", code):
            code = common  # People say Horsehead Nebula, not B33.
        for alias in (*aliases, *codes):
            known = names.get(_key(alias))
            if known is None or (not known[1] and common):
                names[_key(alias)] = (code, common if common != code else "")
    return names


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).casefold()).replace("messier", "m")


# One object


def _build_object(name: str, common: str, members: list[DeckImage], counted: set[str], nights: dict[str, date]) -> DeckObject | None:
    images = tuple(image for image in members if path_key(image.path) in counted)
    frames = _frames(images or members)
    placed = frames[0] if frames else None
    key = _key(name) or path_key(members[0].path)
    if placed is not None:
        key += f"@{placed.ra_deg:.0f}{placed.dec_deg:+.0f}"
    totals: Counter[tuple[str, float]] = Counter(_exposure_key(image) for image in images)
    by_night: dict[date, list[DeckImage]] = defaultdict(list)
    for image in images:
        by_night[nights.get(path_key(image.path)) or image.observation_date or date.min].append(image)
    night_rows = tuple(
        DeckNight(
            night=night,
            object_key=key,
            object_name=name,
            exposures=_exposure_groups(Counter(_exposure_key(image) for image in group)),
            folders=tuple(sorted({image.path.parent for image in group}, key=lambda path: str(path).casefold())),
        )
        for night, group in sorted(by_night.items(), reverse=True)
    )
    gear = Counter(_equipment(image) for image in images or members)
    return DeckObject(
        key=key,
        name=name,
        common_name=common,
        ra_deg=placed.ra_deg if placed else None,
        dec_deg=placed.dec_deg if placed else None,
        constellation="",
        frames=frames,
        images=images,
        exposures=_exposure_groups(totals),
        nights=night_rows,
        equipment=tuple(text for text, _count in gear.most_common() if text),
        folder=_common_folder(images or members),
        all_images=tuple(members),
    )


def _exposure_key(image: DeckImage) -> tuple[str, float]:
    return image.filter_name or OTHER_FILTER, round(float(image.exposure_seconds or 0.0), 3)


def _exposure_groups(totals: Counter[tuple[str, float]]) -> tuple[ExposureGroup, ...]:
    ordered = sorted(totals.items(), key=lambda item: (filter_rank(item[0][0]), -item[0][1]))
    return tuple(ExposureGroup(name, seconds, count) for (name, seconds), count in ordered)


def _equipment(image: DeckImage) -> str:
    return ", ".join(part for part in (image.telescope, image.instrument) if part)


def _common_folder(images: Sequence[DeckImage]) -> Path:
    parents = [str(image.path.parent) for image in images]
    try:
        return Path(os.path.commonpath(parents))
    except ValueError:  # Different drives.
        return Path(Counter(parents).most_common(1)[0][0])


def _frames(images: Sequence[DeckImage]) -> tuple[DeckFrame, ...]:
    """Distinct fields of view, most used first. Dithered images of one framing count as one frame."""
    kept: list[tuple[DeckImage, list[DeckImage]]] = []
    # Solved images first: they are the ones that know their angle.
    for image in sorted(images, key=lambda item: (item.rotation_deg is None, path_key(item.path))):
        if image.ra_deg is None or image.dec_deg is None or not image.pixel_scale_arcsec or not image.width or not image.height:
            continue
        for anchor, members in kept:
            if _same_framing(anchor, image):
                members.append(image)
                break
        else:
            kept.append((image, [image]))
    kept.sort(key=lambda item: -len(item[1]))
    return tuple(
        DeckFrame(
            ra_deg=float(anchor.ra_deg),  # type: ignore[arg-type]
            dec_deg=float(anchor.dec_deg),  # type: ignore[arg-type]
            width_deg=anchor.width * anchor.pixel_scale_arcsec / 3600.0,  # type: ignore[operator]
            height_deg=anchor.height * anchor.pixel_scale_arcsec / 3600.0,  # type: ignore[operator]
            rotation_deg=anchor.rotation_deg if anchor.rotation_deg is not None else 0.0,
            rows_clockwise=anchor.rows_clockwise if anchor.rotation_deg is not None else True,
            solved=anchor.rotation_deg is not None,
            setup=_equipment(anchor),
            image=anchor,
            image_count=len(members),
        )
        for anchor, members in kept[:24]
    )


def _same_framing(a: DeckImage, b: DeckImage) -> bool:
    size_a, size_b = _radius_deg(a), _radius_deg(b)
    if not size_b or abs(size_a / size_b - 1.0) > 0.05 or not _near(a, b, 0.2 * min(size_a, size_b)):
        return False
    if a.rotation_deg is None or b.rotation_deg is None:
        return True
    # A meridian flip turns the camera half way around and covers the same sky.
    return abs(math.remainder(a.rotation_deg - b.rotation_deg, 180.0)) <= 5.0


def _night_labels(images: Sequence[DeckImage], timezone: str) -> dict[str, date]:
    """The evening each image belongs to. UTC dates change mid-session for much of the world, so gaps separate nights."""
    try:
        zone = ZoneInfo(timezone or "UTC")
    except Exception:
        zone = UTC  # type: ignore[assignment]
    timed = sorted((image for image in images if image.observed_at is not None), key=lambda image: image.observed_at)
    labels: dict[str, date] = {}
    previous: datetime | None = None
    label = date.min
    for image in timed:
        moment = image.observed_at
        assert moment is not None
        if previous is None or moment - previous > _NIGHT_GAP:
            label = moment.astimezone(zone).date()
        previous = moment
        labels[path_key(image.path)] = label
    return labels


def _with_constellations(objects: list[DeckObject]) -> list[DeckObject]:
    placed = [item for item in objects if item.ra_deg is not None]
    if not placed:
        return objects
    from dataclasses import replace

    from astropy.coordinates import SkyCoord, get_constellation

    try:
        found = get_constellation(SkyCoord([item.ra_deg for item in placed], [item.dec_deg for item in placed], unit="deg"))
    except Exception:
        return objects
    names = {id(item): str(name) for item, name in zip(placed, found)}
    return [replace(item, constellation=names[id(item)]) if id(item) in names else item for item in objects]
