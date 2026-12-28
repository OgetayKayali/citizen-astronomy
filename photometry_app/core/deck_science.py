"""Science searches over the Observation Deck: plan which images can answer a question, run CAst's engine, vet the result.

Planning is deterministic and needs no network. A series is one patch of sky through one setup and filter, on
two or more nights. Running a series hands its images to Transient Finder and compares what it finds with known
objects. Nothing here writes to the user's folders, and images are never uploaded: only sky coordinates and times
go to the catalog services.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
import hashlib
import math
from pathlib import Path
import re

import numpy as np

from photometry_app.core.catalogs import CatalogService, summarize_catalog_service_error
from photometry_app.core.models import SolvedField
from photometry_app.core.observation_deck import (
    KIND_LABELS,
    DeckImage,
    ImageKind,
    ObservationDeckLibrary,
    path_key,
    separate_copies,
)
from photometry_app.core.scanner import is_differential_photometry_image_path
from photometry_app.core.settings import AppSettings
from photometry_app.core.sky_atlas import load_sky_atlas_search_objects
from photometry_app.core.solar_system import SkybotQueryService, SolarSystemQueryService
from photometry_app.core.transient import TransientCandidate, TransientSearchResult, search_transients_in_folder


SUPERNOVA = "supernova"
SEARCH_GOALS = {SUPERNOVA: "Supernova candidates"}

DEFAULT_FRAMES_PER_NIGHT = 3
DEFAULT_MAX_FRAMES = 40
DEFAULT_MAX_SERIES = 10

# UTC dates split one night in two for much of the world, so nights are separated by a gap instead.
_NIGHT_GAP = timedelta(hours=8)
_SHORT_BASELINE_DAYS = 3.0
_SAME_FIELD_FRACTION = 0.5
_SAME_SCALE_FRACTION = 0.03
# Least processed first. Resampled and normalized frames make subtraction noise harder to judge.
_KIND_PREFERENCE = (
    ImageKind.CALIBRATED_LIGHT,
    ImageKind.LIGHT_SUBFRAME,
    ImageKind.REGISTERED_LIGHT,
    ImageKind.NORMALIZED_LIGHT,
    ImageKind.INTEGRATION,
)

FOLLOW_UP = "follow_up"
CHECK = "check"
UNLIKELY = "unlikely"
GRADE_LABELS = {FOLLOW_UP: "Worth following up", CHECK: "Needs a check", UNLIKELY: "Probably not a supernova"}
_GRADE_ORDER = {FOLLOW_UP: 0, CHECK: 1, UNLIKELY: 2}

_GAIA_MATCH_ARCSEC = 2.5
_VARIABLE_MATCH_ARCSEC = 5.0
_SAME_OBJECT_ARCSEC = 3.0
_ASTEROID_MATCH_ARCSEC = 20.0  # Covers parallax, because the search uses Earth's center rather than the site.
_ASTEROID_RADIUS_DEG = 0.05
_MAX_ASTEROID_CHECKS = 12
_CHANGE_SIGMA = 3.0
_GALAXY_RADIUS_DEG = 0.25


class DeckSearchCancelled(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SearchSeries:
    series_id: str
    target: str
    folders: tuple[str, ...]
    setup: str
    filter_name: str | None
    kind: ImageKind
    ra_deg: float
    dec_deg: float
    radius_deg: float
    night_count: int
    first_night: date
    last_night: date
    span_days: float
    available_frames: int
    frames: tuple[Path, ...]
    notes: tuple[str, ...] = ()

    @property
    def filter_label(self) -> str:
        return self.filter_name or "Unlabelled"


@dataclass(frozen=True, slots=True)
class SkippedSeries:
    target: str
    filter_name: str | None
    setup: str
    images: int
    reason: str


@dataclass(frozen=True, slots=True)
class SearchPlan:
    goal: str
    series: tuple[SearchSeries, ...]
    skipped: tuple[SkippedSeries, ...]
    images_considered: int

    def select(self, series_ids: Iterable[str]) -> tuple[SearchSeries, ...]:
        by_id = {item.series_id: item for item in self.series}
        chosen: list[SearchSeries] = []
        for series_id in dict.fromkeys(series_ids):
            if series_id not in by_id:
                raise KeyError(series_id)
            chosen.append(by_id[series_id])
        return tuple(chosen)


@dataclass(slots=True)
class DeckCandidate:
    candidate_id: str
    series_id: str
    engine_id: str
    target: str
    filter_name: str
    ra_deg: float
    dec_deg: float
    grade: str
    behavior: str
    change_snr: float
    bright_nights: int
    bright_frames: int
    measured_nights: int
    measured_frames: int
    first_bright: str | None
    last_bright: str | None
    reasons: list[str] = field(default_factory=list)
    nearest_galaxy: str | None = None
    frames: list[str] = field(default_factory=list)
    # One [UTC time, flux, uncertainty, is bright] entry per measured image, for the brightness chart.
    curve: list[list] = field(default_factory=list)
    # [image, file holding its plate solution, UTC time] for an image before the change and one that shows it best.
    before: list[str] = field(default_factory=list)
    now: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SeriesOutcome:
    series_id: str
    target: str
    filter_name: str
    setup: str
    nights: int
    first_night: str
    last_night: str
    frames: int
    solved_frames: int = 0
    candidates: int = 0
    status: str = "searched"
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DeckSearchReport:
    goal: str
    created_at: str
    status: str
    series: list[SeriesOutcome]
    candidates: list[DeckCandidate]
    notes: list[str]
    not_searched: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "DeckSearchReport":
        data = dict(payload)
        data["series"] = [SeriesOutcome(**item) for item in data["series"]]  # type: ignore[union-attr]
        data["candidates"] = [DeckCandidate(**item) for item in data["candidates"]]  # type: ignore[union-attr]
        return cls(**data)  # type: ignore[arg-type]


@dataclass(slots=True)
class DeckSearchOutcome:
    report: DeckSearchReport
    # Full engine results by series, for opening a candidate in Transient Finder. Not saved.
    results: dict[str, TransientSearchResult]


GalaxyLookup = Callable[[float, float], str | None]


# Planning


def select_images(
    library: ObservationDeckLibrary,
    *,
    targets: Sequence[str] = (),
    filters: Sequence[str] = (),
    date_from: date | None = None,
    date_to: date | None = None,
) -> tuple[DeckImage, ...]:
    """Images the user has not excluded that match every given condition."""
    wanted_targets = [_name_key(item) for item in targets if _name_key(item)]
    wanted_filters = {item.strip().casefold() for item in filters if item.strip()}
    chosen: list[DeckImage] = []
    for image in library.counted():
        if wanted_targets and not any(_name_matches(want, image) for want in wanted_targets):
            continue
        if wanted_filters and (image.filter_name or "unlabelled").casefold() not in wanted_filters:
            continue
        if date_from is not None and (image.observation_date is None or image.observation_date < date_from):
            continue
        if date_to is not None and (image.observation_date is None or image.observation_date > date_to):
            continue
        chosen.append(image)
    return tuple(chosen)


def science_images(images: Iterable[DeckImage]) -> tuple[DeckImage, ...]:
    return tuple(
        image
        for image in images
        if image.kind in _KIND_PREFERENCE and not image.read_error and is_differential_photometry_image_path(image.path)
    )


def build_search_plan(
    images: Sequence[DeckImage],
    *,
    goal: str = SUPERNOVA,
    frames_per_night: int = DEFAULT_FRAMES_PER_NIGHT,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> SearchPlan:
    """Group images into comparable series and say why the rest cannot be compared."""
    if goal not in SEARCH_GOALS:
        raise ValueError(f"Unknown search {goal!r}.")
    # Two copies of one exposure would look like two images that agree.
    usable = tuple(image for kind in _KIND_PREFERENCE for image in separate_copies(item for item in science_images(images) if item.kind == kind)[0])
    series: list[SearchSeries] = []
    skipped: list[SkippedSeries] = []

    unplaced: dict[tuple[str, str | None, str], list[DeckImage]] = defaultdict(list)
    placed: dict[tuple[str, str | None], list[DeckImage]] = defaultdict(list)
    for image in usable:
        if image.ra_deg is None or image.dec_deg is None or not image.pixel_scale_arcsec or not image.width or not image.height:
            unplaced[(image.target_name, image.filter_name, image.instrument or "")].append(image)
        else:
            placed[((image.instrument or "").casefold(), image.filter_name)].append(image)
    for (target, filter_name, instrument), group in unplaced.items():
        skipped.append(
            SkippedSeries(
                target, filter_name, instrument or "Unknown camera", len(group),
                "No sky position or image scale in the headers. Plate-solve these images first.",
            )
        )

    for group in placed.values():
        for cluster in _same_field_clusters(group):
            found = _series_from_cluster(cluster, frames_per_night=max(1, frames_per_night), max_frames=max(4, max_frames))
            (series if isinstance(found, SearchSeries) else skipped).append(found)  # type: ignore[arg-type]
    # Long, well-sampled series first: they are the most likely to catch a supernova.
    series.sort(key=lambda item: (-min(item.night_count, 10), -item.span_days, item.target.casefold(), item.series_id))
    skipped.sort(key=lambda item: (-item.images, item.target.casefold(), item.filter_name or ""))
    return SearchPlan(goal=goal, series=tuple(series), skipped=tuple(skipped), images_considered=len(usable))


def _same_field_clusters(images: Sequence[DeckImage]) -> list[list[DeckImage]]:
    clusters: list[tuple[DeckImage, list[DeckImage]]] = []
    last = 0
    for image in sorted(images, key=lambda item: path_key(item.path)):
        order = [last, *(index for index in range(len(clusters)) if index != last)] if clusters else []
        for index in order:
            anchor, members = clusters[index]
            if _same_field(anchor, image):
                members.append(image)
                last = index
                break
        else:
            clusters.append((image, [image]))
            last = len(clusters) - 1
    return [members for _anchor, members in clusters]


def _same_field(a: DeckImage, b: DeckImage) -> bool:
    if abs(a.pixel_scale_arcsec / b.pixel_scale_arcsec - 1.0) > _SAME_SCALE_FRACTION:  # type: ignore[operator]
        return False
    limit = _SAME_FIELD_FRACTION * min(_field_radius(a), _field_radius(b))
    return separation_arcsec(a.ra_deg, a.dec_deg, b.ra_deg, b.dec_deg) <= limit * 3600.0  # type: ignore[arg-type]


def _field_radius(image: DeckImage) -> float:
    return math.hypot(image.width or 0, image.height or 0) * (image.pixel_scale_arcsec or 0.0) / 7200.0


def _series_from_cluster(cluster: list[DeckImage], *, frames_per_night: int, max_frames: int) -> SearchSeries | SkippedSeries:
    target = Counter(image.target_name for image in cluster).most_common(1)[0][0]
    folders = tuple(sorted({image.target_name for image in cluster}, key=str.casefold))
    filter_name = cluster[0].filter_name
    scale = float(np.median([image.pixel_scale_arcsec for image in cluster]))
    setup = f"{cluster[0].instrument or 'Unknown camera'}, {scale:.2f}″/px"

    def skip(reason: str) -> SkippedSeries:
        return SkippedSeries(target, filter_name, setup, len(cluster), reason)

    monochrome = [image for image in cluster if not image.is_mosaic]
    if not monochrome:
        return skip("Raw color-camera frames. Use Prepare OSC / Bayer, then add the prepared images to the deck.")
    timed = [image for image in monochrome if image.observed_at is not None]
    if not timed:
        return skip("No exposure time (DATE-OBS) in the headers.")
    best: tuple[ImageKind, list[list[DeckImage]]] | None = None
    for kind in _KIND_PREFERENCE:
        nights = _nights([image for image in timed if image.kind == kind])
        if nights and (best is None or len(nights) > len(best[1])):
            best = (kind, nights)
    assert best is not None
    kind, nights = best
    if len(nights) < 2:
        return skip("Imaged on one night only. A second night is needed to see a change.")
    frames = _sample_frames(nights, frames_per_night=frames_per_night, max_frames=max_frames)
    first = nights[0][0].observed_at
    last = nights[-1][-1].observed_at
    assert first is not None and last is not None
    span = (last - first).total_seconds() / 86400.0
    notes: list[str] = []
    if span < _SHORT_BASELINE_DAYS:
        notes.append(f"Only {span:.1f} days from first to last image. A supernova may not change enough to notice.")
    if kind == ImageKind.INTEGRATION:
        notes.append("Compares finished stacks. Each stack must come from different nights.")
    elif kind in (ImageKind.REGISTERED_LIGHT, ImageKind.NORMALIZED_LIGHT):
        notes.append(f"Only {KIND_LABELS[kind].casefold()} frames cover these nights.")
    anchor = frames[len(frames) // 2]
    paths = tuple(image.path for image in frames)
    available = sum(len(night) for night in nights)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{target}-{filter_name or 'nofilter'}".casefold()).strip("-")[:40] or "field"
    digest = hashlib.sha256("\n".join(path_key(path) for path in paths).encode("utf-8")).hexdigest()[:6]
    return SearchSeries(
        series_id=f"{slug}-{digest}",
        target=target,
        folders=folders,
        setup=setup,
        filter_name=filter_name,
        kind=kind,
        ra_deg=float(anchor.ra_deg),  # type: ignore[arg-type]
        dec_deg=float(anchor.dec_deg),  # type: ignore[arg-type]
        radius_deg=max(_field_radius(image) for image in frames),
        night_count=len(nights),
        first_night=first.date(),
        last_night=last.date(),
        span_days=span,
        available_frames=available,
        frames=paths,
        notes=tuple(notes),
    )


def _nights(images: Sequence[DeckImage]) -> list[list[DeckImage]]:
    ordered = sorted(images, key=lambda image: (image.observed_at, path_key(image.path)))
    nights: list[list[DeckImage]] = []
    for image in ordered:
        if nights and image.observed_at - nights[-1][-1].observed_at <= _NIGHT_GAP:  # type: ignore[operator]
            nights[-1].append(image)
        else:
            nights.append([image])
    return nights


def _sample_frames(nights: list[list[DeckImage]], *, frames_per_night: int, max_frames: int) -> list[DeckImage]:
    if len(nights) > max_frames:
        nights = _evenly(nights, max_frames)
    per_night = max(1, min(frames_per_night, max_frames // len(nights)))
    chosen: list[DeckImage] = []
    for night in nights:
        longest = max(image.exposure_seconds or 0.0 for image in night)
        deep = [image for image in night if (image.exposure_seconds or 0.0) >= 0.5 * longest]
        chosen.extend(_evenly(deep, per_night))
    return chosen


def _evenly(items: list, count: int) -> list:
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]


# Running


def run_deck_search(
    series: Sequence[SearchSeries],
    settings: AppSettings,
    *,
    goal: str = SUPERNOVA,
    catalog_service: CatalogService | None = None,
    galaxy_lookup: GalaxyLookup | None = None,
    engine: Callable[..., TransientSearchResult] = search_transients_in_folder,
    asteroid_service: SolarSystemQueryService | None = None,
    progress: Callable[[str], None] = lambda _message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> DeckSearchOutcome:
    """Search each series in turn. Stopping keeps the series that already finished."""
    # Without a key the engine can only solve locally, so no image leaves this computer.
    offline_settings = replace(settings, astrometry_api_key="")
    service = catalog_service or CatalogService(settings.cache_dir / "catalogs")
    outcomes: list[SeriesOutcome] = []
    candidates: list[DeckCandidate] = []
    results: dict[str, TransientSearchResult] = {}
    notes: list[str] = []
    status = "completed"
    for index, item in enumerate(series, start=1):
        if cancelled():
            status = "stopped"
            break
        prefix = f"[{index}/{len(series)}] {item.target} {item.filter_label}"
        progress(f"{prefix}: starting")
        outcome = SeriesOutcome(
            series_id=item.series_id, target=item.target, filter_name=item.filter_label, setup=item.setup,
            nights=item.night_count, first_night=item.first_night.isoformat(), last_night=item.last_night.isoformat(),
            frames=len(item.frames), notes=list(item.notes),
        )
        try:
            result = engine(
                item.frames[0].parent,
                offline_settings,
                image_paths=item.frames,
                edge_margin_fraction=0.02,
                catalog_service=service,
                progress_callback=lambda message, prefix=prefix: progress(f"{prefix}: {message}"),
                cancel_callback=cancelled,
            )
            found = _vet_series(item, result, service, galaxy_lookup, outcome, progress=lambda text, prefix=prefix: progress(f"{prefix}: {text}"))
        except Exception as exc:
            if cancelled():
                status = "stopped"
                break
            outcome.status = "failed"
            outcome.notes.append(str(exc).strip() or type(exc).__name__)
            outcomes.append(outcome)
            continue
        outcomes.append(outcome)
        candidates.extend(found)
        results[item.series_id] = result
    if candidates and status == "completed":
        _check_asteroids(candidates, asteroid_service or SkybotQueryService(), notes, progress, cancelled)
        if cancelled():
            status = "stopped"
            notes.append("Stopped before every asteroid check finished.")
    _link_filters(candidates)
    candidates.sort(key=lambda entry: (_GRADE_ORDER[entry.grade], -entry.bright_nights, -entry.change_snr))
    for number, entry in enumerate(candidates, start=1):
        entry.candidate_id = f"SN-{number:03d}"
    notes.append(
        "These are candidates, not discoveries. Blink the images, check the Transient Name Server, and confirm with a new image "
        "before reporting anything."
    )
    done = {outcome.series_id for outcome in outcomes}
    report = DeckSearchReport(
        goal=goal,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        status=status,
        series=outcomes,
        candidates=candidates,
        notes=notes,
        not_searched=[f"{item.target} {item.filter_label}" for item in series if item.series_id not in done],
    )
    return DeckSearchOutcome(report=report, results=results)


def _vet_series(
    item: SearchSeries,
    result: TransientSearchResult,
    service: CatalogService,
    galaxy_lookup: GalaxyLookup | None,
    outcome: SeriesOutcome,
    *,
    progress: Callable[[str], None],
) -> list[DeckCandidate]:
    outcome.solved_frames = result.solved_frame_count
    outcome.candidates = len(result.candidates)
    if result.solved_frame_count < 2:
        outcome.status = "not_searched"
        outcome.notes.append(
            f"Only {result.solved_frame_count} of {result.total_files} images have a usable plate solution, so nothing was compared."
        )
        outcome.notes.extend(result.notes[:3])
        return []
    if result.solved_frame_count < result.total_files:
        outcome.notes.append(f"{result.total_files - result.solved_frame_count} of {result.total_files} images had no usable plate solution.")
    outcome.notes.extend(note for note in result.notes if "capped" in note or "Check WCS" in note)
    if not result.candidates:
        return []
    gaia_checked = result.catalog_star_count > 0
    if not gaia_checked:
        outcome.notes.append("Gaia returned no stars, so ordinary stars could not be ruled out.")
    variables: list | None = None
    query = getattr(service, "query_variable_stars", None)
    if callable(query):
        progress("Comparing with known variable stars")
        try:
            variables = query(item.ra_deg, item.dec_deg, min(5.0, item.radius_deg * 1.1))
        except Exception as exc:
            outcome.notes.append(f"Known variable stars could not be checked: {summarize_catalog_service_error(exc)}")
    solutions = {frame.source_path: frame.wcs_path or frame.source_path for frame in result.frame_results}
    return [
        assess_candidate(
            candidate, item, variables=variables, gaia_checked=gaia_checked, galaxy_lookup=galaxy_lookup, solutions=solutions
        )
        for candidate in result.candidates
    ]


def assess_candidate(
    candidate: TransientCandidate,
    item: SearchSeries,
    *,
    variables: Sequence | None,
    gaia_checked: bool,
    galaxy_lookup: GalaxyLookup | None = None,
    solutions: dict[Path, Path] | None = None,
) -> DeckCandidate:
    """Judge one engine candidate by its light curve and by what is already known at that position."""
    curve = _night_curve(candidate)
    entry = DeckCandidate(
        candidate_id="",
        series_id=item.series_id,
        engine_id=candidate.candidate_id,
        target=item.target,
        filter_name=item.filter_label,
        ra_deg=float(candidate.ra_deg),
        dec_deg=float(candidate.dec_deg),
        grade=CHECK,
        behavior=curve.behavior,
        change_snr=round(float(candidate.variability_snr), 1),
        bright_nights=curve.bright_nights,
        bright_frames=curve.bright_frames,
        measured_nights=curve.nights,
        measured_frames=len(candidate.measurements),
        first_bright=curve.first_bright.isoformat() if curve.first_bright else None,
        last_bright=curve.last_bright.isoformat() if curve.last_bright else None,
        frames=[str(path) for path in candidate.blink_paths],
    )
    timed = sorted((m for m in candidate.measurements if m.observation_time is not None), key=lambda m: m.observation_time)
    entry.curve = [
        [m.observation_time.isoformat(), float(m.flux), float(m.flux_uncertainty), m.source_path in curve.bright_paths] for m in timed
    ]
    bright = [m for m in timed if m.source_path in curve.bright_paths]
    faint = [m for m in timed if m.source_path not in curve.bright_paths]
    if bright and faint:
        best = max(bright, key=lambda m: m.flux / m.flux_uncertainty if m.flux_uncertainty > 0 else 0.0)
        earlier = [m for m in faint if m.observation_time < bright[0].observation_time]
        base = earlier[-1] if earlier else faint[-1]
        known = solutions or {}
        entry.before, entry.now = (
            [str(m.source_path), str(known.get(m.source_path, m.source_path)), m.observation_time.isoformat()] for m in (base, best)
        )
    if galaxy_lookup is not None:
        try:
            entry.nearest_galaxy = galaxy_lookup(entry.ra_deg, entry.dec_deg)
        except Exception:
            entry.nearest_galaxy = None

    unlikely = False
    known = min(
        ((separation_arcsec(entry.ra_deg, entry.dec_deg, star.ra_deg, star.dec_deg), star.name) for star in variables or ()),
        default=None,
    )
    if known is not None and known[0] <= _VARIABLE_MATCH_ARCSEC:
        entry.reasons.append(f"Known variable star {known[1]}, {known[0]:.1f}″ away.")
        unlikely = True
    gaia = candidate.nearest_catalog_separation_arcsec
    if gaia is not None and gaia <= _GAIA_MATCH_ARCSEC:
        entry.reasons.append(f"On a Gaia source ({gaia:.1f}″): usually a variable star, sometimes a galaxy nucleus.")
        # A supernova can sit on a galaxy's core, so keep those for a person to judge.
        unlikely = unlikely or entry.nearest_galaxy is None
    if curve.bright_frames < 2:
        entry.reasons.append("Bright in one image only: often a cosmic ray, satellite, or asteroid.")
        unlikely = True
    if curve.episodes > 1:
        entry.reasons.append(f"Brightened {curve.episodes} separate times, which a supernova does not do.")
        unlikely = True
    if curve.bright_frames >= 2 and curve.bright_nights == 1:
        entry.reasons.append("Bright on one night only, so it could still be a slow asteroid.")
    if not gaia_checked:
        entry.reasons.append("Not compared with Gaia.")
    if variables is None:
        entry.reasons.append("Not compared with known variable stars.")
    if unlikely:
        entry.grade = UNLIKELY
    elif curve.bright_nights >= 2 and gaia_checked and variables is not None and (gaia is None or gaia > _GAIA_MATCH_ARCSEC):
        entry.grade = FOLLOW_UP
        entry.reasons.append(f"Stayed in place on {curve.bright_nights} nights, with no known star there.")
    return entry


@dataclass(frozen=True, slots=True)
class _NightCurve:
    nights: int
    bright_nights: int
    bright_frames: int
    episodes: int
    behavior: str
    first_bright: datetime | None
    last_bright: datetime | None
    bright_paths: frozenset[Path] = frozenset()


def _night_curve(candidate: TransientCandidate) -> _NightCurve:
    timed = sorted(
        (item for item in candidate.measurements if item.observation_time is not None and item.flux_uncertainty > 0),
        key=lambda item: item.observation_time,
    )
    nights: list[list] = []
    for item in timed:
        if nights and item.observation_time - nights[-1][-1].observation_time <= _NIGHT_GAP:
            nights[-1].append(item)
        else:
            nights.append([item])
    if not nights:
        return _NightCurve(0, 0, 0, 0, "unknown", None, None)
    averages: list[tuple[float, float]] = []
    for night in nights:
        weights = np.array([1.0 / item.flux_uncertainty**2 for item in night])
        flux = float(np.sum(weights * [item.flux for item in night]) / weights.sum())
        averages.append((flux, float(1.0 / math.sqrt(weights.sum()))))
    base, base_error = min(averages, key=lambda item: item[0])

    def is_bright(flux: float, error: float) -> bool:
        return flux - base > _CHANGE_SIGMA * math.hypot(error, base_error)

    night_flags = [is_bright(flux, error) for flux, error in averages]
    if any(night_flags):
        frames = [item for night, flag in zip(nights, night_flags) if flag for item in night if is_bright(item.flux, item.flux_uncertainty)]
    else:
        frames = [item for item in timed if is_bright(item.flux, item.flux_uncertainty)]
    episodes = sum(1 for index, flag in enumerate(night_flags) if flag and (index == 0 or not night_flags[index - 1]))
    absent = base < _CHANGE_SIGMA * base_error
    if not any(night_flags):
        behavior = "changed within a night"
    elif episodes > 1:
        behavior = "varies"
    elif not night_flags[0]:
        behavior = "appeared" if absent else "brightened"
    elif not night_flags[-1]:
        behavior = "disappeared" if absent else "faded"
    else:
        behavior = "varies"
    return _NightCurve(
        nights=len(nights),
        bright_nights=sum(night_flags),
        bright_frames=len(frames),
        episodes=episodes,
        behavior=behavior,
        first_bright=frames[0].observation_time if frames else None,
        last_bright=frames[-1].observation_time if frames else None,
        bright_paths=frozenset(item.source_path for item in frames),
    )


def _check_asteroids(
    candidates: list[DeckCandidate],
    service: SolarSystemQueryService,
    notes: list[str],
    progress: Callable[[str], None],
    cancelled: Callable[[], bool],
) -> None:
    """Anything still bright at the same place on another night cannot be an asteroid, so only check the rest."""
    pending = sorted(
        (entry for entry in candidates if entry.grade == CHECK and entry.bright_nights <= 1 and entry.first_bright),
        key=lambda entry: -entry.change_snr,
    )
    if len(pending) > _MAX_ASTEROID_CHECKS:
        notes.append(f"Only the strongest {_MAX_ASTEROID_CHECKS} of {len(pending)} one-night candidates were compared with known asteroids.")
    failed = 0
    for index, entry in enumerate(pending[:_MAX_ASTEROID_CHECKS], start=1):
        if cancelled():
            return
        progress(f"Checking known asteroids {index}/{min(len(pending), _MAX_ASTEROID_CHECKS)}")
        assert entry.first_bright is not None
        try:
            bodies = service.query_predictions(
                SolvedField(entry.ra_deg, entry.dec_deg, _ASTEROID_RADIUS_DEG, 1, 1, Path()),
                datetime.fromisoformat(entry.first_bright),
            )
        except Exception:
            failed += 1
            entry.reasons.append("Known asteroids could not be checked.")
            continue
        near = min(
            ((separation_arcsec(entry.ra_deg, entry.dec_deg, body.ra_deg, body.dec_deg), body.name) for body in bodies),
            default=None,
        )
        if near is not None and near[0] <= _ASTEROID_MATCH_ARCSEC:
            entry.grade = UNLIKELY
            entry.reasons.append(f"Known asteroid {near[1]} was {near[0]:.0f}″ away at the time.")
        else:
            entry.reasons.append("No known asteroid was there at the time.")
    if failed:
        notes.append(f"The asteroid service did not answer for {failed} candidate(s).")


def _link_filters(candidates: list[DeckCandidate]) -> None:
    for entry in candidates:
        others = sorted(
            {
                f"{other.target} {other.filter_name}"
                for other in candidates
                if other.series_id != entry.series_id
                and separation_arcsec(entry.ra_deg, entry.dec_deg, other.ra_deg, other.dec_deg) <= _SAME_OBJECT_ARCSEC
            }
        )
        if others:
            entry.reasons.append(f"Also found in {', '.join(others)}.")


# Helpers


def nearest_galaxy_lookup(cache_dir: Path | None = None) -> GalaxyLookup:
    """Name the closest cataloged galaxy to a position, from CAst's offline catalogs."""
    galaxies = [item for item in load_sky_atlas_search_objects(cache_dir) if item.object_type.casefold() == "galaxy"]
    ra = np.array([item.ra_deg for item in galaxies], dtype=float)
    dec = np.array([item.dec_deg for item in galaxies], dtype=float)

    def look_up(ra_deg: float, dec_deg: float) -> str | None:
        near = np.flatnonzero(np.abs(dec - dec_deg) <= _GALAXY_RADIUS_DEG)
        found = min(((separation_arcsec(ra_deg, dec_deg, ra[i], dec[i]), int(i)) for i in near), default=None)
        if found is None or found[0] > _GALAXY_RADIUS_DEG * 3600:
            return None
        distance = f"{found[0] / 60:.1f}′" if found[0] >= 60 else f"{found[0]:.0f}″"
        return f"{galaxies[found[1]].name}, {distance} from its center"

    return look_up


def separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    value = math.sin(math.radians(dec1 - dec2) / 2) ** 2
    value += math.cos(math.radians(dec1)) * math.cos(math.radians(dec2)) * math.sin(math.radians(ra1 - ra2) / 2) ** 2
    return 7200.0 * math.degrees(math.asin(math.sqrt(min(1.0, value))))


def transient_name_server_url(ra_deg: float, dec_deg: float) -> str:
    """A search for reported transients within 10 arcsec, for the user to open."""
    return f"https://www.wis-tns.org/search?ra={ra_deg:.6f}&decl={dec_deg:.6f}&radius=10&coords_unit=arcsec"


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).casefold()).replace("messier", "m")


def _name_matches(wanted: str, image: DeckImage) -> bool:
    for name in (image.target_name, image.object_name or ""):
        key = _name_key(name)
        # "m1" must not match "m101": the match may not end in the middle of a number.
        start = key.find(wanted)
        while start >= 0:
            end = start + len(wanted)
            if not (wanted[-1].isdigit() and key[end : end + 1].isdigit()):
                return True
            start = key.find(wanted, start + 1)
    return False
