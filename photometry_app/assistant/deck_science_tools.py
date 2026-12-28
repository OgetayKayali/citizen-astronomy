"""Observation Deck science tools: ask what was observed, plan a search over the archive, run it, and read the report."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
import threading
import time
from typing import Protocol

from photometry_app.assistant.tools import ActionPlan, ToolAccess, ToolCancelled, ToolContext, ToolDefinition, ToolFailure
from photometry_app.core.deck_science import (
    CHECK,
    DEFAULT_FRAMES_PER_NIGHT,
    DEFAULT_MAX_FRAMES,
    DEFAULT_MAX_SERIES,
    FOLLOW_UP,
    GRADE_LABELS,
    SEARCH_GOALS,
    SUPERNOVA,
    UNLIKELY,
    DeckCandidate,
    DeckSearchReport,
    SearchSeries,
    build_search_plan,
    select_images,
    transient_name_server_url,
)
from photometry_app.core.models import AppMode
from photometry_app.core.observation_deck import (
    KIND_LABELS,
    DeckImage,
    ObservationDeckLibrary,
    counting_frames,
    index_deck_images,
    path_key,
    update_deck_images,
)


_POLL_SECONDS = 0.5
_LOAD_TIMEOUT_SECONDS = 600
_MAX_SKIPPED_LISTED = 25
_GROUPINGS = ("target", "filter", "night", "month", "equipment")


@dataclass(frozen=True, slots=True)
class DeckSearchState:
    running: bool
    message: str = ""
    report: DeckSearchReport | None = None
    error: str = ""


class DeckScienceBridge(Protocol):
    """Implemented by the main window; every call runs on the UI thread."""

    def current_mode(self, cancel_event: threading.Event) -> AppMode: ...

    def mode_switch_notes(self, mode: AppMode, cancel_event: threading.Event) -> tuple[str, ...]: ...

    def deck_library(self, cancel_event: threading.Event) -> ObservationDeckLibrary | None: ...

    def deck_busy(self, cancel_event: threading.Event) -> bool: ...

    def open_deck(self, cancel_event: threading.Event) -> None: ...

    def store_deck_index(self, images: tuple[DeckImage, ...], cancel_event: threading.Event) -> None: ...

    def start_deck_search(self, series: tuple[SearchSeries, ...], goal: str, cancel_event: threading.Event) -> None: ...

    def deck_search_state(self, cancel_event: threading.Event) -> DeckSearchState: ...

    def cancel_deck_search(self) -> None: ...


def deck_science_tools(bridge: DeckScienceBridge, *, sleep: Callable[[float], None] = time.sleep) -> tuple[ToolDefinition, ...]:
    # Only series CAst itself planned in this chat can be run, so the model cannot make one up.
    planned: dict[str, SearchSeries] = {}

    def library(context: ToolContext) -> ObservationDeckLibrary:
        started = time.monotonic()
        while bridge.deck_busy(context.cancel_event):
            context.check_cancelled()
            context.progress("Waiting for the Observation Deck library")
            if time.monotonic() - started > _LOAD_TIMEOUT_SECONDS:
                raise ToolFailure("The Observation Deck is still busy. Try again when the scan finishes.")
            sleep(_POLL_SECONDS)
        found = bridge.deck_library(context.cancel_event)
        if found is None or not found.images:
            raise ToolFailure("The Observation Deck is empty. Add a master folder first with add_folder_to_observation_deck.")
        for root in found.root_paths:
            context.writer.protect(root)
        return found

    def chosen_images(found: ObservationDeckLibrary, arguments: dict[str, object]) -> tuple[DeckImage, ...]:
        images = select_images(
            found,
            targets=_texts(arguments.get("targets")),
            filters=_texts(arguments.get("filters")),
            date_from=_date(arguments.get("date_from"), "date_from"),
            date_to=_date(arguments.get("date_to"), "date_to"),
        )
        if not images:
            names = ", ".join(found.target_names()[:40])
            raise ToolFailure(f"No images in the deck match that. Targets in the deck: {names}.")
        return images

    def query(context: ToolContext, arguments: dict[str, object], _plan: ActionPlan | None) -> object:
        found = library(context)
        images = chosen_images(found, arguments)
        return observation_summary(counting_frames(images), group_by=str(arguments.get("group_by") or "target"), limit=int(arguments.get("limit", 40)))

    def plan_search(context: ToolContext, arguments: dict[str, object], _plan: ActionPlan | None) -> object:
        found = library(context)
        updated = index_deck_images(
            found.images,
            check_cancelled=context.check_cancelled,
            progress_callback=lambda index, total, _path: context.progress(f"Reading sky positions {index:,}/{total:,}"),
        )
        if updated:
            bridge.store_deck_index(updated, context.cancel_event)
            found = update_deck_images(found, updated)
        images = chosen_images(found, arguments)
        goal = str(arguments.get("goal") or SUPERNOVA)
        plan = build_search_plan(
            images,
            goal=goal,
            frames_per_night=int(arguments.get("frames_per_night", DEFAULT_FRAMES_PER_NIGHT)),
            max_frames=int(arguments.get("max_frames", DEFAULT_MAX_FRAMES)),
        )
        planned.update({item.series_id: item for item in plan.series})
        limit = int(arguments.get("limit", 30))
        result: dict[str, object] = {
            "goal": goal,
            "images_considered": plan.images_considered,
            "searchable_series": len(plan.series),
            "series": [series_summary(item) for item in plan.series[:limit]],
            "cannot_search": [
                {"target": item.target, "filter": item.filter_name or "Unlabelled", "images": item.images, "reason": item.reason}
                for item in plan.skipped[:_MAX_SKIPPED_LISTED]
            ],
            "next": f"Pick up to {DEFAULT_MAX_SERIES} series ids and call run_deck_search. Series are listed best first.",
        }
        if len(plan.series) > limit:
            result["note"] = f"Listing the best {limit} of {len(plan.series)} series."
        if len(plan.skipped) > _MAX_SKIPPED_LISTED:
            result["cannot_search_total"] = len(plan.skipped)
        return result

    def plan_run(context: ToolContext, arguments: dict[str, object]) -> ActionPlan:
        found = library(context)
        ids = list(dict.fromkeys(_texts(arguments["series"])))
        unknown = [item for item in ids if item not in planned]
        if unknown or not ids:
            raise ToolFailure(f"Unknown series: {', '.join(unknown) or 'none given'}. Call plan_deck_search and use the ids it returns.")
        series = tuple(planned[item] for item in ids)
        present = {path_key(image.path) for image in found.counted()}
        if any(path_key(path) not in present for item in series for path in item.frames):
            raise ToolFailure("The deck changed since this was planned. Call plan_deck_search again.")
        if bridge.deck_search_state(context.cancel_event).running:
            raise ToolFailure("The Observation Deck is already running a search.")
        goal = str(arguments.get("goal") or SUPERNOVA)
        frames = sum(len(item.frames) for item in series)
        details = [
            f"{item.target} {item.filter_label}: {len(item.frames)} images from {item.night_count} nights, "
            f"{item.first_night} to {item.last_night}"
            for item in series
        ]
        details.append("Runs on this computer. Images are only read and never uploaded.")
        details.append("Sky positions and times are sent to VizieR (Gaia, VSX) and SkyBoT to rule out known objects.")
        if bridge.current_mode(context.cancel_event) != AppMode.ASTRO_TOOLS:
            details.append("CAst switches to the Observation Deck.")
            details.extend(bridge.mode_switch_notes(AppMode.ASTRO_TOOLS, context.cancel_event))
        return ActionPlan(
            title=f"Search {len(series)} field{'s' if len(series) != 1 else ''} for {SEARCH_GOALS[goal].lower()}",
            summary=f"Compares {frames:,} images with Transient Finder. This can take a while. You can stop it at any time.",
            details=tuple(details),
            payload=(goal, series),
        )

    def run_search(context: ToolContext, arguments: dict[str, object], plan: ActionPlan | None) -> object:
        assert plan is not None and isinstance(plan.payload, tuple)
        goal, series = plan.payload
        bridge.open_deck(context.cancel_event)
        library(context)
        bridge.start_deck_search(series, goal, context.cancel_event)
        shown = ""
        try:
            while True:
                context.check_cancelled()
                state = bridge.deck_search_state(context.cancel_event)
                if not state.running:
                    break
                if state.message and state.message != shown:
                    shown = state.message
                    context.progress(shown)
                sleep(_POLL_SECONDS)
        except ToolCancelled:
            bridge.cancel_deck_search()
            raise
        if state.error:
            raise ToolFailure(f"The search failed: {state.error}")
        if state.report is None:
            raise ToolFailure("The search was stopped before it finished.")
        return report_summary(state.report)

    def read_report(context: ToolContext, arguments: dict[str, object], _plan: ActionPlan | None) -> object:
        state = bridge.deck_search_state(context.cancel_event)
        if state.running:
            return {"status": "running", "message": state.message}
        if state.report is None:
            return {"status": "none", "note": "No search has been run on this deck yet."}
        return report_summary(
            state.report,
            limit=int(arguments.get("limit", 15)),
            include_unlikely=bool(arguments.get("include_unlikely", False)),
        )

    selection = {
        "targets": {"type": "array", "items": {"type": "string"}, "maxItems": 50, "description": "Target folder or OBJECT names, such as M101. Leave out for the whole deck."},
        "filters": {"type": "array", "items": {"type": "string"}, "maxItems": 20, "description": "Filter names as the deck shows them, such as L, R, or Ha."},
        "date_from": {"type": "string", "description": "First UTC date, YYYY-MM-DD."},
        "date_to": {"type": "string", "description": "Last UTC date, YYYY-MM-DD."},
    }
    goal_schema = {"type": "string", "enum": list(SEARCH_GOALS), "description": "What to look for. Default supernova."}
    return (
        ToolDefinition(
            name="query_observation_deck",
            description=(
                "What the user has observed: integration time, frames, nights, filters, and equipment from the Observation Deck, "
                "narrowed by target, filter, or date and grouped by target, filter, night, month, or equipment."
            ),
            access=ToolAccess.READ,
            run=query,
            parameters={
                "type": "object",
                "properties": {
                    **selection,
                    "group_by": {"type": "string", "enum": list(_GROUPINGS), "description": "Default target."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 150, "description": "Most rows to list. Default 40."},
                },
                "additionalProperties": False,
            },
            activity="Looking through your observations",
        ),
        ToolDefinition(
            name="plan_deck_search",
            description=(
                "Work out which images in the Observation Deck can answer a science question, without analyzing them. CAst groups "
                "images of the same sky area, camera, and filter taken on different nights into series, and explains which images "
                "cannot be compared. Read-only. Call it before run_deck_search."
            ),
            access=ToolAccess.READ,
            run=plan_search,
            parameters={
                "type": "object",
                "properties": {
                    "goal": goal_schema,
                    **selection,
                    "frames_per_night": {"type": "integer", "minimum": 1, "maximum": 10, "description": f"Default {DEFAULT_FRAMES_PER_NIGHT}. Two or more help reject asteroids and cosmic rays."},
                    "max_frames": {"type": "integer", "minimum": 4, "maximum": 120, "description": f"Most images per series. Default {DEFAULT_MAX_FRAMES}."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 60, "description": "Most series to list. Default 30."},
                },
                "additionalProperties": False,
            },
            activity="Planning a search of your archive",
        ),
        ToolDefinition(
            name="run_deck_search",
            description=(
                "Run a planned search with CAst's Transient Finder and return the vetted report. The user approves it first. "
                "Results also open in the Observation Deck's Briefing. Grades come from CAst's own checks: report them as given."
            ),
            access=ToolAccess.SESSION,
            run=run_search,
            plan=plan_run,
            parameters={
                "type": "object",
                "properties": {
                    "goal": goal_schema,
                    "series": {"type": "array", "items": {"type": "string"}, "maxItems": DEFAULT_MAX_SERIES, "description": "Series ids from plan_deck_search."},
                },
                "required": ["series"],
                "additionalProperties": False,
            },
            activity="Searching your archive",
        ),
        ToolDefinition(
            name="get_deck_search_report",
            description="The latest Observation Deck search report, including one saved in an earlier session, or the progress of a running search.",
            access=ToolAccess.READ,
            run=read_report,
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 40, "description": "Most candidates to list. Default 15."},
                    "include_unlikely": {"type": "boolean", "description": "Also list candidates CAst ruled out, with the reasons. Default false."},
                },
                "additionalProperties": False,
            },
            activity="Reading the search report",
        ),
    )


def series_summary(item: SearchSeries) -> dict[str, object]:
    summary: dict[str, object] = {
        "id": item.series_id,
        "target": item.target,
        "filter": item.filter_label,
        "setup": item.setup,
        "ra_deg": round(item.ra_deg, 4),
        "dec_deg": round(item.dec_deg, 4),
        "nights": item.night_count,
        "first_night": item.first_night.isoformat(),
        "last_night": item.last_night.isoformat(),
        "days_covered": round(item.span_days, 1),
        "images_to_compare": len(item.frames),
        "images_available": item.available_frames,
        "image_type": KIND_LABELS[item.kind],
    }
    if len(item.folders) > 1:
        summary["target_folders"] = list(item.folders)
    if item.notes:
        summary["notes"] = list(item.notes)
    return summary


def candidate_summary(entry: DeckCandidate) -> dict[str, object]:
    summary: dict[str, object] = {
        "id": entry.candidate_id,
        "grade": GRADE_LABELS[entry.grade],
        "target": entry.target,
        "filter": entry.filter_name,
        "ra_deg": round(entry.ra_deg, 6),
        "dec_deg": round(entry.dec_deg, 6),
        "behavior": entry.behavior,
        "change_snr": entry.change_snr,
        "bright": f"{entry.bright_nights} of {entry.measured_nights} nights, {entry.bright_frames} of {entry.measured_frames} images",
        "first_bright_utc": entry.first_bright,
        "last_bright_utc": entry.last_bright,
        "reasons": entry.reasons,
        "transient_name_server": transient_name_server_url(entry.ra_deg, entry.dec_deg),
    }
    if entry.nearest_galaxy:
        summary["nearest_galaxy"] = entry.nearest_galaxy
    return summary


def report_summary(report: DeckSearchReport, *, limit: int = 15, include_unlikely: bool = False) -> dict[str, object]:
    grades = Counter(entry.grade for entry in report.candidates)
    listed = [entry for entry in report.candidates if include_unlikely or entry.grade != UNLIKELY]
    result: dict[str, object] = {
        "status": report.status,
        "searched_at": report.created_at,
        "goal": report.goal,
        "fields": [
            {
                "target": item.target, "filter": item.filter_name, "status": item.status, "nights": item.nights,
                "images": item.frames, "images_used": item.solved_frames, "notes": item.notes[:5],
            }
            for item in report.series
        ],
        "counts": {GRADE_LABELS[grade]: grades.get(grade, 0) for grade in (FOLLOW_UP, CHECK, UNLIKELY)},
        "candidates": [candidate_summary(entry) for entry in listed[:limit]],
        "notes": list(report.notes),
    }
    if len(listed) > limit:
        result["more_candidates"] = len(listed) - limit
    if report.not_searched:
        result["not_searched"] = report.not_searched
    return result


def observation_summary(images: list[DeckImage], *, group_by: str, limit: int) -> dict[str, object]:
    groups: dict[str, list[DeckImage]] = defaultdict(list)
    for image in images:
        groups[_group_name(image, group_by)].append(image)
    by_time = group_by in {"night", "month"}
    names = sorted(groups, reverse=True) if by_time else sorted(groups, key=lambda name: (-_seconds(groups[name]), name.casefold()))
    rows: list[dict[str, object]] = []
    for name in names[:limit]:
        members = groups[name]
        row: dict[str, object] = {group_by: name, **_totals(members)}
        if group_by != "target":
            row["targets"] = sorted({image.target_name for image in members}, key=str.casefold)[:20]
        if group_by != "filter":
            per_filter: dict[str, float] = defaultdict(float)
            for image in members:
                per_filter[image.filter_name or "Unlabelled"] += image.exposure_seconds or 0.0
            row["hours_by_filter"] = {key: round(value / 3600.0, 2) for key, value in sorted(per_filter.items(), key=lambda item: -item[1])}
        if group_by == "target":
            row["equipment"] = sorted({_equipment(image) for image in members})[:5]
        rows.append(row)
    result: dict[str, object] = {"total": _totals(images), "group_by": group_by, "rows": rows}
    if len(names) > limit:
        result["note"] = f"Listing {limit} of {len(names)} rows. Narrow the request or raise limit to see more."
    if not images:
        result["note"] = "The matching images are calibration frames, stacks, or images without an exposure time or date."
    return result


def _totals(images: list[DeckImage]) -> dict[str, object]:
    dates = [image.observation_date for image in images if image.observation_date is not None]
    return {
        "hours": round(_seconds(images) / 3600.0, 2),
        "frames": len(images),
        "utc_dates": len(set(dates)),
        "first": min(dates).isoformat() if dates else None,
        "last": max(dates).isoformat() if dates else None,
    }


def _seconds(images: list[DeckImage]) -> float:
    return sum(image.exposure_seconds or 0.0 for image in images)


def _group_name(image: DeckImage, group_by: str) -> str:
    if group_by == "filter":
        return image.filter_name or "Unlabelled"
    if group_by == "equipment":
        return _equipment(image)
    if group_by in {"night", "month"}:
        text = image.observation_date.isoformat() if image.observation_date else "Unknown"
        return text[:7] if group_by == "month" else text
    return image.target_name


def _equipment(image: DeckImage) -> str:
    return " + ".join(part for part in (image.telescope, image.instrument) if part) or "Unknown"


def _texts(value: object) -> list[str]:
    return [str(item).strip() for item in value if str(item).strip()] if isinstance(value, (list, tuple)) else []


def _date(value: object, name: str) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ToolFailure(f"{name} must be a date such as 2025-03-01.") from None
