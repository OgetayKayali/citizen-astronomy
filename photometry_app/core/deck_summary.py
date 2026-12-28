"""A few numbers about the Observation Deck, kept in a small file so Home can show them without opening the library."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from photometry_app.core.observation_deck import observation_deck_database_path


@dataclass(frozen=True, slots=True)
class DeckSummary:
    exposure_seconds: float = 0.0
    objects: int = 0
    waiting: int = 0
    # The object whose picture is stored beside the summary.
    picture_key: str = ""


def _summary_path() -> Path:
    return observation_deck_database_path().parent / "deck_summary.json"


def deck_picture_path() -> Path:
    return observation_deck_database_path().parent / "deck_summary.png"


def load_deck_summary() -> DeckSummary | None:
    """The saved summary, or None when the deck has not been opened since this was added."""
    try:
        stored = json.loads(_summary_path().read_text(encoding="utf-8"))
        return DeckSummary(float(stored["exposure_seconds"]), int(stored["objects"]), int(stored["waiting"]), str(stored.get("picture_key", "")))
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_deck_summary(summary: DeckSummary) -> None:
    path = _summary_path()
    if summary == load_deck_summary():
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(asdict(summary)), encoding="utf-8")
        partial.replace(path)
    except OSError:
        pass  # Home shows the previous numbers until the next change.


def deck_has_library() -> bool:
    return observation_deck_database_path().is_file()
