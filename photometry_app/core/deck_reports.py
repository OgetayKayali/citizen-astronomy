"""Saved Observation Deck search reports and what the user decided about them.

Everything lives beside the deck's own database, never in the user's image folders.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from photometry_app.core.deck_science import DeckCandidate, DeckSearchReport, separation_arcsec
from photometry_app.core.observation_deck import observation_deck_database_path


def deck_reports_folder() -> Path:
    return observation_deck_database_path().parent / "deck_reports"


def save_deck_report(report: DeckSearchReport, folder: Path | None = None) -> Path:
    destination = folder or deck_reports_folder()
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(report.created_at).strftime("%Y%m%d-%H%M%S")
    path = destination / f"{stamp}-{report.goal}.json"
    path.write_text(json.dumps(report.to_dict(), indent=1), encoding="utf-8")
    return path


def load_latest_deck_report(folder: Path | None = None) -> DeckSearchReport | None:
    source = folder or deck_reports_folder()
    if not source.is_dir():
        return None
    for path in sorted(source.glob("*.json"), reverse=True):
        try:
            return DeckSearchReport.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


WATCH = "watch"
DISMISS = "dismiss"
_SAME_PLACE_ARCSEC = 3.0


class DeckMemory:
    """The user's decisions about findings, and how many images of each object they have already seen."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or observation_deck_database_path().parent / "deck_memory.json"
        self._decisions: list[dict[str, object]] = []
        self._seen: dict[str, int] | None = None
        try:
            stored = json.loads(self._path.read_text(encoding="utf-8"))
            self._decisions = [
                {"ra": float(item["ra"]), "dec": float(item["dec"]), "decision": str(item["decision"])} for item in stored["decisions"]
            ]
            seen = stored.get("seen")
            self._seen = {str(key): int(value) for key, value in seen.items()} if isinstance(seen, dict) else None
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass

    def decision(self, candidate: DeckCandidate) -> str | None:
        """Decisions belong to a place on the sky, so a dismissed source stays dismissed in later searches."""
        found = self._entry(candidate)
        return str(found["decision"]) if found is not None else None

    def decide(self, candidate: DeckCandidate, decision: str | None) -> None:
        found = self._entry(candidate)
        if found is not None:
            self._decisions.remove(found)
        if decision is not None:
            self._decisions.append({"ra": candidate.ra_deg, "dec": candidate.dec_deg, "decision": decision})
        self._save()

    def _entry(self, candidate: DeckCandidate) -> dict[str, object] | None:
        return next(
            (
                item
                for item in self._decisions
                if separation_arcsec(candidate.ra_deg, candidate.dec_deg, item["ra"], item["dec"]) <= _SAME_PLACE_ARCSEC  # type: ignore[arg-type]
            ),
            None,
        )

    def new_images(self, counts: dict[str, int]) -> dict[str, int]:
        """How many images each object gained since the user last looked. Nothing is new the first time."""
        if self._seen is None:
            self._seen = dict(counts)
            self._save()
        return {key: count - self._seen.get(key, 0) for key, count in counts.items() if count > self._seen.get(key, 0)}

    def mark_seen(self, key: str, count: int) -> None:
        if self._seen is not None and self._seen.get(key) != count:
            self._seen[key] = count
            self._save()

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._path.with_suffix(".tmp")
            partial.write_text(json.dumps({"decisions": self._decisions, "seen": self._seen}), encoding="utf-8")
            partial.replace(self._path)
        except OSError:
            pass  # Kept for this session; saving is tried again with the next change.
