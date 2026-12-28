"""Find images that were moved to another folder since the Observation Deck was scanned.

Only file names are read, so this takes a moment even for a large archive. A capture name with its exact time
identifies one exposure wherever it is. A name such as masterLight.xisf does not: many objects have one. Those are
followed only when the exposures beside them show where their folder went. Nothing is written or moved here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
import os
from pathlib import Path
import re

from photometry_app.core.observation_deck import DeckImage, ObservationDeckLibrary, is_trash_folder, owning_master_root, path_key


_CAPTURE_TIME = re.compile(r"(?<!\d)(?:19|20)\d{2}-?[01]\d-?[0-3]\d[-_T ]?[0-2]\d[-_:]?[0-5]\d[-_:]?[0-5]\d(?!\d)")
_LEAST_VOTES = 3
_LEAST_SHARE = 0.8


@dataclass(frozen=True, slots=True)
class MovedImages:
    moved: dict[str, DeckImage]  # The old path's key, and the same image at its new place.
    still_missing: int

    def __bool__(self) -> bool:
        return bool(self.moved)


def find_moved_images(library: ObservationDeckLibrary, *, check_cancelled: Callable[[], None] | None = None) -> MovedImages:
    check = check_cancelled or (lambda: None)
    roots = [root for root in library.root_paths if root.is_dir()]
    reachable = {path_key(root) for root in roots}
    # A disconnected drive is not a move: its images are left alone until it is back.
    missing = _missing([image for image in library.images if path_key(image.root_path) in reachable], check)
    if not missing:
        return MovedImages({}, 0)
    found = _find_names(roots, {image.path.name.casefold() for image in missing}, check)
    known = {path_key(image.path) for image in library.images}

    places: dict[str, Path] = {}
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    matches = []
    for image in missing:
        candidates = found.get(image.path.name.casefold(), ())
        if not candidates or not _CAPTURE_TIME.search(image.path.name) or any(path_key(path) in known for path in candidates):
            continue
        depth, best = max(((_shared_tail(image.path, path), path) for path in candidates), key=lambda pair: (pair[0], -len(pair[1].parts), str(pair[1])))
        matches.append((depth, image.path, best))
    taken: set[str] = set()
    for depth, old, new in sorted(matches, key=lambda match: (-match[0], str(match[1]))):
        if path_key(new) in taken:
            continue
        taken.add(path_key(new))
        places[path_key(old)] = new
        for old_folder, new_folder in list(zip(old.parents, new.parents))[:depth]:
            votes[path_key(old_folder)][str(new_folder)] += 1

    for image in missing:
        check()
        if path_key(image.path) in places or _CAPTURE_TIME.search(image.path.name):
            continue
        there = {path_key(path): path for path in found.get(image.path.name.casefold(), ())}
        for folder in image.path.parents:
            counted = votes.get(path_key(folder))
            if not counted:
                continue
            new_folder, count = counted.most_common(1)[0]
            if count >= _LEAST_VOTES and count >= _LEAST_SHARE * sum(counted.values()):
                key = path_key(Path(new_folder) / image.path.relative_to(folder))
                if key in there and key not in known and key not in taken:
                    taken.add(key)
                    places[path_key(image.path)] = there[key]
            break

    moved = {
        path_key(image.path): replace(image, path=new, root_path=owning_master_root(new, roots) or image.root_path)
        for image in missing
        if (new := places.get(path_key(image.path))) is not None
    }
    return MovedImages(moved, len(missing) - len(moved))


def apply_moved_images(library: ObservationDeckLibrary, found: MovedImages) -> ObservationDeckLibrary:
    """The same library with the new places. Images left out of the statistics stay left out."""
    images = tuple(found.moved.get(path_key(image.path), image) for image in library.images)
    excluded = frozenset(path_key(found.moved[key].path) if key in found.moved else key for key in library.excluded_keys)
    return replace(library, images=images, excluded_keys=excluded)


def _missing(images: list[DeckImage], check: Callable[[], None]) -> list[DeckImage]:
    folders: dict[Path, list[DeckImage]] = defaultdict(list)
    for image in images:
        folders[image.path.parent].append(image)
    missing = []
    for folder, members in folders.items():
        check()
        try:
            with os.scandir(folder) as entries:
                names = {entry.name.casefold() for entry in entries}
        except FileNotFoundError:
            names = set()
        except OSError:
            continue  # Not readable just now, which does not mean the images are gone.
        missing.extend(image for image in members if image.path.name.casefold() not in names)
    return missing


def _find_names(roots: list[Path], names: set[str], check: Callable[[], None]) -> dict[str, list[Path]]:
    found: dict[str, dict[str, Path]] = defaultdict(dict)
    waiting = [str(root) for root in roots]
    while waiting:
        check()
        try:
            with os.scandir(waiting.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if not is_trash_folder(entry.name):
                            waiting.append(entry.path)
                    elif (name := entry.name.casefold()) in names:
                        path = Path(entry.path)
                        found[name][path_key(path)] = path
        except OSError:
            continue
    return {name: list(paths.values()) for name, paths in found.items()}


def _shared_tail(first: Path, second: Path) -> int:
    """How many parts agree, counted from the file name back."""
    count = 0
    for one, other in zip(reversed(first.parts), reversed(second.parts)):
        if one.casefold() != other.casefold():
            break
        count += 1
    return count
