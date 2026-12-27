"""Local storage policy shared by the Research Network panel and worker."""
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import shutil
import stat
import sys

GB = 1_000_000_000
INCOMPLETE = ".cast-incomplete"
if getattr(sys, "frozen", False):
    # Update installs replace the application directory. Evidence belongs to the member.
    RESULTS = Path(os.getenv("LOCALAPPDATA") or Path.home() / "Library" / "Application Support") / "CitizenAstronomy" / "Research"
else:
    RESULTS = Path(__file__).resolve().parents[2] / "discovery_results" / "private_worker"


def is_disk_full(error):
    """A write can exhaust space or a quota after a successful free-space check."""
    return isinstance(error, OSError) and (
        error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        or getattr(error, "winerror", None) in (39, 112)  # HANDLE_DISK_FULL, DISK_FULL
    )


def is_link(info):
    # Junctions and other Windows reparse points must also be treated as links.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


class PendingCleanup(InterruptedError):
    pass


def prepare_results(destination, scratch):
    """Mark only a new desktop worker's output as disposable until evidence is saved."""
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError:
        if is_link(destination.lstat()) or not destination.is_dir():
            raise OSError("Invalid results directory")
        # Never assume ownership of earlier results. Do not reuse a directory
        # still subject to an interrupted job's cleanup.
        if (destination / INCOMPLETE).exists():
            raise PendingCleanup
        return
    if scratch:
        match = re.fullmatch(r"cast-research-([a-f0-9]{32})", Path(scratch).name)
        if match:
            marker = destination / INCOMPLETE
            marker.write_text(match[1], encoding="ascii")
            return marker


def results_size(folder=RESULTS):
    """Count only assignment directories, without traversing links."""
    def count(directory, root=False):
        total = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if root and not re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", entry.name):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if is_link(info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        total += count(entry.path)
                    elif not root and stat.S_ISREG(info.st_mode):
                        total += info.st_size
                except FileNotFoundError:
                    continue  # Another batch atomically replaced a .part file.
        return total

    try:
        return count(folder, root=True)
    except FileNotFoundError:
        return 0


class TemporaryLimitReached(InterruptedError):
    pass


class FreeSpaceLow(InterruptedError):
    pass


class ResultsLimitReached(Exception):
    pass


@dataclass(frozen=True)
class StorageLimits:
    temporary: int = 2
    reserve: int = 2
    results: int = 5
    cache: int = 1

    def __post_init__(self):
        if type(self.cache) is not int or not 0 <= self.cache <= 1000:
            raise ValueError("Invalid cache limit")
        if any(type(n) is not int or not 1 <= n <= 1000
               for n in (self.temporary, self.reserve, self.results)):
            raise ValueError("Invalid storage limits")

    def check_results(self, folder):
        # Never evict scientific evidence or interrupt a report mid-write.
        if results_size(folder) >= self.results * GB:
            raise ResultsLimitReached
        self.check_free(folder)

    def check_free(self, folder, pending=0):
        if shutil.disk_usage(folder).free < self.reserve * GB + pending:
            raise FreeSpaceLow

    def check_write(self, folder, used, pending):
        if used + pending > self.temporary * GB:
            raise TemporaryLimitReached
        self.check_free(folder, pending)
