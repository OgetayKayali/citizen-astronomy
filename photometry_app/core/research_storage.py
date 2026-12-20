"""Local storage policy shared by the Research Network panel and worker."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import stat
import sys

GB = 1_000_000_000
if getattr(sys, "frozen", False):
    # Update installs replace the application directory. Evidence belongs to the member.
    RESULTS = Path(os.getenv("LOCALAPPDATA") or Path.home() / "Library" / "Application Support") / "CitizenAstronomy" / "Research"
else:
    RESULTS = Path(__file__).resolve().parents[2] / "discovery_results" / "private_worker"


def is_link(info):
    # Junctions and other Windows reparse points must also be treated as links.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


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

    def __post_init__(self):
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
