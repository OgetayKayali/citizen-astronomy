from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
import re
from astropy.time import Time, TimeDelta

from photometry_app.core.image_io import (
    is_supported_image_path,
    read_header_and_shape,
)
from photometry_app.core.models import FileScanResult, ObjectScanSummary, ObservationMetadata, ScanReport, WcsStatus
from photometry_app.core.wcs import validate_wcs


DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
)

_LONG_FRACTIONAL_SECONDS_PATTERN = re.compile(r"(\.\d{6})\d+")

_MIN_UTC_DATETIME = datetime.min.replace(tzinfo=UTC)

SUPPORTED_FITS_SUFFIXES = {".fit", ".fits", ".xisf"}
DIFFERENTIAL_PHOTOMETRY_EXCLUDED_SUFFIXES = {".png", ".jpg", ".jpeg"}
_EXCLUDED_IMAGE_TYPE_LABELS = {
    ".png": "PNG",
    ".jpg": "JPG",
    ".jpeg": "JPG",
}

FILENAME_METADATA_PATTERN = re.compile(
    r"(?P<frame_type>[A-Za-z]+)_(?P<object_name>.+?)_(?P<exposure_seconds>\d+(?:\.\d+)?)s_(?P<binning>Bin\d+)_(?P<filter_name>[^_]+)_(?P<date>\d{8})-(?P<time>\d{6})_(?P<sequence>\d+)",
    re.IGNORECASE,
)

_DATE_OBS_TIMEZONE_PATTERN = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)


def is_differential_photometry_image_path(path: Path) -> bool:
    """Return True for image types accepted by Differential Photometry scans."""

    if not is_supported_image_path(path):
        return False
    return path.suffix.lower() not in DIFFERENTIAL_PHOTOMETRY_EXCLUDED_SUFFIXES


def differential_photometry_excluded_type_label(path: Path) -> str | None:
    """Return a display label for an excluded rendered type, or None."""

    if not is_supported_image_path(path):
        return None
    return _EXCLUDED_IMAGE_TYPE_LABELS.get(path.suffix.lower())


def format_excluded_unsuitable_images_message(counts: tuple[tuple[str, int], ...] | dict[str, int]) -> str | None:
    """Build the user-facing exclusion notice for JPG/PNG files skipped by DP."""

    if isinstance(counts, dict):
        items = tuple(sorted((str(label), int(count)) for label, count in counts.items() if int(count) > 0))
    else:
        items = tuple((str(label), int(count)) for label, count in counts if int(count) > 0)
    if not items:
        return None
    parts: list[str] = []
    for label, count in items:
        noun = "image" if count == 1 else "images"
        parts.append(f"{count} {label} {noun}")
    if len(parts) == 1 and items[0][1] == 1:
        return (
            f"{parts[0]} has been excluded because it is not suitable for differential photometry."
        )
    if len(parts) == 1:
        subject = parts[0]
    elif len(parts) == 2:
        subject = f"{parts[0]} and {parts[1]}"
    else:
        subject = ", ".join(parts[:-1]) + f", and {parts[-1]}"
    return f"{subject} have been excluded because they are not suitable for differential photometry."


def scan_fits_tree(root_path: Path, observation_timezone: str = "UTC") -> ScanReport:
    object_map: dict[str, list[FileScanResult]] = defaultdict(list)
    discovered_paths, excluded_counts = _discover_candidate_paths(root_path)

    for object_folder, fits_path in discovered_paths:
        result = inspect_fits_file(fits_path, object_folder, observation_timezone=observation_timezone)
        object_map[object_folder].append(result)

    object_summaries = [
        ObjectScanSummary(object_name=name, files=sorted(results, key=_scan_sort_key))
        for name, results in sorted(object_map.items())
    ]
    return ScanReport(
        root_path=root_path,
        object_summaries=object_summaries,
        excluded_unsuitable_image_counts=tuple(sorted(excluded_counts.items())),
    )


def discover_image_paths(root_path: Path) -> list[Path]:
    """List the images a folder scan would inspect, without opening them."""
    return [path for _object_name, path in _discover_candidate_paths(root_path)[0]]


def _discover_candidate_paths(root_path: Path) -> tuple[list[tuple[str, Path]], dict[str, int]]:
    files_root = root_path / "Files"
    if files_root.exists():
        discovered, excluded_counts = _discover_from_collection_root(files_root)
        if discovered or excluded_counts:
            return discovered, excluded_counts

    discovered, excluded_counts = _discover_from_collection_root(root_path)
    if discovered or excluded_counts:
        return discovered, excluded_counts

    direct_files, excluded_counts = _list_differential_photometry_files(root_path)
    return [(root_path.name, path) for path in direct_files], excluded_counts


def _discover_from_collection_root(collection_root: Path) -> tuple[list[tuple[str, Path]], dict[str, int]]:
    discovered: list[tuple[str, Path]] = []
    excluded_counts: dict[str, int] = defaultdict(int)
    for object_dir in sorted(path for path in collection_root.iterdir() if path.is_dir()):
        object_files, object_excluded = _list_differential_photometry_files(object_dir)
        for fits_path in object_files:
            discovered.append((object_dir.name, fits_path))
        for label, count in object_excluded.items():
            excluded_counts[label] += count
    return discovered, dict(excluded_counts)


def _list_differential_photometry_files(directory: Path) -> tuple[list[Path], dict[str, int]]:
    included: list[Path] = []
    excluded_counts: dict[str, int] = defaultdict(int)
    for path in sorted(path for path in directory.iterdir() if path.is_file()):
        if not is_supported_image_path(path):
            continue
        excluded_label = differential_photometry_excluded_type_label(path)
        if excluded_label is not None:
            excluded_counts[excluded_label] += 1
            continue
        included.append(path)
    return included, dict(excluded_counts)

def inspect_fits_file(path: Path, object_folder: str, observation_timezone: str = "UTC") -> FileScanResult:
    reasons: list[str] = []
    filename_metadata = _parse_filename_metadata(path, observation_timezone=observation_timezone)
    try:
        header, width, height = read_header_and_shape(path)
        from photometry_app.core.osc import has_cfa
        from photometry_app.core.image_io import is_raw_camera_image_path
        native_osc = has_cfa(header) or is_raw_camera_image_path(path)
        seconds = next((v for key in ("EXPTIME", "EXPOSURE", "EXPOSURE_TIME")
                        if (v := _as_float(header.get(key))) is not None and isfinite(v) and v >= 0),
                       filename_metadata.exposure_seconds)
        start = midpoint = None
        try:
            start_time, mid_time, _ = exposure_times(header, seconds)
            start = start_time.to_datetime(timezone=UTC) if start_time is not None else None
            midpoint = mid_time.to_datetime(timezone=UTC) if mid_time is not None else None
        except ValueError as exc:
            reasons.append(f"Image timing: {exc}")
        metadata = ObservationMetadata(
            date_obs=start,
            exposure_midpoint_utc=midpoint,
            filter_name=_as_clean_string(header.get("FILTER")) or filename_metadata.filter_name,
            exposure_seconds=seconds,
            width=width,
            height=height,
            object_name=_as_clean_string(header.get("OBJECT")) or filename_metadata.object_name or object_folder,
            frame_type=_as_clean_string(header.get("IMAGETYP")) or filename_metadata.frame_type,
            binning=_extract_binning_from_header(header) or filename_metadata.binning,
        )
        solved, wcs_reasons = validate_wcs(header, path)
        reasons.extend(wcs_reasons)
        status = WcsStatus.SOLVED if solved else WcsStatus.UNSOLVED
        if native_osc:
            status = WcsStatus.INVALID
            reasons.append("Native Bayer/RAW mosaic: use Prepare OSC / Bayer before differential photometry.")
    except Exception as exc:
        metadata = ObservationMetadata(
            date_obs=None,
            filter_name=filename_metadata.filter_name,
            exposure_seconds=filename_metadata.exposure_seconds,
            width=None,
            height=None,
            object_name=filename_metadata.object_name or object_folder,
            frame_type=filename_metadata.frame_type,
            binning=filename_metadata.binning,
        )
        status = WcsStatus.INVALID
        reasons.append(f"Failed to read image header: {exc}")

    return FileScanResult(
        path=path,
        object_folder=object_folder,
        metadata=metadata,
        wcs_status=status,
        reasons=reasons,
    )


def _scan_sort_key(result: FileScanResult) -> tuple[datetime, str]:
    date_obs = result.metadata.date_obs or _MIN_UTC_DATETIME
    return date_obs, result.path.name.lower()


def _parse_date_obs(value: object, observation_timezone: str = "UTC") -> datetime | None:
    if value is None:
        return None

    text = str(value).strip()
    text = _LONG_FRACTIONAL_SECONDS_PATTERN.sub(r"\1", text)
    for fmt in DATE_FORMATS:
        try:
            return _normalize_observation_time(datetime.strptime(text, fmt), observation_timezone)
        except ValueError:
            continue

    try:
        return _normalize_observation_time(datetime.fromisoformat(text.replace("Z", "+00:00")), observation_timezone)
    except ValueError:
        return None


def parse_observation_timestamp(value: object, observation_timezone: str = "UTC") -> datetime | None:
    return _parse_date_obs(value, observation_timezone=observation_timezone)


def exposure_times(header, seconds: float | None) -> tuple[Time | None, Time | None, str]:
    """Topocentric exposure start and midpoint in UTC, and the midpoint's source keyword."""
    scale = str(header.get("TIMESYS", "UTC")).strip().lower()
    if scale not in {"utc", "tai", "tt"}:
        raise ValueError(f"Unsupported image clock {scale}")
    if str(header.get("TREFPOS", "TOPOCENTER")).strip().upper() not in {"TOPOCENTER", "TOPOCENTRIC"}:
        raise ValueError("Image time is already corrected to another location")

    def read(keys):
        for key in keys:
            if key not in header:
                continue
            value = str(header[key]).strip()
            if key == "UT-OBS" and not re.match(r"^\d{4}-\d{2}-\d{2}[T ]", value):
                continue
            if key.startswith("MJD"):
                return Time(value, format="mjd", scale=scale).utc, key
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                clock = header.get("TIME-OBS") if key == "DATE-OBS" else None
                if not clock and key == "DATE-OBS":
                    clock = header.get("UT-OBS")
                if not clock:
                    continue
                value += "T" + str(clock).strip()
            if scale == "utc" and _date_obs_has_explicit_timezone(value) and not value.endswith("Z"):
                instant = _parse_date_obs(value)
                if instant is None:
                    raise ValueError(f"Unreadable {key} timestamp")
                return Time(instant), key
            return Time(value, scale=scale).utc, key
        return None, ""

    start_keys = ["DATE-BEG", "MJD-BEG"]
    if scale == "utc":
        start_keys.append("UT-OBS")  # full UT date/time supplied alongside a camera-local DATE-OBS
    start, start_key = read([*start_keys, "DATE-OBS", "MJD-OBS"])
    mid, key = read(["DATE-AVG", "MJD-AVG"])
    half = TimeDelta(seconds / 2, format="sec") if seconds is not None and isfinite(seconds) and seconds >= 0 else None
    if mid is None and start is not None and half is not None:
        mid, key = start + half, start_key
    if mid is None and half is not None:
        end, key = read(["DATE-END", "MJD-END"])
        if end is not None:
            mid = end - half
    if start is None and mid is not None and half is not None:
        start = mid - half
    return start, mid, key


def _as_clean_string(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_binning_from_header(header: object) -> str | None:
    for key in ("XBINNING", "CCDXBIN", "XBIN"):
        value = _as_int(getattr(header, "get", lambda _key: None)(key))
        if value is not None:
            return f"Bin{value}"
    return None


def _parse_filename_metadata(path: Path, observation_timezone: str = "UTC") -> ObservationMetadata:
    match = FILENAME_METADATA_PATTERN.search(path.stem)
    if not match:
        return ObservationMetadata(
            date_obs=None,
            filter_name=None,
            exposure_seconds=None,
            width=None,
            height=None,
            object_name=None,
            frame_type=None,
            binning=None,
        )

    groups = match.groupdict()
    return ObservationMetadata(
        date_obs=None,
        filter_name=_as_clean_string(groups["filter_name"]),
        exposure_seconds=_as_float(groups["exposure_seconds"]),
        width=None,
        height=None,
        object_name=_as_clean_string(groups["object_name"]),
        frame_type=_as_clean_string(groups["frame_type"].upper()),
        binning=_as_clean_string(groups["binning"]),
    )


def _date_obs_has_explicit_timezone(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, datetime):
        return value.tzinfo is not None
    text = str(value).strip()
    return bool(_DATE_OBS_TIMEZONE_PATTERN.search(text))


def date_obs_has_explicit_timezone(value: object) -> bool:
    return _date_obs_has_explicit_timezone(value)


def _normalize_observation_time(timestamp: datetime, observation_timezone: str) -> datetime:
    if timestamp.tzinfo is not None:
        return timestamp.astimezone(UTC)
    return timestamp.replace(tzinfo=UTC)
