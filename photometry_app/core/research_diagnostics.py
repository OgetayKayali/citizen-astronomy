"""Closed vocabulary for diagnostics attached to an unsuccessful lease return."""
import re

from photometry_app.app_metadata import APP_VERSION


_CODES = {
    "MixedSolarDimensions": "dimensions", "InsufficientSolarData": "insufficient",
    "InsufficientTessData": "insufficient", "InvalidArchiveImage": "invalid_image",
    "ArchiveRangeError": "range", "MemoryError": "memory", "GpuUnavailable": "gpu",
    "FreeSpaceLow": "storage", "TemporaryLimitReached": "storage", "ResultsLimitReached": "storage",
    "PendingCleanup": "storage", "PermissionError": "storage", "WorkerExit": "worker_exit",
    "ModuleNotFoundError": "installation", "ImportError": "installation", "SSLError": "ssl",
    "InvalidManifest": "invalid_manifest", "Stalled": "stalled", "InvalidReport": "invalid_report",
    **dict.fromkeys(("Timeout", "ReadTimeout", "ConnectTimeout", "ReadTimeoutError", "ConnectTimeoutError"), "timeout"),
    **dict.fromkeys(("ConnectionError", "ProxyError", "ProtocolError", "ChunkedEncodingError"), "connection"),
}


def diagnosis(event, stage, percent, elapsed):
    """Never copy free text, source locations, URLs, machine names or manifest fields."""
    name = event.get("error")
    code = _CODES.get(name, "analysis") if isinstance(name, str) else "analysis"
    status = event.get("http_status")
    if type(status) is not int or not 100 <= status <= 599:
        status = 0
    if name in ("ArchiveResponseError", "ImageArchiveError"):
        if status in (404, 410):
            code = "missing"
        elif status in (408, 429) or status >= 500:
            code = "busy"
        elif status == 200:
            code = "range"
        else:
            code = "http"
    match = re.fullmatch(r"Downloading image (\d{1,4}) of \d+(?: \(attempt (\d{1,2})/\d+\))?", stage)
    phase = ("report" if percent >= 96 else "download" if match or "download" in stage.lower()
             or "cube metadata" in stage.lower() else "prepare" if percent < 4 else "compute")
    return dict(code=code, stage=phase, percent=max(0, min(100, int(percent))),
                frame_number=int(match[1]) if match else 0, attempt=min(20, int(match[2] or 1)) if match else 0,
                http_status=status, elapsed_s=min(86400, max(0, int(elapsed))),
                client_version=".".join(re.findall(r"[0-9]+", APP_VERSION))[:24] or "0")
