"""A single, local CAst batch. Only the panel has a connection to the research server."""
import contextlib
import inspect
import json
import os
from pathlib import Path
import sys
import threading


def limit_cpu(cores, allowed_mask=None):
    """Confine all threads (including native libraries) to the chosen logical CPUs."""
    if type(cores) is not int or cores < 1:
        raise ValueError("Invalid processor count")
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        mask, system = ct.c_size_t(), ct.c_size_t()
        handle = ct.c_void_p(-1)
        if not kernel.GetProcessAffinityMask(handle, ct.byref(mask), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        allowed, selected = allowed_mask or mask.value, 0
        if cores > allowed.bit_count():
            raise ValueError("Processor count exceeds available CPUs")
        for _ in range(cores):
            selected |= allowed & -allowed
            allowed &= allowed - 1
        if not selected or not kernel.SetProcessAffinityMask(handle, ct.c_size_t(selected)):
            raise ct.WinError(ct.get_last_error())
    elif hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        if cores > len(available):
            raise ValueError("Processor count exceeds available CPUs")
        os.sched_setaffinity(0, available[:cores])
    else:
        os.environ["CAST_WORKER_CORES"] = str(cores)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    return mask.value if os.name == "nt" else None


def apply_policy(settings, mask):
    # Only this isolated child changes priority. Never raise it above normal.
    import ctypes as ct
    cores, cpu, gpu = settings
    if any(type(v) is not int or not 0 <= v <= 2 for v in (cpu, gpu)):
        raise ValueError("Invalid priority")
    limit_cpu(cores, mask)
    handle = ct.c_void_p(-1)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    if not kernel.SetPriorityClass(handle, (0x40, 0x4000, 0x20)[cpu]):
        raise ct.WinError(ct.get_last_error())
    # Windows graphics scheduling is optional on headless PCs. This does
    # not enable GPU computation on CPU-only scientific tasks.
    try:
        return ct.WinDLL("gdi32").D3DKMTSetProcessSchedulingPriorityClass(handle, gpu) == 0
    except (AttributeError, OSError):
        return False


def watch_policy(path, mask, previous, stopped, live_gpu=None):
    # The local parent replaces this small file atomically in its private
    # temporary directory. No server field controls scheduling.
    while not stopped.wait(1):
        try:
            settings = json.loads(path.read_text(encoding="ascii"))
            if settings != previous:
                apply_policy(settings, mask)
                if live_gpu is not None:
                    live_gpu[0] = int(settings[2])
                previous = settings
        except (OSError, ValueError, TypeError):
            continue


def failure_event(exc):
    """Pass only a diagnosis and a code location, never URLs, paths or raw tracebacks."""
    code = "GpuUnavailable" if str(exc) == "GpuUnavailable" else type(exc).__name__
    event = {"error": code}
    if code in ("ArchiveResponseError", "ImageArchiveError"):
        event["http_status"] = exc.status
        if getattr(exc, "retry_after", 0):
            event["retry_after"] = exc.retry_after
    if isinstance(exc, ImportError) and exc.name and all(s.isidentifier() for s in exc.name.split(".")):
        event["module"] = exc.name[:80]
    if str(exc) in ("Insufficient usable TESS cadences in tile",
                    "Insufficient usable TESS cadences in follow-up cutout",
                    "Follow-up target star could not be measured cleanly"):
        event["error"] = "InsufficientTessData"
    if isinstance(exc, ValueError) and str(exc) in (
        "Oversize product", "Oversize DECam product", "Unexpected DECam exposure",
        "Image time disagrees with metadata", "Unexpected DECam exposure metadata",
        "DECam exposure midpoint or duration mismatch", "Invalid DECam detector pixels or scale",
        "DECam WCS round-trip failed", "DECam FWHM unavailable or invalid",
        "ZTF exposure metadata mismatch", "ZTF shutter duration mismatch",
        "Solar frame timestamps must be strictly increasing", "Missing DATE-OBS in solar FITS header",
        "Invalid celestial WCS in TESS FFI cube", "Tile pixel bounds exceed TESS FFI cube dimensions",
        "TESS cube HDU1 must be a 4D float32 image", "Unsupported TESS cube plane or cadence dimensions",
        "Expected BINTABLE cadence metadata in TESS cube HDU2", "Unexpected TESS table size",
        "Missing TSTART/TSTOP/TIME columns in TESS cube table",
    ):
        event["error"] = "InvalidArchiveImage"
    trace = exc.__traceback__
    while trace:
        name = Path(trace.tb_frame.f_code.co_filename).stem
        if name in ("panel_job", "batch_compute", "tess_fits", "tess_pipeline", "tess_work",
                    "research_images", "research_ztf", "research_storage", "nea_pipeline",
                    "solar_survey", "solar_instruments", "solar_catalogs", "solar_work"):
            event["location"] = f"{name}:{trace.tb_lineno}"
        trace = trace.tb_next
    return event


def peak_memory():
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    import ctypes as ct

    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]

    info = Counters()
    info.size = ct.sizeof(info)
    if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(info), info.size):
        return info.peak
    return 0


def sample_usage(usage):
    """Only coarse process usage. No system identifiers or machine capacity."""
    if "scratch" not in usage:
        return None  # Saved checkpoint, no fresh computation.
    try:
        vram = 0
        if "cupy" in sys.modules:
            with contextlib.suppress(Exception):
                vram = sys.modules["cupy"].get_default_memory_pool().total_bytes()
        values = dict(usage, ram=peak_memory(), vram=vram)
        rounded = {key: ((size + (16 << 20) - 1) >> 24) * 16 for key, size in values.items()}
        if rounded["ram"] and all(0 <= value <= 1048576 for value in rounded.values()):
            return rounded
    except (ImportError, AttributeError, OSError, ValueError, OverflowError):
        pass
    return None


def run(stream, output):
    def emit(**event):
        print(json.dumps(event, allow_nan=False), file=output, flush=True)

    def checkpoint(stage, percent):
        emit(stage=stage, percent=percent)
        if stream.readline(16) != "go\n":
            raise EOFError()

    stopped = threading.Event()
    try:
        request = json.loads(stream.readline(262145))
        # Keep a second lock until the child exits, even if the UI disappears.
        if "child_lock" in request:
            from PySide6.QtCore import QLockFile
            child = QLockFile(request["child_lock"])
            child.setStaleLockTime(0)
            if not child.tryLock(0):
                raise OSError("Temporary directory unavailable")
        mask = limit_cpu(request["cores"])
        live_gpu = [2]
        if mask and "policy" in request:
            policy = request["policy"]
            live_gpu[0] = int(policy[2])
            apply_policy(policy, mask)
            path = Path(request["scratch"]) / "policy.json"
            threading.Thread(target=watch_policy, args=(path, mask, policy, stopped, live_gpu), daemon=True).start()
        checkpoint("Preparing analysis", 2)
        with contextlib.redirect_stdout(sys.stderr):
            if __package__:
                from .batch_compute import compute
            else:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
                from batch_compute import compute
            from photometry_app.core.research_gpu import gpu_pace_for_priority
            from photometry_app.core.research_storage import FreeSpaceLow, StorageLimits, is_disk_full
            kwargs = dict(scratch=request["scratch"], checkpoint=checkpoint,
                          storage=StorageLimits(**request.get("storage", {})))
            params = inspect.signature(compute).parameters
            usage = {}
            if request.get("resource_version") == 1 and "usage" in params:
                kwargs["usage"] = usage
            if "gpu_pace" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                kwargs["gpu_pace"] = lambda: gpu_pace_for_priority(live_gpu[0])
            if "on_preview" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                kwargs["on_preview"] = lambda payload: emit(preview=payload)
            try:
                report = compute(request["lease"], **kwargs)
            except OSError as exc:
                if is_disk_full(exc):
                    raise FreeSpaceLow from exc
                raise
        checkpoint("Checking report", 98)
        sample = sample_usage(usage)
        emit(report=report, **({"resources": sample} if sample else {}))
    except Exception as exc:
        emit(**failure_event(exc))
        return 1
    finally:
        stopped.set()
    return 0


def run_child():
    # A windowed Windows executable has no Python stdio. QProcess supplies
    # inherited pipes for the JSON protocol, even without a console window.
    if os.name == "nt" and (sys.stdin is None or sys.stdout is None):
        import ctypes
        import msvcrt

        get_handle = ctypes.WinDLL("kernel32").GetStdHandle
        get_handle.restype = ctypes.c_void_p
        def pipe(number, mode, flags):
            handle = get_handle(number)
            if not handle or handle == ctypes.c_void_p(-1).value:
                raise OSError("Missing worker pipe")
            return os.fdopen(msvcrt.open_osfhandle(handle, flags | os.O_BINARY),
                             mode, encoding="ascii", newline="\\n")

        try:
            sys.stdin = pipe(-10, "r", os.O_RDONLY)
            sys.stdout = pipe(-11, "w", os.O_WRONLY)
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
        except OSError:
            return 1
    return run(sys.stdin, sys.stdout)


if __name__ == "__main__":
    sys.exit(run_child())
