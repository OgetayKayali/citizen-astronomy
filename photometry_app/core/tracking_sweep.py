"""Discover's blind tracking methods and common device selection."""
from __future__ import annotations

from collections.abc import Callable

ALGORITHMS = {"deep": "Deep", "fast": "Fast", "v3": "v3", "classic": "Classic"}
BACKENDS = {"auto": "Automatic (GPU preferred)", "cpu": "CPU only"}


class DiscoveryCancelledError(RuntimeError):
    """A user cancellation must bypass device fallback."""


class TrackingNoiseError(ValueError):
    """A search window lacks enough usable sky to normalize the frames."""


def sweep_algorithm(value: object) -> str:
    name = str(value).strip().lower()
    return name if name in ALGORITHMS else "deep"


def sweep_backend(value: object) -> str:
    return "cpu" if str(value).strip().lower() == "cpu" else "auto"


def run_tracking(frames, times, velocities, *, algorithm, backend, threshold, fwhm,
                 exposures, limit, checkpoint: Callable[[], None], report: Callable[[str], None]):
    """Run a strict backend so the UI can report actual execution and failure."""
    from photometry_app.core.tracking_search import Track, search_tracks

    label = ALGORITHMS[algorithm]

    def run(device):
        checkpoint()
        if device == "cuda" and frames.size >= 2**31:
            raise RuntimeError("Frame cube exceeds the CUDA indexing limit")
        options = dict(fwhm=fwhm, threshold=threshold, backend=device,
                       max_candidates=limit, checkpoint=checkpoint)
        if algorithm == "v3":
            from photometry_app.core.nea_tracking_v3 import search

            result = search(frames, times, velocities, exposure_s=exposures, **options)
            return [Track(r["x"], r["y"], r["vx"], r["vy"], r["score"], r["velocity_index"])
                    for r in result["candidates"]]
        return search_tracks(frames, times, velocities, mode=algorithm, **options)

    if backend == "auto":
        try:
            rows = run("cuda")
        except DiscoveryCancelledError:
            raise
        except (RuntimeError, OSError) as exc:
            checkpoint()
            reason = str(exc).splitlines()[0][:180] if str(exc) else type(exc).__name__
            report(f"{label} used CPU fallback. CUDA unavailable ({reason}).")
        else:
            report(f"{label} used CUDA (GPU).")
            return rows
    else:
        rows = run("cpu")
        report(f"{label} used CPU.")
        return rows
    return run("cpu")
