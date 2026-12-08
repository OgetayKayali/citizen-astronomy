"""Compare a Windows installation with the working tree on an identical Sky Atlas route."""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import UTC, datetime
import hashlib
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}
PHASES = (
    ("wide pan", 255, 271, 45, 45),
    ("zoom in", 271, 271, 45, 2),
    ("deep pan", 271, 275, 2, 2),
    ("deep return", 275, 271, 2, 2),
    ("zoom out", 271, 271, 2, 45),
    ("wide return", 271, 255, 45, 45),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def worker(build, output, size, steps, passes, install):
    """Runs inside the selected runtime, including its own Qt and application modules."""
    dest = Path(output)
    try:
        measure(build, dest, size, steps, passes, Path(install))
    except BaseException:
        dest.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def measure(build, dest, size, steps, passes, install):
    if build == "source":
        sys.path.insert(0, str(ROOT))
    import PySide6
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, qVersion
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    from photometry_app.core.sky_atlas import load_sky_atlas_objects
    from photometry_app.ui import main_window
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    origin = Path(main_window.__file__).resolve()
    runtime_root = install.parent / "_internal" if build == "installed" else ROOT
    if not origin.is_relative_to(runtime_root) or (build == "installed" and Path(sys.executable).resolve() != install):
        raise RuntimeError(f"Unexpected renderer origin {origin} in {sys.executable}")
    if build == "installed" and not Path(PySide6.__file__).resolve().is_relative_to(runtime_root):
        raise RuntimeError("Qt binding was not loaded from the installation")
    # OpenGL 1.1 functions exported by the Windows driver dispatch library.
    gl = ctypes.WinDLL("opengl32")
    gl.glGetString.argtypes = [ctypes.c_uint]
    gl.glGetString.restype = ctypes.c_char_p
    gl.glFinish.argtypes = []
    gl.glFinish.restype = None
    fmt = QSurfaceFormat.defaultFormat()
    fmt.setSwapInterval(0)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication([])

    class MeasuredCanvas(main_window._SkyAtlasViewWidget):
        paints = 0
        paint_ms = 0.0
        finish_ms = 0.0
        install_ms = 0.0

        def _install_star_field(self, *args, **kwargs):
            start = perf_counter()
            try:
                return super()._install_star_field(*args, **kwargs)
            finally:
                self.install_ms += (perf_counter() - start) * 1000

        def paintGL(self):
            start = perf_counter()
            super().paintGL()
            submitted = perf_counter()
            gl.glFinish()
            self.finish_ms = 1000 * (perf_counter() - submitted)
            self.paint_ms = 1000 * (submitted - start)
            self.paints += 1

    w = MeasuredCanvas()
    width, height = SIZES[size]
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.resize(width, height)
    w.set_observer_context(40.7, -74, 10, configured=True)
    w.set_simulation_frame_time(datetime(2026, 7, 14, 4, 30, tzinfo=UTC), time_rate=1, playing=False)
    w.set_bortle_class(1)
    w.set_atmosphere_enabled(True)
    w.set_show_ground(True)
    w.set_milky_way_enabled(True)
    w.set_milky_way_renderer_mode("opengl")
    w.set_milky_way_resolution_mode("high")
    w.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=12, star_twinkle=0))
    objects = load_sky_atlas_objects(ROOT, maximum_scientific_magnitude=6.5,
                                     download_if_missing=False, enabled_deep_sky_catalogs={"Messier", "NGC"})
    w.set_objects(objects)
    w.configure_cached_star_field(ROOT, 6.5)
    w._set_camera_target(255, -24.4, 45, animate=False)
    w.show()
    app.processEvents()
    frame = w.grabFramebuffer()
    if not w.isValid() or (frame.width(), frame.height()) != (width, height):
        raise RuntimeError(f"Expected {width}x{height}, got {frame.size()} at DPR {w.devicePixelRatioF()}")
    w.makeCurrent()
    renderer = gl.glGetString(0x1F01).decode()
    gl_version = gl.glGetString(0x1F02).decode()
    w.doneCurrent()
    del frame

    def draw(phase, ra, fov):
        w.install_ms = 0.0
        start = perf_counter()
        w._drag_origin = QPoint(10, 10) if phase in ("wide pan", "wide return", "deep pan", "deep return") else None
        w._drag_has_moved = w._drag_origin is not None
        w._ground_layer_interaction_defer_active = phase.startswith("zoom")
        w._set_camera_target(ra, -24.4, fov, animate=False)
        w._refresh_cached_star_field()
        before = w.paints
        # Deliver the coalesced Qt paint event, once. No framebuffer readback here.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.UpdateRequest)
        if w.paints != before + 1:
            raise RuntimeError(f"Expected one Qt frame per pose, got {w.paints - before}")
        wall_ms = (perf_counter() - start) * 1000
        coverage = w._field_coverage
        if (abs(w._field_width_deg - fov) > 0.001 or abs(w._center_ra_deg - ra) > 0.001
                or abs(w._center_dec_deg + 24.4) > 0.001):
            raise RuntimeError(f"Camera rejected requested pose {ra}, {fov}")
        return dict(ra=round(ra, 5), dec=-24.4, fov=round(fov, 5), ms=round(wall_ms, 3),
                    paint_ms=round(w.paint_ms, 3), finish_ms=round(w.finish_ms, 3),
                    field_install_ms=round(w.install_ms, 3), cpu_list_stars=w._sky_view_last_visible_star_count,
                    gl_stars_submitted=w._sky_view_gl_stars_last_submitted_count, field_stars=len(w._field_stars),
                    field_limit=coverage.limit if coverage else 6.5)

    def settle(ra, fov, required_limit=None):
        start = perf_counter()
        frames = 0
        worst_ms = 0
        while perf_counter() - start < 60:
            row = draw("settle", ra, fov)
            frames += 1
            worst_ms = max(worst_ms, row["ms"])
            if (frames >= 4 and w._field_future is None
                    and (required_limit is None or row["field_limit"] >= required_limit)):
                return dict(ms=round(1000 * (perf_counter() - start), 2), frames=frames, worst_ms=worst_ms, last=row)
        raise RuntimeError(f"Field did not settle at {ra}, {fov}: {row}")

    warmup = settle(255, 45)
    rows, settles = [], []
    for lap in range(1, passes + 1):
        for phase, ra0, ra1, f0, f1 in PHASES:
            for index in range(1, steps + 1):
                t = index / steps
                row = draw(phase, ra0 + (ra1 - ra0) * t, f0 * (f1 / f0) ** t)
                rows.append(dict(lap=lap, phase=phase, step=index, **row))
            if phase == "zoom in":
                settles.append(settle(ra1, f1, 12))
    with dest.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(dest.with_suffix(".json"), dict(build=build, executable=sys.executable, module=str(origin),
               qt=qVersion(), gpu=renderer, gl=gl_version, framebuffer=[width, height],
               dpr=w.devicePixelRatioF(), magnitude=w._star_magnitude_limit, base_objects=len(objects),
               warmup=warmup, zoom_settles=settles, frames=len(rows),
               photos_loaded=[k for k, v in getattr(w, "_deep_sky_textures", {}).items() if not v.isNull()],
               milky_way_mode=w._milky_way_render_mode, milky_way_renderer=w._milky_way_renderer_mode))
    w.close()


def launch(build, install, output, size, steps, passes):
    from unittest.mock import patch
    module = importlib.import_module(Path(__file__).stem)
    # Windows spawn must already be imported before narrowing the child's import paths.
    importlib.import_module("multiprocessing.popen_spawn_win32")
    process = mp.get_context("spawn").Process(target=module.worker,
                 args=(build, str(output), size, steps, passes, str(install)))
    if build == "installed":
        internal = install.parent / "_internal"
        mp.set_executable(str(install))
        try:
            with patch.object(sys, "frozen", True, create=True), patch.object(
                    sys, "path", [str(Path(__file__).parent.resolve()), str(internal / "base_library.zip"), str(internal)]):
                process.start()
        finally:
            mp.set_executable(sys.executable)
    else:
        process.start()
    process.join(600)
    if process.is_alive():
        process.terminate()
        process.join()
        raise TimeoutError(f"Benchmark worker timed out: {output}")
    if process.exitcode or not output.with_suffix(".json").is_file():
        error = output.with_suffix(".error.txt")
        raise RuntimeError(error.read_text(encoding="utf-8") if error.exists() else f"Worker exited {process.exitcode}: {output}")


def machine_details():
    command = """
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $pc = Get-CimInstance Win32_ComputerSystem
    $video = Get-CimInstance Win32_VideoController
    [pscustomobject]@{
        cpu = $cpu.Name.Trim()
        cores = $cpu.NumberOfCores
        threads = $cpu.NumberOfLogicalProcessors
        ram_gib = [math]::Round($pc.TotalPhysicalMemory / 1GB, 1)
        displays = @($video | Select-Object Name,DriverVersion,CurrentHorizontalResolution,CurrentVerticalResolution,CurrentRefreshRate)
    } | ConvertTo-Json -Depth 4
    """
    try:
        raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command],
                                      text=True, timeout=20, stderr=subprocess.DEVNULL)
        return json.loads(raw)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def input_details():
    root = ROOT / "sky-atlas"
    inputs = [*root.glob("hipparcos*.json"), *root.glob("tycho2*.json"), root / "deep-sky/ngc.json"]
    return dict(machine=machine_details(), route_version=1,
                catalogs={str(p.relative_to(root)): p.stat().st_size for p in inputs if p.exists()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--installed", type=Path, default=Path(os.getenv("LOCALAPPDATA", "")) /
                   "CitizenAstronomy.CAst/current/CitizenAstronomyAlphaReview.exe")
    p.add_argument("--output", type=Path, required=True, help="New directory for this comparison")
    p.add_argument("--sizes", choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--steps", type=int, default=40, help="Camera samples per phase")
    p.add_argument("--passes", type=int, default=2, help="Visits to the route inside each process")
    p.add_argument("--rounds", type=int, default=2, help="Independent processes per build/resolution")
    args = p.parse_args()
    install = args.installed.resolve(strict=True)
    if min(args.steps, args.passes, args.rounds) < 1:
        p.error("steps, passes and rounds must be positive")
    if len(args.sizes) != len(set(args.sizes)):
        p.error("each resolution must appear once")
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    version = ET.parse(install.parent / "sq.version").findtext(".//{*}version")
    os.environ.update(QT_ENABLE_HIGHDPI_SCALING="0", QT_SCALE_FACTOR="1",
                      CITIZEN_PHOTOMETRY_CONFIG_PATH=str(directory / "settings.json"),
                      CITIZEN_PHOTOMETRY_STATE_PATH=str(directory / "state.json"))
    sys.path.insert(0, str(ROOT))
    from photometry_app.core.sky_atlas_star_field import cached_star_field_covers_limit
    if not cached_star_field_covers_limit(ROOT, 12):
        raise RuntimeError("Install a local mag-12 catalog before benchmarking")
    write_json(directory / "manifest.json", dict(installed_version=version, installed_sha256=digest(install),
               source_module_sha256=digest(ROOT / "photometry_app/ui/main_window.py"),
               revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               steps=args.steps, passes=args.passes, rounds=args.rounds, sizes=args.sizes,
               started_utc=datetime.now(UTC).isoformat(), catalog_root=str(ROOT / "sky-atlas"), **input_details()))
    for block in range(args.rounds):
        sizes = list(args.sizes) if block % 2 == 0 else list(reversed(args.sizes))
        for size in sizes:
            builds = ["installed", "source"]
            if (args.sizes.index(size) + block) % 2:
                builds.reverse()
            for build in builds:
                stem = directory / f"r{block+1}-{size}-{build}"
                print(f"Running {stem.name}", flush=True)
                launch(build, install, stem, size, args.steps, args.passes)
    from report_sky_atlas_route import generate
    generate(directory)
    print(f"Completed {directory / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
