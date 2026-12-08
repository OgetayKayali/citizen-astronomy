"""Verify a Sky Atlas benchmark and regenerate its Markdown report from the raw samples."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

from benchmark_sky_atlas_route import PHASES, SIZES


def percentile(values, pct):
    values = sorted(values)
    position = (len(values) - 1) * pct / 100
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def above(values, threshold):
    return 100 * sum(t > threshold for t in values) / len(values)


def frame_rate(ms):
    return f"{ms:.1f} ms ({1000 / ms:.1f} FPS)"


def zoom_comparison(lines, sizes, old_groups, new_groups):
    lines += ["", "## Zooming out from 2° to 45°", "",
              "FPS is computed as 1,000 divided by the frame time in milliseconds. "
              "Mean-frame FPS gives throughput across all measured zoom-out poses. "
              "The FPS beside p95 is the equivalent rate for a slow frame."]
    table(lines, ["Framebuffer", "Source", "Mean frame", "Median frame", "p95 frame", "Worst frame",
                  "Over 16.7 ms", "Over 33.3 ms"])
    for size in sizes:
        for label, groups in (("Before", old_groups), ("After", new_groups)):
            times = [r["ms"] for r in groups[size, "source"] if r["phase"] == "zoom out"]
            row(lines, " × ".join(map(str, SIZES[size])), label,
                *(frame_rate(t) for t in (fmean(times), median(times), percentile(times, 95), max(times))),
                f"{above(times, 1000/60):.1f}%", f"{above(times, 1000/30):.1f}%")
    lines += ["", "Zoom-out p95 by visit, pooling independent processes at the same resolution."]
    laps = sorted({r["lap"] for r in new_groups[sizes[0], "source"]})
    table(lines, ["Framebuffer", "Visit", "Before", "After"])
    for size in sizes:
        for lap in laps:
            row(lines, size, lap, *(frame_rate(percentile(
                [r["ms"] for r in g[size, "source"] if r["phase"] == "zoom out" and r["lap"] == lap], 95))
                for g in (old_groups, new_groups)))


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    groups, metadata = {}, {}
    route = []
    for lap in range(1, manifest["passes"] + 1):
        for phase, ra0, ra1, f0, f1 in PHASES:
            for i in range(1, manifest["steps"] + 1):
                t = i / manifest["steps"]
                route.append((lap, phase, i, round(ra0 + (ra1 - ra0) * t, 5),
                              -24.4, round(f0 * (f1 / f0) ** t, 5)))
    renderers = set()
    catalogs = set()
    for size in manifest["sizes"]:
        for build in ("installed", "source"):
            key = size, build
            groups[key], metadata[key] = [], []
            for block in range(1, manifest["rounds"] + 1):
                stem = directory / f"r{block}-{size}-{build}"
                info = json.loads(stem.with_suffix(".json").read_text())
                with stem.with_suffix(".csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                poses = [(int(r["lap"]), r["phase"], int(r["step"]), float(r["ra"]),
                          float(r["dec"]), float(r["fov"])) for r in rows]
                if (poses != route or len(rows) != info["frames"] or info["build"] != build
                        or tuple(info["framebuffer"]) != SIZES[size] or info["magnitude"] != 12
                        or len(info["zoom_settles"]) != manifest["passes"]
                        or any(s["last"]["field_limit"] < 12 or not s["last"]["field_stars"]
                               for s in info["zoom_settles"])):
                    raise ValueError(f"Route, framebuffer or catalog validation failed in {stem}")
                for r in rows:
                    r.update(block=block, lap=int(r["lap"]), step=int(r["step"]))
                    for field in ("ms", "paint_ms", "finish_ms", "field_install_ms"):
                        r[field] = float(r[field])
                    if not math.isfinite(r["ms"]) or r["ms"] <= 0:
                        raise ValueError(f"Invalid elapsed time in {stem}")
                groups[key].extend(rows)
                metadata[key].append(info)
                renderers.add(info["gpu"])
                catalogs.add(info["base_objects"])
    if len(renderers) != 1 or len(catalogs) != 1:
        raise ValueError("GPU or base catalog count differs between conditions")
    return manifest, groups, metadata


def table(lines, columns):
    lines += ["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]


def row(lines, *cells):
    lines.append("| " + " | ".join(map(str, cells)) + " |")


def plot_route(directory, groups, size, steps, *, builds=("installed", "source"), filename="route.png"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(11.2, 5.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    fig.suptitle(f"Sky Atlas at {size}  ·  First route through Sagittarius", fontsize=16)
    for ax, build in zip(axes, builds):
        rows = [r for r in groups[size, build] if r["block"] == 1 and r["lap"] == 1]
        times = [r["ms"] for r in rows]
        ax.plot(range(1, len(rows)+1), times, color="#215589", linewidth=1.35)
        installs = [(i, r["ms"]) for i, r in enumerate(rows, 1) if r["field_install_ms"] > r["ms"]/2]
        if installs:
            xs, ys = zip(*installs)
            ax.scatter(xs, ys, color="#b74c08", s=18, zorder=3)
        for k in range(1, len(PHASES)):
            ax.axvline(k*steps+.5, color="#bbc3ca", linewidth=.7)
        for hz in (30, 60):
            ax.axhline(1000/hz, color="#58656e", linestyle="--", linewidth=.7)
        ax.set_title(build.capitalize(), loc="left", fontsize=11)
        ax.set_ylabel("Frame time (ms)")
        ax.set_yscale("log")
        ticks = [2, 5, 10, 1000/60, 1000/30, 100, 300]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter(["2", "5", "10", "16.7", "33.3", "100", "300"]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(handles=[Line2D([], [], marker="o", linestyle="", color="#b74c08",
                                      label="Star-field installation >50% of frame time")],
                   loc="upper right", fontsize=8, frameon=True)
    axes[-1].set_xticks([(k+.5)*steps+.5 for k in range(len(PHASES))],
                        [phase.capitalize() for phase, *_ in PHASES])
    axes[-1].set_xlim(.5, len(PHASES)*steps+.5)
    axes[-1].set_xlabel("Camera movement in playback order  ·  Dashed lines show 60 and 30 Hz frame budgets")
    fig.savefig(directory / filename, dpi=150)


def plot_zoom_out(directory, sizes, old_groups, new_groups):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 2.6 * math.ceil(len(sizes) / 2)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(math.ceil(len(sizes) / 2), 2, squeeze=False, sharex=True, sharey=True).flat
    bands = [(2, 4), (4, 8), (8, 16), (16, 32), (32, 45)]
    for size, ax in zip(sizes, axes):
        for label, groups, color in (("Before", old_groups, "#a64616"), ("After", new_groups, "#13648a")):
            rows = [r for r in groups[size, "source"] if r["phase"] == "zoom out"]
            times = []
            for lo, hi in bands:
                samples = [r["ms"] for r in rows if lo < float(r["fov"]) <= hi]
                times.append(percentile(samples, 95) if samples else math.nan)
            ax.plot(range(len(bands)), times, marker="o", color=color, label=label)
        ax.axhline(1000/60, color="#626b72", linestyle="--", linewidth=.8)
        ax.set_title(" × ".join(map(str, SIZES[size])), loc="left", fontsize=11)
        ax.set_xticks(range(len(bands)), [f"{lo}–{hi}°" for lo, hi in bands])
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.spines[["top", "right"]].set_visible(False)
    if len(sizes) % 2:
        fig.axes[-1].set_visible(False)
    fig.axes[0].legend(loc="upper left", frameon=False, ncols=2, fontsize=8)
    fig.suptitle("Sky Atlas zoom-out  ·  95th-percentile frame time", fontsize=15)
    fig.supylabel("Frame time (ms)")
    fig.supxlabel("Field of view during zoom-out  ·  Dashed line is 16.7 ms (60 FPS)", fontsize=10)
    fig.savefig(directory / "zoom-out.png", dpi=150)


def compare_sources(before, after):
    old, old_groups, old_info = load(before)
    new, new_groups, new_info = load(after)
    for key in ("route_version", "sizes", "rounds", "passes", "steps", "catalogs", "installed_sha256"):
        if old.get(key) != new.get(key):
            raise ValueError(f"Comparison conditions differ for {key}")
    lines = ["# Sky Atlas source performance before and after", "",
             f"Before: `{before.name}`. After: `{after.name}`. "
             "Each cell shows before → after. Elapsed times include completion of the GPU frame."]
    comparison = [[r for size in new["sizes"] for r in g[size, "source"]] for g in (old_groups, new_groups)]
    old_hitches, new_hitches = (sum(r["ms"] > 100 for r in rows) for rows in comparison)
    lines += ["", f"**Frames exceeding 100 ms: {old_hitches} before and {new_hitches} after**, "
              f"out of {len(comparison[0]):,} moving frames per source revision."]
    table(lines, ["Framebuffer", "Median frame", "p95 frame", "p99 frame", "Worst frame", ">100 ms frames", ">16.7 ms"])
    def pair(values, fmt=".1f"):
        return " → ".join(format(v, fmt) for v in values)
    for size in new["sizes"]:
        for a, b in zip(old_info[size, "source"], new_info[size, "source"]):
            for key in ("gpu", "gl", "qt", "framebuffer", "dpr", "magnitude", "base_objects",
                        "photos_loaded", "milky_way_mode", "milky_way_renderer"):
                if a[key] != b[key]:
                    raise ValueError(f"{size}: source workloads differ for {key}")
        times = [[r["ms"] for r in g[size, "source"]] for g in (old_groups, new_groups)]
        stats = [(median(ts), percentile(ts, 95), percentile(ts, 99), max(ts)) for ts in times]
        row(lines, " × ".join(map(str, SIZES[size])),
            *(" → ".join(map(frame_rate, values)) for values in zip(*stats)),
            pair((sum(t > 100 for t in ts) for ts in times), "d"), pair(above(ts, 1000/60) for ts in times) + "%")
    for title, phase, min_fov, max_fov in (("Zoom-out at 5.50°–5.95°", "zoom out", 5.50, 5.95),
                                            ("Zoom-out from 2° to 32°", "zoom out", 2, 32),
                                            ("Zoom-out from 32° to 45°", "zoom out", 32, 45),
                                            ("Wide pan at 45°", "wide pan", 0, 45)):
        lines += ["", f"## {title}", "",
                  "Mean FPS gives throughput. FPS beside p95 describes the equivalent rate for a slow frame."]
        table(lines, ["Resolution", "Frames per revision", "Mean before → after", "p95 before → after",
                      "Worst before → after", "Frames over 16.7 ms", "Installed control p95 before → after"])
        for size in new["sizes"]:
            def sample(groups, build):
                return [r["ms"] for r in groups[size, build]
                        if r["phase"] == phase and min_fov < float(r["fov"]) <= max_fov]
            samples = [sample(groups, "source") for groups in (old_groups, new_groups)]
            if not samples[0]:
                continue
            controls = [sample(groups, "installed") for groups in (old_groups, new_groups)]
            row(lines, size, len(samples[0]),
                *(" → ".join(frame_rate(stat(ts)) for ts in samples)
                  for stat in (fmean, lambda ts: percentile(ts, 95), max)),
                pair((sum(t > 1000/60 for t in ts) for ts in samples), "d"),
                " → ".join(frame_rate(percentile(ts, 95)) for ts in controls))
    if "4k" in new["sizes"]:
        lines += ["", "## 4K zoom-out frames below 60 FPS", "",
                  "Counts use the unrounded 1,000/60 ms budget across both rounds and both visits when using the standard route."]
        table(lines, ["FOV", "Frames per revision", "p95 before → after", "Worst before → after",
                      "Misses before → after", "Before at FOV", "After at FOV"])
        for lo, hi in ((2, 4), (4, 8), (8, 16), (16, 32)):
            bands = [[r for r in g["4k", "source"] if r["phase"] == "zoom out" and lo < float(r["fov"]) <= hi]
                     for g in (old_groups, new_groups)]
            if not bands[0]:
                continue
            times = [[r["ms"] for r in band] for band in bands]
            misses = [[r for r in band if r["ms"] > 1000/60] for band in bands]
            row(lines, f"{lo}–{hi}°", len(times[0]),
                " → ".join(frame_rate(percentile(ts, 95)) for ts in times),
                " → ".join(frame_rate(max(ts)) for ts in times), pair(map(len, misses), "d"),
                *(", ".join(f"{float(r['fov']):.2f}°" for r in rows) or "—" for rows in misses))
    zoom_comparison(lines, new["sizes"], old_groups, new_groups)
    plot_zoom_out(after, new["sizes"], old_groups, new_groups)
    lines += ["", "![Slow-frame time by zoom-out field of view](zoom-out.png)"]
    lines += ["", "## Catalog application and readiness", "",
              "Field swap costs are timed on the UI thread. The close hold measures the time after zoom-in "
              "until the magnitude-12 field is ready. The benchmark continues drawing during the hold."]
    table(lines, ["Size", "Moving swaps", "Median swap ms", "Worst swap ms", "Median close hold ms",
                  "Worst close-hold frame ms", "Deep-pan poses with active field at mag 12",
                  "Installed control p95 ms"])
    for size in new["sizes"]:
        swaps = [[r["field_install_ms"] for r in g[size, "source"] if r["field_install_ms"] > 0]
                 for g in (old_groups, new_groups)]
        holds = [[s for i in info[size, "source"] for s in i["zoom_settles"]] for info in (old_info, new_info)]
        deep = [[r for r in g[size, "source"] if r["phase"] in ("deep pan", "deep return")]
                for g in (old_groups, new_groups)]
        row(lines, size, pair(map(len, swaps), "d"), pair(median(s) if s else 0 for s in swaps),
            pair(max(s, default=0) for s in swaps), pair(median(s["ms"] for s in h) for h in holds),
            pair(max(s["worst_ms"] for s in h) for h in holds),
            pair(100 * sum(float(r["field_limit"]) >= 12 for r in rows) / len(rows) for rows in deep) + "%",
            pair(percentile([r["ms"] for r in g[size, "installed"]], 95) for g in (old_groups, new_groups)))
    lines += ["", "## Camera movement", "", "95th-percentile moving-frame time with its equivalent frame rate."]
    table(lines, ["Phase", *new["sizes"]])
    for phase, *_ in PHASES:
        row(lines, phase, *(" → ".join(frame_rate(percentile(
            [r["ms"] for r in g[size, "source"] if r["phase"] == phase], 95))
            for g in (old_groups, new_groups)) for size in new["sizes"]))
    size = "1080p" if "1080p" in new["sizes"] else new["sizes"][0]
    panels = {(size, "before"): old_groups[size, "source"], (size, "after"): new_groups[size, "source"]}
    plot_route(after, panels, size, new["steps"], builds=("before", "after"), filename="before-after.png")
    lines += ["", "![Source frame times before and after](before-after.png)", "",
              "Both runs use the same number of camera poses. The camera advances after each completed frame, "
              "so a faster renderer can reach the next pose earlier relative to background catalog reads. "
              "Percentiles cover movement only. Framebuffer measurements exclude desktop presentation and input latency."]
    (after / "before-after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(directory):
    m, groups, metadata = load(directory)
    first = next(iter(metadata.values()))[0]
    source_rows = [r for (size, build), rows in groups.items() if build == "source" for r in rows]
    long_frames = [r for r in source_rows if r["ms"] > 100]
    dominated = sum(r["field_install_ms"] > r["ms"]/2 for r in long_frames)
    hitch_summary = (f"Across all tested sizes, **{len(long_frames)} of {len(source_rows):,} source movement frames "
                     "exceeded 100 ms**.")
    if long_frames:
        hitch_summary += f" Synchronous star-field installation occupied more than half of {dominated} of those frames."
    lines = ["# Sky Atlas pan and zoom benchmark", "",
             f"Installed **{m['installed_version']}** and the current working tree. "
             f"Measured {sum(map(len, groups.values())):,} moving frames on {first['gpu']}. "
             f"Driver and OpenGL identification: `{first['gl']}`.", "",
             hitch_summary,
             "", "## Frame time by resolution", "",
             "Milliseconds per camera pose, through GPU completion. Smaller values are faster. "
             "The 95th percentile is the time within which 95% of frames completed. "
             "Budget misses describe this route at the selected sample density."]
    table(lines, ["Resolution", "Build", "Mean frame", "Median frame", "p95 frame", "p99 frame", "Worst frame",
                  ">16.7 ms (60 Hz)", ">33.3 ms (30 Hz)", ">50 ms"])
    for (size, build), rows in groups.items():
        ts = [r["ms"] for r in rows]
        row(lines, size, build, *(frame_rate(v) for v in
            (fmean(ts), median(ts), percentile(ts, 95), percentile(ts, 99), max(ts))),
            *(f"{above(ts, b):.1f}%" for b in (1000/60, 1000/30, 50)))

    lines += ["", "## Where movement slows", "",
              "Each cell gives installed / source p95 frame time in milliseconds. "
              "The deep pan and return cross the same four degrees in opposite directions."]
    table(lines, ["Camera movement", *m["sizes"]])
    for phase, *_ in PHASES:
        cells = []
        for size in m["sizes"]:
            times = [percentile([r["ms"] for r in groups[size, b] if r["phase"] == phase], 95)
                     for b in ("installed", "source")]
            cells.append(" / ".join(frame_rate(t) for t in times))
        row(lines, phase, *cells)
    plot_size = "1080p" if "1080p" in m["sizes"] else m["sizes"][0]
    plot_route(directory, groups, plot_size, m["steps"])
    lines += ["", f"![Per-frame latency on the first {plot_size} route](route.png)"]

    lines += ["", "## Drawing versus catalog updates", "",
              "Frames that applied a new star field are grouped separately. The last column counts "
              "moving frames over 100 ms in which field installation alone took more than half the frame."]
    table(lines, ["Resolution", "Build", "Frames with install", "Median install cost (ms)",
                  "p95 frame without install (ms)", "Install-dominated / all >100 ms"])
    for key, rows in groups.items():
        installs = [r["field_install_ms"] for r in rows if r["field_install_ms"]]
        regular = [r["ms"] for r in rows if not r["field_install_ms"]]
        hitches = [r for r in rows if r["ms"] > 100]
        row(lines, *key, len(installs), f"{median(installs):.1f}" if installs else "—",
            f"{percentile(regular, 95):.1f}" if regular else "—",
            f"{sum(r['field_install_ms'] > r['ms']/2 for r in hitches)} / {len(hitches)}")

    lines += ["", "## Largest moving-frame stalls", "",
              "The field-install column times the widget synchronously applying an already-read catalog field. "
              "Paint includes Qt drawing and driver calls. The finish column measures wall time from submission "
              "through glFinish and the render thread resuming in Python. Draw-call attribution requires separate GPU timings."]
    table(lines, ["Resolution", "Build", "Round/lap/step", "Phase", "FOV", "Frame ms",
                  "Field install ms", "Paint ms", "GPU finish ms", ">100 ms frames with install / all"])
    for (size, build), rows in groups.items():
        worst = max(rows, key=lambda r: r["ms"])
        hitches = [r for r in rows if r["ms"] > 100]
        row(lines, size, build, f"{worst['block']}/{worst['lap']}/{worst['step']}", worst["phase"],
            f"{float(worst['fov']):.1f}°", *(f"{worst[k]:.1f}" for k in
            ("ms", "field_install_ms", "paint_ms", "finish_ms")),
            f"{sum(r['field_install_ms'] > 0 for r in hitches)} / {len(hitches)}")

    lines += ["", "## Repeatability and close-field loading", "",
              "Round p95 values use separate processes. Lap p95 values show first and repeat visits within "
              "each process, pooled across rounds. At the end of the inward zoom, the camera holds until "
              "the magnitude-12 field is installed and at least four frames have drawn. Hold times include "
              "responsive frames while the background reader works and are excluded from movement statistics."]
    table(lines, ["Resolution", "Build", "p95 by round (ms)", "p95 by lap (ms)",
                  "Close hold range (s)", "Longest single hold frame (ms)"])
    for key, rows in groups.items():
        def parts(field, n):
            return " / ".join(f"{percentile([r['ms'] for r in rows if r[field] == i], 95):.1f}"
                              for i in range(1, n+1))
        holds = [s for info in metadata[key] for s in info["zoom_settles"]]
        durations = [s["ms"]/1000 for s in holds]
        row(lines, *key, parts("block", m["rounds"]), parts("lap", m["passes"]),
            f"{min(durations):.2f}–{max(durations):.2f}", f"{max(s['worst_ms'] for s in holds):.1f}")

    lines += ["", "## Slower-PC sensitivity", "",
              "Percentage of source movement frames exceeding 33.3 ms if each measured frame took the "
              "indicated multiple of its original time. These are arithmetic scenarios. CPU, GPU, storage, "
              "power settings and display scaling can affect different phases by different amounts on an actual PC."]
    table(lines, ["Resolution", "Measured", "1.5× frame time", "2× frame time"])
    for size in m["sizes"]:
        times = [r["ms"] for r in groups[size, "source"]]
        row(lines, size, *(f"{above(times, 1000/30/k):.1f}%" for k in (1, 1.5, 2)))

    lines += ["", "## Test conditions", "",
              f"- {m['rounds']} independent process(es) per build and size, {m['passes']} lap(s) per process "
              f"and {m['steps']} equal steps per phase. Build order alternates by size and reverses on the next round.",
              "- Fixed sky at 2026-07-14 04:30 UTC from latitude 40.7°, longitude −74°, elevation 10 m. "
              "Sagittarius route at declination −24.4°. Wide pan from RA 255° to 271° at 45° FOV, logarithmic "
              "zoom to 2°, pan to 275° and back, then retrace the zoom and wide pan.",
              f"- Both loaded {first['base_objects']:,} base objects from the same local cache with Messier and NGC "
              "enabled. Both used a magnitude-12 limit, Bortle 1, atmosphere and ground on, twinkle off and "
              "the full, high-resolution OpenGL Milky Way setting. Field-of-view filtering still applies during wide views.",
              "- Each pose uses the widget’s camera setter and the renderer’s drag or wheel interaction state. "
              "The harness polls the field reader once per pose and coalesces the resulting update into one Qt paint. "
              "It checks the physical framebuffer size and camera coordinates. GPU completion is synchronized per frame. "
              "Widget-only rendering at DPR 1 excludes input devices, the surrounding UI, compositor presentation and display scanout.",
              "- The first wide field is warmed before timing. OS disk and driver caches are retained. "
              "Asynchronous field availability can differ between runs. The timed movement samples have equal weight per pose.",
              f"- Installed Qt {metadata[m['sizes'][0], 'installed'][0]['qt']}, source Qt "
              f"{metadata[m['sizes'][0], 'source'][0]['qt']}. Locally loaded photo assets in the source runs: "
              + (", ".join(sorted({p for size in m["sizes"] for i in metadata[size, "source"] for p in i["photos_loaded"]})) or "none") + ".",
              "- The manifest records the installed executable and source renderer fingerprints. The adjacent CSV files "
              "contain all timed frames. Each process JSON records its actual runtime, GPU, dimensions, and hold measurements."]
    machine = m.get("machine", {})
    if machine:
        lines.append(f"- Host: {machine['cpu']}, {machine['cores']} cores, {machine['threads']} threads, "
                     f"{machine['ram_gib']} GiB OS-visible memory.")
        for display in machine.get("displays", []):
            if display.get("CurrentRefreshRate"):
                lines.append(f"- Active desktop on {display['Name']}: {display['CurrentHorizontalResolution']} × "
                             f"{display['CurrentVerticalResolution']} at {display['CurrentRefreshRate']} Hz.")
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--before", type=Path, help="Compare the source measurements with a previous matching run")
    args = parser.parse_args()
    generate(args.directory)
    if args.before:
        compare_sources(args.before, args.directory)
