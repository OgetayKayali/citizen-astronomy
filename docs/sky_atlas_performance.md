# Sky Atlas performance comparison

Run this benchmark on Windows from the repository with its Python environment, an installed Citizen Astronomy alpha, and a local Hipparcos/Tycho catalog covering magnitude 12. Use the same machine, power mode, GPU driver and background workload for comparisons across dates. Leave the computer idle during the run.

```powershell
$run = Get-Date -Format 'yyyy-MM-dd_HHmmss'
& .\.venv\Scripts\python.exe scripts\benchmark_sky_atlas_route.py --output "benchmark_results\sky_atlas_$run"
```

The default installation is the current Velopack executable under the user's local application data. Use `--installed "C:\path\to\CitizenAstronomyAlphaReview.exe"` to select a particular installation with its matching `_internal` directory and `sq.version`. Verify the version in the report, since the current installation can change after an update. The script uses the installed executable's Windows multiprocessing entry point to run its packaged renderer and Qt. The source worker uses the project Python and the working tree, including uncommitted changes. Both access the repository's local star data.

## Workload

- Draw at 1280×720, 1920×1080, 2560×1440 and 3840×2160 physical pixels at device pixel ratio 1. The harness verifies each OpenGL framebuffer with one readback before timing. It uses a hidden full-size atlas widget so all four sizes can run on a single monitor.
- The simulated clock stays at 04:30 UTC on July 14, 2026. The observer is at 40.7° N, 74° W. Ground, atmosphere, the high-resolution OpenGL Milky Way, Messier and NGC are enabled. The star limit is 12 and the sky is Bortle 1. Twinkle is disabled. The source renderer uses its local photographic overlays where available.
- Start at RA 255°, declination −24.4°, with a 45° field. Pan to RA 271°, zoom logarithmically to 2°, and hold until the magnitude-12 local field is ready. Pan four degrees across Sagittarius and back, zoom out, and return to the starting position.
- Each of the six moving phases contains 40 camera poses. The camera setter follows identical world coordinates on all builds and enters the renderer's drag or wheel state. Each pose polls the catalog reader and triggers one Qt paint. The harness synchronizes GPU completion before advancing. Faster runs cover the same angular distance in less wall time.
- Each fresh process warms the starting view and runs two laps. Two rounds reverse the build order at every resolution. The default matrix measures 7,680 moving frames across 16 processes. Startup, the starting warmup and the close-field holds are outside the moving-frame percentiles. The OS and driver caches stay warm across processes.

For a quick integration check, add `--sizes 720p --steps 8 --passes 1 --rounds 1`. Keep the default workload for comparisons intended to track regressions. Choose a new output directory every time.

## Reading a run

Frame-time tables show milliseconds and the corresponding FPS. Mean-frame FPS is the number of measured frames divided by their total elapsed time. FPS alongside a percentile describes the rate equivalent to that frame time. The source comparison includes a dedicated table for the 2°–45° outward zoom.

Open `report.md` in the output directory. It includes median, p95, p99 and worst moving-frame times, the percentages beyond 60 Hz and 30 Hz frame budgets, per-phase comparisons, round and lap variability, a per-frame timeline and a slower-machine sensitivity table. A pose that takes 100 ms can be felt as a hitch even when the median frame takes under 10 ms. Compare the same resolution, phase and build across dates and check whether a difference persists in both independent rounds.

Use the process CSV to identify the work behind a stall. The `ms` column measures elapsed time from dispatching the pose to completing its Qt update and synchronized GPU work. The synchronous catalog integration time is in `field_install_ms`. The `paint_ms` column includes Qt and driver calls and `finish_ms` measures the remaining GPU wait after paint. The CPU visible-object list and the GL submission counter describe different rendering paths. Neither counts individual stars visible on the screen. The process JSON includes the GPU and runtime origin, the framebuffer, photo assets loaded, and the close-field wait and its longest individual frame.

The fixture exercises the atlas widget with synthetic camera movement. OS mouse handling, window composition, monitor refresh pacing, and shell or sidebar overhead need a presented-frame or interactive test. The sensitivity table scales the recorded frame times arithmetically. A real slower PC can have different relative costs for catalog processing, graphics and storage.

Regenerate the report from a completed run with:

```powershell
& .\.venv\Scripts\python.exe scripts\report_sky_atlas_route.py "benchmark_results\sky_atlas_$run"
```

To compare source changes across two saved runs, add `--before "benchmark_results\<earlier-run>"` to the report command. It checks the route, framebuffers, driver, catalog inputs and installed control, then writes `before-after.md` and a paired frame-time plot in the newer run directory.
