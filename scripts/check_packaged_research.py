"""Offline packaged-worker smoke with isolated evidence and no real claims."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QProcess, QProcessEnvironment


def _run_case(app, exe, lease, report=None):
    with tempfile.TemporaryDirectory(prefix="cast-worker-test-") as directory:
        root = Path(directory)
        dest = root / "CitizenAstronomy" / "Research" / lease["id"]
        if report is not None:
            dest.mkdir(parents=True)
            fingerprint = hashlib.sha256(json.dumps(lease["manifest"], sort_keys=True).encode()).hexdigest()
            (dest / "submission.json").write_text(json.dumps(dict(fingerprint=fingerprint, report=report)))
        worker = QProcess(app)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("LOCALAPPDATA", directory)
        worker.setProcessEnvironment(env)
        worker.setWorkingDirectory(directory)
        worker.start(str(exe.resolve()), ["--research-worker"])
        if not worker.waitForStarted(15000):
            raise RuntimeError(worker.errorString())
        try:
            worker.write(json.dumps(dict(lease=lease, cores=1, scratch=directory)).encode() + b"\n")
            # A cached report skips importing the TESS pipeline. For a fresh tile
            # stop at the checkpoint before the first network request.
            stages = (("Preparing analysis", "Checking report", "report") if report is not None
                      else ("Preparing analysis", "Reading TESS cube metadata", "cancelled"))
            for expected in stages:
                deadline = monotonic() + 90
                while not worker.canReadLine() and worker.state() != QProcess.ProcessState.NotRunning:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    worker.waitForReadyRead(max(1, int(remaining * 1000)))
                if not worker.canReadLine():
                    raise RuntimeError(f"Missing {expected}, status {worker.state()}, "
                                       f"exit {worker.exitCode()}, stderr {bytes(worker.readAllStandardError())[:500]!r}")
                event = json.loads(bytes(worker.readLine()))
                if expected == "cancelled":
                    if event.get("error") != "EOFError":
                        raise RuntimeError(f"Expected a cancelled worker, received {event}")
                elif expected == "report":
                    if event.get("report") != report:
                        raise RuntimeError(f"Invalid report {event}")
                elif event.get("stage") != expected:
                    raise RuntimeError(f"Expected {expected}, received {event}")
                elif expected == "Reading TESS cube metadata":
                    worker.closeWriteChannel()
                else:
                    worker.write(b"go\n")
                print(expected, flush=True)
            if worker.state() != QProcess.ProcessState.NotRunning:
                if not worker.waitForFinished(15000):
                    raise RuntimeError("Worker failed to exit")
            expected_exit = 0 if report is not None else 1
            if worker.exitCode() != expected_exit or worker.exitStatus() != QProcess.ExitStatus.NormalExit:
                raise RuntimeError("Worker failed")
        finally:
            if worker.state() != QProcess.ProcessState.NotRunning:
                worker.kill()
                worker.waitForFinished(5000)


def check(exe):
    app = QCoreApplication.instance() or QCoreApplication([])
    ztf_batch = dict(id="ztf_20190209_000570_zr_c07_q3", ra=143., dec=17.,
                     frames=[[f"20190209{100000*i}", 2458523.5+i/10, 30, 2] for i in range(1, 5)])
    _run_case(
        app, exe,
        dict(id=str(uuid4()), manifest=ztf_batch),
        dict(tracks=1, unmatched=0, coverage=4, sample=[], shuffled=0),
    )
    tess_batch = dict(
        id="tess_s0056_c2_d3_x0100_y0100", sector=56, camera=2, ccd=3, part="",
        x0=100, x1=132, y0=100, y1=132, ra=270.0, dec=66.5,
        stars=[[261105200 + i, 270.0 + i * 0.01, 66.5, 12.0, 1.0, 5700, 0.02, 1] for i in range(4)],
    )
    tess_report = dict(
        tracks=0, unmatched=0, coverage=4, shuffled=0, sample=[],
        science=dict(
            version=3, engine="cast-tess-diff-v1", tile_sha256="a" * 64,
            sector=56, camera=2, ccd=3, n_cadences_total=400, n_cadences_good=390,
            span_days=18.0, stars_catalog=4, stars_measured=4, median_red_ppm=280.0,
            jitter_rms_px=0.01, inverted_hits=0, candidates=[],
        ),
    )
    lease = dict(id=str(uuid4()), engine_version="cast-tess-diff-v1", science_version=3, manifest=tess_batch)
    _run_case(app, exe, lease, tess_report)
    _run_case(app, exe, lease)
    eb = dict(lease, id=str(uuid4()), engine_version="cast-tess-eb-v1", science_version=4)
    eb_report = dict(tess_report, science=dict(
        version=4, engine=eb["engine_version"], assignment=eb["id"], id=tess_batch["id"],
        sector=56, camera=2, ccd=3, tile_sha256="a"*64, n_cadences_good=390,
        targets_owned=4, targets_searched=4, skipped_tics=[], candidates=[],
    ))
    _run_case(app, exe, eb, eb_report)
    _run_case(app, exe, eb)
    solar_batch = dict(
        id="sol_soho_c2_20250503_1600_w01",
        instrument="soho_c2",
        frames=[[f"250503/{22987900 + i}", round(2460799.10 + i * 0.01, 6), 25.0] for i in range(6)],
    )
    solar_id = str(uuid4())
    solar_lease = dict(id=solar_id, engine_version="cast-solar-survey-v1", science_version=6, manifest=solar_batch)
    solar_report = dict(
        tracks=0, unmatched=0, coverage=1, shuffled=0, sample=[],
        science=dict(
            version=6, engine="cast-solar-survey-v1", assignment=solar_id, id=solar_batch["id"],
            observatory="SOHO", instrument="soho_c2", backend="cpu",
            coarse_factor=2, n_velocities=100, grid_hash="0" * 16,
            hashes=[f"{i:064x}" for i in range(1, 7)],
            epoch_start_jd=2460799.10, epoch_end_jd=2460799.15,
            center_ra_deg=41.0, center_dec_deg=15.5, scale_as=11.9,
            common_valid_frac=0.65, star_subtracted=True, raw_shuffled=0, candidates=[],
        ),
    )
    _run_case(app, exe, solar_lease, solar_report)
    # Exercise blind shift-and-stack auto backend selection (must fall back cleanly to CPU on macOS/non-CUDA).
    import numpy as np
    from photometry_app.core import nea_tracking_v3 as tracker
    rng = np.random.default_rng(17)
    cube = rng.normal(0.0, 1.0, size=(4, 24, 24)).astype(np.float32)
    times = np.array([0.0, 60.0, 120.0, 180.0])
    vel = np.array([[0.01, 0.0], [0.0, 0.01]], dtype=float)
    res = tracker.search(cube, times, vel, fwhm=1.5, threshold=5.0, backend="auto", max_candidates=5)
    if res["backend"] not in ("cpu", "cuda"):
        raise RuntimeError(f"Unexpected tracker backend: {res['backend']}")
    print(f"tracker auto ({res['backend']})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    check(parser.parse_args().exe)
