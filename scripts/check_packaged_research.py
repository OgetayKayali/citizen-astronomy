"""Offline packaged-worker smoke with isolated evidence and no real claims."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QProcess, QProcessEnvironment


def _run_cached_case(app, exe, lease, report):
    with tempfile.TemporaryDirectory(prefix="cast-worker-test-") as directory:
        root = Path(directory)
        dest = root / "CitizenAstronomy" / "Research" / lease["id"]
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
            for expected in ("Preparing analysis", "Checking report", "report"):
                if not worker.canReadLine():
                    worker.waitForReadyRead(90000)
                if not worker.canReadLine():
                    raise RuntimeError(f"Missing {expected}, status {worker.state()}, "
                                       f"exit {worker.exitCode()}, stderr {bytes(worker.readAllStandardError())[:500]!r}")
                event = json.loads(bytes(worker.readLine()))
                if expected == "report":
                    if event.get("report") != report:
                        raise RuntimeError(f"Invalid report {event}")
                elif event.get("stage") != expected:
                    raise RuntimeError(f"Expected {expected}, received {event}")
                else:
                    worker.write(b"go\n")
                print(expected, flush=True)
            if worker.state() != QProcess.ProcessState.NotRunning:
                if not worker.waitForFinished(15000):
                    raise RuntimeError("Worker failed to exit")
            if worker.exitCode() or worker.exitStatus() != QProcess.ExitStatus.NormalExit:
                raise RuntimeError("Worker failed")
        finally:
            if worker.state() != QProcess.ProcessState.NotRunning:
                worker.kill()
                worker.waitForFinished(5000)


def check(exe):
    app = QCoreApplication.instance() or QCoreApplication([])
    ztf_batch = dict(id="ztf_20190209_000570_zr_c07_q3", ra=143., dec=17.,
                     frames=[[f"20190209{100000*i}", 2458523.5+i/10, 30, 2] for i in range(1, 5)])
    _run_cached_case(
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
    _run_cached_case(
        app, exe,
        dict(id=str(uuid4()), engine_version="cast-tess-diff-v1", science_version=3, manifest=tess_batch),
        tess_report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    check(parser.parse_args().exe)
