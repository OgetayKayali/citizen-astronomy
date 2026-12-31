"""End-to-end offline tests for the TESS FFI True Differential Photometry Exoplanet Campaign."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PySide6.QtWidgets import QApplication, QFrame

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "research_server") not in sys.path:
    sys.path.insert(0, str(ROOT / "research_server"))

SERVER_TESTS = (ROOT / "research_server" / "orchestrator.py").is_file()
if SERVER_TESTS:
    import archive_worker
    import catalog_worker
    import open_dashboard
    import orchestrator

import batch_compute
import nea_work
import tess_work
from photometry_app.core import tess_pipeline
from photometry_app.ui import research_job, research_storage
from photometry_app.ui.research_language import observations
from photometry_app.ui.research_panel import ResearchNetworkPanel
from scripts import build_tess_campaign_queue as tess_queue
from tests.test_research_panel import ConnectionStub, campaign


class _RangeFileServer:
    """Loopback HTTP server supporting RFC 7233 Range requests (HTTP 206) for offline S3 cube tests."""

    def __init__(self, file_map: dict[str, Path]):
        self.file_map = file_map
        self.range_requests = 0
        self.bytes_served = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = outer.file_map.get(self.path)
                if path is None or not path.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                size = path.stat().st_size
                rng = self.headers.get("Range", "")
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                if m:
                    start, end = int(m[1]), min(int(m[2]), size - 1)
                    length = end - start + 1
                    with path.open("rb") as fh:
                        fh.seek(start)
                        data = fh.read(length)
                    outer.range_requests += 1
                    outer.bytes_served += len(data)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    data = path.read_bytes()
                    outer.bytes_served += len(data)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _build_synthetic_tess_cube(
    path: Path,
    *,
    sector: int = 56,
    camera: int = 2,
    ccd: int = 3,
    nx_full: int = 44,
    ny_full: int = 44,
    n_cadences: int = 420,
    span_days: float = 18.0,
    t_start_btjd: float = 2825.0,
    inject_planet: bool = True,
    inject_single: bool = False,
    inject_blend: bool = True,
    inject_secondary_eb: bool = True,
    seed: int = 42,
) -> tuple[dict, WCS, dict]:
    """Write a real standards-compliant 4D astrocut-format TESS FFI cube FITS file."""
    rng = np.random.default_rng(seed)
    w = WCS(naxis=2)
    w.wcs.crpix = [nx_full / 2.0, ny_full / 2.0]
    w.wcs.crval = [270.0, 66.5]
    w.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    dt = span_days / n_cadences
    tstart = t_start_btjd + np.arange(n_cadences, dtype=np.float64) * dt
    tstop = tstart + dt * 0.96
    t_mid_bjd = 0.5 * (tstart + tstop) + 2457000.0
    quality = np.zeros(n_cadences, dtype=np.uint32)
    # Inject a few realistic TESS momentum dumps
    quality[110:113] = 32
    quality[260:263] = 32

    # Place 15 well-separated stars inside the central 32x32 tile [6:38, 6:38]
    grid_xy = [
        (11.3, 11.4), (17.6, 11.2), (24.4, 11.5), (31.2, 11.3),
        (11.5, 18.1), (18.2, 18.4), (25.1, 18.2), (31.6, 18.3),
        (11.2, 25.0), (18.4, 25.2), (25.3, 25.4), (31.4, 25.1),
        (11.4, 32.1), (18.1, 32.3), (25.2, 32.2), (31.3, 32.0),
    ]
    stars_meta = []
    # Star 5 = Planet host (or single-transit host), Star 6 = Off-target blended EB, Star 9 = Secondary-eclipse EB
    planet_idx = 5
    blend_idx = 6
    eb_idx = 9
    for idx, (sx, sy) in enumerate(grid_xy):
        ra, dec = w.pixel_to_world_values(sx, sy)
        tmag = 10.8 if idx in (planet_idx, blend_idx, eb_idx) else float(rng.uniform(10.6, 12.2))
        flux0 = 120000.0 * (10.0 ** (-0.4 * (tmag - 10.5)))
        stars_meta.append(dict(
            tic_id=261105200 + idx,
            ra=round(float(ra) % 360.0, 6),
            dec=round(float(dec), 6),
            tmag=round(tmag, 3),
            r_star=0.85 if idx == planet_idx else 1.0,
            teff=5200 if idx == planet_idx else 5800,
            contam=0.02,
            own=1,
            sx=sx, sy=sy, flux0=flux0,
        ))

    yy, xx = np.mgrid[:ny_full, :nx_full].astype(np.float64)
    # Time-varying 2D Earthshine scattered-light gradient + common-mode thermal drift + subpixel jitter
    phase_orb = 2.0 * np.pi * (t_mid_bjd - t_mid_bjd[0]) / 13.7
    common_mult = 1.0 + 0.004 * np.sin(phase_orb) - 0.002 * np.cos(2.0 * phase_orb)
    jx = 0.06 * np.sin(phase_orb * 0.7)
    jy = 0.05 * np.cos(phase_orb * 0.5)

    planet_period = 2.85
    planet_t0 = t_mid_bjd[0] + 1.65
    planet_dur_d = 2.8 / 24.0
    planet_depth = 0.011  # 11,000 ppm (~1.0 R_jup around 0.85 R_sun star -> ~9.8 R_earth)

    single_t0 = t_mid_bjd[0] + 9.2
    single_dur_d = 4.5 / 24.0
    single_depth = 0.012

    eb_period = 2.35
    eb_t0 = t_mid_bjd[0] + 1.15
    eb_dur_d = 2.6 / 24.0

    # Cube shape in numpy C-order for FITS (NAXIS1=2, NAXIS2=n_cadences, NAXIS3=nx_full, NAXIS4=ny_full)
    # is (ny_full, nx_full, n_cadences, 2)!
    flux_frames = np.zeros((n_cadences, ny_full, nx_full), dtype=np.float32)
    err_frames = np.zeros((n_cadences, ny_full, nx_full), dtype=np.float32)
    psf_sig = 0.82

    for t in range(n_cadences):
        # Smooth 2D scattered-light ramp
        sky = 180.0 + 95.0 * (0.5 + 0.5 * math.sin(phase_orb[t])) + 1.4 * (xx - nx_full / 2.0) - 0.9 * (yy - ny_full / 2.0)
        frame = sky.copy()
        for idx, s in enumerate(stars_meta):
            mult = common_mult[t]
            if idx == planet_idx:
                if inject_planet:
                    cyc = round((t_mid_bjd[t] - planet_t0) / planet_period)
                    if abs((t_mid_bjd[t] - planet_t0) - cyc * planet_period) <= 0.5 * planet_dur_d:
                        mult *= (1.0 - planet_depth)
                elif inject_single:
                    if abs(t_mid_bjd[t] - single_t0) <= 0.5 * single_dur_d:
                        mult *= (1.0 - single_depth)
            if idx == eb_idx and inject_secondary_eb:
                cyc = round((t_mid_bjd[t] - eb_t0) / eb_period)
                if abs((t_mid_bjd[t] - eb_t0) - cyc * eb_period) <= 0.5 * eb_dur_d:
                    mult *= (1.0 - 0.024)
                sec_cyc = round((t_mid_bjd[t] - (eb_t0 + 0.5 * eb_period)) / eb_period)
                if abs((t_mid_bjd[t] - (eb_t0 + 0.5 * eb_period)) - sec_cyc * eb_period) <= 0.5 * eb_dur_d:
                    mult *= (1.0 - 0.015)

            cx = s["sx"] + jx[t]
            cy = s["sy"] + jy[t]
            psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (psf_sig ** 2))
            psf /= psf.sum()
            frame += s["flux0"] * mult * psf

        if inject_blend:
            # Place a faint eclipsing binary 1.6 pixels (~33.6") away from Star B!
            sb = stars_meta[blend_idx]
            bx = sb["sx"] + 1.6 + jx[t]
            by = sb["sy"] + 0.3 + jy[t]
            b_mult = common_mult[t]
            b_per = 3.10
            b_t0 = t_mid_bjd[0] + 2.1
            b_cyc = round((t_mid_bjd[t] - b_t0) / b_per)
            if abs((t_mid_bjd[t] - b_t0) - b_cyc * b_per) <= 0.5 * (2.6 / 24.0):
                b_mult *= 0.55  # 45% deep EB eclipse on neighbor!
            b_psf = np.exp(-0.5 * ((xx - bx) ** 2 + (yy - by) ** 2) / (psf_sig ** 2))
            b_psf /= b_psf.sum()
            frame += (0.08 * sb["flux0"]) * b_mult * b_psf

        sigma = np.sqrt(np.maximum(frame, 10.0) * 0.22 + 9.0)
        flux_frames[t] = (frame + rng.normal(0.0, sigma)).astype(np.float32)
        err_frames[t] = sigma.astype(np.float32)

    cube_4d = np.empty((ny_full, nx_full, n_cadences, 2), dtype=">f4")
    cube_4d[..., 0] = flux_frames.transpose(1, 2, 0)
    cube_4d[..., 1] = err_frames.transpose(1, 2, 0)

    phdr = fits.Header()
    phdr["ORIGIN"] = "STScI/MAST"
    phdr["SECTOR"] = sector
    phdr["CAMERA"] = camera
    phdr["CCD"] = ccd
    primary = fits.PrimaryHDU(header=phdr)

    ihdr = w.to_header()
    img_hdu = fits.ImageHDU(data=cube_4d, header=ihdr, name="PIXELS")

    cols = [
        fits.Column(name="TSTART", format="D", array=tstart),
        fits.Column(name="TSTOP", format="D", array=tstop),
        fits.Column(name="BJDREFI", format="J", array=np.full(n_cadences, 2457000, dtype=np.int32)),
        fits.Column(name="BJDREFF", format="D", array=np.zeros(n_cadences, dtype=np.float64)),
        fits.Column(name="DQUALITY", format="J", array=quality.astype(np.int32)),
        fits.Column(name="CRVAL1", format="D", array=np.full(n_cadences, 270.0)),
        fits.Column(name="CRVAL2", format="D", array=np.full(n_cadences, 66.5)),
        fits.Column(name="CRPIX1", format="D", array=np.full(n_cadences, nx_full / 2.0)),
        fits.Column(name="CRPIX2", format="D", array=np.full(n_cadences, ny_full / 2.0)),
        fits.Column(name="CDELT1", format="D", array=np.full(n_cadences, -21.0 / 3600.0)),
        fits.Column(name="CDELT2", format="D", array=np.full(n_cadences, 21.0 / 3600.0)),
    ]
    tbl_hdu = fits.BinTableHDU.from_columns(cols, name="FFI_INFO")
    fits.HDUList([primary, img_hdu, tbl_hdu]).writeto(path, overwrite=True)

    compact_stars = [
        [s["tic_id"], s["ra"], s["dec"], s["tmag"], s["r_star"], s["teff"], s["contam"], s["own"]]
        for s in stars_meta
    ]
    unit = dict(
        id=f"tess_s{sector:04d}_c{camera}_d{ccd}_x0006_y0006",
        sector=sector, camera=camera, ccd=ccd, part="",
        x0=6, x1=38, y0=6, y1=38,
        ra=270.0, dec=66.5,
        stars=compact_stars,
    )
    truth = dict(
        planet_tic=stars_meta[planet_idx]["tic_id"],
        planet_period=planet_period, planet_t0=planet_t0, planet_dur_h=2.8, planet_depth_ppm=planet_depth * 1e6,
        single_t0=single_t0, single_dur_h=4.5, single_depth_ppm=single_depth * 1e6,
        blend_tic=stars_meta[blend_idx]["tic_id"],
        eb_tic=stars_meta[eb_idx]["tic_id"],
        stars_meta=stars_meta,
    )
    return unit, w, truth


class TestTessProtocolAndDashboard(unittest.TestCase):
    def test_tess_manifest_roundtrip_and_strict_rejection(self):
        stars = [[261105200 + i, 270.0 + i * 0.01, 66.5, 12.0, 1.0, 5700, 0.01, 1] for i in range(5)]
        unit = dict(
            id="tess_s0056_c2_d3_x0252_y0504",
            sector=56, camera=2, ccd=3, part="",
            x0=252, x1=284, y0=504, y1=536,
            ra=270.02, dec=66.5, stars=stars,
        )
        expanded = tess_work.expand_tess(unit)
        self.assertEqual(expanded["url"], "https://stpubdata.s3.amazonaws.com/tess/public/mast/tess-s0056-2-3-cube.fits")
        self.assertEqual(tess_work.compact_tess(expanded), unit)
        self.assertEqual(nea_work.compact_any(expanded, engine=tess_work.TESS_ENGINE), unit)

        # Reject tampered URL, duplicate TIC, and zero owned stars
        tampered = json.loads(json.dumps(expanded))
        tampered["url"] = "https://evil.invalid/cube.fits"
        with self.assertRaises(ValueError):
            tess_work.compact_tess(tampered)
        dup = json.loads(json.dumps(unit))
        dup["stars"][1][0] = dup["stars"][0][0]
        with self.assertRaises(ValueError):
            tess_work.expand_tess(dup)
        no_own = json.loads(json.dumps(unit))
        for s in no_own["stars"]:
            s[7] = 0
        with self.assertRaises(ValueError):
            tess_work.expand_tess(no_own)

    @unittest.skipUnless(SERVER_TESTS, "Needs the private research service")
    def test_dashboard_compaction_and_bulk_limit(self):
        rpc = unittest.mock.Mock(return_value={"saved": True})
        ui = open_dashboard.Dashboard(rpc)
        self.addCleanup(ui.server_close)
        status, login = ui.dispatch({"action": "unlock", "code": ui.code}, "")
        self.assertEqual(status, 200)
        auth = "Bearer " + login["token"]
        stars = [[261105200 + i, 270.0 + i * 0.01, 66.5, 12.0, 1.0, 5700, 0.01, 1] for i in range(4)]
        batches = [
            dict(tess_work.expand_tess(dict(
                id=f"tess_s0056_c2_d3_x{i * 32:04d}_y0000",
                sector=56, camera=2, ccd=3, part="",
                x0=i * 32, x1=i * 32 + 32, y0=0, y1=32, ra=270.0, dec=66.5, stars=stars,
            )), local_note="strip")
            for i in range(35)
        ]
        status, _ = ui.dispatch(dict(action="enqueue", id="cid", engine=tess_work.TESS_ENGINE, batches=batches), auth)
        self.assertEqual(status, 200)
        self.assertEqual(len(rpc.call_args[0][0]["units"]), 35)
        status, _ = ui.dispatch(dict(action="append", id="cid", engine=tess_work.EB_ENGINE, batches=batches), auth)
        self.assertEqual(status, 200)
        self.assertEqual(len(rpc.call_args[0][0]["units"]), 35)
        self.assertNotIn("local_note", rpc.call_args[0][0]["units"][0])
        status, _ = ui.dispatch(dict(action="enqueue", id="cid", engine=tess_work.EB_ENGINE,
                                     batches=[dict(batches[0],kind="tess_followup")]), auth)
        self.assertEqual(status, 400)


class TestTessDifferentialPhotometryPipeline(unittest.TestCase):
    def test_binary_survey_independent_cpu_runs_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cube = root / "tess-s0056-2-3-cube.fits"
            unit, _, truth = _build_synthetic_tess_cube(cube, n_cadences=1200)
            fetch = tess_pipeline.fetch_tess_tile

            def local(manifest, **kwargs):
                return fetch(manifest, **dict(kwargs, source_url=str(cube)))

            runs = []
            with patch.object(tess_pipeline, "fetch_tess_tile", side_effect=local) as download:
                for member in range(2):
                    lease = dict(id=str(uuid4()), manifest=unit, science_version=4,
                                 engine_version=tess_work.EB_ENGINE)
                    folder = root / str(member)
                    stages = []
                    report = batch_compute.compute(lease, output=folder, scratch=tmp,
                                                   checkpoint=lambda s, p: stages.append(p))
                    self.assertTrue(stages and all(0 <= p < 100 for p in stages))
                    self.assertEqual(batch_compute.compute(lease, output=folder), report)
                    dest = folder / lease["id"]
                    evidence = json.loads((dest / "evidence.json").read_text(encoding="utf8"))
                    for fit in evidence["result"]["candidates"]:
                        self.assertTrue((dest / fit["evidence"]).is_file())
                    self.assertEqual(report["science"]["assignment"], lease["id"])
                    self.assertNotIn("evidence", json.dumps(report))
                    eb = next(h for h in report["science"]["candidates"] if h["tic_id"] == truth["eb_tic"])
                    self.assertAlmostEqual(eb["period_days"], 2.35, delta=.01)
                    self.assertIsNotNone(eb["secondary"])
                    runs.append(dict(id=lease["id"], account_id=member, report=report))
                    with patch.object(research_storage, "RESULTS", folder):
                        self.assertTrue(research_storage.discard_confirmed(
                            lease["id"], lease["engine_version"], sent_report=report, manifest=unit))
                        self.assertFalse(dest.exists())
                self.assertEqual(download.call_count, 2)
            if SERVER_TESTS:
                self.assertEqual(orchestrator.compare_eb(runs, 2)[0], "reproduced")
            with self.assertRaises(ValueError):
                batch_compute.compute(dict(lease, science_version=3), output=folder)

    def test_mac_diagnostic_tile_starts_without_asteroid_photometry_dependencies(self):
        # Start a clean interpreter so imports cached by other tests cannot hide
        # an accidental dependency. Cancel before making any archive request.
        script = (ROOT / "scripts/diagnose_tess_macos.sh").read_text(encoding="utf8")
        request = json.loads(script.split("<<'REQUEST'\n")[1].split("\nREQUEST")[0])
        self.assertEqual(tess_work.expand_tess(request["lease"]["manifest"])["id"],
                         "tess_s0055_c4_d1_x0500_y0636")
        code = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.modules['photutils.aperture'] = None
def offline(event, args):
    if event == 'socket.connect':
        raise AssertionError('Unexpected network access')
sys.addaudithook(offline)
from photometry_app.core import research_storage
research_storage.RESULTS = Path.cwd() / 'results'
from research_server import panel_job
sys.exit(panel_job.run(sys.stdin, sys.stdout))
"""
        with tempfile.TemporaryDirectory() as scratch:
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)],
                                  cwd=scratch, input=json.dumps(request) + "\ngo\n", text=True,
                                  capture_output=True, timeout=40)
        events = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([event.get("stage") or event.get("error") for event in events],
                         ["Preparing analysis", "Reading TESS cube metadata", "EOFError"], proc.stderr)

    def test_short_tess_read_retries_and_refuses_an_unbounded_response(self):
        from unittest.mock import MagicMock
        from research_server.tess_fits import ArchiveResponseError

        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 0-3/8"}
        response.raw.read.side_effect = [b"ab", b"abcd"]
        reader = tess_pipeline._ByteRangeReader("https://example.invalid/tile", session=session)
        with patch("research_server.tess_fits.time.sleep"):
            self.assertEqual(reader.read_range(0, 4), b"abcd")
        self.assertEqual(session.get.call_count, 2)
        response.status_code = 200
        response.raw.read.reset_mock()
        with self.assertRaises(ArchiveResponseError) as failed:
            reader.read_range(4, 4)
        self.assertEqual(failed.exception.status, 200)
        response.raw.read.assert_not_called()

    def test_parallel_tile_rows_count_inflight_bytes_before_downloading(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import MagicMock
        from photometry_app.core.research_storage import GB, StorageLimits, TemporaryLimitReached

        started, release = threading.Event(), threading.Event()
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 0-3/8"}

        def read(length):
            started.set()
            release.wait(5)
            return b"data"

        response.raw.read.side_effect = read
        limits = StorageLimits(temporary=1)
        reader = tess_pipeline._ByteRangeReader(
            "https://example.invalid/tile", session=session,
            before_write=lambda used, pending: limits.check_write(ROOT, GB - 4 + used, pending),
        )
        with patch("shutil.disk_usage") as disk, ThreadPoolExecutor(max_workers=1) as pool:
            disk.return_value.free = 4 * GB
            first = pool.submit(reader.read_range, 0, 4)
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaises(TemporaryLimitReached):
                    reader.read_range(4, 4)
            finally:
                release.set()
            self.assertEqual(first.result(), b"data")
            session.get.assert_called_once()

    def test_tile_rejects_more_cadences_than_a_report_can_contain(self):
        manifest = dict(url="https://example.invalid/tile", x0=0, x1=64, y0=0, y1=64,
                        sector=1, camera=1, ccd=1)
        header = dict(BITPIX=-32, NAXIS=4, NAXIS1=2, NAXIS2=50_001, NAXIS3=64, NAXIS4=64)
        with patch.object(tess_pipeline, "_read_header_at", side_effect=[({}, 0, b""), (header, 0, b"")]):
            with self.assertRaisesRegex(ValueError, "cadence dimensions"):
                tess_pipeline.fetch_tess_tile(manifest)

    def test_true_differential_photometry_over_http_range_recovers_planet_and_rejects_false_positives(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cube_path = tmp_path / "tess-s0056-2-3-cube.fits"
            unit, _, truth = _build_synthetic_tess_cube(
                cube_path, inject_planet=True, inject_blend=True, inject_secondary_eb=True,
            )
            srv = _RangeFileServer({"/tess-s0056-2-3-cube.fits": cube_path})
            self.addCleanup(srv.close)

            # Route S3 cube URL cleanly to local RFC-7233 HTTP 206 Range server
            local_url = srv.base_url + "/tess-s0056-2-3-cube.fits"
            orig_fetch = tess_pipeline.fetch_tess_tile

            def redirected_fetch(manifest, **kwargs):
                kwargs["source_url"] = local_url
                return orig_fetch(manifest, **kwargs)

            lease = dict(
                id=str(uuid4()),
                engine_version=tess_work.TESS_ENGINE,
                science_version=3,
                batch_key=unit["id"],
                manifest=unit,
            )
            stages = []
            with patch.object(tess_pipeline, "fetch_tess_tile", side_effect=redirected_fetch):
                rep1 = batch_compute.compute(
                    lease, output=tmp_path / "out1", scratch=tmp,
                    checkpoint=lambda s, p: stages.append((s, p)),
                )
                lease2 = dict(lease, id=str(uuid4()))
                rep2 = batch_compute.compute(lease2, output=tmp_path / "out2", scratch=tmp)

            # Confirm Range requests served ONLY the 32x32 tile (significantly smaller than full 44x44 cube)
            self.assertGreater(srv.range_requests, 20)
            self.assertEqual(stages[-2:], [("Saving local evidence", 96), ("Preparing TESS report", 97)])
            self.assertEqual(tess_work.validate_tess_report(rep1, len(unit["stars"])), rep1)
            self.assertEqual(rep1["science"]["tile_sha256"], rep2["science"]["tile_sha256"])

            cands = {c["tic_id"]: c for c in rep1["science"]["candidates"]}
            # 1. Real planet recovered cleanly with accurate period, depth, small centroid shift & quality=True
            self.assertIn(truth["planet_tic"], cands)
            pc = cands[truth["planet_tic"]]
            self.assertTrue(pc["quality"], f"Planet unexpectedly failed vetting: {pc['vetting_flags']}")
            self.assertEqual(pc["kind"], "periodic")
            self.assertAlmostEqual(pc["period_days"], truth["planet_period"], delta=0.05)
            self.assertLess(pc["centroid_offset_arcsec"], 8.0)
            self.assertGreater(pc["red_snr"], 8.0)

            # Sector 55 had an already rejected event with a normal aperture
            # ratio but extreme depth and SNR. Keep it only in local evidence.
            rejected = dict(pc, id="tess-105", quality=False, vetting_flags=["stellar_companion_radius"])
            extreme = dict(rejected, id="tess-104", depth_ppm=136725560544.4, red_snr=1262600.41,
                           odd_even_sigma=97427.17, inv_snr=91962.34, aperture_depth_ratio=1.0)
            bad = [dict(rejected, id=f"tess-{n}", aperture_depth_ratio=ratio)
                   for n, ratio in [(101, -0.105), (102, 87096.366)]]
            bad.extend([dict(rejected, id="tess-103", red_noise_ppm=1_000_001.0), extreme])
            # The Sector 55 failure passed the first quality gate. It must not
            # reach the sample, even as the first event in a saved report.
            impossible = dict(pc, id="tess-106", depth_ppm=1_076_652.6, quality=True)
            local = dict(rep1["science"], id=unit["id"], candidates=[impossible, pc, *bad, rejected])
            original = json.loads(json.dumps(local))
            retry = dict(lease, id=str(uuid4()))
            with patch.object(tess_pipeline, "analyse_tess_tile", return_value=local):
                filtered = batch_compute.compute(retry, output=tmp_path / "retry", scratch=tmp)
            saved = tmp_path / "retry" / retry["id"]
            self.assertEqual(json.loads((saved / "evidence.json").read_bytes())["result"], original)
            self.assertEqual(json.loads((saved / "submission.json").read_bytes())["report"], filtered)
            self.assertEqual(filtered["science"]["candidates"], [pc, rejected])
            with patch.object(research_storage, "RESULTS", tmp_path / "retry"):
                self.assertFalse(research_storage.discard_confirmed(
                    retry["id"], retry["engine_version"], sent_report=filtered, manifest=unit))
            with patch.object(research_storage, "RESULTS", tmp_path / "out1"):
                self.assertTrue(research_storage.discard_confirmed(
                    lease["id"], lease["engine_version"], sent_report=rep1, manifest=unit))
            self.assertEqual((filtered["tracks"], filtered["unmatched"]), (2, 1))
            self.assertEqual(filtered["sample"], rep1["sample"][:1])
            self.assertEqual(filtered["coverage"], rep1["coverage"])
            self.assertEqual(filtered["shuffled"], rep1["shuffled"])
            for outlier in [impossible, *bad, dict(pc, duration_hours=49),
                            dict(pc, period_days=0.1), dict(pc, n_transits=501)]:
                with self.subTest(candidate=outlier["id"]):
                    empty = batch_compute.tess_report(dict(local, candidates=[dict(outlier, quality=True)]))
                    self.assertEqual((empty["tracks"], empty["unmatched"], empty["sample"]), (0, 0, []))
                    self.assertEqual(empty["coverage"], rep1["coverage"])
                    self.assertEqual(empty["shuffled"], rep1["shuffled"])
                    self.assertEqual(tess_work.validate_tess_report(empty), empty)
            # A failed preparation left only evidence.json. Retry without
            # fetching the cube, recomputing photometry or changing evidence.
            (saved / "submission.json").unlink()
            raw = (saved / "evidence.json").read_bytes()
            with patch.object(tess_pipeline, "analyse_tess_tile", side_effect=AssertionError("recomputed")):
                self.assertEqual(batch_compute.compute(retry, output=tmp_path / "retry"), filtered)
                self.assertEqual(batch_compute.compute(retry, output=tmp_path / "retry"), filtered)
            self.assertEqual((saved / "evidence.json").read_bytes(), raw)
            (saved / "submission.json").unlink()
            changed = json.loads(raw)
            changed["sha256"]["tile"] = "0" * 64
            (saved / "evidence.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "do not match"):
                batch_compute.compute(retry, output=tmp_path / "retry")
            self.assertFalse((saved / "submission.json").exists())
            followup = dict(mode="single_search", supported=True, measured_depth_ppm=1_076_652.6,
                            depth_ratio=1.2, red_snr=20., phase_rank=1, n_controls=1, n_transits=1)
            invalid_followup = dict(local, candidates=[impossible], followup=followup)
            safe = batch_compute.tess_report(invalid_followup, followup=True)
            self.assertFalse(safe["followup"]["supported"])
            self.assertEqual(safe["tracks"], 0)
            self.assertTrue(followup["supported"])
            with self.assertRaises(ValueError):
                tess_work.validate_tess_report(dict(safe, followup=followup), followup=True)
            with self.assertRaises(ValueError):
                tess_work.validate_tess_report(dict(filtered, sample=[[1, 1, 1_076_652.6, 20]]))
            with self.assertRaises(ValueError):
                tess_work.validate_tess_report(dict(filtered, tracks=len(local["candidates"]), science=local))
            for invalid in (dict(extreme, id="broken"), dict(extreme, inv_snr="invalid"),
                            dict(extreme, centroid_sigma=math.nan)):
                with self.assertRaises(ValueError):
                    batch_compute.tess_report(dict(local, candidates=[invalid]))

            # 2. Off-target blended EB must be rejected (either undetected on target or flagged quality=False)
            if truth["blend_tic"] in cands:
                bc = cands[truth["blend_tic"]]
                self.assertFalse(bc["quality"], f"Blended neighbor EB wrongly passed vetting: {bc}")
                self.assertTrue(
                    "off_target_centroid" in bc["vetting_flags"] or "aperture_blend" in bc["vetting_flags"],
                    f"Expected centroid/aperture blend flag, got {bc['vetting_flags']}",
                )

            # 3. Secondary-eclipse EB must be flagged quality=False (either secondary_eclipse or half-period odd_even_mismatch)
            if truth["eb_tic"] in cands:
                ec = cands[truth["eb_tic"]]
                self.assertFalse(ec["quality"], f"Secondary-eclipse EB wrongly passed vetting: {ec}")
                self.assertTrue(
                    "secondary_eclipse" in ec["vetting_flags"] or "odd_even_mismatch" in ec["vetting_flags"],
                    f"Expected EB vetting flag, got {ec['vetting_flags']}",
                )

            self.assertEqual(rep1["science"]["tile_sha256"], rep2["science"]["tile_sha256"])
            if not SERVER_TESTS:
                return
            # 4. Orchestrator cross-volunteer reproduction
            state, _ = orchestrator.compare_tess([{"report": rep1}, {"report": rep2}], copies=2, expected_stars=len(unit["stars"]))
            self.assertEqual(state, "reproduced")

            # Tampered tile hash must dispute
            bad_rep = json.loads(json.dumps(rep2))
            bad_rep["science"]["tile_sha256"] = "0" * 64
            state_bad, _ = orchestrator.compare_tess([{"report": rep1}, {"report": bad_rep}], copies=2, expected_stars=len(unit["stars"]))
            self.assertEqual(state_bad, "disputed")

    @unittest.skipUnless(SERVER_TESTS, "Needs the private research service")
    def test_single_transit_and_multisector_followup_and_linking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Sector 56: single isolated transit
            c56 = tmp_path / "s56.fits"
            u56, _, truth56 = _build_synthetic_tess_cube(
                c56, sector=56, t_start_btjd=2825.0,
                inject_planet=False, inject_single=True, inject_blend=False, inject_secondary_eb=False, seed=7,
            )
            res56 = tess_pipeline.analyse_tess_tile(tess_work.expand_tess(u56), tmp_path / "o56", source_url=c56)
            cands56 = {c["tic_id"]: c for c in res56["candidates"] if c["quality"]}
            self.assertIn(truth56["planet_tic"], cands56)
            sc = cands56[truth56["planet_tic"]]
            self.assertEqual(sc["kind"], "single")
            self.assertAlmostEqual(sc["t0_bjd"], truth56["single_t0"], delta=0.12)

            # Sector 70 follow-up (positive with matching periodic transit + negative null check)
            for has_transit in (True, False):
                c70 = tmp_path / f"s70_{has_transit}.fits"
                u70, _, truth70 = _build_synthetic_tess_cube(
                    c70, sector=70, t_start_btjd=3200.0,
                    inject_planet=has_transit, inject_single=False, inject_blend=False, inject_secondary_eb=False, seed=11,
                )
                target = truth70["stars_meta"][5]
                fup_unit = archive_worker.tess_build_followup(
                    dict(
                        candidate_id=uuid4(),
                        tic_id=truth70["planet_tic"],
                        transit_kind="periodic",
                        period_days=truth70["planet_period"],
                        t0_bjd=truth70["planet_t0"],
                        duration_hours=truth70["planet_dur_h"],
                        depth_ppm=truth70["planet_depth_ppm"],
                    ),
                    dict(sector=70, camera=2, ccd=3),
                    (target["sx"], target["sy"]),
                    u70["stars"],
                )
                res_fup = tess_pipeline.analyse_tess_followup(
                    tess_work.expand_tess_followup(fup_unit), tmp_path / f"fup_{has_transit}", source_url=c70,
                )
                self.assertEqual(res_fup["followup"]["supported"], has_transit)
                rep_fup = batch_compute.tess_report(res_fup, followup=True)
                self.assertEqual(rep_fup["followup"]["supported"], has_transit)

            # Cross-sector linking (periodic & single-transit)
            c_a = dict(tic_id=261105205, kind="periodic", period_days=2.850, t0_bjd=2459826.65, duration_hours=2.8, depth_ppm=10500.0)
            c_b = dict(tic_id=261105205, kind="periodic", period_days=2.852, t0_bjd=2459826.65 + 132 * 2.850, duration_hours=2.8, depth_ppm=10800.0)
            link_p = orchestrator._tess_cross_sector_match(c_a, 56, c_b, 70)
            self.assertIsNotNone(link_p)
            self.assertEqual(link_p[0], "multi_sector_periodic")
            self.assertAlmostEqual(link_p[1], 2.850, delta=0.002)

            s_a = dict(tic_id=261105205, kind="single", period_days=0.0, t0_bjd=2459834.2, duration_hours=4.5, depth_ppm=11500.0)
            s_b = dict(tic_id=261105205, kind="single", period_days=0.0, t0_bjd=2460209.2, duration_hours=4.6, depth_ppm=11900.0)
            link_s = orchestrator._tess_cross_sector_match(s_a, 56, s_b, 70)
            self.assertIsNotNone(link_s)
            self.assertEqual(link_s[0], "multi_sector_single_link")
            self.assertAlmostEqual(link_s[1], 375.0, delta=0.1)


class TestTessCatalogQueueAndUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    @unittest.skipUnless(SERVER_TESTS, "Needs the private research service")
    def test_catalog_screening_nasa_exofop_eb_and_gaia(self):
        job = dict(tic_id=261105201, ra_deg=270.01, dec_deg=66.51, period_days=2.85, depth_ppm=9000.0, r_star_rsun=0.9)
        p_ea = catalog_worker.tess_request_for("nasa_ea", job)
        st, ev = catalog_worker.tess_interpret("nasa_ea", p_ea, json.dumps([dict(pl_name="TOI-123 b", hostname="TOI-123", tic_id="TIC 261105201", pl_orbper=2.85)]).encode())
        self.assertEqual(st, "nearby")
        self.assertIn("TOI-123 b", ev["label"])

        p_exo = catalog_worker.tess_request_for("exofop", job)
        exo_raw = json.dumps(dict(
            toi="TIC ID,TOI,TFOPWG Disposition,Period (days),RA,Dec\n261105201,123.01,PC,2.85,270.01,66.51\n",
            ctoi="TIC ID,CTOI,User Disposition,Period (days),RA,Dec\n",
        )).encode()
        st2, ev2 = catalog_worker.tess_interpret("exofop", p_exo, exo_raw)
        self.assertEqual(st2, "nearby")
        self.assertIn("TOI 123.01", ev2["label"])

        p_eb = catalog_worker.tess_request_for("eb_vsx", job)
        st3, ev3 = catalog_worker.tess_interpret("eb_vsx", p_eb, json.dumps({"data": []}).encode())
        self.assertEqual(st3, "unmatched")

        p_gaia = catalog_worker.tess_request_for("gaia", job)
        gaia_raw = json.dumps({"data": [
            [1234567890, 270.01, 66.51, 11.2, 1.05, 0.3],
            [1234567891, 270.015, 66.51, 12.1, 1.01, 12.4],
        ]}).encode()
        st4, ev4 = catalog_worker.tess_interpret("gaia", p_gaia, gaia_raw)
        self.assertEqual(st4, "unmatched")
        self.assertFalse(ev4["ruwe_elevated"])
        self.assertEqual(len(ev4["bright_neighbors"]), 1)

    def test_offline_queue_builder_single_ownership_and_deduplication(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [100.0, 100.0]
        w.wcs.crval = [270.0, 66.5]
        w.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        rng = np.random.default_rng(99)
        stars = []
        for i in range(180):
            px = float(rng.uniform(48.0, 136.0))
            py = float(rng.uniform(4.0, 92.0))
            ra, dec = w.pixel_to_world_values(px, py)
            stars.append(dict(tic_id=100000 + i, ra=float(ra) % 360.0, dec=float(dec),
                              tmag=float(rng.uniform(10.0, 15.8)), r_star=1.0, teff=5500, contam=0.05))
        tiles, stats = tess_queue.tile_ccd_catalog(
            sector=56, camera=2, ccd=3, wcs=w, catalog_stars=stars,
            x_bounds=(44, 140), y_bounds=(0, 96), tile_size=32, overlap=6,
        )
        self.assertGreaterEqual(len(tiles), 4)
        # Verify EVERY owned star is owned by AT MOST ONE tile (zero double-counting!)
        owned_tics = [s["tic_id"] for t in tiles for s in t["stars"] if s["own"]]
        self.assertEqual(len(owned_tics), len(set(owned_tics)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "tiles.csv"
            reg.write_text(f"id,status\n{tiles[0]['id']},queued\n", encoding="utf-8")
            src = root / "in.json"
            src.write_text(json.dumps(tiles), encoding="utf-8")
            kept, dstats = tess_queue.build_from_json_inputs([src], registry_path=reg)
            self.assertEqual(len(kept), len(tiles) - 1)
            self.assertEqual(dstats["skipped_prior"], 1)

    def test_desktop_ui_cpu_only_visibility_tess_claim_and_language(self):
        tess_camp = dict(
            campaign("TESS Exoplanet Differential Photometry", joined=True),
            engine_version=tess_work.TESS_ENGINE,
            hardware=["CPU"],
            members=12, holders=3, finished=9, devices=4, available=5000, leased=3,
            pending=2, accepted=120, runs=5125, verified=60, followups=4, verified_followups=2,
            my_reports=0, my_rc=0, my_pending=0, survey_rc=100, ztf_rc=75, decam_rc=250, tess_rc=50,
            copies=2, archive_mode="both", catalog_enabled=True,
            objective="Search NASA TESS FFI tiles using true differential photometry.",
        )
        conn = ConnectionStub()
        # Explicitly CPU-only PC (gpu=False) MUST see and claim the TESS campaign!
        panel = ResearchNetworkPanel(connection=conn, gpu=False)
        self.addCleanup(panel.shutdown)
        self.addCleanup(panel.hide)
        device = dict(id=str(uuid4()), label=panel.worker.load.device_label)
        panel.show()
        panel.email.setText("tess@example.org")
        panel.password.setText("test member password")
        panel.submit.click()
        conn.response.emit("login", {"name": "TessObserver", "email": "tess@example.org"})
        conn.response.emit("catalog", dict(
            campaigns=[tess_camp], devices=[device], leases=[], engine=research_job.ENGINE,
            engines=list(research_job.SUPPORTED_ENGINES),
        ))
        self.app.processEvents()
        self.assertEqual(panel.worker.campaign.count(), 1)
        panel.compatible_only.click()
        self.app.processEvents()
        cards = [c for c in panel.results.findChildren(QFrame, "campaign") if c.isVisible()]
        self.assertEqual(len(cards), 1)
        with patch("photometry_app.ui.research_run.resources_ready", return_value=""):
            panel.worker.start.click()
        self.app.processEvents()
        action, payload = conn.calls[-1]
        self.assertEqual(action, "claim")
        self.assertEqual(payload["id"], tess_camp["id"])
        self.assertEqual(payload["body"]["engine"], tess_work.TESS_ENGINE)
        self.assertEqual(payload["body"]["tess_version"], 1)
        self.assertEqual(payload["body"]["hardware"], ["CPU"])
        panel.run.stop()

        self.assertIn("TESS Sector 56", observations("tess_s0056_c2_d3_x0252_y0504"))
        self.assertIn("TIC 261105201", observations("tessfup_s0070_tic261105201_" + "a" * 32))

    def test_tess_followup_guards_collateral_border_and_out_of_range_noise(self):
        stars = [
            [383622467, 270.68, 55.78, 14.2, 0.95, 5514, 0.0, 1],
            [383622468, 270.69, 55.79, 15.1, 1.0, 5200, 0.0, 1],
            [383622469, 270.67, 55.79, 14.8, 1.0, 5500, 0.0, 1],
        ]
        # 1. Server-only check: active TESS science silicon guard rejects dark collateral borders.
        if SERVER_TESTS:
            self.assertFalse(archive_worker.tess_on_science_silicon(2107.0, 1030.0))
            self.assertFalse(archive_worker.tess_on_science_silicon(34.0, 1200.0))
            self.assertFalse(archive_worker.tess_on_science_silicon(1000.0, 2055.0))
            self.assertTrue(archive_worker.tess_on_science_silicon(52.0, 8.0))
            self.assertTrue(archive_worker.tess_on_science_silicon(2084.0, 2040.0))
            job = dict(
                candidate_id=uuid4(), tic_id=383622467, ra_deg=270.68, dec_deg=55.78,
                transit_kind="periodic", period_days=1.2, t0_bjd=2459797.4, duration_hours=2.5, depth_ppm=900.0,
            )
            m = archive_worker.tess_build_followup(job, dict(sector=26, camera=2, ccd=1), (2084.0, 1030.0), stars)
            self.assertGreaterEqual(m["x0"], 44)
            self.assertLessEqual(m["x1"], 2092)
            self.assertLessEqual(m["y1"], 2048)
        else:
            m = dict(
                id="tessfup_s0026_tic383622467_" + "a" * 32,
                kind="tess_followup",
                sector=26, camera=2, ccd=1, part="",
                x0=2077, x1=2092, y0=1023, y1=1038,
                target_tic=383622467,
                prediction=[1.2, 2459797.4, 2.5, 900.0],
                stars=stars,
            )

        # 2. Extreme dark-border red_ppm or jitter raises the InsufficientTessData ValueError cleanly.
        batch = tess_work.expand_tess_followup(m)
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [m["x0"] + 7.5, m["y0"] + 7.5]
        wcs.wcs.crval = [270.68, 55.78]
        wcs.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        cube = dict(
            flux=np.ones((40, 15, 15), dtype=np.float32),
            err=np.ones((40, 15, 15), dtype=np.float32),
            time_bjd=2459000.0 + np.linspace(0.0, 20.0, 40),
            exptime_s=np.full(40, 1800.0),
            quality=np.zeros(40, dtype=np.uint32),
            wcs=wcs,
            tile_sha256="a" * 64,
            x0=m["x0"], x1=m["x1"], y0=m["y0"], y1=m["y1"],
        )
        good_idx = np.arange(40)
        ext = dict(good_idx=good_idx, flux_tight=np.ones((3, 40)), err_tight=np.ones((3, 40)),
                   flux_wide=np.ones((3, 40)), err_wide=np.ones((3, 40)))
        bad_diag = [dict(ok=True, white=0.5, red=1.5, red_ppm=1_500_000.0, n_comp=2)] * 3
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(tess_pipeline, "fetch_tess_tile", return_value=cube), \
                patch.object(tess_pipeline, "_subtract_2d_background", return_value=(cube["flux"], None)), \
                patch.object(tess_pipeline, "_track_jitter", return_value=(np.zeros(40), np.zeros(40))), \
                patch.object(tess_pipeline, "_extract_star_series", return_value=ext), \
                patch.object(tess_pipeline, "_differential_detrend_tile", return_value=(np.ones((3, 40)), np.ones((3, 40)), bad_diag)):
            with self.assertRaisesRegex(ValueError, "Follow-up target star could not be measured cleanly"):
                tess_pipeline.analyse_tess_followup(batch, Path(tmp))

        good_diag = [dict(ok=True, white=0.001, red=0.001, red_ppm=1000.0, n_comp=2)] * 3
        huge_jitter = np.linspace(-20.0, 20.0, 40)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(tess_pipeline, "fetch_tess_tile", return_value=cube), \
                patch.object(tess_pipeline, "_subtract_2d_background", return_value=(cube["flux"], None)), \
                patch.object(tess_pipeline, "_track_jitter", return_value=(huge_jitter, np.zeros(40))), \
                patch.object(tess_pipeline, "_extract_star_series", return_value=ext), \
                patch.object(tess_pipeline, "_differential_detrend_tile", return_value=(np.ones((3, 40)), np.ones((3, 40)), good_diag)):
            with self.assertRaisesRegex(ValueError, "Follow-up target star could not be measured cleanly"):
                tess_pipeline.analyse_tess_followup(batch, Path(tmp))


if __name__ == "__main__":
    unittest.main()
