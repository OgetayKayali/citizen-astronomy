"""Comprehensive tests for the CAst Multi-Observatory Solar Comet & Asteroid Survey."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

from astropy.io import fits
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "research_server") not in sys.path:
    sys.path.insert(0, str(ROOT / "research_server"))

try:
    import orchestrator
except ImportError:
    orchestrator = None
import solar_work
from photometry_app.core import research_images, solar_catalogs, solar_instruments, solar_survey
from photometry_app.core.research_gpu import probe_gpu
from photometry_app.ui import research_art, research_job, research_language


def _make_synthetic_soho_cube(
    tmp_path: Path,
    *,
    n_frames: int = 10,
    size: int = 512,
    dt_minutes: float = 12.0,
    inject_comet: bool = True,
    comet_flux: float = 85.0,
    comet_vx_px_h: float = 28.0,
    comet_vy_px_h: float = 22.0,
    comet_x0: float = 310.0,
    comet_y0: float = 95.0,
    seed: int = 20250503,
) -> tuple[dict, list[Path], list[str], dict]:
    """Generate a realistic synthetic SOHO LASCO C2 16-bit FITS cube with corona, drifting stars, and a moving comet."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2025, 5, 3, 16, 0, 0, tzinfo=UTC)
    cx = size / 2.0
    cy = size / 2.0
    cdelt = 24.0
    crota2 = 0.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    rr_px = np.hypot(xx - cx, yy - cy)
    ang = np.arctan2(yy - cy, xx - cx)
    # Smooth radial F+K corona + equatorial streamer + occulter shadow
    rsun_px = 960.0 / cdelt
    r_rsun = np.maximum(rr_px / rsun_px, 0.5)
    corona = 1200.0 / (r_rsun ** 2.2) * (1.0 + 0.18 * np.cos(2.0 * (ang - 0.3)))
    corona[r_rsun < 1.8] = 0.0

    # Place 15 bright background stars at fixed celestial RA/Dec around the Sun on 2025-05-03
    jd0 = 2440587.5 + t0.timestamp() / 86400.0
    sun0 = solar_catalogs.sun_apparent_geometry(jd0, l1_offset=True)
    # Compute pixel drift of stars directly from the WCS of frame 0 -> frame k
    star_xy0 = [
        (100.0, 100.0, 420.0), (160.0, 85.0, 350.0), (350.0, 85.0, 500.0),
        (415.0, 145.0, 380.0), (110.0, 390.0, 460.0), (395.0, 395.0, 410.0),
        (195.0, 425.0, 330.0), (320.0, 420.0, 370.0), (85.0, 260.0, 440.0),
        (425.0, 265.0, 400.0), (125.0, 340.0, 320.0), (380.0, 195.0, 360.0),
        (260.0, 82.0, 390.0), (265.0, 430.0, 450.0), (150.0, 405.0, 340.0),
    ]
    # Build frame-0 celestial WCS to anchor star RA/Dec
    hdr0 = fits.Header()
    hdr0["NAXIS1"] = size
    hdr0["NAXIS2"] = size
    hdr0["CRPIX1"] = cx + 1.0
    hdr0["CRPIX2"] = cy + 1.0
    hdr0["CDELT1"] = cdelt
    hdr0["CDELT2"] = cdelt
    hdr0["CROTA2"] = crota2
    hdr0["RSUN"] = sun0["rsun_arcsec"]
    wcs0, _ = solar_instruments._build_soho_celestial_wcs(hdr0, jd0, bin_factor=1)
    star_radec = []
    for sx, sy, sflux in star_xy0:
        sra, sdec = wcs0.pixel_to_world_values(sx, sy)
        star_radec.append((float(sra), float(sdec), float(sflux)))

    paths: list[Path] = []
    hashes: list[str] = []
    frames_meta = []
    sigma_psf = 1.05  # FWHM ~ 2.47 px (matches real SOHO C2)
    mid_idx = n_frames // 2
    t_mid_h = (mid_idx * dt_minutes) / 60.0
    truth_mid = None

    for i in range(n_frames):
        dt_i = t0 + timedelta(minutes=i * dt_minutes)
        jd_i = 2440587.5 + dt_i.timestamp() / 86400.0
        sun_i = solar_catalogs.sun_apparent_geometry(jd_i, l1_offset=True)
        hdr = fits.Header()
        hdr["NAXIS1"] = size
        hdr["NAXIS2"] = size
        hdr["TELESCOP"] = "SOHO"
        hdr["INSTRUME"] = "LASCO"
        hdr["DETECTOR"] = "C2"
        hdr["DATE-OBS"] = dt_i.strftime("%Y/%m/%d")
        hdr["TIME-OBS"] = dt_i.strftime("%H:%M:%S.%f")[:12]
        hdr["EXPTIME"] = 25.1
        hdr["CRPIX1"] = cx + 1.0
        hdr["CRPIX2"] = cy + 1.0
        hdr["CDELT1"] = cdelt
        hdr["CDELT2"] = cdelt
        hdr["CROTA2"] = crota2
        hdr["RSUN"] = sun_i["rsun_arcsec"]

        wcs_i, _ = solar_instruments._build_soho_celestial_wcs(hdr, jd_i, bin_factor=1)
        img = corona + rng.normal(0.0, 6.0, size=(size, size))
        # Render drifting background stars at their exact celestial coordinates
        for sra, sdec, sflux in star_radec:
            sx, sy = wcs_i.world_to_pixel_values(sra, sdec)
            sx, sy = float(sx), float(sy)
            if 2 <= sx < size - 2 and 2 <= sy < size - 2:
                x0i, x1i = max(0, int(sx) - 5), min(size, int(sx) + 6)
                y0i, y1i = max(0, int(sy) - 5), min(size, int(sy) + 6)
                gy, gx = np.mgrid[y0i:y1i, x0i:x1i]
                img[y0i:y1i, x0i:x1i] += sflux * np.exp(-0.5 * ((gx - sx) ** 2 + (gy - sy) ** 2) / (sigma_psf ** 2))

        t_h = (i * dt_minutes) / 60.0
        if inject_comet:
            cx_t = comet_x0 + comet_vx_px_h * t_h
            cy_t = comet_y0 + comet_vy_px_h * t_h
            x0i, x1i = max(0, int(cx_t) - 5), min(size, int(cx_t) + 6)
            y0i, y1i = max(0, int(cy_t) - 5), min(size, int(cy_t) + 6)
            gy, gx = np.mgrid[y0i:y1i, x0i:x1i]
            img[y0i:y1i, x0i:x1i] += comet_flux * np.exp(
                -0.5 * ((gx - cx_t) ** 2 + (gy - cy_t) ** 2) / (sigma_psf ** 2)
            )
            if i == mid_idx:
                ra_m, dec_m = wcs_i.pixel_to_world_values(cx_t, cy_t)
                # Compute TRUE celestial sky velocity using WCS at t_i + 0.1 h (accounts for Sun/camera motion!)
                wcs_next, _ = solar_instruments._build_soho_celestial_wcs(hdr, jd_i + 0.1 / 24.0, bin_factor=1)
                ra_p, dec_p = wcs_next.pixel_to_world_values(cx_t + comet_vx_px_h * 0.1, cy_t + comet_vy_px_h * 0.1)
                dra = ((float(ra_p) - float(ra_m) + 180.0) % 360.0 - 180.0) * math.cos(math.radians(float(dec_m))) * 3600.0 / 0.1
                ddec = (float(dec_p) - float(dec_m)) * 3600.0 / 0.1
                truth_mid = {
                    "epoch_jd_utc": jd_i,
                    "x_px": cx_t,
                    "y_px": cy_t,
                    "vx_px_h": comet_vx_px_h,
                    "vy_px_h": comet_vy_px_h,
                    "ra_deg": float(ra_m) % 360.0,
                    "dec_deg": float(dec_m),
                    "east_as_h": dra,
                    "north_as_h": ddec,
                }

        p = tmp_path / f"frame_{i}.fits"
        fits.PrimaryHDU(data=np.clip(img, 0.0, 60000.0).astype(np.float32), header=hdr).writeto(p, overwrite=True)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        paths.append(p)
        hashes.append(h)
        frames_meta.append({
            "key": f"250503/{22987900 + i}",
            "obsjd": jd_i,
            "exptime": 25.1,
            "url": solar_work.frame_url("soho_c2", f"250503/{22987900 + i}"),
        })

    batch = {
        "id": "sol_soho_c2_20250503_1600_w01",
        "instrument": "soho_c2",
        "observatory": "SOHO",
        "frames": frames_meta,
    }
    return batch, paths, hashes, truth_mid or {}


def test_offline_ephemeris_planets_and_catalogs():
    # DE440s epoch (2025-05-03) and Astropy offline fallback epoch (2005-06-15)
    for jd in (2460799.2, 2453536.5):
        sun = solar_catalogs.sun_apparent_geometry(jd, l1_offset=True)
        assert 0.0 <= sun["ra_deg"] < 360.0
        assert -25.0 <= sun["dec_deg"] <= 25.0
        assert 920.0 <= sun["rsun_arcsec"] <= 990.0
        assert 1.4e8 <= sun["dsun_km"] <= 1.56e8
        assert math.isfinite(sun["p_angle_deg"])

    # Custom spacecraft HAE vector (e.g. inner heliosphere probe at ~0.5 AU)
    planets = solar_catalogs.planet_positions_for_observer(2460799.2, hae_xyz_km=[7.5e7, 1.0e7, 0.0])
    assert len(planets) == 7
    assert {p["name"] for p in planets} == {"Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"}
    assert all(0.0 <= p["ra_deg"] < 360.0 and p["distance_au"] > 0.05 for p in planets)

    # Bundled offline Sungrazer + Chang catalog snapshot
    entries = solar_catalogs.load_known_sungrazer_catalog()
    assert len(entries) >= 3000
    hit = solar_catalogs.match_known_sungrazer(
        2460799.21, 40.9, 15.6, x_px=341.0, y_px=111.0, instrument="soho_c2",
    )
    assert hit is not None
    assert hit["status"] == "previously_reported"
    assert "REPORT_NU_20261221120526" in hit["name"]
    # Random unrelated date/location should not match
    miss = solar_catalogs.match_known_sungrazer(2461400.5, 275.0, -23.0, x_px=900.0, y_px=900.0, instrument="soho_c2")
    assert miss is None


def test_classify_solar_object_families():
    assert solar_catalogs.classify_solar_object(
        r_rsun=4.5, pa_deg=200.0, vr_rsun_h=-0.45, vt_rsun_h=0.05, speed_as_h=450.0, day_of_year=123.0,
    ) == "kreutz_like"
    assert solar_catalogs.classify_solar_object(
        r_rsun=5.0, pa_deg=15.0, vr_rsun_h=-0.35, vt_rsun_h=0.10, speed_as_h=380.0, day_of_year=123.0,
    ) == "non_kreutz_comet"
    assert solar_catalogs.classify_solar_object(
        r_rsun=25.0, pa_deg=90.0, vr_rsun_h=0.02, vt_rsun_h=0.06, speed_as_h=95.0, day_of_year=123.0,
    ) == "asteroid_like"
    assert solar_catalogs.classify_solar_object(
        r_rsun=4.0, pa_deg=90.0, vr_rsun_h=0.01, vt_rsun_h=0.02, speed_as_h=20.0, day_of_year=123.0,
    ) == "unclassified"


def test_synthetic_wcs_and_sidereal_drift(tmp_path):
    batch, paths, _, _ = _make_synthetic_soho_cube(tmp_path, n_frames=6, size=512, inject_comet=False)
    frames = [solar_instruments.read_solar_frame(p, "soho_c2") for p in paths]
    assert len(frames) == 6
    assert all(fr["wcs"] is not None and fr["valid"].any() for fr in frames)
    vx, vy = solar_instruments.sidereal_drift_velocity(frames, x=256.0, y=256.0)
    # Earth/L1 moves ~1 deg/day = ~150 arcsec/h -> ~6.1 px/h at 24"/px
    assert 4.0 <= math.hypot(vx, vy) * 3600.0 <= 9.0


def test_synthetic_blind_recovery_cpu_gpu_parity_and_followup(tmp_path):
    batch, paths, hashes, truth = _make_synthetic_soho_cube(tmp_path, n_frames=10, size=512, inject_comet=True)

    # 1. Blind CPU search must recover the injected comet cleanly and reject all 15 drifting stars
    res_cpu = solar_survey.analyse_solar_batch(
        batch, paths, hashes, backend="cpu", skybot_enabled=False, run_shuffled=True,
    )
    assert res_cpu["backend"] == "cpu"
    assert res_cpu["star_subtracted"] is True
    assert res_cpu["quality_shuffled"] == 0
    qual_cpu = [c for c in res_cpu["candidates"] if c["quality"]]
    assert len(qual_cpu) >= 1
    best = min(qual_cpu, key=lambda c: math.hypot(c["x_px"] - truth["x_px"], c["y_px"] - truth["y_px"]))
    assert math.hypot(best["x_px"] - truth["x_px"], best["y_px"] - truth["y_px"]) < 2.5
    assert math.hypot(best["vx_px_h"] - truth["vx_px_h"], best["vy_px_h"] - truth["vy_px_h"]) < 3.0
    assert best["full_score"] >= 6.5
    assert best["held_score"] >= 3.0
    assert best["controls_as_strong"] == 0

    aid_cpu = str(uuid4())
    rep_cpu = solar_work.build_solar_report(res_cpu, aid_cpu, followup=False)
    assert "tracks" not in rep_cpu["science"]
    assert rep_cpu["science"]["version"] == 6

    # 2. If CUDA GPU is available, verify exact GPU <-> CPU parity via orchestrator.compare_solar
    if probe_gpu(self_test=False).available:
        res_gpu = solar_survey.analyse_solar_batch(
            batch, paths, hashes, backend="cuda", skybot_enabled=False, run_shuffled=True,
        )
        assert res_gpu["backend"] == "cuda"
        assert res_gpu["grid_hash"] == res_cpu["grid_hash"]
        aid_gpu = str(uuid4())
        rep_gpu = solar_work.build_solar_report(res_gpu, aid_gpu, followup=False)
        if orchestrator is not None:
            state, reason = orchestrator.compare_solar(
                [{"report": rep_gpu}, {"report": rep_cpu}], copies=2, frames=len(paths),
            )
            assert state == "reproduced", f"GPU/CPU replica mismatch: {state} ({reason})"

    # 3. Cross-observatory fixed-prediction follow-up: true prediction supported, decoy rejected
    fup_true = {
        "id": f"solfup_soho_c2_{uuid4().hex}",
        "kind": "solar_followup",
        "instrument": "soho_c2",
        "observatory": "SOHO",
        "prediction": {
            "epoch_jd_utc": truth["epoch_jd_utc"],
            "ra_deg": truth["ra_deg"],
            "dec_deg": truth["dec_deg"],
            "east_as_h": truth["east_as_h"],
            "north_as_h": truth["north_as_h"],
            "radius_arcsec": 180.0,
        },
        "frames": batch["frames"],
    }
    res_fup_ok = solar_survey.analyse_solar_followup(fup_true, paths, hashes)
    assert res_fup_ok["followup"]["in_bounds"] is True
    assert res_fup_ok["followup"]["supported"] is True
    # Within 2.5 px at 24"/px synthetic pixel scale
    assert res_fup_ok["followup"]["offset_arcsec"] < 60.0
    rep_fup_ok = solar_work.build_solar_report(res_fup_ok, str(uuid4()), followup=True)
    assert rep_fup_ok["followup"]["supported"] is True

    fup_decoy = dict(fup_true, prediction=dict(
        fup_true["prediction"],
        ra_deg=(truth["ra_deg"] + 0.45) % 360.0,
        dec_deg=truth["dec_deg"] - 0.35,
    ))
    res_fup_no = solar_survey.analyse_solar_followup(fup_decoy, paths, hashes)
    assert res_fup_no["followup"]["supported"] is False
    solar_work.build_solar_report(res_fup_no, str(uuid4()), followup=True)


def test_research_images_solar_allowlist_security(tmp_path):
    class NeverCalledSession:
        def get(self, *args, **kwargs):
            raise AssertionError("HTTP session should never be called for disallowed URLs")

    bad_urls = [
        "http://lasco-www.nrl.navy.mil/lz/level_05/250503/c2/22987862.fts",
        "https://lasco-www.nrl.navy.mil/lz/level_05/250503/c2/../../etc/passwd",
        "https://evil.example/SWFO/GOES-19/CCOR-1/ccor1-l2/2025/05/03/CCOR1_2_20250503T000000_V01_0001.fits",
        "https://soar.esac.esa.int/soar-sl-tap/data?product_type=SCIENCE&RETRIEVAL_TYPE=PRODUCT&data_item_id=bad;rm",
    ]
    for url in bad_urls:
        with pytest.raises(ValueError):
            research_images.download(url, tmp_path / "out.fits", NeverCalledSession())


def test_desktop_ui_solar_helpers():
    assert solar_work.SOLAR_ENGINE in research_job.SUPPORTED_ENGINES
    assert solar_work.SOLAR_FOLLOWUP in solar_work.SOLAR_ENGINES

    assert "SOHO LASCO C2" in research_language.observations("sol_soho_c2_20250503_1600_w01")
    assert "May 3, 2025" in research_language.observations("sol_soho_c2_20250503_1600_w01")
    assert "GOES-19 CCOR-1" in research_language.observations("solfup_goes19_ccor1_" + "a" * 32)
    assert "solar corona" in research_language.stage_text("Subtracting solar corona background").lower()

    base_rep = {
        "tracks": 1, "unmatched": 1, "coverage": 1, "shuffled": 0,
        "science": {"version": 6, "observatory": "SOHO", "instrument": "soho_c2", "common_valid_frac": 0.65, "hashes": ["0" * 64] * 12},
    }
    assert "Possible comet or asteroid candidate" in research_language.local_result(base_rep, "sol_soho_c2_20250503_1600_w01")
    clean_rep = dict(base_rep, tracks=0, unmatched=0)
    assert "No unmatched candidates flagged" in research_language.local_result(clean_rep, "sol_soho_c2_20250503_1600_w01")
    fup_rep = dict(base_rep, followup={"supported": True})
    assert "cross-observatory" in research_language.local_result(fup_rep, "solfup_goes19_ccor1_" + "a" * 32).lower()
    held_rep = dict(base_rep, shuffled=4)
    assert "Control checks need review" in research_language.local_result(held_rep, "sol_soho_c2_20250503_1600_w01")

    assert research_art.campaign_kind({"engine_version": "cast-solar-survey-v1"}) == "solar"
    assert research_art.campaign_kind({"title": "Multi-Observatory Solar Comet Pilot"}) == "solar"
    assert research_art.campaign_kind({"batch_key": "sol_punch_nfi_20261115_0000_w01"}) == "solar"

    from photometry_app.ui import research_journal
    entries = research_journal.journal_entries([{
        "id": str(uuid4()),
        "campaign_id": str(uuid4()),
        "campaign_state": "open",
        "title": "Multi-Observatory Solar Comet & Asteroid Survey | Pilot 1",
        "batch_key": "sol_goes19_ccor1_20250503_0000_w01",
        "engine_version": "cast-solar-survey-v1",
        "received_at": "2026-12-25T05:24:00Z",
        "verdict": "pending",
        "run_rc": 120,
        "earned": 0,
        "label": "Test PC",
        "analysis": "provisional",
        "finding": None,
        "day_rank": 1,
        "day_reports": 1,
        "day_earned": 0,
        "day_accepted": 0,
        "day_pending": 1,
        "day_reproduced": 0,
        "campaign_reports": 1,
        "campaign_rank": 1,
    }])
    assert len(entries) == 1
    assert "solar coronagraph" in entries[0].description.lower()


def test_worker_run_accepts_solar_science_v6_lease(monkeypatch):
    from datetime import UTC, datetime, timedelta
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui import research_run

    app = QApplication.instance() or QApplication([])
    started = []

    class StubJob:
        def __init__(self, parent):
            self.progress = type("S", (), {"connect": lambda *a: None})()
            self.done = type("S", (), {"connect": lambda *a: None})()
            self.failed = type("S", (), {"connect": lambda *a: None})()

        def set_policy(self, policy):
            pass

        def start(self, lease, cores, folder, storage):
            started.append(lease)

        def stop(self):
            pass

    monkeypatch.setattr(research_run, "LocalJob", StubJob)
    run = research_run.WorkerRun(None)
    cid = str(uuid4())
    aid = str(uuid4())
    run.active = True
    run.pending = "claim"
    run.campaign = cid
    run.campaign_engine = solar_work.SOLAR_ENGINE
    run.deadline = float("inf")
    run.cores = 2
    run._claim_folder = ""
    run._claim_storage = run.storage

    unit = {
        "id": "sol_goes19_ccor1_20250503_0000_w01",
        "instrument": "goes19_ccor1",
        "frames": [[f"2025/05/03/CCOR1_2_20250503T00{i:02d}18_V01_0001.fits", 2460798.5 + i * 0.01, 1.0] for i in range(6)],
    }
    lease = {
        "id": aid,
        "campaign_id": cid,
        "engine_version": solar_work.SOLAR_ENGINE,
        "science_version": 6,
        "expires_at": (datetime.now(UTC) + timedelta(minutes=55)).isoformat(),
        "manifest": unit,
    }
    run.receive("claim", lease)
    assert len(started) == 1
    assert started[0]["id"] == aid
    assert run.batch == unit["id"]
    assert run.reason == ""

    # Wrong science_version for a solar campaign must still be rejected
    bad_run = research_run.WorkerRun(None)
    bad_run.active = True
    bad_run.pending = "claim"
    bad_run.campaign = cid
    bad_run.campaign_engine = solar_work.SOLAR_ENGINE
    bad_run.deadline = float("inf")
    bad_run.receive("claim", dict(lease, science_version=4))
    assert "invalid" in bad_run.reason.lower()


def test_saturated_spike_pixels_never_trip_wire_bounds(tmp_path):
    """Regression test for GOES-19 CCOR-1 L2 saturated/corrupted pixels producing >1e6 raw SNR."""
    batch, paths, hashes, _ = _make_synthetic_soho_cube(
        tmp_path, n_frames=8, size=256, inject_comet=True, comet_flux=120.0,
        comet_x0=155.0, comet_y0=60.0, comet_vx_px_h=16.0, comet_vy_px_h=14.0,
    )
    # Inject extreme 1e9 saturation spikes on top of the comet trajectory and across frames
    new_hashes = []
    for i, p in enumerate(paths):
        with fits.open(p, mode="update") as hdul:
            data = hdul[0].data.astype(np.float32)
            # Spike near the moving comet position and random hot pixels
            cy = min(250, max(5, int(round(60.0 + 14.0 * (i * 12.0 / 60.0)))))
            cx = min(250, max(5, int(round(155.0 + 16.0 * (i * 12.0 / 60.0)))))
            data[cy, cx] = 1.0e9
            data[20 + i * 3, 200 - i * 2] = 5.0e9
            hdul[0].data = data
            hdul.flush()
        new_hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())

    res = solar_survey.analyse_solar_batch(
        batch, paths, new_hashes, backend="cpu", skybot_enabled=False, run_shuffled=False,
    )
    rep = solar_work.build_solar_report(res, str(uuid4()), followup=False)
    for cand in rep["science"]["candidates"]:
        for pt in cand["points"]:
            assert -1000.0 <= pt[5] <= 1000.0


def test_solar_investigator_cutouts_gifs_exports_and_html(tmp_path):
    """Verify full offline investigator build: blinking cutouts, GIFs, catalog checks, MPC80/ADES/Sungrazer, HTML."""
    import json
    solar_investigator = pytest.importorskip("solar_investigator")

    fits_dir = tmp_path / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    batch, paths, hashes, _ = _make_synthetic_soho_cube(
        fits_dir, n_frames=10, size=512, inject_comet=True, comet_flux=95.0,
        comet_x0=310.0, comet_y0=95.0, comet_vx_px_h=28.0, comet_vy_px_h=22.0,
    )
    res = solar_survey.analyse_solar_batch(
        batch, paths, hashes, backend="cpu", skybot_enabled=False, run_shuffled=False,
    )
    # Save as a local worker evidence.json
    ev_path = tmp_path / "evidence.json"
    ev_path.write_text(json.dumps({
        "engine": "cast-solar-survey-v1",
        "manifest": {
            "id": batch["id"],
            "instrument": "soho_c2",
            "frames": [[f["key"], f["obsjd"], f["exptime"]] for f in batch["frames"]],
        },
        "result": res,
    }), encoding="utf-8")

    # Monkeypatch _fetch_batch_frames so the investigator uses our local synthetic FITS paths cleanly
    orig_fetch = solar_investigator._fetch_batch_frames
    solar_investigator._fetch_batch_frames = lambda inst, frames_spec, cache_dir: [
        solar_instruments.read_solar_frame(p, inst) for p in paths
    ]
    try:
        out_dir = tmp_path / "out"
        index_html = solar_investigator.build_investigation(
            out_dir=out_dir,
            offline=True,
            local_evidence=[ev_path],
            fetch_cutouts=True,
            max_cutouts=5,
            vet_catalogs=False,
        )
    finally:
        solar_investigator._fetch_batch_frames = orig_fetch

    assert index_html.is_file()
    html_text = index_html.read_text("utf-8")
    assert "__SOLAR_DATA__" not in html_text
    assert "Solar Comet &amp; Asteroid Investigator" in html_text

    reg = json.loads((out_dir / "solar_register.json").read_text("utf-8"))
    assert len(reg["candidates"]) >= 1
    c0 = reg["candidates"][0]
    assert c0["cutouts"] is not None
    assert len(c0["cutouts"]["fixed_frames"]) == 10
    assert len(c0["cutouts"]["comoving_frames"]) == 10
    assert (out_dir / "gifs" / c0["cutouts"]["gif_fixed"]).is_file()
    assert (out_dir / "gifs" / c0["cutouts"]["gif_comoving"]).is_file()
    # Verify exact 80-column MPC lines and ADES PSV header
    mpc_lines = [ln for ln in c0["exports"]["mpc80"].splitlines() if not ln.startswith("#")]
    assert len(mpc_lines) >= 6
    assert all(len(ln) == 80 for ln in mpc_lines), f"Expected 80-col MPC lines, got {[len(l) for l in mpc_lines]}"
    assert "permID|provID|trkSub|mode|stn|obsTime|ra|dec" in c0["exports"]["ades"]
    assert "Measured Positions" in c0["exports"]["sungrazer"]
    assert any("DE440s" in chk["source"] for chk in c0["catalog_checks"])


def test_solar_activity_log_previews_security_and_blink_dialog(tmp_path, monkeypatch):
    """Verify live Solar preview generation, strict path validation, inline ActivityLog thumbnails, and blink dialog."""
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui import research_session

    app = QApplication.instance() or QApplication([])
    fits_dir = tmp_path / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    batch, paths, hashes, _ = _make_synthetic_soho_cube(
        fits_dir, n_frames=10, size=512, inject_comet=True, comet_flux=95.0,
        comet_x0=310.0, comet_y0=95.0, comet_vx_px_h=28.0, comet_vy_px_h=22.0,
    )

    aid = str(uuid4())
    results_root = tmp_path / "results"
    pv_dir = results_root / aid / "preview"
    emitted: list[dict] = []
    res = solar_survey.analyse_solar_batch(
        batch, paths, hashes, backend="cpu", preview_dir=pv_dir, on_preview=emitted.append,
    )
    assert res["n_frames"] == 10
    assert [p["kind"] for p in emitted] == ["field", "candidate"]
    field_pv, cand_pv = emitted
    assert Path(field_pv["path"]).is_file()
    assert Path(cand_pv["path"]).is_file()
    assert len(cand_pv["frames"]) == 10
    assert all(Path(p).is_file() for p in cand_pv["frames"])

    # Verify tiny Mean Solar Brightness (B_sun ~ 1e-12, like GOES-19 CCOR-1 & PUNCH) renders vividly (not black)
    from PIL import Image
    from photometry_app.core import solar_preview
    fr0 = solar_instruments.read_solar_frame(paths[0], "soho_c2")
    fr_bsun = dict(fr0, data=(fr0["data"].astype(np.float64) * 1.0e-13))
    pv_bsun = solar_preview.render_field_preview({"frames": [fr_bsun], "span_s": 7200.0}, tmp_path / "pv_bsun")
    assert pv_bsun is not None
    arr_bsun = np.asarray(Image.open(pv_bsun["path"]))
    assert float(arr_bsun.mean()) > 30.0, f"B_sun preview too dark (mean={arr_bsun.mean():.2f})"

    # Strict LocalJob._validate_preview security check
    monkeypatch.setattr(research_job, "RESULTS", results_root)
    job = research_job.LocalJob(None)
    job._assignment = aid
    job._batch = batch["id"]
    field_pv = job._validate_preview(field_pv)
    cand_pv = job._validate_preview(cand_pv)
    assert field_pv is not None and cand_pv is not None
    outside = tmp_path / "outside.png"
    outside.write_bytes(Path(field_pv["path"]).read_bytes())
    assert job._validate_preview(dict(field_pv, path=str(outside))) is None
    assert job._validate_preview(dict(field_pv, kind="evil")) is None
    job.deleteLater()

    # Rebuild the same search after removing all local output. The server
    # retains the manifest and report, the archive supplies the original FITS.
    from photometry_app.ui import research_storage
    monkeypatch.setattr(research_storage, "RESULTS", results_root)
    unit = solar_work.compact_solar(batch)
    report = solar_work.build_solar_report(res, aid)
    science = report["science"]
    fingerprint = hashlib.sha256(json.dumps(unit, sort_keys=True).encode()).hexdigest()
    research_images.write_json(pv_dir.parent / "submission.json", dict(report=report, fingerprint=fingerprint))
    research_images.write_json(pv_dir.parent / "evidence.json", dict(
        engine=res["engine"], result=res, manifest=unit,
        sha256={f"frame_{i}.fits": h for i, h in enumerate(hashes)}))
    assert research_storage.discard_confirmed(aid, res["engine"], sent_report=report, manifest=unit)
    assert not pv_dir.parent.exists()
    archive = {frame["url"]: path for frame, path in zip(batch["frames"], paths)}
    replay = solar_work.expand_solar(unit)
    inputs = [archive[frame["url"]] for frame in replay["frames"]]
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs] == science["hashes"]
    rerun = solar_survey.analyse_solar_batch(replay, inputs, science["hashes"], backend=science["backend"])
    assert solar_work.build_solar_report(rerun, aid) == report

    # Inline ActivityLog thumbnails + toggle + single-block timeline preservation
    act = research_session.ActivityLog()
    events = [
        ("12:00:00", "Session started"),
        ("12:00:12", "Scanning SOHO LASCO C2", field_pv),
        ("12:00:45", "Possible comet or asteroid candidate", cand_pv),
    ]
    act.sync(events)
    assert act.previews_toggle.isVisible() is False or act.previews_toggle.isHidden() is False
    assert len(act.log._image_media) == 2
    assert act.log.document().blockCount() == 3
    assert "Possible comet or asteroid candidate" in act.log.toPlainText()

    # Toggling Previews off hides inline thumbnails cleanly while keeping all text
    act.previews_toggle.setChecked(False)
    assert len(act.log._image_media) == 0
    assert act.log.document().blockCount() == 3
    act.previews_toggle.setChecked(True)
    assert len(act.log._image_media) == 2

    # Interactive SolarPreviewDialog blink playback, stepping, speed, mode & invert controls
    dlg = research_session.SolarPreviewDialog(cand_pv)
    assert dlg._mode == "blink"
    assert dlg._playing is True
    assert dlg.image_label.pixmap() is not None and not dlg.image_label.pixmap().isNull()
    dlg._step(1)
    assert dlg._idx == 1 and dlg._playing is False
    dlg._toggle_play()
    assert dlg._playing is True
    dlg._cycle_speed()
    assert "Fast" in dlg.btn_speed.text()
    dlg._toggle_mode()
    assert dlg._mode == "still"
    dlg._set_invert(True)
    assert dlg._invert is True
    dlg.close()
    act.close()
    app.processEvents()


def test_research_images_retries_transient_connection_and_resets_session(tmp_path, monkeypatch):
    import io
    import requests
    from astropy.io import fits as pyfits

    buf = io.BytesIO()
    pyfits.PrimaryHDU(np.zeros((128, 128), dtype=np.float32)).writeto(buf)
    fits_bytes = buf.getvalue()

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def raise_for_status(self):
            return None
        def iter_content(self, chunk_size):
            yield fits_bytes

    class _FlakySession:
        def __init__(self):
            self.calls = 0
            self.closed = 0
        def get(self, url, **kwargs):
            self.calls += 1
            if self.calls <= 3:
                raise requests.ConnectionError("transient reset")
            return _FakeResp()
        def close(self):
            self.closed += 1

    monkeypatch.setattr(research_images.time, "sleep", lambda _s: None)
    sess = _FlakySession()
    out = tmp_path / "frame_0.fits"
    url = "https://lasco-www.nrl.navy.mil/lz/level_05/250503/c2/22987862.fts"
    digest = research_images.download(url, out, sess)
    assert len(digest) == 64
    assert sess.calls == 4
    assert sess.closed == 3
    assert out.is_file()


def test_cor2_mixed_dimensions_stop_download_early_after_recovered_timeout(tmp_path, monkeypatch):
    import io
    import requests
    from research_server import batch_compute, panel_job

    unit = {
        "id": "sol_stereo_a_cor2_20261220_0953_w05", "instrument": "stereo_a_cor2",
        "frames": [[f"20261220/20261220_{stamp}_d4c2A.fts", 2461394.91 + i / 96, 6.0]
                   for i, stamp in enumerate(("095330", "100730", "102330", "103830", "105330", "110730"))],
    }
    lease = dict(id=str(uuid4()), engine_version=solar_work.SOLAR_ENGINE, science_version=6, manifest=unit)
    seen, stages, delays = [], [], []

    def fetch(self, url, **kwargs):
        seen.append((url, kwargs["timeout"]))
        if len(seen) == 1:
            raise requests.ConnectTimeout("private address")
        width = 2048 if len(seen) == 2 else 256
        resp = requests.Response()
        resp.status_code = 200
        resp.raw = io.BytesIO()
        fits.writeto(resp.raw, np.zeros((width, width), dtype=np.int16))
        resp.raw.seek(0)
        return resp

    monkeypatch.setattr(requests.Session, "get", fetch)
    monkeypatch.setattr(research_images.time, "sleep", delays.append)
    with pytest.raises(solar_instruments.MixedSolarDimensions) as err:
        batch_compute.compute(lease, tmp_path / "results", scratch=tmp_path,
                              checkpoint=lambda *stage: stages.append(stage))
    assert len(seen) == 3 and seen[0][0] == seen[1][0] != seen[2][0]
    assert [timeout[0] for _, timeout in seen] == [15, 35, 15]
    assert delays == [4]
    assert ("Downloading image 1 of 6 (attempt 2/5)", 4) in stages
    assert not list(tmp_path.glob("cast-fields-*"))
    assert not list(tmp_path.rglob("submission.json"))
    message = research_job.worker_error(panel_job.failure_event(err.value), stages[-1], unit["id"])
    assert "different dimensions" in message and "Downloading image 2" in message
    assert "private address" not in message and "https:" not in message


@pytest.mark.parametrize("status, attempts", [(404, 1), (408, 5), (429, 5), (503, 5)])
def test_solar_http_failure_retries_and_diagnostics(tmp_path, monkeypatch, status, attempts):
    from research_server import panel_job
    from photometry_app.ui import research_run
    from unittest.mock import Mock
    session = Mock()
    session.get.side_effect = research_images.ImageArchiveError(status)
    delays = []
    monkeypatch.setattr(research_images.time, "sleep", delays.append)
    url = solar_work.frame_url("stereo_a_cor2", "20261220/20261220_095330_d4c2A.fts")
    with pytest.raises(research_images.ImageArchiveError) as err:
        research_images.download(url, tmp_path / "image.fits", session)
    assert session.get.call_count == attempts
    expected = [4, 8, 15, 25][:attempts-1]
    assert len(delays) == len(expected)
    for delay, base in zip(delays, expected):
        assert base <= delay <= base * (1.25 if status in (429, 503) else 1)
    msg = research_job.worker_error(panel_job.failure_event(err.value), ("Downloading image 1 of 6", 4), "sol_test")
    assert f"HTTP {status}" in msg and "TESS" not in msg
    assert research_run._is_transient_archive_error(msg) == (attempts > 1)


def test_solar_incomplete_fits_retried_without_leaking_partial_files(tmp_path, monkeypatch):
    import io
    import requests
    from unittest.mock import Mock

    url = solar_work.frame_url("stereo_a_cor2", "20261220/20261220_100730_d4c2A.fts")
    data = io.BytesIO()
    fits.writeto(data, np.zeros((256, 256), dtype=np.int16))

    def response(content):
        r = requests.Response()
        r.status_code = 200
        r.raw = io.BytesIO(content)
        return r

    path = tmp_path / "image.fits"
    delays = []
    monkeypatch.setattr(research_images.time, "sleep", delays.append)
    session = Mock()
    session.get.side_effect = [response(b"<html>Unavailable</html>"), response(data.getvalue()[:5760]),
                               response(data.getvalue())]
    shapes = []
    digest = research_images.download(url, path, session, on_shape=shapes.append)
    assert digest == hashlib.sha256(data.getvalue()).hexdigest()
    assert shapes == [(256, 256)] and delays == [4, 8]
    missing = tmp_path / "missing.fits"
    session.get.side_effect = [response(b"") for _ in range(3)]
    with pytest.raises(research_images.InvalidArchiveImage):
        research_images.download(url, missing, session)
    assert not missing.exists()
    assert path.read_bytes() == data.getvalue()


def test_solar_connect_timeout_exhaustion_cleans_up(tmp_path, monkeypatch):
    import requests
    from unittest.mock import Mock
    from research_server import panel_job
    from photometry_app.ui import research_run

    url = solar_work.frame_url("stereo_a_cor2", "20261220/20261220_113830_d4c2A.fts")
    session = Mock()
    session.get.side_effect = requests.ConnectTimeout(url)
    delays = []
    monkeypatch.setattr(research_images.time, "sleep", delays.append)
    with pytest.raises(requests.ConnectTimeout) as err:
        research_images.download(url, tmp_path / "timeout.fits", session)
    assert session.get.call_count == 5 and delays == [4, 8, 15, 25]
    assert not list(tmp_path.iterdir())
    msg = research_job.worker_error(panel_job.failure_event(err.value), ("Downloading image 8 of 12", 29),
                                    "sol_stereo_a_cor2_20261220_0953_w05")
    assert "ConnectTimeout" in msg and "29%" in msg and url not in msg
    assert research_run._is_transient_archive_error(msg)


def test_solar_flat_frames_never_submit_a_negative_search():
    spec = solar_instruments.INSTRUMENTS["stereo_a_cor2"]
    prep = {"clean_cube": np.zeros((6, 256, 256), dtype=np.float32),
            "frames": [{"spec": spec, "scale_as": 117.6}] * 6,
            "star_vx_px_s": 0.0, "star_vy_px_s": 0.0}
    with pytest.raises(solar_survey.InsufficientSolarData):
        solar_survey._search_pass(prep, np.arange(6) * 3600.0, backend="auto")


def test_solar_survey_unit_invariant_bsun_and_roll_maneuver_no_noise_error(tmp_path):
    """Verify 1e-13 B_sun (SoloHI/PUNCH/WISPR) normalization recovers comets and spacecraft
    rolls / dead frames never zero out ref_idx or trigger TrackingNoiseError.
    """
    from astropy.io import fits as pyfits

    bsun_dir = tmp_path / "bsun"
    bsun_dir.mkdir(parents=True, exist_ok=True)
    batch, paths, hashes, truth = _make_synthetic_soho_cube(bsun_dir)
    # Re-scale every synthetic FITS image down by 1e-15 (to ~1e-13 B_sun, matching SoloHI/PUNCH/WISPR)
    bsun_paths, bsun_hashes = [], []
    for i, p in enumerate(paths):
        out = tmp_path / f"bsun_{i}.fits"
        with pyfits.open(p) as hdus:
            hdu = hdus[0]
            hdu.data = (np.asarray(hdu.data, dtype=np.float64) * 1e-15).astype(np.float32)
            hdu.writeto(out, overwrite=True)
        bsun_paths.append(out)
        bsun_hashes.append(f"{i + 20:064x}")

    frames = [solar_instruments.read_solar_frame(p, "soho_c2") for p in bsun_paths]
    prep = solar_survey.prepare_solar_cube(frames)
    c0 = prep["clean_cube"][0]
    p10, p90 = np.percentile(c0[np.isfinite(c0)], [10, 90])
    assert 0.5 < (p90 - p10) < 5.0, f"Expected unit-sigma clean_cube at 1e-13 B_sun, got p10={p10}, p90={p90}"

    res = solar_survey.analyse_solar_batch(batch, bsun_paths, bsun_hashes, backend="cpu", run_shuffled=False)
    qual = [c for c in res["candidates"] if c["quality"]]
    assert qual, "Synthetic comet at 1e-13 B_sun was missed by normalization"

    # Simulate a severe spacecraft roll maneuver (zero celestial overlap onto ref_idx) + 1 dead frame
    roll_frames = [dict(f) for f in frames]
    for i, f in enumerate(roll_frames):
        w_copy = f["wcs"].deepcopy()
        w_copy.wcs.crval = [(float(w_copy.wcs.crval[0]) + i * 25.0) % 360.0, float(w_copy.wcs.crval[1])]
        f["wcs"] = w_copy
    roll_frames[2] = dict(roll_frames[2], data=np.full_like(roll_frames[2]["data"], 1e-13))
    prep_roll = solar_survey.prepare_solar_cube(roll_frames)
    assert prep_roll["star_subtracted"] is False
    mid_c = prep_roll["clean_cube"][len(roll_frames) // 2]
    assert np.nanstd(mid_c) > 0.3, "Reference frame was self-subtracted during spacecraft roll"
    # Search pass must not raise TrackingNoiseError even with a dead flat frame
    cands, meta = solar_survey._search_pass(prep_roll, prep_roll["times_s"], backend="cpu", coarse_mode=True)
    assert meta["backend"] == "cpu"


def test_tracker_auto_backend_falls_back_to_cpu_on_non_windows(monkeypatch):
    import photometry_app.core.nea_tracking_v3 as tr
    import photometry_app.core.tracking_cuda_driver as cuda_driver

    monkeypatch.setattr(cuda_driver.os, "name", "posix")
    monkeypatch.delattr(cuda_driver.ct, "WinDLL", raising=False)
    rng = np.random.default_rng(17)
    cube = rng.normal(0.0, 1.0, size=(4, 32, 32)).astype(np.float32)
    times = np.array([0.0, 60.0, 120.0, 180.0])
    res = tr.search(cube, times, [[0.01, 0.0], [0.0, 0.01]], fwhm=1.5, threshold=5.0, backend="auto", max_candidates=5)
    assert res["backend"] == "cpu"
    assert "Windows" in res["fallback"]




