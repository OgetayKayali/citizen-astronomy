from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from photometry_app.core.matching import apply_differential_photometry, apply_measurement_quality_analysis
from photometry_app.core.models import (
    CatalogStar,
    FieldCatalog,
    FileScanResult,
    LightCurvePoint,
    LightCurveSeries,
    ObservationMetadata,
    PhotometryMeasurement,
    PlateSolveResult,
    ProcessingReport,
    SolvedField,
    WcsStatus,
)
from photometry_app.core.settings import AppSettings
from photometry_app.core.variable_discovery import (
    DISCOVER_MAX_COMP_WEIGHT,
    DISCOVER_TIER_EXCLUDED_FAINT,
    DISCOVER_TIER_EXCLUDED_SATURATED,
    DISCOVER_TIER_EXTREME,
    DISCOVER_TIER_IDEAL,
    DISCOVER_TIER_POSSIBLE,
    _series_linearized_values_and_errors,
    angular_separation_deg,
    calibrate_field_adu_tiers,
    classify_star_adu_tier,
    detect_blended_stars,
    detect_meridian_flip_sides,
    exclude_known_variable_positions,
    format_adu_calibration_summary,
    mask_hot_pixel_measurements,
    score_discover_candidates_v2,
    score_discover_candidates_v3,
    screen_quiet_reference_ids,
)
from photometry_app.ui.main_window import MainWindow, _DifferentialDiscoverRunOptions
from photometry_app.ui.workers import DiscoverBatchResult, DiscoverSourceResult, DiscoverSourcesWorker

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_measurement(
    *,
    source_id: str,
    frame_idx: int,
    t0: datetime,
    cadence_s: float = 180.0,
    flux: float = 10000.0,
    flux_error: float = 100.0,
    dm: float | None = None,
    dm_err: float | None = None,
    peak: float | None = 12000.0,
    bg: float | None = 500.0,
    bg_std: float | None = 25.0,
    sat: float | None = 58000.0,
    snr: float | None = 40.0,
    shift_px: float | None = 0.1,
    ra_deg: float = 120.0,
    dec_deg: float = 40.0,
    is_variable: bool = True,
    is_reference: bool = False,
    is_saturated: bool = False,
    filter_name: str = "L",
) -> PhotometryMeasurement:
    fpath = Path(f"frame-{frame_idx:04d}.fits")
    return PhotometryMeasurement(
        source_id=source_id,
        source_name=source_id,
        catalog="gaia",
        object_name="TestField",
        file_path=fpath,
        observation_time=t0 + timedelta(seconds=frame_idx * cadence_s),
        filter_name=filter_name,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        x=100.0 + float(frame_idx % 5),
        y=100.0,
        flux=flux,
        flux_error=flux_error,
        instrumental_magnitude=-2.5 * math.log10(max(flux, 1.0)),
        differential_magnitude=dm,
        differential_magnitude_error=dm_err,
        is_variable=is_variable,
        is_reference=is_reference,
        snr=snr,
        peak_pixel_value=peak,
        saturation_threshold=sat,
        saturated_pixel_count=1 if is_saturated else 0,
        is_saturated=is_saturated,
        background_level=bg,
        background_scatter=bg_std,
        centroid_shift_pixels=shift_px,
    )


def _make_series(
    source_id: str,
    measurements: list[PhotometryMeasurement],
    *,
    filter_name: str = "L",
    candidate_score: float = 1.0,
) -> LightCurveSeries:
    points = [
        LightCurvePoint(
            observation_time=m.observation_time,
            differential_magnitude=float(m.differential_magnitude),
            instrumental_magnitude=float(m.instrumental_magnitude or 0.0),
            flux=float(m.flux or 0.0),
            flux_error=float(m.flux_error or 0.0),
            file_path=m.file_path,
            differential_magnitude_error=m.differential_magnitude_error,
        )
        for m in measurements
        if m.observation_time is not None and m.differential_magnitude is not None
    ]
    return LightCurveSeries(
        object_name="TestField",
        source_id=source_id,
        source_name=source_id,
        filter_name=filter_name,
        points=points,
        candidate_score=candidate_score,
    )


class DiscoverV2CoreTest(unittest.TestCase):
    def test_exclude_known_variable_positions_cross_matches_across_catalog_ids_and_ra_wrap(self) -> None:
        gaia = [
            CatalogStar("gaia", "g-match-id", "Gaia 1", 10.0, 20.0, 12.0, False),
            CatalogStar("gaia", "g-match-pos", "Gaia 2", 15.0, 30.0, 13.0, False),
            CatalogStar("gaia", "g-match-wrap", "Gaia 3", 359.9998, 0.0, 13.5, False),
            CatalogStar("gaia", "g-clean", "Gaia 4", 15.01, 30.01, 13.2, False),
        ]
        known = [
            CatalogStar("vsx", "g-match-id", "VSX 1", 50.0, 50.0, 12.0, True),
            # Different ID ("vsx-oid-42"), 1.5 arcsec away from g-match-pos
            CatalogStar("vsx", "vsx-oid-42", "VSX 2", 15.0 + 1.5 / 3600.0, 30.0, 13.0, True),
            # 1.08 arcsec across the 0/360 RA wraparound from g-match-wrap
            CatalogStar("vsx", "vsx-wrap", "VSX 3", 0.0001, 0.0, 13.5, True),
        ]

        kept = exclude_known_variable_positions(gaia, known, exclusion_radius_arcsec=3.0)
        self.assertEqual([star.source_id for star in kept], ["g-clean"])
        # Also verify angular_separation_deg handles cos(Dec) and RA wrap cleanly
        sep_wrap = angular_separation_deg(359.9998, 0.0, 0.0001, 0.0) * 3600.0
        self.assertAlmostEqual(sep_wrap, 1.08, delta=0.05)

    def test_adaptive_adu_tier_classification_and_field_calibration(self) -> None:
        sky_med = 600.0
        sky_std = 30.0
        sat = 58000.0

        self.assertEqual(classify_star_adu_tier(10000.0, sky_med, sky_std, sat, snr=45.0)[0], DISCOVER_TIER_IDEAL)
        self.assertEqual(classify_star_adu_tier(50000.0, sky_med, sky_std, sat, snr=120.0)[0], DISCOVER_TIER_POSSIBLE)
        self.assertEqual(classify_star_adu_tier(55000.0, sky_med, sky_std, sat, snr=130.0)[0], DISCOVER_TIER_EXTREME)
        self.assertEqual(classify_star_adu_tier(57900.0, sky_med, sky_std, sat, snr=130.0)[0], DISCOVER_TIER_EXCLUDED_SATURATED)
        self.assertEqual(classify_star_adu_tier(sky_med + 10.0 * sky_std, sky_med, sky_std, sat, snr=5.5)[0], DISCOVER_TIER_POSSIBLE)
        self.assertEqual(classify_star_adu_tier(sky_med + 4.5 * sky_std, sky_med, sky_std, sat, snr=2.8)[0], DISCOVER_TIER_EXTREME)
        self.assertEqual(classify_star_adu_tier(sky_med + 1.5 * sky_std, sky_med, sky_std, sat, snr=1.0)[0], DISCOVER_TIER_EXCLUDED_FAINT)

        # Build synthetic population following G = 21.0 - 2.5 * log10(PAS)
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        stars: list[CatalogStar] = []
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        for idx, mag in enumerate(np.linspace(10.0, 17.0, 36)):
            sid = f"star-{idx}"
            pas = 10.0 ** ((21.0 - float(mag)) / 2.5)
            pk = min(sat, sky_med + pas)
            is_sat = pk >= sat
            snr = max(1.0, (pas / sky_std) * 1.4)
            stars.append(CatalogStar("gaia", sid, sid, 120.0 + idx * 0.01, 40.0, float(mag), False))
            meas_by_star[sid] = [
                _make_measurement(
                    source_id=sid,
                    frame_idx=0,
                    t0=t0,
                    peak=pk,
                    bg=sky_med,
                    bg_std=sky_std,
                    sat=sat,
                    snr=snr,
                    is_saturated=is_sat,
                )
            ]

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=2.0, fwhm_pixels=2.2)
        self.assertIsNotNone(cal.best_magnitude_range)
        self.assertIsNotNone(cal.possible_magnitude_range)
        self.assertIsNotNone(cal.extreme_magnitude_range)
        self.assertIsNotNone(cal.adu_mag_slope)
        assert cal.adu_mag_slope is not None
        self.assertAlmostEqual(cal.adu_mag_slope, -2.5, delta=0.15)
        self.assertGreater(cal.tier_counts.get(DISCOVER_TIER_IDEAL, 0), 0)
        self.assertGreater(cal.tier_counts.get(DISCOVER_TIER_POSSIBLE, 0), 0)
        self.assertGreater(cal.tier_counts.get(DISCOVER_TIER_EXTREME, 0), 0)
        est_limit = cal.estimated_extreme_magnitude_limit()
        self.assertIsNotNone(est_limit)
        assert est_limit is not None
        self.assertGreater(est_limit, 15.5)
        summary = format_adu_calibration_summary(cal)
        self.assertIn("Best mag range (Ideal ADU)", summary)

    def test_capped_reference_weight_prevents_bright_drifting_comp_hijack(self) -> None:
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        measurements: list[PhotometryMeasurement] = []
        n_frames = 30
        for f in range(n_frames):
            # Constant target star
            measurements.append(
                _make_measurement(
                    source_id="target",
                    frame_idx=f,
                    t0=t0,
                    flux=5000.0,
                    flux_error=50.0,
                    is_variable=True,
                    is_reference=False,
                )
            )
            # 1 super-bright comparison star (huge inverse-variance weight) with a 0.25 mag ramp!
            drift_mag = 0.25 * (f / (n_frames - 1))
            bright_flux = 500000.0 * (10.0 ** (-0.4 * drift_mag))
            measurements.append(
                _make_measurement(
                    source_id="bright-drifter",
                    frame_idx=f,
                    t0=t0,
                    flux=bright_flux,
                    flux_error=100.0,  # rel_err = 0.0002 -> uncapped weight ~ 99%
                    is_variable=False,
                    is_reference=True,
                )
            )
            # 5 clean constant comparison stars
            for c in range(5):
                measurements.append(
                    _make_measurement(
                        source_id=f"clean-ref-{c}",
                        frame_idx=f,
                        t0=t0,
                        flux=10000.0,
                        flux_error=100.0,  # rel_err = 0.01
                        is_variable=False,
                        is_reference=True,
                    )
                )

        uncapped_rows = apply_differential_photometry(measurements, nearby_reference_count=6, max_reference_weight=None)
        capped_rows = apply_differential_photometry(
            measurements, nearby_reference_count=6, max_reference_weight=DISCOVER_MAX_COMP_WEIGHT
        )

        uncapped_mags = np.array([
            float(r.differential_magnitude)
            for r in uncapped_rows
            if r.source_id == "target" and r.differential_magnitude is not None
        ])
        capped_mags = np.array([
            float(r.differential_magnitude)
            for r in capped_rows
            if r.source_id == "target" and r.differential_magnitude is not None
        ])
        self.assertEqual(uncapped_mags.size, n_frames)
        self.assertEqual(capped_mags.size, n_frames)
        uncapped_span = float(np.ptp(uncapped_mags))
        capped_span = float(np.ptp(capped_mags))
        # Uncapped inherits nearly the full 0.25 mag drift; capped limits it to <= 25% (~0.06 mag)
        self.assertGreater(uncapped_span, 0.20)
        self.assertLess(capped_span, 0.08)
        self.assertLess(capped_span, uncapped_span * 0.35)

    def test_blend_vetting_hot_pixel_masking_and_quiet_reference_screening(self) -> None:
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        # Build field stars: target "blended" has a bright neighbor 4" away inside aperture
        stars = [
            CatalogStar("gaia", "clean-a", "Clean A", 120.00, 40.00, 12.0, False),
            CatalogStar("gaia", "clean-b", "Clean B", 120.05, 40.00, 12.1, False),
            CatalogStar("gaia", "clean-c", "Clean C", 120.10, 40.00, 12.2, False),
            CatalogStar("gaia", "clean-d", "Clean D", 120.15, 40.00, 12.3, False),
            CatalogStar("gaia", "blended", "Blended", 120.20, 40.00, 13.0, False),
            CatalogStar("gaia", "neighbor", "Neighbor", 120.20 + 4.0 / (3600.0 * math.cos(math.radians(40.0))), 40.00, 12.0, False),
            CatalogStar("gaia", "var-ref", "Var Ref", 120.25, 40.00, 12.1, False),
        ]
        # Wide defocused PSF: flux / PAS = A_eff = 20 px (> 8.0 threshold)
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        for star in stars:
            rows: list[PhotometryMeasurement] = []
            for f in range(30):
                base_flux = 100000.0 * (10.0 ** (-0.4 * (float(star.magnitude) - 12.0)))
                if star.source_id == "var-ref":
                    # Oscillating variable masquerading as a comparison star
                    base_flux *= 10.0 ** (-0.4 * (0.14 * math.sin(2.0 * math.pi * f / 10.0)))
                pas = base_flux / 20.0  # A_eff = 20
                if star.source_id == "clean-a" and f == 12:
                    # Inject a single-frame hot pixel spike (PAS jumps 6x!)
                    pas = pas * 6.0
                rows.append(
                    _make_measurement(
                        source_id=star.source_id,
                        frame_idx=f,
                        t0=t0,
                        flux=base_flux,
                        flux_error=math.sqrt(base_flux),
                        peak=500.0 + pas,
                        bg=500.0,
                        bg_std=15.0,
                        sat=58000.0,
                        snr=60.0,
                        ra_deg=star.ra_deg,
                        dec_deg=star.dec_deg,
                        is_variable=False,
                        is_reference=True,
                    )
                )
            meas_by_star[star.source_id] = rows

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=2.0, fwhm_pixels=7.0)
        blended_reasons = detect_blended_stars(stars, stars, cal, aperture_radius_px=10.0, pixel_scale_arcsec=2.0)
        self.assertIn("blended", blended_reasons)
        self.assertNotIn("clean-a", blended_reasons)

        cleaned, a_eff, masked_count = mask_hot_pixel_measurements(meas_by_star, cal, set(blended_reasons))
        self.assertIsNotNone(a_eff)
        assert a_eff is not None
        self.assertGreater(a_eff, 15.0)
        self.assertGreaterEqual(masked_count, 1)
        self.assertTrue(cleaned["clean-a"][12].excluded_from_analysis)
        self.assertFalse(cleaned["clean-a"][11].excluded_from_analysis)

        ref_mags = {s.source_id: float(s.magnitude) for s in stars}
        quiet_ids = screen_quiet_reference_ids(cleaned, ref_mags, set(blended_reasons))
        self.assertNotIn("blended", quiet_ids)
        self.assertNotIn("var-ref", quiet_ids)
        self.assertIn("clean-a", quiet_ids)
        self.assertIn("clean-b", quiet_ids)

    def test_score_discover_candidates_v2_recovers_faint_periodic_and_handles_meridian_flip_and_defects(self) -> None:
        rng = np.random.default_rng(2026)
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        n_frames = 120
        cadence_s = 180.0  # 6 hours total
        times_days = np.arange(n_frames, dtype=float) * (cadence_s / 86400.0)
        frame_keys = [str(Path(f"frame-{i:04d}.fits")) for i in range(n_frames)]
        pa_map = {k: (10.0 if i < 60 else 190.0) for i, k in enumerate(frame_keys)}
        flip_sides = detect_meridian_flip_sides(frame_keys, pa_map)
        self.assertEqual(len(set(flip_sides.values())), 2)

        stars: list[CatalogStar] = []
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        candidates: list[tuple[CatalogStar, list[PhotometryMeasurement], LightCurveSeries]] = []

        def _add_star(
            sid: str,
            mag: float,
            pas: float,
            snr: float,
            noise_mag: float,
            signal_mag: np.ndarray,
            *,
            peak_series: np.ndarray | None = None,
            flux_series: np.ndarray | None = None,
        ) -> None:
            entry = CatalogStar("gaia", sid, sid, 120.0 + len(stars) * 0.02, 40.0, mag, True)
            stars.append(entry)
            dm_vals = signal_mag + rng.normal(0.0, noise_mag, size=n_frames)
            # Underestimate formal errors by 2x to stress empirical noise floor robustness
            formal_err = np.full(n_frames, max(0.002, noise_mag * 0.5))
            rows: list[PhotometryMeasurement] = []
            for f in range(n_frames):
                pk_f = float(peak_series[f]) if peak_series is not None else 500.0 + pas
                fl_f = float(flux_series[f]) if flux_series is not None else max(100.0, pas * 3.0)
                rows.append(
                    _make_measurement(
                        source_id=sid,
                        frame_idx=f,
                        t0=t0,
                        cadence_s=cadence_s,
                        flux=fl_f,
                        flux_error=fl_f / max(snr, 1.0),
                        dm=float(dm_vals[f]),
                        dm_err=float(formal_err[f]),
                        peak=pk_f,
                        bg=500.0,
                        bg_std=25.0,
                        sat=58000.0,
                        snr=snr,
                    )
                )
            meas_by_star[sid] = rows
            candidates.append((entry, rows, _make_series(sid, rows)))

        # 12 constant Ideal stars, 10 constant Possible stars, 10 constant Extreme-End stars
        for i in range(12):
            _add_star(f"const-ideal-{i}", 11.8 + i * 0.05, 8000.0, 50.0, 0.012, np.zeros(n_frames))
        for i in range(10):
            _add_star(f"const-poss-{i}", 14.2 + i * 0.05, 320.0, 6.0, 0.14, np.zeros(n_frames))
        for i in range(10):
            _add_star(f"const-ext-{i}", 15.6 + i * 0.05, 130.0, 2.8, 0.30, np.zeros(n_frames))

        # Injected (1): Faint Extreme-End periodic variable (P = 2.4 h, amp = 0.24 mag in 0.30 mag per-frame noise)
        ext_signal = 0.24 * np.sin(2.0 * np.pi * times_days / (2.4 / 24.0))
        _add_star("var-extreme-periodic", 15.8, 125.0, 2.8, 0.30, ext_signal)

        # Injected (2): Constant Ideal star with a 0.045 mag meridian flip jump at frame 60
        flip_step = np.where(np.arange(n_frames) >= 60, 0.045, 0.0)
        _add_star("const-ideal-flip-jump", 12.0, 8000.0, 50.0, 0.012, flip_step)

        # Injected (3): Ideal periodic variable across the same meridian flip
        ideal_var_signal = 0.045 * np.sin(2.0 * np.pi * times_days / (3.0 / 24.0)) + flip_step * 0.7
        _add_star("var-ideal-periodic", 12.1, 7500.0, 48.0, 0.012, ideal_var_signal)

        # Injected (4): Undersampled cosmetic-pixel defect where dm anticorrelates strongly with (peak-sky)/flux
        drift_phase = np.sin(2.0 * np.pi * times_days / (3.5 / 24.0))
        defect_dm = -0.08 * drift_phase
        # When dm gets brighter (more negative), peak concentration rises sharply -> corr(dm, conc) < -0.45
        defect_flux = np.full(n_frames, 24000.0)
        defect_peak = 500.0 + 8000.0 * (1.0 + 0.35 * drift_phase)
        _add_star(
            "artifact-cosmetic",
            12.2,
            8000.0,
            50.0,
            0.008,
            defect_dm,
            peak_series=defect_peak,
            flux_series=defect_flux,
        )

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=2.0, fwhm_pixels=1.8)
        metrics_demoted = score_discover_candidates_v2(
            candidates,
            cal,
            {},
            frame_flip_sides=flip_sides,
            a_eff_field=3.0,  # Focused PSF -> cosmetic concentration detector active
            demote_flagged_artifacts=True,
        )
        metrics_undemoted = score_discover_candidates_v2(
            candidates,
            cal,
            {},
            frame_flip_sides=flip_sides,
            a_eff_field=3.0,
            demote_flagged_artifacts=False,
        )

        # Faint Extreme-End periodic variable must score much higher than every constant Extreme-End star
        ext_var = metrics_demoted[("var-extreme-periodic", "L")]
        max_const_ext = max(metrics_demoted[(f"const-ext-{i}", "L")].v2_score for i in range(10))
        self.assertEqual(ext_var.adu_tier, DISCOVER_TIER_EXTREME)
        self.assertGreater(ext_var.v2_score, max_const_ext + 10.0)

        # Ideal periodic variable must beat every constant Ideal star AND the meridian-flip-jump constant star
        ideal_var = metrics_demoted[("var-ideal-periodic", "L")]
        flip_const = metrics_demoted[("const-ideal-flip-jump", "L")]
        self.assertGreater(ideal_var.v2_score, flip_const.v2_score + 15.0)
        self.assertLess(flip_const.v2_score, 35.0)

        # Cosmetic pixel defect must be flagged and demoted when enabled, and raw score preserved when disabled
        defect_m = metrics_demoted[("artifact-cosmetic", "L")]
        defect_raw = metrics_undemoted[("artifact-cosmetic", "L")]
        self.assertTrue(defect_m.is_cosmetic_defect)
        self.assertTrue(any("pixel defect" in f.lower() for f in defect_m.artifact_flags))
        self.assertLess(defect_m.v2_score, defect_raw.v2_score)
        self.assertLess(defect_m.v2_score, ideal_var.v2_score)

    def test_psf_wing_blend_distinguishes_outer_neighbor_from_bright_halo_and_flags_cold_pixel_flip_dip(self) -> None:
        t0 = datetime(2025, 12, 15, tzinfo=UTC)
        # 1. PSF-wing blend check (M 35 dense cluster lesson):
        #    - target_outer (G=14.26) has a similar-mag neighbor (G=14.12) at 12.7" = 4.07 px (OUTSIDE r_ap=3.2 px)
        #      -> excluded from strict comparison pool, NOT falsely demoted as a target!
        #    - target_halo (G=13.93) has a very bright neighbor (G=9.33) at 17.3" = 5.54 px -> flagged as halo blend!
        #    - target_inner (G=16.6) has a bright neighbor (G=14.0) at 8.2" = 2.6 px (INSIDE r_ap) -> flagged as blend!
        cosd = math.cos(math.radians(24.0))
        stars = [
            CatalogStar("gaia", "t-outer", "Outer", 92.00, 24.00, 14.26, False),
            CatalogStar("gaia", "n-outer", "N Outer", 92.00 + 12.7 / (3600.0 * cosd), 24.00, 14.12, False),
            CatalogStar("gaia", "t-halo", "Halo", 92.10, 24.00, 13.93, False),
            CatalogStar("gaia", "n-halo", "N Halo", 92.10 + 17.3 / (3600.0 * cosd), 24.00, 9.33, False),
            CatalogStar("gaia", "t-inner", "Inner", 92.20, 24.00, 16.60, False),
            CatalogStar("gaia", "n-inner", "N Inner", 92.20 + 8.2 / (3600.0 * cosd), 24.00, 14.00, False),
        ]
        meas_by_star = {
            s.source_id: [_make_measurement(source_id=s.source_id, frame_idx=0, t0=t0, ra_deg=s.ra_deg, dec_deg=s.dec_deg)]
            for s in stars
        }
        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=3.12, fwhm_pixels=1.55)
        comp_blends = detect_blended_stars(stars, stars, cal, aperture_radius_px=3.2, pixel_scale_arcsec=3.12, fwhm_pixels=1.55, for_comparison_pool=True)
        targ_blends = detect_blended_stars(stars, stars, cal, aperture_radius_px=3.2, pixel_scale_arcsec=3.12, fwhm_pixels=1.55, for_comparison_pool=False)

        self.assertIn("t-outer", comp_blends)
        self.assertNotIn("t-outer", targ_blends)
        self.assertIn("t-halo", targ_blends)
        self.assertIn("t-inner", targ_blends)

        # 2. One-sided meridian-flip cold-pixel dip (dead/low-QE pixel on raw undersampled frames):
        rng = np.random.default_rng(77)
        n_frames = 160  # 80 pre-flip + 80 post-flip
        cadence_s = 120.0
        frame_keys = [str(Path(f"frame-{i:04d}.fits")) for i in range(n_frames)]
        flip_sides = detect_meridian_flip_sides(frame_keys, {k: (265.0 if i < 80 else 85.0) for i, k in enumerate(frame_keys)})
        c_stars: list[CatalogStar] = []
        c_meas: dict[str, list[PhotometryMeasurement]] = {}
        cands: list[tuple[CatalogStar, list[PhotometryMeasurement], LightCurveSeries]] = []

        for k in range(18):
            sid = f"c-{k}"
            e = CatalogStar("gaia", sid, sid, 92.0 + k * 0.01, 24.0, 12.0, True)
            c_stars.append(e)
            dm = rng.normal(0.0, 0.012, size=n_frames)
            rows = [_make_measurement(source_id=sid, frame_idx=f, t0=t0, cadence_s=cadence_s, flux=18000.0, dm=float(dm[f]), dm_err=0.01, peak=6500.0, bg=530.0, bg_std=12.0, snr=45.0) for f in range(n_frames)]
            c_meas[sid] = rows
            cands.append((e, rows, _make_series(sid, rows)))

        # Cold-pixel artifact: dead flat on side 0 (frames 0..79), deep +0.45 mag dip on frames 110..135 with suppressed peak!
        cold_entry = CatalogStar("gaia", "cold-pix-star", "Cold Pix", 92.3, 24.1, 12.0, True)
        c_stars.append(cold_entry)
        dip = np.zeros(n_frames)
        dip[110:136] = 0.45 * np.sin(np.linspace(0.0, math.pi, 26))
        cold_dm = dip + rng.normal(0.0, 0.010, size=n_frames)
        cold_rows = [
            _make_measurement(
                source_id="cold-pix-star",
                frame_idx=f,
                t0=t0,
                cadence_s=cadence_s,
                flux=18000.0 * (10.0 ** (-0.4 * dip[f])),
                dm=float(cold_dm[f]),
                dm_err=0.01,
                peak=530.0 + 6000.0 * (1.0 - 0.55 * (dip[f] / 0.45)),
                bg=530.0,
                bg_std=12.0,
                snr=45.0,
            )
            for f in range(n_frames)
        ]
        c_meas["cold-pix-star"] = cold_rows
        cands.append((cold_entry, cold_rows, _make_series("cold-pix-star", cold_rows)))

        # Genuine bright RRab variable (SNR=14 >= 8) with a sharp -0.52 mag rising branch on Side 1 ONLY
        # and flat minimum on Side 0 (normal PSF concentration!) must NOT trip the faint-star 1side_hotpix guard.
        rrab_entry = CatalogStar("gaia", "rrab-bright-rise", "RRab Rise", 92.35, 24.1, 14.2, True)
        c_stars.append(rrab_entry)
        rise = np.zeros(n_frames)
        rise[110:160] = -0.52 * np.linspace(0.0, 1.0, 50) ** 1.5
        rrab_dm = rise + rng.normal(0.0, 0.08, size=n_frames)
        rrab_rows = [
            _make_measurement(
                source_id="rrab-bright-rise",
                frame_idx=f,
                t0=t0,
                cadence_s=cadence_s,
                flux=1050.0 * (10.0 ** (-0.4 * rise[f])),
                dm=float(rrab_dm[f]),
                dm_err=0.06,
                peak=530.0 + 380.0 * (10.0 ** (-0.4 * rise[f])),  # normal PSF: peak scales proportionally with flux
                bg=530.0,
                bg_std=12.0,
                snr=14.0,
            )
            for f in range(n_frames)
        ]
        c_meas["rrab-bright-rise"] = rrab_rows
        cands.append((rrab_entry, rrab_rows, _make_series("rrab-bright-rise", rrab_rows)))

        cal2 = calibrate_field_adu_tiers(c_meas, c_stars, pixel_scale_arcsec=3.12, fwhm_pixels=1.4)
        v2_res = score_discover_candidates_v2(cands, cal2, {}, frame_flip_sides=flip_sides, a_eff_field=2.8, demote_flagged_artifacts=True)
        cold_m = v2_res[("cold-pix-star", "L")]
        self.assertTrue(cold_m.is_cosmetic_defect)
        self.assertLessEqual(cold_m.v2_score, 15.0)
        rrab_m = v2_res[("rrab-bright-rise", "L")]
        self.assertFalse(rrab_m.is_cosmetic_defect)
        self.assertGreater(rrab_m.v2_score, 50.0)


class DiscoverV2WorkerAndUiTest(unittest.TestCase):
    _app: QApplication | None = None

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def test_discover_worker_real_adu_filtering_positional_vsx_exclusion_and_gaia_extension(self) -> None:
        t0 = datetime(2025, 4, 1, tzinfo=UTC)
        source_files: list[FileScanResult] = []
        solved_results: list[tuple[FileScanResult, PlateSolveResult]] = []
        for i in range(6):
            fpath = Path(f"seq-{i:03d}.fits")
            sf = FileScanResult(
                path=fpath,
                object_folder="FieldX",
                metadata=ObservationMetadata(
                    date_obs=t0 + timedelta(minutes=5 * i),
                    filter_name="L",
                    exposure_seconds=30.0,
                    width=2000,
                    height=2000,
                    object_name="FieldX",
                ),
                wcs_status=WcsStatus.SOLVED,
            )
            source_files.append(sf)
            solved_results.append(
                (
                    sf,
                    PlateSolveResult(
                        source_path=fpath,
                        status=WcsStatus.SOLVED,
                        solved_field=SolvedField(
                            center_ra_deg=150.0,
                            center_dec_deg=35.0,
                            radius_deg=0.5,
                            width=2000,
                            height=2000,
                            wcs_path=Path(f"seq-{i:03d}.wcs"),
                        ),
                    ),
                )
            )

        # Initial catalog (G <= 16): 4 refs, 2 ideal stars, 1 possible, 1 below-limit, 1 known VSX matched by sky position
        refs = [CatalogStar("gaia", f"ref-{i}", f"Ref {i}", 150.0 + i * 0.05, 35.0, 12.0 + i * 0.2, False) for i in range(4)]
        ideal_star = CatalogStar("gaia", "cand-ideal", "Ideal Star", 150.25, 35.05, 12.3, False)
        poss_star = CatalogStar("gaia", "cand-poss", "Possible Star", 150.30, 35.05, 14.5, False)
        below_star = CatalogStar("gaia", "cand-below", "Below Star", 150.35, 35.05, 17.8, False)
        known_gaia_dup = CatalogStar("gaia", "gaia-known-dup", "Dup Star", 150.40, 35.10, 12.4, False)
        known_vsx = CatalogStar("vsx", "vsx-oid-999", "Known Var", 150.40 + 1.0 / 3600.0, 35.10, 12.4, True)
        # Additional deeper star returned only when gaia_max_magnitude > 16.0
        deep_ext_star = CatalogStar("gaia", "cand-deep-ext", "Deep Extreme", 150.45, 35.15, 16.4, False)

        # Add extra locus stars so empirical G <-> log10(PAS) fit cleanly predicts Extreme limit > 16.5
        locus_stars = [
            CatalogStar("gaia", f"locus-{i}", f"Locus {i}", 150.0 + i * 0.03, 35.20, float(m), False)
            for i, m in enumerate(np.linspace(11.5, 15.8, 8))
        ]
        base_catalog = SimpleNamespace(
            gaia_stars=[*refs, ideal_star, poss_star, below_star, known_gaia_dup, *locus_stars],
            variable_stars=[known_vsx],
            exoplanets=[],
        )
        deeper_catalog = SimpleNamespace(
            gaia_stars=[*base_catalog.gaia_stars, deep_ext_star],
            variable_stars=[known_vsx],
            exoplanets=[],
        )
        gaia_limits_queried: list[float | None] = []

        def _best_catalog(_svc: object, _solved: object, _prog: object, **kwargs: object) -> object:
            lim = kwargs.get("gaia_max_magnitude")
            gaia_limits_queried.append(None if lim is None else float(lim))
            if lim is not None and float(lim) > 16.0:
                return deeper_catalog
            return base_catalog

        pipeline = SimpleNamespace(
            _resolve_summary_fields=lambda files, settings, progress: solved_results,
            _best_field_catalog_for_solved_results=_best_catalog,
        )

        # Synthetic photometry following G = 22.0 - 2.5 * log10(PAS) with sky_std=20, sat=58000
        # -> Extreme limit (3.5 * 20 = 70 ADU) corresponds to G = 22.0 - 2.5*log10(70) = 17.39 > 16.15!
        def _measure_side_effect(
            source_path: Path,
            scan_result: FileScanResult,
            wcs_path: Path,
            variable_stars: list[CatalogStar],
            reference_stars: list[CatalogStar],
            **_kwargs: object,
        ) -> list[PhotometryMeasurement]:
            entries = list(reference_stars) if reference_stars else list(variable_stars)
            is_ref = bool(reference_stars)
            frame_idx = int(source_path.stem.split("-")[-1])
            rows: list[PhotometryMeasurement] = []
            for e in entries:
                mag = float(e.magnitude) if e.magnitude is not None else 13.0
                if e.source_id == "cand-below":
                    pas = 20.0  # 1 sigma -> below limit
                    snr = 0.8
                elif e.source_id == "cand-poss":
                    pas = 220.0  # 11 sigma -> Possible
                    snr = 6.0
                elif e.source_id == "cand-deep-ext":
                    pas = 95.0  # 4.75 sigma -> Extreme End
                    snr = 3.0
                else:
                    pas = 10.0 ** ((22.0 - mag) / 2.5)
                    snr = max(2.5, (pas / 20.0) * 1.2)
                flux = max(50.0, pas * 4.0)
                rows.append(
                    PhotometryMeasurement(
                        source_id=e.source_id,
                        source_name=e.name,
                        catalog=e.catalog,
                        object_name="FieldX",
                        file_path=source_path,
                        observation_time=scan_result.metadata.date_obs,
                        filter_name="L",
                        ra_deg=e.ra_deg,
                        dec_deg=e.dec_deg,
                        x=500.0,
                        y=500.0,
                        flux=flux,
                        flux_error=flux / max(snr, 1.0),
                        instrumental_magnitude=-2.5 * math.log10(flux),
                        differential_magnitude=None,
                        is_variable=not is_ref,
                        is_reference=is_ref,
                        snr=snr,
                        peak_pixel_value=500.0 + pas,
                        saturation_threshold=58000.0,
                        saturated_pixel_count=0,
                        is_saturated=False,
                        background_level=500.0,
                        background_scatter=20.0,
                        centroid_shift_pixels=0.1,
                    )
                )
            return rows

        settings = AppSettings.from_root(Path("."))
        settings.reference_star_max_magnitude = 16.0
        settings.nearby_reference_count = 3

        # Run 1: Ideal + Extreme enabled -> should extend Gaia depth, include cand-deep-ext & cand-ideal,
        # exclude cand-poss (Possible not selected), cand-below (Below limit), and gaia-known-dup (known VSX at 1").
        completed: list[DiscoverBatchResult] = []
        failures: list[str] = []
        worker = DiscoverSourcesWorker(
            report_token=101,
            pipeline=pipeline,
            source_files=source_files,
            settings=settings,
            object_name="FieldX",
            fit_config=None,
            y_axis_mode="differential_magnitude",
            period_method="ls",
            period_convention="standard",
            adu_tiers=(DISCOVER_TIER_IDEAL, DISCOVER_TIER_EXTREME),
            demote_flagged_artifacts=True,
            extend_gaia_for_extreme=True,
        )
        worker.discovery_completed.connect(completed.append)
        worker.discovery_failed.connect(failures.append)
        with (
            patch("photometry_app.ui.workers.select_reference_stars", return_value=refs),
            patch(
                "photometry_app.ui.workers.resolve_aperture_profile",
                return_value=SimpleNamespace(
                    aperture_radius=4.0,
                    annulus_inner_radius=8.0,
                    annulus_outer_radius=12.0,
                    fwhm_pixels=2.2,
                    note=None,
                ),
            ),
            patch("photometry_app.ui.workers.measure_targets", side_effect=_measure_side_effect),
        ):
            worker.run()

        self.assertEqual(failures, [])
        self.assertEqual(len(completed), 1)
        result = completed[0]
        self.assertFalse(result.cancelled)
        found_ids = {item.entry.source_id for item in result.source_results}
        self.assertNotIn("gaia-known-dup", found_ids)
        self.assertNotIn("cand-below", found_ids)
        self.assertNotIn("cand-poss", found_ids)
        self.assertIn("cand-ideal", found_ids)
        self.assertIn("cand-deep-ext", found_ids)
        # Seed reference stars in Ideal tier are also evaluated via leave-one-out without being skipped
        self.assertIn("ref-0", found_ids)
        # Confirm deeper Gaia catalog was queried (> 16.0)
        self.assertTrue(any(lim is not None and lim > 16.0 for lim in gaia_limits_queried))
        # Confirm ADU tier labels were populated
        deep_item = next(item for item in result.source_results if item.entry.source_id == "cand-deep-ext")
        self.assertEqual(deep_item.entry.metadata.get("discover_adu_tier"), DISCOVER_TIER_EXTREME)
        self.assertEqual(deep_item.entry.metadata.get("discover_adu_tier_label"), "Extreme End")

    def test_main_window_discover_v2_badges_and_completion_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir)
            config_path = state_dir / "settings.json"
            state_path = state_dir / "state.json"
            training_db_path = state_dir / "training.sqlite3"
            config_path.write_text(
                json.dumps({"default_settings": {"show_mode_launcher_on_startup": False}}),
                encoding="utf-8",
            )
            state_path.write_text("{}", encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "CITIZEN_PHOTOMETRY_CONFIG_PATH": str(config_path),
                    "CITIZEN_PHOTOMETRY_STATE_PATH": str(state_path),
                    "CITIZEN_PHOTOMETRY_TRAINING_DB": str(training_db_path),
                },
            ):
                window = MainWindow()
            try:
                ideal_entry = CatalogStar(
                    "gaia",
                    "cand-1",
                    "Discover 1",
                    10.0,
                    20.0,
                    12.0,
                    True,
                    metadata={
                        "discover_candidate": True,
                        "discover_type": "raw light curve",
                        "discover_adu_tier": DISCOVER_TIER_IDEAL,
                        "discover_adu_tier_label": "Ideal",
                    },
                )
                blended_entry = replace(
                    ideal_entry,
                    source_id="cand-2",
                    metadata={
                        **ideal_entry.metadata,
                        "discover_adu_tier_label": "Possible",
                        "discover_is_blended": True,
                    },
                )
                defect_entry = replace(
                    ideal_entry,
                    source_id="cand-3",
                    metadata={
                        **ideal_entry.metadata,
                        "discover_adu_tier_label": "Extreme End",
                        "discover_is_cosmetic_defect": True,
                    },
                )
                legacy_entry = CatalogStar(
                    "gaia",
                    "cand-legacy",
                    "Discover Legacy",
                    10.0,
                    20.0,
                    12.0,
                    True,
                    metadata={"discover_candidate": True, "discover_type": "raw light curve"},
                )

                self.assertEqual(window._source_type_label(ideal_entry), "Ideal")
                self.assertEqual(window._source_type_label(blended_entry), "Possible · Blended")
                self.assertEqual(window._source_type_label(defect_entry), "Extreme End · Pixel defect")
                self.assertEqual(window._source_type_label(legacy_entry), "raw light curve")

                # Verify _apply_differential_discover_run_options stores V2 options
                opts = _DifferentialDiscoverRunOptions(
                    adu_tiers=(DISCOVER_TIER_IDEAL, DISCOVER_TIER_EXTREME),
                    demote_flagged_artifacts=False,
                    extend_gaia_for_extreme=False,
                )
                window._apply_differential_discover_run_options(opts)
                self.assertEqual(window._discover_adu_tiers, (DISCOVER_TIER_IDEAL, DISCOVER_TIER_EXTREME))
                self.assertFalse(window._discover_demote_flagged_artifacts)
                self.assertFalse(window._discover_extend_gaia_for_extreme)

                # Verify _handle_discover_sources_completed overwrites provisional streamed score with final V2 score
                t0 = datetime(2025, 4, 1, tzinfo=UTC)
                m0 = _make_measurement(source_id="cand-1", frame_idx=0, t0=t0, dm=0.01, dm_err=0.005)
                provisional_series = _make_series("cand-1", [m0], candidate_score=12.0)
                final_series = _make_series("cand-1", [m0], candidate_score=88.5)
                report = ProcessingReport(
                    object_name="TestField",
                    files_processed=1,
                    solved_files=1,
                    field_catalog=FieldCatalog(
                        center_ra_deg=10.0,
                        center_dec_deg=20.0,
                        radius_deg=0.5,
                        gaia_stars=[ideal_entry],
                        variable_stars=[replace(ideal_entry, metadata={"discover_candidate": True, "discover_type": "raw light curve"})],
                    ),
                    measurements=[m0],
                    light_curves=[provisional_series],
                )
                window._current_processing_report = report

                final_result = DiscoverSourceResult(
                    entry=ideal_entry,
                    best_measurements=[m0],
                    best_series=final_series,
                    best_period_result=None,
                    total_combination_count=1,
                    evaluated_combination_count=1,
                    valid_point_count=1,
                    excluded_point_count=0,
                    median_comparison_scatter=0.005,
                    sampled_search=False,
                )
                with patch.object(window, "_flush_pending_discover_ui_updates", return_value=True):
                    window._handle_discover_sources_completed(
                        DiscoverBatchResult(
                            report_token=id(report),
                            source_results=[final_result],
                            tested_candidate_count=1,
                            retained_candidate_count=1,
                            reference_star_count=4,
                            total_candidate_count=1,
                            cancelled=False,
                        )
                    )
                updated_series = next(s for s in report.light_curves if s.source_id == "cand-1")
                self.assertAlmostEqual(updated_series.candidate_score, 88.5)
                updated_entry = next(e for e in report.field_catalog.variable_stars if e.source_id == "cand-1")
                self.assertEqual(updated_entry.metadata.get("discover_adu_tier_label"), "Ideal")
            finally:
                window.close()


class DiscoverV3RegressionTest(unittest.TestCase):
    def test_detect_blended_stars_subtracts_rigid_wcs_centroid_offset(self) -> None:
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        stars: list[CatalogStar] = []
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        # 18 clean isolated stars sharing a uniform 1.45 px global WCS offset (like AE UMa)
        for i in range(18):
            sid = f"iso-{i}"
            stars.append(CatalogStar("gaia", sid, sid, 120.0 + i * 0.05, 40.0, 12.5, False))
            meas_by_star[sid] = [
                _make_measurement(source_id=sid, frame_idx=0, t0=t0, snr=45.0, shift_px=1.45)
            ]
        # 1 star with genuine centroid pull (+1.70 px excess above the 1.45 px field offset -> 3.15 px)
        stars.append(CatalogStar("gaia", "pulled", "Pulled", 121.0, 40.2, 12.5, False))
        meas_by_star["pulled"] = [
            _make_measurement(source_id="pulled", frame_idx=0, t0=t0, snr=45.0, shift_px=3.15)
        ]

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=2.0, fwhm_pixels=2.0)
        blended = detect_blended_stars(stars, stars, cal, aperture_radius_px=3.0, pixel_scale_arcsec=2.0)
        for i in range(18):
            self.assertNotIn(f"iso-{i}", blended)
        self.assertIn("pulled", blended)
        self.assertTrue(any("excess" in r.lower() for r in blended["pulled"]))

    def test_series_linearized_values_have_no_snr5_zero_point_step(self) -> None:
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        rows: list[PhotometryMeasurement] = []
        # Constant star with flux/ref = 0.05 (-2.5*log10 = +3.25 mag) crossing SNR=5.0 repeatedly
        for f in range(40):
            snr_val = 4.2 if (f % 2 == 0) else 5.8
            m = _make_measurement(
                source_id="faint-const",
                frame_idx=f,
                t0=t0,
                flux=500.0,
                flux_error=100.0,
                dm=-2.5 * math.log10(500.0 / 10000.0),
                dm_err=0.22,
                snr=snr_val,
            )
            rows.append(replace(m, comparison_reference_flux=10000.0, comparison_reference_flux_error=50.0))

        _, y_arr, e_arr, _, _, _ = _series_linearized_values_and_errors(rows)
        self.assertEqual(y_arr.size, 40)
        # Previously jumped by +3.25 mag whenever SNR crossed 5.0; now seamlessly zero!
        self.assertLess(float(np.ptp(y_arr)), 1e-6)
        self.assertTrue(np.all(np.isfinite(e_arr) & (e_arr > 0)))

    def test_huber_weighting_rejects_corrupted_comp_and_flare_cooling_tail_preserved(self) -> None:
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        measurements: list[PhotometryMeasurement] = []
        for f in range(24):
            measurements.append(
                _make_measurement(
                    source_id="target",
                    frame_idx=f,
                    t0=t0,
                    flux=8000.0,
                    flux_error=80.0,
                    snr=2.4 if f == 3 else 40.0,
                    is_variable=True,
                    is_reference=False,
                )
            )
            for c in range(6):
                # Corrupt comparison 0 with a 3x cosmic-ray spike on frame 10!
                c_flux = 30000.0 if (c == 0 and f == 10) else 10000.0
                measurements.append(
                    _make_measurement(
                        source_id=f"ref-{c}",
                        frame_idx=f,
                        t0=t0,
                        flux=c_flux,
                        flux_error=80.0,
                        is_variable=False,
                        is_reference=True,
                    )
                )

        ivw_rows = apply_differential_photometry(
            measurements, nearby_reference_count=6, max_reference_weight=DISCOVER_MAX_COMP_WEIGHT, use_huber_weighting=False
        )
        hub_rows = apply_differential_photometry(
            measurements, nearby_reference_count=6, max_reference_weight=DISCOVER_MAX_COMP_WEIGHT, use_huber_weighting=True
        )
        ivw_t = [r for r in ivw_rows if r.source_id == "target"]
        hub_t = [r for r in hub_rows if r.source_id == "target"]
        ivw_jump = abs(float(ivw_t[10].differential_magnitude) - float(ivw_t[9].differential_magnitude))
        hub_jump = abs(float(hub_t[10].differential_magnitude) - float(hub_t[9].differential_magnitude))
        self.assertGreater(ivw_jump, 0.20)
        self.assertLess(hub_jump, 0.05)

        # Verify exclusion_snr=1.5 retains Extreme-End frame (SNR=2.4) & preserves fast-rise cooling-tail flare!
        flare_rows: list[PhotometryMeasurement] = []
        for f in range(24):
            dm_val = 0.0
            if f == 12:
                dm_val = -0.40  # Sharp brightening peak
            elif f == 13:
                dm_val = -0.18  # Exponential cooling tail
            elif f == 14:
                dm_val = -0.07
            flare_rows.append(
                replace(
                    _make_measurement(
                        source_id="flare-star",
                        frame_idx=f,
                        t0=t0,
                        cadence_s=120.0,
                        dm=dm_val,
                        dm_err=0.015,
                        snr=2.4 if f == 3 else 40.0,
                    ),
                    target_outlier_filter=True,
                )
            )
        qa_rows = apply_measurement_quality_analysis(flare_rows, exclusion_snr=1.5)
        self.assertFalse(qa_rows[3].excluded_from_analysis)   # Extreme-End SNR=2.4 retained!
        self.assertFalse(qa_rows[12].excluded_from_analysis)  # Fast-rise flare peak preserved!

    def test_discover_v3_single_eclipse_cosmic_ray_and_defocused_hotpix_vetting(self) -> None:
        rng = np.random.default_rng(31415)
        t0 = datetime(2025, 3, 1, tzinfo=UTC)
        n_frames = 140
        cadence_s = 120.0
        frame_keys = [str(Path(f"frame-{i:04d}.fits")) for i in range(n_frames)]
        flip_sides = detect_meridian_flip_sides(frame_keys, {k: (15.0 if i < 70 else 195.0) for i, k in enumerate(frame_keys)})

        stars: list[CatalogStar] = []
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        cands: list[tuple[CatalogStar, list[PhotometryMeasurement], LightCurveSeries]] = []

        def _add(sid: str, mag: float, pas: float, snr: float, noise: float, sig: np.ndarray, *, pk_arr=None, fl_arr=None):
            e = CatalogStar("gaia", sid, sid, 120.0 + len(stars) * 0.02, 40.0, mag, True)
            stars.append(e)
            dm = sig + rng.normal(0.0, noise, size=n_frames)
            rows = []
            for f in range(n_frames):
                fl = float(fl_arr[f]) if fl_arr is not None else max(100.0, pas * 3.0)
                pk = float(pk_arr[f]) if pk_arr is not None else 500.0 + pas
                rows.append(
                    _make_measurement(
                        source_id=sid, frame_idx=f, t0=t0, cadence_s=cadence_s,
                        flux=fl, flux_error=fl / max(snr, 1.0), dm=float(dm[f]), dm_err=noise,
                        peak=pk, bg=500.0, bg_std=15.0, snr=snr, ra_deg=e.ra_deg, dec_deg=e.dec_deg,
                    )
                )
            meas_by_star[sid] = rows
            cands.append((e, rows, _make_series(sid, rows)))

        for k in range(24):
            _add(f"const-{k}", 12.2 + 0.03 * k, 6000.0, 45.0, 0.012, np.zeros(n_frames))

        # 1. Single-eclipse detached EA on Side 1 ONLY with normal PSF concentration -> MUST be rescued (NOT 1side_flip killed!)
        ea_sig = np.zeros(n_frames)
        ea_sig[95:113] = 0.28 * np.sin(np.linspace(0.0, math.pi, 18))
        ea_fl = 18000.0 * (10.0 ** (-0.4 * ea_sig))
        ea_pk = 500.0 + 6000.0 * (10.0 ** (-0.4 * ea_sig))  # Normal PSF: conc = const!
        _add("ea-single-eclipse", 12.3, 6000.0, 45.0, 0.012, ea_sig, pk_arr=ea_pk, fl_arr=ea_fl)

        # 2. Clean constant star hit by 4 isolated 1-frame cosmic rays -> masked at frame level, NOT demoted!
        cr_sig = np.zeros(n_frames)
        cr_fl = np.full(n_frames, 18000.0)
        cr_pk = np.full(n_frames, 6500.0)
        for cf in (20, 50, 85, 120):
            cr_sig[cf] = -0.35
            cr_fl[cf] = 18000.0 * 1.38
            cr_pk[cf] = 500.0 + 6000.0 * 3.1  # conc spikes > 2.2x on isolated single frame!
        _add("const-with-4-crs", 12.3, 6000.0, 45.0, 0.012, cr_sig, pk_arr=cr_pk, fl_arr=cr_fl)

        # 3. Persistent hot-pixel crossing (12 contiguous frames brightened + sharp conc jump -> MUST be demoted!)
        hot_sig = np.zeros(n_frames)
        hot_sig[90:102] = -0.22
        hot_fl = 18000.0 * (10.0 ** (-0.4 * hot_sig))
        hot_pk = np.full(n_frames, 6500.0)
        hot_pk[90:102] = 500.0 + 6000.0 * 1.95
        _add("hot-pixel-star", 12.3, 6000.0, 45.0, 0.012, hot_sig, pk_arr=hot_pk, fl_arr=hot_fl)

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=2.0, fwhm_pixels=1.8)
        res = score_discover_candidates_v3(cands, cal, {}, frame_flip_sides=flip_sides, a_eff_field=3.0, demote_flagged_artifacts=True)

        ea_m = res[("ea-single-eclipse", "L")]
        self.assertFalse(ea_m.is_cosmetic_defect)
        self.assertIsNotNone(ea_m.single_dip_snr)
        assert ea_m.single_dip_snr is not None
        self.assertGreater(ea_m.single_dip_snr, 8.0)
        self.assertGreater(ea_m.v2_score, 65.0)

        cr_m = res[("const-with-4-crs", "L")]
        self.assertFalse(cr_m.is_cosmetic_defect)
        self.assertLess(cr_m.v2_score, 35.0)

        hot_m = res[("hot-pixel-star", "L")]
        self.assertTrue(hot_m.is_cosmetic_defect)
        self.assertLessEqual(hot_m.v2_score, 15.0)

        # 4. Defocused PSF (A_eff = 32): hot pixel MUST be caught, while bright variable with gentle focus drift is NOT!
        res_defoc = score_discover_candidates_v3(cands, cal, {}, frame_flip_sides=flip_sides, a_eff_field=32.0, demote_flagged_artifacts=True)
        self.assertTrue(res_defoc[("hot-pixel-star", "L")].is_cosmetic_defect)
        self.assertFalse(res_defoc[("ea-single-eclipse", "L")].is_cosmetic_defect)

    def test_discover_v3_a6_multinight_full_moon_no_double_counting(self) -> None:
        """Multi-night New-Moon + opaque-cloud + Full-Moon sky jumps must not double-count sky_std in A6."""
        rng = np.random.default_rng(2026)
        t0 = datetime(2025, 6, 8, tzinfo=UTC)
        n_frames = 60
        cadence_s = 600.0
        # Frames 0..35: dark moon (bg_std=5), 36..45: opaque cloud (5% flux), 46..59: full moon (bg_std=20 -> 4x error!)
        is_cloud = np.zeros(n_frames, dtype=bool)
        is_cloud[36:46] = True
        is_moon = np.zeros(n_frames, dtype=bool)
        is_moon[46:] = True

        stars: list[CatalogStar] = []
        meas_by_star: dict[str, list[PhotometryMeasurement]] = {}
        cands: list[tuple[CatalogStar, list[PhotometryMeasurement], LightCurveSeries]] = []

        def _add_star(sid: str, mag: float, pas: float, base_err: float, amp: float, period_d: float) -> None:
            e = CatalogStar("gaia", sid, sid, 229.6 + len(stars) * 0.015, 2.08, mag, True)
            stars.append(e)
            t_days = np.arange(n_frames, dtype=float) * (cadence_s / 86400.0)
            sig = amp * np.sin(2.0 * math.pi * t_days / period_d) if amp > 0 else np.zeros(n_frames)
            rows = []
            for f in range(n_frames):
                bg_std = 20.0 if is_moon[f] else 5.0
                # Reported photometric error already scales with sky_std for sky-limited faint stars!
                err_f = base_err * (3.5 if is_moon[f] else 1.0)
                fl_scale = 0.04 if is_cloud[f] else 1.0
                dm_val = float(sig[f] + rng.normal(0.0, err_f * (4.0 if is_cloud[f] else 1.0)))
                fl = max(10.0, pas * 4.0 * fl_scale * (10.0 ** (-0.4 * sig[f])))
                rows.append(
                    _make_measurement(
                        source_id=sid, frame_idx=f, t0=t0, cadence_s=cadence_s,
                        flux=fl, flux_error=max(1.0, fl * err_f), dm=dm_val, dm_err=err_f,
                        peak=50.0 + pas * fl_scale, bg=50.0 if not is_moon[f] else 680.0,
                        bg_std=bg_std, snr=max(2.0, 1.0 / max(err_f, 1e-3)), ra_deg=e.ra_deg, dec_deg=e.dec_deg,
                    )
                )
            meas_by_star[sid] = rows
            cands.append((e, rows, _make_series(sid, rows)))

        # 24 constant faint stars + 2 bright constant peers + 2 bright RR Lyrae (P=0.52d, 0.36d)
        for k in range(24):
            _add_star(f"faint-const-{k}", 17.8 + 0.02 * k, 400.0, 0.025, 0.0, 0.5)
        for k in range(6):
            _add_star(f"bright-const-{k}", 15.1 + 0.02 * k, 5000.0, 0.008, 0.0, 0.5)
        _add_star("rrab-1", 15.1, 5000.0, 0.008, 0.32, 0.52)
        _add_star("rrc-1", 15.2, 4800.0, 0.008, 0.18, 0.36)

        cal = calibrate_field_adu_tiers(meas_by_star, stars, pixel_scale_arcsec=0.26, fwhm_pixels=2.5)
        res = score_discover_candidates_v3(cands, cal, {}, a_eff_field=18.0, demote_flagged_artifacts=True)

        const_scores = [res[(f"faint-const-{k}", "L")].v2_score for k in range(24)] + [
            res[(f"bright-const-{k}", "L")].v2_score for k in range(6)
        ]
        rrab_sc = res[("rrab-1", "L")].v2_score
        rrc_sc = res[("rrc-1", "L")].v2_score
        self.assertGreater(rrab_sc, max(const_scores))
        self.assertGreater(rrc_sc, max(const_scores))
        self.assertGreater(rrab_sc, 55.0)
        self.assertGreater(rrc_sc, 55.0)


if __name__ == "__main__":
    unittest.main()
