"""Comprehensive unit test suite for CAst v2 O-C R&D engine."""

from __future__ import annotations

import math
import unittest

import numpy as np

from photometry_app.core.barycentric_time import (
    BTJD_OFFSET,
    GAIA_TCB_EPOCH_OFFSET,
    MJD_OFFSET,
    bjd_tdb_minus_hjd_utc_seconds,
    gaia_epoch_to_bjd_tdb,
    gaia_tcb_to_bjd_tdb,
    hjd_utc_to_bjd_tdb,
    jd_utc_to_bjd_tdb,
    mjd_utc_to_bjd_tdb,
    standardize_times_to_bjd_tdb,
)
from photometry_app.core.oc_injection import (
    VARIABLE_CLASSES,
    OcSignalSpec,
    generate_stress_double_mode_pulsator,
    generate_stress_extreme_thermal_pulse_mira,
    generate_stress_multiyear_gap_archive,
    generate_stress_phase_gapped_rrab,
    generate_stress_sawtooth_single_night_hads,
    generate_stress_tess_20s_low_snr_transit,
    generate_stress_unmarked_secondaries,
    match_true_timing,
    simulate_variable_star_lightcurve,
)
from photometry_app.core.oc_methods import (
    build_master_template,
    compute_red_noise_beta,
    estimate_adaptive_poly,
    estimate_asymmetric_pulsator,
    estimate_hybrid_cast_v2,
    estimate_kwee_van_woerden,
    estimate_kwee_van_woerden_deeg2021,
    estimate_legacy_quadratic,
    estimate_mikulasek,
    estimate_template_phase_shift,
    extract_timings_from_lightcurve,
    extract_timings_two_pass,
    prewhiten_secondary_modes,
)
from photometry_app.core.oc_models import (
    DAYS_PER_JULIAN_YEAR,
    compute_applegate_lanza_diagnostics,
    compute_wwz_period_track,
    fit_and_select_oc_models,
    fit_apsidal_motion_oc,
    fit_ltte_keplerian_oc,
    fit_piecewise_jump_oc,
    fit_quadratic_oc,
    gimenez_bastero_apsidal_delay,
    irwin_ltte_delay,
    resolve_half_cycle_alias,
    solve_kepler,
    third_body_mass_function,
    unwrap_mira_wwz_epochs,
    unwrap_oc_epochs,
)


class BarycentricTimeTest(unittest.TestCase):
    def test_eastman2010_bjd_minus_hjd_offset(self) -> None:
        # Post-2017 epochs: TT-UTC = 69.184 s, plus +/- up to ~4 s barycentric Jupiter/Saturn offset
        hjds = np.linspace(2458000.0, 2462380.0, 120)  # ~12 yr (full Jupiter orbit)
        deltas_s = bjd_tdb_minus_hjd_utc_seconds(hjds, ra_deg=270.0, dec_deg=0.0)
        self.assertEqual(deltas_s.shape, hjds.shape)
        self.assertGreater(float(np.min(deltas_s)), 64.5)
        self.assertLess(float(np.max(deltas_s)), 74.0)
        # Barycentric oscillation around ~69.184 s should be 1.5 - 4.5 s peak-to-peak half-amp
        osc_half = 0.5 * float(np.max(deltas_s) - np.min(deltas_s))
        self.assertGreater(osc_half, 1.5)
        self.assertLess(osc_half, 5.0)

    def test_scalar_array_nan_and_bases(self) -> None:
        jd_val = 2460100.25
        bjd_s = jd_utc_to_bjd_tdb(jd_val, 185.0, 22.0)
        self.assertIsInstance(bjd_s, float)
        bjd_mjd = mjd_utc_to_bjd_tdb(jd_val - MJD_OFFSET, 185.0, 22.0)
        self.assertAlmostEqual(float(bjd_s), float(bjd_mjd), places=10)

        arr = np.array([jd_val, np.nan, jd_val + 10.0])
        out = standardize_times_to_bjd_tdb(arr, "JD UTC", 185.0, 22.0)
        self.assertIsInstance(out, np.ndarray)
        self.assertTrue(np.isnan(out[1]))
        self.assertAlmostEqual(float(out[0]), float(bjd_s), places=10)

        btjd_in = 3100.5
        self.assertAlmostEqual(
            float(standardize_times_to_bjd_tdb(btjd_in, "BTJD", 185.0, 22.0)),
            btjd_in + BTJD_OFFSET,
            places=10,
        )
        # Round-trip HJD_UTC vs JD_UTC consistency: converting HJD_UTC should be within ~65-75s of HJD_UTC
        hjd_bjd = float(hjd_utc_to_bjd_tdb(jd_val, 185.0, 22.0))
        self.assertGreater((hjd_bjd - jd_val) * 86400.0, 64.0)
        self.assertLess((hjd_bjd - jd_val) * 86400.0, 75.0)

        with self.assertRaises(ValueError):
            standardize_times_to_bjd_tdb(jd_val, "unspecified", 185.0, 22.0)

    def test_gaia_tcb_to_bjd_tdb_and_offsets(self) -> None:
        # Gaia DR3 epoch (~2016: JD 2457500 -> -19.23 s; ~2025: JD 2460700 -> -23.52 s)
        t_2016 = 2457500.0
        t_2025 = 2460700.0
        b_2016 = float(gaia_tcb_to_bjd_tdb(t_2016))
        b_2025 = float(gaia_tcb_to_bjd_tdb(t_2025))
        self.assertAlmostEqual((b_2016 - t_2016) * 86400.0, -19.231, delta=0.05)
        self.assertAlmostEqual((b_2025 - t_2025) * 86400.0, -23.518, delta=0.05)
        # Gaia J2010.0 offset helper matches full BJD_TCB
        gaia_off = t_2016 - GAIA_TCB_EPOCH_OFFSET
        self.assertAlmostEqual(float(gaia_epoch_to_bjd_tdb(gaia_off)), b_2016, places=10)
        # standardize_times_to_bjd_tdb auto-detects Gaia J2010.0 offsets and handles HMJD UTC
        self.assertAlmostEqual(float(standardize_times_to_bjd_tdb(gaia_off, "GAIA BJD TCB", 180.0, 0.0)), b_2016, places=10)
        self.assertAlmostEqual(float(standardize_times_to_bjd_tdb(t_2016, "BJD TCB", 180.0, 0.0)), b_2016, places=10)
        hmjd_bjd = float(standardize_times_to_bjd_tdb(2460100.25 - MJD_OFFSET, "HMJD UTC", 185.0, 22.0))
        self.assertAlmostEqual(hmjd_bjd, float(hjd_utc_to_bjd_tdb(2460100.25, 185.0, 22.0)), places=10)


class OcMethodsTest(unittest.TestCase):
    def test_all_seven_methods_on_ea_eclipse_and_outliers(self) -> None:
        lc = simulate_variable_star_lightcurve(
            "EA_detached",
            "tess_2min",
            OcSignalSpec("null_red_spot_blazhko"),
            span_days=25.0,
            outlier_frac=0.03,
            include_red_noise=True,
            seed=101,
        )
        tpl = build_master_template(lc.times_bjd, lc.mags, lc.mag_errs, period=lc.period_days, t0_ref=lc.t0_bjd, kind="minimum")
        self.assertEqual(tpl.mode, "bspline")  # narrow EA eclipse auto-selects adaptive P-spline!

        t_true = float(lc.true_primary_times[3])
        hw = 0.14 * lc.period_days
        mask = np.abs(lc.times_bjd - t_true) <= hw
        ts, ys, es = lc.times_bjd[mask], lc.mags[mask], lc.mag_errs[mask]

        for fn_name, fn in [
            ("legacy_quadratic", lambda: estimate_legacy_quadratic(ts, ys, es, kind="minimum", period=lc.period_days)),
            ("kwee_van_woerden", lambda: estimate_kwee_van_woerden(ts, ys, es, kind="minimum", period=lc.period_days, calibrate_bootstrap=True, n_bootstrap=20)),
            ("adaptive_poly", lambda: estimate_adaptive_poly(ts, ys, es, kind="minimum", period=lc.period_days)),
            ("mikulasek", lambda: estimate_mikulasek(ts, ys, es, kind="minimum", period=lc.period_days)),
            ("template_phase_shift", lambda: estimate_template_phase_shift(ts, ys, es, template=tpl, kind="minimum", t_init=t_true)),
            ("hybrid_cast_v2", lambda: estimate_hybrid_cast_v2(ts, ys, es, template=tpl, kind="minimum", t_init=t_true)),
        ]:
            est = fn()
            self.assertEqual(est.method, fn_name)
            self.assertTrue(math.isfinite(est.t_bjd))
            self.assertGreater(est.t_err, 0.0)
            self.assertGreaterEqual(est.red_noise_beta, 1.0)
            if fn_name in {"mikulasek", "template_phase_shift", "hybrid_cast_v2"}:
                self.assertLess(abs(est.t_bjd - t_true) * 86400.0, 60.0, msg=f"{fn_name} missed EA eclipse by too much")
            elif fn_name != "legacy_quadratic":
                self.assertLess(abs(est.t_bjd - t_true) * 86400.0, 180.0, msg=f"{fn_name} missed EA eclipse by too much")

    def test_mikulasek_and_hybrid_on_flat_bottom_hot_jupiter_transit(self) -> None:
        lc = simulate_variable_star_lightcurve(
            "HotJupiter_transit",
            "tess_2min",
            OcSignalSpec("null_clean"),
            span_days=24.0,
            outlier_frac=0.0,
            include_red_noise=False,
            seed=202,
        )
        tpl = build_master_template(lc.times_bjd, lc.mags, lc.mag_errs, period=lc.period_days, t0_ref=lc.t0_bjd, kind="minimum")
        t_true = float(lc.true_primary_times[4])
        mask = np.abs(lc.times_bjd - t_true) <= 0.12 * lc.period_days
        est_leg = estimate_legacy_quadratic(lc.times_bjd[mask], lc.mags[mask], lc.mag_errs[mask], kind="minimum", period=lc.period_days)
        est_mik = estimate_mikulasek(lc.times_bjd[mask], lc.mags[mask], lc.mag_errs[mask], kind="minimum", period=lc.period_days)
        est_hyb = estimate_hybrid_cast_v2(lc.times_bjd[mask], lc.mags[mask], lc.mag_errs[mask], template=tpl, kind="minimum", t_init=t_true)
        self.assertIn("flat_bottom_detected", est_mik.quality_flags)
        self.assertLess(abs(est_mik.t_bjd - t_true) * 86400.0, 120.0)
        self.assertLess(abs(est_hyb.t_bjd - t_true) * 86400.0, 120.0)
        # Hybrid should be much tighter than 5-point legacy on flat-bottom transit!
        self.assertLess(abs(est_hyb.t_bjd - t_true), abs(est_leg.t_bjd - t_true) + 0.002)

    def test_asymmetric_pulsator_on_blazhko_rrab(self) -> None:
        lc = simulate_variable_star_lightcurve(
            "RRab_blazhko",
            "tess_2min",
            OcSignalSpec("null_red_spot_blazhko"),
            span_days=20.0,
            outlier_frac=0.03,
            include_red_noise=True,
            seed=303,
        )
        timings_asym = extract_timings_from_lightcurve(
            lc.times_bjd, lc.mags, lc.mag_errs, period=lc.period_days, t0_init=lc.t0_bjd, kind="maximum", method="asymmetric_pulsator"
        )
        self.assertGreaterEqual(len(timings_asym), 15)
        errs_s = np.array([abs(match_true_timing(e.t_bjd, lc.true_primary_times, lc.period_days)[1]) * 86400.0 for e in timings_asym])
        self.assertLess(float(np.median(errs_s)), 120.0)

    def test_sparse_multiband_survey_chunking(self) -> None:
        lc = simulate_variable_star_lightcurve(
            "EB_semidetached",
            "sparse_survey",
            OcSignalSpec("quadratic_dpdt", {"Q_days_per_cycle2": 1.2e-8}),
            span_days=2555.0,
            outlier_frac=0.03,
            seed=404,
        )
        timings = extract_timings_from_lightcurve(
            lc.times_bjd,
            lc.mags,
            lc.mag_errs,
            period=lc.period_days,
            t0_init=lc.t0_bjd,
            kind="minimum",
            method="hybrid_cast_v2",
            bands=lc.bands,
        )
        self.assertGreaterEqual(len(timings), 5)
        self.assertTrue(all("sparse_chunk" in e.quality_flags for e in timings))
        errs_s = np.array([abs(match_true_timing(e.t_bjd, lc.true_primary_times, lc.period_days)[1]) * 86400.0 for e in timings])
        self.assertLess(float(np.median(errs_s)), 300.0)

    def test_red_noise_beta_white_vs_ar1(self) -> None:
        rng = np.random.default_rng(55)
        t = np.arange(0.0, 200.0) * (2.0 / 1440.0)
        white = rng.normal(0.0, 0.01, size=t.size)
        b_white = compute_red_noise_beta(t, white)
        self.assertLess(b_white, 1.35)

        ar = np.zeros_like(t)
        for i in range(1, t.size):
            ar[i] = 0.78 * ar[i - 1] + rng.normal(0.0, 0.01 * math.sqrt(1.0 - 0.78**2))
        b_red = compute_red_noise_beta(t, ar)
        self.assertGreater(b_red, 1.6)

    def test_phase_gapped_template_no_runge_explosion_and_deeg_kvw(self) -> None:
        # Targeted aavso_dense has ~70% unobserved phase gap — must NOT explode!
        lc = simulate_variable_star_lightcurve(
            "EA_detached",
            "aavso_dense",
            OcSignalSpec("null_red_spot_blazhko"),
            span_days=900.0,
            n_events_target=16,
            partial_eclipse_frac=0.35,
            seed=1050,
        )
        tpl = build_master_template(lc.times_bjd, lc.mags, lc.mag_errs, period=lc.period_days, t0_ref=lc.t0_bjd, kind="minimum")
        self.assertEqual(tpl.mode, "bspline")
        self.assertLess(tpl.amplitude, 2.0)  # was 3897.9 mag in Round 1!
        self.assertLess(abs(tpl.t0_ref - lc.t0_bjd) * 86400.0, 60.0)

        # Verify Deeg (2021) multi-fold KvW + Pribulla linear-transformed template work cleanly
        ts_deeg = extract_timings_from_lightcurve(
            lc.times_bjd, lc.mags, lc.mag_errs, period=lc.period_days, t0_init=lc.t0_bjd, kind="minimum", method="kwee_van_woerden_deeg2021"
        )
        self.assertGreaterEqual(len(ts_deeg), 12)
        errs_d = np.array([abs(match_true_timing(e.t_bjd, lc.true_primary_times, lc.period_days)[1]) * 86400.0 for e in ts_deeg])
        self.assertLess(float(np.median(errs_d)), 90.0)

    def test_two_pass_desmearing_on_strong_quadratic_drift(self) -> None:
        # Large quadratic drift (~0.25 P over 7 yr) smears 1-pass full-baseline template; 2-pass sharpens it!
        lc = simulate_variable_star_lightcurve(
            "EB_semidetached",
            "sparse_survey",
            OcSignalSpec("quadratic_dpdt", {"Q_days_per_cycle2": 2.8e-8}),
            span_days=2555.0,
            outlier_frac=0.03,
            seed=616,
        )
        timings, tpl2, diag = extract_timings_two_pass(
            lc.times_bjd,
            lc.mags,
            lc.mag_errs,
            period=lc.period_days,
            t0_init=lc.t0_bjd,
            kind="minimum",
            method="hybrid_cast_v2",
            bands=lc.bands,
        )
        self.assertTrue(diag["two_pass_applied"])
        self.assertIsNotNone(tpl2)
        self.assertGreaterEqual(len(timings), 8)
        errs_s = np.array([abs(match_true_timing(e.t_bjd, lc.true_primary_times, lc.period_days)[1]) * 86400.0 for e in timings])
        self.assertLess(float(np.median(errs_s)), 220.0)

    def test_round3_sawtooth_notpl_phase_gapped_rrab_and_20s_transit(self) -> None:
        # 1. Sawtooth HADS (DY Her analog) with template=None: zero-point bias < 15 s (was -298 s!)
        c5 = generate_stress_sawtooth_single_night_hads(305).payload
        errs_5 = []
        for n in c5["nights"]:
            est = estimate_asymmetric_pulsator(
                n["times"], n["mags"], n["errs"], template=None, kind="maximum", period=c5["period"], t_init=n["t_true"] + 0.002
            )
            errs_5.append((est.t_bjd - n["t_true"]) * 86400.0)
        self.assertLess(abs(float(np.median(errs_5))), 15.0)
        self.assertLess(float(np.median(np.abs(errs_5))), 35.0)

        # 2. Phase-gapped RRab (AAVSO RR Lyr [0.0, 0.45] empty gap) under explicit mode='bspline'
        c6 = generate_stress_phase_gapped_rrab(306).payload
        tpl6 = build_master_template(
            c6["train_times"], c6["train_mags"], c6["train_errs"], period=c6["period"], t0_ref=c6["t0_init"], kind="maximum", mode="bspline"
        )
        self.assertEqual(tpl6.mode, "fourier")  # forbids unregularized bspline on gapped pulsator!
        g6 = np.linspace(0.0, 1.0, 400, endpoint=False)
        self.assertLess(float(np.ptp(tpl6.eval_phase(g6))), 1.8 * float(np.ptp(c6["train_mags"])))
        ph_err = abs(((tpl6.phase_offset - c6["true_peak_phase"] + 0.5) % 1.0) - 0.5)
        self.assertLess(ph_err, 0.015)

        # 3. TESS 20-sec low-SNR flat-bottom transit (WASP-4 b analog, ~1,106 pts/transit, SNR/pt ~ 3)
        c4 = generate_stress_tess_20s_low_snr_transit(304).payload
        tpl4 = build_master_template(c4["times_bjd"], c4["mags"], c4["mag_errs"], period=c4["period"], t0_ref=c4["t0"], kind="minimum")
        for idx in (0, 3, 8):  # includes both symmetric and asymmetrically framed complete transits!
            w = c4["windows"][idx]
            em = estimate_mikulasek(w["times"], w["mags"], w["errs"], kind="minimum", period=c4["period"], t_init=w["t_true"] + 0.004)
            eh = estimate_hybrid_cast_v2(w["times"], w["mags"], w["errs"], template=tpl4, kind="minimum", period=c4["period"], t_init=w["t_true"] + 0.004)
            self.assertTrue(em.diagnostics.get("prebinned_lock", False))
            self.assertNotIn("boundary_clipped", em.quality_flags)
            self.assertNotIn("boundary_clipped", eh.quality_flags)
            self.assertLess(abs(eh.t_bjd - w["t_true"]) * 86400.0, 220.0)
            self.assertLess(eh.t_err * 86400.0, 300.0)

    def test_round3_prewhiten_secondary_modes_double_mode_hads(self) -> None:
        # AE UMa analog: double-mode HADS beating -> pre-whitening boosts timing precision > 10x
        c3 = generate_stress_double_mode_pulsator(303).payload
        pw = prewhiten_secondary_modes(c3["times_bjd"], c3["mags"], c3["mag_errs"], c3["f0"])
        self.assertGreaterEqual(pw.n_modes_removed, 2)
        self.assertLess(pw.rms_after, 0.15 * pw.rms_before)
        t_raw = extract_timings_from_lightcurve(
            c3["times_bjd"], c3["mags"], c3["mag_errs"], period=c3["period"], t0_init=c3["t0"], kind="maximum", method="hybrid_cast_v2", two_pass=False
        )
        t_cln = extract_timings_from_lightcurve(
            c3["times_bjd"], pw.mags_clean, c3["mag_errs"], period=c3["period"], t0_init=c3["t0"], kind="maximum", method="hybrid_cast_v2", two_pass=False
        )
        e_raw = np.array([abs(match_true_timing(x.t_bjd, c3["true_max_times"], c3["period"])[1]) * 86400.0 for x in t_raw])
        e_cln = np.array([abs(match_true_timing(x.t_bjd, c3["true_max_times"], c3["period"])[1]) * 86400.0 for x in t_cln])
        self.assertGreater(float(np.median(e_raw)) / max(float(np.median(e_cln)), 0.1), 10.0)

        # Single-mode pure light curve must NOT trigger false pre-whitening
        rng = np.random.default_rng(19)
        t_s = np.arange(0.0, 8.0, 4.0 / 1440.0)
        y_s = 11.0 - 0.20 * np.cos(2.0 * np.pi * c3["f0"] * t_s) + rng.normal(0.0, 0.005, size=t_s.size)
        pw_s = prewhiten_secondary_modes(t_s, y_s, np.full_like(y_s, 0.005), c3["f0"])
        self.assertEqual(pw_s.n_modes_removed, 0)

    def test_round3_independent_pri_sec_two_pass_apsidal_desmearing(self) -> None:
        sig = OcSignalSpec("apsidal_motion", {"e": 0.22, "omega0_rad": 0.7, "U_aps_yr": 20.0})
        lc = simulate_variable_star_lightcurve("EA_eccentric_apsidal", "sparse_survey", sig, span_days=2600.0, seed=707)
        sec_ph0 = 0.5 + (2.0 * 0.22 / math.pi) * math.cos(0.7)
        timings, _, diag = extract_timings_two_pass(
            lc.times_bjd,
            lc.mags,
            lc.mag_errs,
            period=lc.period_days,
            t0_init=lc.t0_bjd,
            kind="minimum",
            method="hybrid_cast_v2",
            bands=lc.bands,
            include_secondary=True,
            secondary_phase=sec_ph0,
        )
        n_pri = sum(1 for item in timings if "secondary" not in item.kind)
        n_sec = sum(1 for item in timings if "secondary" in item.kind)
        self.assertGreaterEqual(n_pri, 5)
        self.assertGreaterEqual(n_sec, 5)
        if diag.get("two_pass_applied"):
            self.assertIsNotNone(diag.get("pass2_secondary_template_rms"))


class OcModelsTest(unittest.TestCase):
    def test_kepler_solver_high_eccentricity(self) -> None:
        m = np.linspace(0.0, 2.0 * np.pi, 200)
        for ecc in (0.0, 0.3, 0.75, 0.92):
            ea = solve_kepler(m, ecc)
            resid = np.mod(ea - ecc * np.sin(ea) - m + np.pi, 2.0 * np.pi) - np.pi
            self.assertLess(float(np.max(np.abs(resid))), 1.0e-12)

    def test_unwrap_oc_epochs_exceeds_half_period_without_wrap(self) -> None:
        t0 = 2450000.0
        P = 0.50
        # Inject linear period drift accumulating +1.35 cycles (> 0.5 P!) over 2000 epochs
        true_eps = np.linspace(0, 2000, 45).astype(np.int64)
        dp_true = (1.35 * P) / 2000.0
        times = t0 + true_eps * (P + dp_true)
        unw = unwrap_oc_epochs(times, t0=t0, period=P)
        np.testing.assert_array_equal(unw.epochs, true_eps)
        self.assertGreater(unw.max_cumulative_drift_cycles, 1.2)
        self.assertAlmostEqual(unw.refined_period, P + dp_true, places=8)

        # Also test quadratic curvature exceeding 0.85 P!
        q_true = (0.85 * P) / (2000.0 ** 2)
        times_q = t0 + true_eps * P + q_true * (true_eps.astype(np.float64) ** 2)
        unw_q = unwrap_oc_epochs(times_q, t0=t0, period=P)
        np.testing.assert_array_equal(unw_q.epochs, true_eps)
        self.assertGreater(unw_q.max_cumulative_drift_cycles, 0.8)

    def test_quadratic_ltte_apsidal_jump_and_null_vetting(self) -> None:
        rng = np.random.default_rng(777)
        t0 = 2455000.0
        P = 1.25
        eps = np.linspace(0, 2500, 40).astype(np.int64)
        times_base = t0 + eps * P
        errs = np.full(eps.size, 0.00025)

        # 1. Null with underestimated errors (5x excess white jitter) -> must NOT falsely trigger!
        t_null = times_base + rng.normal(0.0, 0.0012, size=eps.size)
        res_null = fit_and_select_oc_models(t_null, errs, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        self.assertEqual(res_null.best_model_name, "linear")
        self.assertFalse(res_null.is_significant_detection)
        self.assertIn("jitter_dominated", res_null.vetting_flags)

        # 2. Quadratic dP/dt recovery
        q_true = 3.5e-9
        dpdt_true = 2.0 * q_true / P
        t_quad = times_base + q_true * (eps.astype(np.float64) ** 2) + rng.normal(0.0, errs)
        res_quad = fit_and_select_oc_models(t_quad, errs, t0=t0, period=P, n_fap_perms=40, n_bootstrap=15)
        self.assertEqual(res_quad.best_model_name, "quadratic")
        self.assertTrue(res_quad.is_significant_detection)
        self.assertAlmostEqual(res_quad.best_model.derived["dP_dt"], dpdt_true, delta=0.12 * abs(dpdt_true))

        # 3. Eccentric LTTE recovery + mass function
        a_true, p3_true, e_true, w_true, tp_true = 0.012, 1100.0, 0.45, 0.9, t0 + 300.0
        t_ltte = times_base + irwin_ltte_delay(times_base, a_true, p3_true, e_true, w_true, tp_true) + rng.normal(0.0, errs)
        res_ltte = fit_and_select_oc_models(t_ltte, errs, t0=t0, period=P, n_fap_perms=40, n_bootstrap=10)
        self.assertEqual(res_ltte.best_model_name, "ltte_keplerian")
        self.assertAlmostEqual(res_ltte.best_model.params["P_3_days"], p3_true, delta=0.05 * p3_true)
        self.assertAlmostEqual(res_ltte.best_model.params["e_3"], e_true, delta=0.08)
        _, fm3_true = third_body_mass_function(a_true, p3_true)
        self.assertAlmostEqual(res_ltte.best_model.derived["mass_function_msun"], fm3_true, delta=0.25 * fm3_true)

        # 4. Piecewise period jump
        e_jmp_true, dp_jmp_true = 1200.0, 1.2e-5
        t_jmp = times_base + dp_jmp_true * np.maximum(0.0, eps - e_jmp_true) + rng.normal(0.0, errs)
        res_jmp = fit_and_select_oc_models(t_jmp, errs, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        self.assertEqual(res_jmp.best_model_name, "piecewise_jump")
        self.assertAlmostEqual(res_jmp.best_model.params["Delta_P_days"], dp_jmp_true, delta=0.15 * dp_jmp_true)

        # 5. Apsidal motion joint primary + secondary
        P_aps = 3.0
        e_aps = 0.22
        w0_aps = 0.6
        u_yr_true = 20.0
        wdot = (2.0 * math.pi * P_aps) / (u_yr_true * DAYS_PER_JULIAN_YEAR)
        ep_p = np.round(np.linspace(0, 1200, 24))
        ep_s = np.round(np.linspace(0, 1200, 24)) + 0.5
        w_p = w0_aps + wdot * ep_p
        w_s = w0_aps + wdot * ep_s
        tp_obs = t0 + P_aps * ep_p - (e_aps * P_aps / math.pi) * np.cos(w_p) + (e_aps**2 * P_aps / (4.0 * math.pi)) * np.sin(2.0 * w_p)
        ts_obs = t0 + P_aps * ep_s + (e_aps * P_aps / math.pi) * np.cos(w_s) + (e_aps**2 * P_aps / (4.0 * math.pi)) * np.sin(2.0 * w_s)
        t_all = np.concatenate([tp_obs, ts_obs]) + rng.normal(0.0, 0.0004, size=48)
        s_all = np.full(48, 0.0004)
        kinds_all = ["primary_minimum"] * 24 + ["secondary_minimum"] * 24
        res_aps = fit_and_select_oc_models(t_all, s_all, t0=t0, period=P_aps, kinds=kinds_all, n_fap_perms=30, n_bootstrap=0)
        self.assertEqual(res_aps.best_model_name, "apsidal_motion")
        self.assertIn("apsidal_confirmed", res_aps.vetting_flags)
        self.assertAlmostEqual(res_aps.best_model.derived["U_aps_yr"], u_yr_true, delta=0.15 * u_yr_true)

    def test_gb95_high_eccentricity_wwz_mira_cook_holdout_and_lanza(self) -> None:
        # 1. Gimenez & Bastero (1995) O(e^5) accuracy at DI Her eccentricity (e = 0.49)
        ecc = 0.49
        ws = np.linspace(0.0, 2.0 * math.pi, 100)
        nu1 = 0.5 * math.pi - ws
        ea1 = 2.0 * np.arctan2(math.sqrt(1.0 - ecc) * np.sin(0.5 * nu1), math.sqrt(1.0 + ecc) * np.cos(0.5 * nu1))
        m1 = ea1 - ecc * np.sin(ea1)
        exact_pri = (np.mod(m1 - nu1 + math.pi, 2.0 * math.pi) - math.pi) / (2.0 * math.pi)
        gb_pri = gimenez_bastero_apsidal_delay(ws, ecc, period_s=1.0, is_secondary=np.full(ws.size, False))
        self.assertLess(float(np.max(np.abs(exact_pri - gb_pri))), 0.001)

        # 2. Foster (1996) WWZ period tracking on rapidly evolving Mira (T UMi thermal pulse: 310d -> 250d over 12 yr!)
        rng = np.random.default_rng(88)
        t_mira = np.sort(2450000.0 + rng.uniform(0.0, 4400.0, size=360))
        dt_m = t_mira - t_mira[0]
        # Period shrinks linearly from 310 d to 250 d (-5 d/yr -> phase integral = int dt / P(t))
        p0_m = 310.0
        dp_dt_m = -60.0 / 4400.0  # -4.98 d/yr
        phase_m = np.log(1.0 + (dp_dt_m / p0_m) * dt_m) / dp_dt_m
        mags_m = 10.0 - 1.8 * np.cos(2.0 * math.pi * phase_m) + rng.normal(0.0, 0.12, size=t_mira.size)
        track = compute_wwz_period_track(t_mira, mags_m, period_min=210.0, period_max=360.0, n_times=14, n_periods=90)
        self.assertTrue(track.is_period_evolving)
        self.assertAlmostEqual(track.period_drift_rate_d_per_yr, -5.0, delta=1.5)

        # 3. Cook's-distance single-point leverage audit (KIC 9832227 guard)
        # Flat linear modern data + ONE spurious early historical point 15 years earlier creating fake parabola!
        t0_k, P_k = 2456000.0, 0.45
        eps_mod = np.round(np.linspace(0, 4000, 24)).astype(np.int64)
        t_mod = t0_k + eps_mod * P_k + rng.normal(0.0, 0.0003, size=eps_mod.size)
        # Single isolated early point at E = -12000 offset by +0.025 days!
        t_all = np.concatenate([[t0_k - 12000 * P_k + 0.025], t_mod])
        s_all = np.full(t_all.size, 0.0003)
        res_kic = fit_and_select_oc_models(t_all, s_all, t0=t0_k, period=P_k, n_fap_perms=30, n_bootstrap=0, clip_isolated_outliers=False)
        self.assertIn("single_point_leverage", res_kic.vetting_flags)

        # 4. Holdout score on true quadratic improves over linear, and Lanza/Applegate energy ratio behaves physically
        t_q = t0_k + eps_mod * P_k + 2.5e-9 * (eps_mod.astype(np.float64) ** 2) + rng.normal(0.0, 0.0002, size=eps_mod.size)
        res_q = fit_and_select_oc_models(t_q, np.full(eps_mod.size, 0.0002), t0=t0_k, period=P_k, n_fap_perms=30, n_bootstrap=0)
        self.assertEqual(res_q.best_model_name, "quadratic")
        self.assertTrue(res_q.diagnostics["holdout_evaluated"])
        self.assertTrue(res_q.diagnostics["holdout_improves_over_linear"])

        # Applegate vs Lanza: small amplitude modulation in contact binary -> feasible; huge amplitude -> infeasible
        al_small = compute_applegate_lanza_diagnostics(k_days=0.002, p_mod_days=10.0 * 365.25, p_orb_days=0.35)
        al_huge = compute_applegate_lanza_diagnostics(k_days=0.08, p_mod_days=2.0 * 365.25, p_orb_days=0.35)
        self.assertTrue(al_small["lanza_feasible"])
        self.assertLess(al_small["applegate_energy_ratio"], al_huge["applegate_energy_ratio"])
        self.assertFalse(al_huge["applegate_feasible"])

    def test_round3_gap_unwrapper_half_cycle_alias_and_wwz_mira_unwrap(self) -> None:
        # 1. Multi-year noisy archive gap unwrapping (HW Vir / CY Aqr analog -> 0 slips!)
        c1 = generate_stress_multiyear_gap_archive(301).payload
        u1 = unwrap_oc_epochs(c1["times_bjd"], c1["t0"], c1["period"], times_err=c1["times_err"])
        np.testing.assert_array_equal(u1.epochs, c1["true_epochs"])

        # 2. Half-cycle alias resolution on 50% unmarked EW secondaries + eccentric apsidal protection
        c2 = generate_stress_unmarked_secondaries(302).payload
        r_ew = resolve_half_cycle_alias(c2["ew_times_bjd"], c2["ew_t0"], c2["ew_period"])
        self.assertTrue(r_ew.has_half_cycle_alias)
        self.assertGreaterEqual(float(np.mean(r_ew.is_secondary == c2["ew_is_secondary_true"])), 0.98)
        r_ecc = resolve_half_cycle_alias(c2["ecc_times_bjd"], c2["ecc_t0"], c2["ecc_period"])
        self.assertFalse(r_ecc.has_half_cycle_alias)
        self.assertEqual(r_ecc.n_reassigned, 0)

        # 3. Extreme thermal-pulse Mira (-3.2 d/yr, >10 cycle drop) -> WWZ & maxima-only unwrap 0 slips!
        c7 = generate_stress_extreme_thermal_pulse_mira(307).payload
        wwz7 = compute_wwz_period_track(c7["lc_times_bjd"], c7["lc_mags"], period_min=150.0, period_max=380.0, n_times=18, n_periods=100)
        u7_wwz, _ = unwrap_mira_wwz_epochs(c7["max_times_bjd"], c7["initial_period"], t0=c7["t0"], wwz_track=wwz7, times_err=c7["max_times_err"])
        u7_max, _ = unwrap_mira_wwz_epochs(c7["max_times_bjd"], c7["initial_period"], t0=c7["t0"], times_err=c7["max_times_err"])
        np.testing.assert_array_equal(u7_wwz.epochs, c7["true_epochs"])
        np.testing.assert_array_equal(u7_max.epochs, c7["true_epochs"])
        self.assertAlmostEqual(wwz7.period_drift_rate_d_per_yr, c7["true_dp_dyr"], delta=0.4)


if __name__ == "__main__":
    unittest.main()
