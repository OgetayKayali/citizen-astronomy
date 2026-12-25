"""Unit tests for photometry_app.core.oc_advanced (Round 5 Advanced Frontiers)."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.integrate import quad

from photometry_app.core.oc_advanced import (
    check_window_alias_veto,
    estimate_eddington_plakidis,
    estimate_mandel_agol_transit,
    extract_beat_cleaned_timings,
    extract_joint_multiband_sparse_timings,
    extract_transit_ttv_tdv_series,
    filter_cv_outburst_eclipses,
    fit_deterministic_plus_gp,
    mandel_agol_quadratic_flux,
    track_double_peaked_mira_branches,
)
from photometry_app.core.oc_models import (
    fit_and_select_oc_models,
    gimenez_bastero_apsidal_delay,
    irwin_ltte_delay,
)
from photometry_app.core.oc_stochastic import _kernel_matern32


def _exact_quad_flux(z: float, p: float, u1: float, u2: float) -> float:
    """Reference 1D adaptive quadrature of concentric-ring occultation for unit test verification."""
    if z >= 1.0 + p:
        return 1.0
    f_star = math.pi * (1.0 - u1 / 3.0 - u2 / 6.0)

    def _integrand(r: float) -> float:
        mu = math.sqrt(max(1.0 - r * r, 0.0))
        i_r = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
        if z <= 1.0e-12:
            alpha = math.pi if r <= p else 0.0
        elif r <= max(0.0, p - z):
            alpha = math.pi
        elif r >= z + p or r <= z - p:
            alpha = 0.0
        else:
            ca = max(-1.0, min(1.0, (r * r + z * z - p * p) / (2.0 * r * z)))
            alpha = math.acos(ca)
        return 2.0 * alpha * r * i_r

    pts = [v for v in (max(0.0, p - z), abs(z - p), min(1.0, z + p)) if 0.0 < v < 1.0]
    df, _ = quad(_integrand, 0.0, min(1.0, z + p), points=pts, epsabs=1e-12, epsrel=1e-12, limit=200)
    return 1.0 - df / f_star


class TestMandelAgolTransitAndTDV(unittest.TestCase):
    def test_mandel_agol_exact_vs_scipy_quad(self) -> None:
        zs = np.array([0.0, 0.02, 0.08, 0.12, 0.45, 0.88, 0.95, 1.00, 1.06, 1.12, 1.25], dtype=np.float64)
        for u1, u2 in ((0.35, 0.25), (0.60, 0.15), (0.0, 0.0)):
            f_fast = mandel_agol_quadratic_flux(zs, 0.12, u1=u1, u2=u2)
            f_ref = np.array([_exact_quad_flux(float(zv), 0.12, u1, u2) for zv in zs], dtype=np.float64)
            max_err_ppm = float(np.max(np.abs(f_fast - f_ref)) * 1.0e6)
            self.assertLess(max_err_ppm, 1.0, f"Exceeded 1 ppm ({max_err_ppm:.3f} ppm) for u1={u1}, u2={u2}")

    def test_central_grazing_and_20sec_low_snr_transits(self) -> None:
        rng = np.random.default_rng(7701)
        P = 1.338
        t14_true = 0.095
        rp_true = 0.135

        # Central transit (b = 0.20, 2-min cadence)
        dt = (np.arange(180) - 90) * (120.0 / 86400.0)
        b_c = 0.20
        x_max = math.sqrt((1.0 + rp_true) ** 2 - b_c ** 2)
        z = np.sqrt(b_c ** 2 + ((x_max / math.sin(math.pi * t14_true / P)) * np.sin(2.0 * math.pi * dt / P)) ** 2)
        f = mandel_agol_quadratic_flux(z, rp_true, u1=0.35, u2=0.25) + rng.normal(0.0, 800e-6, dt.size)
        m = -2.5 * np.log10(np.clip(f, 0.5, 1.5)) + 11.0
        est_c = estimate_mandel_agol_transit(2459000.0 + dt, m, np.full(dt.size, 1.0857 * 800e-6), period=P)
        fwhm_c = t14_true * math.sqrt(1.0 - b_c ** 2) / x_max
        self.assertLess(abs(est_c.t_bjd - 2459000.0) * 86400.0, 60.0)
        self.assertLess(abs(est_c.t_fwhm_days - fwhm_c) * 86400.0, 120.0)
        self.assertNotIn("boundary_clipped", est_c.quality_flags)

        # Grazing transit (b = 0.82, 2-min cadence)
        b_g = 0.82
        x_max_g = math.sqrt((1.0 + rp_true) ** 2 - b_g ** 2)
        zg = np.sqrt(b_g ** 2 + ((x_max_g / math.sin(math.pi * t14_true / P)) * np.sin(2.0 * math.pi * dt / P)) ** 2)
        fg = mandel_agol_quadratic_flux(zg, rp_true, u1=0.35, u2=0.25) + rng.normal(0.0, 800e-6, dt.size)
        mg = -2.5 * np.log10(np.clip(fg, 0.5, 1.5)) + 11.0
        est_g = estimate_mandel_agol_transit(2459000.0 + dt, mg, np.full(dt.size, 1.0857 * 800e-6), period=P)
        self.assertLess(abs(est_g.t_bjd - 2459000.0) * 86400.0, 90.0)
        self.assertIn("grazing_transit", est_g.quality_flags)

        # Low-SNR TESS 20-sec transit (N = 1080, 4200 ppm)
        dt20 = (np.arange(1080) - 540) * (20.0 / 86400.0)
        b_20 = 0.35
        x_max_20 = math.sqrt((1.0 + rp_true) ** 2 - b_20 ** 2)
        z20 = np.sqrt(b_20 ** 2 + ((x_max_20 / math.sin(math.pi * t14_true / P)) * np.sin(2.0 * math.pi * dt20 / P)) ** 2)
        f20 = mandel_agol_quadratic_flux(z20, rp_true, u1=0.35, u2=0.25) + rng.normal(0.0, 4200e-6, dt20.size)
        m20 = -2.5 * np.log10(np.clip(f20, 0.5, 1.5)) + 12.0
        est_20 = estimate_mandel_agol_transit(2459000.0 + dt20, m20, np.full(dt20.size, 1.0857 * 4200e-6), period=P)
        self.assertTrue(est_20.diagnostics["prebinned_lock"])
        self.assertLess(abs(est_20.t_bjd - 2459000.0) * 86400.0, 120.0)
        self.assertNotIn("boundary_clipped", est_20.quality_flags)

    def test_transit_tdv_nodal_precession_and_null(self) -> None:
        rng = np.random.default_rng(7702)
        P = 1.76
        rp_true = 0.115
        dt_tr = (np.arange(160) - 80) * (120.0 / 86400.0)

        def _make_series(slope_t14_s_yr: float, slope_b_yr: float) -> list[dict]:
            wins = []
            for k in range(14):
                yr = (k / 13.0) * 5.0
                t_mid = 2458000.0 + round((yr * 365.25) / P) * P
                t14_k = 0.110 + (slope_t14_s_yr / 86400.0) * (yr - 2.5)
                b_k = 0.45 + slope_b_yr * (yr - 2.5)
                x_max = math.sqrt((1.0 + rp_true) ** 2 - b_k ** 2)
                z_t = np.sqrt(b_k ** 2 + ((x_max / math.sin(math.pi * t14_k / P)) * np.sin(2.0 * math.pi * dt_tr / P)) ** 2)
                f = mandel_agol_quadratic_flux(z_t, rp_true, u1=0.35, u2=0.25) + rng.normal(0.0, 650e-6, dt_tr.size)
                m = -2.5 * np.log10(np.clip(f, 0.5, 1.5)) + 10.5
                wins.append({"times": t_mid + dt_tr, "mags": m, "errs": np.full(dt_tr.size, 1.0857 * 650e-6), "t_init": t_mid})
            return wins

        res_tdv = extract_transit_ttv_tdv_series(_make_series(+38.0, -0.015), period=P, lock_global_rp=True)
        self.assertTrue(res_tdv.is_tdv_significant)
        self.assertGreater(res_tdv.tdv_fwhm_slope_s_per_yr, 20.0)

        res_null = extract_transit_ttv_tdv_series(_make_series(0.0, 0.0), period=P, lock_global_rp=True)
        self.assertFalse(res_null.is_tdv_significant)


class TestDeterministicPlusGP(unittest.TestCase):
    def test_null_quad_ltte_apsidal_and_glitch_guard(self) -> None:
        rng = np.random.default_rng(7703)
        P = 0.48
        t0 = 2450000.0
        t = t0 + np.sort(rng.uniform(0.0, 5475.0, 68))
        e = np.round((t - t0) / P)
        t_base = t0 + e * P
        s = rng.uniform(0.00025, 0.00055, 68)
        dt_m = np.abs(t_base[:, None] - t_base[None, :])

        # (a) Pure Matern-3/2 stochastic null + 1 extreme archive glitch
        L_null = np.linalg.cholesky((0.0035 ** 2) * _kernel_matern32(dt_m, 1400.0) + np.diag(s ** 2))
        y_null = L_null @ rng.standard_normal(68)
        y_null[35] += 0.045  # isolated 100-sigma archive glitch
        res_null = fit_deterministic_plus_gp(t_base + y_null, s, t0=t0, period=P)
        self.assertFalse(res_null.is_coherent_signal_given_gp)
        self.assertEqual(res_null.verdict, "pure_stochastic_gp")
        self.assertGreaterEqual(res_null.diagnostics["n_outliers_clipped"], 1)

        # (b) Secular quadratic dP/dt buried in moderate Matern-3/2 red noise
        L_mod = np.linalg.cholesky((0.0015 ** 2) * _kernel_matern32(dt_m, 650.0) + np.diag(s ** 2))
        q_true = 7.0e-10
        y_quad = q_true * ((e - np.mean(e)) ** 2) + L_mod @ rng.standard_normal(68)
        res_q = fit_deterministic_plus_gp(t_base + y_quad, s, t0=t0, period=P)
        self.assertTrue(res_q.is_coherent_signal_given_gp)
        self.assertEqual(res_q.best_model_name, "quadratic_plus_gp")
        q_est = res_q.best_model.params["Q_days_per_cycle2"]
        self.assertLess(abs(q_est - q_true) / q_true, 0.35)

        # (c) Coherent eccentric LTTE buried in Matern-3/2 red noise
        L_mod2 = np.linalg.cholesky((0.0018 ** 2) * _kernel_matern32(dt_m, 1500.0) + np.diag(s ** 2))
        y_ltte = irwin_ltte_delay(t_base, 0.011, 1750.0, 0.35, 1.0, t0 + 500.0) + L_mod2 @ rng.standard_normal(68)
        res_l = fit_deterministic_plus_gp(t_base + y_ltte, s, t0=t0, period=P)
        self.assertTrue(res_l.is_coherent_signal_given_gp)
        self.assertIn("ltte", res_l.best_model_name)
        p3_est = res_l.best_model.params.get("P_3_days", res_l.best_model.params.get("P_mod_days", 0.0))
        self.assertLess(abs(p3_est - 1750.0) / 1750.0, 0.06)

        # (d) Anti-correlated apsidal motion buried in shared in-phase Matern-3/2 red noise
        P_ap = 2.40
        e_pri = np.round(np.sort(rng.uniform(0.0, 5475.0, 28)) / P_ap)
        e_sec = np.round(np.sort(rng.uniform(0.0, 5475.0, 28)) / P_ap) + 0.5
        e_all = np.concatenate([e_pri, e_sec])
        sec_m = np.concatenate([np.zeros(28, dtype=bool), np.ones(28, dtype=bool)])
        t_ap_base = t0 + e_all * P_ap
        ord_a = np.argsort(t_ap_base)
        e_all, sec_m, t_ap_base = e_all[ord_a], sec_m[ord_a], t_ap_base[ord_a]
        s_ap = np.full(56, 0.0005)
        dt_a = np.abs(t_ap_base[:, None] - t_ap_base[None, :])
        L_a = np.linalg.cholesky((0.0025 ** 2) * _kernel_matern32(dt_a, 1200.0) + np.diag(s_ap ** 2))
        e_ecc_true = 0.22
        u_yr_true = 55.0
        wd_true = (2.0 * math.pi * P_ap) / (u_yr_true * 365.25)
        sgn = np.where(sec_m, 1.0, -1.0)
        y_ap = gimenez_bastero_apsidal_delay(0.7 + wd_true * (e_all - np.mean(e_all)), e_ecc_true, P_ap, sgn) + L_a @ rng.standard_normal(56)
        kinds_a = ["secondary_minimum" if fl else "primary_minimum" for fl in sec_m]
        res_ap = fit_deterministic_plus_gp(t_ap_base + y_ap, s_ap, t0=t0, period=P_ap, kinds=kinds_a)
        self.assertTrue(res_ap.is_coherent_signal_given_gp)
        self.assertEqual(res_ap.best_model_name, "apsidal_motion_plus_gp")
        self.assertLess(abs(res_ap.best_model.derived["U_aps_yr"] - u_yr_true) / u_yr_true, 0.15)


class TestJointMultibandSparse(unittest.TestCase):
    def test_multiband_color_lag_recovery_and_drift_preservation(self) -> None:
        rng = np.random.default_rng(7704)
        P = 7.52
        t0 = 2455500.0
        true_lag = {"V": 0.0, "g": -0.008, "r": +0.010, "i": +0.020}
        true_A = {"V": 12.0, "g": 12.45, "r": 11.75, "i": 11.40}
        true_C = {"V": 1.0, "g": 1.28, "r": 0.80, "i": 0.65}
        q_true = 3.6e-6

        ts, ys, es, bs = [], [], [], []
        for seas in range(8):
            t_s0 = t0 + seas * 365.25
            b_list = ([] if seas > 4 else ["V"] * 24) + ([] if seas < 4 else ["g"] * 14 + ["r"] * 14 + ["i"] * 12)
            for bb in b_list:
                ti = t_s0 + rng.uniform(0.0, 140.0)
                ei = (ti - t0) / P
                dt_true = q_true * ((ei - 190.0) ** 2)
                ph = ((ti - (t0 + dt_true)) / P - true_lag[bb]) % 1.0
                sig = -0.34 * np.cos(2 * math.pi * ph) - 0.14 * np.cos(4 * math.pi * ph - 0.8) - 0.06 * np.cos(6 * math.pi * ph - 1.5)
                sm = 0.022 if bb == "V" else 0.016
                ts.append(ti)
                ys.append(true_A[bb] + true_C[bb] * sig + rng.normal(0.0, sm))
                es.append(sm)
                bs.append(bb)

        ord_m = np.argsort(ts)
        res = extract_joint_multiband_sparse_timings(
            np.asarray(ts)[ord_m],
            np.asarray(ys)[ord_m],
            np.asarray(es)[ord_m],
            np.asarray(bs, dtype=object)[ord_m],
            period=P,
            t0_init=t0,
            kind="maximum",
            reference_band="V",
        )
        self.assertEqual(res.reference_band, "V")
        self.assertEqual(len(res.timings), 8)
        for ub, tlag in true_lag.items():
            cal = res.band_calibrations[ub]
            self.assertLess(abs(cal.phase_lag - tlag), 0.005, f"Lag err too large for {ub}: {cal.phase_lag} vs {tlag}")
            self.assertTrue(cal.has_overlap_with_ref)

        # Verify downstream O-C model recovers true quadratic dP/dt cleanly!
        t_rec = np.asarray([te.t_bjd for te in res.timings], dtype=np.float64)
        s_rec = np.asarray([te.t_err for te in res.timings], dtype=np.float64)
        oc_fit = fit_and_select_oc_models(t_rec, s_rec, t0=res.master_template.t0_ref, period=P)
        self.assertEqual(oc_fit.best_model_name, "quadratic")
        q_rec = oc_fit.best_model.params["Q_days_per_cycle2"]
        self.assertLess(abs(q_rec - q_true) / q_true, 0.30)


class TestEddingtonPlakidisAndDoublePeakedMiras(unittest.TestCase):
    def test_eddington_plakidis_null_parabola_and_random_walks(self) -> None:
        rng = np.random.default_rng(8801)
        e_grid = np.sort(rng.choice(np.arange(0, 900), size=160, replace=False)).astype(np.float64)
        de = np.diff(e_grid)
        u = (e_grid - np.mean(e_grid)) / np.std(e_grid)

        # (a) White-only null
        oc_w = rng.normal(0.0, 55.0 / 86400.0, e_grid.size)
        r_w = estimate_eddington_plakidis(e_grid, oc_w, detrend="quadratic", n_bootstrap=200, seed=11)
        self.assertFalse(r_w.rw_detected)
        self.assertAlmostEqual(r_w.alpha_s, 55.0, delta=20.0)

        # (b) Deterministic parabola + white null (detrending must prevent false RW!)
        oc_p = (2400.0 / 86400.0) * (u * u) + rng.normal(0.0, 45.0 / 86400.0, e_grid.size)
        r_p = estimate_eddington_plakidis(e_grid, oc_p, detrend="quadratic", n_bootstrap=200, seed=12)
        self.assertFalse(r_p.rw_detected)
        self.assertLess(r_p.epsilon_s, 15.0)

        # (c) Strong RW (180 s/cycle) + measurement scatter (80 s)
        rw = np.zeros(e_grid.size)
        rw[1:] = np.cumsum((180.0 / 86400.0) * np.sqrt(de) * rng.standard_normal(de.size))
        oc_rw = rw + rng.normal(0.0, 80.0 / 86400.0, e_grid.size)
        r_rw = estimate_eddington_plakidis(e_grid, oc_rw, detrend="quadratic", n_bootstrap=200, seed=13)
        self.assertTrue(r_rw.rw_detected)
        self.assertGreater(r_rw.epsilon_s, 95.0)
        self.assertLess(r_rw.epsilon_s, 290.0)
        self.assertIn("lags_cycles", r_rw.lag_curve)

    def test_track_double_peaked_mira_single_rcen_and_bhcru(self) -> None:
        rng = np.random.default_rng(8802)

        def _make_mira(kind: str):
            t_list = []
            t_cur = 2445000.0
            while t_cur < 2458000.0:
                if ((t_cur - 2445000.0) / 365.25) % 1.0 < 0.78:
                    t_list.append(t_cur + rng.uniform(-3.0, 3.0))
                t_cur += rng.uniform(9.0, 17.0)
            t = np.sort(np.asarray(t_list, dtype=np.float64))
            yr = (t - t[0]) / 365.25
            if kind == "single":
                p_true = 350.0 - 1.8 * yr
                p0 = 350.0
            elif kind == "rcen":
                p_true = 546.0 - 1.2 * yr + 6.0 * np.sin(2 * math.pi * yr / 22.0)
                p0 = 546.0
            else:
                p_true = 421.0 + 3.0 * yr
                p0 = 421.0
            phi = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / p_true[:-1] + 1.0 / p_true[1:]) * np.diff(t))])
            if kind == "single":
                m = 8.5 - 2.4 * np.cos(2 * math.pi * phi) - 0.55 * np.cos(4 * math.pi * phi - 0.8)
            elif kind == "rcen":
                a1 = 1.9 + 0.75 * np.cos(2 * math.pi * yr / 24.0)
                a2 = 1.9 - 0.75 * np.cos(2 * math.pi * yr / 24.0)
                d1 = np.mod(phi + 0.5, 1.0) - 0.5
                d2 = np.mod(phi - 0.45 + 0.5, 1.0) - 0.5
                m = 10.5 - a1 * np.exp(-0.5 * (d1 / 0.12) ** 2) - a2 * np.exp(-0.5 * (d2 / 0.12) ** 2)
            else:
                a1 = 1.6 + 1.2 * (yr / 35.0)
                a2 = 2.3 - 1.1 * (yr / 35.0)
                d1 = np.mod(phi + 0.5, 1.0) - 0.5
                d2 = np.mod(phi - 0.44 + 0.5, 1.0) - 0.5
                m = 10.2 - a1 * np.exp(-0.5 * (d1 / 0.12) ** 2) - a2 * np.exp(-0.5 * (d2 / 0.12) ** 2)
            m += rng.normal(0.0, 0.14, t.size)
            return t, m, np.full(t.size, 0.14), p0, p_true

        t, m, e, p0, p_tr = _make_mira("single")
        r_s = track_double_peaked_mira_branches(t, m, e, initial_period=p0)
        self.assertFalse(r_s.is_double_peaked)
        self.assertEqual(len(r_s.secondary_branch), 0)
        self.assertLess(float(np.sqrt(np.mean((r_s.period_track["period_days"] - np.interp(r_s.period_track["t_bjd"], t, p_tr)) ** 2))), 6.0)

        t, m, e, p0, p_tr = _make_mira("rcen")
        r_rc = track_double_peaked_mira_branches(t, m, e, initial_period=p0)
        self.assertTrue(r_rc.is_double_peaked)
        self.assertGreaterEqual(len(r_rc.primary_branch), 15)
        self.assertGreaterEqual(len(r_rc.secondary_branch), 15)
        self.assertGreaterEqual(r_rc.n_branch_swaps, 2)
        self.assertAlmostEqual(r_rc.phase_separation_cycles, 0.45, delta=0.06)
        self.assertLess(float(np.sqrt(np.mean((r_rc.period_track["period_days"] - np.interp(r_rc.period_track["t_bjd"], t, p_tr)) ** 2))), 6.0)

        t, m, e, p0, p_tr = _make_mira("bhcru")
        r_bh = track_double_peaked_mira_branches(t, m, e, initial_period=p0)
        self.assertTrue(r_bh.is_double_peaked)
        self.assertGreaterEqual(r_bh.n_branch_swaps, 1)
        self.assertLess(float(np.sqrt(np.mean((r_bh.period_track["period_days"] - np.interp(r_bh.period_track["t_bjd"], t, p_tr)) ** 2))), 8.0)

    def test_backward_compatible_core_lazy_exports(self) -> None:
        import photometry_app.core.oc_methods as ometh
        import photometry_app.core.oc_models as omod

        for name in (
            "fit_oc_random_walk_gp",
            "compare_deterministic_vs_stochastic_oc",
            "fit_survey_band_offsets",
            "fit_deterministic_plus_gp",
            "estimate_eddington_plakidis",
            "track_double_peaked_mira_branches",
            "check_window_alias_veto",
        ):
            self.assertTrue(callable(getattr(omod, name)), f"Missing export {name} in oc_models")
        for name in (
            "mandel_agol_quadratic_flux",
            "estimate_mandel_agol_transit",
            "extract_transit_ttv_tdv_series",
            "extract_joint_multiband_sparse_timings",
            "track_double_peaked_mira_branches",
            "extract_beat_cleaned_timings",
            "filter_cv_outburst_eclipses",
        ):
            self.assertTrue(callable(getattr(ometh, name)), f"Missing export {name} in oc_methods")


class TestRound7RealSkyFrontiers(unittest.TestCase):
    def test_frontier6_beat_cepheid_gamma_dor_eb_and_single_mode_null(self) -> None:
        rng = np.random.default_rng(9701)
        # (a) 1O/2O beat Cepheid (V470 Cas analog: P1=0.875 d, P2/P1=0.803, combo f1+f2)
        P1 = 0.875
        f1 = 1.0 / P1
        f2 = f1 / 0.803
        t = 2459880.0 + np.arange(0.0, 26.0, 10.0 / 1440.0)
        t0_true = 2459880.25
        ph1 = (t - t0_true) * f1
        ph2 = (t - t0_true) * f2
        y_prim = -0.15 * np.cos(2 * math.pi * ph1) - 0.045 * np.cos(4 * math.pi * ph1 - 0.6) - 0.015 * np.cos(6 * math.pi * ph1 - 1.1)
        y_sec = -0.048 * np.cos(2 * math.pi * ph2 + 0.4) - 0.018 * np.cos(2 * math.pi * (ph1 + ph2) - 0.3) - 0.012 * np.cos(2 * math.pi * (ph1 - ph2) + 0.2)
        y_noise = rng.normal(0.0, 0.004, t.size)
        e = np.full(t.size, 0.004)

        bc = extract_beat_cleaned_timings(t, y_prim + y_sec + y_noise, e, period=P1, t0_init=t0_true, kind="maximum", mode="pulsator")
        self.assertTrue(bc.f2_detected)
        self.assertIsNotNone(bc.p2_over_p1)
        self.assertAlmostEqual(float(bc.p2_over_p1), 0.803, delta=0.01)
        self.assertGreater(bc.rms_reduction_factor, 4.0)
        self.assertGreaterEqual(bc.n_modes_removed, 2)
        self.assertGreaterEqual(len(bc.timings), 20)

        # (b) Clean single-mode null: must NOT trigger false f2 and must preserve light curve identically
        bc_null = extract_beat_cleaned_timings(t, y_prim + y_noise, e, period=P1, t0_init=t0_true, kind="maximum", mode="pulsator")
        self.assertFalse(bc_null.f2_detected)
        self.assertEqual(bc_null.n_modes_removed, 0)
        self.assertAlmostEqual(bc_null.rms_reduction_factor, 1.0, places=6)

        # (c) Detached EB + out-of-eclipse gamma Dor pulsation
        P_eb = 2.40
        t_eb = 2459900.0 + np.arange(0.0, 27.0, 10.0 / 1440.0)
        ph_eb = np.mod((t_eb - 2459900.5) / P_eb + 0.5, 1.0) - 0.5
        y_eb = 0.55 * np.exp(-0.5 * (ph_eb / 0.025) ** 2)
        y_gd = 0.025 * np.cos(2 * math.pi * 1.37 * (t_eb - t_eb[0]) + 0.5)
        y_eb_tot = y_eb + y_gd + rng.normal(0.0, 0.003, t_eb.size)
        bc_eb = extract_beat_cleaned_timings(t_eb, y_eb_tot, np.full(t_eb.size, 0.003), period=P_eb, t0_init=2459900.5, kind="minimum", mode="binary")
        self.assertTrue(bc_eb.f2_detected)
        self.assertAlmostEqual(float(bc_eb.f2_c_per_d), 1.37, delta=0.03)
        self.assertGreater(bc_eb.rms_reduction_factor, 3.0)

    def test_frontier7_cv_outburst_filter_and_quiescent_null(self) -> None:
        rng = np.random.default_rng(9702)
        P_cv = 0.16
        t = 2459500.0 + np.arange(0.0, 12.0, 2.0 / 1440.0)
        t0 = 2459500.05
        # Inject dwarf-nova outburst spanning days 4.5..7.5 (-2.4 mag brighter, eclipse shifted -120 s!)
        out_env = np.exp(-0.5 * ((t - 2459506.0) / 1.1) ** 2)
        is_out_true = out_env > 0.25
        shift_d = np.where(is_out_true, -120.0 / 86400.0, 0.0)
        ph = np.mod((t - (t0 + shift_d)) / P_cv + 0.5, 1.0) - 0.5
        ecl = np.where(is_out_true, 0.65, 1.50) * np.exp(-0.5 * (ph / 0.032) ** 2)
        y_out = 14.5 - 2.4 * out_env + ecl + rng.normal(0.0, 0.04, t.size)
        e = np.full(t.size, 0.04)

        res = filter_cv_outburst_eclipses(t, y_out, e, period=P_cv, t0_init=t0, is_magnitude=True, extract_timings=True)
        self.assertGreater(res.n_outburst_orbits, 10)
        self.assertGreater(res.n_quiescent_orbits, 35)
        self.assertEqual(len(res.outburst_intervals_bjd), 1)
        self.assertLess(res.outburst_shift_s, -70.0)
        self.assertGreater(res.outburst_shift_s, -170.0)

        # Clean quiescent null: zero false outbursts!
        ph_q = np.mod((t - t0) / P_cv + 0.5, 1.0) - 0.5
        y_q = 14.5 + 1.50 * np.exp(-0.5 * (ph_q / 0.032) ** 2) + rng.normal(0.0, 0.04, t.size)
        res_q = filter_cv_outburst_eclipses(t, y_q, e, period=P_cv, t0_init=t0, is_magnitude=True, extract_timings=False)
        self.assertEqual(res_q.n_outburst_orbits, 0)
        self.assertTrue(bool(np.all(res_q.quiescent_mask)))

    def test_frontier8_piecewise_jump_plus_gp_and_window_alias_veto(self) -> None:
        rng = np.random.default_rng(9703)
        P = 0.65
        t0 = 2445000.0
        # 50-yr baseline with an abrupt period glitch at year 25 buried in Matern-3/2 red noise!
        yrs = np.sort(rng.uniform(0.0, 50.0, 52))
        e_arr = np.round(yrs * 365.25 / P).astype(np.float64)
        e_jump = float(np.median(e_arr))
        dp_true = 1.6 / 86400.0  # +1.6 s period jump
        t_clean = t0 + e_arr * P
        dt_m = np.abs(t_clean[:, None] - t_clean[None, :])
        K_red = ((220.0 / 86400.0) ** 2) * (1.0 + math.sqrt(3.0) * dt_m / (6.0 * 365.25)) * np.exp(-math.sqrt(3.0) * dt_m / (6.0 * 365.25))
        L_red = np.linalg.cholesky(K_red + 1.0e-12 * np.eye(e_arr.size))
        red = L_red @ rng.standard_normal(e_arr.size)
        s_obs = np.full(e_arr.size, 90.0 / 86400.0)
        oc_true = dp_true * np.maximum(0.0, e_arr - e_jump) + red + rng.normal(0.0, s_obs)
        t_obs = t_clean + oc_true

        r_jump = fit_deterministic_plus_gp(t_obs, s_obs, t0=t0, period=P, fit_keplerian=False, fit_piecewise_jump=True)
        self.assertEqual(r_jump.best_model_name, "piecewise_jump_plus_gp")
        self.assertTrue(r_jump.is_coherent_signal_given_gp)
        self.assertAlmostEqual(r_jump.best_model.derived["Delta_P_s"], 1.6, delta=0.45)

        # Seasonal window alias veto: autumn-only 25-yr timestamps folded on P3 = 1.02 yr (e=0.80) vs real 3.23 yr triple
        t_seas = np.concatenate([2000.0 + yr + rng.uniform(0.68, 0.85, 3) for yr in range(25)])
        av_alias = check_window_alias_veto(t_seas, 1.02, ecc=0.80)
        self.assertTrue(av_alias.is_seasonal_harmonic)
        self.assertTrue(av_alias.is_alias_vetoed)
        self.assertGreater(av_alias.window_power_at_p3, 0.55)

        av_real = check_window_alias_veto(t_seas, 3.23, ecc=0.20)
        self.assertFalse(av_real.is_seasonal_harmonic)
        self.assertFalse(av_real.is_alias_vetoed)
        self.assertLess(av_real.window_power_at_p3, 0.35)


if __name__ == "__main__":
    unittest.main()
