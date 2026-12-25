"""Unit test suite for Round 4 continuous-time stochastic GP O-C nulls & survey-offset vetting."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.linalg import cholesky

from photometry_app.core.oc_models import (
    DAYS_PER_JULIAN_YEAR,
    _gaussian_logl,
    fit_and_select_oc_models,
    fit_linear_oc,
    gimenez_bastero_apsidal_delay,
    irwin_ltte_delay,
)
from photometry_app.core.oc_stochastic import (
    _gp_gls_marginal_logl,
    _kernel_ibm_unit,
    _kernel_matern32,
    _kernel_rw1_unit,
    compare_deterministic_vs_stochastic_oc,
    fit_oc_random_walk_gp,
    fit_survey_band_offsets,
)


class OcStochasticTest(unittest.TestCase):
    def test_gp_marginal_logl_matches_white_noise_exact(self) -> None:
        rng = np.random.default_rng(11)
        t0, P = 2455000.0, 1.2
        e = np.linspace(0.0, 2000.0, 40)
        t = t0 + e * P
        s = np.full(e.size, 0.0004)
        y = 0.0005 + 1.0e-6 * e + rng.normal(0.0, s)

        lin = fit_linear_oc(e, y, s, t0=t0, period=P)
        u = (e - np.mean(e)) / max(float(np.std(e)), 1.0)
        X = np.column_stack([np.ones(e.size), u])
        K_white = np.diag(s * s + lin.sigma_jit_days ** 2)
        ll_gp, _, resid_gp, _ = _gp_gls_marginal_logl(K_white, X, y)
        ll_ref = _gaussian_logl(resid_gp, s, lin.sigma_jit_days)
        self.assertAlmostEqual(ll_gp, ll_ref, places=10)
        self.assertAlmostEqual(ll_gp, lin.log_likelihood, places=6)

    def test_duplicate_timestamps_and_kernel_psd(self) -> None:
        # Ensure exact Cholesky handles duplicate timestamps cleanly (common in BAV archives!)
        rng = np.random.default_rng(22)
        t0, P = 2450000.0, 0.5
        e = np.array([0, 0, 10, 50, 50, 120, 300, 500, 750, 1000, 1400, 1800, 2200, 2600], dtype=np.float64)
        t = t0 + e * P
        s = np.full(e.size, 0.0003)
        y = rng.normal(0.0, 0.0003, size=e.size)
        suite = fit_oc_random_walk_gp(e, t, y, s, P)
        for name in ("rw1_brownian", "rw2_ibm", "matern32"):
            self.assertIn(name, suite.models)
            self.assertTrue(math.isfinite(suite.models[name].bic))
            self.assertTrue(math.isfinite(suite.models[name].log_likelihood))

    def test_stochastic_gp_rejects_ibm_and_matern32_wandering(self) -> None:
        rng = np.random.default_rng(104)
        t0, P = 2450000.0, 0.55
        n = 65
        t = np.sort(t0 + rng.uniform(0.0, 22.0 * DAYS_PER_JULIAN_YEAR, size=n))
        e = np.round((t - t0) / P)
        t = t0 + e * P
        s = np.full(n, 0.00020)
        span = float(t[-1] - t[0])
        u = (t - t[0]) / span

        # 1. Pure Integrated Brownian Motion (realistic convective RR Lyrae period random walk)
        K_ibm = (0.095 ** 2) * _kernel_ibm_unit(u) + 1.0e-12 * np.eye(n)
        y_ibm = cholesky(K_ibm, lower=True) @ rng.standard_normal(n) + rng.normal(0.0, s)
        t_ibm = t + y_ibm
        res_ibm = fit_and_select_oc_models(t_ibm, s, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        comp_ibm = compare_deterministic_vs_stochastic_oc(res_ibm, t_ibm, y_ibm, s, P)
        self.assertEqual(comp_ibm.verdict, "stochastic_wandering_preferred")
        self.assertLess(comp_ibm.delta_bic_vs_stochastic, 0.0)

        # 2. Pure Eddington-Plakidis Phase Random Walk (RW1 Brownian motion)
        K_rw1 = (0.012 ** 2) * _kernel_rw1_unit(u) + 1.0e-12 * np.eye(n)
        y_rw1 = cholesky(K_rw1, lower=True) @ rng.standard_normal(n) + rng.normal(0.0, s)
        t_rw1 = t + y_rw1
        res_rw1 = fit_and_select_oc_models(t_rw1, s, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        comp_rw1 = compare_deterministic_vs_stochastic_oc(res_rw1, t_rw1, y_rw1, s, P)
        self.assertNotEqual(comp_rw1.verdict, "deterministic_confirmed")
        self.assertLess(comp_rw1.delta_bic_vs_stochastic, 6.0)

        # 3. Pure Matérn-3/2 damped dynamo wandering (tau = 7 yr)
        dt_m = np.abs(t[:, None] - t[None, :])
        K_m32 = (0.008 ** 2) * _kernel_matern32(dt_m, 7.0 * DAYS_PER_JULIAN_YEAR) + 1.0e-12 * np.eye(n)
        y_m32 = cholesky(K_m32, lower=True) @ rng.standard_normal(n) + rng.normal(0.0, s)
        t_m32 = t + y_m32
        res_m32 = fit_and_select_oc_models(t_m32, s, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        comp_m32 = compare_deterministic_vs_stochastic_oc(res_m32, t_m32, y_m32, s, P)
        self.assertNotEqual(comp_m32.verdict, "deterministic_confirmed")
        self.assertLess(comp_m32.delta_bic_vs_stochastic, 6.0)

    def test_deterministic_ltte_quadratic_and_apsidal_confirmed_against_gp(self) -> None:
        rng = np.random.default_rng(208)
        t0, P = 2452000.0, 1.25
        eps = np.round(np.linspace(0, 2400, 56)).astype(np.int64)
        t_base = t0 + eps * P
        s = np.full(eps.size, 0.00020)

        # 1. Genuine coherent eccentric LTTE (>2.5 cycles)
        t_ltte = t_base + irwin_ltte_delay(t_base, 0.008, 1050.0, 0.45, 0.7, t0 + 250.0) + rng.normal(0.0, s)
        res_l = fit_and_select_oc_models(t_ltte, s, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        comp_l = compare_deterministic_vs_stochastic_oc(res_l, t_ltte, None, s, P)
        self.assertEqual(comp_l.verdict, "deterministic_confirmed")
        self.assertGreater(comp_l.delta_bic_vs_stochastic, 6.0)

        # 2. Genuine clean secular quadratic dP/dt
        t_quad = t_base + 4.0e-9 * (eps.astype(np.float64) ** 2) + rng.normal(0.0, s)
        res_q = fit_and_select_oc_models(t_quad, s, t0=t0, period=P, n_fap_perms=40, n_bootstrap=0)
        comp_q = compare_deterministic_vs_stochastic_oc(res_q, t_quad, None, s, P)
        self.assertEqual(comp_q.verdict, "deterministic_confirmed")
        self.assertGreater(comp_q.delta_bic_vs_stochastic, 6.0)

        # 3. Genuine joint primary + secondary apsidal motion
        P_a = 2.8
        ep_p = np.round(np.linspace(0, 1200, 26))
        ep_s = np.round(np.linspace(0, 1200, 26)) + 0.5
        wdot = (2.0 * math.pi * P_a) / (20.0 * DAYS_PER_JULIAN_YEAR)
        tp = t0 + P_a * ep_p + gimenez_bastero_apsidal_delay(0.6 + wdot * ep_p, 0.22, P_a, -1.0)
        ts = t0 + P_a * ep_s + gimenez_bastero_apsidal_delay(0.6 + wdot * ep_s, 0.22, P_a, +1.0)
        t_aps = np.concatenate([tp, ts]) + rng.normal(0.0, 0.0003, size=52)
        s_aps = np.full(52, 0.0003)
        k_aps = ["primary_minimum"] * 26 + ["secondary_minimum"] * 26
        res_a = fit_and_select_oc_models(t_aps, s_aps, t0=t0, period=P_a, kinds=k_aps, n_fap_perms=30, n_bootstrap=0)
        comp_a = compare_deterministic_vs_stochastic_oc(res_a, t_aps, None, s_aps, P_a, kinds=k_aps)
        self.assertEqual(comp_a.verdict, "deterministic_confirmed")
        self.assertGreater(comp_a.delta_bic_vs_stochastic, 20.0)

    def test_survey_band_offset_artifact_vs_true_quadratic_and_singleton_guard(self) -> None:
        rng = np.random.default_rng(309)
        t0, P = 2453000.0, 0.45
        e = np.round(np.linspace(0, 6000, 50))
        s = np.full(e.size, 6.0 / 86400.0)  # 6 s precision
        labels = ["AAVSO_V"] * 25 + ["TESS_T"] * 25

        # 1. Pure 40-second survey switchover step artifact -> MUST be caught as artifact!
        step_days = 40.0 / 86400.0
        t_art = t0 + e * P + np.where(np.arange(e.size) >= 25, step_days, 0.0) + rng.normal(0.0, s)
        res_art = fit_survey_band_offsets(t_art, s, labels, t0=t0, period=P, reference_label="AAVSO_V")
        self.assertTrue(res_art.is_survey_step_artifact)
        self.assertEqual(res_art.verdict, "survey_offset_artifact")
        self.assertAlmostEqual(res_art.offsets_days["TESS_T"] * 86400.0, 40.0, delta=6.0)

        # 2. Genuine quadratic orbital decay across disjoint surveys -> physical signal survives!
        t_true_q = t0 + e * P + 1.5e-10 * (e ** 2) + rng.normal(0.0, s)
        res_q = fit_survey_band_offsets(t_true_q, s, labels, t0=t0, period=P, reference_label="AAVSO_V")
        self.assertFalse(res_q.is_survey_step_artifact)
        self.assertIn(res_q.verdict, {"physical_signal_confirmed", "physical_plus_survey_offsets"})

        # 3. Singleton historical epoch guard (WASP-12 b analog: 1 VSX + 1 NASA + 48 TESS points)
        labels_single = ["VSX_Disc", "NASA_Ref"] + ["TESS"] * 48
        res_s = fit_survey_band_offsets(t_true_q, s, labels_single, t0=t0, period=P)
        self.assertFalse(res_s.is_survey_step_artifact)
        self.assertEqual(res_s.verdict, "physical_signal_confirmed")
        self.assertEqual(res_s.diagnostics["n_fitted_offset_groups"], 0)


if __name__ == "__main__":
    unittest.main()
