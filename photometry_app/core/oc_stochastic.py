"""Continuous-time stochastic O-C Gaussian Process null models & multi-survey offset analysis.

Standalone Round 4 breakthrough module (zero-conflict read-only consumer of `oc_models`).

Provides:
  1. Exact Cholesky GP marginal likelihoods on uneven multi-decade timestamps for 3
     astrophysically motivated stochastic period-wandering null models (generalizing
     Eddington & Plakidis 1929 and Sterne 1934):
       - `rw1_brownian`: Phase Random Walk / Brownian Motion
           Cov(u, v) = sigma_rw^2 * min(u, v)
       - `rw2_ibm`: Period Random Walk / Integrated Brownian Motion
           Cov(u, v) = sigma_ibm^2 * (min(u, v)^3 / 3 + |u - v| * min(u, v)^2 / 2)
       - `matern32`: Continuous-Time Damped Red Noise / Applegate-Lanza Magnetic Dynamo
           Cov(dt) = sigma_red^2 * (1 + sqrt(3)*|dt|/tau) * exp(-sqrt(3)*|dt|/tau)
     Each model analytically profiles the linear ephemeris (dT0, dP) via Generalized Least
     Squares (GLS) and optimizes (sigma_jit, GP hyperparameters) via exact marginal logL.
  2. `compare_deterministic_vs_stochastic_oc`: Head-to-head BIC comparison + Universal
     Kriging out-of-sample newest-season predictive log-score check pitting the winning
     deterministic O-C model (`quadratic`, `ltte_keplerian`, `piecewise_jump`,
     `apsidal_motion`, etc.) against all 3 stochastic GP nulls.
  3. `fit_survey_band_offsets`: Joint multi-survey/bandpass color-phase-lag and inter-archive
     clock-offset estimator testing whether an apparent O-C jump or parabola is actually a
     survey/bandpass step artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from photometry_app.core.oc_models import (
    DAYS_PER_JULIAN_YEAR,
    OcAnalysisResult,
    OcModelFit,
    _compute_ic,
    _predict_single_model_on_epochs,
    _profile_sigma_jit,
    _season_groups,
    fit_apsidal_motion_oc,
    fit_cubic_oc,
    fit_linear_oc,
    fit_ltte_circular_oc,
    fit_ltte_keplerian_oc,
    fit_piecewise_jump_oc,
    fit_quadratic_oc,
    fit_quadratic_plus_ltte_oc,
    gimenez_bastero_apsidal_delay,
    unwrap_oc_epochs,
)


SQRT3 = math.sqrt(3.0)


@dataclass(frozen=True)
class StochasticGpFit:
    """Fitted continuous-time stochastic GP O-C null model."""

    name: str  # "rw1_brownian", "rw2_ibm", "matern32"
    n_obs: int
    n_params: int  # includes linear mean params + sigma_jit + GP hyperparameters
    log_likelihood: float
    aicc: float
    bic: float
    sigma_jit_days: float
    params: dict[str, float]
    derived: dict[str, float]
    mean_predictions_days: np.ndarray
    gp_posterior_mean_days: np.ndarray
    gp_posterior_std_days: np.ndarray
    converged: bool = True


@dataclass(frozen=True)
class StochasticSuiteResult:
    """All 3 fitted stochastic GP null models plus white-noise linear baseline."""

    n_obs: int
    span_days: float
    linear_bic: float
    models: dict[str, StochasticGpFit]
    best_stochastic_name: str
    best_stochastic_model: StochasticGpFit
    delta_bic_stochastic_over_linear: float


@dataclass(frozen=True)
class StochasticComparisonResult:
    """Head-to-head deterministic vs stochastic GP model comparison & out-of-sample forecast check."""

    deterministic_model_name: str
    deterministic_bic: float
    best_stochastic_name: str
    best_stochastic_bic: float
    delta_bic_vs_stochastic: float  # positive => deterministic beats stochastic GP!
    stochastic_models: dict[str, StochasticGpFit]
    holdout_evaluated: bool
    holdout_n_points: int
    holdout_det_rmse_days: float
    holdout_gp_rmse_days: float
    holdout_det_logp: float
    holdout_gp_logp: float
    holdout_logp_diff: float  # logp(det) - logp(gp); positive => deterministic forecasts better!
    verdict: str  # "deterministic_confirmed", "stochastic_wandering_preferred", "ambiguous_rednoise_vs_ltte", "linear_no_signal"
    summary: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SurveyBandOffsetResult:
    """Joint multi-survey bandpass color-lag & inter-archive clock-offset vetting result."""

    reference_label: str
    unique_labels: tuple[str, ...]
    offsets_days: dict[str, float]
    offset_errors_days: dict[str, float]
    offset_sigmas: dict[str, float]
    linear_only_bic: float
    linear_plus_offsets_bic: float
    best_physical_no_offsets_name: str
    best_physical_no_offsets_bic: float
    best_physical_with_offsets_name: str
    best_physical_with_offsets_bic: float
    delta_bic_offsets_over_linear: float
    delta_bic_physical_after_offsets: float
    is_survey_step_artifact: bool
    verdict: str  # "survey_offset_artifact", "physical_signal_confirmed", "physical_plus_survey_offsets", "linear_consistent"
    corrected_times_bjd: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Continuous-time GP kernel builders & exact Cholesky GLS marginal likelihood
# ---------------------------------------------------------------------------


def _kernel_rw1_unit(u: np.ndarray) -> np.ndarray:
    """Dimensionless Brownian-motion kernel min(u_i, u_j) on u in [0, 1]."""
    return np.minimum(u[:, None], u[None, :])


def _kernel_ibm_unit(u: np.ndarray) -> np.ndarray:
    """Dimensionless Integrated Brownian Motion (period random walk) kernel on u in [0, 1].

    Exact closed-form covariance of integral_0^u W(s) ds:
        K(u, v) = min(u, v)^3 / 3 + |u - v| * min(u, v)^2 / 2
    """
    mn = np.minimum(u[:, None], u[None, :])
    diff = np.abs(u[:, None] - u[None, :])
    return (mn * mn * mn) / 3.0 + 0.5 * diff * (mn * mn)


def _kernel_matern32(dt_mat: np.ndarray, tau_days: float) -> np.ndarray:
    """Unit-variance Matérn-3/2 covariance matrix for pairwise |t_i - t_j|."""
    r = (SQRT3 / max(float(tau_days), 1.0e-6)) * dt_mat
    return (1.0 + r) * np.exp(-np.minimum(r, 60.0))


def _kernel_cross(
    kernel_name: str,
    t_a: np.ndarray,
    t_b: np.ndarray,
    t_origin: float,
    span_days: float,
    amp: float,
    tau_days: float = 1.0,
) -> np.ndarray:
    """Evaluate exact cross-covariance matrix K(t_a, t_b) in physical days^2."""
    amp2 = float(amp) * float(amp)
    if amp2 <= 0.0:
        return np.zeros((t_a.size, t_b.size), dtype=np.float64)
    if kernel_name == "rw1_brownian":
        ua = np.maximum((t_a - t_origin) / span_days, 0.0)
        ub = np.maximum((t_b - t_origin) / span_days, 0.0)
        return amp2 * np.minimum(ua[:, None], ub[None, :])
    if kernel_name == "rw2_ibm":
        ua = np.maximum((t_a - t_origin) / span_days, 0.0)
        ub = np.maximum((t_b - t_origin) / span_days, 0.0)
        mn = np.minimum(ua[:, None], ub[None, :])
        diff = np.abs(ua[:, None] - ub[None, :])
        return amp2 * ((mn * mn * mn) / 3.0 + 0.5 * diff * (mn * mn))
    if kernel_name == "matern32":
        dt = np.abs(t_a[:, None] - t_b[None, :])
        return amp2 * _kernel_matern32(dt, tau_days)
    raise ValueError(f"Unknown stochastic kernel: {kernel_name!r}")


def _gp_gls_marginal_logl(
    K: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, Any]:
    """Compute exact Gaussian marginal log-likelihood with GLS-profiled linear mean X @ beta.

    Returns (logL, beta_gls, residuals, cho_tuple).
    """
    n = y.size
    try:
        c_fac = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        # Tiny diagonal jitter stabilization for extreme near-duplicate/low-error rows
        diag_med = max(float(np.median(np.diag(K))), 1.0e-12)
        for mult in (1.0e-10, 1.0e-8, 1.0e-6):
            try:
                c_fac = cho_factor(K + (mult * diag_med) * np.eye(n), lower=True, check_finite=False)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            return -1.0e30, np.zeros(X.shape[1]), y.copy(), None

    L = c_fac[0]
    logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L), 1.0e-300))))

    Kinv_X = cho_solve(c_fac, X, check_finite=False)
    Kinv_y = cho_solve(c_fac, y, check_finite=False)
    Xt_Kinv_X = X.T @ Kinv_X + 1.0e-14 * np.eye(X.shape[1])
    Xt_Kinv_y = X.T @ Kinv_y
    try:
        beta = np.linalg.solve(Xt_Kinv_X, Xt_Kinv_y)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(Xt_Kinv_X, Xt_Kinv_y, rcond=None)

    resid = y - X @ beta
    alpha = cho_solve(c_fac, resid, check_finite=False)
    quad = float(resid @ alpha)
    if not math.isfinite(quad) or quad < 0.0:
        return -1.0e30, beta, resid, None
    ll = -0.5 * (quad + logdet + float(n) * math.log(2.0 * math.pi))
    return float(ll), beta, resid, c_fac


def _fit_single_gp_kernel(
    kernel_name: str,
    t_s: np.ndarray,
    X: np.ndarray,
    y_s: np.ndarray,
    s_s: np.ndarray,
    *,
    period_days: float,
    warm_params: dict[str, float] | None = None,
) -> StochasticGpFit:
    """Optimize hyperparameters of a single GP kernel via coarse screen + L-BFGS-B polish."""
    n = t_s.size
    t0_origin = float(t_s[0])
    span = max(float(t_s[-1] - t_s[0]), 1.0)
    u = (t_s - t0_origin) / span
    s2_obs = np.maximum(s_s * s_s, 1.0e-18)

    # White-noise scale reference from OLS linear residuals
    ols_beta, *_ = np.linalg.lstsq(X, y_s, rcond=None)
    lin_res = y_s - X @ ols_beta
    rms_lin = max(float(np.sqrt(np.mean(lin_res * lin_res))), float(np.median(s_s)), 1.0e-6)
    e_span = max(span / max(float(period_days), 1.0e-6), 1.0)

    # Exact linear baseline with sigma_jit MLE (corresponds to GP amplitude = 0)
    jit0, ll0 = _profile_sigma_jit(lin_res, s_s)
    log_jit_lo = math.log(max(float(np.min(s_s)) * 1.0e-3, 1.0e-9))
    log_jit_hi = math.log(max(rms_lin * 5.0, 1.0e-3))

    if kernel_name in {"rw1_brownian", "rw2_ibm"}:
        K_unit = _kernel_rw1_unit(u) if kernel_name == "rw1_brownian" else _kernel_ibm_unit(u)
        # Scale upper bound so K_unit * amp^2 easily spans full O-C variance
        max_k_diag = max(float(np.max(np.diag(K_unit))), 1.0e-6)
        amp_scale = rms_lin / math.sqrt(max_k_diag)
        log_amp_lo = math.log(max(amp_scale * 1.0e-4, 1.0e-9))
        log_amp_hi = math.log(max(amp_scale * 30.0, 1.0e-2))

        def _neg_ll_2d(theta: np.ndarray) -> float:
            lj, la = float(theta[0]), float(theta[1])
            jit2 = math.exp(2.0 * lj)
            amp2 = math.exp(2.0 * la)
            K = amp2 * K_unit
            K.flat[:: n + 1] += s2_obs + jit2
            ll, _, _, _ = _gp_gls_marginal_logl(K, X, y_s)
            return -ll

        bounds = [(log_jit_lo, log_jit_hi), (log_amp_lo, log_amp_hi)]
        if warm_params is not None and "amp_norm_days" in warm_params:
            w_jit = max(warm_params.get("sigma_jit_days", jit0), math.exp(log_jit_lo))
            w_amp = max(warm_params["amp_norm_days"], math.exp(log_amp_lo))
            cands = [(math.log(w_jit), math.log(w_amp))]
            maxiter = 45
        else:
            # Coarse 4x5 grid screen so we never trap at zero-jitter or zero-GP saddle points
            j_grid = np.linspace(log_jit_lo, math.log(max(jit0 * 1.5, rms_lin, math.exp(log_jit_lo) * 2.0)), 4)
            a_grid = np.linspace(math.log(max(amp_scale * 0.05, math.exp(log_amp_lo))), math.log(max(amp_scale * 6.0, math.exp(log_amp_lo) * 10.0)), 5)
            scored: list[tuple[float, float, float]] = []
            for lj in j_grid:
                for la in a_grid:
                    val = _neg_ll_2d(np.array([lj, la], dtype=np.float64))
                    scored.append((val, float(lj), float(la)))
            scored.sort(key=lambda item: item[0])
            cands = [(scored[0][1], scored[0][2])]
            if len(scored) > 1:
                cands.append((scored[1][1], scored[1][2]))
            maxiter = 75

        best_val = -ll0
        best_theta = np.array([math.log(max(jit0, math.exp(log_jit_lo))), log_amp_lo], dtype=np.float64)
        converged = True
        for lj0, la0 in cands:
            x0 = np.clip(np.array([lj0, la0], dtype=np.float64), [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
            try:
                res = minimize(_neg_ll_2d, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1.0e-8})
                if math.isfinite(float(res.fun)) and float(res.fun) < best_val:
                    best_val = float(res.fun)
                    best_theta = res.x.copy()
                    converged = bool(res.success)
            except Exception:
                continue

        # Also check exact sigma_jit = 0 boundary (important when formal errors are exact!)
        try:
            res0 = minimize(
                lambda x: _neg_ll_2d(np.array([log_jit_lo - 4.0, float(x[0])], dtype=np.float64)),
                np.array([best_theta[1]], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(log_amp_lo, log_amp_hi)],
                options={"maxiter": 40, "ftol": 1.0e-8},
            )
            if math.isfinite(float(res0.fun)) and float(res0.fun) < best_val:
                best_val = float(res0.fun)
                best_theta = np.array([log_jit_lo - 4.0, float(res0.x[0])], dtype=np.float64)
                converged = bool(res0.success)
        except Exception:
            pass

        jit_opt = 0.0 if best_theta[0] < log_jit_lo - 1.0 else math.exp(float(best_theta[0]))
        amp_opt = 0.0 if (best_val >= -ll0 - 1.0e-6) else math.exp(float(best_theta[1]))
        K_stoch = (amp_opt * amp_opt) * K_unit
        K_tot = K_stoch.copy()
        K_tot.flat[:: n + 1] += s2_obs + jit_opt * jit_opt
        ll_fin, beta_fin, resid_fin, c_fac = _gp_gls_marginal_logl(K_tot, X, y_s)

        mean_pred = X @ beta_fin
        if c_fac is not None and amp_opt > 0.0:
            alpha = cho_solve(c_fac, resid_fin, check_finite=False)
            post_mean = mean_pred + K_stoch @ alpha
            V = cho_solve(c_fac, K_stoch, check_finite=False)
            post_var = np.maximum(np.diag(K_stoch) - np.sum(K_stoch * V, axis=0), 0.0)
            post_std = np.sqrt(post_var)
        else:
            post_mean = mean_pred.copy()
            post_std = np.zeros(n, dtype=np.float64)

        n_params = int(X.shape[1]) + 2  # linear mean params + sigma_jit + sigma_stoch
        aicc, bic = _compute_ic(ll_fin, n, n_params)

        if kernel_name == "rw1_brownian":
            eps_per_cycle = amp_opt / math.sqrt(e_span)
            eps_per_yr = amp_opt / math.sqrt(max(span / DAYS_PER_JULIAN_YEAR, 1.0e-6))
            params_d = {
                "sigma_rw_norm_days": float(amp_opt),
                "amp_norm_days": float(amp_opt),
                "sigma_rw_days_per_sqrt_day": float(amp_opt / math.sqrt(span)),
                "sigma_jit_days": float(jit_opt),
            }
            derived_d = {
                "eddington_plakidis_eps_days_per_sqrt_cycle": float(eps_per_cycle),
                "eddington_plakidis_eps_sec_per_sqrt_cycle": float(eps_per_cycle * 86400.0),
                "drift_days_per_sqrt_yr": float(eps_per_yr),
            }
        else:
            eps_p_cycle = amp_opt / (e_span ** 1.5)
            eps_p_yr = amp_opt / (max(span / DAYS_PER_JULIAN_YEAR, 1.0e-6) ** 1.5)
            params_d = {
                "sigma_ibm_norm_days": float(amp_opt),
                "amp_norm_days": float(amp_opt),
                "sigma_ibm_days_per_day_3_2": float(amp_opt / (span ** 1.5)),
                "sigma_jit_days": float(jit_opt),
            }
            derived_d = {
                "period_walk_eps_days_per_sqrt_cycle": float(eps_p_cycle),
                "period_walk_rel_dP_over_P_per_sqrt_cycle": float(eps_p_cycle / max(float(period_days), 1.0e-9)),
                "sigma_ibm_days_per_yr_3_2": float(eps_p_yr),
            }

        return StochasticGpFit(
            name=kernel_name,
            n_obs=n,
            n_params=n_params,
            log_likelihood=float(ll_fin),
            aicc=float(aicc),
            bic=float(bic),
            sigma_jit_days=float(jit_opt),
            params=params_d,
            derived=derived_d,
            mean_predictions_days=mean_pred,
            gp_posterior_mean_days=post_mean,
            gp_posterior_std_days=post_std,
            converged=converged,
        )

    # Model 3: Matérn-3/2 continuous-time damped dynamo / red-noise kernel
    dt_mat = np.abs(t_s[:, None] - t_s[None, :])
    tau_lo = max(3.0 * float(period_days), 0.015 * span, 5.0)
    tau_hi = max(2.5 * span, tau_lo * 4.0)
    log_tau_lo, log_tau_hi = math.log(tau_lo), math.log(tau_hi)
    log_amp_lo = math.log(max(rms_lin * 1.0e-4, 1.0e-9))
    log_amp_hi = math.log(max(rms_lin * 12.0, 1.0e-2))

    def _neg_ll_m32(theta: np.ndarray) -> float:
        lj, la, lt = float(theta[0]), float(theta[1]), float(theta[2])
        jit2 = math.exp(2.0 * lj)
        amp2 = math.exp(2.0 * la)
        tau_v = math.exp(lt)
        K = amp2 * _kernel_matern32(dt_mat, tau_v)
        K.flat[:: n + 1] += s2_obs + jit2
        ll, _, _, _ = _gp_gls_marginal_logl(K, X, y_s)
        return -ll

    bounds_m32 = [(log_jit_lo, log_jit_hi), (log_amp_lo, log_amp_hi), (log_tau_lo, log_tau_hi)]
    if warm_params is not None and "tau_days" in warm_params and "sigma_red_days" in warm_params:
        w_jit = max(warm_params.get("sigma_jit_days", jit0), math.exp(log_jit_lo))
        w_amp = max(warm_params["sigma_red_days"], math.exp(log_amp_lo))
        w_tau = float(np.clip(warm_params["tau_days"], tau_lo * 1.01, tau_hi * 0.99))
        cands_m = [(math.log(w_jit), math.log(w_amp), math.log(w_tau))]
        maxiter_m = 55
    else:
        tau_grid = np.geomspace(max(tau_lo * 1.2, 0.04 * span), min(tau_hi * 0.85, 1.2 * span), 5)
        amp_grid = np.array([0.25 * rms_lin, 0.9 * rms_lin, 2.5 * rms_lin], dtype=np.float64)
        jit_grid = np.array([max(float(np.median(s_s)) * 0.15, math.exp(log_jit_lo) * 1.5), max(jit0 * 0.8, 0.25 * rms_lin)], dtype=np.float64)
        scored_m: list[tuple[float, float, float, float]] = []
        for tv in tau_grid:
            K_u = _kernel_matern32(dt_mat, float(tv))
            lt = math.log(float(tv))
            for av in amp_grid:
                la = math.log(max(float(av), math.exp(log_amp_lo) * 1.1))
                a2 = math.exp(2.0 * la)
                for jv in jit_grid:
                    lj = math.log(max(float(jv), math.exp(log_jit_lo) * 1.1))
                    j2 = math.exp(2.0 * lj)
                    K_try = a2 * K_u
                    K_try.flat[:: n + 1] += s2_obs + j2
                    ll_t, _, _, _ = _gp_gls_marginal_logl(K_try, X, y_s)
                    scored_m.append((-ll_t, lj, la, lt))
        scored_m.sort(key=lambda item: item[0])
        cands_m = [(scored_m[0][1], scored_m[0][2], scored_m[0][3])]
        # Also include best candidate from a distinct tau regime if available
        for item in scored_m[1:]:
            if abs(item[3] - cands_m[0][2]) > 0.6:
                cands_m.append((item[1], item[2], item[3]))
                break
        maxiter_m = 80

    best_val = -ll0
    best_theta = np.array([math.log(max(jit0, math.exp(log_jit_lo))), log_amp_lo, 0.5 * (log_tau_lo + log_tau_hi)], dtype=np.float64)
    converged = True
    for lj0, la0, lt0 in cands_m:
        x0 = np.clip(np.array([lj0, la0, lt0], dtype=np.float64), [b[0] + 1e-6 for b in bounds_m32], [b[1] - 1e-6 for b in bounds_m32])
        try:
            res = minimize(_neg_ll_m32, x0, method="L-BFGS-B", bounds=bounds_m32, options={"maxiter": maxiter_m, "ftol": 1.0e-8})
            if math.isfinite(float(res.fun)) and float(res.fun) < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()
                converged = bool(res.success)
        except Exception:
            continue

    # Check exact sigma_jit = 0 boundary for clean red-noise data
    try:
        res0 = minimize(
            lambda x: _neg_ll_m32(np.array([log_jit_lo - 4.0, float(x[0]), float(x[1])], dtype=np.float64)),
            np.array([best_theta[1], best_theta[2]], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(log_amp_lo, log_amp_hi), (log_tau_lo, log_tau_hi)],
            options={"maxiter": 45, "ftol": 1.0e-8},
        )
        if math.isfinite(float(res0.fun)) and float(res0.fun) < best_val:
            best_val = float(res0.fun)
            best_theta = np.array([log_jit_lo - 4.0, float(res0.x[0]), float(res0.x[1])], dtype=np.float64)
            converged = bool(res0.success)
    except Exception:
        pass

    jit_opt = 0.0 if best_theta[0] < log_jit_lo - 1.0 else math.exp(float(best_theta[0]))
    amp_opt = 0.0 if (best_val >= -ll0 - 1.0e-6) else math.exp(float(best_theta[1]))
    tau_opt = math.exp(float(best_theta[2]))
    K_stoch = (amp_opt * amp_opt) * _kernel_matern32(dt_mat, tau_opt)
    K_tot = K_stoch.copy()
    K_tot.flat[:: n + 1] += s2_obs + jit_opt * jit_opt
    ll_fin, beta_fin, resid_fin, c_fac = _gp_gls_marginal_logl(K_tot, X, y_s)

    mean_pred = X @ beta_fin
    if c_fac is not None and amp_opt > 0.0:
        alpha = cho_solve(c_fac, resid_fin, check_finite=False)
        post_mean = mean_pred + K_stoch @ alpha
        V = cho_solve(c_fac, K_stoch, check_finite=False)
        post_var = np.maximum(np.diag(K_stoch) - np.sum(K_stoch * V, axis=0), 0.0)
        post_std = np.sqrt(post_var)
    else:
        post_mean = mean_pred.copy()
        post_std = np.zeros(n, dtype=np.float64)

    n_params = int(X.shape[1]) + 3  # linear mean params + sigma_jit + sigma_red + tau
    aicc, bic = _compute_ic(ll_fin, n, n_params)
    return StochasticGpFit(
        name="matern32",
        n_obs=n,
        n_params=n_params,
        log_likelihood=float(ll_fin),
        aicc=float(aicc),
        bic=float(bic),
        sigma_jit_days=float(jit_opt),
        params={
            "sigma_red_days": float(amp_opt),
            "tau_days": float(tau_opt),
            "sigma_jit_days": float(jit_opt),
        },
        derived={
            "tau_years": float(tau_opt / DAYS_PER_JULIAN_YEAR),
            "sigma_red_sec": float(amp_opt * 86400.0),
            "n_coherence_lengths": float(span / max(tau_opt, 1.0e-6)),
        },
        mean_predictions_days=mean_pred,
        gp_posterior_mean_days=post_mean,
        gp_posterior_std_days=post_std,
        converged=converged,
    )


def fit_oc_random_walk_gp(
    epochs: Sequence[float] | np.ndarray,
    times_bjd: Sequence[float] | np.ndarray,
    oc_days: Sequence[float] | np.ndarray,
    oc_err_days: Sequence[float] | np.ndarray,
    period_days: float,
    *,
    is_secondary: Sequence[bool] | np.ndarray | None = None,
    warm_starts: dict[str, dict[str, float]] | None = None,
) -> StochasticSuiteResult:
    """Fit all 3 continuous-time stochastic O-C GP null models (RW1, IBM, Matérn-3/2).

    Analytically profiles the linear ephemeris (dT0, dP) — plus static eccentric
    secondary offset when `is_secondary` is supplied — via exact Cholesky GLS.
    """
    e_in = np.asarray(epochs, dtype=np.float64).reshape(-1)
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    y_in = np.asarray(oc_days, dtype=np.float64).reshape(-1)
    s_in = np.asarray(oc_err_days, dtype=np.float64).reshape(-1)
    if not (e_in.size == t_in.size == y_in.size == s_in.size):
        raise ValueError("epochs, times_bjd, oc_days, and oc_err_days must have identical lengths.")

    valid = np.isfinite(e_in) & np.isfinite(t_in) & np.isfinite(y_in)
    if int(np.sum(valid)) < 6:
        raise ValueError("Need at least 6 finite timing measurements for stochastic GP fitting.")
    s_sub = s_in[valid]
    good_s = np.isfinite(s_sub) & (s_sub > 0.0)
    fallback_s = float(np.median(s_sub[good_s])) if np.any(good_s) else max(1.0e-4 * abs(float(period_days)), 1.0e-4)
    s_clean = np.maximum(np.where(good_s, s_sub, fallback_s), 1.0e-7)

    sec_in: np.ndarray | None = None
    if is_secondary is not None:
        sec_arr = np.asarray(is_secondary, dtype=bool).reshape(-1)
        if sec_arr.size != e_in.size:
            raise ValueError("is_secondary length must match epochs.")
        sec_in = sec_arr[valid]
        if not np.any(sec_in) or np.all(sec_in):
            sec_in = None

    e_v, t_v, y_v, s_v = e_in[valid], t_in[valid], y_in[valid], s_clean
    order = np.argsort(t_v)
    e_s, t_s, y_s, s_s = e_v[order], t_v[order], y_v[order], s_v[order]
    sec_s = sec_in[order] if sec_in is not None else None

    e_c = float(np.mean(e_s))
    sc_e = max(float(np.std(e_s)), 1.0)
    u_e = (e_s - e_c) / sc_e
    if sec_s is not None:
        sgn = np.where(sec_s, 1.0, -1.0)
        X = np.column_stack([np.ones(e_s.size, dtype=np.float64), u_e, sgn])
    else:
        X = np.column_stack([np.ones(e_s.size, dtype=np.float64), u_e])

    # White-noise linear baseline BIC for reference
    lin_fit = fit_linear_oc(e_s, y_s, s_s, t0=float(t_s[0]), period=float(period_days))
    if sec_s is not None:
        # Match joint linear static-eccentric baseline when secondary minima are included
        ols_b, *_ = np.linalg.lstsq(X, y_s, rcond=None)
        _, ll_lin = _profile_sigma_jit(y_s - X @ ols_b, s_s)
        _, lin_bic = _compute_ic(ll_lin, e_s.size, 4)
    else:
        lin_bic = float(lin_fit.bic)

    ws = warm_starts or {}
    models: dict[str, StochasticGpFit] = {}
    for kname in ("rw1_brownian", "rw2_ibm", "matern32"):
        models[kname] = _fit_single_gp_kernel(
            kname,
            t_s,
            X,
            y_s,
            s_s,
            period_days=float(period_days),
            warm_params=ws.get(kname),
        )

    best_name = min(models.keys(), key=lambda nm: models[nm].bic)
    best_mod = models[best_name]
    span_days = float(t_s[-1] - t_s[0])
    return StochasticSuiteResult(
        n_obs=int(e_s.size),
        span_days=span_days,
        linear_bic=float(lin_bic),
        models=models,
        best_stochastic_name=best_name,
        best_stochastic_model=best_mod,
        delta_bic_stochastic_over_linear=float(lin_bic - best_mod.bic),
    )


# ---------------------------------------------------------------------------
# Exact Universal Kriging Out-of-Sample GP Forecast vs Deterministic Forecast
# ---------------------------------------------------------------------------


def _eval_mvnorm_logp(y_te: np.ndarray, mu_te: np.ndarray, cov_te: np.ndarray) -> float:
    n = y_te.size
    diff = y_te - mu_te
    try:
        cf = cho_factor(cov_te, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        d_med = max(float(np.median(np.diag(cov_te))), 1.0e-12)
        cf = cho_factor(cov_te + (1.0e-6 * d_med) * np.eye(n), lower=True, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1.0e-300))))
    quad = float(diff @ cho_solve(cf, diff, check_finite=False))
    return float(-0.5 * (quad + logdet + float(n) * math.log(2.0 * math.pi)))


def _gp_holdout_forecast(
    best_gp_name: str,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    t_te: np.ndarray,
    e_te: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    *,
    period_days: float,
    sec_tr: np.ndarray | None = None,
    sec_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit winning GP strictly on training seasons and compute exact Universal Kriging forecast on test season."""
    e_c = float(np.mean(e_tr))
    sc_e = max(float(np.std(e_tr)), 1.0)
    u_tr = (e_tr - e_c) / sc_e
    u_te = (e_te - e_c) / sc_e
    if sec_tr is not None and sec_te is not None:
        X_tr = np.column_stack([np.ones(e_tr.size), u_tr, np.where(sec_tr, 1.0, -1.0)])
        X_te = np.column_stack([np.ones(e_te.size), u_te, np.where(sec_te, 1.0, -1.0)])
    else:
        X_tr = np.column_stack([np.ones(e_tr.size), u_tr])
        X_te = np.column_stack([np.ones(e_te.size), u_te])

    gp_tr = _fit_single_gp_kernel(best_gp_name, t_tr, X_tr, y_tr, s_tr, period_days=period_days)
    t_origin = float(t_tr[0])
    span_tr = max(float(t_tr[-1] - t_tr[0]), 1.0)
    jit = float(gp_tr.sigma_jit_days)
    amp = float(gp_tr.params["sigma_red_days"]) if best_gp_name == "matern32" else float(gp_tr.params["amp_norm_days"])
    tau = float(gp_tr.params.get("tau_days", 1.0))

    K_tr = _kernel_cross(best_gp_name, t_tr, t_tr, t_origin, span_tr, amp, tau)
    K_tr_tot = K_tr.copy()
    K_tr_tot.flat[:: t_tr.size + 1] += np.maximum(s_tr * s_tr, 1.0e-18) + jit * jit
    _, beta_tr, resid_tr, c_fac = _gp_gls_marginal_logl(K_tr_tot, X_tr, y_tr)
    if c_fac is None:
        return np.zeros(t_te.size), np.full(t_te.size, 1.0), -1.0e30

    K_st = _kernel_cross(best_gp_name, t_te, t_tr, t_origin, span_tr, amp, tau)
    K_ss = _kernel_cross(best_gp_name, t_te, t_te, t_origin, span_tr, amp, tau)
    alpha = cho_solve(c_fac, resid_tr, check_finite=False)
    mu_te = X_te @ beta_tr + K_st @ alpha

    Kinv_Kts = cho_solve(c_fac, K_st.T, check_finite=False)
    Kinv_X = cho_solve(c_fac, X_tr, check_finite=False)
    H = X_te.T - X_tr.T @ Kinv_Kts
    Xt_Kinv_X = X_tr.T @ Kinv_X + 1.0e-14 * np.eye(X_tr.shape[1])
    try:
        mean_cov_term = H.T @ np.linalg.solve(Xt_Kinv_X, H)
    except np.linalg.LinAlgError:
        mean_cov_term = H.T @ np.linalg.lstsq(Xt_Kinv_X, H, rcond=None)[0]

    Sigma_te = K_ss - K_st @ Kinv_Kts + mean_cov_term
    Sigma_te = 0.5 * (Sigma_te + Sigma_te.T)
    Sigma_te.flat[:: t_te.size + 1] += np.maximum(s_te * s_te, 1.0e-18) + jit * jit
    std_te = np.sqrt(np.maximum(np.diag(Sigma_te), 1.0e-18))
    logp_gp = _eval_mvnorm_logp(y_te, mu_te, Sigma_te)
    return mu_te, std_te, logp_gp


def compare_deterministic_vs_stochastic_oc(
    oc_fit_result: OcAnalysisResult,
    times_bjd: Sequence[float] | np.ndarray,
    oc_days: Sequence[float] | np.ndarray | None,
    oc_err_days: Sequence[float] | np.ndarray,
    period_days: float,
    *,
    kinds: Sequence[str] | None = None,
    bic_confirm_margin: float = 6.0,
    bic_stochastic_margin: float = -2.0,
) -> StochasticComparisonResult:
    """Compare winning deterministic O-C model against continuous-time stochastic GP nulls.

    Evaluates:
      1. Exact BIC comparison `delta_bic_vs_stochastic = best_stoch_bic - best_det_bic`
         across RW1 (Brownian phase walk), RW2 (Integrated Brownian period walk), and
         Matérn-3/2 (damped magnetic dynamo red noise).
      2. Out-of-sample newest-season predictive check comparing Universal Kriging GP
         forecast log-density & RMSE against the deterministic model trained strictly on
         earlier seasons (Pulley et al. 2022/2025 predictive falsification test!).
    """
    det_name = str(oc_fit_result.best_model_name)
    det_fit = oc_fit_result.best_model
    t0_ref = float(oc_fit_result.t0_input)
    P = float(period_days)

    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    s_in = np.asarray(oc_err_days, dtype=np.float64).reshape(-1)
    valid = np.isfinite(t_in)
    t_v = t_in[valid]
    s_sub = s_in[valid]
    good_s = np.isfinite(s_sub) & (s_sub > 0.0)
    fallback_s = float(np.median(s_sub[good_s])) if np.any(good_s) else max(1.0e-4 * abs(P), 1.0e-4)
    s_v = np.maximum(np.where(good_s, s_sub, fallback_s), 1.0e-7)

    # Align exactly with the points evaluated inside `oc_fit_result` (accounting for clipped outliers or apsidal pri+sec!)
    is_apsidal = det_name == "apsidal_motion"
    sec_mask: np.ndarray | None = None
    if kinds is not None:
        k_arr = np.asarray(kinds, dtype=object).reshape(-1)[valid]
        sm = np.asarray(["secondary" in str(k).lower() for k in k_arr], dtype=bool)
        if np.any(sm) and np.any(~sm):
            sec_mask = sm

    clipped_idx = set(int(i) for i in oc_fit_result.diagnostics.get("clipped_outlier_indices", []))

    if is_apsidal and sec_mask is not None:
        # Match joint primary + secondary series used by fit_apsidal_motion_oc
        keep_mask = np.ones(t_v.size, dtype=bool)
        if clipped_idx:
            pri_pos = np.where(~sec_mask)[0]
            for ci in clipped_idx:
                if 0 <= ci < pri_pos.size:
                    keep_mask[pri_pos[ci]] = False
        t_use = t_v[keep_mask]
        s_use = s_v[keep_mask]
        sec_use = sec_mask[keep_mask]
        # If size mismatches det_fit.n_obs due to secondary outlier clipping, fall back cleanly on surviving points
        e_use = np.where(sec_use, np.round((t_use - t0_ref) / P - 0.5) + 0.5, np.round((t_use - t0_ref) / P))
        y_use = t_use - (t0_ref + P * e_use)
        # Re-evaluate deterministic apsidal fit on exact same array if lengths differ
        if t_use.size != det_fit.n_obs:
            det_fit, _, _ = fit_apsidal_motion_oc(t_use, s_use, sec_use, t0=t0_ref, period=P)
    else:
        # Primary timings only (matching oc_fit_result.unwrapped)
        if sec_mask is not None:
            t_pri = t_v[~sec_mask]
            s_pri = s_v[~sec_mask]
            y_pri_opt = np.asarray(oc_days, dtype=np.float64).reshape(-1)[valid][~sec_mask] if oc_days is not None else None
        else:
            t_pri = t_v
            s_pri = s_v
            y_pri_opt = np.asarray(oc_days, dtype=np.float64).reshape(-1)[valid] if oc_days is not None else None

        if clipped_idx and t_pri.size > len(clipped_idx) + 5:
            keep_p = np.ones(t_pri.size, dtype=bool)
            for ci in clipped_idx:
                if 0 <= ci < t_pri.size:
                    keep_p[ci] = False
            t_use = t_pri[keep_p]
            s_use = s_pri[keep_p]
            y_opt = y_pri_opt[keep_p] if y_pri_opt is not None else None
        else:
            t_use = t_pri
            s_use = s_pri
            y_opt = y_pri_opt

        if t_use.size == oc_fit_result.unwrapped.epochs.size:
            e_use = oc_fit_result.unwrapped.epochs.astype(np.float64)
            y_use = oc_fit_result.unwrapped.oc_days.astype(np.float64)
        else:
            unw = unwrap_oc_epochs(t_use, t0=t0_ref, period=P, times_err=s_use)
            e_use = unw.epochs.astype(np.float64)
            y_use = y_opt if (y_opt is not None and y_opt.size == t_use.size) else unw.oc_days
        sec_use = None

    order = np.argsort(t_use)
    t_use, e_use, y_use, s_use = t_use[order], e_use[order], y_use[order], s_use[order]
    if sec_use is not None:
        sec_use = sec_use[order]

    gp_suite = fit_oc_random_walk_gp(e_use, t_use, y_use, s_use, P, is_secondary=sec_use)
    best_gp_name = gp_suite.best_stochastic_name
    best_gp = gp_suite.best_stochastic_model
    det_bic = float(det_fit.bic)
    gp_bic = float(best_gp.bic)
    dbic_vs_stoch = float(gp_bic - det_bic)

    # Out-of-sample newest-season holdout comparison (Deterministic vs Universal Kriging GP)
    ho_eval = False
    ho_n = 0
    ho_det_rmse = float("nan")
    ho_gp_rmse = float("nan")
    ho_det_logp = float("nan")
    ho_gp_logp = float("nan")
    ho_logp_diff = 0.0

    if det_name != "linear" and t_use.size >= 14:
        groups = _season_groups(t_use)
        if len(groups) >= 3 and groups[-1].size >= 3 and (t_use.size - groups[-1].size) >= 10:
            test_idx = groups[-1]
            train_idx = np.concatenate(groups[:-1])
        else:
            n_test = max(3, int(round(0.18 * t_use.size)))
            if t_use.size - n_test >= 10:
                train_idx = np.arange(0, t_use.size - n_test)
                test_idx = np.arange(t_use.size - n_test, t_use.size)
            else:
                train_idx = np.zeros(0, dtype=np.int64)
                test_idx = np.zeros(0, dtype=np.int64)

        if train_idx.size >= 10 and test_idx.size >= 3:
            t_tr, e_tr, y_tr, s_tr = t_use[train_idx], e_use[train_idx], y_use[train_idx], s_use[train_idx]
            t_te, e_te, y_te, s_te = t_use[test_idx], e_use[test_idx], y_use[test_idx], s_use[test_idx]
            sec_tr = sec_use[train_idx] if sec_use is not None else None
            sec_te = sec_use[test_idx] if sec_use is not None else None
            try:
                # 1. Deterministic forecast trained strictly on earlier seasons
                det_ok = True
                if det_name == "apsidal_motion" and sec_tr is not None and sec_te is not None:
                    if int(np.sum(sec_tr)) >= 3 and int(np.sum(~sec_tr)) >= 3:
                        aps_tr, _, _ = fit_apsidal_motion_oc(t_tr, s_tr, sec_tr, t0=t0_ref, period=P)
                        e_c_tr = float(np.mean(e_tr))
                        sgn_te = np.where(sec_te, 1.0, -1.0)
                        w_te = float(aps_tr.params["omega0_center_rad"]) + float(aps_tr.params["omega_dot_rad_per_cycle"]) * (e_te - e_c_tr)
                        pred_det = float(aps_tr.params["dT0_center_days"]) + float(aps_tr.params["dP_s_days"]) * (e_te - e_c_tr) + gimenez_bastero_apsidal_delay(w_te, float(aps_tr.params["e"]), P, sgn_te)
                        jit_det = float(aps_tr.sigma_jit_days)
                    else:
                        det_ok = False
                else:
                    lin_tr = fit_linear_oc(e_tr, y_tr, s_tr, t0=t0_ref, period=P)
                    if det_name == "quadratic":
                        tr_fit = fit_quadratic_oc(e_tr, y_tr, s_tr, t0=t0_ref, period=P)
                    elif det_name == "cubic":
                        tr_fit = fit_cubic_oc(e_tr, y_tr, s_tr, t0=t0_ref, period=P)
                    elif det_name == "piecewise_jump":
                        tr_fit = fit_piecewise_jump_oc(e_tr, y_tr, s_tr, t0=t0_ref, period=P)
                    elif det_name == "ltte_circular":
                        tr_fit = fit_ltte_circular_oc(t_tr, e_tr, y_tr, s_tr, period_star=P, lin_fit=lin_tr)
                    elif det_name == "ltte_keplerian":
                        c_tr = fit_ltte_circular_oc(t_tr, e_tr, y_tr, s_tr, period_star=P, lin_fit=lin_tr)
                        tr_fit = fit_ltte_keplerian_oc(t_tr, e_tr, y_tr, s_tr, period_star=P, circ_fit=c_tr)
                    elif det_name == "quadratic_plus_ltte":
                        q_tr = fit_quadratic_oc(e_tr, y_tr, s_tr, t0=t0_ref, period=P)
                        tr_fit = fit_quadratic_plus_ltte_oc(t_tr, e_tr, y_tr, s_tr, period_star=P, quad_fit=q_tr)
                    else:
                        det_ok = False
                    if det_ok:
                        pred_det = _predict_single_model_on_epochs(tr_fit, e_tr, t_te, e_te, t0=t0_ref, period=P)
                        jit_det = float(tr_fit.sigma_jit_days)

                if det_ok:
                    # Exact predictive covariance for deterministic holdout (including parameter
                    # extrapolation covariance X_te Cov_beta X_te^T for polynomial/hinge models so
                    # log-predictive comparison against Universal Kriging GP is 100% symmetric!)
                    var_det_diag = np.maximum(s_te * s_te + jit_det * jit_det, 1.0e-18)
                    cov_det = np.diag(var_det_diag)
                    if det_name in {"quadratic", "cubic", "piecewise_jump"}:
                        e_c_tr = float(np.mean(e_tr))
                        sc_tr = max(float(np.std(e_tr)), 1.0)
                        u_tr_d = (e_tr - e_c_tr) / sc_tr
                        u_te_d = (e_te - e_c_tr) / sc_tr
                        if det_name == "quadratic":
                            Xd_tr = np.column_stack([np.ones(e_tr.size), u_tr_d, u_tr_d * u_tr_d])
                            Xd_te = np.column_stack([np.ones(e_te.size), u_te_d, u_te_d * u_te_d])
                        elif det_name == "cubic":
                            Xd_tr = np.column_stack([np.ones(e_tr.size), u_tr_d, u_tr_d ** 2, u_tr_d ** 3])
                            Xd_te = np.column_stack([np.ones(e_te.size), u_te_d, u_te_d ** 2, u_te_d ** 3])
                        else:
                            ej = float(tr_fit.params["E_jump"])
                            Xd_tr = np.column_stack([np.ones(e_tr.size), u_tr_d, np.maximum(0.0, (e_tr - ej) / sc_tr)])
                            Xd_te = np.column_stack([np.ones(e_te.size), u_te_d, np.maximum(0.0, (e_te - ej) / sc_tr)])
                        w_tr_d = 1.0 / np.maximum(s_tr * s_tr + jit_det * jit_det, 1.0e-18)
                        A_d = Xd_tr.T @ (Xd_tr * w_tr_d[:, None]) + 1.0e-14 * np.eye(Xd_tr.shape[1])
                        try:
                            cov_b = np.linalg.inv(A_d)
                            cov_det = cov_det + Xd_te @ cov_b @ Xd_te.T
                        except np.linalg.LinAlgError:
                            pass

                    res_det = y_te - pred_det
                    ho_det_rmse = float(np.sqrt(np.mean(res_det * res_det)))
                    ho_det_logp = _eval_mvnorm_logp(y_te, pred_det, cov_det)

                    # 2. Universal Kriging GP forecast trained strictly on earlier seasons
                    mu_gp, _, ho_gp_logp = _gp_holdout_forecast(
                        best_gp_name, t_tr, e_tr, y_tr, s_tr, t_te, e_te, y_te, s_te, period_days=P, sec_tr=sec_tr, sec_te=sec_te
                    )
                    res_gp = y_te - mu_gp
                    ho_gp_rmse = float(np.sqrt(np.mean(res_gp * res_gp)))
                    ho_logp_diff = float(ho_det_logp - ho_gp_logp)
                    ho_eval = True
                    ho_n = int(test_idx.size)
            except Exception:
                ho_eval = False

    # Scientific Verdict Logic
    if det_name == "linear":
        if gp_suite.delta_bic_stochastic_over_linear >= 10.0:
            verdict = "stochastic_wandering_preferred"
            summary = f"No deterministic signal; correlated {best_gp_name} wandering beats linear by dBIC={gp_suite.delta_bic_stochastic_over_linear:.1f}."
        else:
            verdict = "linear_no_signal"
            summary = "Consistent with constant linear ephemeris (neither deterministic nor stochastic wandering significant)."
    else:
        holdout_severe_fail = ho_eval and (ho_logp_diff < -6.0) and (ho_det_rmse > 1.75 * max(ho_gp_rmse, 1.0e-9))
        holdout_moderate_fail = ho_eval and (ho_logp_diff < -3.0) and (ho_det_rmse > 1.35 * max(ho_gp_rmse, 1.0e-9))

        # Scanned changepoint/frequency deterministic models carry a look-elsewhere trial factor
        # relative to 1-2 hyperparameter GP nulls; require +4.0 extra BIC margin to confirm!
        eff_confirm_margin = float(bic_confirm_margin) + (
            4.0 if det_name in {"piecewise_jump", "ltte_circular", "ltte_keplerian", "quadratic_plus_ltte"} else 0.0
        )

        if dbic_vs_stoch <= float(bic_stochastic_margin):
            verdict = "stochastic_wandering_preferred"
            summary = (
                f"Stochastic {best_gp_name} GP beats deterministic {det_name} "
                f"(dBIC_vs_stoch={dbic_vs_stoch:+.1f}); apparent O-C variation is consistent with period wandering / magnetic red noise."
            )
        elif dbic_vs_stoch >= eff_confirm_margin and not holdout_severe_fail:
            verdict = "deterministic_confirmed"
            summary = (
                f"Deterministic {det_name} strongly beats all stochastic GP nulls "
                f"(dBIC_vs_stoch={dbic_vs_stoch:+.1f} vs {best_gp_name})."
            )
        elif holdout_moderate_fail and dbic_vs_stoch < eff_confirm_margin:
            verdict = "stochastic_wandering_preferred"
            summary = (
                f"Deterministic {det_name} fails out-of-sample forecast vs {best_gp_name} GP "
                f"(dBIC_vs_stoch={dbic_vs_stoch:+.1f}, holdout dLogP={ho_logp_diff:+.1f})."
            )
        else:
            verdict = "ambiguous_rednoise_vs_ltte"
            summary = (
                f"Ambiguous between deterministic {det_name} and stochastic {best_gp_name} GP "
                f"(dBIC_vs_stoch={dbic_vs_stoch:+.1f}"
                + (f", holdout dLogP={ho_logp_diff:+.1f}" if ho_eval else "")
                + "); longer baseline required."
            )

    return StochasticComparisonResult(
        deterministic_model_name=det_name,
        deterministic_bic=det_bic,
        best_stochastic_name=best_gp_name,
        best_stochastic_bic=gp_bic,
        delta_bic_vs_stochastic=dbic_vs_stoch,
        stochastic_models=gp_suite.models,
        holdout_evaluated=ho_eval,
        holdout_n_points=ho_n,
        holdout_det_rmse_days=ho_det_rmse,
        holdout_gp_rmse_days=ho_gp_rmse,
        holdout_det_logp=ho_det_logp,
        holdout_gp_logp=ho_gp_logp,
        holdout_logp_diff=ho_logp_diff,
        verdict=verdict,
        summary=summary,
        diagnostics={
            "n_obs": int(t_use.size),
            "span_days": float(t_use[-1] - t_use[0]),
            "linear_bic": gp_suite.linear_bic,
            "delta_bic_stochastic_over_linear": gp_suite.delta_bic_stochastic_over_linear,
            "all_stochastic_bics": {k: float(v.bic) for k, v in gp_suite.models.items()},
            "best_gp_params": dict(best_gp.params),
            "best_gp_derived": dict(best_gp.derived),
        },
    )


# ---------------------------------------------------------------------------
# Breakthrough #2: Multi-Survey Bandpass Color-Lag & Archive Clock-Offset Estimator
# ---------------------------------------------------------------------------


def _solve_ridge_linear_with_jitter(
    X: np.ndarray,
    y: np.ndarray,
    sigma_obs: np.ndarray,
    ridge_diag: np.ndarray,
    n_iter: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve ridge-regularized WLS with simultaneous MLE sigma_jit profiling."""
    s = np.maximum(sigma_obs, 1.0e-9)
    p = X.shape[1]
    R = np.diag(ridge_diag)
    jit = 0.0
    beta = np.zeros(p, dtype=np.float64)
    cov = np.eye(p, dtype=np.float64)
    ll = -float("inf")
    for _ in range(n_iter):
        var = s * s + jit * jit
        w = 1.0 / np.maximum(var, 1.0e-18)
        A = X.T @ (X * w[:, None]) + R + 1.0e-14 * np.eye(p)
        rhs = X.T @ (y * w)
        try:
            beta = np.linalg.solve(A, rhs)
            cov = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            cov = np.linalg.pinv(A)
        resid = y - X @ beta
        jit_new, ll_new = _profile_sigma_jit(resid, s)
        ll = ll_new
        if abs(jit_new - jit) <= 1.0e-7 * max(jit, 1.0e-5):
            jit = jit_new
            break
        jit = jit_new
    return beta, cov, float(jit), float(ll)


def fit_survey_band_offsets(
    times_bjd: Sequence[float] | np.ndarray,
    times_err: Sequence[float] | np.ndarray,
    survey_or_band_labels: Sequence[str],
    *,
    t0: float,
    period: float,
    reference_label: str | None = None,
    prior_sigma_days: float | None = None,
    bic_threshold: float = 10.0,
    min_group_size: int = 3,
) -> SurveyBandOffsetResult:
    """Jointly estimate per-survey/bandpass timing offsets & test for survey step artifacts.

    Anchors `reference_label` (auto-selecting V / AAVSO_V / TESS / largest group) to 0,
    assigns free offset parameters ONLY to survey/band groups with at least `min_group_size`
    points (preventing 1-2 point historical discovery epochs from memorizing secular drift!),
    fits linear + offsets, quadratic + offsets, and piecewise_jump + offsets with a weak
    physical Gaussian L2 prior on offsets, and tests via delta-BIC whether an apparent O-C
    jump or curvature is explained by bandpass color-phase lags or archive clock offsets.
    """
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    s_in = np.asarray(times_err, dtype=np.float64).reshape(-1)
    labels_in = [str(lbl or "unknown").strip() for lbl in survey_or_band_labels]
    if not (t_in.size == s_in.size == len(labels_in)):
        raise ValueError("times_bjd, times_err, and survey_or_band_labels must have identical lengths.")
    if t_in.size < 6:
        raise ValueError("Need at least 6 valid timing points for survey/band offset analysis.")

    P = float(period)
    t0_f = float(t0)
    valid_t = np.isfinite(t_in)
    t_in = t_in[valid_t]
    s_raw = s_in[valid_t]
    labels_in = [labels_in[i] for i in range(len(labels_in)) if valid_t[i]]
    if t_in.size < 6:
        raise ValueError("Need at least 6 valid timing points for survey/band offset analysis.")
    good_s = np.isfinite(s_raw) & (s_raw > 0.0)
    fallback_s = float(np.median(s_raw[good_s])) if np.any(good_s) else max(1.0e-4 * abs(P), 1.0e-4)
    s_clean = np.maximum(np.where(good_s, s_raw, fallback_s), 1.0e-7)
    unw = unwrap_oc_epochs(t_in, t0=t0_f, period=P, times_err=s_clean)
    e = unw.epochs.astype(np.float64)
    y = unw.oc_days.astype(np.float64)
    s = s_clean
    n = t_in.size

    # Count labels & choose reference anchor
    counts: dict[str, int] = {}
    for lbl in labels_in:
        counts[lbl] = counts.get(lbl, 0) + 1
    uniq = sorted(counts.keys())
    min_grp = max(int(min_group_size), 2)

    if reference_label is not None and reference_label in counts:
        ref_lbl = str(reference_label)
    else:
        # Prefer standard optical V or TESS if present with >= min_grp points, else largest group
        preferred = ("V", "AAVSO_V", "TESS", "TESS_T", "BAV", "BAV_pe")
        ref_lbl = max(uniq, key=lambda k: counts[k])
        for pref in preferred:
            if pref in counts and counts[pref] >= min_grp:
                ref_lbl = pref
                break

    excluded_small = [lbl for lbl in uniq if lbl != ref_lbl and counts[lbl] < min_grp]
    free_labels = [lbl for lbl in uniq if lbl != ref_lbl and counts[lbl] >= min_grp]
    n_off = len(free_labels)

    # Fit physical models WITHOUT survey offsets (classic naive baseline)
    lin_no = fit_linear_oc(e, y, s, t0=t0_f, period=P)
    quad_no = fit_quadratic_oc(e, y, s, t0=t0_f, period=P)
    jump_no = fit_piecewise_jump_oc(e, y, s, t0=t0_f, period=P) if n >= 8 else lin_no
    no_off_cands = [("linear", lin_no.bic), ("quadratic", quad_no.bic), ("piecewise_jump", jump_no.bic)]
    best_phys_no_name, best_phys_no_bic = min(no_off_cands, key=lambda item: item[1])

    if n_off == 0:
        return SurveyBandOffsetResult(
            reference_label=ref_lbl,
            unique_labels=tuple(uniq),
            offsets_days={ref_lbl: 0.0},
            offset_errors_days={ref_lbl: 0.0},
            offset_sigmas={ref_lbl: 0.0},
            linear_only_bic=float(lin_no.bic),
            linear_plus_offsets_bic=float(lin_no.bic),
            best_physical_no_offsets_name=best_phys_no_name,
            best_physical_no_offsets_bic=float(best_phys_no_bic),
            best_physical_with_offsets_name=best_phys_no_name,
            best_physical_with_offsets_bic=float(best_phys_no_bic),
            delta_bic_offsets_over_linear=0.0,
            delta_bic_physical_after_offsets=float(lin_no.bic - best_phys_no_bic),
            is_survey_step_artifact=False,
            verdict="linear_consistent" if best_phys_no_name == "linear" else "physical_signal_confirmed",
            corrected_times_bjd=t_in.copy(),
            diagnostics={
                "n_groups": len(uniq),
                "n_fitted_offset_groups": 0,
                "excluded_small_groups": excluded_small,
                "group_counts": counts,
            },
        )

    # Build survey indicator matrix D (N x n_off) and gentle physical L2 prior on offsets
    D = np.zeros((n, n_off), dtype=np.float64)
    lbl_arr = np.asarray(labels_in, dtype=object)
    for j, lbl in enumerate(free_labels):
        D[lbl_arr == lbl, j] = 1.0

    sig_prior = float(prior_sigma_days) if (prior_sigma_days is not None and prior_sigma_days > 0.0) else max(0.05 * P, 5.0 * float(np.median(s)), 0.002)
    lam_prior = 1.0 / (sig_prior * sig_prior)

    e_c = float(np.mean(e))
    sc_e = max(float(np.std(e)), 1.0)
    u = (e - e_c) / sc_e

    # 1. Linear + survey offsets
    X_lin_off = np.column_stack([np.ones(n), u, D])
    ridge_lin = np.concatenate([[0.0, 0.0], np.full(n_off, lam_prior)])
    b_lo, cov_lo, jit_lo, ll_lo = _solve_ridge_linear_with_jitter(X_lin_off, y, s, ridge_lin)
    _, bic_lin_off = _compute_ic(ll_lo, n, 3 + n_off)

    # 2. Quadratic + survey offsets
    X_q_off = np.column_stack([np.ones(n), u, u * u, D])
    ridge_q = np.concatenate([[0.0, 0.0, 0.0], np.full(n_off, lam_prior)])
    b_qo, cov_qo, jit_qo, ll_qo = _solve_ridge_linear_with_jitter(X_q_off, y, s, ridge_q)
    _, bic_q_off = _compute_ic(ll_qo, n, 4 + n_off)

    # 3. Piecewise jump + survey offsets (scanned over interior epochs)
    bic_j_off = float("inf")
    b_jo = b_lo
    cov_jo = cov_lo
    if n >= 8 + n_off:
        e_min, e_max = float(np.min(e)), float(np.max(e))
        e_span = max(e_max - e_min, 1.0)
        best_ll_j = -float("inf")
        ridge_j = np.concatenate([[0.0, 0.0, 0.0], np.full(n_off, lam_prior)])
        for eb in np.linspace(e_min + 0.15 * e_span, e_max - 0.15 * e_span, 25):
            if int(np.sum(e < eb)) < 3 or int(np.sum(e > eb)) < 3:
                continue
            hinge = np.maximum(0.0, (e - float(eb)) / sc_e)
            X_j = np.column_stack([np.ones(n), u, hinge, D])
            bj_t, cj_t, _, ll_t = _solve_ridge_linear_with_jitter(X_j, y, s, ridge_j, n_iter=3)
            if ll_t > best_ll_j:
                best_ll_j = ll_t
                b_jo = bj_t
                cov_jo = cj_t
        if math.isfinite(best_ll_j):
            _, bic_j_off = _compute_ic(best_ll_j, n, 5 + n_off)

    # Select winning physical model after absorbing survey/bandpass offsets
    with_off_cands = [("linear", bic_lin_off), ("quadratic", bic_q_off)]
    if math.isfinite(bic_j_off):
        with_off_cands.append(("piecewise_jump", bic_j_off))
    best_phys_w_name, best_phys_w_bic = min(with_off_cands, key=lambda item: item[1])

    dbic_off_over_lin = float(lin_no.bic - bic_lin_off)
    dbic_phys_after_off = float(bic_lin_off - min(bic_q_off, bic_j_off))
    dbic_phys_before_off = float(lin_no.bic - min(quad_no.bic, jump_no.bic))

    # Choose parameter vector for reported offsets (from winning model with offsets)
    if best_phys_w_name == "quadratic" and dbic_phys_after_off >= bic_threshold:
        off_beta, off_cov, start_i = b_qo, cov_qo, 3
    elif best_phys_w_name == "piecewise_jump" and dbic_phys_after_off >= bic_threshold:
        off_beta, off_cov, start_i = b_jo, cov_jo, 3
    else:
        off_beta, off_cov, start_i = b_lo, cov_lo, 2

    offsets_d: dict[str, float] = {ref_lbl: 0.0}
    off_errs_d: dict[str, float] = {ref_lbl: 0.0}
    off_sigs_d: dict[str, float] = {ref_lbl: 0.0}
    for j, lbl in enumerate(free_labels):
        val = float(off_beta[start_i + j])
        err = float(math.sqrt(max(float(off_cov[start_i + j, start_i + j]), 0.0)))
        offsets_d[lbl] = val
        off_errs_d[lbl] = err
        off_sigs_d[lbl] = abs(val) / max(err, 1.0e-12)

    # Classification logic:
    # A survey step artifact occurs when:
    #   (a) linear+offsets strongly improves over plain linear (dBIC >= thresh), AND
    #   (b) physical models WITHOUT offsets appeared significant (or linear+offsets beats them), AND
    #   (c) adding quadratic/jump AFTER survey offsets is NO LONGER significant (dBIC_after < thresh)!
    offsets_significant = dbic_off_over_lin >= float(bic_threshold)
    physical_survives = dbic_phys_after_off >= float(bic_threshold)
    is_artifact = bool(
        offsets_significant
        and (not physical_survives)
        and (bic_lin_off <= best_phys_no_bic + 4.0)
    )

    if is_artifact:
        verdict = "survey_offset_artifact"
    elif physical_survives and offsets_significant:
        verdict = "physical_plus_survey_offsets"
    elif physical_survives or (dbic_phys_before_off >= float(bic_threshold) and best_phys_no_bic + 4.0 < bic_lin_off):
        verdict = "physical_signal_confirmed"
    else:
        verdict = "linear_consistent"

    corr_times = t_in.copy()
    for i, lbl in enumerate(labels_in):
        corr_times[i] -= offsets_d.get(lbl, 0.0)

    return SurveyBandOffsetResult(
        reference_label=ref_lbl,
        unique_labels=tuple(uniq),
        offsets_days=offsets_d,
        offset_errors_days=off_errs_d,
        offset_sigmas=off_sigs_d,
        linear_only_bic=float(lin_no.bic),
        linear_plus_offsets_bic=float(bic_lin_off),
        best_physical_no_offsets_name=best_phys_no_name,
        best_physical_no_offsets_bic=float(best_phys_no_bic),
        best_physical_with_offsets_name=best_phys_w_name if physical_survives else "linear",
        best_physical_with_offsets_bic=float(best_phys_w_bic),
        delta_bic_offsets_over_linear=dbic_off_over_lin,
        delta_bic_physical_after_offsets=dbic_phys_after_off,
        is_survey_step_artifact=is_artifact,
        verdict=verdict,
        corrected_times_bjd=corr_times,
        diagnostics={
            "n_groups": len(uniq),
            "n_fitted_offset_groups": n_off,
            "excluded_small_groups": excluded_small,
            "group_counts": counts,
            "prior_sigma_days": float(sig_prior),
            "quadratic_plus_offsets_bic": float(bic_q_off),
            "jump_plus_offsets_bic": float(bic_j_off),
            "delta_bic_physical_before_offsets": dbic_phys_before_off,
            "sigma_jit_linear_offsets_days": float(jit_lo),
            "sigma_jit_quad_offsets_days": float(jit_qo),
        },
    )
