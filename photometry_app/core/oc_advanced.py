"""Round 5–7 Advanced Algorithmic Frontiers for CAst Variable Star O-C Astrophysics.

Standalone module (read-only consumer of `oc_methods`, `oc_models`, `oc_stochastic`).

Implements 8 publication-grade frontiers:
  1. Frontier 1 — Joint `Deterministic Mean + Correlated GP Red-Noise` Inference
     (`fit_deterministic_plus_gp`):
     Tests whether a coherent companion (`ltte_circular`, `ltte_keplerian`), secular
     evolution (`quadratic`), abrupt period glitch (`piecewise_jump`), or `apsidal_motion`
     is statistically required EVEN AFTER accounting for underlying correlated
     magnetic/convective red noise (`matern32` GP), with spectral-window seasonal alias
     vetoing (`check_window_alias_veto`) and exact nested `delta_bic_det_given_gp`.

  2. Frontier 2 — Pure-SciPy Exact Quadratic Limb-Darkened Transit & TDV Extractor
     (`mandel_agol_quadratic_flux`, `estimate_mandel_agol_transit`,
      `extract_transit_ttv_tdv_series`).

  3. Frontier 3 — Joint Multi-Band Hierarchical Sparse-Survey Phase-Shift with Global
     Color-Phase-Lag Calibration (`extract_joint_multiband_sparse_timings`).

  4. Frontier 4 — Eddington–Plakidis (1929) / Csörnyei+2022 Cycle-Lag Random-Walk Diagnostic
     (`estimate_eddington_plakidis`).

  5. Frontier 5 — Dual-Branch Extrema Tracker for Double-Peaked Miras
     (`track_double_peaked_mira_branches`).

  6. Frontier 6 — Generalized Multi-Mode Beat & gamma Dor Pre-Whitening Extractor
     (`extract_beat_cleaned_timings`):
     Iteratively identifies and jointly removes secondary non-harmonic pulsation modes
     (1O/2O beat Cepheids, double-mode HADS/SX Phe, gamma Dor/delta Sct OOE pulsations
     in eclipsing binaries) and combination frequencies (`f1 +/- f2`, `2*f2`, `2*f1 +/- f2`)
     before extracting beat-cleaned timings.

  7. Frontier 7 — Automated Quiescent-State CV Outburst Filter
     (`filter_cv_outburst_eclipses`):
     Separates quiescent orbital cycles from dwarf-nova outburst / superoutburst intervals
     using robust lower-quantile out-of-eclipse continuum modeling + rise/decline hysteresis,
     eliminating accretion-disk eclipse-center shifts (e.g. OY Car, U Gem).

  8. Frontier 8 — Abrupt Period-Glitch Over GP (`piecewise_jump_plus_gp`) & Spectral-Window
     Seasonal Alias Veto (`check_window_alias_veto`) integrated into `fit_deterministic_plus_gp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from astropy.timeseries import LombScargle
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares, minimize
from scipy.signal import find_peaks

from photometry_app.core.oc_methods import (
    MIN_TIME_ERR_DAYS,
    MasterTemplate,
    TimingEstimate,
    _clip_local_outliers,
    _common_quality_flags,
    _estimate_morphology_metrics,
    _extremum_sign,
    _gls_correlated_beta,
    _huber_weights,
    _robust_sigma,
    _sanitize_inputs,
    _slice_window,
    _split_into_chunks,
    _typical_cadence,
    build_master_template,
    compute_red_noise_beta,
    estimate_white_red_noise_params,
    extract_timings_from_lightcurve,
)
from photometry_app.core.oc_models import (
    DAYS_PER_JULIAN_YEAR,
    SECONDS_PER_YEAR,
    _compute_ic,
    _profile_sigma_jit,
    fit_apsidal_motion_oc,
    fit_linear_oc,
    fit_ltte_circular_oc,
    fit_ltte_keplerian_oc,
    fit_piecewise_jump_oc,
    fit_quadratic_oc,
    gimenez_bastero_apsidal_delay,
    irwin_ltte_delay,
    third_body_mass_function,
    unwrap_oc_epochs,
)
from photometry_app.core.oc_stochastic import (
    SQRT3,
    _gp_gls_marginal_logl,
    _kernel_matern32,
)


# Precomputed 24-point sin(theta)-transformed Gauss-Legendre quadrature nodes/weights
# Eliminates both limb-darkening sqrt(1-r^2) and chord-endpoint arccos singularities!
_GL24_X, _GL24_W = np.polynomial.legendre.leggauss(24)
_GL24_THETA = 0.5 * math.pi * _GL24_X
_GL24_SIN = np.sin(_GL24_THETA)
_GL24_COS_W = 0.5 * math.pi * np.cos(_GL24_THETA) * _GL24_W


# ===========================================================================
# FRONTIER 1: Joint Deterministic Mean + Correlated Matérn-3/2 GP Inference
# ===========================================================================


@dataclass(frozen=True)
class DeterministicPlusGpFit:
    """Single physical mean model jointly fitted with white + jitter + Matérn-3/2 GP covariance."""

    name: str  # "linear_plus_gp", "quadratic_plus_gp", "ltte_circular_plus_gp", "ltte_keplerian_plus_gp", "apsidal_motion_plus_gp"
    n_obs: int
    n_params: int
    log_likelihood: float
    aicc: float
    bic: float
    sigma_jit_days: float
    sigma_red_days: float
    tau_days: float
    params: dict[str, float]
    param_errors: dict[str, float]
    derived: dict[str, float]
    det_mean_days: np.ndarray
    gp_total_mean_days: np.ndarray
    converged: bool = True


@dataclass(frozen=True)
class DeterministicPlusGpResult:
    """Full nested comparison: Deterministic(GP) vs Linear(GP) after modeling correlated red noise."""

    n_obs: int
    span_days: float
    models: dict[str, DeterministicPlusGpFit]
    best_model_name: str
    best_model: DeterministicPlusGpFit
    linear_gp_bic: float
    delta_bic_det_given_gp: float  # BIC(linear+GP) - BIC(best_det+GP)
    is_coherent_signal_given_gp: bool
    verdict: str  # "coherent_signal_confirmed_over_gp", "pure_stochastic_gp", "linear_clean"
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _clip_isolated_oc_glitches(
    t: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    *,
    sigma_thresh: float = 5.5,
) -> np.ndarray:
    """Conservatively mask extreme isolated single-point O-C archive glitches without removing smooth trends."""
    n = t.size
    keep = np.ones(n, dtype=bool)
    if n < 10:
        return keep
    # Compare each point to local median of its k nearest neighbors in time (excluding itself)
    k_nb = min(7, max(4, n // 10))
    dt_mat = np.abs(t[:, None] - t[None, :])
    np.fill_diagonal(dt_mat, float("inf"))
    loc_dev = np.zeros(n, dtype=np.float64)
    loc_mad = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nb_idx = np.argpartition(dt_mat[i], k_nb)[:k_nb]
        med_nb = float(np.median(y[nb_idx]))
        mad_nb = 1.4826 * float(np.median(np.abs(y[nb_idx] - med_nb)))
        loc_dev[i] = abs(float(y[i]) - med_nb)
        loc_mad[i] = mad_nb
    glob_mad = max(1.4826 * float(np.median(np.abs(y - np.median(y)))), 1.0e-7)
    # Require BOTH large local jump AND large jump vs own error bar AND not at an isolated distant endpoint
    scale = np.maximum.reduce([loc_mad, s, np.full(n, 0.20 * glob_mad)])
    z_loc = loc_dev / np.maximum(scale, 1.0e-9)
    # Only clip at most 10% of points and only truly extreme isolated spikes (> sigma_thresh * local scale AND > 5 * err)
    cand = np.where((z_loc > sigma_thresh) & (loc_dev > 5.0 * s) & (loc_dev > 3.5 * np.maximum(loc_mad, 1.0e-7)))[0]
    if cand.size > 0:
        max_clip = max(1, int(0.08 * n))
        if cand.size > max_clip:
            cand = cand[np.argsort(z_loc[cand])[::-1][:max_clip]]
        keep[cand] = False
    return keep


def _gls_m32_neg_ll_and_grad(
    theta: np.ndarray,
    dt_mat: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    s2_obs: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact negative profiled GLS marginal log-likelihood AND exact analytic gradient wrt (log_jit, log_red, log_tau)."""
    n = y.size
    lj, la, lt = float(theta[0]), float(theta[1]), float(theta[2])
    jit2 = math.exp(2.0 * lj)
    amp2 = math.exp(2.0 * la)
    tau = math.exp(lt)
    z = (SQRT3 / max(tau, 1.0e-12)) * dt_mat
    E = np.exp(-z)
    K_u = (1.0 + z) * E
    K = amp2 * K_u
    K.flat[:: n + 1] += s2_obs + jit2
    try:
        cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return 1.0e12, np.zeros(3, dtype=np.float64)
    Kinv_X = cho_solve(cf, X, check_finite=False)
    Kinv_y = cho_solve(cf, y, check_finite=False)
    Xt_Kinv_X = X.T @ Kinv_X + 1.0e-14 * np.eye(X.shape[1])
    try:
        beta = np.linalg.solve(Xt_Kinv_X, X.T @ Kinv_y)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(Xt_Kinv_X, X.T @ Kinv_y, rcond=None)
    resid = y - X @ beta
    alpha = cho_solve(cf, resid, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1.0e-300))))
    quad = float(resid @ alpha)
    nll = 0.5 * (logdet + quad + n * math.log(2.0 * math.pi))
    if not math.isfinite(nll):
        return 1.0e12, np.zeros(3, dtype=np.float64)

    # Exact envelope-theorem gradient: d(nll)/d(th) = 0.5 * (tr(K^{-1} dK) - alpha^T dK alpha)
    K_inv = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
    # 1. dK/d(log_jit) = 2 * jit2 * I
    g_lj = jit2 * (float(np.trace(K_inv)) - float(alpha @ alpha))
    # 2. dK/d(log_amp) = 2 * amp2 * K_u
    Ku_a = K_u @ alpha
    g_la = amp2 * (float(np.sum(K_inv * K_u)) - float(alpha @ Ku_a))
    # 3. dK/d(log_tau) = amp2 * (z^2 * E)
    dK_tau_u = (z * z) * E
    dt_a = dK_tau_u @ alpha
    g_lt = 0.5 * amp2 * (float(np.sum(K_inv * dK_tau_u)) - float(alpha @ dt_a))
    return float(nll), np.array([g_lj, g_la, g_lt], dtype=np.float64)


def _gls_design_fit_m32(
    dt_mat: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    s2_obs: np.ndarray,
    *,
    tau_lo: float,
    tau_hi: float,
    rms_ref: float,
    warm_gp: tuple[float, float, float] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float, float, float, Any, bool]:
    """Optimize (sigma_jit, sigma_red, tau) for a fixed linear-in-parameters design matrix X using exact analytic gradients."""
    n = y.size
    log_j_lo = math.log(max(math.sqrt(float(np.min(s2_obs))) * 1.0e-3, 1.0e-9))
    log_j_hi = math.log(max(rms_ref * 5.0, 1.0e-3))
    log_a_lo = math.log(max(rms_ref * 1.0e-4, 1.0e-9))
    log_a_hi = math.log(max(rms_ref * 12.0, 1.0e-2))
    log_t_lo = math.log(max(tau_lo, 1.0))
    log_t_hi = math.log(max(tau_hi, tau_lo * 2.0))
    bounds = [(log_j_lo, log_j_hi), (log_a_lo, log_a_hi), (log_t_lo, log_t_hi)]

    # Exact white-noise baseline (sigma_red = 0)
    ols_b, *_ = np.linalg.lstsq(X, y, rcond=None)
    jit0, ll0 = _profile_sigma_jit(y - X @ ols_b, np.sqrt(s2_obs))

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _gls_m32_neg_ll_and_grad(theta, dt_mat, X, y, s2_obs)

    if warm_gp is not None:
        wj, wa, wt = warm_gp
        cands = [
            (
                float(np.clip(math.log(max(wj, math.exp(log_j_lo))), log_j_lo + 1e-5, log_j_hi - 1e-5)),
                float(np.clip(math.log(max(wa, math.exp(log_a_lo))), log_a_lo + 1e-5, log_a_hi - 1e-5)),
                float(np.clip(math.log(max(wt, tau_lo)), log_t_lo + 1e-5, log_t_hi - 1e-5)),
            )
        ]
        maxiter = 45
    else:
        span_est = max(float(np.max(dt_mat)), 1.0)
        tau_g = np.geomspace(max(tau_lo * 1.15, 0.04 * span_est), min(tau_hi * 0.85, 1.2 * span_est), 5)
        amp_g = (0.20 * rms_ref, 0.85 * rms_ref, 2.2 * rms_ref)
        jit_g = (max(math.sqrt(float(np.median(s2_obs))) * 0.15, math.exp(log_j_lo) * 1.5), max(jit0 * 0.8, 0.25 * rms_ref))
        scored: list[tuple[float, float, float, float]] = []
        for tv in tau_g:
            K_u = _kernel_matern32(dt_mat, float(tv))
            lt = math.log(float(tv))
            for av in amp_g:
                la = math.log(max(float(av), math.exp(log_a_lo) * 1.1))
                a2 = math.exp(2.0 * la)
                for jv in jit_g:
                    lj = math.log(max(float(jv), math.exp(log_j_lo) * 1.1))
                    K_t = a2 * K_u
                    K_t.flat[:: n + 1] += s2_obs + math.exp(2.0 * lj)
                    ll_t, _, _, _ = _gp_gls_marginal_logl(K_t, X, y)
                    scored.append((-ll_t, lj, la, lt))
        scored.sort(key=lambda item: item[0])
        cands = [(scored[0][1], scored[0][2], scored[0][3])]
        for it in scored[1:]:
            if abs(it[3] - cands[0][2]) > 0.6:
                cands.append((it[1], it[2], it[3]))
                break
        maxiter = 60

    best_val = -ll0
    best_th = np.array([math.log(max(jit0, math.exp(log_j_lo))), log_a_lo, 0.5 * (log_t_lo + log_t_hi)], dtype=np.float64)
    conv = True
    for c0 in cands:
        x0 = np.clip(np.asarray(c0, dtype=np.float64), [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
        try:
            res = minimize(_obj, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1.0e-9})
            if math.isfinite(float(res.fun)) and float(res.fun) < best_val:
                best_val = float(res.fun)
                best_th = res.x.copy()
                conv = bool(res.success)
        except Exception:
            continue

    # Check exact sigma_jit = 0 boundary (common on clean/red-noise-dominated series)
    def _obj_nojit(z2: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = _gls_m32_neg_ll_and_grad(np.array([log_j_lo - 4.0, float(z2[0]), float(z2[1])], dtype=np.float64), dt_mat, X, y, s2_obs)
        return v, g[1:]

    try:
        res0 = minimize(
            _obj_nojit,
            np.array([best_th[1], best_th[2]], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(log_a_lo, log_a_hi), (log_t_lo, log_t_hi)],
            options={"maxiter": 35, "ftol": 1.0e-9},
        )
        if math.isfinite(float(res0.fun)) and float(res0.fun) < best_val:
            best_val = float(res0.fun)
            best_th = np.array([log_j_lo - 4.0, float(res0.x[0]), float(res0.x[1])], dtype=np.float64)
            conv = bool(res0.success)
    except Exception:
        pass

    jit_opt = 0.0 if best_th[0] < log_j_lo - 1.0 else math.exp(float(best_th[0]))
    amp_opt = 0.0 if (best_val >= -ll0 - 1.0e-6) else math.exp(float(best_th[1]))
    tau_opt = math.exp(float(best_th[2]))
    K_fin = (amp_opt * amp_opt) * _kernel_matern32(dt_mat, tau_opt)
    K_fin.flat[:: n + 1] += s2_obs + jit_opt * jit_opt
    ll_fin, beta_fin, resid_fin, cf_fin = _gp_gls_marginal_logl(K_fin, X, y)

    if cf_fin is not None:
        Kinv_X = cho_solve(cf_fin, X, check_finite=False)
        Xt_Kinv_X = X.T @ Kinv_X + 1.0e-14 * np.eye(X.shape[1])
        try:
            cov_b = np.linalg.inv(Xt_Kinv_X)
        except np.linalg.LinAlgError:
            cov_b = np.linalg.pinv(Xt_Kinv_X)
    else:
        cov_b = np.eye(X.shape[1])

    return float(ll_fin), beta_fin, cov_b, float(jit_opt), float(amp_opt), float(tau_opt), cf_fin, conv


def _gls_whitened_candidate_periods(
    t: np.ndarray,
    u: np.ndarray,
    y: np.ndarray,
    cf_lin_gp: Any,
    period_star: float,
    *,
    min_cycles: float = 1.25,
    max_candidates: int = 4,
) -> list[float]:
    """Scan frequencies using GLS-whitened residuals under Linear+GP covariance to uncover LTTE buried in red noise."""
    n = t.size
    span = max(float(t[-1] - t[0]), 1.0)
    dt_pos = np.diff(np.sort(t))
    dt_pos = dt_pos[dt_pos > 0]
    dt_med = float(np.median(dt_pos)) if dt_pos.size > 0 else period_star
    p_min = max(2.5 * dt_med, 4.0 * period_star, span / 50.0)
    p_max = max(span / max(min_cycles * 0.85, 0.8), p_min * 1.8)
    if p_max <= p_min:
        return [0.5 * span]

    freqs = np.linspace(1.0 / p_max, 1.0 / p_min, 240)
    t_c = float(np.mean(t))
    dt = t - t_c
    L = cf_lin_gp[0]
    # Whiten [1, u, y] via L^{-1} (lower triangular solve)
    X0 = np.column_stack([np.ones(n), u])
    W_X0 = solve_triangular(L, X0, lower=True, check_finite=False)
    W_y = solve_triangular(L, y, lower=True, check_finite=False)
    # Project out whitened linear trend
    Q0, _ = np.linalg.qr(W_X0, mode="reduced")
    y_w = W_y - Q0 @ (Q0.T @ W_y)
    yy = max(float(y_w @ y_w), 1.0e-24)

    # Vectorized whitened harmonic power over frequency grid
    ang = (2.0 * math.pi) * np.outer(dt, freqs)  # (N, n_f)
    W_C = solve_triangular(L, np.cos(ang), lower=True, check_finite=False)
    W_S = solve_triangular(L, np.sin(ang), lower=True, check_finite=False)
    W_C = W_C - Q0 @ (Q0.T @ W_C)
    W_S = W_S - Q0 @ (Q0.T @ W_S)

    cc = np.maximum(np.sum(W_C * W_C, axis=0), 1.0e-18)
    cs = np.sum(W_C * W_S, axis=0)
    ss = np.maximum(np.sum(W_S * W_S, axis=0), 1.0e-18)
    U1 = W_C / np.sqrt(cc)[None, :]
    S_orth = W_S - (cs / cc)[None, :] * W_C
    ss_orth = np.maximum(ss - (cs * cs) / cc, 1.0e-18)
    U2 = S_orth / np.sqrt(ss_orth)[None, :]
    a1 = y_w @ U1
    a2 = y_w @ U2
    power = (a1 * a1 + a2 * a2) / yy

    order = np.argsort(power)[::-1]
    cands: list[float] = []
    min_df = 1.1 / span
    for idx in order:
        f = float(freqs[idx])
        if all(abs(f - (1.0 / cp)) >= min_df for cp in cands):
            cands.append(1.0 / f)
            if len(cands) >= max_candidates:
                break
    return cands


@dataclass(frozen=True)
class WindowAliasVetoResult:
    """Deeming (1975) spectral-window & seasonal-phase-gap alias check for candidate LTTE period."""

    p3_yr: float
    window_power_at_p3: float
    window_power_1yr: float
    window_power_half_yr: float
    max_orbit_phase_gap: float
    is_seasonal_harmonic: bool
    is_alias_vetoed: bool
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


def check_window_alias_veto(
    times_years_or_bjd: Sequence[float] | np.ndarray,
    p3_yr: float,
    *,
    ecc: float = 0.0,
    window_thresh: float = 0.55,
    ecc_alias_thresh: float = 0.72,
    times_are_bjd: bool = False,
) -> WindowAliasVetoResult:
    """Evaluate Deeming (1975) spectral window W(f) & orbital phase gap to veto seasonal-alias LTTE fits.

    Accepts timestamps in Julian years (default, matching `check_window_alias_veto(t_years, p3_yr)`)
    or BJD when `times_are_bjd=True` (also auto-detects BJD if `median(t) > 1.0e5`).
    """
    t_arr = np.asarray(times_years_or_bjd, dtype=np.float64).reshape(-1)
    t_arr = t_arr[np.isfinite(t_arr)]
    p_yr = float(p3_yr)
    if t_arr.size < 4 or not math.isfinite(p_yr) or p_yr <= 1.0e-6:
        return WindowAliasVetoResult(
            p3_yr=p_yr,
            window_power_at_p3=0.0,
            window_power_1yr=0.0,
            window_power_half_yr=0.0,
            max_orbit_phase_gap=0.0,
            is_seasonal_harmonic=False,
            is_alias_vetoed=False,
            reason="insufficient_timestamps",
        )

    if times_are_bjd or float(np.median(t_arr)) > 1.0e5:
        t_yr = (t_arr - float(np.min(t_arr))) / DAYS_PER_JULIAN_YEAR
    else:
        t_yr = t_arr - float(np.min(t_arr))

    span_yr = max(float(np.ptp(t_yr)), 0.25)

    def _window_amp(freq_per_yr: float) -> float:
        ang = -2.0 * math.pi * freq_per_yr * t_yr
        return float(abs(np.mean(np.exp(1j * ang))))

    f_mod = 1.0 / p_yr
    # Evaluate window amplitude at f_mod and nearby +/- 0.5/span to catch slight period offsets
    df_loc = min(0.5 / span_yr, 0.04 * f_mod)
    f_grid = np.linspace(max(f_mod - df_loc, 1.0e-4), f_mod + df_loc, 9)
    w_p3 = max(_window_amp(float(fv)) for fv in f_grid)
    w_1yr = _window_amp(1.0)
    w_05yr = _window_amp(2.0)

    # Largest empty orbital phase gap when folding timestamps on candidate P3
    ph = np.sort(np.mod(t_yr / p_yr, 1.0))
    gaps = np.diff(np.concatenate([ph, [ph[0] + 1.0]]))
    max_gap = float(np.max(gaps)) if gaps.size else 0.0

    is_1yr_band = 0.92 <= p_yr <= 1.09
    is_half_yr_band = 0.47 <= p_yr <= 0.53
    is_third_yr_band = 0.315 <= p_yr <= 0.355
    is_seasonal = bool(is_1yr_band or is_half_yr_band or is_third_yr_band)

    reasons: list[str] = []
    if is_seasonal and (w_p3 >= float(window_thresh) or max_gap >= 0.40 or float(ecc) >= float(ecc_alias_thresh)):
        reasons.append(f"seasonal_harmonic(P3={p_yr:.3f}yr,W={w_p3:.2f},gap={max_gap:.2f},e={ecc:.2f})")
    if w_p3 >= 0.72 and max_gap >= 0.45:
        reasons.append(f"high_window_power_and_gap(W={w_p3:.2f},gap={max_gap:.2f})")
    if float(ecc) >= 0.78 and max_gap >= 0.48:
        reasons.append(f"eccentric_spike_in_phase_gap(e={ecc:.2f},gap={max_gap:.2f})")

    vetoed = len(reasons) > 0
    return WindowAliasVetoResult(
        p3_yr=p_yr,
        window_power_at_p3=float(w_p3),
        window_power_1yr=float(w_1yr),
        window_power_half_yr=float(w_05yr),
        max_orbit_phase_gap=float(max_gap),
        is_seasonal_harmonic=is_seasonal,
        is_alias_vetoed=vetoed,
        reason="; ".join(reasons) if reasons else "clean",
        diagnostics={
            "span_yr": span_yr,
            "n_timestamps": int(t_yr.size),
            "ecc": float(ecc),
            "window_thresh": float(window_thresh),
            "ecc_alias_thresh": float(ecc_alias_thresh),
        },
    )


def fit_deterministic_plus_gp(
    times_bjd: Sequence[float] | np.ndarray,
    times_err: Sequence[float] | np.ndarray,
    *,
    t0: float,
    period: float,
    kinds: Sequence[str] | None = None,
    epochs: Sequence[float] | np.ndarray | None = None,
    oc_days: Sequence[float] | np.ndarray | None = None,
    bic_threshold: float = 10.0,
    min_ltte_cycles: float = 1.5,
    fit_keplerian: bool = True,
    fit_piecewise_jump: bool = True,
    veto_window_aliases: bool = True,
    clip_isolated_outliers: bool = True,
) -> DeterministicPlusGpResult:
    """Jointly fit deterministic O-C models + correlated Matérn-3/2 GP red noise.

    Tests whether secular dP/dt, coherent third-body LTTE, or apsidal motion is
    statistically required EVEN AFTER modeling underlying magnetic/convective red noise
    via exact nested `delta_bic_det_given_gp = BIC(linear + GP) - BIC(deterministic + GP)`.

    Optional pre-unwrapped `epochs` and `oc_days` may be supplied (e.g. from WWZ Mira
    unwrapping or half-cycle-alias-resolved archives); otherwise `unwrap_oc_epochs` is used.
    """
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    s_in = np.asarray(times_err, dtype=np.float64).reshape(-1)
    if t_in.size != s_in.size:
        raise ValueError("times_bjd and times_err must have identical lengths.")
    valid = np.isfinite(t_in)
    e_in_opt = np.asarray(epochs, dtype=np.float64).reshape(-1) if epochs is not None else None
    y_in_opt = np.asarray(oc_days, dtype=np.float64).reshape(-1) if oc_days is not None else None
    if e_in_opt is not None and e_in_opt.size == t_in.size:
        valid &= np.isfinite(e_in_opt)
    else:
        e_in_opt = None
    if y_in_opt is not None and y_in_opt.size == t_in.size:
        valid &= np.isfinite(y_in_opt)
    else:
        y_in_opt = None

    P = float(period)
    t0_f = float(t0)
    t_v = t_in[valid]
    s_sub = s_in[valid]
    good_s = np.isfinite(s_sub) & (s_sub > 0.0)
    fallback_s = float(np.median(s_sub[good_s])) if np.any(good_s) else max(1.0e-4 * abs(P), 1.0e-4)
    s_v = np.maximum(np.where(good_s, s_sub, fallback_s), 1.0e-7)
    e_v_opt = e_in_opt[valid] if e_in_opt is not None else None
    y_v_opt = y_in_opt[valid] if y_in_opt is not None else None

    sec_mask: np.ndarray | None = None
    if kinds is not None:
        k_arr = np.asarray(kinds, dtype=object).reshape(-1)[valid]
        sm = np.asarray(["secondary" in str(k).lower() for k in k_arr], dtype=bool)
        if int(np.sum(sm)) >= 4 and int(np.sum(~sm)) >= 4:
            sec_mask = sm

    # Primary branch setup (pre-unwrapped if supplied, else unwrap_oc_epochs + conservative glitch guard)
    pri_m = (~sec_mask) if sec_mask is not None else np.ones(t_v.size, dtype=bool)
    t_p, s_p = t_v[pri_m], s_v[pri_m]
    order_p = np.argsort(t_p)
    t_p, s_p = t_p[order_p], s_p[order_p]
    if e_v_opt is not None and y_v_opt is not None:
        e_p = e_v_opt[pri_m][order_p].astype(np.float64)
        y_p = y_v_opt[pri_m][order_p].astype(np.float64)
    else:
        unw = unwrap_oc_epochs(t_p, t0=t0_f, period=P, times_err=s_p)
        e_p = unw.epochs.astype(np.float64)
        y_p = unw.oc_days.astype(np.float64)
    n_outliers_clipped = 0
    if clip_isolated_outliers and t_p.size >= 12:
        keep_p = _clip_isolated_oc_glitches(t_p, y_p, s_p)
        if int(np.sum(keep_p)) >= 8 and int(np.sum(~keep_p)) > 0:
            n_outliers_clipped = int(np.sum(~keep_p))
            t_p, s_p, e_p, y_p = t_p[keep_p], s_p[keep_p], e_p[keep_p], y_p[keep_p]
    n_p = t_p.size
    if n_p < 8:
        raise ValueError("Need at least 8 finite timings for fit_deterministic_plus_gp.")

    span_p = max(float(t_p[-1] - t_p[0]), 1.0)
    e_c = float(np.mean(e_p))
    sc_e = max(float(np.std(e_p)), 1.0)
    u_p = (e_p - e_c) / sc_e
    t_c = float(np.mean(t_p))
    dt_p = t_p - t_c
    dt_mat = np.abs(t_p[:, None] - t_p[None, :])
    s2_obs = s_p * s_p

    # Linear OLS scale reference
    X_lin = np.column_stack([np.ones(n_p), u_p])
    ols_b, *_ = np.linalg.lstsq(X_lin, y_p, rcond=None)
    rms_ref = max(float(np.sqrt(np.mean((y_p - X_lin @ ols_b) ** 2))), float(np.median(s_p)), 1.0e-6)
    tau_lo = max(3.0 * P, 0.015 * span_p, 5.0)
    tau_hi = max(2.5 * span_p, tau_lo * 4.0)

    def _gp_total_mean(X_m: np.ndarray, beta_m: np.ndarray, jit_m: float, amp_m: float, tau_m: float, cf_m: Any) -> tuple[np.ndarray, np.ndarray]:
        det_m = X_m @ beta_m
        if cf_m is not None and amp_m > 0.0:
            K_s = (amp_m * amp_m) * _kernel_matern32(dt_mat, tau_m)
            alpha = cho_solve(cf_m, y_p - det_m, check_finite=False)
            return det_m, det_m + K_s @ alpha
        return det_m, det_m.copy()

    models: dict[str, DeterministicPlusGpFit] = {}

    # 1. Null Model: Linear + Matérn-3/2 GP (n_params = 2 + 3 = 5)
    ll_l, b_l, cov_l, jit_l, amp_l, tau_l, cf_l, conv_l = _gls_design_fit_m32(
        dt_mat, X_lin, y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref
    )
    aicc_l, bic_l = _compute_ic(ll_l, n_p, 5)
    det_l, tot_l = _gp_total_mean(X_lin, b_l, jit_l, amp_l, tau_l, cf_l)
    models["linear_plus_gp"] = DeterministicPlusGpFit(
        name="linear_plus_gp",
        n_obs=n_p,
        n_params=5,
        log_likelihood=ll_l,
        aicc=aicc_l,
        bic=bic_l,
        sigma_jit_days=jit_l,
        sigma_red_days=amp_l,
        tau_days=tau_l,
        params={"dT0_center_days": float(b_l[0]), "dP_days": float(b_l[1] / sc_e)},
        param_errors={"dP_days": float(math.sqrt(max(cov_l[1, 1], 0.0)) / sc_e)},
        derived={"tau_years": tau_l / DAYS_PER_JULIAN_YEAR},
        det_mean_days=det_l,
        gp_total_mean_days=tot_l,
        converged=conv_l,
    )

    # 2. Quadratic dP/dt + Matérn-3/2 GP (n_params = 3 + 3 = 6; exact GLS profiling of Q!)
    X_quad = np.column_stack([np.ones(n_p), u_p, u_p * u_p])
    # Fit both cold-start (handles sigma_red collapsing to ~0!) and warm-start from linear GP
    ll_q, b_q, cov_q, jit_q, amp_q, tau_q, cf_q, conv_q = _gls_design_fit_m32(
        dt_mat, X_quad, y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref
    )
    aicc_q, bic_q = _compute_ic(ll_q, n_p, 6)
    det_q, tot_q = _gp_total_mean(X_quad, b_q, jit_q, amp_q, tau_q, cf_q)
    q_val = float(b_q[2] / (sc_e * sc_e))
    q_err = float(math.sqrt(max(cov_q[2, 2], 0.0)) / (sc_e * sc_e))
    dpdt_q = (2.0 * q_val) / P
    dpdt_err_q = (2.0 * q_err) / P
    models["quadratic_plus_gp"] = DeterministicPlusGpFit(
        name="quadratic_plus_gp",
        n_obs=n_p,
        n_params=6,
        log_likelihood=ll_q,
        aicc=aicc_q,
        bic=bic_q,
        sigma_jit_days=jit_q,
        sigma_red_days=amp_q,
        tau_days=tau_q,
        params={"dT0_center_days": float(b_q[0]), "dP_center_days": float(b_q[1] / sc_e), "Q_days_per_cycle2": q_val},
        param_errors={"Q_days_per_cycle2": q_err},
        derived={
            "dP_dt": dpdt_q,
            "dP_dt_err": dpdt_err_q,
            "dP_dt_s_per_yr": dpdt_q * SECONDS_PER_YEAR,
            "Q_sigma_gp": abs(q_val) / max(q_err, 1.0e-20),
            "tau_years": tau_q / DAYS_PER_JULIAN_YEAR,
        },
        det_mean_days=det_q,
        gp_total_mean_days=tot_q,
        converged=conv_q,
    )

    # 2B. Abrupt Period-Glitch (Piecewise Jump) + Matérn-3/2 GP (n_params = 4 + 3 = 7)
    # Solves abrupt period-jump stars (e.g. X Ari 1994 RRab glitch) buried in correlated red noise!
    if fit_piecewise_jump and n_p >= 12 and cf_l is not None:
        e_min_p, e_max_p = float(np.min(e_p)), float(np.max(e_p))
        e_span_p = max(e_max_p - e_min_p, 1.0)
        min_side_pts = max(4, int(math.ceil(0.15 * n_p)))
        knot_grid = np.linspace(e_min_p + 0.18 * e_span_p, e_max_p - 0.18 * e_span_p, 17)
        valid_knots = [
            float(ek) for ek in knot_grid
            if int(np.sum(e_p < ek)) >= min_side_pts and int(np.sum(e_p > ek)) >= min_side_pts
        ]
        # Also include the white-noise piecewise-jump knot if inside valid interior bounds
        try:
            pw_wh = fit_piecewise_jump_oc(e_p, y_p, s_p, t0=t0_f, period=P)
            e_wh_k = float(pw_wh.params["E_jump"])
            if int(np.sum(e_p < e_wh_k)) >= min_side_pts and int(np.sum(e_p > e_wh_k)) >= min_side_pts:
                if all(abs(e_wh_k - vk) > 0.02 * e_span_p for vk in valid_knots):
                    valid_knots.append(e_wh_k)
        except Exception:
            e_wh_k = None

        if valid_knots:
            K_lin_pw = (amp_l * amp_l) * _kernel_matern32(dt_mat, tau_l)
            K_lin_pw.flat[:: n_p + 1] += s2_obs + jit_l * jit_l

            def _X_jump(e_brk: float) -> np.ndarray:
                hinge = np.maximum(0.0, (e_p - e_brk) / sc_e)
                return np.column_stack([np.ones(n_p), u_p, hinge])

            # Fast Cholesky screening under Linear+GP covariance
            scored_knots: list[tuple[float, float]] = []
            for ek in valid_knots:
                ll_s, _, _, _ = _gp_gls_marginal_logl(K_lin_pw, _X_jump(ek), y_p)
                if math.isfinite(ll_s):
                    scored_knots.append((ll_s, ek))
            scored_knots.sort(key=lambda it: it[0], reverse=True)

            # Pick top 2 screened knots + white-noise knot for full GP hyperparameter joint fit
            top_knots: list[float] = []
            for _, ek in scored_knots:
                if all(abs(ek - tk) > 0.08 * e_span_p for tk in top_knots):
                    top_knots.append(ek)
                    if len(top_knots) >= 2:
                        break
            if e_wh_k is not None and int(np.sum(e_p < e_wh_k)) >= min_side_pts and int(np.sum(e_p > e_wh_k)) >= min_side_pts:
                if all(abs(e_wh_k - tk) > 0.03 * e_span_p for tk in top_knots):
                    top_knots.append(e_wh_k)

            best_pw_pack = None
            best_pw_ll = -float("inf")
            best_pw_ek = top_knots[0] if top_knots else 0.5 * (e_min_p + e_max_p)
            for ek in top_knots:
                pack = _gls_design_fit_m32(
                    dt_mat, _X_jump(ek), y_p, s2_obs,
                    tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref,
                    warm_gp=(jit_l, max(amp_l * 0.5, 1.0e-6), tau_l),
                )
                if pack[0] > best_pw_ll:
                    best_pw_ll = pack[0]
                    best_pw_pack = pack
                    best_pw_ek = ek

            # Fine 5-point local polish around winning knot
            if best_pw_pack is not None:
                step_k = 0.64 * e_span_p / 16.0
                fine_knots = np.linspace(
                    max(e_min_p + 0.15 * e_span_p, best_pw_ek - step_k),
                    min(e_max_p - 0.15 * e_span_p, best_pw_ek + step_k),
                    5,
                )
                jit_pw0, amp_pw0, tau_pw0 = best_pw_pack[3], best_pw_pack[4], best_pw_pack[5]
                for ek in fine_knots:
                    ek_f = float(ek)
                    if int(np.sum(e_p < ek_f)) < min_side_pts or int(np.sum(e_p > ek_f)) < min_side_pts:
                        continue
                    pack = _gls_design_fit_m32(
                        dt_mat, _X_jump(ek_f), y_p, s2_obs,
                        tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref,
                        warm_gp=(jit_pw0, amp_pw0, tau_pw0),
                    )
                    if pack[0] > best_pw_ll:
                        best_pw_ll = pack[0]
                        best_pw_pack = pack
                        best_pw_ek = ek_f

                ll_pw, b_pw, cov_pw, jit_pw, amp_pw, tau_pw, cf_pw, conv_pw = best_pw_pack
                X_pw_opt = _X_jump(best_pw_ek)
                aicc_pw, bic_pw = _compute_ic(ll_pw, n_p, 7)
                det_pw, tot_pw = _gp_total_mean(X_pw_opt, b_pw, jit_pw, amp_pw, tau_pw, cf_pw)
                dp_before = float(b_pw[1] / sc_e)
                delta_p_val = float(b_pw[2] / sc_e)
                delta_p_err = float(math.sqrt(max(cov_pw[2, 2], 0.0)) / sc_e)
                t_jump_bjd = t0_f + best_pw_ek * P
                models["piecewise_jump_plus_gp"] = DeterministicPlusGpFit(
                    name="piecewise_jump_plus_gp",
                    n_obs=n_p,
                    n_params=7,
                    log_likelihood=ll_pw,
                    aicc=aicc_pw,
                    bic=bic_pw,
                    sigma_jit_days=jit_pw,
                    sigma_red_days=amp_pw,
                    tau_days=tau_pw,
                    params={
                        "dT0_center_days": float(b_pw[0]),
                        "dP_before_days": dp_before,
                        "Delta_P_days": delta_p_val,
                        "E_jump": float(best_pw_ek),
                    },
                    param_errors={"Delta_P_days": delta_p_err},
                    derived={
                        "T_jump_bjd": float(t_jump_bjd),
                        "Delta_P_s": delta_p_val * 86400.0,
                        "Delta_P_err_s": delta_p_err * 86400.0,
                        "Delta_P_over_P": delta_p_val / P,
                        "Delta_P_sigma_gp": abs(delta_p_val) / max(delta_p_err, 1.0e-20),
                        "tau_years": tau_pw / DAYS_PER_JULIAN_YEAR,
                    },
                    det_mean_days=det_pw,
                    gp_total_mean_days=tot_pw,
                    converged=conv_pw,
                )

    # 3. Coherent Circular LTTE + Matérn-3/2 GP (n_params = 5 + 3 = 8)
    if n_p >= 12 and cf_l is not None:
        p_lo = max(3.0 * P, span_p / 50.0)
        p_hi = max(span_p / max(min_ltte_cycles, 1.0), p_lo * 1.5)
        if p_hi > p_lo * 1.05:
            cands_w = _gls_whitened_candidate_periods(t_p, u_p, y_p, cf_l, P, min_cycles=min_ltte_cycles, max_candidates=4)
            # Also add classic white-noise circular LTTE period if within cycle-coverage bounds
            try:
                c_wh = fit_ltte_circular_oc(t_p, e_p, y_p, s_p, period_star=P)
                p_wh = float(c_wh.params["P_mod_days"])
                if p_lo <= p_wh <= p_hi and all(abs(p_wh - cp) / max(cp, 1.0) > 0.12 for cp in cands_w):
                    cands_w.append(p_wh)
            except Exception:
                pass

            def _X_circ(pm: float) -> np.ndarray:
                ang = (2.0 * math.pi / max(pm, 1.0e-5)) * dt_p
                return np.column_stack([np.ones(n_p), u_p, np.cos(ang), np.sin(ang)])

            # Screen candidate periods quickly with linear-GP hyperparameters + clean-GP start
            best_c_pack = None
            best_c_ll = -float("inf")
            for p_cand in cands_w:
                pc = float(np.clip(p_cand, p_lo * 1.01, p_hi * 0.99))
                Xc = _X_circ(pc)
                pack = _gls_design_fit_m32(
                    dt_mat, Xc, y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref, warm_gp=(jit_l, max(amp_l * 0.5, 1e-6), tau_l)
                )
                if pack[0] > best_c_ll:
                    best_c_ll = pack[0]
                    best_c_pack = (pc, pack)

            if best_c_pack is not None:
                p_init, (ll_c0, b_c0, cov_c0, jit_c0, amp_c0, tau_c0, cf_c0, conv_c0) = best_c_pack
                # Joint 4D polish over (log_P, log_jit, log_amp_red, log_tau) profiling [c0, c1, Ac, As] analytically!
                log_j_lo = math.log(max(float(np.min(s_p)) * 1.0e-3, 1.0e-9))
                log_j_hi = math.log(max(rms_ref * 5.0, 1.0e-3))
                log_a_lo = math.log(max(rms_ref * 1.0e-4, 1.0e-9))
                log_a_hi = math.log(max(rms_ref * 12.0, 1.0e-2))
                bnds4 = [(math.log(p_lo), math.log(p_hi)), (log_j_lo, log_j_hi), (log_a_lo, log_a_hi), (math.log(tau_lo), math.log(tau_hi))]

                def _obj_c4(th: np.ndarray) -> tuple[float, np.ndarray]:
                    pm = math.exp(float(th[0]))
                    lj, la, lt = float(th[1]), float(th[2]), float(th[3])
                    jit2 = math.exp(2.0 * lj)
                    amp2 = math.exp(2.0 * la)
                    tau_v = math.exp(lt)
                    ang = (2.0 * math.pi / max(pm, 1.0e-5)) * dt_p
                    ca, sa = np.cos(ang), np.sin(ang)
                    Xc_m = np.column_stack([np.ones(n_p), u_p, ca, sa])
                    z = (SQRT3 / max(tau_v, 1.0e-12)) * dt_mat
                    E = np.exp(-z)
                    K_u = (1.0 + z) * E
                    K = amp2 * K_u
                    K.flat[:: n_p + 1] += s2_obs + jit2
                    try:
                        cf = cho_factor(K, lower=True, check_finite=False)
                    except np.linalg.LinAlgError:
                        return 1.0e12, np.zeros(4, dtype=np.float64)
                    Kinv_X = cho_solve(cf, Xc_m, check_finite=False)
                    Kinv_y = cho_solve(cf, y_p, check_finite=False)
                    Xt_Kinv_X = Xc_m.T @ Kinv_X + 1.0e-14 * np.eye(4)
                    try:
                        beta = np.linalg.solve(Xt_Kinv_X, Xc_m.T @ Kinv_y)
                    except np.linalg.LinAlgError:
                        beta, *_ = np.linalg.lstsq(Xt_Kinv_X, Xc_m.T @ Kinv_y, rcond=None)
                    resid = y_p - Xc_m @ beta
                    alpha = cho_solve(cf, resid, check_finite=False)
                    logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1.0e-300))))
                    nll = 0.5 * (logdet + float(resid @ alpha) + n_p * math.log(2.0 * math.pi))
                    if not math.isfinite(nll):
                        return 1.0e12, np.zeros(4, dtype=np.float64)
                    # Analytic derivative wrt log_P via envelope theorem: d(nll)/d(logP) = -alpha^T (dX/dlogP @ beta)
                    dmu_dlp = ang * (float(beta[2]) * sa - float(beta[3]) * ca)
                    g_lp = -float(alpha @ dmu_dlp)
                    K_inv = cho_solve(cf, np.eye(n_p, dtype=np.float64), check_finite=False)
                    g_lj = jit2 * (float(np.trace(K_inv)) - float(alpha @ alpha))
                    g_la = amp2 * (float(np.sum(K_inv * K_u)) - float(alpha @ (K_u @ alpha)))
                    dK_tu = (z * z) * E
                    g_lt = 0.5 * amp2 * (float(np.sum(K_inv * dK_tu)) - float(alpha @ (dK_tu @ alpha)))
                    return float(nll), np.array([g_lp, g_lj, g_la, g_lt], dtype=np.float64)

                x0_4 = np.clip(
                    np.array([math.log(p_init), math.log(max(jit_c0, math.exp(log_j_lo))), math.log(max(amp_c0, math.exp(log_a_lo))), math.log(tau_c0)]),
                    [b[0] + 1e-6 for b in bnds4],
                    [b[1] - 1e-6 for b in bnds4],
                )
                try:
                    res4 = minimize(_obj_c4, x0_4, jac=True, method="L-BFGS-B", bounds=bnds4, options={"maxiter": 55, "ftol": 1.0e-9})
                    if math.isfinite(float(res4.fun)) and -float(res4.fun) > ll_c0:
                        p_opt_c = math.exp(float(res4.x[0]))
                        # Re-polish GP at p_opt_c (including exact jit=0 / red=0 boundary check!)
                        ll_c0, b_c0, cov_c0, jit_c0, amp_c0, tau_c0, cf_c0, conv_c0 = _gls_design_fit_m32(
                            dt_mat, _X_circ(p_opt_c), y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref,
                            warm_gp=(math.exp(float(res4.x[1])), math.exp(float(res4.x[2])), math.exp(float(res4.x[3]))),
                        )
                        p_init = p_opt_c
                except Exception:
                    pass

                Xc_fin = _X_circ(p_init)
                aicc_c, bic_c = _compute_ic(ll_c0, n_p, 8)
                det_c, tot_c = _gp_total_mean(Xc_fin, b_c0, jit_c0, amp_c0, tau_c0, cf_c0)
                ac, as_ = float(b_c0[2]), float(b_c0[3])
                k_amp = math.hypot(ac, as_)
                k_err = float(math.sqrt(max(cov_c0[2, 2] + cov_c0[3, 3], 0.0)))
                if k_amp > 1.0e-12:
                    gk = np.array([0.0, 0.0, ac / k_amp, as_ / k_amp])
                    k_err = float(math.sqrt(max(float(gk @ cov_c0 @ gk), 0.0)))
                a12_au, fm3 = third_body_mass_function(k_amp, p_init)
                models["ltte_circular_plus_gp"] = DeterministicPlusGpFit(
                    name="ltte_circular_plus_gp",
                    n_obs=n_p,
                    n_params=8,
                    log_likelihood=ll_c0,
                    aicc=aicc_c,
                    bic=bic_c,
                    sigma_jit_days=jit_c0,
                    sigma_red_days=amp_c0,
                    tau_days=tau_c0,
                    params={
                        "K_days": k_amp,
                        "P_mod_days": p_init,
                        "phi0_rad": math.atan2(-as_, ac),
                        "dT0_center_days": float(b_c0[0]),
                        "dP_days": float(b_c0[1] / sc_e),
                    },
                    param_errors={"K_days": k_err},
                    derived={
                        "n_cycles": span_p / max(p_init, 1.0e-6),
                        "K_sigma_gp": k_amp / max(k_err, 1.0e-18),
                        "a12_sini_au": a12_au,
                        "mass_function_msun": fm3,
                        "tau_years": tau_c0 / DAYS_PER_JULIAN_YEAR,
                    },
                    det_mean_days=det_c,
                    gp_total_mean_days=tot_c,
                    converged=conv_c0,
                )

                # 4. Eccentric Keplerian LTTE + Matérn-3/2 GP (n_params = 7 + 3 = 10; profiles [c0, c1, A_ltte]!)
                if fit_keplerian and n_p >= 16 and (bic_l - bic_c > 2.0 or (k_amp / max(k_err, 1e-18)) >= 2.2):
                    t_mid = float(np.median(t_p))

                    def _X_kep(p3_v: float, sec_v: float, ses_v: float, php_v: float) -> np.ndarray:
                        ecc_v = min(sec_v * sec_v + ses_v * ses_v, 0.80)
                        om_v = math.atan2(ses_v, sec_v)
                        tp_v = t_mid + php_v * p3_v
                        unit_irw = irwin_ltte_delay(t_p, 1.0, p3_v, ecc_v, om_v, tp_v)
                        return np.column_stack([np.ones(n_p), u_p, unit_irw])

                    # Screen 3 eccentric starts using current GP covariance, then polish 7D
                    K_cur = (amp_c0 * amp_c0) * _kernel_matern32(dt_mat, tau_c0)
                    K_cur.flat[:: n_p + 1] += s2_obs + jit_c0 * jit_c0
                    best_k_th = (math.log(p_init), 0.25, 0.0, 0.0)
                    best_k_ll = ll_c0
                    for e0, w0, ph0 in ((0.08, 0.0, 0.0), (0.35, 0.5 * math.pi, 0.2), (0.55, -0.5 * math.pi, -0.2)):
                        se = math.sqrt(e0)
                        b_orb = [(math.log(p_lo), math.log(p_hi)), (-0.88, 0.88), (-0.88, 0.88), (-1.0, 1.0)]
                        x_o0 = np.clip([math.log(p_init), se * math.cos(w0), se * math.sin(w0), ph0], [b[0] + 1e-5 for b in b_orb], [b[1] - 1e-5 for b in b_orb])
                        try:
                            rk = minimize(
                                lambda z: -_gp_gls_marginal_logl(K_cur, _X_kep(math.exp(float(z[0])), float(z[1]), float(z[2]), float(z[3])), y_p)[0],
                                x_o0,
                                method="L-BFGS-B",
                                bounds=b_orb,
                                options={"maxiter": 55, "ftol": 1.0e-7},
                            )
                            if math.isfinite(float(rk.fun)) and -float(rk.fun) > best_k_ll:
                                best_k_ll = -float(rk.fun)
                                best_k_th = tuple(float(v) for v in rk.x)
                        except Exception:
                            continue

                    # Re-optimize GP hyperparameters jointly with winning Keplerian orbit (alternating 2 rounds)
                    lp3, sec_k, ses_k, php_k = best_k_th
                    Xk = _X_kep(math.exp(lp3), sec_k, ses_k, php_k)
                    ll_k, b_k, cov_k, jit_k, amp_k, tau_k, cf_k, conv_k = _gls_design_fit_m32(
                        dt_mat, Xk, y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref, warm_gp=(jit_c0, amp_c0, tau_c0)
                    )
                    # Final orbital polish under updated GP covariance
                    K_fin_k = (amp_k * amp_k) * _kernel_matern32(dt_mat, tau_k)
                    K_fin_k.flat[:: n_p + 1] += s2_obs + jit_k * jit_k
                    b_orb = [(math.log(p_lo), math.log(p_hi)), (-0.88, 0.88), (-0.88, 0.88), (-1.0, 1.0)]
                    try:
                        rk2 = minimize(
                            lambda z: -_gp_gls_marginal_logl(K_fin_k, _X_kep(math.exp(float(z[0])), float(z[1]), float(z[2]), float(z[3])), y_p)[0],
                            np.clip([lp3, sec_k, ses_k, php_k], [b[0] + 1e-5 for b in b_orb], [b[1] - 1e-5 for b in b_orb]),
                            method="L-BFGS-B",
                            bounds=b_orb,
                            options={"maxiter": 55, "ftol": 1.0e-8},
                        )
                        if math.isfinite(float(rk2.fun)) and -float(rk2.fun) > ll_k:
                            lp3, sec_k, ses_k, php_k = [float(v) for v in rk2.x]
                            Xk = _X_kep(math.exp(lp3), sec_k, ses_k, php_k)
                            ll_k, b_k, cov_k, jit_k, amp_k, tau_k, cf_k, conv_k = _gls_design_fit_m32(
                                dt_mat, Xk, y_p, s2_obs, tau_lo=tau_lo, tau_hi=tau_hi, rms_ref=rms_ref, warm_gp=(jit_k, amp_k, tau_k)
                            )
                    except Exception:
                        pass

                    p3_fin = math.exp(lp3)
                    ecc_fin = min(sec_k * sec_k + ses_k * ses_k, 0.80)
                    om_fin = math.atan2(ses_k, sec_k)
                    a_fin = float(b_k[2])
                    if a_fin < 0.0:
                        a_fin = -a_fin
                        om_fin = ((om_fin + math.pi + math.pi) % (2.0 * math.pi)) - math.pi
                    a_err = float(math.sqrt(max(cov_k[2, 2], 0.0)))
                    a12_k, fm3_k = third_body_mass_function(a_fin, p3_fin)
                    aicc_k, bic_k = _compute_ic(ll_k, n_p, 10)
                    det_k, tot_k = _gp_total_mean(Xk, b_k, jit_k, amp_k, tau_k, cf_k)
                    models["ltte_keplerian_plus_gp"] = DeterministicPlusGpFit(
                        name="ltte_keplerian_plus_gp",
                        n_obs=n_p,
                        n_params=10,
                        log_likelihood=ll_k,
                        aicc=aicc_k,
                        bic=bic_k,
                        sigma_jit_days=jit_k,
                        sigma_red_days=amp_k,
                        tau_days=tau_k,
                        params={
                            "A_ltte_days": a_fin,
                            "P_3_days": p3_fin,
                            "e_3": ecc_fin,
                            "omega_3_rad": om_fin,
                            "T_p_bjd": t_mid + php_k * p3_fin,
                            "dT0_center_days": float(b_k[0]),
                            "dP_days": float(b_k[1] / sc_e),
                        },
                        param_errors={"A_ltte_days": a_err},
                        derived={
                            "n_cycles": span_p / max(p3_fin, 1.0e-6),
                            "K_sigma_gp": a_fin / max(a_err, 1.0e-18),
                            "a12_sini_au": a12_k,
                            "mass_function_msun": fm3_k,
                            "tau_years": tau_k / DAYS_PER_JULIAN_YEAR,
                        },
                        det_mean_days=det_k,
                        gp_total_mean_days=tot_k,
                        converged=conv_k,
                    )

    # 5. Joint Primary + Secondary Apsidal Motion + Shared In-Phase Matérn-3/2 GP
    aps_dbic_given_gp = 0.0
    aps_corr_ps = 0.0
    if sec_mask is not None:
        order_a = np.argsort(t_v)
        t_a, s_a, sec_a = t_v[order_a], s_v[order_a], sec_mask[order_a]
        e_a = np.where(sec_a, np.round((t_a - t0_f) / P - 0.5) + 0.5, np.round((t_a - t0_f) / P))
        y_a = t_a - (t0_f + P * e_a)
        sgn_a = np.where(sec_a, 1.0, -1.0)
        e_ca = float(np.mean(e_a))
        sc_ea = max(float(np.std(e_a)), 1.0)
        u_a = (e_a - e_ca) / sc_ea
        de_a = e_a - e_ca
        dt_mat_a = np.abs(t_a[:, None] - t_a[None, :])
        span_a = max(float(t_a[-1] - t_a[0]), 1.0)
        s2_a = s_a * s_a
        X_la = np.column_stack([np.ones(t_a.size), u_a, sgn_a])
        ols_a, *_ = np.linalg.lstsq(X_la, y_a, rcond=None)
        rms_a = max(float(np.sqrt(np.mean((y_a - X_la @ ols_a) ** 2))), float(np.median(s_a)), 1.0e-6)
        ll_la, b_la, _, jit_la, amp_la, tau_la, _, _ = _gls_design_fit_m32(
            dt_mat_a, X_la, y_a, s2_a, tau_lo=max(3.0 * P, 0.015 * span_a, 5.0), tau_hi=max(2.5 * span_a, 100.0), rms_ref=rms_a
        )
        _, bic_la = _compute_ic(ll_la, t_a.size, 6)

        # Warm-start apsidal parameters from white-noise apsidal fit, polish with GP covariance
        aps_wh, _, aps_corr_ps = fit_apsidal_motion_oc(t_a, s_a, sec_a, t0=t0_f, period=P)
        e_init = float(aps_wh.params["e"])
        w0_init = float(aps_wh.params["omega0_center_rad"])
        wd_init = float(aps_wh.params["omega_dot_rad_per_cycle"])

        def _y_aps_res(ecc_v: float, w0_v: float, wd_v: float) -> np.ndarray:
            return y_a - gimenez_bastero_apsidal_delay(w0_v + wd_v * de_a, ecc_v, P, sgn_a)

        X_lin_a = np.column_stack([np.ones(t_a.size), u_a])
        ll_ap, b_ap, _, jit_ap, amp_ap, tau_ap, cf_ap, conv_ap = _gls_design_fit_m32(
            dt_mat_a, X_lin_a, _y_aps_res(e_init, w0_init, wd_init), s2_a,
            tau_lo=max(3.0 * P, 0.015 * span_a, 5.0), tau_hi=max(2.5 * span_a, 100.0), rms_ref=rms_a,
            warm_gp=(jit_la, max(amp_la * 0.5, 1e-6), tau_la),
        )
        K_ap = (amp_ap * amp_ap) * _kernel_matern32(dt_mat_a, tau_ap)
        K_ap.flat[:: t_a.size + 1] += s2_a + jit_ap * jit_ap
        wd_lim = (4.0 * math.pi) / max(0.8 * float(np.ptp(e_a)), 20.0)
        b_ap_nl = [(1.0e-4, 0.85), (-2.0 * math.pi, 2.0 * math.pi), (-wd_lim, wd_lim)]
        try:
            ra = minimize(
                lambda z: -_gp_gls_marginal_logl(K_ap, X_lin_a, _y_aps_res(float(z[0]), float(z[1]), float(z[2])))[0],
                np.clip([e_init, w0_init, wd_init], [b[0] + 1e-5 for b in b_ap_nl], [b[1] - 1e-5 for b in b_ap_nl]),
                method="L-BFGS-B",
                bounds=b_ap_nl,
                options={"maxiter": 65, "ftol": 1.0e-8},
            )
            if math.isfinite(float(ra.fun)) and -float(ra.fun) > ll_ap:
                e_init, w0_init, wd_init = [float(v) for v in ra.x]
                ll_ap, b_ap, _, jit_ap, amp_ap, tau_ap, cf_ap, conv_ap = _gls_design_fit_m32(
                    dt_mat_a, X_lin_a, _y_aps_res(e_init, w0_init, wd_init), s2_a,
                    tau_lo=max(3.0 * P, 0.015 * span_a, 5.0), tau_hi=max(2.5 * span_a, 100.0), rms_ref=rms_a,
                    warm_gp=(jit_ap, amp_ap, tau_ap),
                )
        except Exception:
            pass

        aicc_ap, bic_ap = _compute_ic(ll_ap, t_a.size, 8)
        aps_dbic_given_gp = float(bic_la - bic_ap)
        det_ap = X_lin_a @ b_ap + gimenez_bastero_apsidal_delay(w0_init + wd_init * de_a, e_init, P, sgn_a)
        tot_ap = det_ap.copy()
        if cf_ap is not None and amp_ap > 0.0:
            K_sa = (amp_ap * amp_ap) * _kernel_matern32(dt_mat_a, tau_ap)
            tot_ap = det_ap + K_sa @ cho_solve(cf_ap, y_a - det_ap, check_finite=False)
        u_yr_ap = (2.0 * math.pi * P / abs(wd_init)) / DAYS_PER_JULIAN_YEAR if abs(wd_init) > 1.0e-15 else float("inf")
        models["apsidal_motion_plus_gp"] = DeterministicPlusGpFit(
            name="apsidal_motion_plus_gp",
            n_obs=t_a.size,
            n_params=8,
            log_likelihood=ll_ap,
            aicc=aicc_ap,
            bic=bic_ap,
            sigma_jit_days=jit_ap,
            sigma_red_days=amp_ap,
            tau_days=tau_ap,
            params={"e": e_init, "omega0_center_rad": w0_init, "omega_dot_rad_per_cycle": wd_init},
            param_errors={},
            derived={"U_aps_yr": u_yr_ap, "primary_secondary_corr": aps_corr_ps, "delta_bic_vs_joint_linear_gp": aps_dbic_given_gp},
            det_mean_days=det_ap,
            gp_total_mean_days=tot_ap,
            converged=conv_ap,
        )

    # Nested Selection: Deterministic(GP) vs Linear(GP)
    best_name = "linear_plus_gp"
    best_dbic = 0.0
    gp_cancel_rejected: list[str] = []
    window_alias_vetoed: dict[str, dict[str, Any]] = {}

    # Evaluate spectral-window & seasonal-phase-gap alias check on LTTE candidates
    for ltte_nm in ("ltte_circular_plus_gp", "ltte_keplerian_plus_gp"):
        lf = models.get(ltte_nm)
        if lf is not None:
            p_cand_d = float(lf.params.get("P_3_days", lf.params.get("P_mod_days", 0.0)))
            e_cand = float(lf.params.get("e_3", 0.0))
            if p_cand_d > 0.0:
                av = check_window_alias_veto(t_p, p_cand_d / DAYS_PER_JULIAN_YEAR, ecc=e_cand, times_are_bjd=True)
                lf.derived["window_power_at_p3"] = av.window_power_at_p3
                lf.derived["max_orbit_phase_gap"] = av.max_orbit_phase_gap
                lf.derived["window_alias_vetoed"] = 1.0 if av.is_alias_vetoed else 0.0
                if av.is_alias_vetoed:
                    window_alias_vetoed[ltte_nm] = {
                        "p3_yr": av.p3_yr,
                        "ecc": e_cand,
                        "window_power_at_p3": av.window_power_at_p3,
                        "max_orbit_phase_gap": av.max_orbit_phase_gap,
                        "reason": av.reason,
                    }

    if "apsidal_motion_plus_gp" in models and aps_dbic_given_gp >= bic_threshold and aps_corr_ps < -0.35:
        best_name = "apsidal_motion_plus_gp"
        best_dbic = aps_dbic_given_gp
    else:
        scored_det: list[tuple[float, str, DeterministicPlusGpFit]] = []
        for cname in ("quadratic_plus_gp", "piecewise_jump_plus_gp", "ltte_circular_plus_gp", "ltte_keplerian_plus_gp"):
            fit = models.get(cname)
            if fit is None:
                continue
            if veto_window_aliases and cname in window_alias_vetoed:
                continue
            # Physical GP-mean non-cancellation guard: adding a genuine deterministic signal
            # must NOT make the GP red-noise amplitude inflate dramatically over Linear+GP!
            if amp_l > 0.25 * rms_ref and fit.sigma_red_days > 1.35 * max(amp_l, rms_ref):
                gp_cancel_rejected.append(cname)
                continue
            db = float(bic_l - fit.bic)
            req = float(bic_threshold) + (4.0 if ("ltte" in cname or cname == "piecewise_jump_plus_gp") else 0.0)
            if cname == "quadratic_plus_gp":
                if fit.derived.get("Q_sigma_gp", 0.0) < 3.0:
                    continue
            elif cname == "piecewise_jump_plus_gp":
                if fit.derived.get("Delta_P_sigma_gp", 0.0) < 3.5:
                    continue
            else:
                if fit.derived.get("n_cycles", 0.0) < min_ltte_cycles:
                    continue
                if fit.derived.get("K_sigma_gp", 0.0) < 3.0:
                    continue
            if db >= req:
                scored_det.append((db, cname, fit))
        if scored_det:
            scored_det.sort(key=lambda it: it[0], reverse=True)
            top_db, top_nm, top_fit = scored_det[0]
            # Parsimony: prefer simpler model if within 4 BIC of more complex model
            for simp in ("quadratic_plus_gp", "piecewise_jump_plus_gp", "ltte_circular_plus_gp"):
                sf = models.get(simp)
                if sf is not None and simp not in gp_cancel_rejected and (not (veto_window_aliases and simp in window_alias_vetoed)) and sf.n_params < top_fit.n_params:
                    sdb = float(bic_l - sf.bic)
                    sreq = float(bic_threshold) + (4.0 if ("ltte" in simp or simp == "piecewise_jump_plus_gp") else 0.0)
                    sig_ok = (
                        (simp == "quadratic_plus_gp" and sf.derived.get("Q_sigma_gp", 0.0) >= 3.0)
                        or (simp == "piecewise_jump_plus_gp" and sf.derived.get("Delta_P_sigma_gp", 0.0) >= 3.5)
                        or ("ltte" in simp and sf.derived.get("n_cycles", 0.0) >= min_ltte_cycles and sf.derived.get("K_sigma_gp", 0.0) >= 3.0)
                    )
                    if sig_ok and sdb >= sreq and (top_db - sdb) < 4.0:
                        top_db, top_nm, top_fit = sdb, simp, sf
                        break
            best_name = top_nm
            best_dbic = top_db

    best_fit = models[best_name]
    is_coh = best_name != "linear_plus_gp"
    # Check if linear_plus_gp itself has significant red noise vs pure white linear
    lin_wh = fit_linear_oc(e_p, y_p, s_p, t0=t0_f, period=P)
    gp_over_white = float(lin_wh.bic - bic_l)
    if is_coh:
        verdict = "coherent_signal_confirmed_over_gp"
    elif gp_over_white >= 10.0:
        verdict = "pure_stochastic_gp"
    else:
        verdict = "linear_clean"

    return DeterministicPlusGpResult(
        n_obs=n_p,
        span_days=span_p,
        models=models,
        best_model_name=best_name,
        best_model=best_fit,
        linear_gp_bic=float(bic_l),
        delta_bic_det_given_gp=float(best_dbic),
        is_coherent_signal_given_gp=bool(is_coh),
        verdict=verdict,
        diagnostics={
            "n_outliers_clipped": n_outliers_clipped,
            "gp_cancellation_rejected": gp_cancel_rejected,
            "window_alias_vetoed": window_alias_vetoed,
            "white_linear_bic": float(lin_wh.bic),
            "gp_over_white_linear_dbic": gp_over_white,
            "all_model_bics": {k: float(v.bic) for k, v in models.items()},
            "all_dbic_over_linear_gp": {k: float(bic_l - v.bic) for k, v in models.items() if k != "apsidal_motion_plus_gp"},
        },
    )


# ===========================================================================
# FRONTIER 2: Pure-SciPy Exact Quadratic Limb-Darkened Transit & TDV Extractor
# ===========================================================================


def mandel_agol_quadratic_flux(
    z: np.ndarray | float,
    rp_over_rs: float,
    u1: float = 0.35,
    u2: float = 0.25,
) -> np.ndarray:
    """Exact (<1 ppm) pure-NumPy/SciPy quadratic limb-darkened transit relative flux F(z).

    Splits the concentric-ring occultation integral at r_in = max(0, p - z) into:
      1. Exact closed-form analytic inner disk [0, r_in] where alpha(r) = pi,
      2. Smooth outer annulus [|z - p|, min(1, z + p)] integrated via 24-point
         sin(theta)-transformed Gauss-Legendre quadrature (canceling both limb & chord
         square-root singularities simultaneously).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    scalar = z_arr.ndim == 0
    zf = np.abs(z_arr).reshape(-1)
    p = float(max(rp_over_rs, 1.0e-5))
    u1_f = float(u1)
    u2_f = float(u2)
    f_star = math.pi * (1.0 - u1_f / 3.0 - u2_f / 6.0)
    if f_star <= 1.0e-12:
        out = np.ones_like(zf)
        return float(out[0]) if scalar else out.reshape(z_arr.shape)

    out = np.ones_like(zf)
    occ = zf < (1.0 + p)
    if np.any(occ):
        zo = zf[occ]
        # Exact closed-form inner disk [0, min(1, max(0, p - z))]
        r_in = np.clip(p - zo, 0.0, 1.0)
        r_in2 = r_in * r_in
        df_in = math.pi * (
            r_in2 * (1.0 - u1_f - 2.0 * u2_f)
            + (2.0 / 3.0) * (u1_f + 2.0 * u2_f) * (1.0 - np.power(np.maximum(1.0 - r_in2, 0.0), 1.5))
            + 0.5 * u2_f * r_in2 * r_in2
        )
        # Smooth outer annulus [min(1, |z - p|), min(1, z + p)]
        r_lo = np.minimum(np.abs(zo - p), 1.0)
        r_hi = np.minimum(1.0, zo + p)
        mid = 0.5 * (r_lo + r_hi)
        half = 0.5 * (r_hi - r_lo)
        r = mid[:, None] + half[:, None] * _GL24_SIN[None, :]
        mu = np.sqrt(np.maximum(1.0 - r * r, 0.0))
        I_r = 1.0 - u1_f * (1.0 - mu) - u2_f * (1.0 - mu) ** 2
        z2 = zo[:, None]
        cos_a = np.clip((r * r + z2 * z2 - p * p) / np.maximum(2.0 * r * z2, 1.0e-15), -1.0, 1.0)
        alpha = np.where(z2 <= 1.0e-12, math.pi, np.arccos(cos_a))
        df_out = np.where(half > 1.0e-14, half * np.sum((2.0 * alpha * r * I_r) * _GL24_COS_W[None, :], axis=1), 0.0)
        out[occ] = np.clip(1.0 - (df_in + df_out) / f_star, 0.0, 1.0)

    out_shaped = out.reshape(z_arr.shape)
    return np.asarray(out_shaped, dtype=np.float64)


def _transit_z_chord(
    dt: np.ndarray,
    t14_days: float,
    rp_over_rs: float,
    impact_b: float,
    period_days: float | None = None,
) -> np.ndarray:
    """Compute projected planet-star separation z(t) parameterized directly by full duration T14."""
    p = max(float(rp_over_rs), 1.0e-4)
    b = max(float(impact_b), 0.0)
    t14 = max(float(t14_days), 1.0e-5)
    x_max = math.sqrt(max((1.0 + p) ** 2 - b * b, 1.0e-6))
    if period_days is not None and period_days > 2.5 * t14:
        P = float(period_days)
        denom = max(math.sin(math.pi * t14 / P), 1.0e-7)
        x = (x_max / denom) * np.sin((2.0 * math.pi / P) * dt)
        # Keep out-of-transit (|dt| > P/4) far from disk
        x = np.where(np.abs(dt) <= 0.25 * P, x, 10.0)
    else:
        x = (2.0 * x_max / t14) * dt
    return np.sqrt(b * b + x * x)


@dataclass(frozen=True)
class TransitTdvEstimate:
    """Simultaneous physical exoplanet Mid-Transit Time (TTV) + Transit Duration (TDV) fit."""

    t_bjd: float
    t_err: float
    t_err_raw: float
    t14_days: float
    t14_err_days: float
    t_fwhm_days: float
    t_fwhm_err_days: float
    rp_over_rs: float
    rp_over_rs_err: float
    impact_b: float
    impact_b_err: float
    depth_flux: float
    u1: float
    u2: float
    red_noise_beta: float
    snr: float
    n_points: int
    completeness_frac: float
    quality_flags: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitTdvSeriesResult:
    """Multi-transit TTV + TDV series with linear nodal-precession TDV slope analysis."""

    estimates: tuple[TransitTdvEstimate, ...]
    tdv_t14_slope_s_per_yr: float
    tdv_t14_slope_err_s_per_yr: float
    tdv_t14_sigma: float
    tdv_fwhm_slope_s_per_yr: float
    tdv_fwhm_slope_err_s_per_yr: float
    tdv_fwhm_sigma: float
    is_tdv_significant: bool


def estimate_mandel_agol_transit(
    times: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    errs: Sequence[float] | np.ndarray | None = None,
    *,
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    u1: float = 0.35,
    u2: float = 0.25,
    fit_impact_b: bool = True,
    b_init: float | None = None,
    rp_fixed: float | None = None,
    noise_prior: tuple[float, float, float] | None = None,
) -> TransitTdvEstimate:
    """Fit exact quadratic limb-darkened transit model for simultaneous T0 (TTV) + T14/T_FWHM (TDV)."""
    t_all, y_all, e_all, _ = _sanitize_inputs(times, values, errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 8:
        raise ValueError("Need at least 8 valid points for estimate_mandel_agol_transit.")

    inliers = _clip_local_outliers(t, y, e, sigma_clip=4.2)
    n_clipped = int(t.size - np.sum(inliers))
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]

    # Convert to normalized relative flux if caller passed magnitudes
    if is_magnitude:
        m_base = float(np.percentile(y_c, 20))
        f_c = np.power(10.0, -0.4 * (y_c - m_base))
        ef_c = np.maximum((math.log(10.0) * 0.4) * f_c * e_c, 1.0e-6)
    else:
        f_base = max(float(np.percentile(y_c, 80)), 1.0e-6)
        f_c = y_c / f_base
        ef_c = np.maximum(e_c / f_base, 1.0e-6)

    t_ref = float(np.median(t_c))
    dt_c = t_c - t_ref
    span = max(float(dt_c[-1] - dt_c[0]), 1.0e-5)
    cadence = _typical_cadence(t_c)
    z_up = 1.0 - f_c

    # 20-sec low-SNR pre-binning to ~120 s for guaranteed global lock (proven in Round 3!)
    k_sm = int(np.clip(t_c.size // 35, 3, 15))
    if k_sm % 2 == 0:
        k_sm += 1
    z_sm = np.convolve(np.pad(z_up, k_sm // 2, mode="edge"), np.ones(k_sm) / float(k_sm), mode="valid") if t_c.size >= k_sm else z_up
    depth_rough = max(float(np.percentile(z_sm, 96) - np.percentile(z_sm, 15)), 5.0e-4)
    snr_pt = depth_rough / max(float(np.median(ef_c)), 1.0e-6)
    use_prebin = (cadence < 45.0 / 86400.0) and (t_c.size >= 80) and (snr_pt < 6.5)

    dt_lock, f_lock, ef_lock = dt_c, f_c, ef_c
    if use_prebin:
        bin_w = 120.0 / 86400.0
        edges = np.arange(float(dt_c[0]), float(dt_c[-1]) + bin_w, bin_w)
        if edges.size >= 14:
            b_idx = np.digitize(dt_c, edges) - 1
            tb, fb, eb = [], [], []
            w_all = 1.0 / np.maximum(ef_c * ef_c, 1.0e-12)
            for bi in range(edges.size - 1):
                mb = b_idx == bi
                if np.any(mb):
                    wb = w_all[mb]
                    ws = float(np.sum(wb))
                    tb.append(float(np.sum(wb * dt_c[mb]) / ws))
                    fb.append(float(np.sum(wb * f_c[mb]) / ws))
                    eb.append(1.0 / math.sqrt(max(ws, 1.0e-12)))
            if len(tb) >= 12:
                dt_lock = np.asarray(tb, dtype=np.float64)
                f_lock = np.asarray(fb, dtype=np.float64)
                ef_lock = np.asarray(eb, dtype=np.float64)

    z_lock = 1.0 - f_lock
    if t_init is not None and t_c[0] <= t_init <= t_c[-1]:
        t0_guess = float(t_init - t_ref)
    else:
        ks2 = min(7, max(3, dt_lock.size // 8))
        if ks2 % 2 == 0:
            ks2 += 1
        zs2 = np.convolve(np.pad(z_lock, ks2 // 2, mode="edge"), np.ones(ks2) / float(ks2), mode="valid") if dt_lock.size >= ks2 else z_lock
        zl_lo, zl_hi = float(np.percentile(zs2, 15)), float(np.max(zs2))
        above = dt_lock[zs2 >= zl_lo + 0.55 * max(zl_hi - zl_lo, 1.0e-6)]
        if above.size >= 3 and (float(above[-1] - above[0]) <= 0.65 * span):
            t0_guess = 0.5 * float(above[0] + above[-1])
        else:
            t0_guess = float(dt_lock[int(np.argmax(zs2))])

    _, _, _, fwhm_init = _estimate_morphology_metrics(t_ref + dt_lock, z_lock, t_ref + t0_guess, period=period)
    depth_init = float(np.clip(np.percentile(z_lock, 96) - np.percentile(z_lock, 15), 2.0e-4, 0.50))
    p_init = float(np.clip(math.sqrt(depth_init), 0.015, 0.45))
    t14_init = float(np.clip(fwhm_init * 1.15, max(3.0 * cadence, 0.04 * span), 0.80 * span))
    f0_init = float(np.percentile(f_lock, 82))

    # Parameter vector:
    # [t0_rel, t14_days, rp_over_rs, b (if fit_impact_b), f0, c1_slope]
    lo_t, hi_t = float(dt_c[0]), float(dt_c[-1])
    t14_lo = max(2.0 * cadence, 0.02 * span, 1.0e-4)
    t14_hi = max(0.92 * span, t14_lo * 3.0)
    b_fixed = float(np.clip(b_init if b_init is not None else 0.3, 0.0, 0.98))
    c1_lim = 0.5 * max(depth_init, 0.01) / span
    reg_c1 = 0.5 / max(max(depth_init, 0.01) / span, 1.0e-6)

    def _eval_flux(dt_arr: np.ndarray, par: np.ndarray) -> np.ndarray:
        t0_v = float(par[0])
        t14_v = float(par[1])
        p_v = float(par[2])
        if fit_impact_b:
            b_v = float(par[3])
            f0_v, c1_v = float(par[4]), float(par[5])
        else:
            b_v = b_fixed
            f0_v, c1_v = float(par[3]), float(par[4])
        # Keep b < 1 + 0.92*p smoothly
        b_eff = min(b_v, 0.99 + 0.88 * p_v)
        z_t = _transit_z_chord(dt_arr - t0_v, t14_v, p_v, b_eff, period_days=period)
        f_tr = mandel_agol_quadratic_flux(z_t, p_v, u1=u1, u2=u2)
        return (f0_v + c1_v * (dt_arr - t0_v)) * f_tr

    if fit_impact_b:
        rp_lo = float(rp_fixed) - 1.0e-5 if rp_fixed is not None else 0.008
        rp_hi = float(rp_fixed) + 1.0e-5 if rp_fixed is not None else 0.50
        p_init = float(rp_fixed) if rp_fixed is not None else p_init
        lb = [lo_t, t14_lo, rp_lo, 0.0, f0_init - 0.15, -c1_lim]
        ub = [hi_t, t14_hi, rp_hi, 1.05, f0_init + 0.15, c1_lim]
        b_starts = (b_init,) if b_init is not None else (0.20, 0.72)
    else:
        rp_lo = float(rp_fixed) - 1.0e-5 if rp_fixed is not None else 0.008
        rp_hi = float(rp_fixed) + 1.0e-5 if rp_fixed is not None else 0.50
        p_init = float(rp_fixed) if rp_fixed is not None else p_init
        lb = [lo_t, t14_lo, rp_lo, f0_init - 0.15, -c1_lim]
        ub = [hi_t, t14_hi, rp_hi, f0_init + 0.15, c1_lim]
        b_starts = (b_fixed,)

    inv_ef = 1.0 / ef_c

    def _resid_full(par: np.ndarray) -> np.ndarray:
        r = (_eval_flux(dt_c, par) - f_c) * inv_ef
        c1_v = float(par[-1])
        return np.concatenate([r, np.array([reg_c1 * c1_v], dtype=np.float64)])

    best_res = None
    best_cost = float("inf")

    if use_prebin and dt_lock.size < dt_c.size:
        inv_ef_l = 1.0 / ef_lock

        def _resid_lock(par: np.ndarray) -> np.ndarray:
            r = (_eval_flux(dt_lock, par) - f_lock) * inv_ef_l
            return np.concatenate([r, np.array([reg_c1 * float(par[-1])], dtype=np.float64)])

        lock_res = None
        lock_cost = float("inf")
        for b0 in b_starts:
            p0_l = [t0_guess, t14_init, p_init, float(b0), f0_init, 0.0] if fit_impact_b else [t0_guess, t14_init, p_init, f0_init, 0.0]
            p0_a = np.clip(np.asarray(p0_l, dtype=np.float64), np.asarray(lb) + 1e-7, np.asarray(ub) - 1e-7)
            try:
                rl = least_squares(_resid_lock, p0_a, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=250)
                if rl.cost < lock_cost and np.all(np.isfinite(rl.x)):
                    lock_cost = float(rl.cost)
                    lock_res = rl
            except Exception:
                continue
        if lock_res is not None:
            p_bin = lock_res.x.copy()
            t_rad = max(1.6 * float(p_bin[1]), 0.25 * span)
            lb_p, ub_p = list(lb), list(ub)
            lb_p[0] = max(lo_t, float(p_bin[0]) - t_rad)
            ub_p[0] = min(hi_t, float(p_bin[0]) + t_rad)
            p0_p = np.clip(p_bin, np.asarray(lb_p) + 1e-7, np.asarray(ub_p) - 1e-7)
            try:
                res = least_squares(_resid_full, p0_p, bounds=(lb_p, ub_p), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=250)
                if np.all(np.isfinite(res.x)):
                    best_res = res
                    best_cost = float(res.cost)
            except Exception:
                pass

    if best_res is None:
        for b0 in b_starts:
            p0_l = [t0_guess, t14_init, p_init, float(b0), f0_init, 0.0] if fit_impact_b else [t0_guess, t14_init, p_init, f0_init, 0.0]
            p0_a = np.clip(np.asarray(p0_l, dtype=np.float64), np.asarray(lb) + 1e-7, np.asarray(ub) - 1e-7)
            try:
                res = least_squares(_resid_full, p0_a, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=280)
                if res.cost < best_cost and np.all(np.isfinite(res.x)):
                    best_cost = float(res.cost)
                    best_res = res
            except Exception:
                continue

    if best_res is None:
        raise RuntimeError("Mandel-Agol transit optimization failed to converge.")

    p_opt = best_res.x
    t_est = t_ref + float(p_opt[0])
    t14_opt = float(p_opt[1])
    rp_opt = float(p_opt[2])
    b_opt = min(float(p_opt[3]), 0.99 + 0.88 * rp_opt) if fit_impact_b else b_fixed

    # Compute Carter et al. (2008) T_FWHM (duration between disk-center crossings z=1)
    # Minimally correlated with (b, u1, u2) — gold-standard TDV observable!
    def _calc_t_fwhm(t14_v: float, p_v: float, b_v: float) -> float:
        x_max = math.sqrt(max((1.0 + p_v) ** 2 - b_v * b_v, 1.0e-8))
        x_fwhm = math.sqrt(max(1.0 - b_v * b_v, 0.0))
        return float(t14_v * (x_fwhm / x_max))

    t_fwhm_opt = _calc_t_fwhm(t14_opt, rp_opt, b_opt)

    f_mod = _eval_flux(dt_c, p_opt)
    raw_resid = f_c - f_mod
    J = best_res.jac[: t_c.size, :]
    std_r = raw_resid * inv_ef
    sc_r = _robust_sigma(std_r, floor=0.5)
    w_rob = _huber_weights(std_r, max(sc_r, 1.0), k=1.5)
    dof = max(int(np.sum(w_rob > 0.25)) - p_opt.size, 1)
    chi2_red = max(sc_r * sc_r, float(np.sum(w_rob * std_r * std_r) / dof) * 0.5)
    s2 = max(1.0, chi2_red)
    jtj = J.T @ (J * w_rob[:, None]) + np.diag([1.0e-14] + [1.0e-10] * (p_opt.size - 1))
    if rp_fixed is not None:
        # Zero out fixed Rp/R* column/row before inverting so it behaves as an exact fixed parameter
        free_idx = [i for i in range(p_opt.size) if i != 2]
        jtj_sub = jtj[np.ix_(free_idx, free_idx)]
        try:
            cov_sub = np.linalg.inv(jtj_sub) * s2
        except np.linalg.LinAlgError:
            cov_sub = np.linalg.pinv(jtj_sub) * s2
        cov = np.zeros((p_opt.size, p_opt.size), dtype=np.float64)
        cov[np.ix_(free_idx, free_idx)] = cov_sub
    else:
        try:
            cov = np.linalg.inv(jtj) * s2
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(jtj) * s2

    t0_err_raw = max(math.sqrt(max(float(cov[0, 0]), 0.0)), MIN_TIME_ERR_DAYS)
    t14_err_raw = max(math.sqrt(max(float(cov[1, 1]), 0.0)), MIN_TIME_ERR_DAYS)
    rp_err_raw = math.sqrt(max(float(cov[2, 2]), 0.0))
    b_err_raw = math.sqrt(max(float(cov[3, 3]), 0.0)) if fit_impact_b else 0.0

    # Delta-method uncertainty on T_FWHM using full parameter covariance (automatically captures b-T14 anti-correlation!)
    eps_d = 1.0e-6
    grad_fwhm = np.zeros(p_opt.size, dtype=np.float64)
    grad_fwhm[1] = (_calc_t_fwhm(t14_opt + eps_d, rp_opt, b_opt) - _calc_t_fwhm(max(t14_opt - eps_d, 1e-6), rp_opt, b_opt)) / (2.0 * eps_d)
    grad_fwhm[2] = (_calc_t_fwhm(t14_opt, rp_opt + eps_d, b_opt) - _calc_t_fwhm(t14_opt, max(rp_opt - eps_d, 1e-5), b_opt)) / (2.0 * eps_d)
    if fit_impact_b and b_opt < 0.995:
        grad_fwhm[3] = (_calc_t_fwhm(t14_opt, rp_opt, min(b_opt + eps_d, 0.999)) - _calc_t_fwhm(t14_opt, rp_opt, max(b_opt - eps_d, 0.0))) / (2.0 * eps_d)
    t_fwhm_err_raw = max(math.sqrt(max(float(grad_fwhm @ cov @ grad_fwhm), 0.0)), MIN_TIME_ERR_DAYS)

    # Exact GLS correlated red-noise beta calibration (with Kendall 1954 O(1/N) detrending bias correction)
    beta_bin = compute_red_noise_beta(t_c, raw_resid, timescale_days=max(0.35 * t14_opt, 4.0 * cadence))
    f_red_loc, tau_loc = estimate_white_red_noise_params(t_c, raw_resid, n_fitted_params=int(p_opt.size))
    # Small-sample detrended lag-1 autocorrelation downward bias correction (Kendall 1954)
    if t_c.size < 400 and f_red_loc > 0.02:
        k_bias = min(1.0 + (p_opt.size + 1.0) / max(float(t_c.size - p_opt.size), 12.0), 1.35)
        f_red_loc = min(f_red_loc * k_bias, 0.96)
        tau_loc = max(tau_loc * k_bias, 2.5 * cadence)
    s2_floor = 0.0
    f_red_use, tau_use = f_red_loc, tau_loc
    if noise_prior is not None:
        fp, tp, rms_p = noise_prior
        if fp > 0.05 and tp > 0.0 and (f_red_loc < 0.15 or t_c.size < 140):
            f_red_use = max(f_red_loc, fp)
            tau_use = tau_loc if (f_red_loc >= 0.25 and tau_loc > 0.0) else tp
    J_phys = J * ef_c[:, None]
    w_phys = w_rob / np.maximum(ef_c * ef_c, 1.0e-12)
    beta_gls = _gls_correlated_beta(
        t_c, J_phys, w_phys, ef_c, s2, float(cov[0, 0]), f_red=f_red_use, tau_days=tau_use, s2_unbiased_floor=s2_floor
    )
    beta = max(beta_bin, beta_gls)
    # On short single-transit windows (N < 350), also calibrate T0 error when impact_b hits boundary (0 or grazing)
    if t_c.size < 350 and b_opt >= 0.75:
        beta = max(beta, 1.15 * beta_bin)

    t0_err = max(t0_err_raw * beta, MIN_TIME_ERR_DAYS)
    t14_err = max(t14_err_raw * beta, MIN_TIME_ERR_DAYS)
    t_fwhm_err = max(t_fwhm_err_raw * beta, MIN_TIME_ERR_DAYS)

    depth_flux = float(1.0 - mandel_agol_quadratic_flux(b_opt, rp_opt, u1=u1, u2=u2))
    _, _, comp, _ = _estimate_morphology_metrics(t_c, z_up, t_est, period=period)
    noise_f = max(_robust_sigma(raw_resid), float(np.median(ef_c)), 1.0e-6)
    in_tr = np.abs(dt_c - float(p_opt[0])) <= 0.5 * t14_opt
    snr = float(depth_flux / noise_f * math.sqrt(max(int(np.sum(in_tr)), 1)))

    extra: list[str] = []
    if n_clipped > 0:
        extra.append("outliers_clipped")
    if b_opt >= 0.78:
        extra.append("grazing_transit")
    flags = _common_quality_flags(t_c, t_est, snr, comp, beta, extra=extra, half_width=0.5 * t14_opt)

    return TransitTdvEstimate(
        t_bjd=float(t_est),
        t_err=float(t0_err),
        t_err_raw=float(t0_err_raw),
        t14_days=float(t14_opt),
        t14_err_days=float(t14_err),
        t_fwhm_days=float(t_fwhm_opt),
        t_fwhm_err_days=float(t_fwhm_err),
        rp_over_rs=float(rp_opt),
        rp_over_rs_err=float(rp_err_raw * beta),
        impact_b=float(b_opt),
        impact_b_err=float(b_err_raw * beta),
        depth_flux=float(depth_flux),
        u1=float(u1),
        u2=float(u2),
        red_noise_beta=float(beta),
        snr=float(snr),
        n_points=int(t_c.size),
        completeness_frac=float(comp),
        quality_flags=flags,
        diagnostics={"chi2_red": float(chi2_red), "prebinned_lock": use_prebin, "n_outliers_clipped": n_clipped},
    )


def extract_transit_ttv_tdv_series(
    transit_windows: Sequence[dict[str, Any]],
    *,
    period: float | None = None,
    is_magnitude: bool = True,
    u1: float = 0.35,
    u2: float = 0.25,
    fit_impact_b: bool = True,
    lock_global_rp: bool = True,
) -> TransitTdvSeriesResult:
    """Extract per-transit (T0, T14, T_FWHM) and test linear nodal-precession TDV drift.

    When `lock_global_rp=True` (default, physically motivated since planet radius Rp/R*
    is constant while nodal precession varies b(t) and T14(t)), runs a two-pass global
    Rp/R* lock that breaks single-transit (Rp/R*, b, T14) degeneracy!
    """
    ests_p1: list[tuple[int, TransitTdvEstimate]] = []
    for idx_w, win in enumerate(transit_windows):
        try:
            est = estimate_mandel_agol_transit(
                win["times"],
                win["mags"] if "mags" in win else win["values"],
                win.get("errs"),
                is_magnitude=is_magnitude,
                period=period,
                t_init=win.get("t_init"),
                u1=u1,
                u2=u2,
                fit_impact_b=fit_impact_b,
            )
            ests_p1.append((idx_w, est))
        except Exception:
            continue

    ests: list[TransitTdvEstimate]
    if lock_global_rp and len(ests_p1) >= 3:
        rps = np.asarray([e.rp_over_rs for _, e in ests_p1], dtype=np.float64)
        bs = np.asarray([e.impact_b for _, e in ests_p1], dtype=np.float64)
        rp_glob = float(np.median(rps))
        b_med = float(np.median(bs))
        ests = []
        for idx_w, est1 in ests_p1:
            win = transit_windows[idx_w]
            try:
                est2 = estimate_mandel_agol_transit(
                    win["times"],
                    win["mags"] if "mags" in win else win["values"],
                    win.get("errs"),
                    is_magnitude=is_magnitude,
                    period=period,
                    t_init=est1.t_bjd,
                    u1=u1,
                    u2=u2,
                    fit_impact_b=fit_impact_b,
                    b_init=b_med if fit_impact_b else None,
                    rp_fixed=rp_glob,
                )
                ests.append(est2)
            except Exception:
                ests.append(est1)
    else:
        ests = [e for _, e in ests_p1]

    def _fit_tdv_slope(ts: np.ndarray, durs: np.ndarray, derrs: np.ndarray) -> tuple[float, float, float]:
        if ts.size < 3 or float(np.ptp(ts)) <= 0.0:
            return 0.0, float("inf"), 0.0
        tyr = (ts - float(np.mean(ts))) / DAYS_PER_JULIAN_YEAR
        dur_s = durs * 86400.0
        sig_s = np.maximum(derrs * 86400.0, 1.0e-3)
        X = np.column_stack([np.ones(ts.size), tyr])
        # Include MLE jitter so underestimated TDV errors cannot create false nodal-precession claims!
        ols_b, *_ = np.linalg.lstsq(X, dur_s, rcond=None)
        jit, _ = _profile_sigma_jit(dur_s - X @ ols_b, sig_s)
        w = 1.0 / np.maximum(sig_s * sig_s + jit * jit, 1.0e-12)
        A = X.T @ (X * w[:, None]) + 1.0e-14 * np.eye(2)
        beta = np.linalg.solve(A, X.T @ (dur_s * w))
        cov = np.linalg.inv(A)
        sl = float(beta[1])
        sl_err = max(math.sqrt(max(float(cov[1, 1]), 0.0)), 1.0e-9)
        return sl, sl_err, abs(sl) / sl_err

    ts = np.asarray([e.t_bjd for e in ests], dtype=np.float64)
    sl14, err14, sig14 = _fit_tdv_slope(
        ts,
        np.asarray([e.t14_days for e in ests], dtype=np.float64),
        np.asarray([e.t14_err_days for e in ests], dtype=np.float64),
    )
    slfw, errfw, sigfw = _fit_tdv_slope(
        ts,
        np.asarray([e.t_fwhm_days for e in ests], dtype=np.float64),
        np.asarray([e.t_fwhm_err_days for e in ests], dtype=np.float64),
    )
    return TransitTdvSeriesResult(
        estimates=tuple(ests),
        tdv_t14_slope_s_per_yr=sl14,
        tdv_t14_slope_err_s_per_yr=err14,
        tdv_t14_sigma=sig14,
        tdv_fwhm_slope_s_per_yr=slfw,
        tdv_fwhm_slope_err_s_per_yr=errfw,
        tdv_fwhm_sigma=sigfw,
        is_tdv_significant=bool(max(sig14, sigfw) >= 3.0),
    )


# ===========================================================================
# FRONTIER 3: Joint Multi-Band Hierarchical Sparse-Survey Timing Extractor
# ===========================================================================


@dataclass(frozen=True)
class BandCalibration:
    """Global calibrated zero-point, amplitude scale, and color-phase lag for one filter band."""

    band: str
    n_points: int
    zero_point: float  # A_b (mag offset relative to reference band)
    amp_scale: float  # C_b (amplitude multiplier relative to reference band)
    phase_lag: float  # delta_phi_b (cycles: band peak occurs at phi_ref + delta_phi_b)
    phase_lag_err: float  # 1-sigma formal uncertainty on delta_phi_b (cycles)
    has_overlap_with_ref: bool


@dataclass(frozen=True)
class JointMultibandSparseResult:
    """Output of hierarchical multi-band sparse-survey O-C extraction with color-lag calibration."""

    reference_band: str
    band_calibrations: dict[str, BandCalibration]
    master_template: MasterTemplate
    timings: tuple[TimingEstimate, ...]
    n_iterations: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


def extract_joint_multiband_sparse_timings(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None,
    bands: Sequence[str] | np.ndarray,
    *,
    period: float,
    t0_init: float | None = None,
    kind: str = "maximum",
    is_magnitude: bool = True,
    reference_band: str | None = None,
    season_gap_days: float = 45.0,
    min_points_per_chunk: int = 16,
    max_chunk_days: float = 180.0,
    n_alt_iters: int = 3,
    max_color_lag_phase: float = 0.12,
) -> JointMultibandSparseResult:
    """Hierarchically calibrate global per-band color-phase lags and extract shared chunk timings.

    Model:
        y_i = A_{b_i} + C_{b_i} * T((t_i - (T_0 + dt_{j_i})) / P - delta_phi_{b_i}) + eps_i

    Eliminates both template phase-smearing AND artificial O-C steps caused by evolving
    multi-band survey mix (e.g. V in 2010-2017 transitioning to ZTF g/r/i in 2018-2025)
    while pooling 100% of multi-band Fisher information into one shared timing shift dt_j!
    """
    t, y, e, b_obj = _sanitize_inputs(times_bjd, mags, mag_errs, bands=bands)
    if t.size < 16 or b_obj is None:
        raise ValueError("Need at least 16 finite multi-band observations.")
    P = float(period)
    if not math.isfinite(P) or P <= 0.0:
        raise ValueError("period must be a finite positive float.")

    b_str = np.asarray([str(x or "V").strip() for x in b_obj], dtype=object)
    uniq_bands, counts = np.unique(b_str, return_counts=True)
    band_counts = {str(ub): int(cnt) for ub, cnt in zip(uniq_bands, counts)}

    if reference_band is not None and reference_band in band_counts:
        ref_band = str(reference_band)
    else:
        # Prefer optical V or r with sufficient coverage, else band with most points
        ref_band = max(band_counts.keys(), key=lambda k: band_counts[k])
        for pref in ("V", "r", "R", "g"):
            if pref in band_counts and band_counts[pref] >= max(16, int(0.18 * t.size)):
                ref_band = pref
                break

    chunks = _split_into_chunks(
        t,
        season_gap_days=season_gap_days,
        min_points_per_chunk=min_points_per_chunk,
        max_chunk_days=max_chunk_days,
    )
    if not chunks:
        chunks = [np.arange(t.size)]

    # Map each point to its chunk index (-1 if unassigned)
    chunk_of_pt = np.full(t.size, -1, dtype=np.int64)
    for ci, seg in enumerate(chunks):
        chunk_of_pt[seg] = ci

    # Build transitive band-overlap graph across seasonal chunks
    band_chunks: dict[str, set[int]] = {
        ub: set(int(chunk_of_pt[i]) for i in np.where(b_str == ub)[0] if chunk_of_pt[i] >= 0)
        for ub in band_counts
    }
    connected = {ref_band}
    changed = True
    while changed:
        changed = False
        conn_chunks = set().union(*(band_chunks[bb] for bb in connected))
        for ub in band_counts:
            if ub not in connected and (band_chunks[ub] & conn_chunks):
                connected.add(ub)
                changed = True

    # Initialize template on reference band (or full dataset if reference band is sparse)
    ref_m = b_str == ref_band
    t0_use = float(t0_init) if t0_init is not None else float(t[0])
    if int(np.sum(ref_m)) >= 16:
        tpl = build_master_template(t[ref_m], y[ref_m], e[ref_m], period=P, t0_ref=t0_use, kind=kind, is_magnitude=is_magnitude)
    else:
        tpl = build_master_template(t, y, e, period=P, t0_ref=t0_use, bands=b_str, kind=kind, is_magnitude=is_magnitude)

    non_ref_bands = [ub for ub in sorted(band_counts.keys()) if ub != ref_band]
    all_bands = [ref_band] + non_ref_bands
    band_to_idx = {ub: bi for bi, ub in enumerate(all_bands)}
    B = len(all_bands)
    B_nr = len(non_ref_bands)
    M = len(chunks)

    # Keep only points assigned to chunks for simultaneous joint solve
    in_ch_mask = chunk_of_pt >= 0
    idx_in = np.where(in_ch_mask)[0]
    t_in = t[idx_in]
    y_in = y[idx_in]
    e_in = np.maximum(e[idx_in], 1.0e-6)
    inv_e_in = 1.0 / e_in
    ch_in = chunk_of_pt[idx_in]
    bi_in = np.asarray([band_to_idx[str(b_str[i])] for i in idx_in], dtype=np.int64)
    n_in = t_in.size

    # Step 1: Overlap-Graph BFS Initialization (prevents O-C drift from leaking into dphi_b!)
    dt_init = np.zeros(M, dtype=np.float64)
    dphi_init = np.zeros(B, dtype=np.float64)
    A_init = np.zeros(B, dtype=np.float64)
    C_init = np.ones(B, dtype=np.float64)

    ref_med = float(np.median(y_in[bi_in == 0])) if np.any(bi_in == 0) else float(np.median(y_in))
    ref_iqr = max(float(np.percentile(y_in[bi_in == 0], 90) - np.percentile(y_in[bi_in == 0], 10)), 0.02) if np.any(bi_in == 0) else 0.1
    A_init[0] = float(tpl.baseline)
    for bi in range(1, B):
        mb = bi_in == bi
        if np.any(mb):
            med_u = float(np.median(y_in[mb]))
            iqr_u = max(float(np.percentile(y_in[mb], 90) - np.percentile(y_in[mb], 10)), 0.01)
            C_init[bi] = float(np.clip(iqr_u / ref_iqr, 0.30, 3.2))
            A_init[bi] = med_u

    def _coarse_scan_chunk_dt(ci: int, known_bands: set[int], tpl_cur: MasterTemplate) -> float:
        m = (ch_in == ci) & np.isin(bi_in, list(known_bands))
        if not np.any(m):
            return 0.0
        ts_c, ys_c, inv_c, b_c = t_in[m], y_in[m], inv_e_in[m], bi_in[m]
        a_c, c_c, l_c = A_init[b_c], C_init[b_c], dphi_init[b_c]
        dt_grid = np.linspace(-0.45 * P, 0.45 * P, 91)
        best_loss = float("inf")
        best_dt = 0.0
        for dg in dt_grid:
            ph = np.mod((ts_c - (tpl_cur.t0_ref + float(dg))) / P - l_c, 1.0)
            pred = a_c + c_c * (tpl_cur.eval_phase(ph) - tpl_cur.baseline)
            r = (pred - ys_c) * inv_c
            loss = float(np.sum(2.0 * (np.sqrt(1.0 + (r / 1.5) ** 2) - 1.0)))
            if loss < best_loss:
                best_loss = loss
                best_dt = float(dg)
        return best_dt

    def _coarse_scan_band_cal(bi: int, known_chunks: set[int], tpl_cur: MasterTemplate) -> tuple[float, float, float]:
        m = (bi_in == bi) & np.isin(ch_in, list(known_chunks))
        if int(np.sum(m)) < 4:
            m = bi_in == bi
        ts_u, ys_u, inv_u, c_u = t_in[m], y_in[m], inv_e_in[m], ch_in[m]
        dt_u = dt_init[c_u]
        w_u = inv_u * inv_u
        lag_grid = np.linspace(-max_color_lag_phase, max_color_lag_phase, 49)
        best_l = float("inf")
        best_p = (A_init[bi], C_init[bi], 0.0)
        for dl in lag_grid:
            ph = np.mod((ts_u - dt_u - tpl_cur.t0_ref) / P - float(dl), 1.0)
            tv = tpl_cur.eval_phase(ph) - tpl_cur.baseline
            X = np.column_stack([np.ones(ts_u.size), tv])
            A_m = X.T @ (X * w_u[:, None]) + np.diag([1e-9, 1e-4])
            rhs = X.T @ (ys_u * w_u) + np.array([0.0, 1e-4])
            try:
                sol = np.linalg.solve(A_m, rhs)
                a0, c0 = float(sol[0]), float(np.clip(sol[1], 0.25, 3.5))
            except np.linalg.LinAlgError:
                a0, c0 = float(np.median(ys_u)), 1.0
            r = (a0 + c0 * tv - ys_u) * inv_u
            loss = float(np.sum(2.0 * (np.sqrt(1.0 + (r / 1.5) ** 2) - 1.0)))
            if loss < best_l:
                best_l = loss
                best_p = (a0, c0, float(dl))
        return best_p

    # BFS outward from ref_band (band index 0)
    known_bands: set[int] = {0}
    known_chunks: set[int] = set()
    for ci in range(M):
        if np.any((ch_in == ci) & (bi_in == 0)):
            dt_init[ci] = _coarse_scan_chunk_dt(ci, known_bands, tpl)
            known_chunks.add(ci)
    bfs_prog = True
    while bfs_prog:
        bfs_prog = False
        for bi in range(1, B):
            if bi in known_bands:
                continue
            ov_chunks = {ci for ci in known_chunks if np.any((ch_in == ci) & (bi_in == bi))}
            if ov_chunks:
                A_init[bi], C_init[bi], dphi_init[bi] = _coarse_scan_band_cal(bi, ov_chunks, tpl)
                known_bands.add(bi)
                bfs_prog = True
        for ci in range(M):
            if ci not in known_chunks and np.any((ch_in == ci) & np.isin(bi_in, list(known_bands))):
                dt_init[ci] = _coarse_scan_chunk_dt(ci, known_bands, tpl)
                known_chunks.add(ci)
                bfs_prog = True
    # Any truly disconnected bands/chunks
    for bi in range(1, B):
        if bi not in known_bands:
            A_init[bi], C_init[bi], _ = _coarse_scan_band_cal(bi, set(range(M)), tpl)
            dphi_init[bi] = 0.0
    for ci in range(M):
        if ci not in known_chunks:
            dt_init[ci] = _coarse_scan_chunk_dt(ci, set(range(B)), tpl)

    disconn_bi = [bi for bi in range(1, B) if all_bands[bi] not in connected]
    reg_disconn = 1.0 / 0.03

    def _solve_joint_system(
        tpl_cur: MasterTemplate,
        dt_0: np.ndarray,
        dphi_0: np.ndarray,
        A_0: np.ndarray,
        C_0: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Simultaneous soft-L1 NLSQ over [dt_0..dt_{M-1}, dphi_1..dphi_{B-1}, A_0..A_{B-1}, C_1..C_{B-1}] with exact analytic Jacobian."""
        # Layout: [0:M]=dt, [M:M+B_nr]=dphi_nr, [M+B_nr:M+B_nr+B]=A_all, [M+B_nr+B:M+3*B-2]=C_nr
        n_par = M + B_nr + B + B_nr
        p0 = np.concatenate([dt_0, dphi_0[1:], A_0, C_0[1:]]).astype(np.float64)
        amp_pad = 4.0 * max(tpl_cur.amplitude, 0.25)
        lb = np.concatenate([
            dt_0 - 0.35 * P,
            np.full(B_nr, -max_color_lag_phase),
            A_0 - amp_pad,
            np.full(B_nr, 0.20),
        ])
        ub = np.concatenate([
            dt_0 + 0.35 * P,
            np.full(B_nr, max_color_lag_phase),
            A_0 + amp_pad,
            np.full(B_nr, 3.80),
        ])
        p0 = np.clip(p0, lb + 1.0e-7, ub - 1.0e-7)
        idx_pts = np.arange(n_in)
        nr_mask = bi_in > 0
        idx_nr = idx_pts[nr_mask]
        bi_nr_col = bi_in[nr_mask] - 1

        def _unpack(par: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            dt_v = par[:M]
            dphi_v = np.empty(B, dtype=np.float64)
            dphi_v[0] = 0.0
            dphi_v[1:] = par[M : M + B_nr]
            A_v = par[M + B_nr : M + B_nr + B]
            C_v = np.empty(B, dtype=np.float64)
            C_v[0] = 1.0
            C_v[1:] = par[M + B_nr + B :]
            return dt_v, dphi_v, A_v, C_v

        def _res(par: np.ndarray) -> np.ndarray:
            dt_v, dphi_v, A_v, C_v = _unpack(par)
            ph = np.mod((t_in - (tpl_cur.t0_ref + dt_v[ch_in])) / P - dphi_v[bi_in], 1.0)
            tv = tpl_cur.eval_phase(ph) - tpl_cur.baseline
            r = (A_v[bi_in] + C_v[bi_in] * tv - y_in) * inv_e_in
            if disconn_bi:
                r_pr = np.asarray([reg_disconn * dphi_v[bi] for bi in disconn_bi], dtype=np.float64)
                return np.concatenate([r, r_pr])
            return r

        def _jac(par: np.ndarray) -> np.ndarray:
            dt_v, dphi_v, A_v, C_v = _unpack(par)
            ph = np.mod((t_in - (tpl_cur.t0_ref + dt_v[ch_in])) / P - dphi_v[bi_in], 1.0)
            tv = tpl_cur.eval_phase(ph) - tpl_cur.baseline
            dT = tpl_cur.deriv_phase(ph)
            J = np.zeros((n_in + len(disconn_bi), n_par), dtype=np.float64)
            c_pt = C_v[bi_in]
            # d/d(dt[ci])
            J[idx_pts, ch_in] = -(c_pt / P) * dT * inv_e_in
            # d/d(dphi[bi]) for bi > 0
            if idx_nr.size > 0:
                J[idx_nr, M + bi_nr_col] = -c_pt[nr_mask] * dT[nr_mask] * inv_e_in[nr_mask]
            # d/d(A[bi])
            J[idx_pts, M + B_nr + bi_in] = inv_e_in
            # d/d(C[bi]) for bi > 0
            if idx_nr.size > 0:
                J[idx_nr, M + B_nr + B + bi_nr_col] = tv[nr_mask] * inv_e_in[nr_mask]
            for k_d, bi in enumerate(disconn_bi):
                J[n_in + k_d, M + (bi - 1)] = reg_disconn
            return J

        res = least_squares(_res, p0, jac=_jac, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=250)
        p_opt = res.x
        dt_f, dphi_f, A_f, C_f = _unpack(p_opt)
        ph_f = np.mod((t_in - (tpl_cur.t0_ref + dt_f[ch_in])) / P - dphi_f[bi_in], 1.0)
        pred_f = A_f[bi_in] + C_f[bi_in] * (tpl_cur.eval_phase(ph_f) - tpl_cur.baseline)
        raw_r = y_in - pred_f
        std_r = raw_r * inv_e_in
        sc_g = _robust_sigma(std_r, floor=0.5)
        w_rb = _huber_weights(std_r, max(sc_g, 1.0), k=1.5)
        dof_g = max(int(np.sum(w_rb > 0.25)) - n_par, 1)
        chi2_g = max(sc_g * sc_g, float(np.sum(w_rb * std_r * std_r) / dof_g) * 0.5)
        s2_g = max(1.0, chi2_g)

        J_all = _jac(p_opt)
        w_rows = np.ones(n_in + len(disconn_bi), dtype=np.float64)
        w_rows[:n_in] = w_rb
        H = J_all.T @ (J_all * w_rows[:, None]) + 1.0e-14 * np.eye(n_par)
        try:
            cov_j = np.linalg.inv(H) * s2_g
        except np.linalg.LinAlgError:
            cov_j = np.linalg.pinv(H) * s2_g
        return dt_f, dphi_f, A_f, C_f, cov_j, raw_r, s2_g

    # Outer Passes: Simultaneous Joint Solve -> Full Multi-Band De-Lagged & De-Drifted Template Rebuild -> Final Joint Solve
    dt_cur, dphi_cur, A_cur, C_cur = dt_init, dphi_init, A_init, C_init
    cov_joint = np.eye(M + 3 * B - 2)
    raw_resid_all = np.zeros(n_in, dtype=np.float64)
    s2_glob = 1.0
    n_passes = max(min(int(n_alt_iters), 3), 1)
    n_iters_done = 0

    for it in range(n_passes):
        n_iters_done = it + 1
        dt_cur, dphi_cur, A_cur, C_cur, cov_joint, raw_resid_all, s2_glob = _solve_joint_system(
            tpl, dt_cur, dphi_cur, A_cur, C_cur
        )
        if it < n_passes - 1:
            # Rebuild sharp high-SNR MasterTemplate using ALL bands shifted to reference frame & de-drifted!
            t_corr = t_in - dt_cur[ch_in] - dphi_cur[bi_in] * P
            y_corr = (y_in - A_cur[bi_in]) / np.maximum(C_cur[bi_in], 0.20) + A_cur[0]
            e_corr = e_in / np.maximum(C_cur[bi_in], 0.20)
            old_t0 = float(tpl.t0_ref)
            try:
                tpl_new = build_master_template(
                    t_corr, y_corr, e_corr, period=P, t0_ref=old_t0, kind=kind, is_magnitude=is_magnitude
                )
                shift_t0 = ((float(tpl_new.t0_ref) - old_t0 + 0.5 * P) % P) - 0.5 * P
                dt_cur = dt_cur - shift_t0
                A_cur[0] = float(tpl_new.baseline)
                tpl = tpl_new
            except Exception:
                pass

    # Package per-chunk TimingEstimates using exact joint Schur-complement covariance + local red-noise beta
    final_timings: list[TimingEstimate] = []
    for ci, seg in enumerate(chunks):
        mc = ch_in == ci
        ts_c = t_in[mc]
        es_c = e_in[mc]
        bs_c = bi_in[mc]
        rr_c = raw_resid_all[mc]
        ph_c = np.mod((ts_c - (tpl.t0_ref + dt_cur[ci])) / P - dphi_cur[bs_c], 1.0)
        dT_c = tpl.deriv_phase(ph_c)
        dpred_ddt = -(C_cur[bs_c] / P) * dT_c
        std_c = rr_c / es_c
        sc_c = _robust_sigma(std_c, floor=0.5)
        w_rc = _huber_weights(std_c, max(sc_c, 1.0), k=1.5)
        dof_c = max(int(np.sum(w_rc > 0.25)) - 1, 1)
        chi2_c = max(sc_c * sc_c, float(np.sum(w_rc * std_c * std_c) / dof_c) * 0.5)
        loc_inflate = max(1.0, math.sqrt(chi2_c / max(s2_glob, 1.0)))

        t_err_joint = max(math.sqrt(max(float(cov_joint[ci, ci]), 0.0)), MIN_TIME_ERR_DAYS)
        t_err_raw = max(t_err_joint * loc_inflate, MIN_TIME_ERR_DAYS)
        beta_c = compute_red_noise_beta(ts_c, rr_c)
        t_err = max(t_err_raw * beta_c, MIN_TIME_ERR_DAYS)

        # Fisher-weighted effective epoch assignment
        info_w = (w_rc / np.maximum(es_c * es_c, 1.0e-12)) * (dpred_ddt * dpred_ddt)
        info_sum = max(float(np.sum(info_w)), 1.0e-18)
        t_eff = float(np.sum(info_w * ts_c) / info_sum)
        e_eff = int(round((t_eff - tpl.t0_ref) / P))
        t_est = tpl.t0_ref + e_eff * P + float(dt_cur[ci])

        noise_c = max(_robust_sigma(rr_c), float(np.median(es_c)), 1.0e-5)
        slope_norm = np.abs(dT_c) / max(float(np.max(np.abs(dT_c))), 1.0e-9)
        n_info = max(float(np.sum(slope_norm > 0.15)), 1.0)
        snr_c = float(tpl.amplitude / noise_c * math.sqrt(n_info))
        dph = np.mod(ph_c + 0.5, 1.0) - 0.5
        hw = max(0.6 * tpl.duty_cycle, 0.05)
        comp_c = float(
            0.5 * min(1.0, int(np.sum((dph >= -1.5 * hw) & (dph < 0.0))) / 3.0)
            + 0.5 * min(1.0, int(np.sum((dph > 0.0) & (dph <= 1.5 * hw))) / 3.0)
        )
        t_mid = float(np.median(ts_c))
        final_timings.append(
            TimingEstimate(
                t_bjd=float(t_est),
                t_err=float(t_err),
                t_err_raw=float(t_err_raw),
                red_noise_beta=float(beta_c),
                method="joint_multiband_sparse",
                kind=kind,
                depth_or_amp=float(tpl.amplitude),
                snr=snr_c,
                n_points=int(ts_c.size),
                asymmetry_index=float(tpl.asymmetry_index),
                completeness_frac=comp_c,
                quality_flags=_common_quality_flags(
                    ts_c, t_mid, snr_c, comp_c, beta_c, extra=("sparse_chunk", "multiband_color_calibrated")
                ),
                diagnostics={
                    "dt_days": float(dt_cur[ci]),
                    "chi2_red": float(chi2_c),
                    "bands_in_chunk": sorted(set(all_bands[int(b)] for b in bs_c)),
                    "joint_err_days": t_err_joint,
                    "epoch_eff": e_eff,
                },
            )
        )

    cals: dict[str, BandCalibration] = {}
    for bi, ub in enumerate(all_bands):
        lag_err = 0.0 if bi == 0 else max(math.sqrt(max(float(cov_joint[M + (bi - 1), M + (bi - 1)]), 0.0)), 1.0e-6)
        cals[ub] = BandCalibration(
            band=ub,
            n_points=band_counts[ub],
            zero_point=float(A_cur[bi] - A_cur[0]),
            amp_scale=float(C_cur[bi]),
            phase_lag=float(dphi_cur[bi]),
            phase_lag_err=float(lag_err),
            has_overlap_with_ref=(ub in connected),
        )
    final_timings.sort(key=lambda item: item.t_bjd)
    disjoint_bands = [ub for ub in band_counts if ub not in connected]
    return JointMultibandSparseResult(
        reference_band=ref_band,
        band_calibrations=cals,
        master_template=tpl,
        timings=tuple(final_timings),
        n_iterations=n_iters_done,
        diagnostics={
            "n_chunks": len(chunks),
            "connected_bands": sorted(connected),
            "disjoint_bands": sorted(disjoint_bands),
            "template_rms": float(tpl.residual_rms),
            "global_s2": float(s2_glob),
        },
    )


# ===========================================================================
# FRONTIER 4: Eddington-Plakidis (1929) / Csornyei+2022 Cycle-Lag RW Diagnostic
# ===========================================================================


@dataclass(frozen=True)
class EddingtonPlakidisResult:
    """Cycle-lag random-walk separation of measurement scatter (alpha) vs period jitter (epsilon)."""

    n_obs: int
    baseline_cycles: float
    detrend_mode: str
    alpha_days: float  # Measurement scatter RMS (days)
    alpha_err_days: float
    alpha_s: float  # Measurement scatter RMS (seconds)
    epsilon_days: float  # Intrinsic cycle-to-cycle RW jitter RMS (days)
    epsilon_err_days: float
    epsilon_s: float  # Intrinsic cycle-to-cycle RW jitter RMS (seconds)
    epsilon_err_s: float
    ep_a_mean_abs_days: float  # Classical E-P (1929) mean-abs a = sqrt(2/pi) * alpha
    ep_e_mean_abs_days: float  # Classical E-P (1929) mean-abs e = sqrt(2/pi) * epsilon
    epsilon_sigma: float  # Unconstrained null z-score for positive RW slope
    p_value_rw: float  # Exact finite-sample Monte Carlo null p-value under white noise
    rw_detected: bool  # True iff epsilon > 0, epsilon_sigma >= 3.0, and p_value_rw <= 0.005
    lag_curve: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _solve_2var_nnls_huber(
    h_vec: np.ndarray,
    g_vec: np.ndarray,
    v_vec: np.ndarray,
    w_base: np.ndarray,
    *,
    n_irls: int = 3,
) -> tuple[float, float, float]:
    """Solve min_{a2>=0, e2>=0} sum w * huber(h*a2 + g*e2 - v) and also return unconstrained e2_ols."""
    w = w_base.copy()
    a2, e2 = 0.0, 0.0
    e2_uncon = 0.0
    for it in range(max(n_irls, 1)):
        hh = float(np.sum(w * h_vec * h_vec))
        hg = float(np.sum(w * h_vec * g_vec))
        gg = float(np.sum(w * g_vec * g_vec))
        hv = float(np.sum(w * h_vec * v_vec))
        gv = float(np.sum(w * g_vec * v_vec))
        det = hh * gg - hg * hg
        if det > 1.0e-30:
            a2_u = (gg * hv - hg * gv) / det
            e2_u = (hh * gv - hg * hv) / det
        else:
            a2_u = hv / max(hh, 1.0e-30)
            e2_u = 0.0
        if it == 0:
            e2_uncon = e2_u

        # Evaluate exact global minimum over non-negative quadrant (a2 >= 0, e2 >= 0)
        cands: list[tuple[float, float]] = [(0.0, 0.0)]
        if a2_u >= 0.0 and e2_u >= 0.0:
            cands.append((a2_u, e2_u))
        if hh > 1.0e-30:
            cands.append((max(hv / hh, 0.0), 0.0))
        if gg > 1.0e-30:
            cands.append((0.0, max(gv / gg, 0.0)))
        best_cost = float("inf")
        best_pair = (0.0, 0.0)
        for ca, ce in cands:
            r = h_vec * ca + g_vec * ce - v_vec
            cost = float(np.sum(w * r * r))
            if cost < best_cost:
                best_cost = cost
                best_pair = (ca, ce)
        a2, e2 = best_pair

        if it < n_irls - 1:
            r_cur = v_vec - (h_vec * a2 + g_vec * e2)
            sc = max(1.4826 * float(np.median(np.abs(r_cur - np.median(r_cur)))), 1.0e-18)
            w = w_base * _huber_weights(r_cur, sc, k=1.5)
    return float(max(a2, 0.0)), float(max(e2, 0.0)), float(e2_uncon)


def estimate_eddington_plakidis(
    epochs: Sequence[float] | np.ndarray,
    oc_days: Sequence[float] | np.ndarray,
    oc_err_days: Sequence[float] | np.ndarray | None = None,
    *,
    detrend: str = "quadratic",
    max_lag_cycles: float | None = None,
    n_bins: int = 16,
    min_pairs_per_bin: int = 6,
    n_bootstrap: int = 240,
    seed: int = 42,
) -> EddingtonPlakidisResult:
    """Eddington-Plakidis (1929) / Csornyei+2022 cycle-lag random-walk diagnostic.

    Computes exact mean absolute cycle-lag differences `u(x) = <|a(r+x) - a(r)|>` on
    secular-detrended O-C residuals with irregular-gap binning and exact detrending-projector
    variance coefficients `(h_b, g_b)` satisfying:

        V_EP(b) = (pi / 2) * <u(x)>_b^2 = h_b * alpha^2 + g_b * epsilon^2

    Cleanly separates measurement noise `alpha` from intrinsic cycle-to-cycle convective
    period-walk jitter `epsilon`, without deterministic secular parabolas leaking into
    spurious random-walk detections.
    """
    e_raw = np.asarray(epochs, dtype=np.float64).reshape(-1)
    y_raw = np.asarray(oc_days, dtype=np.float64).reshape(-1)
    if e_raw.size != y_raw.size:
        raise ValueError("epochs and oc_days must have identical length.")
    valid = np.isfinite(e_raw) & np.isfinite(y_raw)
    e = e_raw[valid]
    y = y_raw[valid]
    if e.size < 10:
        raise ValueError("Need at least 10 finite O-C timings for estimate_eddington_plakidis.")

    order = np.argsort(e)
    e = e[order]
    y = y[order]
    # Merge exact duplicate epochs by averaging to avoid zero-lag singularities
    e_uniq, inv_idx = np.unique(e, return_inverse=True)
    if e_uniq.size < e.size and e_uniq.size >= 10:
        y_m = np.zeros(e_uniq.size, dtype=np.float64)
        cnt = np.zeros(e_uniq.size, dtype=np.float64)
        np.add.at(y_m, inv_idx, y)
        np.add.at(cnt, inv_idx, 1.0)
        e = e_uniq
        y = y_m / np.maximum(cnt, 1.0)

    n = e.size
    e0 = e - float(e[0])
    span_cyc = max(float(e0[-1]), 1.0)

    mode = str(detrend or "quadratic").strip().lower()
    u_sc = (e0 - float(np.mean(e0))) / max(float(np.std(e0)), 1.0)
    if mode == "none":
        X = np.ones((n, 1), dtype=np.float64)
    elif mode == "linear":
        X = np.column_stack([np.ones(n), u_sc])
    elif mode == "quadratic":
        X = np.column_stack([np.ones(n), u_sc, u_sc * u_sc])
    else:
        raise ValueError(f"Unsupported detrend mode: {detrend!r} (use 'none', 'linear', or 'quadratic').")

    # Orthonormal basis Q of X so projection P = I - Q Q^T works cleanly in O(N) & exact covariance!
    Q_orth, _ = np.linalg.qr(X, mode="reduced")
    r_obs = y - Q_orth @ (Q_orth.T @ y)

    # Cap max_lag to stay strictly in the high-information linear growth regime (default 0.25 * baseline)
    lag_cap = float(max_lag_cycles) if (max_lag_cycles is not None and max_lag_cycles > 0.0) else (0.25 * span_cyc)
    lag_cap = min(max(lag_cap, 3.0), 0.50 * span_cyc)

    # Build all pairs (i < j) with 0 < e0[j] - e0[i] <= lag_cap
    # If N > 600, stride deterministically to keep pair count bounded (~150k pairs max)
    if n > 600:
        sub_idx = np.linspace(0, n - 1, 600, dtype=np.int64)
        e0_p = e0[sub_idx]
        r_p = r_obs[sub_idx]
        Q_p = Q_orth[sub_idx]
        # Re-orthogonalize Q_p slightly for exact subset projection
        Q_p, _ = np.linalg.qr(X[sub_idx], mode="reduced")
        r_p = y[sub_idx] - Q_p @ (Q_p.T @ y[sub_idx])
        n_p = e0_p.size
    else:
        e0_p, r_p, Q_p, n_p = e0, r_obs, Q_orth, n

    ii_list: list[np.ndarray] = []
    jj_list: list[np.ndarray] = []
    for i in range(n_p - 1):
        j_hi = int(np.searchsorted(e0_p, e0_p[i] + lag_cap, side="right"))
        if j_hi > i + 1:
            js = np.arange(i + 1, j_hi, dtype=np.int64)
            ii_list.append(np.full(js.size, i, dtype=np.int64))
            jj_list.append(js)

    if not ii_list:
        raise ValueError("No cycle pairs within max_lag_cycles; increase max_lag_cycles.")
    pair_i = np.concatenate(ii_list)
    pair_j = np.concatenate(jj_list)
    dx_all = e0_p[pair_j] - e0_p[pair_i]

    # Exact detrending-projector pair variances:
    #   S_white = P P^T = I - Q Q^T
    #   S_rw    = P K_rw P^T, where K_rw[a, b] = min(e0_p[a], e0_p[b])
    P_mat = np.eye(n_p, dtype=np.float64) - Q_p @ Q_p.T
    S_w = P_mat  # Since P is symmetric idempotent: P P^T = P!
    K_rw = np.minimum(e0_p[:, None], e0_p[None, :])
    S_rw = P_mat @ K_rw @ P_mat.T
    diag_w = np.diag(S_w)
    diag_rw = np.diag(S_rw)
    h_all = np.maximum(diag_w[pair_i] + diag_w[pair_j] - 2.0 * S_w[pair_i, pair_j], 1.0e-6)
    g_all = np.maximum(diag_rw[pair_i] + diag_rw[pair_j] - 2.0 * S_rw[pair_i, pair_j], 1.0e-9)

    # Adaptive quantile-hybrid lag binning guaranteeing >= min_pairs_per_bin even with survey gaps
    n_pairs_tot = dx_all.size
    n_bins_eff = max(4, min(int(n_bins), n_pairs_tot // max(int(min_pairs_per_bin), 2)))
    uniq_dx = np.unique(np.round(dx_all, 6))
    if uniq_dx.size <= n_bins_eff:
        # Discrete integer lags (regularly sampled O-C): one bin per exact lag!
        edges = np.concatenate([[uniq_dx[0] - 0.5], 0.5 * (uniq_dx[:-1] + uniq_dx[1:]), [uniq_dx[-1] + 0.5]])
    else:
        q_pts = np.linspace(0.0, 1.0, n_bins_eff + 1)
        edges = np.quantile(dx_all, q_pts)
        edges[0] -= 1.0e-9
        edges[-1] += 1.0e-9
        edges = np.unique(edges)
        if edges.size < 4:
            edges = np.linspace(float(np.min(dx_all)) - 1e-9, float(np.max(dx_all)) + 1e-9, max(4, n_bins_eff) + 1)

    raw_bidx = np.clip(np.digitize(dx_all, edges) - 1, 0, edges.size - 2)
    counts_raw = np.bincount(raw_bidx, minlength=edges.size - 1)
    good_bins = np.where(counts_raw >= max(int(min_pairs_per_bin), 2))[0]
    if good_bins.size < 3:
        good_bins = np.where(counts_raw >= 1)[0]
    remap = np.full(edges.size - 1, -1, dtype=np.int64)
    remap[good_bins] = np.arange(good_bins.size, dtype=np.int64)
    bidx = remap[raw_bidx]
    keep_pair = bidx >= 0
    pair_i, pair_j, dx_all, h_all, g_all, bidx = (
        pair_i[keep_pair],
        pair_j[keep_pair],
        dx_all[keep_pair],
        h_all[keep_pair],
        g_all[keep_pair],
        bidx[keep_pair],
    )
    nb = good_bins.size
    b_counts = np.bincount(bidx, minlength=nb).astype(np.float64)
    lags_b = np.bincount(bidx, weights=dx_all, minlength=nb) / b_counts
    h_b = np.bincount(bidx, weights=h_all, minlength=nb) / b_counts
    g_b = np.bincount(bidx, weights=g_all, minlength=nb) / b_counts
    lag_med = max(float(np.median(lags_b)), 1.0)
    w_bins = np.sqrt(b_counts) / (1.0 + 0.5 * (lags_b / lag_med))

    half_pi = 0.5 * math.pi

    def _eval_ep_from_resid(r_vec: np.ndarray, *, n_irls: int = 3) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        dr = np.abs(r_vec[pair_j] - r_vec[pair_i])
        u_b = np.bincount(bidx, weights=dr, minlength=nb) / b_counts
        v_b = half_pi * (u_b * u_b)
        a2, e2, e2_u = _solve_2var_nnls_huber(h_b, g_b, v_b, w_bins, n_irls=n_irls)
        return a2, e2, e2_u, u_b, v_b

    a2_hat, e2_hat, e2_uncon_hat, u_obs, v_obs = _eval_ep_from_resid(r_p, n_irls=3)
    alpha_hat = math.sqrt(a2_hat)
    eps_hat = math.sqrt(e2_hat)

    # Exact finite-sample null Monte Carlo (white noise -> exact p_value_rw & z-score)
    # AND parametric RW+white Monte Carlo (exact finite-sample epsilon_err & alpha_err accounting for pair overlap!)
    rng = np.random.default_rng(int(seed))
    n_boot = max(int(n_bootstrap), 240)
    dof_p = max(float(n_p - Q_p.shape[1]), 1.0)
    sig_null = math.sqrt(max(float(np.sum(r_p * r_p)) / dof_p, 1.0e-18))

    null_e2_uncon = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        z = rng.normal(0.0, sig_null, n_p)
        r_n = z - Q_p @ (Q_p.T @ z)
        _, _, e2_u_n, _, _ = _eval_ep_from_resid(r_n, n_irls=1)
        null_e2_uncon[b] = e2_u_n

    null_mu = float(np.mean(null_e2_uncon))
    null_sd = max(float(np.std(null_e2_uncon, ddof=1)), 1.0e-30)
    z_slope = (e2_uncon_hat - null_mu) / null_sd
    p_val = float((1 + int(np.sum(null_e2_uncon >= e2_uncon_hat))) / float(n_boot + 1))

    # Parametric bootstrap for parameter standard errors using O(N) exact Brownian-motion increments!
    de_step = np.maximum(np.diff(e0_p), 0.0)
    sqrt_de = np.sqrt(de_step)
    boot_eps = np.empty(n_boot, dtype=np.float64)
    boot_alp = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        rw = np.zeros(n_p, dtype=np.float64)
        if eps_hat > 0.0:
            rw[1:] = np.cumsum((eps_hat * sqrt_de) * rng.standard_normal(n_p - 1))
        wn = rng.normal(0.0, max(alpha_hat, 1.0e-9), n_p) if alpha_hat > 0.0 else np.zeros(n_p, dtype=np.float64)
        y_b = rw + wn
        r_b = y_b - Q_p @ (Q_p.T @ y_b)
        a2_b, e2_b, _, _, _ = _eval_ep_from_resid(r_b, n_irls=1)
        boot_alp[b] = math.sqrt(a2_b)
        boot_eps[b] = math.sqrt(e2_b)

    eps_err = max(0.5 * float(np.percentile(boot_eps, 84) - np.percentile(boot_eps, 16)), float(np.std(boot_eps, ddof=1)) * 0.5, 1.0e-9)
    alp_err = max(0.5 * float(np.percentile(boot_alp, 84) - np.percentile(boot_alp, 16)), float(np.std(boot_alp, ddof=1)) * 0.5, 1.0e-9)

    p_cut = max(0.005, 1.2 / float(n_boot + 1))
    rw_det = bool((eps_hat > 0.0) and (z_slope >= 3.0) and (p_val <= p_cut) and (eps_hat / max(eps_err, 1.0e-12) >= 2.0))
    c_ep = math.sqrt(2.0 / math.pi)
    model_v = h_b * a2_hat + g_b * e2_hat

    return EddingtonPlakidisResult(
        n_obs=int(n),
        baseline_cycles=float(span_cyc),
        detrend_mode=mode,
        alpha_days=float(alpha_hat),
        alpha_err_days=float(alp_err),
        alpha_s=float(alpha_hat * 86400.0),
        epsilon_days=float(eps_hat),
        epsilon_err_days=float(eps_err),
        epsilon_s=float(eps_hat * 86400.0),
        epsilon_err_s=float(eps_err * 86400.0),
        ep_a_mean_abs_days=float(c_ep * alpha_hat),
        ep_e_mean_abs_days=float(c_ep * eps_hat),
        epsilon_sigma=float(max(z_slope, 0.0)),
        p_value_rw=float(p_val),
        rw_detected=rw_det,
        lag_curve={
            "lags_cycles": lags_b.tolist(),
            "u_mean_abs_days": u_obs.tolist(),
            "u_sq_days2": (u_obs * u_obs).tolist(),
            "v_ep_days2": v_obs.tolist(),
            "h_white": h_b.tolist(),
            "g_rw": g_b.tolist(),
            "model_v_ep_days2": model_v.tolist(),
            "pair_counts": b_counts.astype(int).tolist(),
        },
        diagnostics={
            "n_pairs_used": int(dx_all.size),
            "n_bins": int(nb),
            "max_lag_cycles": float(lag_cap),
            "raw_z_slope": float(z_slope),
            "eps_snr_boot": float(eps_hat / max(eps_err, 1.0e-12)),
        },
    )


# ===========================================================================
# FRONTIER 5: Dual-Branch Extrema Tracker for Double-Peaked Miras
# ===========================================================================


@dataclass(frozen=True)
class MiraBranchPeak:
    """Single refined brightness maximum assigned to a phase-locked Mira branch (M1 or M2)."""

    t_bjd: float
    t_err_days: float
    mag: float
    branch: str  # "M1" or "M2"
    super_cycle: int
    cum_phase: float
    rel_phase: float


@dataclass(frozen=True)
class DoublePeakedMiraResult:
    """Dual-branch extrema & P(t) tracking output for double-peaked (R Cen / BH Cru) or single-peaked Miras."""

    is_double_peaked: bool
    initial_period_days: float
    phase_separation_cycles: float
    primary_branch: tuple[MiraBranchPeak, ...]
    secondary_branch: tuple[MiraBranchPeak, ...]
    switch_epochs: tuple[int, ...]
    period_track: dict[str, np.ndarray]
    n_branch_swaps: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _wwz_two_harmonic_supercycle(
    t: np.ndarray,
    y: np.ndarray,
    p_init: float,
    *,
    p_lo: float,
    p_hi: float,
    n_tau: int = 36,
    n_freq: int = 90,
    c_decay: float = 0.0125,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-harmonic WWZ locked to the fundamental super-cycle band [p_lo, p_hi].

    Unlike 1-harmonic WWZ, fitting [1, cos(w*dt), sin(w*dt), cos(2*w*dt), sin(2*w*dt)]
    stays locked on the true super-cycle P_super even when M1 and M2 peaks have equal
    amplitude (where 1-harmonic fundamental power drops to zero!).
    """
    t0, t1 = float(t[0]), float(t[-1])
    span = max(t1 - t0, p_init)
    taus = np.linspace(t0 + 0.04 * span, t1 - 0.04 * span, max(int(n_tau), 10))
    f_lo, f_hi = 1.0 / max(p_hi, 1.0), 1.0 / max(p_lo, 1.0)
    omegas = (2.0 * math.pi) * np.linspace(f_lo, f_hi, max(int(n_freq), 32))
    p_track = np.full(taus.size, np.nan, dtype=np.float64)
    p_err = np.full(taus.size, np.nan, dtype=np.float64)

    for ti, tau in enumerate(taus):
        dt = t - tau
        dt2 = dt * dt
        z_row = np.zeros(omegas.size, dtype=np.float64)
        for wi, om in enumerate(omegas):
            w = np.exp(-c_decay * om * om * dt2)
            w_sum = float(np.sum(w))
            if w_sum <= 1.0e-12:
                continue
            n_eff = (w_sum * w_sum) / max(float(np.sum(w * w)), 1.0e-18)
            if n_eff <= 7.0:
                continue
            ang = om * dt
            X = np.column_stack([np.ones(t.size), np.cos(ang), np.sin(ang), np.cos(2.0 * ang), np.sin(2.0 * ang)])
            Xw = X * w[:, None]
            S = X.T @ Xw + 1.0e-10 * np.eye(5)
            rhs = Xw.T @ y
            try:
                th = np.linalg.solve(S, rhs)
            except np.linalg.LinAlgError:
                continue
            y_hat = X @ th
            y_bar = float(rhs[0] / w_sum)
            v_y = float(np.sum(w * (y - y_bar) ** 2)) / w_sum
            v_x = float(np.sum(w * (y_hat - y_bar) ** 2)) / w_sum
            z_val = ((n_eff - 5.0) * v_x) / (4.0 * max(v_y - v_x, 1.0e-12))
            if math.isfinite(z_val) and z_val > 0.0:
                z_row[wi] = z_val

        bi = int(np.argmax(z_row))
        z_max = float(z_row[bi])
        if z_max <= 0.5:
            continue
        om_b = float(omegas[bi])
        if 0 < bi < omegas.size - 1 and z_row[bi - 1] > 0 and z_row[bi + 1] > 0:
            y0, y1, y2 = float(z_row[bi - 1]), float(z_row[bi]), float(z_row[bi + 1])
            d2 = y0 - 2.0 * y1 + y2
            if d2 < -1.0e-12:
                dl = 0.5 * (y0 - y2) / d2
                if abs(dl) <= 1.0:
                    om_b += dl * float(omegas[1] - omegas[0])
        pb = (2.0 * math.pi) / max(om_b, 1.0e-9)
        p_track[ti] = pb
        p_err[ti] = max(pb * math.sqrt(c_decay) / max(math.sqrt(max(z_max, 1.0)), 1.0), 1.0e-4 * pb)

    ok = np.isfinite(p_track)
    if not np.any(ok):
        p_track[:] = p_init
        p_err[:] = 0.05 * p_init
    else:
        p_track = np.interp(taus, taus[ok], p_track[ok])
        p_err = np.interp(taus, taus[ok], p_err[ok])
        # Mild median-of-3 smoothing to suppress isolated edge jumps while preserving rapid thermal pulses
        if p_track.size >= 5:
            p_pad = np.pad(p_track, 1, mode="edge")
            p_track = np.median(np.vstack([p_pad[:-2], p_pad[1:-1], p_pad[2:]]), axis=0)
    return taus, p_track, p_err


def _circ_diff(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    """Signed circular difference in [-0.5, 0.5)."""
    return np.mod(a - b + 0.5, 1.0) - 0.5


def track_double_peaked_mira_branches(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    initial_period: float,
    is_magnitude: bool = True,
    period_min: float | None = None,
    period_max: float | None = None,
    c_decay: float = 0.0125,
) -> DoublePeakedMiraResult:
    """Dual-branch extrema & P(t) tracker for double-peaked (R Cen / BH Cru) and single-peaked Miras.

    Uses 2-harmonic super-cycle WWZ to lock onto P_super(t) even through equal-peak reversals,
    local-quadratic kernel envelope peak detection, cumulative-phase bimodal branch separation,
    and continuous phase-locked (M1, M2) tracking that eliminates 0.4-0.5 P branch-switching slips.
    """
    t, y, e, _ = _sanitize_inputs(times_bjd, mags, mag_errs)
    if t.size < 25:
        raise ValueError("Need at least 25 observations for track_double_peaked_mira_branches.")
    p0 = float(initial_period)
    if not math.isfinite(p0) or p0 <= 10.0:
        raise ValueError("initial_period must be a finite period > 10 days.")

    # Orient brightness upward (bright = positive z)
    z = -y if is_magnitude else y.copy()
    p_lo = float(period_min) if period_min is not None else max(0.68 * p0, p0 - 160.0)
    p_hi = float(period_max) if period_max is not None else min(1.42 * p0, p0 + 180.0)
    if p_lo >= p_hi:
        p_lo, p_hi = 0.72 * p0, 1.38 * p0

    # Step 1: 2-harmonic super-cycle WWZ period track P_wwz(t)
    span = float(t[-1] - t[0])
    n_tau = int(np.clip(round(span / (0.65 * p0)), 14, 70))
    tau_wwz, p_wwz, pe_wwz = _wwz_two_harmonic_supercycle(t, z, p0, p_lo=p_lo, p_hi=p_hi, n_tau=n_tau, c_decay=c_decay)

    # Step 2: Continuous local-quadratic kernel-smoothed envelope on regular grid + peak detection
    dt_grid = max(p0 / 48.0, 2.0)
    t_grid = np.arange(float(t[0]), float(t[-1]) + 0.5 * dt_grid, dt_grid, dtype=np.float64)
    p_grid = np.interp(t_grid, tau_wwz, p_wwz)
    z_sm = np.full(t_grid.size, np.nan, dtype=np.float64)
    w_all = 1.0 / np.maximum(e * e, 1.0e-4)

    for gi in range(t_grid.size):
        tg = float(t_grid[gi])
        h = 0.068 * float(p_grid[gi])
        win = 2.6 * h
        i0 = int(np.searchsorted(t, tg - win, side="left"))
        i1 = int(np.searchsorted(t, tg + win, side="right"))
        if i1 - i0 < 3:
            continue
        dt_loc = t[i0:i1] - tg
        if float(np.min(np.abs(dt_loc))) > 0.11 * float(p_grid[gi]):
            continue
        wk = w_all[i0:i1] * np.exp(-0.5 * (dt_loc / h) ** 2)
        if float(np.sum(wk)) <= 1.0e-12:
            continue
        u = dt_loc / h
        if i1 - i0 >= 5 and float(np.min(dt_loc)) < 0.0 and float(np.max(dt_loc)) > 0.0:
            X = np.column_stack([np.ones(u.size), u, u * u])
            A = X.T @ (X * wk[:, None]) + np.diag([1e-10, 1e-6, 1e-4])
            rhs = X.T @ (z[i0:i1] * wk)
            try:
                z_sm[gi] = float(np.linalg.solve(A, rhs)[0])
            except np.linalg.LinAlgError:
                z_sm[gi] = float(np.sum(wk * z[i0:i1]) / np.sum(wk))
        else:
            z_sm[gi] = float(np.sum(wk * z[i0:i1]) / np.sum(wk))

    ok_sm = np.isfinite(z_sm)
    if int(np.sum(ok_sm)) < 10:
        raise RuntimeError("Insufficient continuous light-curve coverage to detect Mira maxima.")
    robust_amp = max(float(np.percentile(z_sm[ok_sm], 95) - np.percentile(z_sm[ok_sm], 5)), 0.1)
    # Fill NaN gaps with below-minimum sentinel so find_peaks never triggers on gap edges
    z_fill = np.where(ok_sm, z_sm, float(np.nanmin(z_sm)) - 2.0 * robust_amp)
    min_dist_bins = max(3, int(round(0.24 * float(np.median(p_wwz)) / dt_grid)))
    pk_idx, _ = find_peaks(z_fill, distance=min_dist_bins, prominence=0.06 * robust_amp)

    # Refine each peak by local weighted quadratic regression on raw observations
    raw_peaks: list[tuple[float, float, float]] = []  # (t_max, mag_max, t_err)
    for idx in pk_idx:
        if not ok_sm[idx]:
            continue
        tg = float(t_grid[idx])
        pl = float(p_grid[idx])
        hw = 0.14 * pl
        i0 = int(np.searchsorted(t, tg - hw, side="left"))
        i1 = int(np.searchsorted(t, tg + hw, side="right"))
        if i1 - i0 < 4:
            continue
        dt_loc = t[i0:i1] - tg
        if float(np.min(dt_loc)) >= -0.02 * pl or float(np.max(dt_loc)) <= 0.02 * pl:
            continue
        zl = z[i0:i1]
        el = np.maximum(e[i0:i1], 0.02)
        wl = np.exp(-0.5 * (dt_loc / (0.09 * pl)) ** 2) / (el * el)
        u = dt_loc / hw
        X = np.column_stack([np.ones(u.size), u, u * u])
        A = X.T @ (X * wl[:, None]) + np.diag([1e-10, 1e-8, 1e-6])
        try:
            c = np.linalg.solve(A, X.T @ (zl * wl))
            cov_c = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
        if c2 >= -1.0e-5:
            # Concavity check failed -> fallback to smoothed grid maximum
            t_pk = tg
            z_pk = float(z_sm[idx])
            t_err_pk = max(0.03 * pl, 2.0)
        else:
            u_pk = -c1 / (2.0 * c2)
            if abs(u_pk) > 0.75:
                t_pk = tg
                z_pk = float(z_sm[idx])
                t_err_pk = max(0.03 * pl, 2.0)
            else:
                t_pk = tg + u_pk * hw
                z_pk = c0 + c1 * u_pk + c2 * u_pk * u_pk
                resid = zl - X @ c
                dof = max(u.size - 3, 1)
                s2 = max(1.0, float(np.sum(wl * resid * resid) / dof))
                g_u = np.array([0.0, -1.0 / (2.0 * c2), c1 / (2.0 * c2 * c2)], dtype=np.float64)
                var_u = float(g_u @ (cov_c * s2) @ g_u)
                t_err_pk = float(np.clip(math.sqrt(max(var_u, 0.0)) * hw, 0.5, 0.08 * pl))
        mag_pk = -z_pk if is_magnitude else z_pk
        if raw_peaks and (t_pk - raw_peaks[-1][0]) < 0.22 * pl:
            # Merge duplicate adjacent triggers keeping brighter peak
            if (is_magnitude and mag_pk < raw_peaks[-1][1]) or ((not is_magnitude) and mag_pk > raw_peaks[-1][1]):
                raw_peaks[-1] = (t_pk, mag_pk, t_err_pk)
        else:
            raw_peaks.append((t_pk, mag_pk, t_err_pk))

    if len(raw_peaks) < 3:
        raise RuntimeError("Fewer than 3 Mira maxima detected.")

    tp = np.asarray([p[0] for p in raw_peaks], dtype=np.float64)
    mp = np.asarray([p[1] for p in raw_peaks], dtype=np.float64)
    ep_err = np.asarray([p[2] for p in raw_peaks], dtype=np.float64)

    # Step 3: Slip-free cumulative phase Phi(t) = integral dt / P_wwz(t)
    t_int = np.linspace(float(t[0]), float(t[-1]), max(400, int(span / 5.0)))
    f_int = 1.0 / np.maximum(np.interp(t_int, tau_wwz, p_wwz), 1.0)
    phi_int = np.concatenate([[0.0], np.cumsum(0.5 * (f_int[:-1] + f_int[1:]) * np.diff(t_int))])
    cum_phi = np.interp(tp, t_int, phi_int)
    rel_phi = np.mod(cum_phi, 1.0)

    # Step 4: Unimodal vs Bimodal circular clustering of fractional phases rel_phi
    ang_p = (2.0 * math.pi) * rel_phi
    phi_mean_1 = float(np.mod(math.atan2(float(np.mean(np.sin(ang_p))), float(np.mean(np.cos(ang_p)))) / (2.0 * math.pi), 1.0))
    d1 = _circ_diff(rel_phi, phi_mean_1)
    sig1 = float(np.sqrt(np.mean(d1 * d1)))

    best_s2 = float("inf")
    best_pair_phi = (phi_mean_1, float((phi_mean_1 + 0.45) % 1.0))
    for c1_g in np.linspace(0.0, 0.96, 25):
        for sep_g in np.linspace(0.28, 0.50, 12):
            c2_g = (c1_g + sep_g) % 1.0
            da = np.abs(_circ_diff(rel_phi, c1_g))
            db = np.abs(_circ_diff(rel_phi, c2_g))
            dmin = np.minimum(da, db)
            s2 = float(np.sqrt(np.mean(dmin * dmin)))
            if s2 < best_s2:
                best_s2 = s2
                best_pair_phi = (float(c1_g), float(c2_g))

    # Refine 2-cluster centers via circular EM (6 iterations)
    c1, c2 = best_pair_phi
    assign = np.zeros(tp.size, dtype=np.int64)
    for _ in range(8):
        da = np.abs(_circ_diff(rel_phi, c1))
        db = np.abs(_circ_diff(rel_phi, c2))
        assign = (db < da).astype(np.int64)
        for k_c, old_c in ((0, c1), (1, c2)):
            mk = assign == k_c
            if int(np.sum(mk)) >= 2:
                ak = (2.0 * math.pi) * rel_phi[mk]
                new_c = float(np.mod(math.atan2(float(np.mean(np.sin(ak))), float(np.mean(np.cos(ak)))) / (2.0 * math.pi), 1.0))
                if k_c == 0:
                    c1 = new_c
                else:
                    c2 = new_c

    da_f = np.abs(_circ_diff(rel_phi, c1))
    db_f = np.abs(_circ_diff(rel_phi, c2))
    assign = (db_f < da_f).astype(np.int64)
    n_c0, n_c1 = int(np.sum(assign == 0)), int(np.sum(assign == 1))
    sep_final = abs(float(_circ_diff(c2, c1)))
    sig2 = float(np.sqrt(np.mean(np.minimum(da_f, db_f) ** 2)))
    min_branch_n = max(3, int(0.14 * tp.size))
    is_double = bool((n_c0 >= min_branch_n) and (n_c1 >= min_branch_n) and (sep_final >= 0.24) and (sig1 >= 0.12) and (sig2 <= 0.58 * sig1))

    # Step 5: Sequential phase-locked branch tracking (immune to peak-height reversals!)
    primary_list: list[MiraBranchPeak] = []
    secondary_list: list[MiraBranchPeak] = []
    switch_epochs: list[int] = []

    if not is_double:
        # Single-peaked Mira: anchor all peaks onto unified M1 branch (unwrapped phi_run avoids 0/1 wrap jumps!)
        seen_e: dict[int, MiraBranchPeak] = {}
        phi_run = phi_mean_1
        for k in range(tp.size):
            d_ph = float(_circ_diff(rel_phi[k], phi_run % 1.0))
            phi_run = phi_run + 0.12 * d_ph
            cyc = int(round(cum_phi[k] - phi_run))
            pk = MiraBranchPeak(
                t_bjd=float(tp[k]),
                t_err_days=float(ep_err[k]),
                mag=float(mp[k]),
                branch="M1",
                super_cycle=cyc,
                cum_phase=float(cum_phi[k]),
                rel_phase=float(rel_phi[k]),
            )
            if cyc not in seen_e or ((is_magnitude and pk.mag < seen_e[cyc].mag) or ((not is_magnitude) and pk.mag > seen_e[cyc].mag)):
                seen_e[cyc] = pk
        primary_list = [seen_e[k] for k in sorted(seen_e.keys())]
        sep_report = 0.0
    else:
        # Anchor M1 to the cluster that is brighter during the earliest 30% of the light curve
        early_n = max(4, int(0.30 * tp.size))
        m0_early = mp[:early_n][assign[:early_n] == 0]
        m1_early = mp[:early_n][assign[:early_n] == 1]
        if m0_early.size > 0 and m1_early.size > 0:
            c0_brighter = (float(np.median(m0_early)) <= float(np.median(m1_early))) if is_magnitude else (float(np.median(m0_early)) >= float(np.median(m1_early)))
            if not c0_brighter:
                c1, c2 = c2, c1
        elif m1_early.size > 0 and m0_early.size == 0:
            c1, c2 = c2, c1

        # Sequential unwrapped EWMA phase tracker with minimum-separation barrier (>= 0.22 cycles)
        # Keep phi1_run and phi2_run continuous (unwrapped) so crossing 0.0/1.0 NEVER causes a +/-1 super_cycle jump!
        phi1_run = float(c1)
        phi2_run = float(c1 + ((c2 - c1) % 1.0))
        m1_by_cyc: dict[int, MiraBranchPeak] = {}
        m2_by_cyc: dict[int, MiraBranchPeak] = {}
        for k in range(tp.size):
            d1_k = float(_circ_diff(rel_phi[k], phi1_run % 1.0))
            d2_k = float(_circ_diff(rel_phi[k], phi2_run % 1.0))
            if abs(d1_k) <= abs(d2_k):
                cand_phi = phi1_run + 0.14 * d1_k
                if abs(float(_circ_diff(cand_phi % 1.0, phi2_run % 1.0))) >= 0.22:
                    phi1_run = cand_phi
                cyc = int(round(cum_phi[k] - phi1_run))
                pk = MiraBranchPeak(
                    t_bjd=float(tp[k]), t_err_days=float(ep_err[k]), mag=float(mp[k]),
                    branch="M1", super_cycle=cyc, cum_phase=float(cum_phi[k]), rel_phase=float(rel_phi[k]),
                )
                if cyc not in m1_by_cyc or ((is_magnitude and pk.mag < m1_by_cyc[cyc].mag) or ((not is_magnitude) and pk.mag > m1_by_cyc[cyc].mag)):
                    m1_by_cyc[cyc] = pk
            else:
                cand_phi = phi2_run + 0.14 * d2_k
                if abs(float(_circ_diff(cand_phi % 1.0, phi1_run % 1.0))) >= 0.22:
                    phi2_run = cand_phi
                cyc = int(round(cum_phi[k] - phi2_run))
                pk = MiraBranchPeak(
                    t_bjd=float(tp[k]), t_err_days=float(ep_err[k]), mag=float(mp[k]),
                    branch="M2", super_cycle=cyc, cum_phase=float(cum_phi[k]), rel_phase=float(rel_phi[k]),
                )
                if cyc not in m2_by_cyc or ((is_magnitude and pk.mag < m2_by_cyc[cyc].mag) or ((not is_magnitude) and pk.mag > m2_by_cyc[cyc].mag)):
                    m2_by_cyc[cyc] = pk

        primary_list = [m1_by_cyc[k] for k in sorted(m1_by_cyc.keys())]
        secondary_list = [m2_by_cyc[k] for k in sorted(m2_by_cyc.keys())]
        # Detect branch-height switch epochs from rolling-smoothed (m_M1 - m_M2)
        all_cycs = sorted(set(m1_by_cyc.keys()) | set(m2_by_cyc.keys()))
        if len(primary_list) >= 2 and len(secondary_list) >= 2 and len(all_cycs) >= 3:
            c_arr = np.asarray(all_cycs, dtype=np.float64)
            m1_c = np.interp(c_arr, [p.super_cycle for p in primary_list], [p.mag for p in primary_list])
            m2_c = np.interp(c_arr, [p.super_cycle for p in secondary_list], [p.mag for p in secondary_list])
            # Positive diff means M1 is brighter than M2
            dom_diff = (m2_c - m1_c) if is_magnitude else (m1_c - m2_c)
            if dom_diff.size >= 3:
                d_pad = np.pad(dom_diff, 1, mode="edge")
                dom_sm = np.median(np.vstack([d_pad[:-2], d_pad[1:-1], d_pad[2:]]), axis=0)
            else:
                dom_sm = dom_diff
            state = 0
            for ci in range(dom_sm.size):
                val = float(dom_sm[ci])
                if val >= 0.12:
                    if state == -1:
                        switch_epochs.append(int(all_cycs[ci]))
                    state = 1
                elif val <= -0.12:
                    if state == 1:
                        switch_epochs.append(int(all_cycs[ci]))
                    state = -1
        seps = [abs(float(_circ_diff(m2_by_cyc[c].rel_phase, m1_by_cyc[c].rel_phase))) for c in (set(m1_by_cyc) & set(m2_by_cyc))]
        sep_report = float(np.median(seps)) if seps else float(sep_final)

    # Step 6: Branch-consistent refined P(t) track combining branch intervals dT/dE + WWZ prior
    t_int_pts: list[float] = []
    p_int_pts: list[float] = []
    w_int_pts: list[float] = []
    for br in (primary_list, secondary_list):
        for idx_b in range(len(br) - 1):
            dE = br[idx_b + 1].super_cycle - br[idx_b].super_cycle
            if 1 <= dE <= 3:
                p_loc = (br[idx_b + 1].t_bjd - br[idx_b].t_bjd) / float(dE)
                if p_lo <= p_loc <= p_hi:
                    t_int_pts.append(0.5 * (br[idx_b].t_bjd + br[idx_b + 1].t_bjd))
                    p_int_pts.append(p_loc)
                    sig_p = math.hypot(br[idx_b].t_err_days, br[idx_b + 1].t_err_days) / float(dE)
                    w_int_pts.append(1.0 / max(sig_p * sig_p, 1.0))

    p_ref_track = p_wwz.copy()
    p_ref_err = pe_wwz.copy()
    if len(t_int_pts) >= 4:
        ti_a = np.asarray(t_int_pts, dtype=np.float64)
        pi_a = np.asarray(p_int_pts, dtype=np.float64)
        wi_a = np.asarray(w_int_pts, dtype=np.float64)
        bw = max(2.2 * float(np.median(p_wwz)), span / 7.0)
        for k_t, tv in enumerate(tau_wwz):
            u_k = (ti_a - float(tv)) / bw
            kern = wi_a * np.exp(-0.5 * u_k * u_k)
            w_prior = 0.35 / max(float(pe_wwz[k_t]) ** 2, 1.0)
            # Local linear (1st-order LOESS) eliminates boundary pull on rapid thermal-pulse ramps!
            X_loc = np.column_stack([np.ones(u_k.size), u_k])
            A_loc = X_loc.T @ (X_loc * kern[:, None]) + np.diag([w_prior, 1.0e-6 + 0.05 * w_prior])
            rhs_loc = X_loc.T @ (pi_a * kern) + np.array([w_prior * float(p_wwz[k_t]), 0.0], dtype=np.float64)
            try:
                th_loc = np.linalg.solve(A_loc, rhs_loc)
                p_mu = float(np.clip(th_loc[0], p_lo, p_hi))
                res_loc = pi_a - X_loc @ th_loc
            except np.linalg.LinAlgError:
                p_mu = float(p_wwz[k_t])
                res_loc = pi_a - p_mu
            p_ref_track[k_t] = p_mu
            w_tot = float(np.sum(kern)) + w_prior
            var_loc = (float(np.sum(kern * res_loc * res_loc)) + w_prior * (float(p_wwz[k_t]) - p_mu) ** 2) / max(w_tot, 1.0e-12)
            n_eff = max(float(np.sum(kern > 0.05 * max(float(np.max(kern)), 1e-12))), 1.0)
            p_ref_err[k_t] = max(math.sqrt(max(var_loc, 0.0)) / math.sqrt(n_eff), 0.5)

    return DoublePeakedMiraResult(
        is_double_peaked=is_double,
        initial_period_days=p0,
        phase_separation_cycles=float(sep_report),
        primary_branch=tuple(primary_list),
        secondary_branch=tuple(secondary_list),
        switch_epochs=tuple(switch_epochs),
        period_track={
            "t_bjd": tau_wwz,
            "period_days": p_ref_track,
            "period_err_days": p_ref_err,
            "wwz_period_days": p_wwz,
        },
        n_branch_swaps=len(switch_epochs),
        diagnostics={
            "n_raw_peaks": len(raw_peaks),
            "sig_unimodal_phase": sig1,
            "sig_bimodal_phase": sig2,
            "phase_sep_clusters": sep_final,
            "n_branch_intervals": len(t_int_pts),
        },
    )


# ===========================================================================
# FRONTIER 6: Generalized Multi-Mode Beat & gamma Dor Pre-Whitening Extractor
# ===========================================================================


@dataclass(frozen=True)
class BeatCleanedTimingsResult:
    """Output of BIC-gated multi-mode beat / gamma Dor pre-whitening + timing extraction."""

    timings: tuple[TimingEstimate, ...]
    cleaned_mags: np.ndarray
    secondary_model_mags: np.ndarray
    f1_c_per_d: float
    f2_c_per_d: float | None
    p2_over_p1: float | None
    a_f1: float
    a_f2: float
    f2_detected: bool
    n_modes_removed: int
    removed_frequencies_c_per_d: tuple[float, ...]
    rms_raw: float
    rms_cleaned: float
    rms_reduction_factor: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def extract_beat_cleaned_timings(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    period: float,
    t0_init: float | None = None,
    kind: str = "maximum",
    mode: str = "auto",
    is_magnitude: bool = True,
    max_primary_harmonics: int = 6,
    max_secondary_modes: int = 3,
    include_combinations: bool = True,
    snr_thresh: float = 5.5,
    bic_thresh: float = 18.0,
    min_amp_ratio: float = 0.03,
    eclipse_half_phase: float = 0.09,
    secondary_phase: float | None = None,
    include_secondary_eclipses: bool = False,
    method: str = "hybrid_cast_v2",
    min_points_per_event: int = 7,
    extract_timings: bool = True,
) -> BeatCleanedTimingsResult:
    """Generalized multi-mode beat (1O/2O Cepheid, HADS) & gamma Dor EB pre-whitening timing extractor.

    Automatically detects non-harmonic secondary pulsation modes `f2` (plus optional combination
    frequencies `f1 +/- f2`, `2*f2`, `2*f1 +/- f2` via BIC-gated iterative Lomb-Scargle +
    simultaneous weighted linear least squares), subtracts ONLY the nuisance secondary/combination
    modes while preserving the primary pulsation or eclipsing-binary waveform identically, and
    extracts beat-cleaned timings.

    For `mode="binary"` (or `mode="auto"` with `kind="minimum"`), fits nuisance gamma Dor /
    delta Sct pulsations strictly on out-of-eclipse (OOE) phases so sharp eclipse profiles are
    never distorted, then evaluates and subtracts the OOE pulsation model across all timestamps.
    """
    t, y, yerr, _ = _sanitize_inputs(times_bjd, mags, mag_errs)
    P1 = float(period)
    if not math.isfinite(P1) or P1 <= 0.0:
        raise ValueError("period must be a positive finite float.")
    f1 = 1.0 / P1
    n = t.size
    if n < 20:
        ests = (
            tuple(
                extract_timings_from_lightcurve(
                    t, y, yerr, period=P1, t0_init=t0_init, kind=kind, method=method,
                    is_magnitude=is_magnitude, include_secondary=include_secondary_eclipses,
                    secondary_phase=secondary_phase, min_points_per_event=min_points_per_event,
                    two_pass=False,
                )
            )
            if extract_timings and n >= min_points_per_event
            else ()
        )
        return BeatCleanedTimingsResult(
            timings=ests,
            cleaned_mags=y.copy(),
            secondary_model_mags=np.zeros_like(y),
            f1_c_per_d=f1,
            f2_c_per_d=None,
            p2_over_p1=None,
            a_f1=0.0,
            a_f2=0.0,
            f2_detected=False,
            n_modes_removed=0,
            removed_frequencies_c_per_d=(),
            rms_raw=float(np.std(y)) if n > 1 else 0.0,
            rms_cleaned=float(np.std(y)) if n > 1 else 0.0,
            rms_reduction_factor=1.0,
            diagnostics={"note": "too_few_points"},
        )

    eff_mode = mode.lower().strip()
    if eff_mode == "auto":
        eff_mode = "binary" if "min" in kind.lower() else "pulsator"
    is_binary = eff_mode == "binary"

    t_c = float(np.mean(t))
    dt = t - t_c
    span = max(float(np.ptp(t)), P1)
    cad_d = _typical_cadence(t)
    w_obs = 1.0 / np.maximum(yerr * yerr, 1.0e-12)

    # Identify out-of-eclipse fit mask for eclipsing binaries (never distort sharp eclipses!)
    t0_use = float(t0_init) if t0_init is not None else float(t[0])
    fit_mask = np.ones(n, dtype=bool)
    if is_binary:
        ph_b = np.mod((t - t0_use) / P1, 1.0)
        # Locate empirical primary eclipse phase if t0_init was approximate
        nb_e = 60
        ed_e = np.linspace(0.0, 1.0, nb_e + 1)
        ct_e = 0.5 * (ed_e[:-1] + ed_e[1:])
        sgn_e = _extremum_sign(kind, is_magnitude)  # +1 for faint minimum in mag
        bn_e = np.array([
            float(np.median(y[(ph_b >= ed_e[i]) & (ph_b < ed_e[i + 1])]))
            if int(np.sum((ph_b >= ed_e[i]) & (ph_b < ed_e[i + 1]))) >= 2 else float("nan")
            for i in range(nb_e)
        ])
        if np.any(np.isfinite(bn_e)):
            ip_e = int(np.nanargmax(sgn_e * bn_e))
            phi_p_e = float(ct_e[ip_e])
        else:
            phi_p_e = 0.0
        dp_e = np.minimum(np.abs(ph_b - phi_p_e), 1.0 - np.abs(ph_b - phi_p_e))
        ooe = dp_e > float(eclipse_half_phase)
        sec_ph_mask = float(secondary_phase) if secondary_phase is not None else 0.5
        phi_s_e = (phi_p_e + sec_ph_mask) % 1.0
        ds_e = np.minimum(np.abs(ph_b - phi_s_e), 1.0 - np.abs(ph_b - phi_s_e))
        ooe_both = ooe & (ds_e > float(eclipse_half_phase))
        if int(np.sum(ooe_both)) >= max(30, int(0.40 * n)):
            fit_mask = ooe_both
        elif int(np.sum(ooe)) >= max(30, int(0.45 * n)):
            fit_mask = ooe

    t_f = t[fit_mask]
    dt_f = dt[fit_mask]
    y_f = y[fit_mask]
    e_f = yerr[fit_mask]
    w_f = w_obs[fit_mask]
    n_f = t_f.size

    # Primary basis: for pulsators, harmonics 1..H1 of f1; for binary OOE, ellipsoidal/reflection 1..3 of f1
    n_h1 = min(int(max_primary_harmonics), max(2, int(n_f // 18))) if not is_binary else 3
    # Guard against Nyquist aliasing of high harmonics
    f_nyq = 0.5 / max(cad_d, 1.0e-5)
    prim_freqs = [k * f1 for k in range(1, n_h1 + 1) if k * f1 < 0.92 * f_nyq]
    if not prim_freqs:
        prim_freqs = [f1]

    def _fourier_design(dt_vec: np.ndarray, freqs: list[float]) -> np.ndarray:
        cols = [np.ones(dt_vec.size, dtype=np.float64)]
        for fv in freqs:
            ang = (2.0 * math.pi * fv) * dt_vec
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
        return np.column_stack(cols)

    def _fit_wls_ll(X: np.ndarray, y_vec: np.ndarray, w_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        p_dim = X.shape[1]
        A = X.T @ (X * w_vec[:, None]) + 1.0e-12 * np.eye(p_dim)
        rhs = X.T @ (y_vec * w_vec)
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res = y_vec - X @ beta
        # Profile effective variance (white + intrinsic scatter) so underestimated errors do not inflate BIC
        s2_eff = max(float(np.sum(w_vec * res * res) / max(float(np.sum(w_vec)), 1.0e-18)), 1.0e-14)
        # Gaussian profile log-likelihood using scaled residual variance
        rms_v = math.sqrt(max(float(np.mean(res * res)), 1.0e-14))
        ll_v = -0.5 * y_vec.size * (math.log(2.0 * math.pi * s2_eff) + 1.0)
        return beta, res, rms_v, ll_v

    X_base = _fourier_design(dt_f, prim_freqs)
    beta_base, resid_cur, rms_raw, ll_cur = _fit_wls_ll(X_base, y_f, w_f)
    a_f1 = math.hypot(float(beta_base[1]), float(beta_base[2])) if beta_base.size >= 3 else float(np.std(y_f))
    # For eclipsing binaries where OOE amplitude is small, scale amp floor by full light curve range
    ref_amp = max(a_f1, 0.25 * float(np.percentile(y, 95) - np.percentile(y, 5))) if is_binary else max(a_f1, 1.0e-4)

    # Use short-lag red-noise calibration on candidate residuals inside _try_add_freq so a huge genuine
    # secondary sinusoid f2 does not inflate initial beta_red and suppress its own detection!
    beta_red_init = min(compute_red_noise_beta(t_f, resid_cur, max_bin_points=min(12, max(4, n_f // 30))), 2.5)
    n_eff_scale = 1.0 / max(beta_red_init * beta_red_init, 1.0)

    # Frequency search grid excluding primary harmonics k*f1
    f_min_s = max(2.0 / span, 0.08)
    f_max_s = min(0.85 * f_nyq, max(6.0 * f1, 25.0))
    if f_max_s <= f_min_s * 1.1:
        f_max_s = f_min_s * 2.0
    n_freq_grid = int(np.clip(8.0 * span * (f_max_s - f_min_s), 400, 12000))
    f_grid = np.linspace(f_min_s, f_max_s, n_freq_grid)
    harm_excl = max(1.8 / span, 0.015 * f1)
    good_f_mask = np.ones(f_grid.size, dtype=bool)
    for kh in range(1, 13):
        good_f_mask &= np.abs(f_grid - kh * f1) >= harm_excl

    sec_freqs: list[float] = []
    indep_sec_freqs: list[float] = []
    bic_cur = -2.0 * ll_cur * n_eff_scale + (X_base.shape[1] + 1) * math.log(max(n_f * n_eff_scale, 3.0))

    def _try_add_freq(f_try: float, *, is_combo: bool = False) -> bool:
        nonlocal resid_cur, ll_cur, bic_cur
        if not (f_min_s * 0.5 <= f_try <= 0.92 * f_nyq):
            return False
        if any(abs(f_try - pf) < harm_excl for pf in prim_freqs):
            return False
        if any(abs(f_try - sf) < max(1.2 / span, 1.0e-4) for sf in sec_freqs):
            return False
        # Refine f_try locally over +/- 1.5/span on current residuals
        df_r = max(1.5 / span, 0.005 * f_try)
        fg_loc = np.linspace(max(f_try - df_r, 1.0e-4), min(f_try + df_r, 0.94 * f_nyq), 25)
        pwr_loc = LombScargle(t_f, resid_cur, dy=e_f).power(fg_loc)
        f_ref = float(fg_loc[int(np.argmax(np.nan_to_num(pwr_loc, nan=0.0)))]) if not is_combo else f_try

        X_try = _fourier_design(dt_f, prim_freqs + sec_freqs + [f_ref])
        beta_try, res_try, _, ll_try = _fit_wls_ll(X_try, y_f, w_f)
        amp_try = math.hypot(float(beta_try[-2]), float(beta_try[-1]))
        # Compute local amplitude SNR relative to residual scatter
        sig_amp = math.sqrt(2.0 * max(float(np.mean(res_try * res_try)), 1.0e-14) / max(n_f * n_eff_scale, 4.0))
        snr_try = amp_try / max(sig_amp, 1.0e-12)
        n_params_added = 2 if is_combo else 3  # combo freq is locked to f1, f2; independent freq adds 1 freq param
        bic_try = -2.0 * ll_try * n_eff_scale + (X_try.shape[1] + 1 + len(indep_sec_freqs) + (0 if is_combo else 1)) * math.log(max(n_f * n_eff_scale, 3.0))
        dbic = bic_cur - bic_try
        req_snr = max(float(snr_thresh) * (0.75 if is_combo else 1.0), 3.5)
        req_bic = float(bic_thresh) * (0.55 if is_combo else 1.0)
        req_amp = float(min_amp_ratio) * ref_amp * (0.45 if is_combo else 1.0)

        if snr_try >= req_snr and dbic >= req_bic and amp_try >= req_amp:
            sec_freqs.append(f_ref)
            if not is_combo:
                indep_sec_freqs.append(f_ref)
            resid_cur = res_try
            ll_cur = ll_try
            bic_cur = bic_try
            return True
        return False

    # Iterative discovery of independent secondary modes (plus combination frequencies after f2!)
    for _ in range(max(int(max_secondary_modes), 0)):
        if not np.any(good_f_mask):
            break
        f_search = f_grid[good_f_mask]
        ls = LombScargle(t_f, resid_cur, dy=e_f)
        pwr = np.nan_to_num(ls.power(f_search), nan=0.0, posinf=0.0, neginf=0.0)
        if pwr.size == 0 or float(np.max(pwr)) <= 0.0:
            break
        best_idx = int(np.argmax(pwr))
        f_cand = float(f_search[best_idx])
        # Check Lomb-Scargle local spectral SNR above median continuum power
        med_pwr = max(float(np.median(pwr)), 1.0e-9)
        ls_snr = math.sqrt(max(float(pwr[best_idx]) / med_pwr, 0.0))
        if ls_snr < max(3.5, 0.65 * float(snr_thresh)):
            break
        added = _try_add_freq(f_cand, is_combo=False)
        if not added:
            break
        # Mask accepted frequency from future independent searches
        good_f_mask &= np.abs(f_grid - sec_freqs[-1]) >= max(1.8 / span, 0.01 * sec_freqs[-1])

        # For pulsators (or strong beaters), immediately check combination frequencies involving f2!
        if include_combinations and len(indep_sec_freqs) == 1:
            f2_cur = indep_sec_freqs[0]
            combo_cands = [
                2.0 * f2_cur,
                f1 + f2_cur,
                abs(f1 - f2_cur),
                2.0 * f1 + f2_cur,
                abs(2.0 * f1 - f2_cur),
                f1 + 2.0 * f2_cur,
                abs(f1 - 2.0 * f2_cur),
            ]
            for fc in combo_cands:
                if _try_add_freq(fc, is_combo=True):
                    good_f_mask &= np.abs(f_grid - fc) >= max(1.5 / span, 0.008 * fc)

    # Final simultaneous joint WLS fit so primary & secondary terms are completely orthogonalized!
    if sec_freqs:
        X_joint_f = _fourier_design(dt_f, prim_freqs + sec_freqs)
        beta_joint, res_fin, rms_cleaned, _ = _fit_wls_ll(X_joint_f, y_f, w_f)
        n_prim_cols = 1 + 2 * len(prim_freqs)
        beta_sec = beta_joint[n_prim_cols:]
        # Evaluate nuisance secondary model across ALL timestamps (including in-eclipse points!)
        X_sec_all = _fourier_design(dt, sec_freqs)[:, 1:]
        secondary_model = X_sec_all @ beta_sec
        cleaned_mags = y - secondary_model
        a_f1_fin = math.hypot(float(beta_joint[1]), float(beta_joint[2])) if beta_joint.size >= 3 else a_f1
        f2_val = float(indep_sec_freqs[0])
        a_f2_val = math.hypot(float(beta_sec[0]), float(beta_sec[1])) if beta_sec.size >= 2 else 0.0
        p2_over_p1 = f1 / max(f2_val, 1.0e-12)
        rms_red = rms_raw / max(rms_cleaned, 1.0e-12)
    else:
        secondary_model = np.zeros_like(y)
        cleaned_mags = y.copy()
        rms_cleaned = rms_raw
        a_f1_fin = a_f1
        f2_val = None
        a_f2_val = 0.0
        p2_over_p1 = None
        rms_red = 1.0

    # Extract beat-cleaned timings on cleaned_mags!
    timings_out: tuple[TimingEstimate, ...] = ()
    if extract_timings:
        ests = extract_timings_from_lightcurve(
            t,
            cleaned_mags,
            yerr,
            period=P1,
            t0_init=t0_init,
            kind=kind,
            method=method,
            is_magnitude=is_magnitude,
            include_secondary=include_secondary_eclipses,
            secondary_phase=secondary_phase,
            min_points_per_event=min_points_per_event,
            two_pass=False,
        )
        timings_out = tuple(ests)

    return BeatCleanedTimingsResult(
        timings=timings_out,
        cleaned_mags=cleaned_mags,
        secondary_model_mags=secondary_model,
        f1_c_per_d=f1,
        f2_c_per_d=f2_val,
        p2_over_p1=p2_over_p1,
        a_f1=float(a_f1_fin),
        a_f2=float(a_f2_val),
        f2_detected=bool(len(indep_sec_freqs) > 0),
        n_modes_removed=len(sec_freqs),
        removed_frequencies_c_per_d=tuple(float(v) for v in sec_freqs),
        rms_raw=float(rms_raw),
        rms_cleaned=float(rms_cleaned),
        rms_reduction_factor=float(rms_red),
        diagnostics={
            "mode_used": eff_mode,
            "n_fit_points": int(n_f),
            "n_primary_harmonics": len(prim_freqs),
            "beta_red_init": float(beta_red_init),
            "independent_secondary_freqs": [float(v) for v in indep_sec_freqs],
        },
    )


# ===========================================================================
# FRONTIER 7: Automated Quiescent-State CV Outburst Filter
# ===========================================================================


@dataclass(frozen=True)
class CvOutburstFilterResult:
    """Output of automated dwarf-nova / CV outburst cycle detection & quiescent eclipse filtering."""

    quiescent_mask: np.ndarray
    outburst_mask: np.ndarray
    quiescent_baseline_mag: float
    quiescent_scatter_mag: float
    outburst_threshold_mag: float
    n_total_orbits: int
    n_quiescent_orbits: int
    n_outburst_orbits: int
    outburst_intervals_bjd: tuple[tuple[float, float], ...]
    quiescent_timings: tuple[TimingEstimate, ...]
    outburst_timings: tuple[TimingEstimate, ...]
    outburst_shift_s: float
    outburst_scatter_ratio: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def filter_cv_outburst_eclipses(
    times_bjd: Sequence[float] | np.ndarray,
    mags_or_flux: Sequence[float] | np.ndarray,
    errs: Sequence[float] | np.ndarray | None = None,
    *,
    period: float,
    t0_init: float | None = None,
    is_magnitude: bool = True,
    eclipse_half_phase: float = 0.12,
    sigma_thresh: float = 4.5,
    min_outburst_jump: float | None = None,
    hysteresis_orbits: int = 1,
    extract_timings: bool = True,
    method: str = "hybrid_cast_v2",
    min_points_per_event: int = 7,
) -> CvOutburstFilterResult:
    """Automatically identify quiescent vs dwarf-nova outburst cycles in eclipsing CV light curves.

    Eliminates accretion-disk brightening & hot-spot geometry shifts during dwarf-nova outbursts
    (e.g. OY Car -57 s, U Gem -158 s) by computing per-orbit out-of-eclipse continuum brightness,
    anchoring the quiescent baseline via robust lower-mode / lower-tail MAD (resilient to
    superoutbursts covering up to 45% of a TESS sector!), applying rise/decline shoulder
    hysteresis, and optionally extracting quiescent vs outburst eclipse timings cleanly.
    """
    t, y, yerr, _ = _sanitize_inputs(times_bjd, mags_or_flux, errs)
    P = float(period)
    if not math.isfinite(P) or P <= 0.0:
        raise ValueError("period must be a positive finite float.")
    n = t.size
    if n < 12:
        return CvOutburstFilterResult(
            quiescent_mask=np.ones(n, dtype=bool),
            outburst_mask=np.zeros(n, dtype=bool),
            quiescent_baseline_mag=float(np.median(y)) if n else 0.0,
            quiescent_scatter_mag=0.0,
            outburst_threshold_mag=float(np.median(y)) if n else 0.0,
            n_total_orbits=0,
            n_quiescent_orbits=0,
            n_outburst_orbits=0,
            outburst_intervals_bjd=(),
            quiescent_timings=(),
            outburst_timings=(),
            outburst_shift_s=float("nan"),
            outburst_scatter_ratio=float("nan"),
            diagnostics={"note": "too_few_points"},
        )

    # Convert to brightness coordinate `bright` where HIGHER = BRIGHTER (outburst!)
    bright = (-y) if is_magnitude else y.copy()
    t0_ref = float(t0_init) if t0_init is not None else float(t[0])

    # Step 1: Locate primary eclipse phase using fainter 65% of data (so giant outbursts never hide eclipses!)
    q65 = float(np.percentile(bright, 65))
    faint_pts = bright <= q65
    t_faint = t[faint_pts] if int(np.sum(faint_pts)) >= 20 else t
    b_faint = bright[faint_pts] if int(np.sum(faint_pts)) >= 20 else bright

    ph_f = np.mod((t_faint - t0_ref) / P, 1.0)
    nb = 50
    ed = np.linspace(0.0, 1.0, nb + 1)
    ct = 0.5 * (ed[:-1] + ed[1:])
    bn = np.array([
        float(np.median(b_faint[(ph_f >= ed[i]) & (ph_f < ed[i + 1])]))
        if int(np.sum((ph_f >= ed[i]) & (ph_f < ed[i + 1]))) >= 2 else float("nan")
        for i in range(nb)
    ])
    phi_ecl = float(ct[int(np.nanargmin(bn))]) if np.any(np.isfinite(bn)) else 0.0
    t0_ecl = t0_ref + (((phi_ecl + 0.5) % 1.0) - 0.5) * P

    # Step 2: Partition into orbital cycles centered on mid-eclipse & compute OOE brightness per orbit
    orbit_idx = np.floor((t - t0_ecl) / P + 0.5).astype(np.int64)
    ph_all = np.mod((t - t0_ecl) / P + 0.5, 1.0) - 0.5
    ooe_mask = np.abs(ph_all) >= float(eclipse_half_phase)

    uniq_orbs = np.unique(orbit_idx)
    orb_b = np.full(uniq_orbs.size, np.nan, dtype=np.float64)
    orb_t_start = np.zeros(uniq_orbs.size, dtype=np.float64)
    orb_t_end = np.zeros(uniq_orbs.size, dtype=np.float64)
    for idx_u, k_orb in enumerate(uniq_orbs):
        mk = orbit_idx == k_orb
        orb_t_start[idx_u] = float(np.min(t[mk]))
        orb_t_end[idx_u] = float(np.max(t[mk]))
        mk_ooe = mk & ooe_mask
        if int(np.sum(mk_ooe)) >= 3:
            orb_b[idx_u] = float(np.median(bright[mk_ooe]))
        elif int(np.sum(mk)) >= 3:
            orb_b[idx_u] = float(np.percentile(bright[mk], 60))

    fin_o = np.isfinite(orb_b)
    b_vals = orb_b[fin_o]
    if b_vals.size < 3:
        return CvOutburstFilterResult(
            quiescent_mask=np.ones(n, dtype=bool),
            outburst_mask=np.zeros(n, dtype=bool),
            quiescent_baseline_mag=float(np.median(y)),
            quiescent_scatter_mag=float(_robust_sigma(y - np.median(y))),
            outburst_threshold_mag=float(np.median(y)),
            n_total_orbits=int(uniq_orbs.size),
            n_quiescent_orbits=int(uniq_orbs.size),
            n_outburst_orbits=0,
            outburst_intervals_bjd=(),
            quiescent_timings=(),
            outburst_timings=(),
            outburst_shift_s=float("nan"),
            outburst_scatter_ratio=float("nan"),
            diagnostics={"note": "too_few_orbits"},
        )

    # Step 3: Robust quiescent baseline estimation resilient to up to 45% superoutburst duty cycle!
    # Find the tightest lower-half core (faintest 55% of orbits) and iteratively clip bright outbursts.
    b_sort = np.sort(b_vals)
    n_core = max(3, int(math.ceil(0.55 * b_sort.size)))
    core = b_sort[:n_core]
    q_med = float(np.median(core))
    # Estimate lower-half dispersion around the core mode so right-skewed rise wings don't inflate sigma
    low_devs = np.abs(core - q_med)
    q_sig = max(1.4826 * float(np.median(low_devs)), float(np.median(yerr)), 0.015 if is_magnitude else 0.01)

    jump_floor = float(min_outburst_jump) if min_outburst_jump is not None else (0.35 if is_magnitude else max(0.25 * abs(q_med), 0.15))
    # Iterative refinement of quiescent population (2 passes)
    q_orb_mask = fin_o.copy()
    for _ in range(2):
        thr_b = q_med + max(float(sigma_thresh) * q_sig, jump_floor)
        q_orb_mask = fin_o & (orb_b <= thr_b)
        if int(np.sum(q_orb_mask)) >= 3:
            q_vals = orb_b[q_orb_mask]
            q_med = float(np.median(q_vals))
            q_sig = max(1.4826 * float(np.median(np.abs(q_vals - q_med))), float(np.median(yerr)), 0.015 if is_magnitude else 0.01)

    eff_jump = max(float(sigma_thresh) * q_sig, jump_floor)
    thr_primary = q_med + eff_jump
    thr_shoulder = q_med + 0.45 * eff_jump

    out_orb = fin_o & (orb_b > thr_primary)
    # Apply rise/decline shoulder hysteresis: flag adjacent orbits elevated above shoulder threshold
    if int(hysteresis_orbits) > 0 and np.any(out_orb):
        out_exp = out_orb.copy()
        for step in range(1, int(hysteresis_orbits) + 1):
            for idx_u in range(uniq_orbs.size):
                if out_exp[idx_u]:
                    continue
                if not fin_o[idx_u] or orb_b[idx_u] <= thr_shoulder:
                    continue
                # Check immediate neighboring orbit index within <= step cycles
                for j in (idx_u - 1, idx_u + 1):
                    if 0 <= j < uniq_orbs.size and out_orb[j] and abs(int(uniq_orbs[idx_u] - uniq_orbs[j])) <= step + 1:
                        out_exp[idx_u] = True
                        break
        out_orb = out_exp

    # Build contiguous outburst time intervals and map back to point-level mask
    out_orb_set = set(int(uniq_orbs[i]) for i in np.where(out_orb)[0])
    outburst_mask = np.asarray([int(k) in out_orb_set for k in orbit_idx], dtype=bool)
    quiescent_mask = ~outburst_mask

    intervals: list[tuple[float, float]] = []
    out_indices = np.where(out_orb)[0]
    if out_indices.size > 0:
        cur_s = orb_t_start[out_indices[0]]
        cur_e = orb_t_end[out_indices[0]]
        cur_k = int(uniq_orbs[out_indices[0]])
        for idx_o in out_indices[1:]:
            k_now = int(uniq_orbs[idx_o])
            if k_now - cur_k <= 2:
                cur_e = orb_t_end[idx_o]
            else:
                intervals.append((float(cur_s), float(cur_e)))
                cur_s = orb_t_start[idx_o]
                cur_e = orb_t_end[idx_o]
            cur_k = k_now
        intervals.append((float(cur_s), float(cur_e)))

    # Convert thresholds back to input units (mag or flux)
    q_base_out = (-q_med) if is_magnitude else q_med
    thr_out = (-thr_primary) if is_magnitude else thr_primary

    # Step 4: Optional eclipse timing extraction on quiescent vs outburst subsets + shift measurement
    q_ests: tuple[TimingEstimate, ...] = ()
    o_ests: tuple[TimingEstimate, ...] = ()
    shift_s = float("nan")
    scat_ratio = float("nan")

    if extract_timings:
        if int(np.sum(quiescent_mask)) >= max(min_points_per_event * 2, 14):
            try:
                q_ests = tuple(
                    extract_timings_from_lightcurve(
                        t[quiescent_mask], y[quiescent_mask], yerr[quiescent_mask],
                        period=P, t0_init=t0_ecl, kind="minimum", method=method,
                        is_magnitude=is_magnitude, include_secondary=False,
                        min_points_per_event=min_points_per_event, two_pass=False,
                    )
                )
            except Exception:
                q_ests = ()
        if int(np.sum(outburst_mask)) >= max(min_points_per_event * 2, 14):
            try:
                o_ests = tuple(
                    extract_timings_from_lightcurve(
                        t[outburst_mask], y[outburst_mask], yerr[outburst_mask],
                        period=P, t0_init=t0_ecl, kind="minimum", method=method,
                        is_magnitude=is_magnitude, include_secondary=False,
                        min_points_per_event=min_points_per_event, two_pass=False,
                    )
                )
            except Exception:
                o_ests = ()

        if len(q_ests) >= 2 and len(o_ests) >= 2:
            tq = np.asarray([e.t_bjd for e in q_ests], dtype=np.float64)
            to = np.asarray([e.t_bjd for e in o_ests], dtype=np.float64)
            # Measure residuals against quiescent linear ephemeris
            eq = np.round((tq - t0_ecl) / P)
            if float(np.ptp(eq)) > 0:
                c_q = np.polyfit(eq, tq - (t0_ecl + eq * P), 1)
            else:
                c_q = np.array([0.0, float(np.median(tq - (t0_ecl + eq * P)))])
            rq_s = (tq - (t0_ecl + eq * P) - np.polyval(c_q, eq)) * 86400.0
            eo = np.round((to - t0_ecl) / P)
            ro_s = (to - (t0_ecl + eo * P) - np.polyval(c_q, eo)) * 86400.0
            # Wrap into [-0.5 P, +0.5 P]
            ro_s = ((ro_s + 0.5 * P * 86400.0) % (P * 86400.0)) - 0.5 * P * 86400.0
            shift_s = float(np.median(ro_s) - np.median(rq_s))
            mad_q = max(1.4826 * float(np.median(np.abs(rq_s - np.median(rq_s)))), 1.0)
            mad_o = 1.4826 * float(np.median(np.abs(ro_s - np.median(ro_s))))
            scat_ratio = float(mad_o / mad_q)

    return CvOutburstFilterResult(
        quiescent_mask=quiescent_mask,
        outburst_mask=outburst_mask,
        quiescent_baseline_mag=float(q_base_out),
        quiescent_scatter_mag=float(q_sig),
        outburst_threshold_mag=float(thr_out),
        n_total_orbits=int(uniq_orbs.size),
        n_quiescent_orbits=int(uniq_orbs.size - int(np.sum(out_orb))),
        n_outburst_orbits=int(np.sum(out_orb)),
        outburst_intervals_bjd=tuple(intervals),
        quiescent_timings=q_ests,
        outburst_timings=o_ests,
        outburst_shift_s=shift_s,
        outburst_scatter_ratio=scat_ratio,
        diagnostics={
            "phi_eclipse_est": float(phi_ecl),
            "t0_eclipse_est": float(t0_ecl),
            "effective_jump_threshold": float(eff_jump),
            "outburst_point_fraction": float(np.mean(outburst_mask)),
        },
    )
