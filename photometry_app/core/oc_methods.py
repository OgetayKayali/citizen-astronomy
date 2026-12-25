"""Core variable-star O-C timing extraction algorithms.

Implements uniform interfaces for classical and modern timing estimators:
  - legacy_quadratic: faithful 5-point unweighted quadratic baseline (CAst v1)
  - kwee_van_woerden: Kwee & van Woerden (1956) reflection method + optional bootstrap
  - adaptive_poly: IRLS Huber/Tukey local quadratic/quartic fit over adaptive window
  - mikulasek: Mikulasek (2015, A&A 584, A8) phenomenological eclipse profile
  - template_phase_shift: multi-harmonic Fourier or periodic P-spline master template
    phase-shift estimator supporting multi-band scaling and sparse survey chunks
  - asymmetric_pulsator: skewed template + rising-branch-anchored estimator for
    RRab (incl. Blazhko), HADS, Cepheids, and Miras
  - hybrid_cast_v2: adaptive morphology/cadence selector + Mikulasek/template fusion
    with outlier clipping, red-noise beta calibration, and quality flagging

Plus automatic multi-cycle & sparse-survey event segmentation
(`extract_timings_from_lightcurve`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import BSpline, interp1d
from scipy.optimize import least_squares, minimize_scalar


MAD_TO_SIGMA = 1.482602218505602
MIN_TIME_ERR_DAYS = 1.0e-7


@dataclass(frozen=True)
class TimingEstimate:
    """Standardized output for all O-C timing extraction estimators."""

    t_bjd: float
    t_err: float
    t_err_raw: float
    red_noise_beta: float
    method: str
    kind: str
    depth_or_amp: float
    snr: float
    n_points: int
    asymmetry_index: float
    completeness_frac: float
    quality_flags: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MasterTemplate:
    """Phase-locked high-SNR master light-curve template (Fourier or periodic B-spline)."""

    period: float
    t0_ref: float
    kind: str
    is_magnitude: bool
    mode: str
    amplitude: float
    baseline: float
    asymmetry_index: float
    duty_cycle: float
    secondary_phase: float | None
    band_params: dict[str, tuple[float, float]]
    residual_rms: float
    n_points: int
    # Internal representation
    fourier_c0: float = 0.0
    fourier_a: tuple[float, ...] = ()
    fourier_b: tuple[float, ...] = ()
    spline_knots: tuple[float, ...] = ()
    spline_coeffs: tuple[float, ...] = ()
    spline_degree: int = 3
    phase_offset: float = 0.0
    rising_branch_range: tuple[float, float] = (-0.18, 0.02)
    noise_f_red: float = 0.0
    noise_tau_days: float = 0.0

    def eval_phase(self, phase: np.ndarray | float) -> np.ndarray:
        """Evaluate template at phase in [0, 1), where phase=0 is locked to target extremum."""
        phi = np.mod(np.asarray(phase, dtype=np.float64) + self.phase_offset, 1.0)
        if self.mode == "bspline" and self.spline_knots:
            knots = np.asarray(self.spline_knots, dtype=np.float64)
            coeffs = np.asarray(self.spline_coeffs, dtype=np.float64)
            bs = BSpline(knots, coeffs, self.spline_degree, extrapolate=False)
            vals = bs(phi)
            return np.asarray(vals, dtype=np.float64)
        out = np.full(phi.shape, self.fourier_c0, dtype=np.float64)
        two_pi = 2.0 * np.pi
        for idx, (ak, bk) in enumerate(zip(self.fourier_a, self.fourier_b), start=1):
            ang = two_pi * idx * phi
            out = out + ak * np.cos(ang) + bk * np.sin(ang)
        return out

    def deriv_phase(self, phase: np.ndarray | float) -> np.ndarray:
        """Exact analytic derivative dT/d(phase)."""
        phi = np.mod(np.asarray(phase, dtype=np.float64) + self.phase_offset, 1.0)
        if self.mode == "bspline" and self.spline_knots:
            knots = np.asarray(self.spline_knots, dtype=np.float64)
            coeffs = np.asarray(self.spline_coeffs, dtype=np.float64)
            bs = BSpline(knots, coeffs, self.spline_degree, extrapolate=False).derivative(1)
            return np.asarray(bs(phi), dtype=np.float64)
        out = np.zeros(phi.shape, dtype=np.float64)
        two_pi = 2.0 * np.pi
        for idx, (ak, bk) in enumerate(zip(self.fourier_a, self.fourier_b), start=1):
            ang = two_pi * idx * phi
            factor = two_pi * idx
            out = out + factor * (-ak * np.sin(ang) + bk * np.cos(ang))
        return out


@dataclass(frozen=True)
class PrewhitenedLightCurve:
    """Result of iterative non-harmonic secondary-mode pre-whitening (e.g. double-mode HADS/RRab)."""

    times: np.ndarray
    mags_clean: np.ndarray
    removed_model: np.ndarray
    primary_freq: float
    detected_modes: tuple[dict[str, float], ...]
    rms_before: float
    rms_after: float
    snr_modes: tuple[float, ...]
    n_modes_removed: int


# ---------------------------------------------------------------------------
# Internal signal, noise, outlier, and morphology utilities
# ---------------------------------------------------------------------------


def _extremum_sign(kind: str, is_magnitude: bool) -> float:
    """Return +1 if target extremum is a numerical maximum in y, -1 if numerical minimum."""
    is_min_brightness = str(kind or "minimum").lower() in {"minimum", "min", "primary_minimum", "secondary_minimum"}
    if is_magnitude:
        return 1.0 if is_min_brightness else -1.0
    return -1.0 if is_min_brightness else 1.0


def _robust_sigma(values: np.ndarray, floor: float = 1.0e-6) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return floor
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    sig = MAD_TO_SIGMA * mad
    if sig <= floor:
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else floor
        sig = max(std, floor)
    return sig


def _sanitize_inputs(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    y = np.asarray(mags, dtype=np.float64).reshape(-1)
    if t.size != y.size:
        raise ValueError("times and mags must have identical lengths.")
    if mag_errs is None:
        e = np.full(t.shape, np.nan, dtype=np.float64)
    else:
        e = np.asarray(mag_errs, dtype=np.float64).reshape(-1)
        if e.size != t.size:
            raise ValueError("mag_errs must match times length.")

    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]
    e = e[valid]
    b_out: np.ndarray | None = None
    if bands is not None:
        b_arr = np.asarray(bands, dtype=object).reshape(-1)
        if b_arr.size != valid.size:
            raise ValueError("bands must match times length.")
        b_out = b_arr[valid]

    order = np.argsort(t)
    t = t[order]
    y = y[order]
    e = e[order]
    if b_out is not None:
        b_out = b_out[order]

    # Fill missing/non-positive errors using robust high-frequency diff scatter
    bad_e = (~np.isfinite(e)) | (e <= 0.0)
    if np.all(bad_e):
        if y.size >= 4:
            diffs = np.diff(y)
            est_e = max(_robust_sigma(diffs) / math.sqrt(2.0), 1.0e-4)
        else:
            est_e = 0.01
        e = np.full(t.shape, est_e, dtype=np.float64)
    elif np.any(bad_e):
        med_e = float(np.median(e[~bad_e]))
        e = np.where(bad_e, max(med_e, 1.0e-5), e)
    return t, y, e, b_out


def _slice_window(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    b: np.ndarray | None,
    t_init: float | None,
    window_half_width: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if t_init is None or window_half_width is None or not math.isfinite(window_half_width) or window_half_width <= 0:
        return t, y, e, b
    mask = np.abs(t - float(t_init)) <= float(window_half_width)
    if int(np.sum(mask)) < 3:
        return t, y, e, b
    return t[mask], y[mask], e[mask], (b[mask] if b is not None else None)


def _clip_local_outliers(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    *,
    sigma_clip: float = 4.0,
    neighbor_k: int = 5,
) -> np.ndarray:
    """Return boolean inlier mask using local rolling-median MAD clipping (preserves sharp peaks)."""
    n = t.size
    if n < 7:
        return np.ones(n, dtype=bool)
    half = max(2, neighbor_k // 2)
    resid = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        # Exclude point i itself so single spikes stand out strongly
        neighbors = np.concatenate([y[lo:i], y[i + 1 : hi]])
        if neighbors.size == 0:
            resid[i] = 0.0
        else:
            # Local linear prediction from nearest left & right neighbor preserves true sharp peaks
            if i > 0 and i < n - 1 and (t[i + 1] > t[i - 1]):
                frac = (t[i] - t[i - 1]) / (t[i + 1] - t[i - 1])
                lin_pred = y[i - 1] + frac * (y[i + 1] - y[i - 1])
                med_pred = float(np.median(neighbors))
                # Use whichever prediction is closer to neighbors' envelope so sharp true peaks aren't clipped
                resid[i] = y[i] - (lin_pred if abs(y[i] - lin_pred) < abs(y[i] - med_pred) else med_pred)
            else:
                resid[i] = y[i] - float(np.median(neighbors))
    sig = _robust_sigma(resid, floor=max(float(np.median(e)) * 0.5, 1.0e-5))
    scale = np.maximum(sig, e)
    mask = np.abs(resid) <= sigma_clip * scale
    if int(np.sum(mask)) < max(5, int(0.6 * n)):
        return np.ones(n, dtype=bool)
    return mask


def estimate_white_red_noise_params(
    times: np.ndarray,
    residuals: np.ndarray,
    *,
    n_fitted_params: int = 0,
) -> tuple[float, float]:
    """Estimate (f_red, tau_days) for white + exponential AR(1) noise: rho(k) = f_red * exp(-k*dt/tau).

    Separates white noise from correlated red noise (ARMA(1,1) / GP Matérn-1/2 kernel)
    via multi-lag autocorrelation log-linear regression, eliminating the 2x underestimation
    of naive lag-1 AR(1) formulas on white+red telescope light curves.
    """
    t = np.asarray(times, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(r)
    t = t[valid]
    r = r[valid]
    if t.size < 16:
        return 0.0, 0.0
    order = np.argsort(t)
    t = t[order]
    r = r[order]

    med = float(np.median(r))
    sig = _robust_sigma(r - med, floor=1.0e-9)
    inl = np.abs(r - med) <= 4.0 * sig
    if int(np.sum(inl)) >= 14:
        t = t[inl]
        r = r[inl]
    r = r - float(np.mean(r))
    if float(np.std(r)) <= 1.0e-12:
        return 0.0, 0.0

    dt = np.diff(t)
    dt_pos = dt[dt > 0]
    if dt_pos.size < 10:
        return 0.0, 0.0
    dt_med = float(np.median(dt_pos))
    n_adj = int(np.sum(dt <= 2.5 * dt_med))
    if n_adj < 10:
        return 0.0, 0.0

    # Kendall finite-sample negative bias correction for post-detrending residuals
    dof_eff = max(float(t.size - n_fitted_params), 12.0)
    max_lag = min(8, max(2, t.size // 8))
    rhos: list[tuple[int, float]] = []
    for k in range(1, max_lag + 1):
        ok = (t[k:] - t[:-k]) <= 2.8 * k * dt_med
        if int(np.sum(ok)) < 10:
            break
        a = r[:-k][ok]
        b = r[k:][ok]
        denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        if denom <= 1.0e-15:
            continue
        rk = float(np.sum(a * b) / denom)
        if t.size < 120 and n_fitted_params > 0:
            rk = min(0.98, rk + (1.0 + 2.0 * max(rk, 0.0)) / dof_eff)
        rhos.append((k, rk))

    if not rhos:
        return 0.0, 0.0
    r1 = rhos[0][1]
    rho_se = 1.0 / math.sqrt(float(n_adj))
    if r1 <= 1.4 * rho_se:
        return 0.0, 0.0

    pos = [(k, rv) for k, rv in rhos if rv > max(0.03, 0.8 * rho_se)]
    if len(pos) >= 2:
        ks = np.asarray([k for k, _ in pos], dtype=np.float64)
        lrs = np.asarray([math.log(rv) for _, rv in pos], dtype=np.float64)
        slope, intercept = np.polyfit(ks, lrs, 1)
        phi = float(np.clip(math.exp(slope), 0.10, 0.992))
        f_red = float(np.clip(math.exp(intercept), 0.0, 0.97))
    else:
        phi = float(np.clip(r1, 0.10, 0.95))
        f_red = phi
    tau_days = -dt_med / math.log(phi)
    return float(f_red), float(tau_days)


def _gls_correlated_beta(
    times: np.ndarray,
    J_raw: np.ndarray,
    w_fit: np.ndarray,
    e_c: np.ndarray,
    s2_scale: float,
    var_wls_t0: float,
    *,
    f_red: float,
    tau_days: float,
    s2_unbiased_floor: float = 0.0,
) -> float:
    """Compute exact White-Huber / GLS sandwich timing error inflation factor beta = sqrt(var_gls / var_wls).

    Evaluates Cov_GLS = (J^T W J)^-1 (J^T W Sigma W J) (J^T W J)^-1 for
    Sigma_ij = s2_eff * e_i * e_j * [(1 - f_red) delta_ij + f_red exp(-|t_i - t_j|/tau)],
    using exact finite-sample correlated-DOF de-biasing on local s2 (without double-counting
    an already-unbiased full-light-curve variance floor).
    """
    n = times.size
    if f_red <= 0.02 or tau_days <= 0.0 or n < 5 or var_wls_t0 <= 0.0:
        return 1.0
    p = J_raw.shape[1]
    bread = J_raw.T @ (J_raw * w_fit[:, None]) + np.diag([1.0e-16] + [1.0e-10] * (p - 1))
    try:
        bread_inv = np.linalg.inv(bread)
    except np.linalg.LinAlgError:
        bread_inv = np.linalg.pinv(bread)

    sw = np.sqrt(np.maximum(w_fit, 0.0))
    J_tilde = J_raw * sw[:, None]

    if n <= 500:
        dt_mat = np.abs(times[:, None] - times[None, :])
        corr_mat = (1.0 - f_red) * np.eye(n, dtype=np.float64) + f_red * np.exp(-np.minimum(dt_mat / tau_days, 40.0))
        tr_ph_c = float(np.trace(bread_inv @ (J_tilde.T @ (corr_mat @ J_tilde))))
        dof_white = max(float(n - p), 1.0)
        dof_corr = max(float(n) - tr_ph_c, 1.0)
        var_debias = float(np.clip(dof_white / dof_corr, 1.0, 9.0))
        s2_eff = max(max(s2_scale, 1.0) * var_debias, float(s2_unbiased_floor))
        sig_vec = np.maximum(e_c, 1.0e-6) * math.sqrt(s2_eff)
        U = J_raw * (w_fit * sig_vec)[:, None]
        meat = U.T @ (corr_mat @ U)
    else:
        # Scalable O(m^2) block-aggregated exponential correlation for high-cadence (e.g. TESS 20-sec, n > 500)
        n_blk = 250
        splits = np.array_split(np.arange(n), n_blk)
        t_blk = np.empty(n_blk, dtype=np.float64)
        Jt_blk = np.empty((n_blk, p), dtype=np.float64)
        for bi, idx_b in enumerate(splits):
            t_blk[bi] = float(np.mean(times[idx_b]))
            Jt_blk[bi] = np.sum(J_tilde[idx_b], axis=0)
        dt_b = np.abs(t_blk[:, None] - t_blk[None, :])
        exp_b = np.exp(-np.minimum(dt_b / tau_days, 40.0))
        tr_white = float(np.trace(bread_inv @ (J_tilde.T @ J_tilde)))
        tr_red = float(np.trace(bread_inv @ (Jt_blk.T @ (exp_b @ Jt_blk))))
        tr_ph_c = (1.0 - f_red) * tr_white + f_red * tr_red
        dof_white = max(float(n - p), 1.0)
        dof_corr = max(float(n) - tr_ph_c, 1.0)
        var_debias = float(np.clip(dof_white / dof_corr, 1.0, 9.0))
        s2_eff = max(max(s2_scale, 1.0) * var_debias, float(s2_unbiased_floor))
        sig_vec = np.maximum(e_c, 1.0e-6) * math.sqrt(s2_eff)
        U = J_raw * (w_fit * sig_vec)[:, None]
        U_blk = np.empty((n_blk, p), dtype=np.float64)
        for bi, idx_b in enumerate(splits):
            U_blk[bi] = np.sum(U[idx_b], axis=0)
        meat = (1.0 - f_red) * (U.T @ U) + f_red * (U_blk.T @ (exp_b @ U_blk))

    cov_gls = bread_inv @ meat @ bread_inv
    var_gls_t0 = max(float(cov_gls[0, 0]), var_wls_t0)
    return float(np.clip(math.sqrt(var_gls_t0 / max(var_wls_t0, 1.0e-20)), 1.0, 12.0))


def compute_red_noise_beta(
    times: np.ndarray,
    residuals: np.ndarray,
    *,
    max_bin_points: int = 48,
    timescale_days: float | None = None,
) -> float:
    """Compute Pont et al. (2006) / Winn et al. (2008) correlated red-noise beta factor.

    Uses robust outlier-clipped residuals, ingress/pulse-timescale sliding bins up to
    `max_bin_points`, and exact finite-window AR(1) correlation theory so pure white noise
    yields beta ~ 1.0 while correlated AR(1) red noise achieves calibrated ~68% coverage.
    """
    t = np.asarray(times, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(r)
    t = t[valid]
    r = r[valid]
    n = r.size
    if n < 12:
        return 1.0

    order = np.argsort(t)
    t = t[order]
    r = r[order]

    # Clip gross >4 sigma outliers before measuring correlated noise
    med = float(np.median(r))
    sig1 = _robust_sigma(r - med, floor=1.0e-9)
    inliers = np.abs(r - med) <= 4.0 * sig1
    if int(np.sum(inliers)) >= 10:
        t = t[inliers]
        r = r[inliers]
        n = r.size
    r = r - float(np.mean(r))
    sig1 = float(np.std(r, ddof=1))
    if sig1 <= 1.0e-12:
        return 1.0

    # Lag-1 autocorrelation restricted to adjacent cadence pairs (ignoring huge inter-night gaps)
    dt = np.diff(t)
    dt_pos = dt[dt > 0]
    if dt_pos.size == 0:
        return 1.0
    dt_med = float(np.median(dt_pos))
    adj = dt <= max(3.5 * dt_med, 1.0e-6)
    rho1 = 0.0
    if int(np.sum(adj)) >= 8:
        a = r[:-1][adj]
        b = r[1:][adj]
        denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        if denom > 1.0e-15:
            rho1 = float(np.sum(a * b) / denom)

    # Choose ingress/pulse-aware bin scale ceiling
    if timescale_days is not None and math.isfinite(timescale_days) and timescale_days > 0 and dt_med > 0:
        n_ing = int(np.clip(round(float(timescale_days) / dt_med), 4, max_bin_points))
    else:
        n_ing = min(max_bin_points, max(8, n // 4))
    max_b = min(max(n_ing, 16), max_bin_points, n // 3)

    betas: list[tuple[int, float]] = []
    if max_b >= 2:
        csum = np.concatenate([[0.0], np.cumsum(r)])
        for nb in range(2, max_b + 1):
            m_eff = n / float(nb)
            if m_eff <= 2.2:
                break
            means = (csum[nb:] - csum[:-nb]) / float(nb)
            span_ok = (t[nb - 1 :] - t[: n - nb + 1]) <= max(nb * 4.0 * dt_med, 1.0e-5)
            if int(np.sum(span_ok)) >= 5:
                means = means[span_ok]
            if means.size < 4:
                continue
            sig_n = float(np.std(means, ddof=1))
            sig_white = (sig1 / math.sqrt(float(nb))) * math.sqrt(m_eff / max(m_eff - 1.0, 1.0))
            if sig_white > 1.0e-15:
                betas.append((nb, sig_n / sig_white))

    if not betas:
        return 1.0

    n_adj = max(int(np.sum(adj)), 1)
    rho_se = 1.0 / math.sqrt(float(n_adj))
    beta_vals = np.asarray([b for _, b in betas], dtype=np.float64)
    nb_vals = np.asarray([nb for nb, _ in betas], dtype=np.float64)

    if rho1 > 1.2 * rho_se:
        # Genuine positive serial correlation: evaluate plateau bins (not diluted by n=2,3)
        # AND exact finite-window AR(1) variance inflation factor at ingress timescale L_eff!
        lo_plat = max(3, int(round(0.30 * min(n_ing, max_b))))
        plat_mask = nb_vals >= lo_plat
        plat_vals = beta_vals[plat_mask] if np.any(plat_mask) else beta_vals
        beta_plateau = float(np.percentile(plat_vals, 80))

        rho_c = min(max(rho1, 0.0), 0.97)
        l_eff = float(np.clip(n_ing, 6, min(max_bin_points, max(6, n // 2))))
        if rho_c > 1.0e-4:
            one_m = max(1.0 - rho_c, 0.02)
            var_fac = ((1.0 + rho_c) / one_m) - (2.0 * rho_c * (1.0 - rho_c ** l_eff)) / (l_eff * one_m * one_m)
            beta_ar_fin = math.sqrt(max(var_fac, 1.0))
        else:
            beta_ar_fin = 1.0

        # Blend plateau empirical beta with exact finite-window AR(1) factor
        beta = max(1.0, max(beta_plateau, 0.92 * beta_ar_fin))
    else:
        # White-noise regime: keep median to avoid positive max-over-bins bias
        beta = max(1.0, float(np.median(beta_vals)))

    return float(min(max(beta, 1.0), 12.0))


def _estimate_morphology_metrics(
    t: np.ndarray,
    z: np.ndarray,
    t0: float,
    period: float | None = None,
) -> tuple[float, float, float, float]:
    """Compute (depth, asymmetry_index, completeness_frac, fwhm_est) on peak-up signal z."""
    if t.size < 4:
        return 0.0, 0.0, 0.0, 0.01

    # Light smoothing for high-cadence low-per-point-SNR curves (e.g. TESS 20-sec transits)
    # prevents random out-of-transit +3 sigma spikes from blowing up FWHM to the full window span!
    if t.size >= 40:
        k_sm = int(np.clip(t.size // 45, 3, 15))
        if k_sm % 2 == 0:
            k_sm += 1
        z_m = np.convolve(np.pad(z, k_sm // 2, mode="edge"), np.ones(k_sm, dtype=np.float64) / float(k_sm), mode="valid")
    else:
        z_m = z

    p10 = float(np.percentile(z_m, 10))
    p95 = float(np.percentile(z_m, 95))
    depth = max(p95 - p10, float(np.max(z_m) - np.min(z_m)) * 0.5, 1.0e-6)
    half_lvl = p10 + 0.5 * depth

    left_mask = t < t0
    right_mask = t > t0
    n_left = int(np.sum(left_mask))
    n_right = int(np.sum(right_mask))

    # Walk continuously outward from t0 to locate true feature half-maximum crossings
    c_idx = int(np.argmin(np.abs(t - t0)))
    dt_left = 0.0
    dt_right = 0.0

    # Walk left from c_idx allowing up to 2 consecutive sub-threshold noise points
    li = c_idx
    last_above_l = c_idx if z_m[c_idx] >= half_lvl else -1
    miss = 0
    while li > 0:
        li -= 1
        if z_m[li] >= half_lvl:
            last_above_l = li
            miss = 0
        else:
            miss += 1
            if last_above_l >= 0 and miss >= 3:
                break
    if last_above_l >= 0 and t[last_above_l] < t0:
        dt_left = float(t0 - t[last_above_l])
    elif n_left > 0:
        below_left = t[left_mask & (z_m < half_lvl)]
        if below_left.size > 0:
            dt_left = float(t0 - np.max(below_left))

    # Walk right from c_idx
    ri = c_idx
    last_above_r = c_idx if z_m[c_idx] >= half_lvl else -1
    miss = 0
    while ri < t.size - 1:
        ri += 1
        if z_m[ri] >= half_lvl:
            last_above_r = ri
            miss = 0
        else:
            miss += 1
            if last_above_r >= 0 and miss >= 3:
                break
    if last_above_r >= 0 and t[last_above_r] > t0:
        dt_right = float(t[last_above_r] - t0)
    elif n_right > 0:
        below_right = t[right_mask & (z_m < half_lvl)]
        if below_right.size > 0:
            dt_right = float(np.min(below_right) - t0)

    if dt_left > 0 and dt_right > 0:
        asym = (dt_right - dt_left) / (dt_right + dt_left)
        fwhm = dt_left + dt_right
    else:
        asym = 0.0
        span = float(t[-1] - t[0])
        fwhm = max(0.25 * span, 1.0e-4)

    # Branch completeness: requires data spanning both sides beyond half-width
    left_span = max(0.0, float(t0 - t[0]))
    right_span = max(0.0, float(t[-1] - t0))
    ref_half = max(0.5 * fwhm, 0.03 * period if (period and period > 0) else 0.0)
    if ref_half <= 0:
        ref_half = max(0.25 * float(t[-1] - t[0]), 1.0e-4)
    left_cov = min(1.0, left_span / (1.35 * ref_half)) if n_left >= 2 else 0.25 * min(1.0, n_left / 2.0)
    right_cov = min(1.0, right_span / (1.35 * ref_half)) if n_right >= 2 else 0.25 * min(1.0, n_right / 2.0)
    completeness = float(0.5 * (left_cov + right_cov))
    return float(depth), float(np.clip(asym, -1.0, 1.0)), float(np.clip(completeness, 0.0, 1.0)), float(fwhm)


def _typical_cadence(t: np.ndarray) -> float:
    if t.size < 2:
        return 5.0 / 1440.0
    dt = np.diff(np.sort(t))
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return 5.0 / 1440.0
    return float(np.median(dt))


def _common_quality_flags(
    t: np.ndarray,
    t0: float,
    snr: float,
    completeness: float,
    beta: float,
    extra: Sequence[str] = (),
    half_width: float | None = None,
) -> tuple[str, ...]:
    flags = list(extra)
    if completeness < 0.65:
        flags.append("partial_coverage")
    if t.size >= 2:
        span = float(t[-1] - t[0])
        n_left = int(np.sum(t < t0))
        n_right = int(np.sum(t > t0))
        edge_dist = min(float(t0 - t[0]), float(t[-1] - t0))
        # A complete feature well inside the window (> 1.5 * half_width from both edges with
        # balanced left/right sampling) must NEVER be falsely flagged boundary_clipped!
        well_inside = (
            (half_width is not None and math.isfinite(half_width) and half_width > 0.0 and edge_dist >= 1.5 * float(half_width))
            and (min(n_left, n_right) >= 5)
            and (completeness >= 0.70)
        )
        if not well_inside:
            if span > 0 and (t0 < t[0] + 0.08 * span or t0 > t[-1] - 0.08 * span):
                flags.append("boundary_clipped")
    if snr < 5.0:
        flags.append("low_snr")
    if beta > 1.35:
        flags.append("red_noise_elevated")
    # Preserve deterministic order without duplicates
    seen: set[str] = set()
    ordered: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            ordered.append(f)
    return tuple(ordered)


def _huber_weights(residuals: np.ndarray, scale: float, k: float = 1.345) -> np.ndarray:
    u = np.abs(residuals) / max(scale, 1.0e-12)
    return np.where(u <= k, 1.0, k / np.maximum(u, 1.0e-12))


def _tukey_weights(residuals: np.ndarray, scale: float, c: float = 4.685) -> np.ndarray:
    u = np.abs(residuals) / max(scale, 1.0e-12)
    w = np.zeros_like(u)
    inside = u < c
    t = 1.0 - (u[inside] / c) ** 2
    w[inside] = t * t
    return w


# ---------------------------------------------------------------------------
# Method (a): Legacy CAst 5-point unweighted quadratic fit
# ---------------------------------------------------------------------------


def estimate_legacy_quadratic(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
) -> TimingEstimate:
    """Faithful baseline reproducing CAst v1's 5-point unweighted quadratic extremum fit."""
    t_all, y_all, e_all, _ = _sanitize_inputs(times, mags, mag_errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 3:
        raise ValueError("Need at least 3 valid points for legacy_quadratic.")

    sign = _extremum_sign(kind, is_magnitude)
    z = sign * y
    idx = int(np.argmax(z))
    lo = max(0, idx - 2)
    hi = min(t.size, idx + 3)
    xs = t[lo:hi]
    ys = y[lo:hi]
    t_raw = float(t[idx])
    t_est = t_raw
    fallback = False

    if xs.size >= 3:
        x0 = float(xs[xs.size // 2])
        rel = xs - x0
        try:
            a, b, c = np.polyfit(rel, ys, 2)
            # In y coordinates, want minimum y if sign == -1, maximum y if sign == +1
            want_y_min = sign < 0.0
            valid_curv = (a > 1.0e-12) if want_y_min else (a < -1.0e-12)
            if valid_curv:
                vertex = -float(b) / (2.0 * float(a))
                cand = x0 + vertex
                if float(xs[0]) <= cand <= float(xs[-1]):
                    t_est = cand
                else:
                    fallback = True
            else:
                fallback = True
        except (TypeError, ValueError, np.linalg.LinAlgError):
            fallback = True
    else:
        fallback = True

    cadence = _typical_cadence(t)
    legacy_err = max(cadence / 2.0, 1.0 / 1440.0)
    depth, asym, comp, _ = _estimate_morphology_metrics(t, z - float(np.median(z)), t_est, period=period)
    noise = max(float(np.median(e)), 1.0e-5)
    snr = float(depth / noise * math.sqrt(max(xs.size, 1)))
    extra = ["fit_fallback"] if fallback else []
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(legacy_err),
        t_err_raw=float(legacy_err),
        red_noise_beta=1.0,
        method="legacy_quadratic",
        kind=kind,
        depth_or_amp=depth,
        snr=snr,
        n_points=int(t.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t, t_est, snr, comp, 1.0, extra=extra),
        diagnostics={"center_index": idx, "slice_points": int(xs.size), "fallback": fallback},
    )


# ---------------------------------------------------------------------------
# Method (b): Kwee & van Woerden (1956) reflection method
# ---------------------------------------------------------------------------


def _kvw_core(
    t: np.ndarray,
    z: np.ndarray,
    *,
    interp_kind: str = "linear",
    n_grid: int | None = None,
) -> tuple[float, float, float, int]:
    """Core KvW reflection fit returning (t_min, sigma_kvw, s_min, n_pairs_eff)."""
    t_min_data = float(t[0])
    t_max_data = float(t[-1])
    span = t_max_data - t_min_data
    if span <= 0 or t.size < 5:
        return float(t[int(np.argmax(z))]), max(span * 0.25, 1.0e-4), 0.0, 2

    # Deduplicate any identical timestamps
    t_uniq, idx_u = np.unique(t, return_index=True)
    z_uniq = z[idx_u]
    if t_uniq.size < 5:
        return float(t_uniq[int(np.argmax(z_uniq))]), max(span * 0.25, 1.0e-4), 0.0, 2

    kind_eff = "cubic" if (interp_kind == "cubic" and t_uniq.size >= 6) else "linear"
    interp_fn = interp1d(t_uniq, z_uniq, kind=kind_eff, bounds_error=False, fill_value=np.nan)

    # Initial estimate near smoothed peak
    k_smooth = min(5, max(3, t_uniq.size // 6))
    if k_smooth % 2 == 0:
        k_smooth += 1
    if t_uniq.size >= k_smooth:
        kernel = np.ones(k_smooth) / k_smooth
        z_s = np.convolve(np.pad(z_uniq, k_smooth // 2, mode="edge"), kernel, mode="valid")
        t_peak = float(t_uniq[int(np.argmax(z_s))])
    else:
        t_peak = float(t_uniq[int(np.argmax(z_uniq))])

    # Symmetric overlap half-width around t_peak
    half_avail = min(t_peak - t_min_data, t_max_data - t_peak)
    if half_avail <= 0.05 * span:
        t_peak = 0.5 * (t_min_data + t_max_data)
        half_avail = 0.45 * span

    n_pairs = int(n_grid) if n_grid is not None else int(np.clip(t_uniq.size // 2, 6, 80))
    # Search window around t_peak keeping symmetric reflection inside data bounds
    search_half = min(0.28 * half_avail, 0.20 * span)
    eval_half = max(half_avail - search_half, 0.25 * half_avail)
    dt_step = eval_half / float(n_pairs)
    offsets = np.arange(1, n_pairs + 1, dtype=np.float64) * dt_step

    def s_func(t_trial: float) -> float:
        zl = interp_fn(t_trial - offsets)
        zr = interp_fn(t_trial + offsets)
        ok = np.isfinite(zl) & np.isfinite(zr)
        if int(np.sum(ok)) < 3:
            return float("inf")
        diff = zl[ok] - zr[ok]
        return float(np.mean(diff * diff) * n_pairs)

    grid = np.linspace(t_peak - search_half, t_peak + search_half, 41)
    s_vals = np.asarray([s_func(float(g)) for g in grid], dtype=np.float64)
    if not np.any(np.isfinite(s_vals)):
        return t_peak, max(dt_step, 1.0e-4), 0.0, 2

    best_i = int(np.nanargmin(s_vals))
    t0 = float(grid[best_i])

    # Local 5-point parabola fit to S(T) around t0 (step = 0.5 * dt_step, clamped to search bounds)
    h = min(max(0.5 * dt_step, search_half / 10.0), max(0.35 * search_half, 1.0e-6))
    t_loc = t0 + np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * (0.5 * h)
    s_loc = np.asarray([s_func(float(x)) for x in t_loc], dtype=np.float64)
    ok = np.isfinite(s_loc)
    if int(np.sum(ok)) < 3:
        return t0, max(dt_step, 1.0e-4), float(s_vals[best_i]), max(2, t_uniq.size // 2)

    rel = t_loc[ok] - t0
    sv = s_loc[ok]
    a, b, c = np.polyfit(rel, sv, 2)
    # Effective independent pair count Z <= actual observed points / 2 (prevents oversampling bias)
    in_sym = (t_uniq >= t0 - eval_half) & (t_uniq <= t0 + eval_half)
    z_eff = max(2.0, min(float(n_pairs), 0.5 * float(np.sum(in_sym))))
    if a <= 1.0e-15:
        return t0, max(dt_step, 1.0e-4), float(np.min(sv)), int(z_eff)

    dt_opt = -float(b) / (2.0 * float(a))
    if abs(dt_opt) > 2.5 * h:
        dt_opt = float(np.clip(dt_opt, -h, h))
    t_opt = t0 + dt_opt
    s_min = max(float(c - b * b / (4.0 * a)), float(np.min(sv)) * 0.25, 1.0e-15)
    var_t = s_min / (float(a) * max(z_eff - 1.0, 1.0))
    sigma_kvw = max(math.sqrt(max(var_t, 0.0)), MIN_TIME_ERR_DAYS)
    return float(t_opt), float(sigma_kvw), float(s_min), int(z_eff)


def estimate_kwee_van_woerden(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    interp_kind: str = "linear",
    calibrate_bootstrap: bool = False,
    n_bootstrap: int = 40,
    rng_seed: int = 42,
) -> TimingEstimate:
    """Kwee & van Woerden (1956) folding/reflection method with optional wild/block bootstrap."""
    t_all, y_all, e_all, _ = _sanitize_inputs(times, mags, mag_errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 5:
        raise ValueError("Need at least 5 valid points for kwee_van_woerden.")

    sign = _extremum_sign(kind, is_magnitude)
    z = sign * (y - float(np.median(y)))

    t_est, sigma_raw, s_min, z_eff = _kvw_core(t, z, interp_kind=interp_kind)

    # Approximate residuals from folded symmetry for red-noise estimation
    t_uniq, idx_u = np.unique(t, return_index=True)
    z_uniq = z[idx_u]
    beta = 1.0
    if t_uniq.size >= 12:
        fn = interp1d(t_uniq, z_uniq, kind="linear", bounds_error=False, fill_value=np.nan)
        z_ref = fn(2.0 * t_est - t_uniq)
        ok = np.isfinite(z_ref)
        if int(np.sum(ok)) >= 10:
            sym_resid = 0.5 * (z_uniq[ok] - z_ref[ok])
            beta = compute_red_noise_beta(t_uniq[ok], sym_resid)

    sigma_cal = sigma_raw
    boot_std: float | None = None
    if calibrate_bootstrap and t.size >= 8 and n_bootstrap >= 10:
        rng = np.random.default_rng(rng_seed)
        # Moving-block bootstrap of size b ~ max(1, round(beta^2)) to capture serial correlation
        block_len = int(np.clip(round(beta * beta), 1, max(1, t.size // 4)))
        n = t.size
        boot_ts: list[float] = []
        # Compute smooth reference curve for wild/block residual bootstrap
        fn_ref = interp1d(t_uniq, z_uniq, kind="linear", bounds_error=False, fill_value="extrapolate")
        z_sym = 0.5 * (z + fn_ref(2.0 * t_est - t))
        resid_base = z - z_sym
        for _ in range(n_bootstrap):
            if block_len <= 1:
                signs = rng.choice([-1.0, 1.0], size=n)
                z_b = z_sym + signs * resid_base
            else:
                # Circular block resampling of residuals
                n_blocks = int(math.ceil(n / float(block_len)))
                starts = rng.integers(0, n, size=n_blocks)
                idx_res = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
                z_b = z_sym + resid_base[idx_res]
            tb, _, _, _ = _kvw_core(t, z_b, interp_kind=interp_kind)
            if math.isfinite(tb):
                boot_ts.append(tb)
        if len(boot_ts) >= 8:
            boot_std = max(_robust_sigma(np.asarray(boot_ts, dtype=np.float64)), MIN_TIME_ERR_DAYS)
            sigma_cal = max(sigma_raw * beta, boot_std)

    depth, asym, comp, _ = _estimate_morphology_metrics(t, z, t_est, period=period)
    noise = max(float(np.median(e)), 1.0e-5)
    snr = float(depth / noise * math.sqrt(max(z_eff * 2, 1)))
    extra = ["asymmetric_branches"] if abs(asym) > 0.25 else []
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(sigma_cal),
        t_err_raw=float(sigma_raw),
        red_noise_beta=float(beta),
        method="kwee_van_woerden",
        kind=kind,
        depth_or_amp=depth,
        snr=snr,
        n_points=int(t.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t, t_est, snr, comp, beta, extra=extra),
        diagnostics={
            "interp_kind": interp_kind,
            "s_min": s_min,
            "z_pairs_eff": z_eff,
            "bootstrap_std": boot_std,
        },
    )


def estimate_kwee_van_woerden_deeg2021(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    n_bootstrap: int = 24,
    rng_seed: int = 42,
) -> TimingEstimate:
    """Deeg (2021, Galaxies 9, 1) multi-fold Kwee & van Woerden estimator.

    Improves classical KvW via pre-clipping gross outliers, evaluating nested symmetric
    branch intervals (55%-100% of usable span across linear & cubic interpolation),
    aggregating via robust median, and calibrating errors with inter-fold dispersion,
    red-noise beta, and moving-block residual bootstrap.
    """
    t_all, y_all, e_all, _ = _sanitize_inputs(times, mags, mag_errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 5:
        raise ValueError("Need at least 5 valid points for kwee_van_woerden_deeg2021.")

    inliers = _clip_local_outliers(t, y, e, sigma_clip=3.8)
    n_clipped = int(t.size - np.sum(inliers))
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]
    sign = _extremum_sign(kind, is_magnitude)
    z_c = sign * (y_c - float(np.median(y_c)))

    # Anchor rough center on smoothed peak
    t_base, sig_base, s_min, z_eff = _kvw_core(t_c, z_c, interp_kind="linear")
    half_avail = min(t_base - float(t_c[0]), float(t_c[-1]) - t_base)

    fold_ts: list[float] = [t_base]
    fold_sigs: list[float] = [sig_base]
    if half_avail > 0 and t_c.size >= 8:
        for frac in (0.55, 0.68, 0.80, 0.92, 1.00):
            hw = max(frac * half_avail, 3.0 * _typical_cadence(t_c))
            m = np.abs(t_c - t_base) <= hw
            if int(np.sum(m)) >= 6:
                for ik in ("linear", "cubic"):
                    if ik == "cubic" and int(np.sum(m)) < 10:
                        continue
                    tf, sf, _, _ = _kvw_core(t_c[m], z_c[m], interp_kind=ik)
                    if math.isfinite(tf) and abs(tf - t_base) <= max(0.35 * half_avail, 1.0e-3):
                        fold_ts.append(tf)
                        fold_sigs.append(sf)

    f_arr = np.asarray(fold_ts, dtype=np.float64)
    s_arr = np.asarray(fold_sigs, dtype=np.float64)
    t_est = float(np.median(f_arr))
    fold_disp = _robust_sigma(f_arr - t_est, floor=0.0) if f_arr.size >= 3 else 0.0
    sigma_raw = max(float(np.median(s_arr)), MIN_TIME_ERR_DAYS)

    # Folded symmetry residuals for red-noise beta and block bootstrap
    t_uniq, idx_u = np.unique(t_c, return_index=True)
    z_uniq = z_c[idx_u]
    beta = 1.0
    boot_std = 0.0
    if t_uniq.size >= 10:
        fn = interp1d(t_uniq, z_uniq, kind="linear", bounds_error=False, fill_value=np.nan)
        z_ref = fn(2.0 * t_est - t_uniq)
        ok = np.isfinite(z_ref)
        if int(np.sum(ok)) >= 10:
            sym_resid = 0.5 * (z_uniq[ok] - z_ref[ok])
            beta = compute_red_noise_beta(t_uniq[ok], sym_resid, timescale_days=0.5 * half_avail)
        if n_bootstrap >= 8:
            rng = np.random.default_rng(rng_seed)
            fn_ex = interp1d(t_uniq, z_uniq, kind="linear", bounds_error=False, fill_value="extrapolate")
            z_sym = 0.5 * (z_c + fn_ex(2.0 * t_est - t_c))
            resid_b = z_c - z_sym
            n = t_c.size
            blk = int(np.clip(round(beta * beta), 1, max(1, n // 4)))
            bts: list[float] = []
            for _ in range(n_bootstrap):
                if blk <= 1:
                    zb = z_sym + rng.choice([-1.0, 1.0], size=n) * resid_b
                else:
                    nb_cnt = int(math.ceil(n / float(blk)))
                    starts = rng.integers(0, n, size=nb_cnt)
                    idx_r = np.concatenate([(s + np.arange(blk)) % n for s in starts])[:n]
                    zb = z_sym + resid_b[idx_r]
                tb, _, _, _ = _kvw_core(t_c, zb, interp_kind="linear")
                if math.isfinite(tb):
                    bts.append(tb)
            if len(bts) >= 8:
                boot_std = _robust_sigma(np.asarray(bts, dtype=np.float64), floor=0.0)

    # Calibrated Deeg+2021 uncertainty combines formal KvW*beta, inter-fold scatter, and block bootstrap
    sigma_cal = max(math.hypot(sigma_raw * beta, fold_disp), boot_std, MIN_TIME_ERR_DAYS)
    depth, asym, comp, _ = _estimate_morphology_metrics(t_c, z_c, t_est, period=period)
    noise = max(float(np.median(e_c)), 1.0e-5)
    snr = float(depth / noise * math.sqrt(max(z_eff * 2, 1)))
    extra: list[str] = []
    if n_clipped > 0:
        extra.append("outliers_clipped")
    if abs(asym) > 0.25:
        extra.append("asymmetric_branches")
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(sigma_cal),
        t_err_raw=float(sigma_raw),
        red_noise_beta=float(beta),
        method="kwee_van_woerden_deeg2021",
        kind=kind,
        depth_or_amp=depth,
        snr=snr,
        n_points=int(t_c.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t_c, t_est, snr, comp, beta, extra=extra),
        diagnostics={
            "n_folds": int(f_arr.size),
            "fold_dispersion_days": float(fold_disp),
            "bootstrap_std_days": float(boot_std),
            "n_outliers_clipped": n_clipped,
        },
    )


# ---------------------------------------------------------------------------
# Method (c): Adaptive IRLS Huber/Tukey local quadratic/quartic polynomial
# ---------------------------------------------------------------------------


def _fit_irls_poly(
    dt: np.ndarray,
    z: np.ndarray,
    e: np.ndarray,
    deg: int,
    n_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit weighted polynomial via Huber -> Tukey IRLS. Returns (coeffs, cov, resid, chi2_red)."""
    # Design matrix [1, dt, dt^2, ...]
    X = np.vander(dt, N=deg + 1, increasing=True)
    w_base = 1.0 / np.maximum(e * e, 1.0e-12)
    w_rob = np.ones_like(z)
    coeffs = np.zeros(deg + 1, dtype=np.float64)

    for it in range(n_iter):
        w = w_base * w_rob
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        zw = z * sw
        try:
            coeffs, *_ = np.linalg.lstsq(Xw, zw, rcond=None)
        except np.linalg.LinAlgError:
            break
        resid = z - X @ coeffs
        scale = _robust_sigma(resid / np.maximum(e, 1.0e-6), floor=0.5) * np.maximum(e, 1.0e-6)
        if it < n_iter - 2:
            w_rob = _huber_weights(resid, float(np.median(scale)))
        else:
            w_rob = _tukey_weights(resid, float(np.median(scale)))
            if float(np.sum(w_rob > 0.1)) < deg + 2:
                w_rob = _huber_weights(resid, float(np.median(scale)))

    resid = z - X @ coeffs
    w_eff = w_base * np.maximum(w_rob, 1.0e-6)
    dof = max(int(np.sum(w_rob > 0.2)) - (deg + 1), 1)
    # Robust reduced chi2 using MAD of standardized residuals
    std_resid = resid / np.maximum(e, 1.0e-6)
    rob_chi2_red = max(_robust_sigma(std_resid, floor=0.1) ** 2, float(np.sum(w_eff * resid * resid) / dof) * 0.5)
    s2 = max(1.0, rob_chi2_red)
    xtx = X.T @ (X * w_eff[:, None])
    try:
        cov = np.linalg.inv(xtx + 1.0e-14 * np.eye(deg + 1)) * s2
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(xtx) * s2
    return coeffs, cov, resid, float(rob_chi2_red)


def _poly_vertex_and_err(
    coeffs: np.ndarray,
    cov: np.ndarray,
    dt_bounds: tuple[float, float],
) -> tuple[float, float] | None:
    """Find peak vertex (z'' < 0) and delta-method error for deg 2 or deg 4 polynomial."""
    deg = coeffs.size - 1
    if deg == 2:
        c1, c2 = float(coeffs[1]), float(coeffs[2])
        if c2 >= -1.0e-12:
            return None
        v = -c1 / (2.0 * c2)
        if not (dt_bounds[0] <= v <= dt_bounds[1]):
            return None
        # Gradient of v = -c1 / (2 c2) w.r.t. [c0, c1, c2]
        grad = np.array([0.0, -1.0 / (2.0 * c2), c1 / (2.0 * c2 * c2)], dtype=np.float64)
        var = float(grad @ cov @ grad)
        return float(v), max(math.sqrt(max(var, 0.0)), MIN_TIME_ERR_DAYS)

    if deg == 4:
        # Derivative p'(x) = c1 + 2 c2 x + 3 c3 x^2 + 4 c4 x^3 = 0
        c1, c2, c3, c4 = float(coeffs[1]), float(coeffs[2]), float(coeffs[3]), float(coeffs[4])
        roots = np.roots([4.0 * c4, 3.0 * c3, 2.0 * c2, c1])
        real_roots = [float(r.real) for r in roots if abs(r.imag) < 1.0e-7]
        cands: list[tuple[float, float]] = []
        for r in real_roots:
            if dt_bounds[0] <= r <= dt_bounds[1]:
                d2 = 2.0 * c2 + 6.0 * c3 * r + 12.0 * c4 * r * r
                if d2 < -1.0e-10:
                    val = float(coeffs[0] + c1 * r + c2 * r**2 + c3 * r**3 + c4 * r**4)
                    cands.append((val, r))
        if not cands:
            return None
        cands.sort(key=lambda item: item[0], reverse=True)
        v = cands[0][1]
        d2 = 2.0 * c2 + 6.0 * c3 * v + 12.0 * c4 * v * v
        # Implicit differentiation of F(v, c) = c1 + 2 c2 v + 3 c3 v^2 + 4 c4 v^3 = 0
        # dv/dc_k = -(k * v^(k-1)) / d2
        grad = np.array([0.0, -1.0 / d2, -2.0 * v / d2, -3.0 * v * v / d2, -4.0 * v**3 / d2], dtype=np.float64)
        var = float(grad @ cov @ grad)
        return float(v), max(math.sqrt(max(var, 0.0)), MIN_TIME_ERR_DAYS)

    return None


def estimate_adaptive_poly(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    allow_quartic: bool = True,
) -> TimingEstimate:
    """IRLS Huber/Tukey-weighted adaptive quadratic/quartic polynomial timing estimator."""
    t_all, y_all, e_all, _ = _sanitize_inputs(times, mags, mag_errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 4:
        raise ValueError("Need at least 4 valid points for adaptive_poly.")

    sign = _extremum_sign(kind, is_magnitude)
    inliers = _clip_local_outliers(t, y, e, sigma_clip=4.0)
    n_clipped = int(t.size - np.sum(inliers))
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]
    z_c = sign * (y_c - float(np.median(y_c)))

    # Robust peak center & adaptive window based on FWHM
    if t_init is not None and t_c[0] <= t_init <= t_c[-1]:
        t_center = float(t_init)
    else:
        t_center = float(t_c[int(np.argmax(z_c))])
    depth_init, _, _, fwhm = _estimate_morphology_metrics(t_c, z_c, t_center, period=period)
    span = float(t_c[-1] - t_c[0])
    # Fit core window ~ 0.85 * FWHM (so quadratic isn't distorted by flat out-of-eclipse wings)
    adapt_hw = float(np.clip(0.85 * fwhm, max(3.0 * _typical_cadence(t_c), 0.12 * span), 0.55 * span))
    core = np.abs(t_c - t_center) <= adapt_hw
    if int(np.sum(core)) < 5:
        core = np.ones(t_c.size, dtype=bool)
    t_w, z_w, e_w = t_c[core], z_c[core], e_c[core]

    t_ref = float(np.median(t_w))
    scale_t = max(float(np.max(np.abs(t_w - t_ref))), 1.0e-5)
    dt_norm = (t_w - t_ref) / scale_t
    dt_bounds = (float(np.min(dt_norm)), float(np.max(dt_norm)))

    c2, cov2, res2, chi2_2 = _fit_irls_poly(dt_norm, z_w, e_w, deg=2)
    sol2 = _poly_vertex_and_err(c2, cov2, dt_bounds)

    chosen_deg = 2
    chosen_sol = sol2
    chosen_res = res2
    chosen_chi2 = chi2_2

    # Try quartic on wider window (handles U-shaped / flat-bottom eclipses)
    if allow_quartic and t_c.size >= 12:
        wide_hw = float(np.clip(1.35 * fwhm, adapt_hw, 0.75 * span))
        wide = np.abs(t_c - t_center) <= wide_hw
        if int(np.sum(wide)) >= 11:
            t_q, z_q, e_q = t_c[wide], z_c[wide], e_c[wide]
            t_ref_q = float(np.median(t_q))
            scale_q = max(float(np.max(np.abs(t_q - t_ref_q))), 1.0e-5)
            dt_q = (t_q - t_ref_q) / scale_q
            c4, cov4, res4, chi2_4 = _fit_irls_poly(dt_q, z_q, e_q, deg=4)
            sol4 = _poly_vertex_and_err(c4, cov4, (float(np.min(dt_q)), float(np.max(dt_q))))
            # Compare on same wide window using quadratic fit for fair AICc comparison
            c2_w, cov2_w, res2_w, _ = _fit_irls_poly(dt_q, z_q, e_q, deg=2)
            sol2_w = _poly_vertex_and_err(c2_w, cov2_w, (float(np.min(dt_q)), float(np.max(dt_q))))
            n_q = t_q.size
            sig_q = max(_robust_sigma(res4), 1.0e-7)
            rss4 = float(np.sum(np.minimum((res4 / sig_q) ** 2, 16.0)))
            rss2 = float(np.sum(np.minimum((res2_w / sig_q) ** 2, 16.0)))
            aicc4 = rss4 + 2.0 * 5 + (2.0 * 5 * 6) / max(n_q - 6, 1)
            aicc2 = rss2 + 2.0 * 3 + (2.0 * 3 * 4) / max(n_q - 4, 1)
            if sol4 is not None and (sol2 is None or aicc4 + 4.0 < aicc2):
                chosen_deg = 4
                t_ref = t_ref_q
                scale_t = scale_q
                t_w = t_q
                chosen_sol = sol4
                chosen_res = res4
                chosen_chi2 = chi2_4
            elif sol2 is None and sol2_w is not None:
                t_ref = t_ref_q
                scale_t = scale_q
                t_w = t_q
                chosen_sol = sol2_w
                chosen_res = res2_w

    fallback = False
    if chosen_sol is None:
        fallback = True
        t_est = t_center
        t_err_raw = max(_typical_cadence(t_c) * 0.5, 1.0e-4)
        beta = 1.0
    else:
        v_norm, verr_norm = chosen_sol
        t_est = t_ref + v_norm * scale_t
        t_err_raw = max(verr_norm * scale_t, MIN_TIME_ERR_DAYS)
        beta = compute_red_noise_beta(t_w, chosen_res)

    t_err = max(t_err_raw * beta, MIN_TIME_ERR_DAYS)
    depth, asym, comp, _ = _estimate_morphology_metrics(t_c, z_c, t_est, period=period)
    noise = max(_robust_sigma(chosen_res), float(np.median(e_c)), 1.0e-5)
    snr = float(depth / noise * math.sqrt(max(t_w.size, 1)))
    extra: list[str] = []
    if n_clipped > 0:
        extra.append("outliers_clipped")
    if fallback:
        extra.append("fit_fallback")
    if chosen_deg == 4:
        extra.append("flat_bottom_detected")
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(t_err),
        t_err_raw=float(t_err_raw),
        red_noise_beta=float(beta),
        method="adaptive_poly",
        kind=kind,
        depth_or_amp=depth,
        snr=snr,
        n_points=int(t_w.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t_c, t_est, snr, comp, beta, extra=extra),
        diagnostics={
            "degree": chosen_deg,
            "chi2_red": chosen_chi2,
            "n_outliers_clipped": n_clipped,
            "window_half_width": adapt_hw,
        },
    )


# ---------------------------------------------------------------------------
# Method (d): Mikulasek (2015, A&A 584, A8) phenomenological eclipse profile
# ---------------------------------------------------------------------------


def _mikulasek_profile(dt: np.ndarray, d: float, gamma: float) -> np.ndarray:
    """Mikulasek (2015) kernel psi(u; Gamma) = 1 - (1 - exp(1 - cosh(u)))^Gamma, overflow-safe."""
    u = np.clip(np.abs(dt) / max(float(d), 1.0e-7), 0.0, 30.0)
    arg = 1.0 - np.cosh(u)
    base = np.clip(1.0 - np.exp(arg), 0.0, 1.0)
    return 1.0 - np.power(base, float(gamma))


def _mikulasek_eval(
    dt_rel: np.ndarray,
    params: np.ndarray,
    *,
    include_skew: bool = False,
    harmonic_period: float | None = None,
) -> np.ndarray:
    """Evaluate peak-up Mikulasek (2015) model with polynomial or harmonic O'Connell baseline."""
    t0_rel, m0, amp, log_d, log_gamma, c1, c2 = params[:7]
    d = math.exp(float(log_d))
    gamma = math.exp(float(log_gamma))
    dt = dt_rel - float(t0_rel)
    psi = _mikulasek_profile(dt, d, gamma)
    if harmonic_period is not None and harmonic_period > 0.0:
        # Exact Mikulasek (2015) even/odd harmonic baseline decoupling:
        # odd sin(2pi dt/P) absorbs O'Connell starspot wave; even (cos(4pi dt/P)-1) absorbs ellipsoidal variation!
        ang = (2.0 * np.pi / float(harmonic_period)) * dt
        base_var = float(c1) * np.sin(ang) + float(c2) * (np.cos(2.0 * ang) - 1.0)
    else:
        base_var = float(c1) * dt + float(c2) * dt * dt
    model = float(m0) + float(amp) * psi + base_var
    if include_skew and params.size >= 8:
        skew = float(params[7])
        u = np.clip(dt / max(d, 1.0e-7), -20.0, 20.0)
        # Shoulder-localized odd skew term (vanishes at u=0 and |u|->inf)
        model = model + skew * float(amp) * np.tanh(u) * psi * (1.0 - psi)
    return model


def estimate_mikulasek(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    allow_skew: bool = False,
    noise_prior: tuple[float, float, float] | None = None,
) -> TimingEstimate:
    """Mikulasek (2015, A&A 584, A8) phenomenological profile fitted with soft-L1 NLSQ."""
    t_all, y_all, e_all, _ = _sanitize_inputs(times, mags, mag_errs)
    t, y, e, _ = _slice_window(t_all, y_all, e_all, None, t_init, window_half_width)
    if t.size < 6:
        raise ValueError("Need at least 6 valid points for mikulasek.")

    sign = _extremum_sign(kind, is_magnitude)
    inliers = _clip_local_outliers(t, y, e, sigma_clip=4.0)
    n_clipped = int(t.size - np.sum(inliers))
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]
    z_c = sign * (y_c - float(np.median(y_c)))

    t_ref = float(np.median(t_c))
    dt_c = t_c - t_ref
    span = max(float(dt_c[-1] - dt_c[0]), 1.0e-5)
    cadence = _typical_cadence(t_c)

    # P1: High-cadence low-per-point-SNR pre-binning lock (e.g. TESS 20-sec WASP-4 b transits)
    # Pre-bin to ~120 s to lock (t0, d, Gamma) cleanly before refining on all unbinned points!
    k_rough = int(np.clip(t_c.size // 35, 3, 15))
    if k_rough % 2 == 0:
        k_rough += 1
    if t_c.size >= k_rough:
        z_smooth = np.convolve(np.pad(z_c, k_rough // 2, mode="edge"), np.ones(k_rough) / float(k_rough), mode="valid")
    else:
        z_smooth = z_c
    amp_rough = max(float(np.percentile(z_smooth, 96) - np.percentile(z_smooth, 15)), 1.0e-5)
    snr_per_pt = amp_rough / max(float(np.median(e_c)), 1.0e-6)
    use_prebin = (cadence < 45.0 / 86400.0) and (t_c.size >= 80) and (snr_per_pt < 6.0)

    dt_lock, z_lock, e_lock = dt_c, z_c, e_c
    if use_prebin:
        bin_w = 120.0 / 86400.0
        edges = np.arange(float(dt_c[0]), float(dt_c[-1]) + bin_w, bin_w)
        if edges.size >= 14:
            b_idx = np.digitize(dt_c, edges) - 1
            t_b_l: list[float] = []
            z_b_l: list[float] = []
            e_b_l: list[float] = []
            w_all = 1.0 / np.maximum(e_c * e_c, 1.0e-12)
            for bi in range(edges.size - 1):
                m_b = b_idx == bi
                if np.any(m_b):
                    wb = w_all[m_b]
                    ws = float(np.sum(wb))
                    t_b_l.append(float(np.sum(wb * dt_c[m_b]) / ws))
                    z_b_l.append(float(np.sum(wb * z_c[m_b]) / ws))
                    e_b_l.append(1.0 / math.sqrt(max(ws, 1.0e-12)))
            if len(t_b_l) >= 12:
                dt_lock = np.asarray(t_b_l, dtype=np.float64)
                z_lock = np.asarray(z_b_l, dtype=np.float64)
                e_lock = np.asarray(e_b_l, dtype=np.float64)

    # Initial guesses (computed on binned series when pre-binning is active)
    if t_init is not None and t_c[0] <= t_init <= t_c[-1]:
        t0_guess = float(t_init - t_ref)
    else:
        k_s = min(7, max(3, dt_lock.size // 8))
        if k_s % 2 == 0:
            k_s += 1
        if dt_lock.size >= k_s:
            z_s = np.convolve(np.pad(z_lock, k_s // 2, mode="edge"), np.ones(k_s) / k_s, mode="valid")
            z_lo_g = float(np.percentile(z_s, 15))
            z_hi_g = float(np.max(z_s))
            above_g = dt_lock[z_s >= z_lo_g + 0.55 * max(z_hi_g - z_lo_g, 1.0e-6)]
            if above_g.size >= 3 and (float(above_g[-1] - above_g[0]) <= 0.65 * span):
                t0_guess = 0.5 * float(above_g[0] + above_g[-1])
            else:
                t0_guess = float(dt_lock[int(np.argmax(z_s))])
        else:
            t0_guess = float(dt_lock[int(np.argmax(z_lock))])

    m0_guess = float(np.percentile(z_lock, 15))
    amp_guess = max(float(np.percentile(z_lock, 97) - m0_guess), 1.0e-4)
    _, _, comp_init, fwhm_init = _estimate_morphology_metrics(t_ref + dt_lock, z_lock, t_ref + t0_guess, period=period)
    d_guess = float(np.clip(0.55 * fwhm_init, 0.02 * span, 0.45 * span))

    # Determine if out-of-eclipse wings exist to constrain O'Connell / ellipsoidal baseline
    has_wings = (comp_init >= 0.60) and (t_c.size >= 8)
    is_shallow_narrow_transit = (amp_guess < 0.08) and (
        (period is None) or (fwhm_init < 0.12 * float(period))
    )
    use_harmonic = bool(
        has_wings
        and (not is_shallow_narrow_transit)
        and period is not None
        and period > 0
        and span >= 0.14 * float(period)
    )
    h_period = float(period) if use_harmonic else None
    if use_harmonic:
        c1_bound = 0.85 * amp_guess
        c2_bound = 1.50 * amp_guess
        reg_c1 = 0.0
        reg_c2 = 0.0 if t_c.size >= 14 else 1.5 / max(amp_guess, 1.0e-5)
    elif is_shallow_narrow_transit:
        # Exoplanet transits: allow gentle linear/curved stellar trend without ever swallowing the flat bottom!
        c1_bound = 0.55 * amp_guess / span
        c2_bound = 0.60 * amp_guess / (span * span)
        reg_c1 = 0.6 / max(amp_guess / span, 1.0e-6)
        reg_c2 = 2.0 / max(amp_guess / (span * span), 1.0e-6)
    else:
        c1_bound = (3.0 * amp_guess / span) if has_wings else (0.15 * amp_guess / span)
        c2_bound = (6.0 * amp_guess / (span * span)) if has_wings else (0.25 * amp_guess / (span * span))
        reg_c1 = 0.0 if has_wings else 2.0 / max(amp_guess / span, 1.0e-6)
        reg_c2 = 0.0 if (has_wings and t_c.size >= 14) else 2.0 / max(amp_guess / (span * span), 1.0e-6)

    lo_t = float(dt_c[0])
    hi_t = float(dt_c[-1])
    t0_guess = float(np.clip(t0_guess, lo_t + 0.02 * span, hi_t - 0.02 * span))
    d_min = max(0.008 * span, cadence * 0.35, 1.0e-5)
    d_max = max(0.85 * span, d_min * 4.0)

    lb = [lo_t, m0_guess - 2.0 * amp_guess, 0.05 * amp_guess, math.log(d_min), math.log(0.35), -c1_bound, -c2_bound]
    ub = [hi_t, m0_guess + 2.0 * amp_guess, 4.0 * amp_guess, math.log(d_max), math.log(12.0), c1_bound, c2_bound]
    if allow_skew and has_wings:
        lb.append(-0.6)
        ub.append(0.6)

    inv_e = 1.0 / np.maximum(e_c, 1.0e-6)

    def resid_fn(p: np.ndarray) -> np.ndarray:
        r = (_mikulasek_eval(dt_c, p, include_skew=(allow_skew and has_wings), harmonic_period=h_period) - z_c) * inv_e
        if reg_c1 > 0.0 or reg_c2 > 0.0:
            r = np.concatenate([r, np.array([reg_c1 * p[5], reg_c2 * p[6]], dtype=np.float64)])
        return r

    def _d0_for_gamma(g_val: float) -> float:
        # Exact analytic half-max coordinate u_half(Gamma) of Mikulasek profile:
        # psi(u) = 0.5 => cosh(u) = 1 - ln(1 - 0.5^(1/Gamma))
        c_u = 1.0 - math.log(max(1.0 - math.pow(0.5, 1.0 / max(g_val, 0.2)), 1.0e-9))
        u_half = math.acosh(max(c_u, 1.0001))
        return float(np.clip(0.5 * fwhm_init / max(u_half, 0.2), d_min * 1.1, d_max * 0.9))

    best_res = None
    best_cost = float("inf")
    if use_prebin and dt_lock.size < dt_c.size:
        # Stage 1: Global lock on 120-s binned data (immune to 20-sec low-SNR noise traps!)
        inv_e_lock = 1.0 / np.maximum(e_lock, 1.0e-6)

        def resid_lock(p: np.ndarray) -> np.ndarray:
            r = (_mikulasek_eval(dt_lock, p, include_skew=(allow_skew and has_wings), harmonic_period=h_period) - z_lock) * inv_e_lock
            if reg_c1 > 0.0 or reg_c2 > 0.0:
                r = np.concatenate([r, np.array([reg_c1 * p[5], reg_c2 * p[6]], dtype=np.float64)])
            return r

        lock_res = None
        lock_cost = float("inf")
        for g0 in (0.9, 3.5, 7.0):
            p0_list = [t0_guess, m0_guess, amp_guess, math.log(_d0_for_gamma(g0)), math.log(g0), 0.0, 0.0]
            if allow_skew and has_wings:
                p0_list.append(0.0)
            p0 = np.clip(np.asarray(p0_list, dtype=np.float64), np.asarray(lb) + 1.0e-9, np.asarray(ub) - 1.0e-9)
            try:
                rl = least_squares(resid_lock, p0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=300)
                if rl.cost < lock_cost and np.all(np.isfinite(rl.x)):
                    lock_cost = float(rl.cost)
                    lock_res = rl
            except Exception:
                continue

        # Stage 2: Polish on full unbinned 20-sec data tightly anchored around the binned lock
        if lock_res is not None:
            p_bin = lock_res.x.copy()
            d_bin = math.exp(float(p_bin[3]))
            t_rad = max(2.2 * d_bin, 0.25 * span)
            lb_pol = list(lb)
            ub_pol = list(ub)
            lb_pol[0] = max(lo_t, float(p_bin[0]) - t_rad)
            ub_pol[0] = min(hi_t, float(p_bin[0]) + t_rad)
            p0_pol = np.clip(p_bin, np.asarray(lb_pol) + 1.0e-9, np.asarray(ub_pol) - 1.0e-9)
            try:
                res = least_squares(resid_fn, p0_pol, bounds=(lb_pol, ub_pol), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=300)
                if np.all(np.isfinite(res.x)):
                    best_res = res
                    best_cost = float(res.cost)
            except Exception:
                pass

    if best_res is None:
        for g0 in (0.9, 3.5):
            p0_list = [t0_guess, m0_guess, amp_guess, math.log(_d0_for_gamma(g0)), math.log(g0), 0.0, 0.0]
            if allow_skew and has_wings:
                p0_list.append(0.0)
            p0 = np.clip(np.asarray(p0_list, dtype=np.float64), np.asarray(lb) + 1.0e-9, np.asarray(ub) - 1.0e-9)
            try:
                res = least_squares(
                    resid_fn,
                    p0,
                    bounds=(lb, ub),
                    method="trf",
                    loss="soft_l1",
                    f_scale=1.5,
                    max_nfev=350,
                )
                if res.cost < best_cost and np.all(np.isfinite(res.x)):
                    best_cost = float(res.cost)
                    best_res = res
            except Exception:
                continue

    if best_res is None:
        fb = estimate_adaptive_poly(t_c, y_c, e_c, kind=kind, is_magnitude=is_magnitude, period=period)
        return TimingEstimate(
            t_bjd=fb.t_bjd,
            t_err=fb.t_err,
            t_err_raw=fb.t_err_raw,
            red_noise_beta=fb.red_noise_beta,
            method="mikulasek",
            kind=kind,
            depth_or_amp=fb.depth_or_amp,
            snr=fb.snr,
            n_points=fb.n_points,
            asymmetry_index=fb.asymmetry_index,
            completeness_frac=fb.completeness_frac,
            quality_flags=tuple(sorted(set(fb.quality_flags) | {"fit_fallback"})),
            diagnostics={"fallback_from": "mikulasek"},
        )

    p_opt = best_res.x
    t_est = t_ref + float(p_opt[0])
    model_vals = _mikulasek_eval(dt_c, p_opt, include_skew=(allow_skew and has_wings), harmonic_period=h_period)
    raw_resid = z_c - model_vals

    J = best_res.jac[: t_c.size, :]
    std_r = raw_resid * inv_e
    scale_r = _robust_sigma(std_r, floor=0.5)
    w_rob = _huber_weights(std_r, max(scale_r, 1.0), k=1.5)
    dof = max(int(np.sum(w_rob > 0.25)) - p_opt.size, 1)
    chi2_red = max(scale_r * scale_r, float(np.sum(w_rob * std_r * std_r) / dof) * 0.5)
    s2 = max(1.0, chi2_red)
    jtj = J.T @ (J * w_rob[:, None])
    ridge = np.diag([1.0e-14] + [1.0e-10] * (p_opt.size - 1))
    try:
        cov = np.linalg.inv(jtj + ridge) * s2
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(jtj) * s2
    t_err_raw = max(math.sqrt(max(float(cov[0, 0]), 0.0)), MIN_TIME_ERR_DAYS)

    depth_fit = float(p_opt[2])
    gamma_fit = math.exp(float(p_opt[4]))
    d_fit = math.exp(float(p_opt[3]))

    # Ingress-timescale red-noise beta calibration + exact white+AR(1) GLS sandwich covariance
    beta_bin = compute_red_noise_beta(t_c, raw_resid, timescale_days=max(d_fit, 0.5 * fwhm_init))
    f_red_loc, tau_loc = estimate_white_red_noise_params(t_c, raw_resid, n_fitted_params=int(p_opt.size))
    s2_floor = 0.0
    f_red_use, tau_use = f_red_loc, tau_loc
    if noise_prior is not None:
        fp, tp, rms_p = noise_prior
        if fp > 0.05 and tp > 0.0:
            if f_red_loc < 0.15 or t_c.size < 140:
                f_red_use = max(f_red_loc, fp)
                tau_use = tau_loc if (f_red_loc >= 0.25 and tau_loc > 0.0) else tp
            if period and tp < 0.25 * float(period) and fp > 0.25 and rms_p > 0.0:
                e_med_c = max(float(np.median(e_c)), 1.0e-6)
                s2_floor = min((rms_p / e_med_c) ** 2, s2 * 12.0)
    J_phys = J * np.maximum(e_c, 1.0e-6)[:, None]
    w_phys = w_rob / np.maximum(e_c * e_c, 1.0e-12)
    beta_gls = _gls_correlated_beta(
        t_c, J_phys, w_phys, e_c, s2, float(cov[0, 0]), f_red=f_red_use, tau_days=tau_use, s2_unbiased_floor=s2_floor
    )
    beta = max(beta_bin, beta_gls)
    t_err = max(t_err_raw * beta, MIN_TIME_ERR_DAYS)

    c1_val = float(p_opt[5])
    c1_err = max(math.sqrt(max(float(cov[5, 5]), 0.0)) * beta, 1.0e-9)
    oconnell_amp = abs(c1_val) if use_harmonic else abs(c1_val) * 0.5 * span
    oconnell_sig = abs(c1_val) / c1_err

    _, asym, comp, fwhm_out = _estimate_morphology_metrics(t_c, z_c, t_est, period=period)
    noise = max(_robust_sigma(raw_resid), float(np.median(e_c)), 1.0e-5)
    in_feat = _mikulasek_profile(dt_c - float(p_opt[0]), d_fit, gamma_fit) > 0.1
    n_feat = max(int(np.sum(in_feat)), 1)
    snr = float(depth_fit / noise * math.sqrt(n_feat))

    extra: list[str] = []
    if n_clipped > 0:
        extra.append("outliers_clipped")
    if gamma_fit >= 2.2:
        extra.append("flat_bottom_detected")
    if oconnell_sig >= 3.0 and oconnell_amp >= max(0.012, 0.08 * depth_fit) and depth_fit >= 0.08:
        extra.append("oconnell_asymmetry")
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(t_err),
        t_err_raw=float(t_err_raw),
        red_noise_beta=float(beta),
        method="mikulasek",
        kind=kind,
        depth_or_amp=float(depth_fit),
        snr=snr,
        n_points=int(t_c.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t_c, t_est, snr, comp, beta, extra=extra, half_width=max(d_fit, 0.5 * fwhm_out)),
        diagnostics={
            "m0": float(p_opt[1]),
            "amp": depth_fit,
            "d_days": d_fit,
            "gamma": gamma_fit,
            "c1": c1_val,
            "c2": float(p_opt[6]),
            "harmonic_baseline": use_harmonic,
            "prebinned_lock": use_prebin,
            "oconnell_amp": float(oconnell_amp),
            "oconnell_c1_sigma": float(oconnell_sig),
            "chi2_red": float(chi2_red),
            "n_outliers_clipped": n_clipped,
        },
    )


# ---------------------------------------------------------------------------
# Master template builder (Fourier & Adaptive Periodic Cubic P-spline)
# ---------------------------------------------------------------------------


def _fourier_design(phi: np.ndarray, k_harm: int) -> np.ndarray:
    cols = [np.ones(phi.size, dtype=np.float64)]
    two_pi = 2.0 * np.pi
    for k in range(1, k_harm + 1):
        ang = two_pi * k * phi
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    return np.column_stack(cols)


def _fit_fourier_irls(
    phi: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    k_harm: int,
    n_iter: int = 5,
    ridge_scale: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    X = _fourier_design(phi, k_harm)
    w_base = 1.0 / np.maximum(e * e, 1.0e-12)
    w_rob = np.ones_like(y)
    # Ridge scales with harmonic order k^2 (and average weight when regularized for phase gaps!)
    w_ref = float(np.mean(w_base)) if ridge_scale > 1.0e-4 else 1.0
    ridge = np.diag([0.0] + [ridge_scale * w_ref * (k * k) for k in range(1, k_harm + 1) for _ in range(2)])
    c = np.zeros(X.shape[1], dtype=np.float64)
    for _ in range(n_iter):
        w = w_base * w_rob
        A = X.T @ (X * w[:, None]) + ridge
        rhs = X.T @ (y * w)
        try:
            c = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            c, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        resid = y - X @ c
        sc = _robust_sigma(resid / np.maximum(e, 1.0e-6), floor=0.5)
        w_rob = _huber_weights(resid / np.maximum(e, 1.0e-6), max(sc, 1.0), k=1.5)
    resid = y - X @ c
    rms = _robust_sigma(resid, floor=1.0e-6)
    return c, resid, rms


def _build_adaptive_periodic_knots(
    phi: np.ndarray,
    z: np.ndarray,
    n_base: int = 16,
    n_dense: int = 24,
) -> np.ndarray:
    """Create interior knot grid in [0, 1] with extra knots where |dz/dphi| or feature is concentrated."""
    # Bin phase into 100 bins and estimate local variation weight
    nb = 100
    edges = np.linspace(0.0, 1.0, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned = np.full(nb, np.nan, dtype=np.float64)
    for i in range(nb):
        m = (phi >= edges[i]) & (phi < edges[i + 1])
        if np.any(m):
            binned[i] = float(np.median(z[m]))
    ok = np.isfinite(binned)
    if int(np.sum(ok)) < 10:
        return np.linspace(0.0, 1.0, n_base + 1)

    # Interpolate empty bins circularly
    xp = np.concatenate([centers[ok] - 1.0, centers[ok], centers[ok] + 1.0])
    yp = np.concatenate([binned[ok], binned[ok], binned[ok]])
    curve = np.interp(centers, xp, yp)
    grad = np.abs(np.gradient(curve))
    # Smooth gradient slightly so ingress/egress shoulders get dense knots
    grad_s = np.convolve(np.pad(grad, 2, mode="wrap"), np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="valid")
    density = 0.25 + (grad_s / max(float(np.mean(grad_s)), 1.0e-9))
    cdf = np.concatenate([[0.0], np.cumsum(density)])
    cdf /= cdf[-1]
    n_total = max(12, min(n_base + n_dense, max(12, phi.size // 4)))
    u_grid = np.linspace(0.0, 1.0, n_total + 1)
    knots = np.interp(u_grid, np.linspace(0.0, 1.0, nb + 1), np.linspace(0.0, 1.0, nb + 1))
    # Invert CDF for adaptive placement
    knots = np.interp(u_grid, cdf, np.linspace(0.0, 1.0, nb + 1))
    knots[0] = 0.0
    knots[-1] = 1.0
    # Enforce minimum knot spacing to avoid degenerate B-spline intervals
    cleaned = [0.0]
    min_gap = 0.004
    for val in knots[1:-1]:
        if val - cleaned[-1] >= min_gap and (1.0 - val) >= min_gap:
            cleaned.append(float(val))
    cleaned.append(1.0)
    return np.asarray(cleaned, dtype=np.float64)


def _fit_periodic_bspline_irls(
    phi: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    base_knots: np.ndarray,
    lam: float | None = None,
    n_iter: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit penalized C^2 periodic cubic B-spline with IRLS Huber weights.

    Returns (extended_knots, extended_coeffs, residuals, robust_rms).
    """
    k = 3
    m = base_knots.size - 1
    if m < 6:
        base_knots = np.linspace(0.0, 1.0, 13)
        m = 12
    # Periodically extend knots by k intervals on each side
    left_ext = base_knots[m - k : m] - 1.0
    right_ext = base_knots[1 : k + 1] + 1.0
    t_ext = np.concatenate([left_ext, base_knots, right_ext])

    phi_c = np.clip(np.mod(phi, 1.0), 0.0, 1.0 - 1.0e-12)
    B_ext = BSpline.design_matrix(phi_c, t_ext, k).toarray()
    # Fold periodic boundary coefficients: c_{m+r} = c_r for r in 0..k-1
    B = B_ext[:, :m].copy()
    B[:, :k] += B_ext[:, m : m + k]

    # Exact second-derivative roughness penalty evaluated on fine quadrature grid
    q_grid = np.linspace(0.0, 1.0, max(200, 6 * m), endpoint=False)
    B_dd = np.zeros((q_grid.size, m), dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)
    for j in range(m):
        c_j = np.concatenate([eye_m[j], eye_m[j, :k]])
        B_dd[:, j] = BSpline(t_ext, c_j, k).derivative(2)(q_grid)
    P_mat = (B_dd.T @ B_dd) / float(q_grid.size)

    w_base = 1.0 / np.maximum(e * e, 1.0e-12)
    if lam is None:
        # Scale penalty relative to typical inverse-variance trace so smoothing adapts to SNR
        tr_b = float(np.trace(B.T @ (B * w_base[:, None])))
        tr_p = max(float(np.trace(P_mat)), 1.0e-12)
        lam = 1.5e-5 * (tr_b / tr_p)

    w_rob = np.ones_like(y)
    c_per = np.zeros(m, dtype=np.float64)
    for _ in range(n_iter):
        w = w_base * w_rob
        A = B.T @ (B * w[:, None]) + lam * P_mat + 1.0e-10 * np.eye(m)
        rhs = B.T @ (y * w)
        try:
            c_per = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            c_per, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        resid = y - B @ c_per
        sc = _robust_sigma(resid / np.maximum(e, 1.0e-6), floor=0.5)
        w_rob = _huber_weights(resid / np.maximum(e, 1.0e-6), max(sc, 1.0), k=1.5)

    c_ext = np.concatenate([c_per, c_per[:k]])
    resid = y - B @ c_per
    rms = _robust_sigma(resid, floor=1.0e-6)
    return t_ext, c_ext, resid, rms


def _phase_gap_metrics(phi: np.ndarray, n_bins: int = 24) -> tuple[float, float]:
    """Return (bin_coverage_fraction, max_contiguous_circular_gap) for phases in [0, 1)."""
    p = np.sort(np.mod(np.asarray(phi, dtype=np.float64), 1.0))
    if p.size < 2:
        return 0.0, 1.0
    hist, _ = np.histogram(p, bins=np.linspace(0.0, 1.0, n_bins + 1))
    cov_frac = float(np.mean(hist > 0))
    gaps = np.diff(np.concatenate([p, [p[0] + 1.0]]))
    max_gap = float(np.max(gaps)) if gaps.size > 0 else 1.0
    return cov_frac, max_gap


def _add_virtual_baseline_anchors(
    phi: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    *,
    sign: float,
    min_gap_dist: float = 0.032,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anchor unobserved phase gaps to quiet out-of-feature baseline so B-splines never oscillate."""
    # Quiet baseline is low-z end (bright out-of-eclipse for minimum, faint min-light for maximum)
    z = sign * y
    q_idx = np.argsort(z)[: max(3, int(0.18 * z.size))]
    y_base = float(np.median(y[q_idx]))
    e_anc = max(float(np.median(e)) * 2.2, 0.005)

    p_mod = np.mod(phi, 1.0)
    cand = np.linspace(0.0, 1.0, 60, endpoint=False)
    # Circular distance from each candidate anchor to nearest observed phase
    diffs = np.abs(cand[:, None] - p_mod[None, :])
    cdist = np.minimum(diffs, 1.0 - diffs)
    min_d = np.min(cdist, axis=1)
    empty = cand[min_d > min_gap_dist]
    if empty.size == 0:
        return phi, y, e
    return (
        np.concatenate([phi, empty]),
        np.concatenate([y, np.full(empty.size, y_base, dtype=np.float64)]),
        np.concatenate([e, np.full(empty.size, e_anc, dtype=np.float64)]),
    )


def _estimate_template_properties(
    eval_fn,
    deriv_fn,
    sign: float,
    *,
    is_eclipse_minimum: bool = True,
    observed_phases: np.ndarray | None = None,
    prefer_near_zero: bool = False,
) -> tuple[float, float, float, float, float, float | None, tuple[float, float]]:
    """Find data-supported extremum phase, amplitude, baseline, asymmetry, duty cycle, secondary phase, rising branch."""
    grid = np.linspace(0.0, 1.0, 2000, endpoint=False)
    vals = eval_fn(grid)
    z = sign * vals

    # Restrict extremum search strictly to data-populated phase bins (count >= 2; P1 phase-gap guard!)
    supported = np.ones(grid.size, dtype=bool)
    if observed_phases is not None and observed_phases.size >= 5:
        obs_p = np.mod(np.asarray(observed_phases, dtype=np.float64), 1.0)
        # Count points in 24 phase bins AND within circular radius 0.030 of each grid point
        n_pbins = 24
        bin_edges = np.linspace(0.0, 1.0, n_pbins + 1)
        bin_counts, _ = np.histogram(obs_p, bins=bin_edges)
        grid_bins = np.clip((grid * n_pbins).astype(np.int64), 0, n_pbins - 1)
        in_pop_bin = bin_counts[grid_bins] >= 2

        obs_s = np.sort(obs_p)
        obs_ext = np.concatenate([obs_s - 1.0, obs_s, obs_s + 1.0])
        lo_i = np.searchsorted(obs_ext, grid - 0.032, side="left")
        hi_i = np.searchsorted(obs_ext, grid + 0.032, side="right")
        near_cnt = hi_i - lo_i

        sup_strict = in_pop_bin & (near_cnt >= 2)
        if np.any(sup_strict):
            supported = sup_strict
        else:
            sup_try = near_cnt >= 2
            if np.any(sup_try):
                supported = sup_try
            elif np.any(near_cnt >= 1):
                supported = near_cnt >= 1

    z_search = np.where(supported, z, -np.inf)
    idx_global = int(np.argmax(z_search))
    phi_coarse = float(grid[idx_global])

    # For eclipsing binaries with caller-supplied t0_ref near phase 0, prefer an actual interior
    # primary extremum near phase 0 over a slightly noisy secondary minimum at phase ~0.5
    if prefer_near_zero and is_eclipse_minimum:
        near0 = supported & ((grid <= 0.22) | (grid >= 0.78))
        if np.any(near0):
            z_near = np.where(near0, z, -np.inf)
            idx_n0 = int(np.argmax(z_near))
            n_g = grid.size
            is_local_peak = (z[idx_n0] >= z[(idx_n0 - 4) % n_g]) and (z[idx_n0] >= z[(idx_n0 + 4) % n_g])
            z_floor = float(np.percentile(z[supported], 15))
            if is_local_peak and (float(z[idx_n0]) - z_floor) >= 0.50 * max(float(z[idx_global]) - z_floor, 1.0e-6):
                phi_coarse = float(grid[idx_n0])

    # Refine pointwise peak phase with Brent minimization strictly within supported bounds
    def neg_z(p: float) -> float:
        return -float(sign * eval_fn(np.array([p % 1.0]))[0])

    res = minimize_scalar(neg_z, bounds=(phi_coarse - 0.005, phi_coarse + 0.005), method="bounded")
    phi_cand = float(res.x % 1.0) if res.success else phi_coarse
    cand_gidx = int(round(phi_cand * grid.size)) % grid.size
    phi_peak = phi_cand if supported[cand_gidx] else phi_coarse

    # For eclipses/transits (minima), a flat or rounded bottom causes tiny B-spline ripples
    # to shift pointwise argmax by minutes; lock phase=0 to the ingress/egress chord midpoint instead!
    phi_ext = phi_peak
    if is_eclipse_minimum:
        phi_loc = np.linspace(-0.22, 0.22, 1761)
        z_loc = sign * eval_fn(np.mod(phi_loc + phi_peak, 1.0))
        c_loc = phi_loc.size // 2
        z_top = float(np.max(z_loc[c_loc - 80 : c_loc + 81]))
        z_base = float(np.percentile(z_loc, 12))
        depth_loc = z_top - z_base
        if depth_loc > 1.0e-5:
            mids: list[float] = []
            for frac in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
                lvl = z_base + frac * depth_loc
                li = c_loc
                while li > 1 and z_loc[li] >= lvl:
                    li -= 1
                ri = c_loc
                while ri < z_loc.size - 2 and z_loc[ri] >= lvl:
                    ri += 1
                if li > 1 and ri < z_loc.size - 2 and z_loc[li + 1] > z_loc[li] and z_loc[ri - 1] > z_loc[ri]:
                    fl = (lvl - z_loc[li]) / (z_loc[li + 1] - z_loc[li])
                    p_l = float(phi_loc[li] + fl * (phi_loc[li + 1] - phi_loc[li]))
                    fr = (lvl - z_loc[ri]) / (z_loc[ri - 1] - z_loc[ri])
                    p_r = float(phi_loc[ri] - fr * (phi_loc[ri] - phi_loc[ri - 1]))
                    mids.append(0.5 * (p_l + p_r))
            if len(mids) >= 3:
                mid_arr = np.asarray(mids, dtype=np.float64)
                if float(np.std(mid_arr)) < 0.025:
                    phi_mid = float((phi_peak + float(np.median(mid_arr))) % 1.0)
                    mid_gidx = int(round(phi_mid * grid.size)) % grid.size
                    if supported[mid_gidx]:
                        phi_ext = phi_mid

    # Shift grid so phase 0 is exact extremum
    shifted = np.mod(grid + phi_ext, 1.0)
    z_s = sign * eval_fn(shifted)
    z_max = float(np.max(z_s))
    z_min = float(np.min(z_s))
    baseline = float(np.median(vals))
    amp = max(z_max - z_min, 1.0e-6)

    # Duty cycle (fraction above half-height from median/min)
    half_lvl = float(np.percentile(z_s, 15)) + 0.5 * max(z_max - float(np.percentile(z_s, 15)), 1.0e-6)
    # Walk left and right from phase 0 in [-0.5, 0.5)
    phi_signed = np.linspace(-0.5, 0.5, 2001)
    z_signed = sign * eval_fn(np.mod(phi_signed + phi_ext, 1.0))
    c_idx = 1000
    left_i = c_idx
    while left_i > 0 and z_signed[left_i] >= half_lvl:
        left_i -= 1
    right_i = c_idx
    while right_i < z_signed.size - 1 and z_signed[right_i] >= half_lvl:
        right_i += 1
    w_left = max(float(phi_signed[c_idx] - phi_signed[left_i]), 1.0e-4)
    w_right = max(float(phi_signed[right_i] - phi_signed[c_idx]), 1.0e-4)
    duty = float(np.clip(w_left + w_right, 0.005, 0.95))
    asym = float(np.clip((w_right - w_left) / (w_right + w_left), -1.0, 1.0))

    # Rising branch (where sign * dT/dphi > 0 just before phase 0)
    dz = sign * deriv_fn(np.mod(phi_signed + phi_ext, 1.0))
    pre_mask = (phi_signed >= -0.45) & (phi_signed <= 0.0)
    dz_pre = np.where(pre_mask, dz, -1.0)
    max_slope = float(np.max(dz_pre))
    rise_mask = pre_mask & (dz >= 0.20 * max(max_slope, 1.0e-9))
    if np.any(rise_mask):
        r_lo = float(np.min(phi_signed[rise_mask]))
        r_hi = float(min(0.03, max(0.01, float(np.max(phi_signed[rise_mask])) + 0.02)))
    else:
        r_lo, r_hi = -min(0.22, w_left * 1.5), 0.02

    # Check for secondary minimum in phase (0.15, 0.85) relative to primary extremum
    sec_phase: float | None = None
    sec_mask = (grid >= 0.15) & (grid <= 0.85)
    z_rel = z_s - float(np.percentile(z_s, 15))
    if np.any(sec_mask):
        sec_idx_local = int(np.argmax(z_rel[sec_mask]))
        sec_grid = grid[sec_mask]
        sec_val = float(z_rel[sec_mask][sec_idx_local])
        cand_sec = float(sec_grid[sec_idx_local])
        # Verify it's a genuine distinct local peak with depth >= 10% of primary and separated from primary
        if sec_val >= 0.10 * amp and 0.16 <= cand_sec <= 0.84:
            # Check neighbors to ensure it's a local maximum, not a wing of primary
            g_idx = int(round(cand_sec * 2000)) % 2000
            if z_rel[g_idx] >= z_rel[(g_idx - 10) % 2000] and z_rel[g_idx] >= z_rel[(g_idx + 10) % 2000]:
                sec_phase = cand_sec

    return phi_ext, amp, baseline, asym, duty, sec_phase, (r_lo, r_hi)


def build_master_template(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    period: float,
    t0_ref: float | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    kind: str = "minimum",
    is_magnitude: bool = True,
    mode: str = "auto",
    max_harmonics: int = 14,
) -> MasterTemplate:
    """Build a phase-locked MasterTemplate (Fourier or adaptive periodic B-spline).

    Supports multi-band zero-point and amplitude scaling via alternating IRLS refinement.
    """
    t, y, e, b = _sanitize_inputs(times, mags, mag_errs, bands=bands)
    if t.size < 10:
        raise ValueError("Need at least 10 points to build a master template.")
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be a finite positive float.")
    # Cap template-fit sample size to <= 25,000 uniformly strided points (250 pts per 0.01-phase bin)
    # so dense 20-s multi-sector TESS light curves (N >= 200k) stay strictly < 25 MB peak RAM!
    if t.size > 25_000:
        idx_sub = np.linspace(0, t.size - 1, 25_000, dtype=np.int64)
        t = t[idx_sub]
        y = y[idx_sub]
        e = e[idx_sub]
        if b is not None:
            b = b[idx_sub]

    sign = _extremum_sign(kind, is_magnitude)
    t0_use = float(t[0]) if t0_ref is None else float(t0_ref)
    phi = np.mod((t - t0_use) / float(period), 1.0)

    # Multi-band alignment (zero-point and amplitude scaling to reference band)
    band_params: dict[str, tuple[float, float]] = {}
    y_work = y.copy()
    e_work = e.copy()
    if b is not None:
        uniq_bands, counts = np.unique(b.astype(str), return_counts=True)
        if uniq_bands.size > 1:
            ref_band = str(uniq_bands[int(np.argmax(counts))])
            b_str = b.astype(str)
            ref_m = b_str == ref_band
            ref_med = float(np.median(y[ref_m]))
            ref_iqr = max(float(np.percentile(y[ref_m], 90) - np.percentile(y[ref_m], 10)), 1.0e-4)
            for ub in uniq_bands:
                ub_s = str(ub)
                m = b_str == ub_s
                if ub_s == ref_band or int(np.sum(m)) < 4:
                    band_params[ub_s] = (0.0, 1.0)
                    continue
                med_b = float(np.median(y[m]))
                iqr_b = max(float(np.percentile(y[m], 90) - np.percentile(y[m], 10)), 1.0e-4)
                scale_b = float(np.clip(iqr_b / ref_iqr, 0.35, 3.0))
                offset_b = med_b - scale_b * ref_med
                band_params[ub_s] = (offset_b, scale_b)
                y_work[m] = (y[m] - offset_b) / scale_b
                e_work[m] = e[m] / scale_b
        else:
            band_params[str(uniq_bands[0])] = (0.0, 1.0)

    # P1/H1: Phase-gap coverage check — forbid unregularized bspline OR high-order Fourier on gapped data!
    cov_frac, max_gap_phase = _phase_gap_metrics(phi, n_bins=24)
    is_phase_gapped = (cov_frac < 0.75) or (max_gap_phase > 0.15)

    # Coarse duty-cycle check (scaled by observed coverage so targeted eclipse windows aren't misread as broad!)
    z_work = sign * (y_work - float(np.median(y_work)))
    z_span = max(float(np.percentile(z_work, 98) - np.percentile(z_work, 5)), 1.0e-5)
    frac_above_half = float(np.mean(z_work > (float(np.percentile(z_work, 10)) + 0.45 * z_span)))
    est_orbital_duty = frac_above_half * max(cov_frac, 0.10)
    is_narrow_eclipse = (str(kind).lower() != "maximum") and (est_orbital_duty < 0.25)

    # When max_gap_phase > 0.15:
    # - Moderate phase gaps with >= 42% orbital coverage on non-narrow curves (e.g. AAVSO RR Lyr
    #   with empty [0.0, 0.45] gap): NEVER use unregularized bspline, even if mode=='bspline'!
    #   Fall back to low-order regularized Fourier (N_harm <= 4) so no bump hallucinates in the gap!
    # - Narrow eclipses OR localized single-night campaign windows (max_gap_phase > 0.55 or cov_frac < 0.42,
    #   e.g. targeted AAVSO nights around extremum): build a baseline-anchored local-window periodic B-spline
    #   (starting at crisp lam_mult=1.0, escalating smoothing ONLY if amplitude sanity bound is exceeded)
    #   with peak anchor strictly locked to data-populated phase bins (count >= 2)!
    is_localized_window = (max_gap_phase > 0.55) or (cov_frac < 0.42)
    use_gapped_reg_fourier = bool((max_gap_phase > 0.15) and (not is_narrow_eclipse) and (not is_localized_window))
    want_bspline = (
        (not use_gapped_reg_fourier)
        and (
            (mode == "bspline")
            or (is_phase_gapped and (is_narrow_eclipse or is_localized_window) and mode != "fourier_force")
            or (mode == "auto" and frac_above_half < 0.22 and t.size >= 25)
        )
    )
    data_range = max(float(np.percentile(y_work, 99) - np.percentile(y_work, 1)), 0.02)

    def _fit_bspline_safe(y_in: np.ndarray, e_in: np.ndarray, lam_mult: float = 1.0):
        phi_fit, y_fit, e_fit = (
            _add_virtual_baseline_anchors(phi, y_in, e_in, sign=sign, min_gap_dist=0.040)
            if (is_phase_gapped or lam_mult > 1.0)
            else (phi, y_in, e_in)
        )
        z_in = sign * (y_fit - float(np.median(y_fit)))
        base_k = _build_adaptive_periodic_knots(phi_fit, z_in)
        t_ext, c_ext, res_full, _ = _fit_periodic_bspline_irls(
            phi_fit,
            y_fit,
            e_fit,
            base_k,
            lam=None if lam_mult == 1.0 else (1.5e-5 * lam_mult * max(float(phi_fit.size), 20.0)),
        )
        # Evaluate residuals on actual observed points only
        res_obs = res_full[: t.size]
        rms_obs = _robust_sigma(res_obs, floor=1.0e-6)
        return "bspline", (t_ext, c_ext), res_obs, rms_obs

    def _fit_fourier_safe(y_in: np.ndarray, e_in: np.ndarray, *, gapped_low_order: bool = False):
        k_max_use = min(4, max_harmonics) if gapped_low_order else max_harmonics
        k_cap = max(1, min(k_max_use, (t.size - 4) // 5))
        r_scale = 1.0e-2 if gapped_low_order else 1.0e-6
        amp_cap = 2.2 * data_range if gapped_low_order else 2.5 * data_range
        best_bic = float("inf")
        best_c = None
        best_res = None
        best_rms = float("inf")
        g_chk = np.linspace(0.0, 1.0, 400, endpoint=False)
        for k_h in range(1, k_cap + 1):
            c_h, res_h, rms_h = _fit_fourier_irls(phi, y_in, e_in, k_h, ridge_scale=r_scale)
            vals_chk = _fourier_design(g_chk, k_h) @ c_h
            if float(np.ptp(vals_chk)) > amp_cap:
                continue
            n_par = 2 * k_h + 1
            clip_lim = 4.0 * max(rms_h, float(np.median(e_in)), 1.0e-5)
            r_clip = np.clip(res_h, -clip_lim, clip_lim)
            mse = max(float(np.mean(r_clip * r_clip)), 1.0e-12)
            bic = float(t.size) * math.log(mse) + n_par * math.log(float(t.size))
            if bic < best_bic:
                best_bic = bic
                best_c = c_h
                best_res = res_h
                best_rms = rms_h
        if best_c is None or best_res is None:
            # Ultimate safe low-order harmonic fallback (k=1..2 strongly regularized, zero hallucination!)
            c_h, res_h, rms_h = _fit_fourier_irls(phi, y_in, e_in, min(2, k_cap), ridge_scale=2.5e-2)
            return "fourier", c_h, res_h, rms_h
        return "fourier", best_c, best_res, best_rms

    def _fit_once(y_in: np.ndarray, e_in: np.ndarray):
        if want_bspline:
            fm, pl, res_s, rms_s = _fit_bspline_safe(y_in, e_in, lam_mult=1.0)
            t_ext, c_ext = pl
            g_chk = np.linspace(0.0, 1.0, 400, endpoint=False)
            vals_chk = BSpline(t_ext, c_ext, 3)(g_chk)
            if float(np.ptp(vals_chk)) > 2.2 * data_range:
                fm, pl, res_s, rms_s = _fit_bspline_safe(y_in, e_in, lam_mult=16.0)
                t_ext, c_ext = pl
                vals_chk = BSpline(t_ext, c_ext, 3)(g_chk)
                if float(np.ptp(vals_chk)) > 2.5 * data_range:
                    return _fit_fourier_safe(y_in, e_in, gapped_low_order=True)
            return fm, pl, res_s, rms_s

        if use_gapped_reg_fourier:
            fm_f, pl_f, res_f, rms_f = _fit_fourier_safe(y_in, e_in, gapped_low_order=True)
            g_chk = np.linspace(0.0, 1.0, 400, endpoint=False)
            k_f = (np.asarray(pl_f).size - 1) // 2
            ptp_f = float(np.ptp(_fourier_design(g_chk, k_f) @ np.asarray(pl_f)))
            # Compare against baseline-anchored penalized local-window B-spline:
            # If global low-order Fourier fails amplitude sanity OR grossly underfits a localized
            # single-night peak window (e.g. aavso_dense RRab with unobserved trough), use the
            # regularized local-window B-spline (with count >= 2 populated-bin peak anchor!).
            if ptp_f > 2.1 * data_range or rms_f > 2.2 * max(float(np.median(e_in)), 0.01):
                fm_b, pl_b, res_b, rms_b = _fit_bspline_safe(y_in, e_in, lam_mult=1.0)
                t_ext_b, c_ext_b = pl_b
                ptp_b = float(np.ptp(BSpline(t_ext_b, c_ext_b, 3)(g_chk)))
                if ptp_b <= 2.2 * data_range and (ptp_f > 2.1 * data_range or rms_b < 0.65 * rms_f):
                    return fm_b, pl_b, res_b, rms_b
            return fm_f, pl_f, res_f, rms_f

        return _fit_fourier_safe(y_in, e_in, gapped_low_order=False)

    fitted_mode, payload, resid, rms = _fit_once(y_work, e_work)

    # Second pass: refine multi-band offset & scale against fitted template
    if b is not None and len(band_params) > 1:
        b_str = b.astype(str)
        uniq_bands, counts = np.unique(b_str, return_counts=True)
        ref_band = str(uniq_bands[int(np.argmax(counts))])
        if fitted_mode == "bspline":
            t_ext, c_ext = payload
            t_pred = BSpline(t_ext, c_ext, 3)(np.clip(phi, 0.0, 1.0 - 1.0e-12))
        else:
            t_pred = _fourier_design(phi, (payload.size - 1) // 2) @ payload
        t_cent = t_pred - float(np.median(t_pred))
        y_work2 = y.copy()
        e_work2 = e.copy()
        for ub in uniq_bands:
            ub_s = str(ub)
            m = b_str == ub_s
            if ub_s == ref_band or int(np.sum(m)) < 6:
                band_params[ub_s] = (0.0, 1.0)
                continue
            # Fit y_b ~ offset + scale * t_pred
            A_b = np.column_stack([np.ones(int(np.sum(m))), t_cent[m]])
            w_b = 1.0 / np.maximum(e[m] ** 2, 1.0e-12)
            try:
                coef_b = np.linalg.solve(A_b.T @ (A_b * w_b[:, None]) + 1.0e-9 * np.eye(2), A_b.T @ (y[m] * w_b))
                scale_b = float(np.clip(coef_b[1], 0.3, 3.5))
                off_b = float(coef_b[0] - scale_b * float(np.median(t_pred)))
                band_params[ub_s] = (off_b, scale_b)
                y_work2[m] = (y[m] - off_b) / scale_b
                e_work2[m] = e[m] / scale_b
            except np.linalg.LinAlgError:
                pass
        fitted_mode, payload, resid, rms = _fit_once(y_work2, e_work2)

    if fitted_mode == "bspline":
        t_ext, c_ext = payload
        bs = BSpline(t_ext, c_ext, 3)
        bs_d = bs.derivative(1)
        phi_ext, amp, baseline, asym, duty, sec_phase, rise_rng = _estimate_template_properties(
            lambda p: np.asarray(bs(np.clip(np.mod(p, 1.0), 0.0, 1.0 - 1.0e-12)), dtype=np.float64),
            lambda p: np.asarray(bs_d(np.clip(np.mod(p, 1.0), 0.0, 1.0 - 1.0e-12)), dtype=np.float64),
            sign,
            is_eclipse_minimum=(str(kind).lower() != "maximum"),
            observed_phases=phi,
            prefer_near_zero=(t0_ref is not None),
        )
        # Keep t0_locked within [-0.5 P, +0.5 P] of t0_use so phase_offset=0.999 doesn't shift by +1 cycle!
        phi_signed_off = ((phi_ext + 0.5) % 1.0) - 0.5
        t0_locked = t0_use + phi_signed_off * float(period)
        f_red_tpl, tau_tpl = estimate_white_red_noise_params(t, resid, n_fitted_params=12)
        return MasterTemplate(
            period=float(period),
            t0_ref=float(t0_locked),
            kind=kind,
            is_magnitude=is_magnitude,
            mode="bspline",
            amplitude=amp,
            baseline=baseline,
            asymmetry_index=asym,
            duty_cycle=duty,
            secondary_phase=sec_phase,
            band_params=band_params,
            residual_rms=float(rms),
            n_points=int(t.size),
            spline_knots=tuple(float(v) for v in t_ext),
            spline_coeffs=tuple(float(v) for v in c_ext),
            spline_degree=3,
            phase_offset=float(phi_ext),
            rising_branch_range=rise_rng,
            noise_f_red=f_red_tpl,
            noise_tau_days=tau_tpl,
        )

    c_arr = np.asarray(payload, dtype=np.float64)
    c0 = float(c_arr[0])
    a_coefs = tuple(float(v) for v in c_arr[1::2])
    b_coefs = tuple(float(v) for v in c_arr[2::2])

    def _f_eval(p):
        p_a = np.mod(np.asarray(p, dtype=np.float64), 1.0)
        out = np.full(p_a.shape, c0, dtype=np.float64)
        for k_i, (ak, bk) in enumerate(zip(a_coefs, b_coefs), start=1):
            ang = 2.0 * np.pi * k_i * p_a
            out = out + ak * np.cos(ang) + bk * np.sin(ang)
        return out

    def _f_deriv(p):
        p_a = np.mod(np.asarray(p, dtype=np.float64), 1.0)
        out = np.zeros(p_a.shape, dtype=np.float64)
        for k_i, (ak, bk) in enumerate(zip(a_coefs, b_coefs), start=1):
            ang = 2.0 * np.pi * k_i * p_a
            out = out + (2.0 * np.pi * k_i) * (-ak * np.sin(ang) + bk * np.cos(ang))
        return out

    phi_ext, amp, baseline, asym, duty, sec_phase, rise_rng = _estimate_template_properties(
        _f_eval,
        _f_deriv,
        sign,
        is_eclipse_minimum=(str(kind).lower() != "maximum"),
        observed_phases=phi,
        prefer_near_zero=(t0_ref is not None),
    )
    phi_signed_off = ((phi_ext + 0.5) % 1.0) - 0.5
    t0_locked = t0_use + phi_signed_off * float(period)
    f_red_tpl, tau_tpl = estimate_white_red_noise_params(t, resid, n_fitted_params=len(a_coefs) * 2 + 1)
    return MasterTemplate(
        period=float(period),
        t0_ref=float(t0_locked),
        kind=kind,
        is_magnitude=is_magnitude,
        mode="fourier",
        amplitude=amp,
        baseline=baseline,
        asymmetry_index=asym,
        duty_cycle=duty,
        secondary_phase=sec_phase,
        band_params=band_params,
        residual_rms=float(rms),
        n_points=int(t.size),
        fourier_c0=c0,
        fourier_a=a_coefs,
        fourier_b=b_coefs,
        phase_offset=float(phi_ext),
        rising_branch_range=rise_rng,
        noise_f_red=f_red_tpl,
        noise_tau_days=tau_tpl,
    )


# ---------------------------------------------------------------------------
# Method (e): Master Template Phase-Shift Estimator (dense & sparse chunks)
# ---------------------------------------------------------------------------


def estimate_template_phase_shift(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    template: MasterTemplate | None = None,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    target_phase_offset: float = 0.0,
    allow_scale: bool = True,
    allow_linear_trend: bool | str = "auto",
    max_shift_phase: float = 0.42,
    extra_weights: np.ndarray | None = None,
) -> TimingEstimate:
    """Fit phase/time shift dt of a MasterTemplate to dense events or sparse survey chunks.

    Includes global coarse-to-fine search, multi-band offsets, exact Cramér-Rao / Jacobian
    profiled uncertainty, Fisher-information-weighted effective epoch assignment, and
    red-noise beta calibration.
    """
    t_all, y_all, e_all, b_all = _sanitize_inputs(times, mags, mag_errs, bands=bands)
    t, y, e, b = _slice_window(t_all, y_all, e_all, b_all, t_init, window_half_width)
    if t.size < 4:
        raise ValueError("Need at least 4 valid points for template_phase_shift.")

    if template is None:
        if period is None or period <= 0:
            raise ValueError("Either template or positive period must be provided for template_phase_shift.")
        template = build_master_template(t, y, e, period=period, t0_ref=t_init, bands=b, kind=kind, is_magnitude=is_magnitude)

    P = float(template.period)
    t_ref_base = float(template.t0_ref) + float(target_phase_offset) * P
    span = float(t[-1] - t[0])
    is_sparse = span > 1.35 * P

    # Pre-align multi-band measurements into template's reference photometric scale
    y_work = y.copy()
    e_work = e.copy()
    if b is not None and template.band_params:
        b_str = b.astype(str)
        for ub in np.unique(b_str):
            if ub in template.band_params:
                off_b, sc_b = template.band_params[ub]
                m = b_str == ub
                y_work[m] = (y[m] - off_b) / max(sc_b, 0.1)
                e_work[m] = e[m] / max(sc_b, 0.1)

    # Outlier rejection on dense windows (on sparse chunks soft_l1 handles outliers directly)
    n_clipped = 0
    if not is_sparse and t.size >= 8 and extra_weights is None:
        inliers = _clip_local_outliers(t, y_work, e_work, sigma_clip=4.2)
        n_clipped = int(t.size - np.sum(inliers))
        t_c, y_c, e_c = t[inliers], y_work[inliers], e_work[inliers]
    else:
        t_c, y_c, e_c = t, y_work, e_work

    t_mid = float(np.median(t_c))
    dt_from_mid = t_c - t_mid
    dt_scale = max(float(np.max(np.abs(dt_from_mid))), 1.0e-5)
    t_norm = dt_from_mid / dt_scale

    # Pribulla (2012, MNRAS 422, 1250) linear-transformed template: F(t) = A + B*t_norm + C*T(t - D)
    # Automatically enabled on dense windows with adaptive completeness-weighted regularization
    # (nearly free when both wings are present to absorb extinction/O'Connell tilt; damped on partial eclipses!).
    sign_pre = _extremum_sign(kind, is_magnitude)
    t_rough_pre = float(t_init) if (t_init is not None and t_c[0] <= t_init <= t_c[-1]) else t_mid
    _, _, comp_pre, _ = _estimate_morphology_metrics(t_c, sign_pre * (y_c - float(np.median(y_c))), t_rough_pre, period=P)
    if isinstance(allow_linear_trend, str) and allow_linear_trend.lower() == "auto":
        use_trend = bool((not is_sparse) and t_c.size >= 8 and comp_pre >= 0.45)
    else:
        use_trend = bool(allow_linear_trend and (not is_sparse) and t_c.size >= 8)
    # Smooth prior on Pribulla slope B: tight when one wing is missing, loose when full wings exist
    reg_trend = 0.0
    if use_trend:
        amp_ref = max(template.amplitude, 0.05)
        reg_trend = (0.15 / amp_ref) if comp_pre >= 0.72 else (2.5 * (0.75 - min(comp_pre, 0.72)) / amp_ref)

    w_extra = np.ones(t_c.size, dtype=np.float64) if extra_weights is None else np.asarray(extra_weights, dtype=np.float64)
    if w_extra.size != t_c.size:
        w_extra = np.ones(t_c.size, dtype=np.float64)
    inv_e = np.sqrt(np.maximum(w_extra, 1.0e-4)) / np.maximum(e_c, 1.0e-6)

    # Reference center: on dense single-event windows, anchor directly at t_init (immune to >0.5 P drift!);
    # on sparse multi-cycle chunks, anchor on the template ephemeris grid near t_mid / t_init.
    anchor_t = float(t_init) if t_init is not None else t_mid
    e_init = int(round((anchor_t - t_ref_base) / P))
    if (not is_sparse) and (t_init is not None):
        t_calc_init = float(t_init)
        eff_max_shift = min(float(max_shift_phase), 0.25)
    else:
        t_calc_init = t_ref_base + e_init * P
        eff_max_shift = max(float(max_shift_phase), 0.52) if max_shift_phase >= 0.40 else float(max_shift_phase)

    # Coarse global grid search over phase shift dphi in [-eff_max_shift, +eff_max_shift]
    n_grid = 81 if eff_max_shift >= 0.25 else 41
    dphi_grid = np.linspace(-eff_max_shift, eff_max_shift, n_grid)
    best_grid_loss = float("inf")
    best_dphi = 0.0
    best_c0 = 0.0
    best_sc = 1.0

    w_grid = inv_e * inv_e
    for dphi in dphi_grid:
        ph = np.mod((t_c - t_calc_init) / P - dphi + target_phase_offset, 1.0)
        tpl_val = template.eval_phase(ph) - template.baseline
        if allow_scale:
            X = np.column_stack([np.ones(t_c.size), tpl_val])
            A = X.T @ (X * w_grid[:, None]) + np.diag([1.0e-9, 1.0e-4])
            rhs = X.T @ (y_c * w_grid) + np.array([0.0, 1.0e-4])
            try:
                sol = np.linalg.solve(A, rhs)
                c0_g = float(sol[0])
                sc_g = float(np.clip(sol[1], 0.35, 3.0))
            except np.linalg.LinAlgError:
                c0_g, sc_g = float(np.median(y_c)), 1.0
        else:
            sc_g = 1.0
            c0_g = float(np.sum(w_grid * (y_c - tpl_val)) / max(float(np.sum(w_grid)), 1.0e-12))
        r = (c0_g + sc_g * tpl_val - y_c) * inv_e
        # Soft-L1 loss (Huber-like) so 3% outliers cannot fool the global search
        loss = float(np.sum(2.0 * (np.sqrt(1.0 + (r / 1.5) ** 2) - 1.0)))
        if loss < best_grid_loss:
            best_grid_loss = loss
            best_dphi = float(dphi)
            best_c0 = c0_g
            best_sc = sc_g

    # Continuous refinement with exact bounds using soft_l1 NLSQ
    # Parameters: [dt_days, c0, (scale if allow_scale), (c1 if use_trend)]
    dt_bound = eff_max_shift * P
    p0_list = [best_dphi * P, best_c0]
    lb = [-dt_bound, best_c0 - 5.0 * max(template.amplitude, 0.2)]
    ub = [dt_bound, best_c0 + 5.0 * max(template.amplitude, 0.2)]
    if allow_scale:
        p0_list.append(float(np.clip(best_sc, 0.36, 2.95)))
        lb.append(0.35)
        ub.append(3.0)
    if use_trend:
        p0_list.append(0.0)
        c1_lim = 2.0 * max(template.amplitude, 0.05)
        lb.append(-c1_lim)
        ub.append(c1_lim)

    p0 = np.clip(np.asarray(p0_list, dtype=np.float64), np.asarray(lb) + 1.0e-9, np.asarray(ub) - 1.0e-9)

    def _eval_model(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        dt_shift = float(p[0])
        c0_v = float(p[1])
        idx_p = 2
        if allow_scale:
            sc_v = float(p[idx_p])
            idx_p += 1
        else:
            sc_v = 1.0
        c1_v = float(p[idx_p]) if use_trend else 0.0
        ph = np.mod((t_c - (t_calc_init + dt_shift)) / P + target_phase_offset, 1.0)
        tv = template.eval_phase(ph) - template.baseline
        mod = c0_v + sc_v * tv + c1_v * t_norm
        return mod, ph, sc_v

    def _resid(p: np.ndarray) -> np.ndarray:
        mod, _, sc_v = _eval_model(p)
        r = (mod - y_c) * inv_e
        priors: list[float] = []
        if allow_scale:
            priors.append((sc_v - 1.0) * 0.15)
        if use_trend and reg_trend > 0.0:
            c1_v = float(p[3 if allow_scale else 2])
            priors.append(reg_trend * c1_v)
        if priors:
            r = np.concatenate([r, np.asarray(priors, dtype=np.float64)])
        return r

    res = least_squares(_resid, p0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=300)
    p_opt = res.x
    mod_opt, ph_opt, sc_opt = _eval_model(p_opt)
    raw_resid = y_c - mod_opt

    # Exact analytic Jacobian for profiled Cramér-Rao / Fisher covariance
    dT_dphi = template.deriv_phase(ph_opt)
    dmod_ddt = -(sc_opt / P) * dT_dphi
    j_cols = [dmod_ddt, np.ones(t_c.size, dtype=np.float64)]
    if allow_scale:
        j_cols.append(template.eval_phase(ph_opt) - template.baseline)
    if use_trend:
        j_cols.append(t_norm)
    J_raw = np.column_stack(j_cols)

    # Note: for variance estimation use physical 1/e_c weights (not inflated by extra_weights!)
    # If extra_weights != 1, use sandwich covariance (J^T W J)^-1 (J^T W^2 Sigma J) (J^T W J)^-1!
    std_r_phys = raw_resid / np.maximum(e_c, 1.0e-6)
    scale_r = _robust_sigma(std_r_phys, floor=0.5)
    w_rob = _huber_weights(std_r_phys, max(scale_r, 1.0), k=1.5)
    dof = max(int(np.sum(w_rob > 0.25)) - p_opt.size, 1)
    chi2_red = max(scale_r * scale_r, float(np.sum(w_rob * std_r_phys * std_r_phys) / dof) * 0.5)
    s2 = max(1.0, chi2_red)

    w_fit = (w_extra * w_rob) / np.maximum(e_c * e_c, 1.0e-12)
    meat_w = (w_extra * w_extra * w_rob * w_rob) / np.maximum(e_c * e_c, 1.0e-12)
    bread = J_raw.T @ (J_raw * w_fit[:, None]) + np.diag([1.0e-16] + [1.0e-10] * (J_raw.shape[1] - 1))
    meat = J_raw.T @ (J_raw * meat_w[:, None])
    try:
        bread_inv = np.linalg.inv(bread)
    except np.linalg.LinAlgError:
        bread_inv = np.linalg.pinv(bread)
    cov = (bread_inv @ meat @ bread_inv) * s2
    t_err_raw = max(math.sqrt(max(float(cov[0, 0]), 0.0)), MIN_TIME_ERR_DAYS)

    # Ingress/pulse-timescale red-noise beta + exact white+AR(1) GLS sandwich covariance!
    ts_corr = max(0.5 * template.duty_cycle * P, 0.02 * P) if not is_sparse else None
    beta_bin = compute_red_noise_beta(t_c, raw_resid, timescale_days=ts_corr)
    f_red_loc, tau_loc = estimate_white_red_noise_params(t_c, raw_resid, n_fitted_params=int(p_opt.size))
    # On short dense windows (<100 pts), borrow full-light-curve noise correlation structure from template
    # so small-window detrending never hides real AR(1) red noise (e.g. CV flickering, EW spots)!
    s2_floor = 0.0
    if (not is_sparse) and template.noise_f_red > 0.05 and template.noise_tau_days > 0.0:
        if f_red_loc < 0.15 or t_c.size < 140:
            f_red_use = max(f_red_loc, template.noise_f_red)
            tau_tpl_cap = min(template.noise_tau_days, 0.35 * P)
            tau_use = tau_loc if (f_red_loc >= 0.25 and tau_loc > 0) else tau_tpl_cap
        else:
            f_red_use, tau_use = f_red_loc, tau_loc
        if template.noise_tau_days < 0.25 * P and template.noise_f_red > 0.25 and template.residual_rms > 0.0:
            e_med_c = max(float(np.median(e_c)), 1.0e-6)
            s2_floor = min((template.residual_rms / e_med_c) ** 2, s2 * 12.0)
    else:
        f_red_use, tau_use = f_red_loc, tau_loc
    beta_gls = _gls_correlated_beta(
        t_c, J_raw, w_fit, e_c, s2, float(cov[0, 0]), f_red=f_red_use, tau_days=tau_use, s2_unbiased_floor=s2_floor
    )
    beta = max(beta_bin, beta_gls)
    t_err = max(t_err_raw * beta, MIN_TIME_ERR_DAYS)

    # Fisher-information-weighted effective epoch assignment (crucial for sparse chunks!)
    info_w = (w_rob / np.maximum(e_c * e_c, 1.0e-12)) * (dmod_ddt * dmod_ddt)
    info_sum = float(np.sum(info_w))
    if is_sparse and info_sum > 1.0e-15:
        t_eff = float(np.sum(info_w * t_c) / info_sum)
        e_eff = int(round((t_eff - t_ref_base) / P))
        t_est = t_ref_base + e_eff * P + float(p_opt[0])
    elif (not is_sparse) and (t_init is not None):
        e_eff = e_init
        t_est = t_calc_init + float(p_opt[0])
    else:
        e_eff = e_init
        t_est = t_ref_base + e_eff * P + float(p_opt[0])

    # Completeness & SNR
    depth_eff = float(template.amplitude * sc_opt)
    noise = max(_robust_sigma(raw_resid), float(np.median(e_c)), 1.0e-5)
    # Effective SNR from Fisher information of the shift itself: SNR_t ~ (depth / t_err) normalized
    slope_norm = np.abs(dT_dphi) / max(float(np.max(np.abs(dT_dphi))), 1.0e-9)
    n_info = max(float(np.sum(slope_norm > 0.15)), 1.0)
    snr = float(depth_eff / noise * math.sqrt(n_info))

    if is_sparse:
        # Phase completeness around the target feature (relative phase in [-0.5, 0.5))
        dph = np.mod(ph_opt - target_phase_offset + 0.5, 1.0) - 0.5
        hw = max(0.6 * template.duty_cycle, 0.05)
        has_l = int(np.sum((dph >= -hw * 1.5) & (dph < 0.0)))
        has_r = int(np.sum((dph > 0.0) & (dph <= hw * 1.5)))
        comp = float(0.5 * min(1.0, has_l / 3.0) + 0.5 * min(1.0, has_r / 3.0))
        asym = float(template.asymmetry_index)
    else:
        sign = _extremum_sign(kind, is_magnitude)
        _, asym, comp, fwhm_tpl = _estimate_morphology_metrics(t_c, sign * (y_c - float(np.median(y_c))), t_est, period=P)

    extra: list[str] = []
    if is_sparse:
        extra.append("sparse_chunk")
    if n_clipped > 0:
        extra.append("outliers_clipped")
    if abs(float(p_opt[0])) >= 0.96 * dt_bound:
        extra.append("boundary_clipped")
    hw_flag = (0.5 * template.duty_cycle * P) if is_sparse else max(0.5 * template.duty_cycle * P, 0.5 * fwhm_tpl)
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(t_err),
        t_err_raw=float(t_err_raw),
        red_noise_beta=float(beta),
        method="template_phase_shift",
        kind=kind,
        depth_or_amp=depth_eff,
        snr=snr,
        n_points=int(t_c.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t_c, t_est if not is_sparse else t_mid, snr, comp, beta, extra=extra, half_width=hw_flag),
        diagnostics={
            "dt_days": float(p_opt[0]),
            "c0": float(p_opt[1]),
            "scale": float(sc_opt),
            "chi2_red": float(chi2_red),
            "epoch_eff": e_eff,
            "is_sparse": is_sparse,
            "n_info_points": n_info,
            "n_outliers_clipped": n_clipped,
        },
    )


# ---------------------------------------------------------------------------
# Method (f): Asymmetric Pulsator Estimator (RRab/Blazhko, HADS, Cepheid, Mira)
# ---------------------------------------------------------------------------


def _skewed_pulse_eval(dt_rel: np.ndarray, params: np.ndarray) -> np.ndarray:
    """C^1 asymmetric generalized pulse for single-pulse fits without a master template."""
    t0_rel, m0, amp, log_dl, log_dr, log_pow = params
    dl = math.exp(float(log_dl))
    dr = math.exp(float(log_dr))
    pw = math.exp(float(log_pow))
    dt = dt_rel - float(t0_rel)
    u = np.where(dt < 0.0, np.abs(dt) / max(dl, 1.0e-7), dt / max(dr, 1.0e-7))
    u = np.clip(u, 0.0, 25.0)
    return float(m0) + float(amp) * np.exp(-0.5 * np.power(u, pw))


def estimate_asymmetric_pulsator(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    template: MasterTemplate | None = None,
    kind: str = "maximum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    rising_branch_boost: float = 2.5,
) -> TimingEstimate:
    """Rising-branch-anchored timing estimator for asymmetric pulsators (RRab, HADS, Cepheids, Miras).

    When a MasterTemplate is available, locks baseline & Blazhko amplitude scaling first,
    then refines time shift with rising-branch Fisher emphasis (immune to Blazhko peak
    flattening and decline bumps) while outputting exact template-locked time of maximum.
    Without a template, fits a C^1 asymmetric dual-width pulse (eliminating symmetric parabola bias).
    """
    t_all, y_all, e_all, b_all = _sanitize_inputs(times, mags, mag_errs, bands=bands)
    t, y, e, b = _slice_window(t_all, y_all, e_all, b_all, t_init, window_half_width)
    if t.size < 5:
        raise ValueError("Need at least 5 valid points for asymmetric_pulsator.")

    if template is not None:
        # Pass 1: full-cycle template fit to lock coarse shift & Blazhko amplitude/baseline
        pass1 = estimate_template_phase_shift(
            t,
            y,
            e,
            template=template,
            kind=kind,
            is_magnitude=is_magnitude,
            period=template.period,
            t_init=t_init,
            bands=b,
            allow_scale=True,
            allow_linear_trend=False,
        )
        # Build rising-branch emphasis weights based on pass 1 phase
        P = float(template.period)
        sign = _extremum_sign(kind, is_magnitude)
        dph = np.mod((t - pass1.t_bjd) / P + 0.5, 1.0) - 0.5
        r_lo, r_hi = template.rising_branch_range
        slope = sign * template.deriv_phase(np.mod(dph, 1.0))
        pos_slope = np.maximum(slope, 0.0)
        max_slope = max(float(np.max(pos_slope)), 1.0e-9)
        in_rise = (dph >= min(r_lo - 0.03, -0.22)) & (dph <= max(r_hi, 0.03))
        n_rise = int(np.sum(in_rise))

        if n_rise >= 3:
            # Emphasize steepest rising branch where d(mag)/dt Fisher info peaks and Blazhko peak flattening is minimal
            w_boost = 1.0 + float(rising_branch_boost) * np.where(in_rise, pos_slope / max_slope, 0.0)
            pass2 = estimate_template_phase_shift(
                t,
                y,
                e,
                template=template,
                kind=kind,
                is_magnitude=is_magnitude,
                period=P,
                t_init=pass1.t_bjd,
                bands=b,
                allow_scale=True,
                allow_linear_trend=False,
                max_shift_phase=0.18,
                extra_weights=w_boost,
            )
            diag = dict(pass2.diagnostics)
            diag["n_rising_branch_points"] = n_rise
            diag["pass1_t_bjd"] = pass1.t_bjd
            diag["blazhko_scale"] = pass2.diagnostics.get("scale", 1.0)
            return TimingEstimate(
                t_bjd=pass2.t_bjd,
                t_err=pass2.t_err,
                t_err_raw=pass2.t_err_raw,
                red_noise_beta=pass2.red_noise_beta,
                method="asymmetric_pulsator",
                kind=kind,
                depth_or_amp=pass2.depth_or_amp,
                snr=pass2.snr,
                n_points=pass2.n_points,
                asymmetry_index=pass2.asymmetry_index,
                completeness_frac=pass2.completeness_frac,
                quality_flags=pass2.quality_flags,
                diagnostics=diag,
            )

        return TimingEstimate(
            t_bjd=pass1.t_bjd,
            t_err=pass1.t_err,
            t_err_raw=pass1.t_err_raw,
            red_noise_beta=pass1.red_noise_beta,
            method="asymmetric_pulsator",
            kind=kind,
            depth_or_amp=pass1.depth_or_amp,
            snr=pass1.snr,
            n_points=pass1.n_points,
            asymmetry_index=pass1.asymmetry_index,
            completeness_frac=pass1.completeness_frac,
            quality_flags=pass1.quality_flags,
            diagnostics={**pass1.diagnostics, "n_rising_branch_points": n_rise},
        )

    # No master template provided: unbiased C^2 smooth analytical ToMax estimator (P0 DY Her fix!)
    # Uses BIC-selected local Fourier when span >= 0.72 P, or GCV-selected Huber-IRLS penalized
    # cubic B-spline on partial single-night windows, computing the exact analytical brightness
    # maximum ToMax with Bayesian implicit-differentiation covariance (eliminates -298 s piecewise bias!).
    sign = _extremum_sign(kind, is_magnitude)
    inliers = _clip_local_outliers(t, y, e, sigma_clip=4.0)
    n_clipped = int(t.size - np.sum(inliers))
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]
    z_c = sign * (y_c - float(np.median(y_c)))

    span = max(float(t_c[-1] - t_c[0]), 1.0e-5)
    t_init_ok = t_init is not None and (t_c[0] <= float(t_init) <= t_c[-1])

    t_est: float | None = None
    t_err_raw: float = MIN_TIME_ERR_DAYS
    raw_resid = np.zeros_like(z_c)
    depth_est = max(float(np.percentile(z_c, 97) - np.percentile(z_c, 10)), 1.0e-4)
    chi2_red = 1.0
    sub_model = "gcv_pspline"
    n_eff_params = 6.0

    # Branch 1: Full-ish single cycle with known period -> BIC-selected local Fourier analytical peak
    if period is not None and period > 0.0 and (span / float(period)) >= 0.72 and t_c.size >= 14:
        P_loc = float(period)
        t_med_l = float(np.median(t_c))
        phi_l = (t_c - t_med_l) / P_loc
        pspan = float(phi_l[-1] - phi_l[0])
        k_max_f = min(5, max(2, (t_c.size - 4) // 4))
        w_base = 1.0 / np.maximum(e_c * e_c, 1.0e-12)
        best_bic_f = float("inf")
        best_f_pack = None
        for kh in range(2, k_max_f + 1):
            cols = [np.ones(t_c.size, dtype=np.float64)]
            for k in range(1, kh + 1):
                cols.append(np.cos(2.0 * np.pi * k * phi_l))
                cols.append(np.sin(2.0 * np.pi * k * phi_l))
            X = np.column_stack(cols)
            r_fac = 1.0e-5 if pspan >= 0.85 else 5.0e-4
            ridge = np.diag([0.0] + [r_fac * (k ** 4) * float(np.mean(w_base)) for k in range(1, kh + 1) for _ in range(2)])
            w_rob = np.ones_like(z_c)
            c_f = np.zeros(X.shape[1], dtype=np.float64)
            A_f = np.eye(X.shape[1], dtype=np.float64)
            for _ in range(3):
                w = w_base * w_rob
                A_f = X.T @ (X * w[:, None]) + ridge + 1.0e-12 * np.eye(X.shape[1])
                try:
                    c_f = np.linalg.solve(A_f, X.T @ (z_c * w))
                except np.linalg.LinAlgError:
                    c_f, *_ = np.linalg.lstsq(A_f, X.T @ (z_c * w), rcond=None)
                rf = z_c - X @ c_f
                sc_f = _robust_sigma(rf / np.maximum(e_c, 1.0e-6), floor=0.5)
                w_rob = _huber_weights(rf / np.maximum(e_c, 1.0e-6), max(sc_f, 1.0), k=1.5)
            rf = z_c - X @ c_f
            rms_f = max(_robust_sigma(rf, floor=1.0e-6), 1.0e-6)
            rc = np.clip(rf, -4.0 * rms_f, 4.0 * rms_f)
            n_par = 2 * kh + 1
            bic_f = float(t_c.size) * math.log(max(float(np.mean(rc * rc)), 1.0e-14)) + n_par * math.log(float(t_c.size))
            if bic_f < best_bic_f:
                best_bic_f = bic_f
                best_f_pack = (kh, c_f, A_f, rf, w_rob)

        if best_f_pack is not None:
            kh, c_f, A_f, rf, w_rob = best_f_pack

            def _ev_f(ph_q: np.ndarray | float) -> np.ndarray:
                pa = np.asarray(ph_q, dtype=np.float64)
                out = np.full(pa.shape, float(c_f[0]), dtype=np.float64)
                for k in range(1, kh + 1):
                    ang = 2.0 * np.pi * k * pa
                    out = out + float(c_f[2 * k - 1]) * np.cos(ang) + float(c_f[2 * k]) * np.sin(ang)
                return out

            def _d2_f(ph_v: float) -> tuple[float, np.ndarray]:
                d2 = 0.0
                g_c = np.zeros(2 * kh + 1, dtype=np.float64)
                for k in range(1, kh + 1):
                    om = 2.0 * np.pi * k
                    ang = om * ph_v
                    d2 += -(om * om) * (float(c_f[2 * k - 1]) * math.cos(ang) + float(c_f[2 * k]) * math.sin(ang))
                    g_c[2 * k - 1] = -om * math.sin(ang)
                    g_c[2 * k] = om * math.cos(ang)
                return d2, g_c

            p_lo_s = float(phi_l[0]) + 0.03 * pspan
            p_hi_s = float(phi_l[-1]) - 0.03 * pspan
            if t_init_ok:
                p_in = (float(t_init) - t_med_l) / P_loc
                p_lo_s = max(p_lo_s, p_in - max(0.28, 0.25 * pspan))
                p_hi_s = min(p_hi_s, p_in + max(0.28, 0.25 * pspan))
            if p_hi_s > p_lo_s + 0.01:
                pg = np.linspace(p_lo_s, p_hi_s, 600)
                p0 = float(pg[int(np.argmax(_ev_f(pg)))])
                res_s = minimize_scalar(
                    lambda x: -float(_ev_f(x)),
                    bounds=(max(p_lo_s, p0 - 0.06 * pspan), min(p_hi_s, p0 + 0.06 * pspan)),
                    method="bounded",
                )
                if res_s.success:
                    p_pk = float(res_s.x)
                    d2_v, g_c = _d2_f(p_pk)
                    if d2_v < -1.0e-7:
                        std_r = rf / np.maximum(e_c, 1.0e-6)
                        sc_r = _robust_sigma(std_r, floor=0.5)
                        dof = max(int(np.sum(w_rob > 0.25)) - (2 * kh + 1), 1)
                        chi2_red = max(sc_r * sc_r, float(np.sum(w_rob * std_r * std_r) / dof) * 0.5)
                        s2 = max(1.0, chi2_red)
                        try:
                            cov_c = np.linalg.inv(A_f) * s2
                        except np.linalg.LinAlgError:
                            cov_c = np.linalg.pinv(A_f) * s2
                        dp_dc = -g_c / d2_v
                        p_err = math.sqrt(max(float(dp_dc @ cov_c @ dp_dc), 0.0))
                        t_est = t_med_l + p_pk * P_loc
                        t_err_raw = max(p_err * P_loc, MIN_TIME_ERR_DAYS)
                        raw_resid = rf
                        vals_g = _ev_f(pg)
                        depth_est = max(float(np.max(vals_g) - np.min(vals_g)), 1.0e-4)
                        sub_model = f"local_fourier_k{kh}"
                        n_eff_params = float(2 * kh + 1)

    # Branch 2: Partial-cycle or period-free single pulse -> GCV-selected Huber-IRLS Penalized Cubic B-spline
    if t_est is None and t_c.size >= 8:
        u = (t_c - t_c[0]) / span
        n_int = int(np.clip(t_c.size // 4, 5, 18))
        knots_in = np.linspace(0.0, 1.0, n_int + 1)
        k_deg = 3
        t_ext = np.concatenate([np.zeros(k_deg), knots_in, np.ones(k_deg)])
        B = BSpline.design_matrix(np.clip(u, 0.0, 1.0), t_ext, k_deg).toarray()
        m_bs = B.shape[1]
        q_g = np.linspace(0.0, 1.0, 120)
        eye_m = np.eye(m_bs, dtype=np.float64)
        Bdd = np.column_stack([BSpline(t_ext, eye_m[j], k_deg).derivative(2)(q_g) for j in range(m_bs)])
        P_mat = (Bdd.T @ Bdd) / float(q_g.size)
        w_base = 1.0 / np.maximum(e_c * e_c, 1.0e-12)

        def _select_gcv(w_vec: np.ndarray):
            BtW = B.T * w_vec[None, :]
            BtWB = BtW @ B
            BtWz = BtW @ z_c
            tr_b = max(float(np.trace(BtWB)), 1.0e-12)
            tr_p = max(float(np.trace(P_mat)), 1.0e-12)
            b_gcv = float("inf")
            b_pack = None
            for f_lam in (3.0e-6, 1.5e-5, 6.0e-5, 2.5e-4, 1.0e-3, 5.0e-3, 2.5e-2):
                lam = f_lam * (tr_b / tr_p)
                A = BtWB + lam * P_mat + 1.0e-10 * eye_m
                try:
                    A_inv = np.linalg.inv(A)
                except np.linalg.LinAlgError:
                    continue
                c_b = A_inv @ BtWz
                df_b = float(np.trace(A_inv @ BtWB))
                if df_b >= t_c.size - 1.5:
                    continue
                r_b = z_c - B @ c_b
                rss = float(np.sum(w_vec * r_b * r_b))
                gcv = rss / max((1.0 - df_b / float(t_c.size)) ** 2, 1.0e-6)
                if gcv < b_gcv:
                    b_gcv = gcv
                    b_pack = (c_b, A_inv, df_b, r_b)
            return b_pack

        w_rob = np.ones_like(z_c)
        pack_bs = None
        for _ in range(2):
            pack_bs = _select_gcv(w_base * w_rob)
            if pack_bs is None:
                break
            r_tmp = pack_bs[3]
            sc_tmp = _robust_sigma(r_tmp / np.maximum(e_c, 1.0e-6), floor=0.5)
            w_rob = _huber_weights(r_tmp / np.maximum(e_c, 1.0e-6), max(sc_tmp, 1.0), k=1.5)

        if pack_bs is not None:
            c_b, A_inv, df_b, r_b = pack_bs
            bs = BSpline(t_ext, c_b, k_deg)
            u_lo_s, u_hi_s = 0.04, 0.96
            if t_init_ok:
                u_in = (float(t_init) - float(t_c[0])) / span
                u_lo_s = max(u_lo_s, u_in - 0.30)
                u_hi_s = min(u_hi_s, u_in + 0.30)
            if u_hi_s > u_lo_s + 0.02:
                ug = np.linspace(u_lo_s, u_hi_s, 600)
                u0 = float(ug[int(np.argmax(bs(ug)))])
                res_s = minimize_scalar(
                    lambda x: -float(bs(x)),
                    bounds=(max(0.01, u0 - 0.08), min(0.99, u0 + 0.08)),
                    method="bounded",
                )
                if res_s.success:
                    u_pk = float(res_s.x)
                    d2_v = float(bs.derivative(2)(u_pk))
                    if d2_v < -1.0e-6:
                        grad_c = np.array([float(BSpline(t_ext, eye_m[j], k_deg).derivative(1)(u_pk)) for j in range(m_bs)], dtype=np.float64)
                        std_r = r_b / np.maximum(e_c, 1.0e-6)
                        sc_r = _robust_sigma(std_r, floor=0.5)
                        dof = max(float(np.sum(w_rob > 0.25)) - df_b, 1.0)
                        chi2_red = max(sc_r * sc_r, float(np.sum(w_rob * std_r * std_r) / dof) * 0.5)
                        s2 = max(1.0, chi2_red)
                        cov_c = A_inv * s2
                        du_dc = -grad_c / d2_v
                        u_err = math.sqrt(max(float(du_dc @ cov_c @ du_dc), 0.0))
                        t_est = float(t_c[0]) + u_pk * span
                        t_err_raw = max(u_err * span, MIN_TIME_ERR_DAYS)
                        raw_resid = r_b
                        vals_g = bs(ug)
                        depth_est = max(float(np.max(vals_g) - np.min(vals_g)), 1.0e-4)
                        sub_model = "gcv_pspline"
                        n_eff_params = df_b

    # Branch 3: Tiny-sample fallback (t_c.size < 8 or non-concave spline) -> dual-width pulse
    if t_est is None:
        t_ref = float(np.median(t_c))
        dt_c = t_c - t_ref
        t0_guess = float(t_init - t_ref) if t_init_ok else float(dt_c[int(np.argmax(z_c))])
        m0_guess = float(np.percentile(z_c, 10))
        amp_guess = max(float(np.percentile(z_c, 98) - m0_guess), 1.0e-4)
        d_min = max(0.01 * span, _typical_cadence(t_c) * 0.4, 1.0e-5)
        d_max = max(0.95 * span, d_min * 4.0)
        lb = [float(dt_c[0]), m0_guess - 2.0 * amp_guess, 0.1 * amp_guess, math.log(d_min), math.log(d_min), math.log(1.1)]
        ub = [float(dt_c[-1]), m0_guess + 2.0 * amp_guess, 3.5 * amp_guess, math.log(d_max), math.log(d_max), math.log(4.5)]
        p0 = np.clip(
            np.array([t0_guess, m0_guess, amp_guess, math.log(0.12 * span), math.log(0.32 * span), math.log(2.0)]),
            np.asarray(lb) + 1.0e-9,
            np.asarray(ub) - 1.0e-9,
        )
        inv_e = 1.0 / np.maximum(e_c, 1.0e-6)
        res = least_squares(
            lambda p: (_skewed_pulse_eval(dt_c, p) - z_c) * inv_e,
            p0,
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=350,
        )
        p_opt = res.x
        t_est = t_ref + float(p_opt[0])
        raw_resid = z_c - _skewed_pulse_eval(dt_c, p_opt)
        std_r = raw_resid * inv_e
        scale_r = _robust_sigma(std_r, floor=0.5)
        w_rob = _huber_weights(std_r, max(scale_r, 1.0), k=1.5)
        dof = max(int(np.sum(w_rob > 0.25)) - p_opt.size, 1)
        chi2_red = max(scale_r * scale_r, float(np.sum(w_rob * std_r * std_r) / dof) * 0.5)
        J = res.jac
        jtj = J.T @ (J * w_rob[:, None]) + np.diag([1.0e-14] + [1.0e-10] * (p_opt.size - 1))
        try:
            cov = np.linalg.inv(jtj) * max(1.0, chi2_red)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(jtj) * max(1.0, chi2_red)
        t_err_raw = max(math.sqrt(max(float(cov[0, 0]), 0.0)), MIN_TIME_ERR_DAYS)
        depth_est = float(p_opt[2])
        sub_model = "skewed_pulse_fallback"

    _, asym, comp, fwhm_p = _estimate_morphology_metrics(t_c, z_c, float(t_est), period=period)
    beta = compute_red_noise_beta(t_c, raw_resid, timescale_days=max(0.5 * fwhm_p, 0.05 * span))
    t_err = max(t_err_raw * beta, MIN_TIME_ERR_DAYS)
    noise = max(_robust_sigma(raw_resid), float(np.median(e_c)), 1.0e-5)
    snr = float(depth_est / noise * math.sqrt(max(t_c.size, 1)))
    extra = ["outliers_clipped"] if n_clipped > 0 else []
    return TimingEstimate(
        t_bjd=float(t_est),
        t_err=float(t_err),
        t_err_raw=float(t_err_raw),
        red_noise_beta=float(beta),
        method="asymmetric_pulsator",
        kind=kind,
        depth_or_amp=float(depth_est),
        snr=snr,
        n_points=int(t_c.size),
        asymmetry_index=asym,
        completeness_frac=comp,
        quality_flags=_common_quality_flags(t_c, float(t_est), snr, comp, beta, extra=extra, half_width=0.5 * fwhm_p),
        diagnostics={"sub_model": sub_model, "n_eff_params": float(n_eff_params), "chi2_red": float(chi2_red)},
    )


def prewhiten_secondary_modes(
    t: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yerr: Sequence[float] | np.ndarray | None,
    f0: float,
    max_modes: int = 3,
    snr_thresh: float = 5.0,
    *,
    max_harmonics: int = 6,
    include_combinations: bool = True,
    f_min: float | None = None,
    f_max: float | None = None,
) -> PrewhitenedLightCurve:
    """Iteratively detect and subtract non-harmonic secondary pulsation modes (e.g. double-mode HADS/RRab).

    Preserves the primary frequency f0, all of its harmonics k*f0, AND narrow sideband notches
    around k*f0 so genuine O-C timing variations are NEVER removed, while stripping beating
    overtone modes (e.g. AE UMa F1 = 15.0314 d^-1 + F1 +/- F0 combinations) to unlock
    up to ~18x timing precision gains.
    """
    from astropy.timeseries import LombScargle

    t_in = np.asarray(t, dtype=np.float64).reshape(-1)
    y_in = np.asarray(y, dtype=np.float64).reshape(-1)
    if t_in.size != y_in.size:
        raise ValueError("t and y must have identical lengths.")
    if not math.isfinite(f0) or float(f0) <= 0.0:
        raise ValueError("f0 must be a finite positive frequency (cycles/day).")

    valid = np.isfinite(t_in) & np.isfinite(y_in)
    if yerr is None:
        e_in = np.full(t_in.shape, np.nan, dtype=np.float64)
    else:
        e_in = np.asarray(yerr, dtype=np.float64).reshape(-1)
        if e_in.size != t_in.size:
            raise ValueError("yerr must match t length.")

    n_valid = int(np.sum(valid))
    if n_valid < 16 or max_modes <= 0:
        return PrewhitenedLightCurve(
            times=t_in.copy(),
            mags_clean=y_in.copy(),
            removed_model=np.zeros_like(y_in),
            primary_freq=float(f0),
            detected_modes=(),
            rms_before=float(_robust_sigma(y_in[valid])) if n_valid >= 2 else 0.0,
            rms_after=float(_robust_sigma(y_in[valid])) if n_valid >= 2 else 0.0,
            snr_modes=(),
            n_modes_removed=0,
        )

    tv = t_in[valid]
    yv = y_in[valid]
    ev = e_in[valid].copy()
    bad_e = (~np.isfinite(ev)) | (ev <= 0.0)
    if np.all(bad_e):
        ev = np.full_like(yv, max(_robust_sigma(np.diff(yv[np.argsort(tv)])) / math.sqrt(2.0), 1.0e-4))
    elif np.any(bad_e):
        ev[bad_e] = float(np.median(ev[~bad_e]))
    ev = np.maximum(ev, 1.0e-6)
    w = 1.0 / (ev * ev)

    t_mean = float(np.mean(tv))
    dt = tv - t_mean
    span = max(float(np.ptp(tv)), 1.0e-5)
    dt_med = _typical_cadence(tv)
    f0_val = float(f0)
    f_nyq = 0.48 / max(dt_med, 1.0e-6)
    df_ray = 1.0 / span

    # Select optimal number of primary harmonics (1..max_harmonics) via BIC
    k_cap = max(1, min(int(max_harmonics), int(f_nyq / f0_val), (n_valid - 4) // 5))

    def _harm_design(freqs_list: Sequence[float]) -> np.ndarray:
        cols = [np.ones(n_valid, dtype=np.float64)]
        for fr in freqs_list:
            ang = (2.0 * np.pi * float(fr)) * dt
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
        return np.column_stack(cols)

    def _fit_wls(freqs_list: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = _harm_design(freqs_list)
        A = X.T @ (X * w[:, None]) + 1.0e-12 * np.eye(X.shape[1])
        try:
            c = np.linalg.solve(A, X.T @ (yv * w))
            cov = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            c, *_ = np.linalg.lstsq(A, X.T @ (yv * w), rcond=None)
            cov = np.linalg.pinv(A)
        res = yv - X @ c
        return c, cov, res

    best_k = 1
    best_bic = float("inf")
    best_res = yv - float(np.median(yv))
    for kh in range(1, k_cap + 1):
        p_freqs = [float(k) * f0_val for k in range(1, kh + 1)]
        _, _, res_h = _fit_wls(p_freqs)
        rms_h = max(_robust_sigma(res_h, floor=1.0e-6), 1.0e-6)
        rc = np.clip(res_h, -4.0 * rms_h, 4.0 * rms_h)
        bic_h = float(n_valid) * math.log(max(float(np.mean(rc * rc)), 1.0e-14)) + (2 * kh + 1) * math.log(float(n_valid))
        if bic_h < best_bic:
            best_bic = bic_h
            best_k = kh
            best_res = res_h

    pri_freqs = [float(k) * f0_val for k in range(1, best_k + 1)]
    rms_before = float(_robust_sigma(best_res, floor=1.0e-6))

    f_lo = float(f_min) if (f_min is not None and f_min > 0.0) else max(2.5 * df_ray, 0.25 * f0_val)
    f_hi = float(f_max) if (f_max is not None and f_max > f_lo) else min(f_nyq, max(4.5 * f0_val, f0_val + 15.0))
    if f_hi <= f_lo + df_ray:
        return PrewhitenedLightCurve(
            times=t_in.copy(),
            mags_clean=y_in.copy(),
            removed_model=np.zeros_like(y_in),
            primary_freq=f0_val,
            detected_modes=(),
            rms_before=rms_before,
            rms_after=rms_before,
            snr_modes=(),
            n_modes_removed=0,
        )

    n_grid = int(np.clip(5.0 * span * (f_hi - f_lo), 400, 18000))
    f_grid = np.linspace(f_lo, f_hi, n_grid)
    notch_half = max(2.5 * df_ray, 0.015 * f0_val)

    # Mask out all primary harmonics k*f0 (preserving O-C sidebands around primary harmonics!)
    allowed_base = np.ones(f_grid.size, dtype=bool)
    max_notch_k = int(math.ceil(f_hi / f0_val)) + 1
    for k in range(1, max_notch_k + 1):
        allowed_base &= np.abs(f_grid - float(k) * f0_val) >= notch_half

    def _is_notched(fr: float) -> bool:
        if fr <= f_lo or fr >= f_hi:
            return True
        k_near = max(1, int(round(fr / f0_val)))
        return abs(fr - float(k_near) * f0_val) < notch_half

    sec_freqs: list[float] = []
    comb_freqs: list[float] = []
    mode_records: list[dict[str, float]] = []
    snr_list: list[float] = []
    cur_res = best_res.copy()
    allowed = allowed_base.copy()

    for _ in range(int(max_modes)):
        if not np.any(allowed):
            break
        ls = LombScargle(dt, cur_res, dy=ev)
        pw = np.nan_to_num(ls.power(f_grid), nan=0.0, posinf=0.0, neginf=0.0)
        amp_spec = np.sqrt(np.maximum(pw, 0.0))
        cand_amp = np.where(allowed, amp_spec, -1.0)
        idx_pk = int(np.argmax(cand_amp))
        if cand_amp[idx_pk] <= 0.0:
            break
        f_pk = float(f_grid[idx_pk])

        # Local noise floor in amplitude spectrum around f_pk (Breger+ 1993, excluding narrow peak core)
        loc_mask = allowed & (np.abs(f_grid - f_pk) <= max(25.0 * df_ray, 0.30 * (f_hi - f_lo))) & (np.abs(f_grid - f_pk) >= 2.0 * df_ray)
        if int(np.sum(loc_mask)) < 25:
            loc_mask = allowed & (np.abs(f_grid - f_pk) >= 2.0 * df_ray)
        noise_med = float(np.median(amp_spec[loc_mask])) if np.any(loc_mask) else 1.0e-12
        # For Rayleigh-distributed white-noise amplitude spectrum, median = 0.939 * mean
        snr_pk = float(amp_spec[idx_pk] / max(noise_med / 0.9394, 1.0e-12))
        if snr_pk < float(snr_thresh):
            break

        # Sub-grid Brent polish of peak frequency
        df_step = (f_hi - f_lo) / max(f_grid.size - 1, 1)
        res_b = minimize_scalar(
            lambda fr: -float(ls.power(fr)),
            bounds=(max(f_lo, f_pk - 2.0 * df_step), min(f_hi, f_pk + 2.0 * df_step)),
            method="bounded",
        )
        if res_b.success and not _is_notched(float(res_b.x)):
            f_pk = float(res_b.x)

        sec_freqs.append(f_pk)
        allowed &= np.abs(f_grid - f_pk) >= max(2.5 * df_ray, 0.01 * f_pk)

        # Screen physical combination & harmonic terms of the detected secondary mode
        if include_combinations:
            cand_combs = [f0_val + f_pk, abs(f_pk - f0_val), 2.0 * f0_val + f_pk, abs(2.0 * f0_val - f_pk), 2.0 * f_pk]
            for fc in cand_combs:
                if _is_notched(fc):
                    continue
                if any(abs(fc - ex) < 2.0 * df_ray for ex in (sec_freqs + comb_freqs)):
                    continue
                # Quick single-mode amplitude significance test on current residuals
                ang_c = (2.0 * np.pi * fc) * dt
                Xc = np.column_stack([np.ones(n_valid), np.cos(ang_c), np.sin(ang_c)])
                try:
                    Ac = Xc.T @ (Xc * w[:, None]) + 1.0e-12 * np.eye(3)
                    cc = np.linalg.solve(Ac, Xc.T @ (cur_res * w))
                    rc_c = cur_res - Xc @ cc
                    s2_c = max(1.0, float(np.sum(w * rc_c * rc_c) / max(n_valid - 3, 1)))
                    cov_c = np.linalg.inv(Ac) * s2_c
                    a_c = math.hypot(float(cc[1]), float(cc[2]))
                    a_err = math.sqrt(max(float(cov_c[1, 1] + cov_c[2, 2]), 1.0e-18))
                    if a_c / a_err >= 3.2:
                        comb_freqs.append(fc)
                except Exception:
                    continue

        all_f = pri_freqs + sec_freqs + comb_freqs
        c_all, _, cur_res = _fit_wls(all_f)
        idx_s = len(pri_freqs) + len(sec_freqs) - 1
        amp_s = math.hypot(float(c_all[1 + 2 * idx_s]), float(c_all[2 + 2 * idx_s]))
        mode_records.append({"freq": float(f_pk), "period": 1.0 / float(f_pk), "amplitude": float(amp_s), "snr": float(snr_pk)})
        snr_list.append(float(snr_pk))

    if not sec_freqs:
        return PrewhitenedLightCurve(
            times=t_in.copy(),
            mags_clean=y_in.copy(),
            removed_model=np.zeros_like(y_in),
            primary_freq=f0_val,
            detected_modes=(),
            rms_before=rms_before,
            rms_after=rms_before,
            snr_modes=(),
            n_modes_removed=0,
        )

    # Joint nonlinear polish of the detected secondary frequencies (keeping primary harmonics free!)
    n_sec = len(sec_freqs)
    if n_sec >= 1 and n_valid >= 20:
        inv_ev = 1.0 / ev

        def _joint_resid(f_vec: np.ndarray) -> np.ndarray:
            fs = [float(v) for v in f_vec]
            # Rebuild combinations tied to polished secondary frequencies if included
            f_all_p = list(pri_freqs) + fs + comb_freqs
            X_p = _harm_design(f_all_p)
            A_p = X_p.T @ (X_p * w[:, None]) + 1.0e-12 * np.eye(X_p.shape[1])
            try:
                c_p = np.linalg.solve(A_p, X_p.T @ (yv * w))
            except np.linalg.LinAlgError:
                c_p, *_ = np.linalg.lstsq(A_p, X_p.T @ (yv * w), rcond=None)
            return (X_p @ c_p - yv) * inv_ev

        f0_vec = np.asarray(sec_freqs, dtype=np.float64)
        lb_f = np.maximum(f_lo, f0_vec - 1.5 * df_ray)
        ub_f = np.minimum(f_hi, f0_vec + 1.5 * df_ray)
        try:
            res_p = least_squares(_joint_resid, f0_vec, bounds=(lb_f, ub_f), method="trf", ftol=1.0e-6, xtol=1.0e-6, max_nfev=45)
            if np.all(np.isfinite(res_p.x)):
                sec_freqs = [float(v) for v in res_p.x]
        except Exception:
            pass

    all_final_freqs = pri_freqs + sec_freqs + comb_freqs
    X_fin = _harm_design(all_final_freqs)
    c_fin, _, res_fin = _fit_wls(all_final_freqs)

    # Subtract ONLY secondary + combination columns, keeping const + primary harmonics + O-C intact!
    start_col = 1 + 2 * len(pri_freqs)
    removed_v = X_fin[:, start_col:] @ c_fin[start_col:]
    removed_full = np.zeros_like(y_in, dtype=np.float64)
    removed_full[valid] = removed_v
    mags_clean = y_in - removed_full
    rms_after = float(_robust_sigma(res_fin, floor=1.0e-6))

    # Update polished frequencies & amplitudes in mode_records
    final_records: list[dict[str, float]] = []
    for i, rec in enumerate(mode_records):
        col_i = 1 + 2 * (len(pri_freqs) + i)
        amp_f = math.hypot(float(c_fin[col_i]), float(c_fin[col_i + 1]))
        fr_f = float(sec_freqs[i])
        final_records.append({"freq": fr_f, "period": 1.0 / fr_f, "amplitude": amp_f, "snr": float(rec["snr"])})

    return PrewhitenedLightCurve(
        times=t_in.copy(),
        mags_clean=mags_clean,
        removed_model=removed_full,
        primary_freq=f0_val,
        detected_modes=tuple(final_records),
        rms_before=rms_before,
        rms_after=rms_after,
        snr_modes=tuple(snr_list),
        n_modes_removed=len(sec_freqs) + len(comb_freqs),
    )


# ---------------------------------------------------------------------------
# Method (g): CAst v2 Hybrid Adaptive Ensemble / Selector
# ---------------------------------------------------------------------------


def estimate_hybrid_cast_v2(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    template: MasterTemplate | None = None,
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    target_phase_offset: float = 0.0,
) -> TimingEstimate:
    """Adaptive morphology/cadence selector + Mikulasek/template fusion with calibrated errors."""
    t_all, y_all, e_all, b_all = _sanitize_inputs(times, mags, mag_errs, bands=bands)
    t, y, e, b = _slice_window(t_all, y_all, e_all, b_all, t_init, window_half_width)
    if t.size < 4:
        raise ValueError("Need at least 4 valid points for hybrid_cast_v2.")

    P = float(template.period) if template is not None else (float(period) if period else None)
    span = float(t[-1] - t[0])
    is_sparse = (P is not None) and (span > 1.35 * P)

    # 1. Sparse / multi-cycle survey chunk routing
    if is_sparse and template is not None:
        is_asym_puls = (str(kind).lower() == "maximum") and (abs(template.asymmetry_index) >= 0.18)
        if is_asym_puls:
            est = estimate_asymmetric_pulsator(
                t, y, e, template=template, kind=kind, is_magnitude=is_magnitude, period=P, t_init=t_init, bands=b
            )
            route = "sparse_asymmetric_pulsator"
        else:
            est = estimate_template_phase_shift(
                t,
                y,
                e,
                template=template,
                kind=kind,
                is_magnitude=is_magnitude,
                period=P,
                t_init=t_init,
                bands=b,
                target_phase_offset=target_phase_offset,
                allow_scale=True,
                allow_linear_trend=False,
            )
            route = "sparse_template_phase_shift"
        return TimingEstimate(
            t_bjd=est.t_bjd,
            t_err=est.t_err,
            t_err_raw=est.t_err_raw,
            red_noise_beta=est.red_noise_beta,
            method="hybrid_cast_v2",
            kind=kind,
            depth_or_amp=est.depth_or_amp,
            snr=est.snr,
            n_points=est.n_points,
            asymmetry_index=est.asymmetry_index,
            completeness_frac=est.completeness_frac,
            quality_flags=est.quality_flags,
            diagnostics={**est.diagnostics, "route": route},
        )

    # 2. Dense single-event classification
    sign = _extremum_sign(kind, is_magnitude)
    inliers = _clip_local_outliers(t, y, e, sigma_clip=4.0)
    t_c, y_c, e_c = t[inliers], y[inliers], e[inliers]
    z_c = sign * (y_c - float(np.median(y_c)))
    t0_rough = float(t_init) if (t_init is not None and t_c[0] <= t_init <= t_c[-1]) else float(t_c[int(np.argmax(z_c))])
    _, local_asym, comp_est, _ = _estimate_morphology_metrics(t_c, z_c, t0_rough, period=P)
    eff_asym = float(template.asymmetry_index) if template is not None else local_asym

    # 2a. Asymmetric pulsator branch (RRab, HADS, Cepheid, Mira)
    if str(kind).lower() == "maximum" and eff_asym >= 0.16:
        est = estimate_asymmetric_pulsator(
            t, y, e, template=template, kind=kind, is_magnitude=is_magnitude, period=P, t_init=t_init, bands=b
        )
        return TimingEstimate(
            t_bjd=est.t_bjd,
            t_err=est.t_err,
            t_err_raw=est.t_err_raw,
            red_noise_beta=est.red_noise_beta,
            method="hybrid_cast_v2",
            kind=kind,
            depth_or_amp=est.depth_or_amp,
            snr=est.snr,
            n_points=est.n_points,
            asymmetry_index=est.asymmetry_index,
            completeness_frac=est.completeness_frac,
            quality_flags=est.quality_flags,
            diagnostics={**est.diagnostics, "route": "dense_asymmetric_pulsator"},
        )

    # 2b. Partial / truncated eclipse with MasterTemplate: Pribulla regularized template locks shape & eliminates width/t0 bias!
    if template is not None and comp_est < 0.68:
        est = estimate_template_phase_shift(
            t,
            y,
            e,
            template=template,
            kind=kind,
            is_magnitude=is_magnitude,
            period=P,
            t_init=t_init,
            bands=b,
            target_phase_offset=target_phase_offset,
            allow_scale=True,
            allow_linear_trend="auto",
        )
        flags = tuple(sorted(set(est.quality_flags) | {"partial_coverage"}))
        return TimingEstimate(
            t_bjd=est.t_bjd,
            t_err=est.t_err,
            t_err_raw=est.t_err_raw,
            red_noise_beta=est.red_noise_beta,
            method="hybrid_cast_v2",
            kind=kind,
            depth_or_amp=est.depth_or_amp,
            snr=est.snr,
            n_points=est.n_points,
            asymmetry_index=est.asymmetry_index,
            completeness_frac=min(est.completeness_frac, comp_est),
            quality_flags=flags,
            diagnostics={**est.diagnostics, "route": "partial_eclipse_template"},
        )

    # 2c. Full dense eclipse / transit / symmetric extremum: Mikulasek (+ O'Connell-aware template fusion)
    noise_pr = (
        (template.noise_f_red, min(template.noise_tau_days, 0.35 * P) if P else template.noise_tau_days, template.residual_rms)
        if (template is not None and template.noise_f_red > 0.05)
        else None
    )
    est_mik: TimingEstimate | None = None
    if t.size >= 6:
        try:
            est_mik = estimate_mikulasek(
                t, y, e, kind=kind, is_magnitude=is_magnitude, period=P, t_init=t_init, noise_prior=noise_pr
            )
        except Exception:
            est_mik = None

    est_tpl: TimingEstimate | None = None
    if template is not None:
        try:
            est_tpl = estimate_template_phase_shift(
                t,
                y,
                e,
                template=template,
                kind=kind,
                is_magnitude=is_magnitude,
                period=P,
                t_init=est_mik.t_bjd if est_mik is not None else t_init,
                bands=b,
                target_phase_offset=target_phase_offset,
                allow_scale=True,
                allow_linear_trend="auto",
            )
        except Exception:
            est_tpl = None

    # Also propagate template-level full-light-curve AR(1) correlation into Mikulasek error when
    # single-eclipse window is short (< 120 pts) so CV flickering / EW spot noise isn't underestimated!
    if est_mik is not None and est_tpl is not None and template is not None and template.noise_f_red > 0.08:
        if est_mik.red_noise_beta < est_tpl.red_noise_beta * 0.85 and t_c.size < 160:
            eff_beta_m = max(est_mik.red_noise_beta, 0.90 * est_tpl.red_noise_beta)
            est_mik = TimingEstimate(
                t_bjd=est_mik.t_bjd,
                t_err=max(est_mik.t_err_raw * eff_beta_m, est_mik.t_err),
                t_err_raw=est_mik.t_err_raw,
                red_noise_beta=float(eff_beta_m),
                method=est_mik.method,
                kind=est_mik.kind,
                depth_or_amp=est_mik.depth_or_amp,
                snr=est_mik.snr,
                n_points=est_mik.n_points,
                asymmetry_index=est_mik.asymmetry_index,
                completeness_frac=est_mik.completeness_frac,
                quality_flags=est_mik.quality_flags,
                diagnostics=est_mik.diagnostics,
            )

    if est_mik is not None and est_tpl is not None:
        diff = abs(est_mik.t_bjd - est_tpl.t_bjd)
        comb_err = math.hypot(est_mik.t_err, est_tpl.t_err)
        mik_chi2 = float(est_mik.diagnostics.get("chi2_red", 1.5))
        tpl_chi2 = float(est_tpl.diagnostics.get("chi2_red", 1.5))
        mik_fb = ("fit_fallback" in est_mik.quality_flags) or (
            ("boundary_clipped" in est_mik.quality_flags)
            and ("boundary_clipped" not in est_tpl.quality_flags)
            and (est_tpl.completeness_frac >= 0.70)
            and (tpl_chi2 <= mik_chi2 * 1.10)
        )
        tpl_bad_lock = ("boundary_clipped" in est_tpl.quality_flags) and (
            ("boundary_clipped" not in est_mik.quality_flags)
            and ("fit_fallback" not in est_mik.quality_flags)
            and (est_mik.completeness_frac >= 0.70)
            and (mik_chi2 <= tpl_chi2 * 1.10)
        )
        oc_sig = float(est_mik.diagnostics.get("oconnell_c1_sigma", 0.0))
        oc_amp = float(est_mik.diagnostics.get("oconnell_amp", 0.0))
        has_harm_base = bool(est_mik.diagnostics.get("harmonic_baseline", False))
        # P2: Spotted contact EW binaries have broad continuous eclipses (duty >= 0.16) with excess
        # multi-season spot scatter in the static master template; route directly to per-eclipse
        # Mikulasek so sharper Pass-2 static templates never pull EW minima via absorbed O'Connell waves!
        e_med_win = max(float(np.median(e_c)), 1.0e-5)
        spotted_ew_detected = (
            (comp_est >= 0.65)
            and (not mik_fb)
            and (est_mik.snr >= 10.0)
            and (est_mik.depth_or_amp >= 0.08)
            and (template is not None)
            and (template.duty_cycle >= 0.16)
            and (template.residual_rms > 1.8 * e_med_win)
            and (P is not None and est_mik.t_err <= 0.02 * float(P))
        )
        oconnell_detected = (comp_est >= 0.65) and (est_mik.depth_or_amp >= 0.08) and (
            ((oc_sig >= 2.0) and (oc_amp >= 0.010))
            or ((oc_amp >= 0.018) and (mik_chi2 <= tpl_chi2 * 1.25))
            or spotted_ew_detected
        )

        if mik_fb:
            chosen = est_tpl
            route = "template_after_mik_fallback"
        elif tpl_bad_lock:
            chosen = est_mik
            route = "mikulasek_after_tpl_boundary"
        elif spotted_ew_detected or (oconnell_detected and mik_chi2 <= tpl_chi2 * 1.25):
            # H3/P2: Bypass static template pull when drifting O'Connell spot asymmetry / spotted EW is detected!
            chosen = est_mik
            route = "mikulasek_oconnell_decoupled"
        elif diff <= 2.5 * comb_err:
            w_m = 1.0 / max(est_mik.t_err ** 2, 1.0e-14)
            w_t = 1.0 / max(est_tpl.t_err ** 2, 1.0e-14)
            w_sum = w_m + w_t
            t_fused = (w_m * est_mik.t_bjd + w_t * est_tpl.t_bjd) / w_sum
            err_base = max((w_m * est_mik.t_err + w_t * est_tpl.t_err) / w_sum, 0.85 * max(est_mik.t_err, est_tpl.t_err))
            err_fused = math.hypot(err_base, 0.35 * diff)
            err_raw_fused = (w_m * est_mik.t_err_raw + w_t * est_tpl.t_err_raw) / w_sum
            beta_fused = max(est_mik.red_noise_beta, est_tpl.red_noise_beta)
            flags = tuple(sorted(set(est_mik.quality_flags) | set(est_tpl.quality_flags)))
            return TimingEstimate(
                t_bjd=float(t_fused),
                t_err=float(err_fused),
                t_err_raw=float(err_raw_fused),
                red_noise_beta=float(beta_fused),
                method="hybrid_cast_v2",
                kind=kind,
                depth_or_amp=max(est_mik.depth_or_amp, est_tpl.depth_or_amp),
                snr=max(est_mik.snr, est_tpl.snr),
                n_points=max(est_mik.n_points, est_tpl.n_points),
                asymmetry_index=est_mik.asymmetry_index,
                completeness_frac=min(est_mik.completeness_frac, est_tpl.completeness_frac),
                quality_flags=flags,
                diagnostics={
                    "route": "mikulasek_template_fusion",
                    "t_mikulasek": est_mik.t_bjd,
                    "t_template": est_tpl.t_bjd,
                    "discrepancy_days": diff,
                    "mik_chi2_red": mik_chi2,
                    "tpl_chi2_red": tpl_chi2,
                },
            )
        else:
            if abs(mik_chi2 - tpl_chi2) <= 0.05 * max(min(mik_chi2, tpl_chi2), 1.0):
                chosen = est_tpl if est_tpl.t_err < est_mik.t_err * 0.85 else est_mik
            else:
                chosen = est_mik if mik_chi2 < tpl_chi2 * 1.05 else est_tpl
            route = "mikulasek_selected_over_template" if chosen is est_mik else "template_selected_over_mikulasek"
            err_cons = math.hypot(chosen.t_err, 0.5 * diff)
            flags = tuple(sorted(set(chosen.quality_flags) | {"method_discrepancy"}))
            return TimingEstimate(
                t_bjd=chosen.t_bjd,
                t_err=float(err_cons),
                t_err_raw=chosen.t_err_raw,
                red_noise_beta=chosen.red_noise_beta,
                method="hybrid_cast_v2",
                kind=kind,
                depth_or_amp=chosen.depth_or_amp,
                snr=chosen.snr,
                n_points=chosen.n_points,
                asymmetry_index=chosen.asymmetry_index,
                completeness_frac=chosen.completeness_frac,
                quality_flags=flags,
                diagnostics={
                    **chosen.diagnostics,
                    "route": route,
                    "t_mikulasek": est_mik.t_bjd,
                    "t_template": est_tpl.t_bjd,
                    "discrepancy_days": diff,
                },
            )

        return TimingEstimate(
            t_bjd=chosen.t_bjd,
            t_err=chosen.t_err,
            t_err_raw=chosen.t_err_raw,
            red_noise_beta=chosen.red_noise_beta,
            method="hybrid_cast_v2",
            kind=kind,
            depth_or_amp=chosen.depth_or_amp,
            snr=chosen.snr,
            n_points=chosen.n_points,
            asymmetry_index=chosen.asymmetry_index,
            completeness_frac=chosen.completeness_frac,
            quality_flags=chosen.quality_flags,
            diagnostics={**chosen.diagnostics, "route": route},
        )

    sole = est_mik if est_mik is not None else est_tpl
    if sole is None:
        sole = estimate_adaptive_poly(t, y, e, kind=kind, is_magnitude=is_magnitude, period=P, t_init=t_init)
    return TimingEstimate(
        t_bjd=sole.t_bjd,
        t_err=sole.t_err,
        t_err_raw=sole.t_err_raw,
        red_noise_beta=sole.red_noise_beta,
        method="hybrid_cast_v2",
        kind=kind,
        depth_or_amp=sole.depth_or_amp,
        snr=sole.snr,
        n_points=sole.n_points,
        asymmetry_index=sole.asymmetry_index,
        completeness_frac=sole.completeness_frac,
        quality_flags=sole.quality_flags,
        diagnostics={**sole.diagnostics, "route": f"solo_{sole.method}"},
    )


# ---------------------------------------------------------------------------
# Unified single-event dispatcher + Automatic multi-cycle / sparse extractor
# ---------------------------------------------------------------------------


def estimate_timing(
    times: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    method: str = "hybrid_cast_v2",
    kind: str = "minimum",
    is_magnitude: bool = True,
    period: float | None = None,
    t_init: float | None = None,
    window_half_width: float | None = None,
    template: MasterTemplate | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    target_phase_offset: float = 0.0,
) -> TimingEstimate:
    """Uniform dispatcher across all 7 timing extraction methods."""
    m = str(method or "hybrid_cast_v2").lower().strip()
    if m == "legacy_quadratic":
        return estimate_legacy_quadratic(
            times, mags, mag_errs, kind=kind, is_magnitude=is_magnitude, period=period, t_init=t_init, window_half_width=window_half_width
        )
    if m == "kwee_van_woerden":
        return estimate_kwee_van_woerden(
            times, mags, mag_errs, kind=kind, is_magnitude=is_magnitude, period=period, t_init=t_init, window_half_width=window_half_width
        )
    if m == "kwee_van_woerden_deeg2021":
        return estimate_kwee_van_woerden_deeg2021(
            times, mags, mag_errs, kind=kind, is_magnitude=is_magnitude, period=period, t_init=t_init, window_half_width=window_half_width
        )
    if m == "adaptive_poly":
        return estimate_adaptive_poly(
            times, mags, mag_errs, kind=kind, is_magnitude=is_magnitude, period=period, t_init=t_init, window_half_width=window_half_width
        )
    if m == "mikulasek":
        return estimate_mikulasek(
            times, mags, mag_errs, kind=kind, is_magnitude=is_magnitude, period=period, t_init=t_init, window_half_width=window_half_width
        )
    if m == "template_phase_shift":
        return estimate_template_phase_shift(
            times,
            mags,
            mag_errs,
            template=template,
            kind=kind,
            is_magnitude=is_magnitude,
            period=period,
            t_init=t_init,
            window_half_width=window_half_width,
            bands=bands,
            target_phase_offset=target_phase_offset,
        )
    if m == "asymmetric_pulsator":
        return estimate_asymmetric_pulsator(
            times,
            mags,
            mag_errs,
            template=template,
            kind=kind,
            is_magnitude=is_magnitude,
            period=period,
            t_init=t_init,
            window_half_width=window_half_width,
            bands=bands,
        )
    if m == "hybrid_cast_v2":
        return estimate_hybrid_cast_v2(
            times,
            mags,
            mag_errs,
            template=template,
            kind=kind,
            is_magnitude=is_magnitude,
            period=period,
            t_init=t_init,
            window_half_width=window_half_width,
            bands=bands,
            target_phase_offset=target_phase_offset,
        )
    raise ValueError(f"Unknown timing method: {method!r}")


def _split_into_chunks(
    t: np.ndarray,
    *,
    season_gap_days: float = 45.0,
    min_points_per_chunk: int = 18,
    max_chunk_days: float = 180.0,
) -> list[np.ndarray]:
    """Split sparse multi-year light curve into observing seasons / adaptive time chunks."""
    n = t.size
    if n == 0:
        return []
    gaps = np.where(np.diff(t) > season_gap_days)[0] + 1
    season_slices = np.split(np.arange(n), gaps)
    chunks: list[np.ndarray] = []
    for seg in season_slices:
        if seg.size < min_points_per_chunk:
            if seg.size >= max(8, min_points_per_chunk // 2):
                chunks.append(seg)
            continue
        seg_span = float(t[seg[-1]] - t[seg[0]])
        if seg_span <= max_chunk_days or seg.size < 2 * min_points_per_chunk:
            chunks.append(seg)
        else:
            n_sub = max(2, int(round(seg_span / max_chunk_days)))
            n_sub = min(n_sub, seg.size // min_points_per_chunk)
            for sub in np.array_split(seg, n_sub):
                if sub.size >= max(8, min_points_per_chunk // 2):
                    chunks.append(sub)
    return chunks


def _extract_phase_folded_chunk_local(
    t_seg: np.ndarray,
    y_seg: np.ndarray,
    e_seg: np.ndarray,
    *,
    period: float,
    t_ref_base: float,
    method: str,
    kind: str,
    is_magnitude: bool,
    window_half_phase: float,
) -> TimingEstimate:
    """Run a local single-event method on a phase-folded sparse chunk (for fair benchmarking)."""
    t_mid = float(np.median(t_seg))
    e_mid = int(round((t_mid - t_ref_base) / period))
    t_calc = t_ref_base + e_mid * period
    dph = np.mod((t_seg - t_calc) / period + 0.5, 1.0) - 0.5
    in_win = np.abs(dph) <= window_half_phase
    if int(np.sum(in_win)) < 5:
        in_win = np.ones(t_seg.size, dtype=bool)
    t_syn = t_calc + dph[in_win] * period
    est = estimate_timing(
        t_syn,
        y_seg[in_win],
        e_seg[in_win],
        method=method,
        kind=kind,
        is_magnitude=is_magnitude,
        period=period,
        t_init=t_calc,
    )
    flags = tuple(sorted(set(est.quality_flags) | {"sparse_chunk"}))
    return TimingEstimate(
        t_bjd=est.t_bjd,
        t_err=est.t_err,
        t_err_raw=est.t_err_raw,
        red_noise_beta=est.red_noise_beta,
        method=est.method,
        kind=kind,
        depth_or_amp=est.depth_or_amp,
        snr=est.snr,
        n_points=est.n_points,
        asymmetry_index=est.asymmetry_index,
        completeness_frac=est.completeness_frac,
        quality_flags=flags,
        diagnostics={**est.diagnostics, "phase_folded_chunk": True, "epoch_eff": e_mid},
    )


def _detect_targeted_nightly_runs(
    t: np.ndarray,
    *,
    period: float,
    min_points_per_event: int,
) -> list[tuple[int, int]]:
    """Detect ground-based targeted single-night runs (e.g. AAVSO CCD sessions).

    Returns list of (lo, hi) index slices if the light curve consists of discrete
    nightly runs (each <= 0.92 P separated by gaps > max(0.45 P, 0.45 d)).
    Otherwise returns empty list (meaning continuous TESS-like or sparse survey).
    """
    n = t.size
    if n < min_points_per_event * 2:
        return []
    gap_thresh = max(0.45 * period, 0.35)
    splits = np.where(np.diff(t) > gap_thresh)[0] + 1
    if splits.size == 0:
        return []
    bounds = np.concatenate([[0], splits, [n]])
    runs: list[tuple[int, int]] = []
    spans: list[float] = []
    n_dense = 0
    for i in range(bounds.size - 1):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        cnt = hi - lo
        sp = float(t[hi - 1] - t[lo]) if cnt >= 2 else 0.0
        spans.append(sp)
        if cnt >= min_points_per_event and sp > 0.0:
            n_dense += 1
            runs.append((lo, hi))
    if n_dense < 2:
        return []
    med_span = float(np.median([float(t[hi - 1] - t[lo]) for lo, hi in runs]))
    # Targeted single-night mode: individual runs are shorter than ~1 cycle (not 27-day continuous TESS sectors)
    if med_span <= 0.92 * period and (n_dense / max(len(spans), 1)) >= 0.50:
        return runs
    return []


def _fit_smooth_drift_curve(
    timings: list[TimingEstimate],
    *,
    t0: float,
    period: float,
) -> tuple[Any | None, float, str]:
    """Fit a smooth O-C drift predictor dt_hat(t_bjd) to Pass-1 timings for Pass-2 de-smearing."""
    if len(timings) < 5:
        return None, 0.0, "none"
    from photometry_app.core.oc_models import unwrap_oc_epochs

    t_m = np.asarray([e.t_bjd for e in timings], dtype=np.float64)
    s_m = np.maximum(np.asarray([e.t_err for e in timings], dtype=np.float64), 1.0e-5)
    unw = unwrap_oc_epochs(t_m, t0=t0, period=period, times_err=s_m)
    oc = unw.oc_days
    span = float(np.ptp(t_m))
    if span <= 0.0:
        return None, 0.0, "none"

    t_c = float(np.mean(t_m))
    scale = max(float(np.std(t_m)), 1.0)
    u = (t_m - t_c) / scale
    w = 1.0 / (s_m * s_m)

    # Compare polynomial degrees 0, 1, 2, 3 via robust Huber-weighted BIC
    best_bic = float("inf")
    best_fn = None
    best_name = "const"
    best_pred = np.zeros_like(oc)

    for deg, name in ((0, "const"), (1, "linear"), (2, "quadratic"), (3, "cubic")):
        if t_m.size < deg + 3:
            continue
        X = np.vander(u, N=deg + 1, increasing=True)
        w_rob = np.ones_like(oc)
        coef = np.zeros(deg + 1)
        for _ in range(4):
            ww = w * w_rob
            A = X.T @ (X * ww[:, None]) + 1.0e-12 * np.eye(deg + 1)
            try:
                coef = np.linalg.solve(A, X.T @ (oc * ww))
            except np.linalg.LinAlgError:
                coef, *_ = np.linalg.lstsq(A, X.T @ (oc * ww), rcond=None)
            res = oc - X @ coef
            sc = _robust_sigma(res / s_m, floor=1.0)
            w_rob = _huber_weights(res / s_m, sc, k=1.5)
        pred = X @ coef
        res = oc - pred
        rms_r = max(_robust_sigma(res, floor=1.0e-6), 1.0e-6)
        r_clip = np.clip(res, -4.0 * rms_r, 4.0 * rms_r)
        bic = float(t_m.size) * math.log(max(float(np.mean(r_clip * r_clip)), 1.0e-14)) + (deg + 1) * math.log(float(t_m.size))
        if bic < best_bic:
            best_bic = bic
            best_name = name
            best_pred = pred
            c_copy = coef.copy()
            d_copy = deg

            def _make_poly(cc=c_copy, dd=d_copy, tc=t_c, sc_v=scale):
                return lambda t_q: np.vander((np.asarray(t_q, dtype=np.float64) - tc) / sc_v, N=dd + 1, increasing=True) @ cc

            best_fn = _make_poly()

    # Also test linear + single harmonic (captures strong LTTE phase smearing in Pass 2!)
    if t_m.size >= 8:
        from astropy.timeseries import LombScargle

        lin_res = oc - best_pred if best_name == "linear" else (oc - np.polyval(np.polyfit(u, oc, 1), u))
        f_min = 1.0 / (1.8 * span)
        f_max = min(1.0 / max(4.0 * period, span / 25.0), 0.5 / max(float(np.median(np.diff(np.sort(t_m)))), 1.0))
        if f_max > f_min:
            freqs = np.linspace(f_min, f_max, 250)
            pw = np.nan_to_num(LombScargle(t_m, lin_res, dy=s_m).power(freqs), nan=0.0)
            f_best = float(freqs[int(np.argmax(pw))])
            ang = 2.0 * np.pi * f_best * (t_m - t_c)
            X_h = np.column_stack([np.ones(t_m.size), u, np.cos(ang), np.sin(ang)])
            w_rob = np.ones_like(oc)
            coef_h = np.zeros(4)
            for _ in range(4):
                ww = w * w_rob
                A = X_h.T @ (X_h * ww[:, None]) + 1.0e-12 * np.eye(4)
                try:
                    coef_h = np.linalg.solve(A, X_h.T @ (oc * ww))
                except np.linalg.LinAlgError:
                    break
                res_h = oc - X_h @ coef_h
                sc_h = _robust_sigma(res_h / s_m, floor=1.0)
                w_rob = _huber_weights(res_h / s_m, sc_h, k=1.5)
            pred_h = X_h @ coef_h
            res_h = oc - pred_h
            rms_h = max(_robust_sigma(res_h, floor=1.0e-6), 1.0e-6)
            r_clip = np.clip(res_h, -4.0 * rms_h, 4.0 * rms_h)
            bic_h = float(t_m.size) * math.log(max(float(np.mean(r_clip * r_clip)), 1.0e-14)) + 5.0 * math.log(float(t_m.size))
            if bic_h + 6.0 < best_bic:
                best_bic = bic_h
                best_name = "ltte_harmonic"
                best_pred = pred_h
                ch_copy = coef_h.copy()
                fb_copy = f_best

                def _make_harm(cc=ch_copy, fb=fb_copy, tc=t_c, sc_v=scale):
                    def _fn(t_q):
                        tq = np.asarray(t_q, dtype=np.float64)
                        uq = (tq - tc) / sc_v
                        aq = 2.0 * np.pi * fb * (tq - tc)
                        return cc[0] + cc[1] * uq + cc[2] * np.cos(aq) + cc[3] * np.sin(aq)
                    return _fn

                best_fn = _make_harm()

    drift_amp = float(np.ptp(best_pred))
    if best_name == "const" or drift_amp < max(0.005 * period, 2.0 * float(np.median(s_m))):
        return None, drift_amp, "none"
    return best_fn, drift_amp, best_name


def _extract_single_pass(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    b: np.ndarray | None,
    *,
    period: float,
    t0_init: float | None,
    kind: str,
    method: str,
    is_magnitude: bool,
    include_secondary: bool,
    secondary_phase: float | None,
    min_points_per_event: int,
    min_points_per_chunk: int,
    window_half_phase: float | None,
    tpl: MasterTemplate | None,
    season_gap_days: float,
    max_chunk_days: float,
    drift_fn: Any | None = None,
    tpl_sec: MasterTemplate | None = None,
    drift_fn_sec: Any | None = None,
) -> list[TimingEstimate]:
    """Single-pass extraction supporting targeted nightly runs, continuous cycles, and sparse chunks."""
    P = float(period)
    if t0_init is not None:
        t0_ref = float(t0_init)
    elif tpl is not None:
        t0_ref = float(tpl.t0_ref)
    else:
        sign = _extremum_sign(kind, is_magnitude)
        t0_ref = float(t[int(np.argmax(sign * y))])

    if window_half_phase is not None and window_half_phase > 0:
        hw_phase = float(window_half_phase)
    elif tpl is not None:
        if str(kind).lower() == "maximum":
            hw_phase = float(np.clip(max(1.8 * tpl.duty_cycle, 0.35), 0.25, 0.48))
        else:
            hw_phase = float(np.clip(max(1.85 * tpl.duty_cycle, 0.09), 0.07, 0.26))
    else:
        hw_phase = 0.22 if str(kind).lower() != "maximum" else 0.38
    hw_days = hw_phase * P
    sign = _extremum_sign(kind, is_magnitude)

    # Mode 1: Targeted ground-based single-night runs (e.g. AAVSO CCD sessions)
    # Tracks arbitrarily large >0.7 P ephemeris drifts without losing late eclipses!
    nightly_runs = _detect_targeted_nightly_runs(t, period=P, min_points_per_event=min_points_per_event)
    if nightly_runs:
        primary_kind = "primary_minimum" if (include_secondary and str(kind).lower() in {"minimum", "primary_minimum"}) else kind
        sec_ph_ref = secondary_phase if secondary_phase is not None else (tpl.secondary_phase if tpl is not None else 0.5)
        results_n: list[TimingEstimate] = []
        for lo, hi in nightly_runs:
            t_seg = t[lo:hi]
            y_seg = y[lo:hi]
            e_seg = e[lo:hi]
            b_seg = b[lo:hi] if b is not None else None
            # Local robust peak estimate inside this night
            in_m = _clip_local_outliers(t_seg, y_seg, e_seg, sigma_clip=4.0)
            z_seg = sign * (y_seg[in_m] - float(np.median(y_seg[in_m])))
            t_peak_loc = float(t_seg[in_m][int(np.argmax(z_seg))])

            # Classify primary vs secondary when include_secondary is active
            use_kind = primary_kind
            use_phase_off = 0.0
            use_tpl = tpl
            if include_secondary and sec_ph_ref is not None:
                t_ref_p = float(tpl.t0_ref) if tpl is not None else t0_ref
                ph_n = float(np.mod((t_peak_loc - t_ref_p) / P, 1.0))
                d_pri = min(ph_n, 1.0 - ph_n)
                d_sec = abs(((ph_n - float(sec_ph_ref) + 0.5) % 1.0) - 0.5)
                if d_sec < d_pri and d_pri > 0.22:
                    use_kind = "secondary_minimum"
                    if tpl_sec is not None:
                        use_tpl = tpl_sec
                        use_phase_off = 0.0
                    else:
                        use_phase_off = float(sec_ph_ref)

            try:
                est = estimate_timing(
                    t_seg,
                    y_seg,
                    e_seg,
                    method=method,
                    kind=use_kind,
                    is_magnitude=is_magnitude,
                    period=P,
                    t_init=t_peak_loc,
                    template=use_tpl,
                    bands=b_seg,
                    target_phase_offset=use_phase_off,
                )
                results_n.append(est)
            except Exception:
                continue
        results_n.sort(key=lambda item: item.t_bjd)
        return results_n

    # Mode 2 & 3: Continuous multi-cycle (TESS) OR sparse survey chunks (ZTF/ASAS-SN/Gaia)
    def _extract_for_phase(
        target_kind: str,
        phase_off: float,
        tpl_use: MasterTemplate | None,
        drift_use: Any | None,
    ) -> list[TimingEstimate]:
        if tpl_use is not None and phase_off == 0.0:
            t_base = float(tpl_use.t0_ref)
        else:
            t_base = (float(tpl_use.t0_ref) if tpl_use is not None else t0_ref) + phase_off * P
        e_start = int(math.floor((t[0] - t_base) / P)) - 2
        e_end = int(math.ceil((t[-1] - t_base) / P)) + 2

        core_hw = max(0.75 * (tpl_use.duty_cycle if tpl_use is not None else 0.14) * P, 0.09 * P)
        core_hw = min(core_hw, 0.55 * hw_days)
        dense_events: list[tuple[int, int, int, float]] = []
        total_cycles = e_end - e_start + 1

        def _has_real_event_coverage(lo_i: int, hi_i: int, tc_val: float) -> bool:
            if hi_i - lo_i < min_points_per_event:
                return False
            seg_t = t[lo_i:hi_i]
            if (seg_t[-1] - seg_t[0]) < max(0.18 * hw_days, 2.0 * _typical_cadence(seg_t)):
                return False
            if tc_val < seg_t[0] - 0.35 * core_hw or tc_val > seg_t[-1] + 0.35 * core_hw:
                return False
            n_core = int(np.sum(np.abs(seg_t - tc_val) <= core_hw))
            return n_core >= 3

        def _pred_tc(ep_val: int) -> float:
            tc_nom = t_base + ep_val * P
            if drift_use is not None:
                try:
                    return tc_nom + float(np.asarray(drift_use(np.array([tc_nom]))).reshape(-1)[0])
                except Exception:
                    return tc_nom
            return tc_nom

        if total_cycles <= 25000:
            for ep in range(e_start, e_end + 1):
                tc = _pred_tc(ep)
                lo = int(np.searchsorted(t, tc - hw_days, side="left"))
                hi = int(np.searchsorted(t, tc + hw_days, side="right"))
                if _has_real_event_coverage(lo, hi, tc):
                    dense_events.append((ep, lo, hi, tc))
        else:
            obs_epochs = np.unique(np.round((t - t_base) / P).astype(np.int64))
            for ep_val in obs_epochs:
                ep = int(ep_val)
                tc = _pred_tc(ep)
                lo = int(np.searchsorted(t, tc - hw_days, side="left"))
                hi = int(np.searchsorted(t, tc + hw_days, side="right"))
                if _has_real_event_coverage(lo, hi, tc):
                    dense_events.append((ep, lo, hi, tc))

        results: list[TimingEstimate] = []
        if dense_events:
            for _ep, lo, hi, tc in dense_events:
                t_seg = t[lo:hi]
                y_seg = y[lo:hi]
                e_seg = e[lo:hi]
                b_seg = b[lo:hi] if b is not None else None
                try:
                    est = estimate_timing(
                        t_seg,
                        y_seg,
                        e_seg,
                        method=method,
                        kind=target_kind,
                        is_magnitude=is_magnitude,
                        period=P,
                        t_init=tc,
                        template=tpl_use,
                        bands=b_seg,
                        target_phase_offset=phase_off,
                    )
                    results.append(est)
                except Exception:
                    continue
            return results

        # Sparse survey fallback: seasonal / adaptive-window chunking
        chunks = _split_into_chunks(
            t,
            season_gap_days=season_gap_days,
            min_points_per_chunk=min_points_per_chunk,
            max_chunk_days=max_chunk_days,
        )
        m_low = str(method).lower().strip()
        is_template_native = m_low in {"template_phase_shift", "asymmetric_pulsator", "hybrid_cast_v2"}
        for seg in chunks:
            t_seg = t[seg]
            y_seg = y[seg]
            e_seg = e[seg]
            b_seg = b[seg] if b is not None else None
            t_mid_seg = float(np.median(t_seg))
            t_init_seg = None
            shift_est = 0.0
            if drift_use is not None:
                try:
                    shift_est = float(np.asarray(drift_use(np.array([t_mid_seg]))).reshape(-1)[0])
                    e_mid_s = int(round((t_mid_seg - t_base - shift_est) / P))
                    t_init_seg = t_base + e_mid_s * P + shift_est
                except Exception:
                    t_init_seg = None
            if include_secondary and t_seg.size >= 8:
                dph_seg = np.mod((t_seg - (t_base + shift_est)) / P + 0.5, 1.0) - 0.5
                iso_hw = min(0.24, max(hw_phase * 1.4, 0.16))
                iso_mask = np.abs(dph_seg) <= iso_hw
                if int(np.sum(iso_mask)) >= 6:
                    t_seg = t_seg[iso_mask]
                    y_seg = y_seg[iso_mask]
                    e_seg = e_seg[iso_mask]
                    if b_seg is not None:
                        b_seg = b_seg[iso_mask]
            try:
                if is_template_native and tpl_use is not None:
                    est = estimate_timing(
                        t_seg,
                        y_seg,
                        e_seg,
                        method=method,
                        kind=target_kind,
                        is_magnitude=is_magnitude,
                        period=P,
                        t_init=t_init_seg,
                        template=tpl_use,
                        bands=b_seg,
                        target_phase_offset=phase_off,
                    )
                else:
                    est = _extract_phase_folded_chunk_local(
                        t_seg,
                        y_seg,
                        e_seg,
                        period=P,
                        t_ref_base=t_base,
                        method=method,
                        kind=target_kind,
                        is_magnitude=is_magnitude,
                        window_half_phase=hw_phase,
                    )
                results.append(est)
            except Exception:
                continue
        return results

    primary_kind = "primary_minimum" if (include_secondary and str(kind).lower() in {"minimum", "primary_minimum"}) else kind
    timings = _extract_for_phase(primary_kind, 0.0, tpl, drift_fn)

    if include_secondary:
        sec_ph = secondary_phase if secondary_phase is not None else (tpl.secondary_phase if tpl is not None else 0.5)
        if sec_ph is not None and 0.12 <= float(sec_ph) <= 0.88:
            if tpl_sec is not None:
                sec_timings = _extract_for_phase("secondary_minimum", 0.0, tpl_sec, drift_fn_sec)
            else:
                sec_timings = _extract_for_phase("secondary_minimum", float(sec_ph), tpl, drift_fn_sec)
            timings.extend(sec_timings)
            timings.sort(key=lambda item: item.t_bjd)

    return timings


def extract_timings_two_pass(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    period: float,
    t0_init: float | None = None,
    kind: str = "minimum",
    method: str = "hybrid_cast_v2",
    is_magnitude: bool = True,
    bands: Sequence[str] | np.ndarray | None = None,
    include_secondary: bool = False,
    secondary_phase: float | None = None,
    min_points_per_event: int = 7,
    min_points_per_chunk: int = 16,
    window_half_phase: float | None = None,
    season_gap_days: float = 45.0,
    max_chunk_days: float = 180.0,
) -> tuple[list[TimingEstimate], MasterTemplate | None, dict[str, Any]]:
    """Two-Pass De-Smeared Template Hybrid timing extractor.

    Pass 1 extracts provisional timings and fits a smooth O-C trend dt_hat(t).
    If significant O-C phase drift is detected (> 0.005 P), Pass 2 de-smears the
    full multi-year light curve phase `(t - T0 - dt_hat(t))/P` to build an un-blurred
    high-SNR full-baseline master template, then re-extracts all dense + sparse timings
    on the unmodified physical timestamps.
    """
    t, y, e, b = _sanitize_inputs(times_bjd, mags, mag_errs, bands=bands)
    if t.size < 5:
        return [], None, {"two_pass_applied": False}
    P = float(period)

    # Pass 1 initial template: prefer densest contiguous season on long baselines so initial drift doesn't blur it
    tpl1: MasterTemplate | None = None
    if t.size >= 16:
        try:
            t_tpl, y_tpl, e_tpl, b_tpl = t, y, e, b
            if (t[-1] - t[0]) > max(90.0, 50.0 * P) and t.size >= 120:
                seg_list = _split_into_chunks(t, season_gap_days=season_gap_days, min_points_per_chunk=40, max_chunk_days=max_chunk_days)
                if seg_list:
                    best_seg = max(seg_list, key=lambda idx_arr: idx_arr.size)
                    if best_seg.size >= 60:
                        t_tpl, y_tpl, e_tpl = t[best_seg], y[best_seg], e[best_seg]
                        b_tpl = b[best_seg] if b is not None else None
            tpl1 = build_master_template(t_tpl, y_tpl, e_tpl, period=P, t0_ref=t0_init, bands=b_tpl, kind=kind, is_magnitude=is_magnitude)
        except Exception:
            tpl1 = None

    pass1 = _extract_single_pass(
        t,
        y,
        e,
        b,
        period=P,
        t0_init=t0_init,
        kind=kind,
        method=method,
        is_magnitude=is_magnitude,
        include_secondary=include_secondary,
        secondary_phase=secondary_phase,
        min_points_per_event=min_points_per_event,
        min_points_per_chunk=min_points_per_chunk,
        window_half_phase=window_half_phase,
        tpl=tpl1,
        season_gap_days=season_gap_days,
        max_chunk_days=max_chunk_days,
    )

    pri_p1 = [item for item in pass1 if "secondary" not in str(item.kind).lower()]
    sec_p1 = [item for item in pass1 if "secondary" in str(item.kind).lower()]
    t0_use = float(t0_init) if t0_init is not None else (float(tpl1.t0_ref) if tpl1 is not None else float(t[0]))
    drift_fn_pri, drift_amp_pri, drift_model_pri = _fit_smooth_drift_curve(pri_p1, t0=t0_use, period=P)

    sec_ph_use = secondary_phase if secondary_phase is not None else (tpl1.secondary_phase if tpl1 is not None else 0.5)
    drift_fn_sec = None
    drift_amp_sec = 0.0
    drift_model_sec = "none"
    if include_secondary and sec_ph_use is not None and len(sec_p1) >= 5:
        t0_sec_use = t0_use + float(sec_ph_use) * P
        drift_fn_sec, drift_amp_sec, drift_model_sec = _fit_smooth_drift_curve(sec_p1, t0=t0_sec_use, period=P)

    diag: dict[str, Any] = {
        "two_pass_applied": False,
        "pass1_count": len(pass1),
        "drift_model": drift_model_pri,
        "drift_amp_days": drift_amp_pri,
        "secondary_drift_model": drift_model_sec,
        "secondary_drift_amp_days": drift_amp_sec,
        "pass1_template_rms": tpl1.residual_rms if tpl1 is not None else None,
        "pass2_template_rms": None,
        "pass2_secondary_template_rms": None,
    }

    if (drift_fn_pri is None and drift_fn_sec is None) or t.size < 25:
        return pass1, tpl1, diag

    # Pass 2: Independently de-smear primary (and secondary when include_secondary=True!) so
    # anti-correlated apsidal precession builds sharp, un-blurred primary AND secondary templates!
    try:
        tpl2_pri: MasterTemplate | None = tpl1
        if drift_fn_pri is not None:
            dt_all_p = np.asarray(drift_fn_pri(t), dtype=np.float64)
            # Subtract full drift dt_all_p so all shifted eclipses collapse directly onto t0_use + E*P
            # (prevents double-counting dt(t0_use) when Pass 2 adds drift_fn_pri back into _pred_tc!)
            t_des_p = t - dt_all_p
            if include_secondary and sec_ph_use is not None:
                ph_p = np.mod((t_des_p - t0_use) / P, 1.0)
                pri_mask = np.minimum(ph_p, 1.0 - ph_p) <= 0.25
                if int(np.sum(pri_mask)) >= 20:
                    tpl2_pri = build_master_template(
                        t_des_p[pri_mask],
                        y[pri_mask],
                        e[pri_mask],
                        period=P,
                        t0_ref=t0_use,
                        bands=(b[pri_mask] if b is not None else None),
                        kind=kind,
                        is_magnitude=is_magnitude,
                    )
                else:
                    tpl2_pri = build_master_template(t_des_p, y, e, period=P, t0_ref=t0_use, bands=b, kind=kind, is_magnitude=is_magnitude)
            else:
                tpl2_pri = build_master_template(t_des_p, y, e, period=P, t0_ref=t0_use, bands=b, kind=kind, is_magnitude=is_magnitude)

        tpl2_sec: MasterTemplate | None = None
        if include_secondary and sec_ph_use is not None:
            t0_sec_use = t0_use + float(sec_ph_use) * P
            if drift_fn_sec is not None:
                dt_all_s = np.asarray(drift_fn_sec(t), dtype=np.float64)
                t_des_s = t - dt_all_s
            else:
                t_des_s = t
            ph_s = np.mod((t_des_s - t0_sec_use) / P, 1.0)
            sec_mask_b = np.minimum(ph_s, 1.0 - ph_s) <= 0.25
            if int(np.sum(sec_mask_b)) >= 20:
                tpl2_sec = build_master_template(
                    t_des_s[sec_mask_b],
                    y[sec_mask_b],
                    e[sec_mask_b],
                    period=P,
                    t0_ref=t0_sec_use,
                    bands=(b[sec_mask_b] if b is not None else None),
                    kind="secondary_minimum",
                    is_magnitude=is_magnitude,
                )

        pass2 = _extract_single_pass(
            t,
            y,
            e,
            b,
            period=P,
            t0_init=t0_use,
            kind=kind,
            method=method,
            is_magnitude=is_magnitude,
            include_secondary=include_secondary,
            secondary_phase=secondary_phase,
            min_points_per_event=min_points_per_event,
            min_points_per_chunk=min_points_per_chunk,
            window_half_phase=window_half_phase,
            tpl=tpl2_pri,
            season_gap_days=season_gap_days,
            max_chunk_days=max_chunk_days,
            drift_fn=drift_fn_pri,
            tpl_sec=tpl2_sec,
            drift_fn_sec=drift_fn_sec,
        )
        if len(pass2) >= max(3, int(0.8 * len(pass1))):
            diag["two_pass_applied"] = True
            diag["pass2_count"] = len(pass2)
            diag["pass2_template_rms"] = tpl2_pri.residual_rms if tpl2_pri is not None else None
            diag["pass2_secondary_template_rms"] = tpl2_sec.residual_rms if tpl2_sec is not None else None
            return pass2, tpl2_pri, diag
    except Exception:
        pass

    return pass1, tpl1, diag


def extract_timings_from_lightcurve(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    mag_errs: Sequence[float] | np.ndarray | None = None,
    *,
    period: float,
    t0_init: float | None = None,
    kind: str = "minimum",
    method: str = "hybrid_cast_v2",
    is_magnitude: bool = True,
    bands: Sequence[str] | np.ndarray | None = None,
    include_secondary: bool = False,
    secondary_phase: float | None = None,
    min_points_per_event: int = 7,
    min_points_per_chunk: int = 16,
    window_half_phase: float | None = None,
    template: MasterTemplate | None = None,
    season_gap_days: float = 45.0,
    max_chunk_days: float = 180.0,
    two_pass: bool | str = "auto",
) -> list[TimingEstimate]:
    """Extract O-C timings automatically from dense, targeted-night, OR sparse multi-year light curves.

    Automatically activates Two-Pass De-Smeared Template extraction for `hybrid_cast_v2`
    when `two_pass="auto"` and `template is None` on multi-season / drifting light curves.
    """
    t, y, e, b = _sanitize_inputs(times_bjd, mags, mag_errs, bands=bands)
    if t.size < 5:
        return []
    P = float(period)
    if not math.isfinite(P) or P <= 0.0:
        raise ValueError("period must be a finite positive float.")

    m_low = str(method or "hybrid_cast_v2").lower().strip()
    use_two_pass = (
        (two_pass is True)
        or (
            isinstance(two_pass, str)
            and two_pass.lower() == "auto"
            and template is None
            and m_low == "hybrid_cast_v2"
            and (t[-1] - t[0]) > max(60.0, 25.0 * P)
        )
    )
    if use_two_pass:
        timings, _, _ = extract_timings_two_pass(
            t,
            y,
            e,
            period=P,
            t0_init=t0_init,
            kind=kind,
            method=method,
            is_magnitude=is_magnitude,
            bands=b,
            include_secondary=include_secondary,
            secondary_phase=secondary_phase,
            min_points_per_event=min_points_per_event,
            min_points_per_chunk=min_points_per_chunk,
            window_half_phase=window_half_phase,
            season_gap_days=season_gap_days,
            max_chunk_days=max_chunk_days,
        )
        return timings

    tpl = template
    if tpl is None and t.size >= 16:
        try:
            t_tpl, y_tpl, e_tpl, b_tpl = t, y, e, b
            if (t[-1] - t[0]) > max(90.0, 50.0 * P) and t.size >= 120:
                seg_list = _split_into_chunks(t, season_gap_days=season_gap_days, min_points_per_chunk=40, max_chunk_days=max_chunk_days)
                if seg_list:
                    best_seg = max(seg_list, key=lambda idx_arr: idx_arr.size)
                    if best_seg.size >= 60:
                        t_tpl, y_tpl, e_tpl = t[best_seg], y[best_seg], e[best_seg]
                        b_tpl = b[best_seg] if b is not None else None
            tpl = build_master_template(
                t_tpl, y_tpl, e_tpl, period=P, t0_ref=t0_init, bands=b_tpl, kind=kind, is_magnitude=is_magnitude
            )
        except Exception:
            tpl = None

    return _extract_single_pass(
        t,
        y,
        e,
        b,
        period=P,
        t0_init=t0_init,
        kind=kind,
        method=method,
        is_magnitude=is_magnitude,
        include_secondary=include_secondary,
        secondary_phase=secondary_phase,
        min_points_per_event=min_points_per_event,
        min_points_per_chunk=min_points_per_chunk,
        window_half_phase=window_half_phase,
        tpl=tpl,
        season_gap_days=season_gap_days,
        max_chunk_days=max_chunk_days,
    )


_OC_METHODS_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "mandel_agol_quadratic_flux": ("photometry_app.core.oc_advanced", "mandel_agol_quadratic_flux"),
    "estimate_mandel_agol_transit": ("photometry_app.core.oc_advanced", "estimate_mandel_agol_transit"),
    "extract_transit_ttv_tdv_series": ("photometry_app.core.oc_advanced", "extract_transit_ttv_tdv_series"),
    "extract_joint_multiband_sparse_timings": ("photometry_app.core.oc_advanced", "extract_joint_multiband_sparse_timings"),
    "track_double_peaked_mira_branches": ("photometry_app.core.oc_advanced", "track_double_peaked_mira_branches"),
    "extract_beat_cleaned_timings": ("photometry_app.core.oc_advanced", "extract_beat_cleaned_timings"),
    "filter_cv_outburst_eclipses": ("photometry_app.core.oc_advanced", "filter_cv_outburst_eclipses"),
}


def __getattr__(name: str):
    spec = _OC_METHODS_LAZY_EXPORTS.get(name)
    if spec is not None:
        import importlib

        mod = importlib.import_module(spec[0])
        return getattr(mod, spec[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
