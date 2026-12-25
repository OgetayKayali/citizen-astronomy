"""O-C epoch unwrapping, physical timing models, and statistical model selection.

Provides:
  - Robust cycle-count unwrapping (`unwrap_oc_epochs`) handling cumulative O-C > 0.5 P
    with global phase-coherence initialization, local-slope tracking, and gap ambiguity flags.
  - Simultaneous intrinsic jitter (sigma_jit) profile MLE across 8 physical O-C models:
      1. linear (T0, P)
      2. quadratic (dP/dt, dP/dt / P, tau)
      3. cubic (Q, C3)
      4. ltte_circular (K, P_mod, phi0)
      5. ltte_keplerian (Irwin 1952/1959 eccentric third body + mass function f(m3))
      6. quadratic_plus_ltte (secular dP/dt + circular or eccentric LTTE)
      7. apsidal_motion (joint primary + secondary anti-correlated precession + U_aps)
      8. piecewise_jump (abrupt change-point Delta P at E_jump)
  - Rigorous vetting (`fit_and_select_oc_models`): AICc, BIC, delta_BIC, cycle coverage,
    Leave-One-Season-Out (LOSO) stability, Lomb-Scargle permutation FAP, block-bootstrap
    uncertainties, and astrophysical vetting flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from astropy.timeseries import LombScargle
import numpy as np
from scipy.optimize import least_squares, minimize_scalar


AU_PER_LIGHT_DAY = 173.14463267424034
DAYS_PER_JULIAN_YEAR = 365.25
SECONDS_PER_DAY = 86400.0
SECONDS_PER_YEAR = SECONDS_PER_DAY * DAYS_PER_JULIAN_YEAR
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
R_SUN_M = 6.957e8
L_SUN_W = 3.828e26


@dataclass(frozen=True)
class WwzPeriodTrack:
    """Foster (1996) Weighted Wavelet Z-transform time-frequency period evolution track."""

    tau_bjd: np.ndarray
    period_track_days: np.ndarray
    period_err_days: np.ndarray
    amplitude_track: np.ndarray
    wwz_max: np.ndarray
    mean_period_days: float
    period_drift_rate_d_per_yr: float
    period_drift_err_d_per_yr: float
    is_period_evolving: bool
    c_decay: float = 0.0125


@dataclass(frozen=True)
class UnwrappedEpochs:
    """Result of cycle-count unwrapping across potentially large O-C drifts and gaps."""

    epochs: np.ndarray
    calc_bjd: np.ndarray
    oc_days: np.ndarray
    cycle_ambiguity_flag: bool
    ambiguous_indices: tuple[int, ...]
    refined_period: float
    refined_t0: float
    max_cumulative_drift_cycles: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HalfCycleAliasResult:
    """Result of detecting and resolving unmarked secondary minima near phase 0.50."""

    kinds: tuple[str, ...]
    aligned_times_bjd: np.ndarray
    is_secondary: np.ndarray
    n_reassigned: int
    has_half_cycle_alias: bool
    secondary_phase_median: float | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OcModelFit:
    """Fitted O-C physical model with profile-MLE intrinsic jitter and information criteria."""

    name: str
    n_obs: int
    n_params: int  # includes sigma_jit
    log_likelihood: float
    chi2: float
    chi2_red: float
    aicc: float
    bic: float
    sigma_jit_days: float
    rms_resid_days: float
    params: dict[str, float]
    param_errors: dict[str, float]
    predictions_days: np.ndarray
    residuals_days: np.ndarray
    derived: dict[str, float] = field(default_factory=dict)
    converged: bool = True


@dataclass(frozen=True)
class OcAnalysisResult:
    """Full O-C model selection, statistical testing, and astrophysical vetting report."""

    t0_input: float
    period_input: float
    unwrapped: UnwrappedEpochs
    models: dict[str, OcModelFit]
    best_model_name: str
    best_model: OcModelFit
    is_significant_detection: bool
    delta_bic_vs_linear: float
    delta_bic_vs_quadratic: float
    ls_best_period_days: float | None
    ls_max_power: float
    ls_fap_baluev: float
    ls_fap_perm: float
    loso_stable: bool
    loso_consistency_frac: float
    bootstrap_uncertainties: dict[str, float]
    vetting_flags: tuple[str, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Kepler's equation & Irwin (1952/1959) eccentric LTTE
# ---------------------------------------------------------------------------


def solve_kepler(mean_anomaly: np.ndarray, ecc: float) -> np.ndarray:
    """Solve Kepler's equation M = E - e*sin(E) to <1e-13 rad via vectorized Halley's method."""
    m = np.mod(np.asarray(mean_anomaly, dtype=np.float64), 2.0 * np.pi)
    e = float(np.clip(ecc, 0.0, 0.98))
    if e < 1.0e-12:
        return m
    # Good initial guess for both low and high eccentricity
    if e < 0.8:
        ea = m + e * np.sin(m) + 0.5 * e * e * np.sin(2.0 * m)
    else:
        ea = np.where(m < np.pi, m + 0.85 * e, m - 0.85 * e)
    for _ in range(7):
        s = np.sin(ea)
        c = np.cos(ea)
        f = ea - e * s - m
        fp = 1.0 - e * c
        fpp = e * s
        denom = fp - 0.5 * f * fpp / np.maximum(fp, 1.0e-12)
        step = f / np.where(np.abs(denom) > 1.0e-14, denom, 1.0e-14)
        ea = ea - step
        if float(np.max(np.abs(step))) < 1.0e-13:
            break
    return ea


def irwin_ltte_delay(
    times_bjd: np.ndarray,
    a_ltte_days: float,
    p3_days: float,
    ecc: float,
    omega_rad: float,
    tp_bjd: float,
) -> np.ndarray:
    """Irwin (1952/1959) third-body light-time delay in days.

    tau(t) = A_LTTE * ((1 - e^2) / (1 + e*cos(nu))) * sin(nu + omega),
    where A_LTTE = a12 * sin(i3) / c (in light-days).
    """
    t = np.asarray(times_bjd, dtype=np.float64)
    e = float(np.clip(ecc, 0.0, 0.95))
    m_anom = (2.0 * np.pi / max(float(p3_days), 1.0e-6)) * (t - float(tp_bjd))
    ea = solve_kepler(m_anom, e)
    sin_half = np.sin(0.5 * ea)
    cos_half = np.cos(0.5 * ea)
    nu = 2.0 * np.arctan2(math.sqrt(1.0 + e) * sin_half, math.sqrt(1.0 - e) * cos_half)
    r_fac = (1.0 - e * e) / np.maximum(1.0 + e * np.cos(nu), 1.0e-9)
    return float(a_ltte_days) * r_fac * np.sin(nu + float(omega_rad))


def third_body_mass_function(a_ltte_days: float, p3_days: float) -> tuple[float, float]:
    """Return (a12_sini_au, mass_function_msun) from LTTE amplitude (days) and P3 (days)."""
    a12_au = abs(float(a_ltte_days)) * AU_PER_LIGHT_DAY
    p3_yr = max(float(p3_days) / DAYS_PER_JULIAN_YEAR, 1.0e-9)
    f_m3 = (a12_au ** 3) / (p3_yr ** 2)
    return float(a12_au), float(f_m3)


# ---------------------------------------------------------------------------
# Robust cycle-count unwrapping
# ---------------------------------------------------------------------------


def _global_coherence_period(
    t_sorted: np.ndarray,
    t0: float,
    period: float,
    max_rel_dp: float = 4.0e-3,
) -> tuple[float, float, float]:
    """Find period near `period` maximizing circular phase coherence R = |mean(exp(2pi i phi))|.

    Uses a two-stage search (exact Nyquist-oversampled narrow band covering +/- 30 cycles over
    any multi-decade baseline, plus wide band up to +/- max_rel_dp) so long archives never alias.
    """
    n = t_sorted.size
    if n < 3:
        return period, 1.0, 1.0
    span = float(t_sorted[-1] - t_sorted[0])
    if span <= period:
        return period, 1.0, 1.0

    dt = t_sorted - float(t0)
    f0 = 1.0 / float(period)
    r0 = float(np.abs(np.mean(np.exp(2.0j * np.pi * dt * f0))))

    best_f = f0
    best_r = r0

    def _scan_band(df_half_val: float, max_grid: int) -> tuple[float, float, float]:
        nonlocal best_f, best_r
        df_h = min(max(df_half_val, 4.0 / span), 0.05 * f0)
        df_step = 0.08 / span
        n_freq = int(min(max(2.0 * df_h / df_step + 1.0, 61), max_grid))
        freqs = np.linspace(f0 - df_h, f0 + df_h, n_freq)
        loc_best_f = best_f
        loc_best_r = best_r
        chunk = 400
        for i0 in range(0, freqs.size, chunk):
            f_sub = freqs[i0 : i0 + chunk]
            phases = np.outer(f_sub, dt)
            r_vals = np.abs(np.mean(np.exp(2.0j * np.pi * phases), axis=1))
            idx = int(np.argmax(r_vals))
            if float(r_vals[idx]) > loc_best_r:
                loc_best_r = float(r_vals[idx])
                loc_best_f = float(f_sub[idx])
        step_f = (freqs[-1] - freqs[0]) / max(freqs.size - 1, 1)
        return loc_best_f, loc_best_r, step_f

    # Stage 1: Exact Nyquist-resolved narrow band covering at least +/- 30 cycles over full baseline
    df_narrow = min(max(30.0 / span, 5.0e-4 * f0), max_rel_dp * f0 if max_rel_dp * f0 > 4.0 / span else 30.0 / span)
    best_f, best_r, step_used = _scan_band(df_narrow, max_grid=6001)

    # Stage 2: Wide band if catalog period offset may exceed Stage 1
    df_wide = max(max_rel_dp * f0, 4.0 / span)
    if df_wide > df_narrow * 1.15 and best_r < 0.92:
        wf, wr, wstep = _scan_band(df_wide, max_grid=6001)
        if wr > best_r:
            best_f, best_r, step_used = wf, wr, wstep

    # Local Brent polish around best_f
    res = minimize_scalar(
        lambda f: -float(np.abs(np.mean(np.exp(2.0j * np.pi * dt * f)))),
        bounds=(best_f - 2.0 * step_used, best_f + 2.0 * step_used),
        method="bounded",
    )
    if res.success and -float(res.fun) > best_r:
        best_f = float(res.x)
        best_r = -float(res.fun)

    return 1.0 / best_f, best_r, r0


def _local_slope_estimate(
    epochs: list[int],
    ocs: list[float],
    errs: list[float],
    default_slope: float,
    period: float,
    target_de_abs: float = 0.0,
) -> tuple[float, float, float]:
    """Estimate robust local slope d(O-C)/dE, its standard error, and local epoch lever arm.

    Adaptively expands trailing history (up to 40 points) when needed to build a clean lever arm
    before a multi-year gap, using Huber-reweighted WLS so single bad archive points cannot
    cause slope runaway.
    """
    m = len(epochs)
    if m < 2:
        return default_slope, 0.005 * period, 0.0

    req_span = max(200.0, 0.25 * abs(float(target_de_abs)))
    k_win = min(m, 10)
    if k_win < m:
        e_try = np.asarray(epochs[-k_win:], dtype=np.float64)
        if float(np.ptp(e_try)) < req_span:
            # Expand back up to 40 points to establish a real multi-season lever arm
            max_k = min(m, 40)
            while k_win < max_k:
                k_win = min(k_win + 6, max_k)
                e_try = np.asarray(epochs[-k_win:], dtype=np.float64)
                if float(np.ptp(e_try)) >= req_span:
                    break

    e_arr = np.asarray(epochs[-k_win:], dtype=np.float64)
    y_arr = np.asarray(ocs[-k_win:], dtype=np.float64)
    s_arr = np.maximum(np.asarray(errs[-k_win:], dtype=np.float64), 1.0e-5)
    e_span = float(np.max(e_arr) - np.min(e_arr))
    if e_span < 1.0:
        return default_slope, 0.005 * period, 0.0

    if e_arr.size == 2:
        slope = float((y_arr[-1] - y_arr[0]) / (e_arr[-1] - e_arr[0]))
        se = math.hypot(s_arr[-1], s_arr[0]) / max(abs(e_arr[-1] - e_arr[0]), 1.0)
        return float(0.7 * slope + 0.3 * default_slope), float(max(se, 1.0e-5 * period)), e_span

    w_base = 1.0 / (s_arr * s_arr)
    w_rob = np.ones_like(y_arr)
    slope = default_slope
    se = 0.005 * period
    for _ in range(3):
        w = w_base * w_rob
        w_sum = float(np.sum(w))
        if w_sum <= 1.0e-18:
            return default_slope, 0.005 * period, e_span
        e_mean = float(np.sum(w * e_arr) / w_sum)
        y_mean = float(np.sum(w * y_arr) / w_sum)
        de = e_arr - e_mean
        dy = y_arr - y_mean
        sxx = float(np.sum(w * de * de))
        if sxx <= 1.0e-12:
            return default_slope, 0.005 * period, e_span
        slope = float(np.sum(w * de * dy) / sxx)
        resid = dy - slope * de
        std_r = resid / s_arr
        mad = 1.4826 * float(np.median(np.abs(std_r - np.median(std_r))))
        sc = max(mad, 1.0)
        u = np.abs(std_r) / sc
        w_rob = np.where(u <= 1.5, 1.0, 1.5 / np.maximum(u, 1.0e-12))

    w = w_base * w_rob
    w_sum = float(np.sum(w))
    e_mean = float(np.sum(w * e_arr) / w_sum)
    y_mean = float(np.sum(w * y_arr) / w_sum)
    de = e_arr - e_mean
    dy = y_arr - y_mean
    sxx = max(float(np.sum(w * de * de)), 1.0e-12)
    resid = dy - slope * de
    dof = max(int(np.sum(w_rob > 0.25)) - 2, 1)
    s2 = max(1.0, float(np.sum(w * resid * resid) / dof))
    se = math.sqrt(s2 / sxx)
    # Clamp unphysical runaway slope (> 5% of period per cycle)
    max_s = 0.05 * period
    slope = float(np.clip(slope, -max_s, max_s))
    return slope, float(se), e_span


def unwrap_oc_epochs(
    times_bjd: Sequence[float] | np.ndarray,
    t0: float,
    period: float,
    *,
    max_jump_cycles: float = 0.45,
    times_err: Sequence[float] | np.ndarray | None = None,
) -> UnwrappedEpochs:
    """Unwrap integer epochs E and O-C residuals without 0.5-P phase wrapping or gap runaway.

    Combines:
      1. Global circular phase-coherence mean-period initialization (P_coh),
      2. Bayesian shrinkage of noisy local slopes toward P_coh across gaps,
      3. Minimum lever-arm requirement (e_span >= max(200, 0.25 * |dE|)) across large gaps,
      4. Hard +/- 0.28 P single-step cap on local-slope extrapolation relative to P_coh.
    """
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    n = t_in.size
    if n == 0:
        return UnwrappedEpochs(
            epochs=np.zeros(0, dtype=np.int64),
            calc_bjd=np.zeros(0, dtype=np.float64),
            oc_days=np.zeros(0, dtype=np.float64),
            cycle_ambiguity_flag=False,
            ambiguous_indices=(),
            refined_period=float(period),
            refined_t0=float(t0),
            max_cumulative_drift_cycles=0.0,
        )
    if not math.isfinite(period) or period <= 0:
        raise ValueError("period must be a finite positive float.")
    P = float(period)
    t0_f = float(t0)
    if times_err is None:
        err_in = np.full(n, max(1.0e-4 * P, 1.0e-5), dtype=np.float64)
    else:
        err_in = np.asarray(times_err, dtype=np.float64).reshape(-1)
        err_in = np.where(np.isfinite(err_in) & (err_in > 0), err_in, max(1.0e-4 * P, 1.0e-5))

    order = np.argsort(t_in)
    t = t_in[order]
    e_err = err_in[order]

    # (i) Global coherent mean-period initialization maximizing circular resultant length R
    p_coh, r_coh, r_orig = _global_coherence_period(t, t0_f, P)
    use_coh_guide = (
        abs(p_coh - P) / P <= 0.01
        and ((r_coh >= 0.85) or (r_coh >= 0.72 and r_coh >= r_orig + 0.01))
    )
    init_slope = (p_coh - P) if use_coh_guide else 0.0
    notes: list[str] = []
    if use_coh_guide and abs(p_coh - P) / P > 1.0e-7:
        notes.append(f"Global phase-coherence guided initial dP={p_coh - P:+.3e} d (R={r_coh:.3f} vs {r_orig:.3f}).")

    # Anchor at point closest to t0 (or median time if t0 is outside data span)
    if t[0] <= t0_f <= t[-1]:
        anchor = int(np.argmin(np.abs(t - t0_f)))
    else:
        anchor = n // 2

    epochs_s = np.zeros(n, dtype=np.int64)
    ocs_s = np.zeros(n, dtype=np.float64)
    ambig_sorted: set[int] = set()

    # Initialize anchor epoch
    if use_coh_guide:
        e_anc = int(round((t[anchor] - t0_f) / p_coh))
    else:
        e_anc = int(round((t[anchor] - t0_f) / P))
    epochs_s[anchor] = e_anc
    ocs_s[anchor] = float(t[anchor] - (t0_f + e_anc * P))

    def _walk(indices: list[int], direction: int) -> None:
        hist_e = [int(epochs_s[anchor])]
        hist_oc = [float(ocs_s[anchor])]
        hist_err = [float(e_err[anchor])]
        for idx in indices:
            prev_idx = idx - direction
            dt_step = float(t[idx] - t[prev_idx])
            de_rough = dt_step / max(P + init_slope, 0.5 * P)
            slope_raw, slope_se, e_span = _local_slope_estimate(
                hist_e, hist_oc, hist_err, init_slope, P, target_de_abs=abs(de_rough)
            )
            de_approx = dt_step / max(P + init_slope, 0.5 * P)

            # (ii) Bayesian shrinkage of local slope toward init_slope when extrapolated SE is large
            shrink_bayes = 1.0 / (1.0 + (slope_se * abs(de_approx) / (0.08 * P)) ** 2)
            # (iii) Require sufficient local epoch lever arm before trusting local slope across a large gap
            req_span = max(200.0, 0.25 * abs(de_approx))
            if abs(de_approx) >= 200.0 and e_span < req_span:
                shrink_span = 0.0
            else:
                shrink_span = 1.0
            shrink = shrink_bayes * shrink_span
            if use_coh_guide and len(hist_e) < 5:
                shrink *= 0.5

            slope_eff = init_slope + shrink * (slope_raw - init_slope)

            # (iv) Cap single-step local-slope extrapolated O-C shift at +/- 0.28 * P
            delta_local = float(np.clip((slope_eff - init_slope) * de_approx, -0.28 * P, 0.28 * P))
            oc_pred = float(ocs_s[prev_idx]) + init_slope * de_approx + delta_local

            ep = int(round((float(t[idx]) - t0_f - oc_pred) / P))
            oc_val = float(t[idx] - (t0_f + ep * P))
            jump_cycles = abs(oc_val - oc_pred) / P
            de_actual = abs(ep - int(epochs_s[prev_idx]))

            # Gap ambiguity diagnostics
            extrap_err_cycles = (slope_se * shrink * de_actual) / P
            is_large_gap = (abs(dt_step) > max(40.0 * P, 90.0)) and (de_actual >= 25)
            if jump_cycles > max_jump_cycles:
                ambig_sorted.add(idx)
            elif is_large_gap and (not use_coh_guide or r_coh < 0.90) and extrap_err_cycles > 0.35:
                ambig_sorted.add(idx)

            epochs_s[idx] = ep
            ocs_s[idx] = oc_val
            hist_e.append(ep)
            hist_oc.append(oc_val)
            hist_err.append(float(e_err[idx]))

    if anchor + 1 < n:
        _walk(list(range(anchor + 1, n)), +1)
    if anchor - 1 >= 0:
        _walk(list(range(anchor - 1, -1, -1)), -1)

    # Refined global linear ephemeris from unwrapped epochs
    if n >= 2 and float(np.ptp(epochs_s)) > 0:
        w = 1.0 / (e_err * e_err)
        X = np.column_stack([np.ones(n), epochs_s.astype(np.float64)])
        sol = np.linalg.lstsq(X * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0]
        ref_t0 = float(sol[0])
        ref_p = float(sol[1])
    else:
        ref_t0 = t0_f
        ref_p = P

    # Map back to caller's original ordering
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    epochs_out = epochs_s[inv_order]
    calc_out = t0_f + epochs_out.astype(np.float64) * P
    oc_out = t_in - calc_out
    ambig_orig = tuple(sorted(int(order[i]) for i in ambig_sorted))
    max_drift = float(np.ptp(oc_out) / P) if n >= 2 else 0.0
    if ambig_orig:
        notes.append(f"Cycle ambiguity flagged across {len(ambig_orig)} large-gap or large-jump transition(s).")

    return UnwrappedEpochs(
        epochs=epochs_out,
        calc_bjd=calc_out,
        oc_days=oc_out,
        cycle_ambiguity_flag=len(ambig_orig) > 0,
        ambiguous_indices=ambig_orig,
        refined_period=ref_p,
        refined_t0=ref_t0,
        max_cumulative_drift_cycles=max_drift,
        notes=tuple(notes),
    )


def resolve_half_cycle_alias(
    times_bjd: Sequence[float] | np.ndarray,
    t0: float,
    period: float,
    *,
    kinds: Sequence[str] | None = None,
    eccentricity_max: float = 0.05,
    phase_tol: float = 0.10,
    min_secondary_frac: float = 0.05,
) -> HalfCycleAliasResult:
    """Detect and resolve unmarked secondary minima clustering near phase 0.50 +/- 0.10.

    Designed for real historical archives (e.g. BAV R14 SW Lac, W UMa, AB And) where
    primary and secondary minima of near-circular contact/detached binaries are mixed
    without explicit primary/secondary labels. Uses half-period coherence P/2 to lock the
    true mean period before phase clustering, and guards against corrupting eccentric
    apsidal binaries whose secondary minima lie off phase 0.50 or drift anti-correlatedly.
    """
    t = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    n = t.size
    P = float(period)
    t0_f = float(t0)
    if n == 0:
        return HalfCycleAliasResult(
            kinds=(),
            aligned_times_bjd=np.zeros(0, dtype=np.float64),
            is_secondary=np.zeros(0, dtype=bool),
            n_reassigned=0,
            has_half_cycle_alias=False,
            secondary_phase_median=None,
            diagnostics={},
        )
    if not math.isfinite(P) or P <= 0.0:
        raise ValueError("period must be a finite positive float.")

    # Identify explicitly labeled vs unmarked timings
    explicit_pri = np.zeros(n, dtype=bool)
    explicit_sec = np.zeros(n, dtype=bool)
    raw_kinds: list[str] = []
    if kinds is not None:
        for k in kinds:
            ks = str(k or "").lower().strip()
            raw_kinds.append(ks)
        if len(raw_kinds) != n:
            raise ValueError("kinds length must match times_bjd length.")
        for i, ks in enumerate(raw_kinds):
            if "secondary" in ks or ks in {"sec", "min2", "ii"}:
                explicit_sec[i] = True
            elif "primary" in ks or ks in {"pri", "min1", "i"}:
                explicit_pri[i] = True
    else:
        raw_kinds = ["minimum"] * n
    unmarked = (~explicit_pri) & (~explicit_sec)

    # Half-period coherence locks both phase 0.0 and 0.50 simultaneously even under catalog dP drift!
    t_s = np.sort(t)
    p_half_coh, r_half, r_half_orig = _global_coherence_period(t_s, t0_f, 0.5 * P, max_rel_dp=4.0e-3)
    use_half_coh = (r_half >= max(0.70, r_half_orig + 0.01)) and (abs(2.0 * p_half_coh - P) / P <= 0.01)
    p_use = (2.0 * p_half_coh) if use_half_coh else P

    # Anchor phase zero-point near primary cluster around t0
    phi_raw = np.mod((t - t0_f) / p_use, 1.0)
    # Estimate small residual phase offset of the cluster nearest 0.0
    near0_mask = explicit_pri if int(np.sum(explicit_pri)) >= 3 else (np.minimum(phi_raw, 1.0 - phi_raw) <= 0.20)
    if int(np.sum(near0_mask)) >= 2:
        phi_near0 = ((phi_raw[near0_mask] + 0.5) % 1.0) - 0.5
        phi_zero = float(np.median(phi_near0))
    else:
        phi_zero = 0.0

    phi = np.mod(phi_raw - phi_zero, 1.0)
    d_pri = np.minimum(phi, 1.0 - phi)
    d_sec = np.abs(phi - 0.5)

    cand_off_pri = unmarked & (d_pri > 0.20)
    cand_near_half = unmarked & (d_sec <= float(phase_tol))
    n_unmarked = int(np.sum(unmarked))
    min_needed = max(2, int(math.ceil(float(min_secondary_frac) * max(n_unmarked, 1))))

    med_sec_phase: float | None = None
    ecc_guard_triggered = False
    apsidal_guard_triggered = False
    max_ecc_phase_off = (2.0 * float(eccentricity_max) / math.pi) + 0.015

    if int(np.sum(cand_off_pri)) >= min_needed:
        med_sec_phase = float(np.median(phi[cand_off_pri]))
        # Guard 1: Eccentric binary with secondary systematically displaced from 0.50
        if abs(med_sec_phase - 0.5) > max_ecc_phase_off:
            ecc_guard_triggered = True
        # Guard 2: Significant anti-correlated apsidal precession separating secondary phase over time
        if not ecc_guard_triggered and int(np.sum(cand_near_half)) >= 4 and int(np.sum(unmarked & (d_pri <= float(phase_tol)))) >= 4:
            t_sec_c = t[cand_near_half]
            ph_sec_c = phi[cand_near_half] - 0.5
            t_pri_c = t[unmarked & (d_pri <= float(phase_tol))]
            ph_pri_c = ((phi[unmarked & (d_pri <= float(phase_tol))] + 0.5) % 1.0) - 0.5
            if float(np.ptp(t_sec_c)) > 0.0 and float(np.ptp(t_pri_c)) > 0.0:
                sp_s = float(np.polyfit(t_sec_c - np.mean(t_sec_c), ph_sec_c, 1)[0])
                sp_p = float(np.polyfit(t_pri_c - np.mean(t_pri_c), ph_pri_c, 1)[0])
                span_ov = min(float(np.ptp(t_sec_c)), float(np.ptp(t_pri_c)))
                # Interpolate secondary phases onto overlapping primary times to confirm genuine anti-correlation
                # (prevents in-phase sinusoidal LTTE / Applegate O-C curves from falsely triggering!)
                ord_s = np.argsort(t_sec_c)
                ts_o, ps_o = t_sec_c[ord_s], ph_sec_c[ord_s] - float(np.mean(ph_sec_c))
                pp_c = ph_pri_c - float(np.mean(ph_pri_c))
                ov = (t_pri_c >= ts_o[0]) & (t_pri_c <= ts_o[-1])
                corr_ps = 0.0
                if int(np.sum(ov)) >= 4:
                    ps_interp = np.interp(t_pri_c[ov], ts_o, ps_o)
                    pp_ov = pp_c[ov]
                    denom = math.sqrt(float(np.sum(pp_ov * pp_ov) * np.sum(ps_interp * ps_interp)))
                    if denom > 1.0e-15:
                        corr_ps = float(np.sum(pp_ov * ps_interp) / denom)
                if (sp_s * sp_p < 0.0) and (abs(sp_s - sp_p) * span_ov > 0.04) and (corr_ps < -0.50):
                    apsidal_guard_triggered = True

    has_alias = bool(
        (not ecc_guard_triggered)
        and (not apsidal_guard_triggered)
        and (int(np.sum(cand_near_half)) >= min_needed)
    )

    is_sec_out = explicit_sec.copy()
    kinds_out: list[str] = []
    n_reassigned = 0
    for i in range(n):
        if explicit_sec[i]:
            kinds_out.append("secondary_minimum")
        elif explicit_pri[i]:
            kinds_out.append("primary_minimum")
        elif has_alias and cand_near_half[i]:
            is_sec_out[i] = True
            kinds_out.append("secondary_minimum")
            n_reassigned += 1
        elif has_alias:
            kinds_out.append("primary_minimum")
        else:
            kinds_out.append(raw_kinds[i] or "minimum")

    aligned = np.where(is_sec_out, t - 0.5 * P, t) if (has_alias or np.any(explicit_sec)) else t.copy()
    return HalfCycleAliasResult(
        kinds=tuple(kinds_out),
        aligned_times_bjd=aligned,
        is_secondary=is_sec_out,
        n_reassigned=int(n_reassigned),
        has_half_cycle_alias=has_alias,
        secondary_phase_median=med_sec_phase,
        diagnostics={
            "p_coherent_used": float(p_use),
            "r_half_period": float(r_half),
            "phi_zero_offset": float(phi_zero),
            "n_off_primary_candidates": int(np.sum(cand_off_pri)),
            "n_near_half_candidates": int(np.sum(cand_near_half)),
            "eccentric_secondary_offset_detected": ecc_guard_triggered,
            "apsidal_drift_detected": apsidal_guard_triggered,
        },
    )


# ---------------------------------------------------------------------------
# Profile MLE jitter & information criteria helpers
# ---------------------------------------------------------------------------


def _gaussian_logl(residuals: np.ndarray, sigma_obs: np.ndarray, sigma_jit: float) -> float:
    var = sigma_obs * sigma_obs + float(sigma_jit) ** 2
    var = np.maximum(var, 1.0e-18)
    return float(-0.5 * np.sum((residuals * residuals) / var + np.log(2.0 * np.pi * var)))


def _profile_sigma_jit(residuals: np.ndarray, sigma_obs: np.ndarray) -> tuple[float, float]:
    """Find exact MLE sigma_jit >= 0 maximizing Gaussian log-likelihood for given residuals."""
    r2 = residuals * residuals
    s2 = np.maximum(sigma_obs * sigma_obs, 1.0e-18)
    ll0 = float(-0.5 * np.sum(r2 / s2 + np.log(2.0 * np.pi * s2)))

    # Quick derivative test at sigma_jit = 0: d(logL)/d(jit^2)|0 = 0.5 * sum((r2 - s2)/s2^2)
    grad0 = float(np.sum((r2 - s2) / (s2 * s2)))
    if grad0 <= 0.0:
        return 0.0, ll0

    rms = max(float(np.sqrt(np.mean(r2))), float(np.median(sigma_obs)), 1.0e-7)
    lo_log = math.log(max(float(np.min(sigma_obs)) * 1.0e-4, 1.0e-10))
    hi_log = math.log(max(rms * 8.0, 1.0e-4))
    res = minimize_scalar(
        lambda lj: -_gaussian_logl(residuals, sigma_obs, math.exp(lj)),
        bounds=(lo_log, hi_log),
        method="bounded",
    )
    if res.success:
        jit_opt = math.exp(float(res.x))
        ll_opt = -float(res.fun)
        if ll_opt > ll0:
            return jit_opt, ll_opt
    return 0.0, ll0


def _compute_ic(logl: float, n_obs: int, n_params: int) -> tuple[float, float]:
    """Return (AICc, BIC)."""
    k = float(n_params)
    n = max(float(n_obs), 1.0)
    aic = -2.0 * logl + 2.0 * k
    aicc = aic + (2.0 * k * (k + 1.0)) / max(n - k - 1.0, 1.0)
    bic = -2.0 * logl + k * math.log(max(n, 2.0))
    return float(aicc), float(bic)


def _solve_linear_with_jitter(
    X: np.ndarray,
    y: np.ndarray,
    sigma_obs: np.ndarray,
    n_iter: int = 6,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Alternating exact WLS + exact profile MLE sigma_jit for linear model y = X @ beta."""
    n, p = X.shape
    jit = 0.0
    beta = np.zeros(p, dtype=np.float64)
    ridge = 1.0e-14 * np.eye(p)
    for _ in range(n_iter):
        var = np.maximum(sigma_obs * sigma_obs + jit * jit, 1.0e-18)
        w = 1.0 / var
        A = X.T @ (X * w[:, None]) + ridge
        rhs = X.T @ (y * w)
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        resid = y - X @ beta
        new_jit, ll = _profile_sigma_jit(resid, sigma_obs)
        if abs(new_jit - jit) <= 1.0e-7 * max(jit, 1.0e-6):
            jit = new_jit
            break
        jit = new_jit

    resid = y - X @ beta
    jit, ll = _profile_sigma_jit(resid, sigma_obs)
    var = np.maximum(sigma_obs * sigma_obs + jit * jit, 1.0e-18)
    w = 1.0 / var
    try:
        cov = np.linalg.inv(X.T @ (X * w[:, None]) + ridge)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(X.T @ (X * w[:, None]))
    return beta, cov, jit, ll


def _build_fit_obj(
    name: str,
    y: np.ndarray,
    y_hat: np.ndarray,
    sigma_obs: np.ndarray,
    sigma_jit: float,
    logl: float,
    n_phys_params: int,
    params: dict[str, float],
    param_errors: dict[str, float],
    derived: dict[str, float] | None = None,
    converged: bool = True,
) -> OcModelFit:
    resid = y - y_hat
    n = y.size
    n_total = n_phys_params + 1  # +1 for sigma_jit
    var = np.maximum(sigma_obs * sigma_obs + sigma_jit * sigma_jit, 1.0e-18)
    chi2 = float(np.sum((resid * resid) / var))
    dof = max(n - n_phys_params, 1)
    chi2_red = chi2 / float(dof)
    aicc, bic = _compute_ic(logl, n, n_total)
    rms = float(np.sqrt(np.mean(resid * resid))) if n > 0 else 0.0
    return OcModelFit(
        name=name,
        n_obs=int(n),
        n_params=int(n_total),
        log_likelihood=float(logl),
        chi2=float(chi2),
        chi2_red=float(chi2_red),
        aicc=aicc,
        bic=bic,
        sigma_jit_days=float(sigma_jit),
        rms_resid_days=rms,
        params=params,
        param_errors=param_errors,
        predictions_days=y_hat,
        residuals_days=resid,
        derived=derived or {},
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Individual Physical O-C Model Fitters
# ---------------------------------------------------------------------------


def fit_linear_oc(
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
) -> OcModelFit:
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    e_c = float(np.mean(e))
    scale = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale
    X = np.column_stack([np.ones(e.size), u])
    beta, cov, jit, ll = _solve_linear_with_jitter(X, y, s)
    y_hat = X @ beta

    dp = float(beta[1] / scale)
    dp_err = float(math.sqrt(max(cov[1, 1], 0.0)) / scale)
    # Transform intercept back to E=0: dT0 = beta0 - dp * e_c
    dt0 = float(beta[0] - dp * e_c)
    g = np.array([1.0, -e_c / scale])
    dt0_err = float(math.sqrt(max(float(g @ cov @ g), 0.0)))

    return _build_fit_obj(
        "linear",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=2,
        params={"dT0_days": dt0, "dP_days": dp},
        param_errors={"dT0_days": dt0_err, "dP_days": dp_err},
        derived={"T0_updated": float(t0) + dt0, "P_updated": float(period) + dp},
    )


def fit_quadratic_oc(
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
) -> OcModelFit:
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    e_c = float(np.mean(e))
    scale = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale
    X = np.column_stack([np.ones(e.size), u, u * u])
    beta, cov, jit, ll = _solve_linear_with_jitter(X, y, s)
    y_hat = X @ beta

    q = float(beta[2] / (scale * scale))
    q_err = float(math.sqrt(max(cov[2, 2], 0.0)) / (scale * scale))
    dp_at_0 = float(beta[1] / scale - 2.0 * q * e_c)
    g_dp = np.array([0.0, 1.0 / scale, -2.0 * e_c / (scale * scale)])
    dp_err = float(math.sqrt(max(float(g_dp @ cov @ g_dp), 0.0)))
    dt0 = float(beta[0] - beta[1] * (e_c / scale) + beta[2] * (e_c / scale) ** 2)
    g_dt0 = np.array([1.0, -e_c / scale, (e_c / scale) ** 2])
    dt0_err = float(math.sqrt(max(float(g_dt0 @ cov @ g_dt0), 0.0)))

    P = float(period)
    dpdt = (2.0 * q) / P  # dimensionless (d/d or s/s)
    dpdt_err = (2.0 * q_err) / P
    dpdt_s_per_yr = dpdt * SECONDS_PER_YEAR
    dpdt_s_per_yr_err = dpdt_err * SECONDS_PER_YEAR
    dpdt_over_p_per_yr = (dpdt / P) * DAYS_PER_JULIAN_YEAR
    tau_yr = (P / abs(dpdt) / DAYS_PER_JULIAN_YEAR) if abs(dpdt) > 1.0e-18 else float("inf")

    return _build_fit_obj(
        "quadratic",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=3,
        params={"dT0_days": dt0, "dP_days": dp_at_0, "Q_days_per_cycle2": q},
        param_errors={"dT0_days": dt0_err, "dP_days": dp_err, "Q_days_per_cycle2": q_err},
        derived={
            "T0_updated": float(t0) + dt0,
            "P_updated": P + dp_at_0,
            "dP_dt": dpdt,
            "dP_dt_err": dpdt_err,
            "dP_dt_s_per_yr": dpdt_s_per_yr,
            "dP_dt_s_per_yr_err": dpdt_s_per_yr_err,
            "dP_dt_over_P_per_yr": dpdt_over_p_per_yr,
            "tau_yr": tau_yr,
            "Q_sigma": abs(q) / max(q_err, 1.0e-18),
        },
    )


def fit_cubic_oc(
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
) -> OcModelFit:
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    e_c = float(np.mean(e))
    scale = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale
    X = np.column_stack([np.ones(e.size), u, u * u, u * u * u])
    beta, cov, jit, ll = _solve_linear_with_jitter(X, y, s)
    y_hat = X @ beta

    c3 = float(beta[3] / (scale ** 3))
    c3_err = float(math.sqrt(max(cov[3, 3], 0.0)) / (scale ** 3))
    q_c = float(beta[2] / (scale ** 2))
    q_err = float(math.sqrt(max(cov[2, 2], 0.0)) / (scale ** 2))
    dp_c = float(beta[1] / scale)
    dp_err = float(math.sqrt(max(cov[1, 1], 0.0)) / scale)

    return _build_fit_obj(
        "cubic",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=4,
        params={
            "dT0_center_days": float(beta[0]),
            "dP_center_days": dp_c,
            "Q_center_days_per_cycle2": q_c,
            "C3_days_per_cycle3": c3,
            "E_center": e_c,
        },
        param_errors={
            "dT0_center_days": float(math.sqrt(max(cov[0, 0], 0.0))),
            "dP_center_days": dp_err,
            "Q_center_days_per_cycle2": q_err,
            "C3_days_per_cycle3": c3_err,
        },
        derived={"T0_ref": float(t0), "P_ref": float(period)},
    )


def _candidate_periods(
    times: np.ndarray,
    resid_linear: np.ndarray,
    eff_err: np.ndarray,
    period_star: float,
    max_candidates: int = 6,
) -> list[float]:
    """Identify candidate modulation periods using Lomb-Scargle + coarse long-period coverage."""
    span = float(np.ptp(times))
    if span <= 0:
        return []
    dt_pos = np.diff(np.sort(times))
    dt_pos = dt_pos[dt_pos > 0]
    dt_med = float(np.median(dt_pos)) if dt_pos.size > 0 else period_star
    p_min = max(2.2 * dt_med, 4.0 * period_star, span / 80.0)
    p_max = max(1.8 * span, p_min * 2.0)
    if p_min >= p_max:
        return [max(span * 0.8, period_star * 10.0)]

    f_min = 1.0 / p_max
    f_max = 1.0 / p_min
    n_f = int(np.clip(5.0 * span * (f_max - f_min), 120, 2000))
    freqs = np.linspace(f_min, f_max, n_f)
    ls = LombScargle(times, resid_linear, dy=eff_err)
    power = np.nan_to_num(ls.power(freqs), nan=0.0, posinf=0.0, neginf=0.0)

    # Pick well-separated local maxima in frequency space
    cands: list[float] = []
    order = np.argsort(power)[::-1]
    min_df = 0.6 / span
    picked_f: list[float] = []
    for idx in order:
        f = float(freqs[idx])
        if all(abs(f - pf) >= min_df for pf in picked_f):
            picked_f.append(f)
            cands.append(1.0 / f)
            if len(cands) >= max_candidates - 2:
                break

    # Always include long-period anchors around 0.65*span and 1.2*span in case linear trend absorbed power
    for frac in (0.65, 1.15):
        p_long = frac * span
        if p_min <= p_long <= p_max and all(abs(p_long - cp) / max(cp, 1.0) > 0.15 for cp in cands):
            cands.append(p_long)
    return cands[:max_candidates]


def fit_ltte_circular_oc(
    times_bjd: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    period_star: float,
    lin_fit: OcModelFit | None = None,
    warm_start: OcModelFit | None = None,
) -> OcModelFit:
    t = np.asarray(times_bjd, dtype=np.float64)
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    t_c = float(np.mean(t))
    dt = t - t_c
    e_c = float(np.mean(e))
    scale_e = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale_e
    span = max(float(np.ptp(t)), 1.0)

    def _design(p_mod: float) -> np.ndarray:
        ang = (2.0 * np.pi / max(p_mod, 1.0e-5)) * dt
        return np.column_stack([np.ones(t.size), u, np.cos(ang), np.sin(ang)])

    p_lo = max(3.0 * period_star, span / 100.0)
    p_hi = max(2.2 * span, p_lo * 2.0)

    if warm_start is not None and ("P_mod_days" in warm_start.params or "P_3_days" in warm_start.params):
        p_ws = float(warm_start.params.get("P_mod_days", warm_start.params.get("P_3_days", 0.5 * span)))
        best_p = float(np.clip(p_ws, p_lo * 1.01, p_hi * 0.99))
        best_beta, _, best_jit, best_ll = _solve_linear_with_jitter(_design(best_p), y, s, n_iter=3)
        n_outer = 1
        max_fev = 90
    else:
        if lin_fit is None:
            lin_fit = fit_linear_oc(e, y, s, t0=float(t[0]), period=period_star)
        eff_s = np.sqrt(s * s + lin_fit.sigma_jit_days ** 2)
        cands = _candidate_periods(t, lin_fit.residuals_days, eff_s, period_star)

        best_p = cands[0] if cands else span * 0.8
        best_ll = -float("inf")
        best_beta = np.zeros(4)
        best_jit = lin_fit.sigma_jit_days

        for p0 in cands:
            p0_c = float(np.clip(p0, p_lo, p_hi))
            beta, _, jit, ll = _solve_linear_with_jitter(_design(p0_c), y, s, n_iter=3)
            if ll > best_ll:
                best_ll = ll
                best_p = p0_c
                best_beta = beta
                best_jit = jit
        n_outer = 2
        max_fev = 200

    # Polish log(P_mod) + linear parameters via alternating NLSQ + jitter MLE
    jit = best_jit
    p_cur = best_p
    beta_cur = best_beta
    ll = best_ll
    for _ in range(n_outer):
        inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))

        def resid_nl(par: np.ndarray) -> np.ndarray:
            lp = float(par[0])
            pm = math.exp(lp)
            yhat = _design(pm) @ par[1:]
            return (yhat - y) * inv_sig

        p_init = np.concatenate([[math.log(np.clip(p_cur, p_lo * 1.01, p_hi * 0.99))], beta_cur])
        lb = [math.log(p_lo), -np.inf, -np.inf, -np.inf, -np.inf]
        ub = [math.log(p_hi), np.inf, np.inf, np.inf, np.inf]
        res = least_squares(resid_nl, p_init, bounds=(lb, ub), method="trf", max_nfev=max_fev)
        p_cur = math.exp(float(res.x[0]))
        beta_cur = res.x[1:]
        y_hat = _design(p_cur) @ beta_cur
        jit, ll = _profile_sigma_jit(y - y_hat, s)

    X_opt = _design(p_cur)
    y_hat = X_opt @ beta_cur
    # Full 5-parameter Jacobian covariance for [log_P, c0, c1, Ac, As]
    inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
    ang = (2.0 * np.pi / p_cur) * dt
    ac, as_ = float(beta_cur[2]), float(beta_cur[3])
    # d(Ac cos + As sin)/d(log P) = (-Ac sin + As cos) * (-ang)
    d_dlogp = (-ac * np.sin(ang) + as_ * np.cos(ang)) * (-ang)
    J = np.column_stack([d_dlogp, X_opt]) * inv_sig[:, None]
    try:
        cov = np.linalg.inv(J.T @ J + 1.0e-12 * np.eye(5))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(J.T @ J)

    k_amp = math.hypot(ac, as_)
    phi0 = math.atan2(-as_, ac)
    p_err = float(p_cur * math.sqrt(max(cov[0, 0], 0.0)))
    if k_amp > 1.0e-12:
        g_k = np.array([0.0, 0.0, 0.0, ac / k_amp, as_ / k_amp])
        k_err = float(math.sqrt(max(float(g_k @ cov @ g_k), 0.0)))
    else:
        k_err = float(math.sqrt(max(cov[3, 3] + cov[4, 4], 0.0)))
    a12_au, f_m3 = third_body_mass_function(k_amp, p_cur)

    return _build_fit_obj(
        "ltte_circular",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=5,
        params={
            "K_days": k_amp,
            "P_mod_days": p_cur,
            "phi0_rad": phi0,
            "dT0_center_days": float(beta_cur[0]),
            "dP_days": float(beta_cur[1] / scale_e),
        },
        param_errors={
            "K_days": k_err,
            "P_mod_days": p_err,
            "dP_days": float(math.sqrt(max(cov[2, 2], 0.0)) / scale_e),
        },
        derived={
            "n_cycles": span / max(p_cur, 1.0e-6),
            "a12_sini_au": a12_au,
            "mass_function_msun": f_m3,
            "K_sigma": k_amp / max(k_err, 1.0e-18),
        },
    )


def fit_ltte_keplerian_oc(
    times_bjd: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    period_star: float,
    circ_fit: OcModelFit | None = None,
    warm_start: OcModelFit | None = None,
) -> OcModelFit:
    """Full Irwin (1952/1959) eccentric third-body LTTE solver with mass function f(m3)."""
    t = np.asarray(times_bjd, dtype=np.float64)
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    e_c = float(np.mean(e))
    scale_e = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale_e
    span = max(float(np.ptp(t)), 1.0)
    t_mid = float(np.median(t))

    p_lo = max(3.0 * period_star, span / 100.0)
    p_hi = max(2.2 * span, p_lo * 2.0)

    # Parameterization: [log_P3, A_ltte, sqrt_e_cos_w, sqrt_e_sin_w, phi_p, c0, c1]
    def _unpack(par: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
        p3 = math.exp(float(par[0]))
        a_ltte = float(par[1])
        se_c = float(par[2])
        se_s = float(par[3])
        ecc = min(se_c * se_c + se_s * se_s, 0.92)
        omega = math.atan2(se_s, se_c)
        tp = t_mid + float(par[4]) * p3
        return p3, a_ltte, ecc, omega, tp, float(par[5]), float(par[6])

    def _eval(par: np.ndarray) -> np.ndarray:
        p3, a_ltte, ecc, omega, tp, c0, c1 = _unpack(par)
        return c0 + c1 * u + irwin_ltte_delay(t, a_ltte, p3, ecc, omega, tp)

    use_ws = warm_start is not None and ("P_3_days" in warm_start.params and "A_ltte_days" in warm_start.params)
    if use_ws and warm_start is not None:
        ws_p = warm_start.params
        p0_init = float(np.clip(ws_p["P_3_days"], p_lo * 1.02, p_hi * 0.98))
        k0_init = max(float(ws_p["A_ltte_days"]), 1.0e-6)
        e_ws = float(np.clip(ws_p.get("e_3", 0.1), 1.0e-4, 0.90))
        w_ws = float(ws_p.get("omega_3_rad", 0.0))
        tp_ws = float(ws_p.get("T_p_bjd", t_mid))
        ph_ws = ((tp_ws - t_mid) / p0_init + 0.5) % 1.0 - 0.5
        c0_init = float(ws_p.get("dT0_center_days", float(np.median(y))))
        c1_init = float(ws_p.get("dP_days", 0.0) * scale_e)
        jit_base = float(warm_start.sigma_jit_days)
        starts = [(e_ws, w_ws, ph_ws)]
        screen_fev = 95
        n_outer = 1
        polish_fev = 75
    else:
        if circ_fit is None:
            circ_fit = fit_ltte_circular_oc(t, e, y, s, period_star=period_star)
        p0_init = float(np.clip(circ_fit.params["P_mod_days"], p_lo * 1.02, p_hi * 0.98))
        k0_init = max(float(circ_fit.params["K_days"]), float(np.std(y)) * 0.5, 1.0e-5)
        c0_init = float(circ_fit.params["dT0_center_days"])
        c1_init = float(circ_fit.params["dP_days"] * scale_e)
        jit_base = circ_fit.sigma_jit_days
        k_sig_c = float(circ_fit.derived.get("K_sigma", 0.0))
        if k_sig_c < 2.0:
            # Weak/null circular signal: screen with 2 lightweight starts so null stars run ~15x faster
            starts = [(0.10, 0.0, 0.0), (0.50, 0.5 * math.pi, 0.25)]
            screen_fev = 40
            n_outer = 1
            polish_fev = 50
        else:
            starts = [
                (0.05, 0.0, 0.0),
                (0.35, 0.0, 0.0),
                (0.35, 0.5 * math.pi, 0.25),
                (0.35, math.pi, 0.5),
                (0.65, 0.25 * math.pi, -0.25),
                (0.65, -0.5 * math.pi, 0.1),
            ]
            screen_fev = 85
            n_outer = 2
            polish_fev = 180

    inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit_base * jit_base, 1.0e-18))

    lb = [math.log(p_lo), 0.0, -0.95, -0.95, -1.0, -np.inf, -np.inf]
    ub = [math.log(p_hi), max(5.0 * float(np.ptp(y)), k0_init * 10.0, 1.0), 0.95, 0.95, 1.0, np.inf, np.inf]

    best_res = None
    best_cost = float("inf")
    for e_s, w_s, ph_s in starts:
        se = math.sqrt(e_s)
        p_try = np.array(
            [math.log(p0_init), k0_init, se * math.cos(w_s), se * math.sin(w_s), ph_s, c0_init, c1_init],
            dtype=np.float64,
        )
        p_try = np.clip(p_try, np.asarray(lb) + 1.0e-7, np.asarray(ub) - 1.0e-7)
        try:
            res = least_squares(
                lambda p: (_eval(p) - y) * inv_sig,
                p_try,
                bounds=(lb, ub),
                method="trf",
                ftol=1.0e-6,
                xtol=1.0e-6,
                max_nfev=screen_fev,
            )
            if res.cost < best_cost and np.all(np.isfinite(res.x)):
                best_cost = float(res.cost)
                best_res = res
        except Exception:
            continue

    if best_res is None:
        return circ_fit if circ_fit is not None else fit_ltte_circular_oc(t, e, y, s, period_star=period_star)

    # Outer jitter MLE refinement
    p_opt = best_res.x
    y_hat = _eval(p_opt)
    jit, ll = _profile_sigma_jit(y - y_hat, s)
    for _ in range(n_outer):
        inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
        res = least_squares(
            lambda p: (_eval(p) - y) * inv_sig,
            p_opt,
            bounds=(lb, ub),
            method="trf",
            ftol=1.0e-7,
            xtol=1.0e-7,
            max_nfev=polish_fev,
        )
        p_opt = res.x
        y_hat = _eval(p_opt)
        jit, ll = _profile_sigma_jit(y - y_hat, s)
        best_res = res

    p3, a_ltte, ecc, omega, tp, c0, c1 = _unpack(p_opt)
    k_irwin = a_ltte * math.sqrt(max(1.0 - (ecc * math.cos(omega)) ** 2, 0.01))
    a12_au, f_m3 = third_body_mass_function(a_ltte, p3)

    # Parameter covariance from NLSQ Jacobian
    J = best_res.jac
    try:
        cov = np.linalg.inv(J.T @ J + 1.0e-11 * np.eye(p_opt.size))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(J.T @ J)
    p3_err = float(p3 * math.sqrt(max(cov[0, 0], 0.0)))
    a_err = float(math.sqrt(max(cov[1, 1], 0.0)))
    # Delta-method error on e = x^2 + y^2
    g_e = np.zeros(p_opt.size)
    g_e[2] = 2.0 * float(p_opt[2])
    g_e[3] = 2.0 * float(p_opt[3])
    e_err = float(math.sqrt(max(float(g_e @ cov @ g_e), 0.0)))

    return _build_fit_obj(
        "ltte_keplerian",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=7,
        params={
            "A_ltte_days": a_ltte,
            "K_days": k_irwin,
            "P_3_days": p3,
            "e_3": ecc,
            "omega_3_rad": omega,
            "T_p_bjd": tp,
            "dT0_center_days": c0,
            "dP_days": c1 / scale_e,
        },
        param_errors={
            "A_ltte_days": a_err,
            "K_days": a_err,
            "P_3_days": p3_err,
            "e_3": e_err,
        },
        derived={
            "n_cycles": span / max(p3, 1.0e-6),
            "a12_sini_au": a12_au,
            "mass_function_msun": f_m3,
            "K_sigma": k_irwin / max(a_err, 1.0e-18),
        },
        converged=bool(best_res.success),
    )


def fit_quadratic_plus_ltte_oc(
    times_bjd: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    period_star: float,
    quad_fit: OcModelFit | None = None,
    warm_start: OcModelFit | None = None,
) -> OcModelFit:
    """Simultaneous secular quadratic dP/dt + circular LTTE model."""
    t = np.asarray(times_bjd, dtype=np.float64)
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    t_c = float(np.mean(t))
    dt = t - t_c
    e_c = float(np.mean(e))
    scale_e = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale_e
    span = max(float(np.ptp(t)), 1.0)

    def _design(pm: float) -> np.ndarray:
        ang = (2.0 * np.pi / max(pm, 1.0e-5)) * dt
        return np.column_stack([np.ones(t.size), u, u * u, np.cos(ang), np.sin(ang)])

    p_lo = max(3.0 * period_star, span / 100.0)
    p_hi = max(1.8 * span, p_lo * 2.0)

    if warm_start is not None and "P_mod_days" in warm_start.params:
        best_p = float(np.clip(warm_start.params["P_mod_days"], p_lo * 1.01, p_hi * 0.99))
        best_beta, _, best_jit, best_ll = _solve_linear_with_jitter(_design(best_p), y, s, n_iter=3)
        n_outer = 1
        max_fev = 90
    else:
        if quad_fit is None:
            quad_fit = fit_quadratic_oc(e, y, s, t0=float(t[0]), period=period_star)
        eff_s = np.sqrt(s * s + quad_fit.sigma_jit_days ** 2)
        cands = _candidate_periods(t, quad_fit.residuals_days, eff_s, period_star)

        best_p = float(np.clip(cands[0], p_lo, p_hi)) if cands else 0.5 * span
        best_ll = -float("inf")
        best_beta = np.zeros(5)
        best_jit = quad_fit.sigma_jit_days

        for p0 in cands:
            p0_c = float(np.clip(p0, p_lo, p_hi))
            beta, _, jit, ll = _solve_linear_with_jitter(_design(p0_c), y, s, n_iter=3)
            if ll > best_ll:
                best_ll = ll
                best_p = p0_c
                best_beta = beta
                best_jit = jit
        n_outer = 2
        max_fev = 200

    jit = best_jit
    p_cur = best_p
    beta_cur = best_beta
    ll = best_ll
    for _ in range(n_outer):
        inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
        p_init = np.concatenate([[math.log(np.clip(p_cur, p_lo * 1.01, p_hi * 0.99))], beta_cur])
        lb = [math.log(p_lo), -np.inf, -np.inf, -np.inf, -np.inf, -np.inf]
        ub = [math.log(p_hi), np.inf, np.inf, np.inf, np.inf, np.inf]
        res = least_squares(
            lambda par: (_design(math.exp(float(par[0]))) @ par[1:] - y) * inv_sig,
            p_init,
            bounds=(lb, ub),
            method="trf",
            max_nfev=max_fev,
        )
        p_cur = math.exp(float(res.x[0]))
        beta_cur = res.x[1:]
        y_hat = _design(p_cur) @ beta_cur
        jit, ll = _profile_sigma_jit(y - y_hat, s)

    X_opt = _design(p_cur)
    y_hat = X_opt @ beta_cur
    q = float(beta_cur[2] / (scale_e * scale_e))
    ac, as_ = float(beta_cur[3]), float(beta_cur[4])
    k_amp = math.hypot(ac, as_)
    dpdt = (2.0 * q) / float(period_star)
    a12_au, f_m3 = third_body_mass_function(k_amp, p_cur)

    # Approximate errors via local Jacobian
    inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
    ang = (2.0 * np.pi / p_cur) * dt
    d_dlogp = (-ac * np.sin(ang) + as_ * np.cos(ang)) * (-ang)
    J = np.column_stack([d_dlogp, X_opt]) * inv_sig[:, None]
    try:
        cov = np.linalg.inv(J.T @ J + 1.0e-11 * np.eye(6))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(J.T @ J)
    q_err = float(math.sqrt(max(cov[3, 3], 0.0)) / (scale_e * scale_e))
    p_err = float(p_cur * math.sqrt(max(cov[0, 0], 0.0)))
    k_err = float(math.sqrt(max(cov[4, 4] + cov[5, 5], 0.0)))

    return _build_fit_obj(
        "quadratic_plus_ltte",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=6,
        params={
            "Q_days_per_cycle2": q,
            "K_days": k_amp,
            "P_mod_days": p_cur,
            "phi0_rad": math.atan2(-as_, ac),
            "dT0_center_days": float(beta_cur[0]),
            "dP_center_days": float(beta_cur[1] / scale_e),
        },
        param_errors={"Q_days_per_cycle2": q_err, "K_days": k_err, "P_mod_days": p_err},
        derived={
            "dP_dt": dpdt,
            "dP_dt_s_per_yr": dpdt * SECONDS_PER_YEAR,
            "n_cycles": span / max(p_cur, 1.0e-6),
            "a12_sini_au": a12_au,
            "mass_function_msun": f_m3,
        },
    )


def fit_piecewise_jump_oc(
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
) -> OcModelFit:
    """Abrupt change-point period jump: dT0 + dP1*E + DeltaP*max(0, E - E_jump)."""
    e = np.asarray(epochs, dtype=np.float64)
    y = np.asarray(oc_days, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    e_min, e_max = float(np.min(e)), float(np.max(e))
    e_span = max(e_max - e_min, 1.0)
    e_c = float(np.mean(e))
    scale = max(float(np.std(e)), 1.0)
    u = (e - e_c) / scale

    def _design(e_brk: float) -> np.ndarray:
        hinge = np.maximum(0.0, (e - e_brk) / scale)
        return np.column_stack([np.ones(e.size), u, hinge])

    # Grid search break epoch over interior 15% - 85% of baseline (requiring >=3 pts each side)
    grid = np.linspace(e_min + 0.15 * e_span, e_max - 0.15 * e_span, 35)
    best_eb = 0.5 * (e_min + e_max)
    best_ll = -float("inf")
    best_beta = np.zeros(3)
    best_cov = np.eye(3)
    best_jit = 0.0

    for eb in grid:
        if int(np.sum(e < eb)) < 3 or int(np.sum(e > eb)) < 3:
            continue
        beta, cov, jit, ll = _solve_linear_with_jitter(_design(float(eb)), y, s, n_iter=2)
        if ll > best_ll:
            best_ll = ll
            best_eb = float(eb)
            best_beta = beta
            best_cov = cov
            best_jit = jit

    # Fine local grid polish around best_eb
    step = 0.7 * e_span / 34.0
    for eb in np.linspace(max(e_min + 0.1 * e_span, best_eb - step), min(e_max - 0.1 * e_span, best_eb + step), 11):
        if int(np.sum(e < eb)) < 3 or int(np.sum(e > eb)) < 3:
            continue
        beta, cov, jit, ll = _solve_linear_with_jitter(_design(float(eb)), y, s, n_iter=4)
        if ll > best_ll:
            best_ll = ll
            best_eb = float(eb)
            best_beta = beta
            best_cov = cov
            best_jit = jit

    y_hat = _design(best_eb) @ best_beta
    dp1 = float(best_beta[1] / scale)
    delta_p = float(best_beta[2] / scale)
    delta_p_err = float(math.sqrt(max(best_cov[2, 2], 0.0)) / scale)
    t_jump_bjd = float(t0) + best_eb * float(period)

    return _build_fit_obj(
        "piecewise_jump",
        y,
        y_hat,
        s,
        best_jit,
        best_ll,
        n_phys_params=4,
        params={
            "dT0_center_days": float(best_beta[0]),
            "dP_before_days": dp1,
            "Delta_P_days": delta_p,
            "E_jump": best_eb,
        },
        param_errors={
            "dP_before_days": float(math.sqrt(max(best_cov[1, 1], 0.0)) / scale),
            "Delta_P_days": delta_p_err,
        },
        derived={
            "T_jump_bjd": t_jump_bjd,
            "Delta_P_over_P": delta_p / float(period),
            "Delta_P_sigma": abs(delta_p) / max(delta_p_err, 1.0e-18),
        },
    )


def gimenez_bastero_apsidal_delay(
    omega_rad: np.ndarray,
    ecc: float,
    period_s: float,
    is_secondary: np.ndarray | float,
) -> np.ndarray:
    """Exact Gimenez & Bastero (1995, Ap&SS 226, 99) O(e^5) apsidal motion eclipse delay (i=90 deg).

    Accurate to <5e-5 cycles even at high eccentricity (DI Her e=0.49, V477 Cyg e=0.33).
    `is_secondary` may be a boolean array or +/-1 sign array (+1 secondary, -1 primary).
    """
    w = np.asarray(omega_rad, dtype=np.float64)
    e = float(np.clip(ecc, 0.0, 0.90))
    if isinstance(is_secondary, np.ndarray) and is_secondary.dtype == bool:
        sgn = np.where(is_secondary, 1.0, -1.0)
    else:
        sgn = np.asarray(is_secondary, dtype=np.float64)
    e2 = e * e
    e3 = e2 * e
    e4 = e2 * e2
    e5 = e4 * e
    t1 = sgn * 2.0 * e * np.cos(w)
    t2 = (0.75 * e2 + 0.125 * e4) * np.sin(2.0 * w)
    t3 = -sgn * (e3 / 3.0 + 0.125 * e5) * np.cos(3.0 * w)
    t4 = -(5.0 / 32.0) * e4 * np.sin(4.0 * w)
    t5 = sgn * (3.0 / 40.0) * e5 * np.cos(5.0 * w)
    return (float(period_s) / (2.0 * math.pi)) * (t1 + t2 + t3 + t4 + t5)


def compute_applegate_lanza_diagnostics(
    k_days: float,
    p_mod_days: float,
    p_orb_days: float,
    *,
    m1_msun: float = 1.0,
    m2_msun: float = 0.5,
    r2_rsun: float = 0.5,
    l2_lsun: float = 0.05,
) -> dict[str, float | bool]:
    """Compute Applegate (1992) vs Lanza (2020) magnetic quadrupole modulation energetics.

    Returns delta_P/P, required Applegate energy ratio dE_App / E_rad (feasible if < 1.0),
    and Lanza (2020, MNRAS 491, 1820) non-axisymmetric spin-orbit feasibility (feasible if ratio < 50).
    """
    p_mod_s = max(float(p_mod_days) * SECONDS_PER_DAY, 1.0)
    p_orb_s = max(float(p_orb_days) * SECONDS_PER_DAY, 1.0)
    k_s = abs(float(k_days)) * SECONDS_PER_DAY
    dp_over_p = (2.0 * math.pi * k_s) / p_mod_s

    m1 = float(m1_msun) * M_SUN_KG
    m2 = float(m2_msun) * M_SUN_KG
    r2 = float(r2_rsun) * R_SUN_M
    l2 = float(l2_lsun) * L_SUN_W
    # Binary semi-major axis from Kepler's 3rd law
    a_m = ((G_SI * (m1 + m2) * (p_orb_s / (2.0 * math.pi)) ** 2)) ** (1.0 / 3.0)
    # Applegate (1992, ApJ 385, 621) Eq. 28: angular momentum transfer Delta J = (G M2^2 / R2) * (a/R2)^2 * (Delta P / (6 pi))
    # Note: Delta P has units of SECONDS (dp_over_p * p_orb_s) so Delta J has exact units of J*s (kg m^2 / s)!
    delta_p_s = dp_over_p * p_orb_s
    delta_j = (G_SI * m2 * m2 / max(r2, 1.0)) * ((a_m / max(r2, 1.0)) ** 2) * (delta_p_s / (6.0 * math.pi))
    # Shell moment of inertia I_s ~ (2/3) * M_shell * R_2^2 with M_shell ~ 0.1 M_2 (Applegate 1992 / Volschow+2016)
    m_shell = 0.1 * m2
    i_s = (2.0 / 3.0) * m_shell * r2 * r2
    omega_orb = 2.0 * math.pi / p_orb_s
    # Minimum kinetic energy change (assuming tidally locked shell spin ~ omega_orb and delta_Omega = delta_J / I_s)
    delta_e_app = (delta_j * delta_j) / max(2.0 * i_s, 1.0) + 0.01 * omega_orb * delta_j
    e_rad = max(l2 * p_mod_s, 1.0)
    energy_ratio = delta_e_app / e_rad
    return {
        "applegate_delta_P_over_P": float(dp_over_p),
        "applegate_energy_ratio": float(energy_ratio),
        "applegate_feasible": bool(energy_ratio <= 1.0),
        "lanza_feasible": bool(energy_ratio <= 50.0),
    }


def compute_wwz_period_track(
    times_bjd: Sequence[float] | np.ndarray,
    mags: Sequence[float] | np.ndarray,
    *,
    period_min: float,
    period_max: float,
    n_times: int = 24,
    n_periods: int = 120,
    c_decay: float = 0.0125,
) -> WwzPeriodTrack:
    """Foster (1996, AJ 112, 1709) Weighted Wavelet Z-transform period evolution tracker.

    Tracks evolving period P(t) directly in time-frequency space without cycle-count
    ambiguity (ideal for Miras / thermal-pulse LPVs like T UMi, R Aql, R Hya).
    """
    t = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    y = np.asarray(mags, dtype=np.float64).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]
    if t.size < 12:
        raise ValueError("Need at least 12 finite points for WWZ period tracking.")
    order = np.argsort(t)
    t = t[order]
    y = y[order]

    p_lo = max(float(period_min), 1.0e-3)
    p_hi = max(float(period_max), p_lo * 1.05)
    t_span = float(t[-1] - t[0])
    # Trim edges slightly by half a typical cycle so wavelet windows are well-populated
    edge = min(0.12 * t_span, 0.5 * p_lo)
    taus = np.linspace(float(t[0]) + edge, float(t[-1]) - edge, max(int(n_times), 5))
    omegas = np.linspace(2.0 * math.pi / p_hi, 2.0 * math.pi / p_lo, max(int(n_periods), 20))

    p_track = np.full(taus.size, np.nan, dtype=np.float64)
    p_err = np.full(taus.size, np.nan, dtype=np.float64)
    a_track = np.full(taus.size, np.nan, dtype=np.float64)
    z_track = np.full(taus.size, np.nan, dtype=np.float64)

    for ti, tau in enumerate(taus):
        dt = t - tau
        dt2 = dt * dt
        z_row = np.zeros(omegas.size, dtype=np.float64)
        a_row = np.zeros(omegas.size, dtype=np.float64)

        for wi, om in enumerate(omegas):
            w = np.exp(-float(c_decay) * om * om * dt2)
            w_sum = float(np.sum(w))
            if w_sum <= 1.0e-12:
                continue
            w2_sum = float(np.sum(w * w))
            n_eff = (w_sum * w_sum) / max(w2_sum, 1.0e-18)
            if n_eff <= 4.5:
                continue
            ang = om * dt
            c_v = np.cos(ang)
            s_v = np.sin(ang)
            # 3x3 weighted Gram matrix for [1, cos, sin]
            wc = w * c_v
            ws = w * s_v
            S = np.array(
                [
                    [w_sum, float(np.sum(wc)), float(np.sum(ws))],
                    [float(np.sum(wc)), float(np.sum(wc * c_v)), float(np.sum(wc * s_v))],
                    [float(np.sum(ws)), float(np.sum(wc * s_v)), float(np.sum(ws * s_v))],
                ],
                dtype=np.float64,
            )
            rhs = np.array([float(np.sum(w * y)), float(np.sum(wc * y)), float(np.sum(ws * y))], dtype=np.float64)
            try:
                theta = np.linalg.solve(S + 1.0e-12 * np.eye(3), rhs)
            except np.linalg.LinAlgError:
                continue
            y_hat = theta[0] + theta[1] * c_v + theta[2] * s_v
            y_bar = rhs[0] / w_sum
            v_y = float(np.sum(w * (y - y_bar) ** 2)) / w_sum
            v_x = float(np.sum(w * (y_hat - y_bar) ** 2)) / w_sum
            denom = max(v_y - v_x, 1.0e-12)
            z_val = ((n_eff - 3.0) * v_x) / (2.0 * denom)
            if math.isfinite(z_val) and z_val > 0.0:
                z_row[wi] = z_val
                a_row[wi] = math.hypot(float(theta[1]), float(theta[2]))

        best_i = int(np.argmax(z_row))
        z_max = float(z_row[best_i])
        if z_max <= 0.0:
            continue
        om_best = float(omegas[best_i])
        # Parabolic sub-grid refinement of peak frequency
        if 0 < best_i < omegas.size - 1 and z_row[best_i - 1] > 0 and z_row[best_i + 1] > 0:
            y0, y1, y2 = float(z_row[best_i - 1]), float(z_row[best_i]), float(z_row[best_i + 1])
            d2 = y0 - 2.0 * y1 + y2
            if d2 < -1.0e-12:
                delta = 0.5 * (y0 - y2) / d2
                if abs(delta) <= 1.0:
                    dom = float(omegas[1] - omegas[0])
                    om_best = om_best + delta * dom
        p_best = (2.0 * math.pi) / max(om_best, 1.0e-9)
        # Approximate frequency FWHM / sqrt(Z_max) period uncertainty
        sigma_p = p_best * math.sqrt(float(c_decay)) / max(math.sqrt(max(z_max, 1.0)), 1.0)
        p_track[ti] = p_best
        p_err[ti] = max(sigma_p, 1.0e-5 * p_best)
        a_track[ti] = float(a_row[best_i])
        z_track[ti] = z_max

    ok = np.isfinite(p_track) & np.isfinite(z_track) & (z_track > 3.0)
    if int(np.sum(ok)) >= 3:
        t_ok = (taus[ok] - float(np.mean(taus[ok]))) / DAYS_PER_JULIAN_YEAR
        p_ok = p_track[ok]
        w_ok = 1.0 / np.maximum(p_err[ok] ** 2, 1.0e-12)
        X = np.column_stack([np.ones(t_ok.size), t_ok])
        A = X.T @ (X * w_ok[:, None]) + 1.0e-12 * np.eye(2)
        coef = np.linalg.solve(A, X.T @ (p_ok * w_ok))
        resid = p_ok - X @ coef
        s2 = max(1.0, float(np.sum(w_ok * resid * resid) / max(t_ok.size - 2, 1)))
        cov = np.linalg.inv(A) * s2
        drift = float(coef[1])
        drift_err = float(math.sqrt(max(cov[1, 1], 0.0)))
        mean_p = float(coef[0])
        evolving = (abs(drift) / max(drift_err, 1.0e-12) >= 3.0) and (abs(drift) * (t_span / DAYS_PER_JULIAN_YEAR) >= 0.015 * mean_p)
    else:
        mean_p = float(np.nanmedian(p_track)) if np.any(np.isfinite(p_track)) else 0.5 * (p_lo + p_hi)
        drift = 0.0
        drift_err = float("inf")
        evolving = False

    return WwzPeriodTrack(
        tau_bjd=taus,
        period_track_days=p_track,
        period_err_days=p_err,
        amplitude_track=a_track,
        wwz_max=z_track,
        mean_period_days=mean_p,
        period_drift_rate_d_per_yr=drift,
        period_drift_err_d_per_yr=drift_err,
        is_period_evolving=bool(evolving),
        c_decay=float(c_decay),
    )


def unwrap_mira_wwz_epochs(
    times_bjd: Sequence[float] | np.ndarray,
    initial_period: float,
    *,
    mags: Sequence[float] | np.ndarray | None = None,
    t0: float | None = None,
    period_min: float | None = None,
    period_max: float | None = None,
    wwz_track: WwzPeriodTrack | None = None,
    c_decay: float = 0.0125,
    times_err: Sequence[float] | np.ndarray | None = None,
    max_jump_cycles: float = 0.45,
) -> tuple[UnwrappedEpochs, WwzPeriodTrack | None]:
    """Unwrap rapidly evolving thermal-pulse Mira epochs using instantaneous WWZ period P(t).

    Resolves multi-cycle phase slips (e.g. R Aql 3-cycle and T UMi 11-cycle drops) by
    integrating instantaneous cycle frequency dE = round(integral dt / P(t)) rather than
    assuming a static period. Accepts either a precomputed `wwz_track`, full light-curve
    `mags` matching `times_bjd`, or maxima times alone (building a local spacing track).
    """
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    n = t_in.size
    P0 = float(initial_period)
    if not math.isfinite(P0) or P0 <= 0.0:
        raise ValueError("initial_period must be a finite positive float.")
    t0_f = float(t0) if t0 is not None else (float(np.min(t_in)) if n > 0 else 0.0)
    if n == 0:
        return (
            UnwrappedEpochs(
                epochs=np.zeros(0, dtype=np.int64),
                calc_bjd=np.zeros(0, dtype=np.float64),
                oc_days=np.zeros(0, dtype=np.float64),
                cycle_ambiguity_flag=False,
                ambiguous_indices=(),
                refined_period=P0,
                refined_t0=t0_f,
                max_cumulative_drift_cycles=0.0,
            ),
            wwz_track,
        )

    p_lo = float(period_min) if (period_min is not None and period_min > 0.0) else (0.45 * P0)
    p_hi = float(period_max) if (period_max is not None and period_max > p_lo) else (1.45 * P0)
    order = np.argsort(t_in)
    t = t_in[order]
    if times_err is None:
        err_in = np.full(n, max(0.01 * P0, 0.5), dtype=np.float64)
    else:
        err_in = np.asarray(times_err, dtype=np.float64).reshape(-1)
        err_in = np.where(np.isfinite(err_in) & (err_in > 0.0), err_in, max(0.01 * P0, 0.5))
    e_err = err_in[order]

    track_used = wwz_track
    if track_used is None and mags is not None:
        y_in = np.asarray(mags, dtype=np.float64).reshape(-1)
        if y_in.size == n and n >= 12:
            track_used = compute_wwz_period_track(
                t_in,
                y_in,
                period_min=p_lo,
                period_max=p_hi,
                c_decay=c_decay,
            )

    # Build smooth instantaneous period interpolator P(t)
    notes: list[str] = []
    tau_pts: np.ndarray | None = None
    p_pts: np.ndarray | None = None
    if track_used is not None:
        ok = np.isfinite(track_used.period_track_days) & np.isfinite(track_used.wwz_max) & (track_used.wwz_max > 2.5)
        if int(np.sum(ok)) >= 2:
            tau_pts = track_used.tau_bjd[ok]
            p_pts = np.clip(track_used.period_track_days[ok], p_lo, p_hi)
            # Smooth noisy single-bin WWZ fluctuations with a gentle weighted polynomial if >= 5 bins
            if tau_pts.size >= 5:
                tc_w = float(np.mean(tau_pts))
                sc_w = max(float(np.std(tau_pts)), 1.0)
                uw = (tau_pts - tc_w) / sc_w
                w_w = 1.0 / np.maximum(track_used.period_err_days[ok] ** 2, 1.0e-6)
                deg_w = 2 if tau_pts.size >= 7 else 1
                Xw = np.vander(uw, N=deg_w + 1, increasing=True)
                cw = np.linalg.lstsq(Xw * np.sqrt(w_w)[:, None], p_pts * np.sqrt(w_w), rcond=None)[0]
                p_poly = Xw @ cw
                # Blend smoothed polynomial with local WWZ track (tracks nonlinear thermal-pulse onset!)
                p_pts = np.clip(0.55 * p_pts + 0.45 * p_poly, p_lo, p_hi)
            notes.append(f"WWZ period track integrated ({tau_pts.size} bins, dP/dt={track_used.period_drift_rate_d_per_yr:+.2f} d/yr).")

    if tau_pts is None or p_pts is None:
        # Maxima-only mode: build smooth instantaneous period track directly from sequential spacings
        t_mid_list: list[float] = []
        p_loc_list: list[float] = []
        p_cur = P0
        for i in range(n - 1):
            dt = float(t[i + 1] - t[i])
            if dt <= 0.4 * p_lo:
                continue
            k_step = max(1, int(round(dt / p_cur)))
            p_cand = dt / float(k_step)
            if k_step <= 4 and (p_lo <= p_cand <= p_hi) and (abs(p_cand - p_cur) / p_cur <= 0.22):
                t_mid_list.append(0.5 * float(t[i] + t[i + 1]))
                p_loc_list.append(p_cand)
                p_cur = 0.65 * p_cur + 0.35 * p_cand
        if len(t_mid_list) >= 2:
            tau_pts = np.asarray(t_mid_list, dtype=np.float64)
            p_pts = np.asarray(p_loc_list, dtype=np.float64)
            # Smooth local track with running median of 3 points to reject individual Mira jitter
            if p_pts.size >= 5:
                p_sm = np.array([float(np.median(p_pts[max(0, j - 1) : min(p_pts.size, j + 2)])) for j in range(p_pts.size)])
                p_pts = np.clip(p_sm, p_lo, p_hi)
            notes.append(f"Local maxima-spacing P(t) track integrated ({tau_pts.size} intervals).")

    def _p_of_t(tq: np.ndarray) -> np.ndarray:
        if tau_pts is None or p_pts is None or tau_pts.size == 0:
            return np.full_like(tq, P0, dtype=np.float64)
        return np.clip(np.interp(tq, tau_pts, p_pts), p_lo, p_hi)

    # 8-point Gauss-Legendre nodes/weights on [0, 1] for exact cycle-phase integration int dt / P(t)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    gl_u = 0.5 * (gl_x + 1.0)
    gl_wt = 0.5 * gl_w

    anchor = int(np.argmin(np.abs(t - t0_f))) if (t[0] <= t0_f <= t[-1]) else 0
    epochs_s = np.zeros(n, dtype=np.int64)
    epochs_s[anchor] = int(round((float(t[anchor]) - t0_f) / P0))
    ambig_sorted: set[int] = set()

    def _integrate_walk(indices: list[int], direction: int) -> None:
        for idx in indices:
            prev_idx = idx - direction
            t_a = float(t[prev_idx])
            t_b = float(t[idx])
            dt_step = t_b - t_a
            t_nodes = t_a + dt_step * gl_u
            p_nodes = _p_of_t(t_nodes)
            d_phi = float(dt_step * np.sum(gl_wt / p_nodes))
            de_int = int(round(d_phi))
            if abs(d_phi - de_int) > max_jump_cycles:
                ambig_sorted.add(idx)
            epochs_s[idx] = epochs_s[prev_idx] + de_int

    if anchor + 1 < n:
        _integrate_walk(list(range(anchor + 1, n)), +1)
    if anchor - 1 >= 0:
        _integrate_walk(list(range(anchor - 1, -1, -1)), -1)

    if n >= 2 and float(np.ptp(epochs_s)) > 0:
        w = 1.0 / (e_err * e_err)
        X = np.column_stack([np.ones(n), epochs_s.astype(np.float64)])
        sol = np.linalg.lstsq(X * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0]
        ref_t0, ref_p = float(sol[0]), float(sol[1])
    else:
        ref_t0, ref_p = t0_f, P0

    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    epochs_out = epochs_s[inv_order]
    calc_out = t0_f + epochs_out.astype(np.float64) * P0
    oc_out = t_in - calc_out
    ambig_orig = tuple(sorted(int(order[i]) for i in ambig_sorted))
    max_drift = float(np.ptp(oc_out) / P0) if n >= 2 else 0.0

    return (
        UnwrappedEpochs(
            epochs=epochs_out,
            calc_bjd=calc_out,
            oc_days=oc_out,
            cycle_ambiguity_flag=len(ambig_orig) > 0,
            ambiguous_indices=ambig_orig,
            refined_period=ref_p,
            refined_t0=ref_t0,
            max_cumulative_drift_cycles=max_drift,
            notes=tuple(notes),
        ),
        track_used,
    )


def fit_apsidal_motion_oc(
    times_bjd: np.ndarray,
    oc_err: np.ndarray,
    is_secondary: np.ndarray,
    *,
    t0: float,
    period: float,
    warm_start: OcModelFit | None = None,
) -> tuple[OcModelFit, OcModelFit, float]:
    """Joint primary + secondary eclipse apsidal precession fit (Gimenez & Bastero 1995 O(e^5)).

    Returns (apsidal_fit, joint_linear_fit, primary_secondary_corr).
    """
    t = np.asarray(times_bjd, dtype=np.float64)
    s = np.asarray(oc_err, dtype=np.float64)
    sec = np.asarray(is_secondary, dtype=bool)
    P = float(period)
    t0_f = float(t0)

    e_pri = np.round((t - t0_f) / P)
    e_sec = np.round((t - t0_f) / P - 0.5) + 0.5
    e_tilde = np.where(sec, e_sec, e_pri)
    y = t - (t0_f + P * e_tilde)
    sgn = np.where(sec, 1.0, -1.0)

    e_c = float(np.mean(e_tilde))
    scale_e = max(float(np.std(e_tilde)), 1.0)
    u = (e_tilde - e_c) / scale_e
    e_span = max(float(np.ptp(e_tilde)), 1.0)

    X_lin = np.column_stack([np.ones(t.size), u, sgn])
    beta_l, cov_l, jit_l, ll_l = _solve_linear_with_jitter(X_lin, y, s)
    y_lin = X_lin @ beta_l
    joint_linear = _build_fit_obj(
        "linear_joint_static_ecc",
        y,
        y_lin,
        s,
        jit_l,
        ll_l,
        n_phys_params=3,
        params={
            "dT0_center_days": float(beta_l[0]),
            "dP_days": float(beta_l[1] / scale_e),
            "static_sec_half_offset_days": float(beta_l[2]),
        },
        param_errors={"dP_days": float(math.sqrt(max(cov_l[1, 1], 0.0)) / scale_e)},
    )

    pri_m = ~sec
    sec_m = sec
    corr_ps = 0.0
    if int(np.sum(pri_m)) >= 4 and int(np.sum(sec_m)) >= 4:
        ep_p, y_p = e_tilde[pri_m], y[pri_m] - (beta_l[0] + beta_l[1] * u[pri_m])
        ep_s, y_s = e_tilde[sec_m], y[sec_m] - (beta_l[0] + beta_l[1] * u[sec_m])
        y_p = y_p - float(np.mean(y_p))
        y_s = y_s - float(np.mean(y_s))
        ord_s = np.argsort(ep_s)
        ep_s, y_s = ep_s[ord_s], y_s[ord_s]
        ov = (ep_p >= ep_s[0]) & (ep_p <= ep_s[-1])
        if int(np.sum(ov)) >= 4:
            ys_interp = np.interp(ep_p[ov], ep_s, y_s)
            yp_ov = y_p[ov]
            denom = math.sqrt(float(np.sum(yp_ov * yp_ov) * np.sum(ys_interp * ys_interp)))
            if denom > 1.0e-15:
                corr_ps = float(np.sum(yp_ov * ys_interp) / denom)

    de = e_tilde - e_c
    wdot_max = (2.0 * np.pi) / max(0.8 * e_span, 20.0)
    wdot_min = (2.0 * np.pi) / max(60.0 * e_span, 1000.0)

    # Full Gimenez & Bastero (1995) O(e^5) nonlinear polish: [e, w0, wdot, c0, c1]
    def _aps_eval(par: np.ndarray) -> np.ndarray:
        ecc, w0, wd, c0, c1 = [float(v) for v in par]
        w = w0 + wd * de
        return c0 + c1 * u + gimenez_bastero_apsidal_delay(w, ecc, P, sgn)

    lb = [1.0e-4, -2.0 * math.pi, -2.0 * wdot_max, -np.inf, -np.inf]
    ub = [0.85, 2.0 * math.pi, 2.0 * wdot_max, np.inf, np.inf]

    if warm_start is not None and "omega_dot_rad_per_cycle" in warm_start.params:
        ws = warm_start.params
        e_ws = float(np.clip(ws.get("e", 0.1), 1.0e-3, 0.84))
        w0_ws = float(np.clip(ws.get("omega0_center_rad", 0.0), -2.0 * math.pi + 1e-3, 2.0 * math.pi - 1e-3))
        wd_ws = float(np.clip(ws["omega_dot_rad_per_cycle"], -1.9 * wdot_max, 1.9 * wdot_max))
        c0_ws = float(ws.get("dT0_center_days", float(beta_l[0])))
        c1_ws = float(ws.get("dP_s_days", float(beta_l[1] / scale_e)) * scale_e)
        # Try both warm-start sign and reversed wdot sign so Cook's/LOSO never miss genuine sign flips
        cand_inits = [
            (e_ws, w0_ws, wd_ws, c0_ws, c1_ws),
            (e_ws, w0_ws, -wd_ws, c0_ws, c1_ws),
        ]
        inv_sig_ws = 1.0 / np.sqrt(np.maximum(s * s + warm_start.sigma_jit_days ** 2, 1.0e-18))
        best_res = None
        best_cost = float("inf")
        for init_tup in cand_inits:
            p_try = np.clip(np.asarray(init_tup, dtype=np.float64), np.asarray(lb) + 1.0e-7, np.asarray(ub) - 1.0e-7)
            try:
                res = least_squares(lambda p: (_aps_eval(p) - y) * inv_sig_ws, p_try, bounds=(lb, ub), method="trf", max_nfev=90)
                if res.cost < best_cost and np.all(np.isfinite(res.x)):
                    best_cost = float(res.cost)
                    best_res = res
            except Exception:
                continue
        p_opt = best_res.x if best_res is not None else np.clip(np.asarray(cand_inits[0], dtype=np.float64), np.asarray(lb) + 1e-7, np.asarray(ub) - 1e-7)
        y_hat = _aps_eval(p_opt)
        jit, ll = _profile_sigma_jit(y - y_hat, s)
        inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
        res = least_squares(lambda p: (_aps_eval(p) - y) * inv_sig, p_opt, bounds=(lb, ub), method="trf", max_nfev=75)
        p_opt = res.x
        y_hat = _aps_eval(p_opt)
        jit, ll = _profile_sigma_jit(y - y_hat, s)
        best_res = res
    else:
        wdot_grid = np.concatenate(
            [
                np.geomspace(wdot_min, wdot_max, 28),
                -np.geomspace(wdot_min, wdot_max, 28),
            ]
        )

        best_ll = -float("inf")
        best_init = (0.1, 0.0, wdot_min, float(beta_l[0]), float(beta_l[1]))
        best_jit = jit_l
        for wd in wdot_grid:
            ang = wd * de
            X = np.column_stack([np.ones(t.size), u, sgn * np.cos(ang), sgn * np.sin(ang)])
            b_try, _, jit_try, ll_try = _solve_linear_with_jitter(X, y, s, n_iter=2)
            if ll_try > best_ll:
                a_v, b_v = float(b_try[2]), float(b_try[3])
                e_est = float(np.clip((math.pi / P) * math.hypot(a_v, b_v), 0.005, 0.85))
                w0_est = math.atan2(-b_v, a_v)
                best_ll = ll_try
                best_init = (e_est, w0_est, float(wd), float(b_try[0]), float(b_try[1]))
                best_jit = jit_try

        p_opt = np.clip(np.asarray(best_init, dtype=np.float64), np.asarray(lb) + 1.0e-7, np.asarray(ub) - 1.0e-7)
        jit = best_jit
        best_res = None
        for _ in range(2):
            inv_sig = 1.0 / np.sqrt(np.maximum(s * s + jit * jit, 1.0e-18))
            res = least_squares(lambda p: (_aps_eval(p) - y) * inv_sig, p_opt, bounds=(lb, ub), method="trf", max_nfev=240)
            p_opt = res.x
            y_hat = _aps_eval(p_opt)
            jit, ll = _profile_sigma_jit(y - y_hat, s)
            best_res = res

    y_hat = _aps_eval(p_opt)
    ecc, w0, wd, c0, c1 = [float(v) for v in p_opt]
    u_aps_days = (2.0 * math.pi * P / abs(wd)) if abs(wd) > 1.0e-15 else float("inf")
    u_aps_yr = u_aps_days / DAYS_PER_JULIAN_YEAR

    J = best_res.jac if best_res is not None else np.eye(5)
    try:
        cov = np.linalg.inv(J.T @ J + 1.0e-12 * np.eye(5))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(J.T @ J)
    e_err = float(math.sqrt(max(cov[0, 0], 0.0)))
    wd_err = float(math.sqrt(max(cov[2, 2], 0.0)))
    u_aps_yr_err = (u_aps_yr * (wd_err / abs(wd))) if abs(wd) > 1.0e-15 else float("inf")

    aps_fit = _build_fit_obj(
        "apsidal_motion",
        y,
        y_hat,
        s,
        jit,
        ll,
        n_phys_params=5,
        params={
            "e": ecc,
            "omega0_center_rad": w0,
            "omega_dot_rad_per_cycle": wd,
            "dT0_center_days": c0,
            "dP_s_days": c1 / scale_e,
        },
        param_errors={
            "e": e_err,
            "omega_dot_rad_per_cycle": wd_err,
            "dP_s_days": float(math.sqrt(max(cov[4, 4], 0.0)) / scale_e),
        },
        derived={
            "U_aps_days": u_aps_days,
            "U_aps_yr": u_aps_yr,
            "U_aps_yr_err": u_aps_yr_err,
            "omega_dot_deg_per_yr": math.degrees(wd) * (DAYS_PER_JULIAN_YEAR / P),
            "primary_secondary_corr": corr_ps,
        },
        converged=bool(best_res.success) if best_res is not None else False,
    )
    return aps_fit, joint_linear, corr_ps


# ---------------------------------------------------------------------------
# Lomb-Scargle permutation FAP, LOSO Jackknife, Block Bootstrap & Selection
# ---------------------------------------------------------------------------


def _lomb_scargle_fap(
    times: np.ndarray,
    resid: np.ndarray,
    eff_err: np.ndarray,
    period_star: float,
    *,
    n_perms: int = 150,
    rng_seed: int = 123,
) -> tuple[float | None, float, float, float]:
    """Compute Lomb-Scargle best period, max power, Baluev FAP, and permutation FAP."""
    span = float(np.ptp(times))
    if times.size < 6 or span <= 0:
        return None, 0.0, 1.0, 1.0
    dt_pos = np.diff(np.sort(times))
    dt_pos = dt_pos[dt_pos > 0]
    dt_med = float(np.median(dt_pos)) if dt_pos.size > 0 else period_star
    p_min = max(2.2 * dt_med, 4.0 * period_star, span / 80.0)
    p_max = max(1.6 * span, p_min * 2.0)
    f_min, f_max = 1.0 / p_max, 1.0 / p_min
    n_f = int(np.clip(4.0 * span * (f_max - f_min), 80, 1200))
    freqs = np.linspace(f_min, f_max, n_f)

    ls = LombScargle(times, resid, dy=eff_err)
    power = np.nan_to_num(ls.power(freqs), nan=0.0, posinf=0.0, neginf=0.0)
    idx_max = int(np.argmax(power))
    max_pow = float(power[idx_max])
    best_p = 1.0 / float(freqs[idx_max])
    try:
        fap_bal = float(ls.false_alarm_probability(max_pow, minimum_frequency=f_min, maximum_frequency=f_max, method="baluev"))
    except Exception:
        fap_bal = 1.0

    # Fast exact vectorized BLAS floating-mean GLS permutation FAP (Zechmeister & Kurster 2009)
    # Permutes standardized residuals z = resid / eff_err onto fixed heteroskedastic weights w = 1/eff_err^2
    # so the orthonormalized [1, cos, sin] basis is built ONCE and all permutations evaluate in 2 BLAS GEMMs!
    if n_perms <= 0:
        return best_p, max_pow, fap_bal, fap_bal
    rng = np.random.default_rng(rng_seed)
    n_pts = times.size
    sig = np.maximum(eff_err, 1.0e-12)
    w = 1.0 / (sig * sig)
    w_norm = w / float(np.sum(w))
    t_zero = times - float(np.mean(times))

    # Build weighted orthonormalized basis U1, U2 of shape (n_f, n_pts)
    ang = (2.0 * np.pi) * np.outer(freqs, t_zero)
    C = np.cos(ang)
    S = np.sin(ang)
    c_bar = C @ w_norm
    s_bar = S @ w_norm
    dC = C - c_bar[:, None]
    dS = S - s_bar[:, None]
    cc = np.maximum((dC * dC) @ w, 1.0e-18)
    cs = (dC * dS) @ w
    ss = np.maximum((dS * dS) @ w, 1.0e-18)
    U1 = dC / np.sqrt(cc)[:, None]
    dS_orth = dS - (cs / cc)[:, None] * dC
    ss_orth = np.maximum(ss - (cs * cs) / cc, 1.0e-18)
    U2 = dS_orth / np.sqrt(ss_orth)[:, None]

    # Generate all permuted standardized residual vectors (n_pts, n_perms) -> scale back by sig
    z_std = resid / sig
    # Vectorized Fisher-Yates / argsort random permutations
    perm_idx = np.argsort(rng.random((n_pts, n_perms)), axis=0)
    Y_perm = z_std[perm_idx] * sig[:, None]
    y_bar = w_norm @ Y_perm
    Yc = Y_perm - y_bar[None, :]
    WYc = w[:, None] * Yc
    yy = np.maximum(np.sum(Yc * WYc, axis=0), 1.0e-24)

    A1 = U1 @ WYc
    A2 = U2 @ WYc
    max_perm_pow = np.max((A1 * A1 + A2 * A2) / yy[None, :], axis=0)
    exceed = int(np.sum(max_perm_pow >= max_pow))
    fap_perm = (exceed + 1.0) / float(n_perms + 1)
    return best_p, max_pow, float(np.clip(fap_bal, 0.0, 1.0)), float(np.clip(fap_perm, 0.0, 1.0))


def _season_groups(
    times: np.ndarray,
    gap_days: float = 75.0,
    n_fallback_blocks: int = 5,
    max_groups: int = 8,
) -> list[np.ndarray]:
    order = np.argsort(times)
    t_s = times[order]
    gaps = np.where(np.diff(t_s) > gap_days)[0] + 1
    groups = [order[g] for g in np.split(np.arange(times.size), gaps) if g.size > 0]
    if len(groups) < 3 and times.size >= 10:
        n_blk = min(n_fallback_blocks, max(3, times.size // 4))
        groups = [order[g] for g in np.array_split(np.arange(times.size), n_blk) if g.size > 0]
    elif len(groups) > max_groups:
        # Coalesce fine spacing into contiguous seasonal blocks for meaningful & fast LOSO/bootstrap
        groups = [order[g] for g in np.array_split(np.arange(times.size), max_groups) if g.size > 0]
    return groups


def _check_loso_stability(
    best_name: str,
    best_fit: OcModelFit,
    times: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
    is_secondary: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Leave-One-Season-Out jackknife consistency test on the winning non-linear model."""
    if best_name in {"linear", "linear_joint_static_ecc"}:
        return True, 1.0
    groups = _season_groups(times)
    if len(groups) < 3:
        return True, 1.0

    consistent = 0
    tested = 0
    for idx_drop in range(len(groups)):
        keep = np.concatenate([g for i, g in enumerate(groups) if i != idx_drop])
        if keep.size < max(best_fit.n_params + 2, 6):
            continue
        tested += 1
        t_k, e_k, y_k, s_k = times[keep], epochs[keep], oc_days[keep], oc_err[keep]
        try:
            if best_name == "quadratic":
                sub = fit_quadratic_oc(e_k, y_k, s_k, t0=t0, period=period)
                q_full = best_fit.params["Q_days_per_cycle2"]
                q_sub = sub.params["Q_days_per_cycle2"]
                q_sig = sub.derived.get("Q_sigma", 0.0)
                if (q_full * q_sub > 0.0) and (q_sig >= 1.8) and (0.25 <= abs(q_sub / max(abs(q_full), 1.0e-18)) <= 4.0):
                    consistent += 1
            elif best_name == "cubic":
                sub = fit_cubic_oc(e_k, y_k, s_k, t0=t0, period=period)
                c3_full = best_fit.params["C3_days_per_cycle3"]
                c3_sub = sub.params["C3_days_per_cycle3"]
                if c3_full * c3_sub > 0.0:
                    consistent += 1
            elif best_name == "piecewise_jump":
                sub = fit_piecewise_jump_oc(e_k, y_k, s_k, t0=t0, period=period)
                dp_full = best_fit.params["Delta_P_days"]
                dp_sub = sub.params["Delta_P_days"]
                if (dp_full * dp_sub > 0.0) and (sub.derived.get("Delta_P_sigma", 0.0) >= 1.8):
                    consistent += 1
            elif best_name in {"ltte_circular", "ltte_keplerian", "quadratic_plus_ltte"}:
                sub = fit_ltte_circular_oc(t_k, e_k, y_k, s_k, period_star=period, warm_start=best_fit)
                p_full = best_fit.params.get("P_3_days", best_fit.params.get("P_mod_days", 1.0))
                p_sub = sub.params["P_mod_days"]
                k_sig = sub.derived.get("K_sigma", 0.0)
                if (abs(p_sub - p_full) / max(p_full, 1.0) <= 0.30) and (k_sig >= 1.8):
                    consistent += 1
            elif best_name == "apsidal_motion" and is_secondary is not None:
                sec_k = is_secondary[keep]
                if int(np.sum(sec_k)) >= 3 and int(np.sum(~sec_k)) >= 3:
                    sub_aps, _, _ = fit_apsidal_motion_oc(t_k, s_k, sec_k, t0=t0, period=period, warm_start=best_fit)
                    wd_full = best_fit.params["omega_dot_rad_per_cycle"]
                    wd_sub = sub_aps.params["omega_dot_rad_per_cycle"]
                    if wd_full * wd_sub > 0.0:
                        consistent += 1
        except Exception:
            continue

    if tested == 0:
        return True, 1.0
    frac = consistent / float(tested)
    return frac >= 0.75, float(frac)


def _block_bootstrap_params(
    best_name: str,
    times: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
    is_secondary: np.ndarray | None = None,
    n_bootstrap: int = 30,
    rng_seed: int = 77,
    warm_start: OcModelFit | None = None,
) -> dict[str, float]:
    """Season/block bootstrap uncertainties for primary physical parameters."""
    if n_bootstrap <= 0 or best_name in {"linear", "linear_joint_static_ecc"} or times.size < 8:
        return {}
    groups = _season_groups(times)
    if len(groups) < 3:
        return {}
    rng = np.random.default_rng(rng_seed)
    samples: dict[str, list[float]] = {}

    for _ in range(n_bootstrap):
        chosen = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[c] for c in chosen])
        if np.unique(idx).size < 5:
            continue
        t_b, e_b, y_b, s_b = times[idx], epochs[idx], oc_days[idx], oc_err[idx]
        try:
            if best_name == "quadratic":
                sub = fit_quadratic_oc(e_b, y_b, s_b, t0=t0, period=period)
                samples.setdefault("dP_dt", []).append(sub.derived["dP_dt"])
                samples.setdefault("Q_days_per_cycle2", []).append(sub.params["Q_days_per_cycle2"])
            elif best_name == "piecewise_jump":
                sub = fit_piecewise_jump_oc(e_b, y_b, s_b, t0=t0, period=period)
                samples.setdefault("Delta_P_days", []).append(sub.params["Delta_P_days"])
                samples.setdefault("E_jump", []).append(sub.params["E_jump"])
            elif best_name == "ltte_circular":
                sub = fit_ltte_circular_oc(t_b, e_b, y_b, s_b, period_star=period, warm_start=warm_start)
                samples.setdefault("K_days", []).append(sub.params["K_days"])
                samples.setdefault("P_mod_days", []).append(sub.params["P_mod_days"])
            elif best_name == "ltte_keplerian":
                sub = fit_ltte_keplerian_oc(t_b, e_b, y_b, s_b, period_star=period, warm_start=warm_start)
                samples.setdefault("K_days", []).append(sub.params["K_days"])
                samples.setdefault("P_3_days", []).append(sub.params["P_3_days"])
                samples.setdefault("e_3", []).append(sub.params["e_3"])
            elif best_name == "apsidal_motion" and is_secondary is not None:
                sec_b = is_secondary[idx]
                if int(np.sum(sec_b)) >= 3 and int(np.sum(~sec_b)) >= 3:
                    sub, _, _ = fit_apsidal_motion_oc(t_b, s_b, sec_b, t0=t0, period=period, warm_start=warm_start)
                    samples.setdefault("U_aps_yr", []).append(sub.derived["U_aps_yr"])
                    samples.setdefault("e", []).append(sub.params["e"])
        except Exception:
            continue

    out: dict[str, float] = {}
    for k, vals in samples.items():
        arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
        if arr.size >= 5:
            # Robust MAD-based 1-sigma spread
            med = float(np.median(arr))
            out[k] = float(1.4826 * np.median(np.abs(arr - med)))
    return out


# ---------------------------------------------------------------------------
# Outlier Guard, Cook's Leverage Audit (KIC 9832227), & Newest-Season Holdout (Pulley+2022)
# ---------------------------------------------------------------------------


_SUSPECT_TIMING_FLAGS = {"partial_coverage", "low_snr", "boundary_clipped", "method_discrepancy", "fit_fallback"}


def _detect_isolated_timing_outliers(
    times: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    quality_flags: Sequence[Sequence[str]] | None = None,
    *,
    sigma_thresh: float = 5.0,
) -> np.ndarray:
    """Identify isolated catastrophic timing spikes via chronological neighbor interpolation.

    Safe against genuine piecewise jumps, sharp LTTE periastra, and quadratic curvature
    because true astrophysical signals remain continuous across adjacent epochs.
    Returns boolean mask of INLIERS (True = keep).
    """
    n = times.size
    if n < 8:
        return np.ones(n, dtype=bool)
    order = np.argsort(times)
    t_s = times[order]
    y_s = oc_days[order]
    s_s = oc_err[order]

    interp_resid = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if 0 < i < n - 1 and t_s[i + 1] > t_s[i - 1]:
            frac = (t_s[i] - t_s[i - 1]) / (t_s[i + 1] - t_s[i - 1])
            pred = y_s[i - 1] + frac * (y_s[i + 1] - y_s[i - 1])
            interp_resid[i] = y_s[i] - pred
        elif i == 0 and n >= 3 and t_s[2] > t_s[1]:
            slope = (y_s[2] - y_s[1]) / (t_s[2] - t_s[1])
            interp_resid[i] = y_s[0] - (y_s[1] + slope * (t_s[0] - t_s[1]))
        elif i == n - 1 and n >= 3 and t_s[n - 2] > t_s[n - 3]:
            slope = (y_s[n - 2] - y_s[n - 3]) / (t_s[n - 2] - t_s[n - 3])
            interp_resid[i] = y_s[n - 1] - (y_s[n - 2] + slope * (t_s[n - 1] - t_s[n - 2]))

    mad_sig = 1.4826 * float(np.median(np.abs(interp_resid - np.median(interp_resid))))
    scale = np.maximum(np.maximum(mad_sig, s_s), 1.0e-5)

    keep_sorted = np.ones(n, dtype=bool)
    for i in range(n):
        orig_i = int(order[i])
        has_bad_flag = False
        if quality_flags is not None and orig_i < len(quality_flags):
            has_bad_flag = bool(set(quality_flags[orig_i]) & _SUSPECT_TIMING_FLAGS)
        thresh = (sigma_thresh - 1.0) if has_bad_flag else sigma_thresh
        # Only clip endpoints if also flagged or wildly discrepant (> 7 sigma)
        if i in {0, n - 1}:
            thresh = (sigma_thresh - 0.5) if has_bad_flag else (sigma_thresh + 2.0)
        if abs(interp_resid[i]) > thresh * scale[i]:
            keep_sorted[i] = False

    # Never clip more than 15% of points (or drop below 6 points)
    if int(np.sum(keep_sorted)) < max(6, int(0.85 * n)):
        return np.ones(n, dtype=bool)
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n, dtype=np.int64)
    return keep_sorted[inv]


def _predict_single_model_on_epochs(
    fit: OcModelFit,
    epochs_full: np.ndarray,
    times_eval: np.ndarray,
    epochs_eval: np.ndarray,
    *,
    t0: float,
    period: float,
) -> np.ndarray:
    """Evaluate a fitted single-extremum O-C model at arbitrary target (times_eval, epochs_eval)."""
    e_train = np.asarray(epochs_full, dtype=np.float64)
    e_c = float(np.mean(e_train))
    scale_e = max(float(np.std(e_train)), 1.0)
    u_ev = (np.asarray(epochs_eval, dtype=np.float64) - e_c) / scale_e
    t_ev = np.asarray(times_eval, dtype=np.float64)
    name = fit.name
    p = fit.params

    if name == "linear":
        return float(p["dT0_days"]) + float(p["dP_days"]) * np.asarray(epochs_eval, dtype=np.float64)
    if name == "quadratic":
        ef = np.asarray(epochs_eval, dtype=np.float64)
        return float(p["dT0_days"]) + float(p["dP_days"]) * ef + float(p["Q_days_per_cycle2"]) * ef * ef
    if name == "cubic":
        de = np.asarray(epochs_eval, dtype=np.float64) - float(p["E_center"])
        return (
            float(p["dT0_center_days"])
            + float(p["dP_center_days"]) * de
            + float(p["Q_center_days_per_cycle2"]) * de * de
            + float(p["C3_days_per_cycle3"]) * de * de * de
        )
    if name == "piecewise_jump":
        de = np.asarray(epochs_eval, dtype=np.float64) - e_c
        hinge = np.maximum(0.0, np.asarray(epochs_eval, dtype=np.float64) - float(p["E_jump"]))
        return float(p["dT0_center_days"]) + float(p["dP_before_days"]) * de + float(p["Delta_P_days"]) * hinge
    if name == "ltte_circular":
        # Re-evaluate using t_c of training times approximated by t0 + e_c * P
        t_c = float(t0) + e_c * float(period)
        ang = (2.0 * math.pi / max(float(p["P_mod_days"]), 1.0e-5)) * (t_ev - t_c)
        return float(p["dT0_center_days"]) + float(p["dP_days"]) * (np.asarray(epochs_eval, dtype=np.float64) - e_c) + float(p["K_days"]) * np.cos(ang + float(p["phi0_rad"]))
    if name == "ltte_keplerian":
        return (
            float(p["dT0_center_days"])
            + float(p["dP_days"]) * (np.asarray(epochs_eval, dtype=np.float64) - e_c)
            + irwin_ltte_delay(t_ev, float(p["A_ltte_days"]), float(p["P_3_days"]), float(p["e_3"]), float(p["omega_3_rad"]), float(p["T_p_bjd"]))
        )
    if name == "quadratic_plus_ltte":
        t_c = float(t0) + e_c * float(period)
        de = np.asarray(epochs_eval, dtype=np.float64) - e_c
        ang = (2.0 * math.pi / max(float(p["P_mod_days"]), 1.0e-5)) * (t_ev - t_c)
        return (
            float(p["dT0_center_days"])
            + float(p["dP_center_days"]) * de
            + float(p["Q_days_per_cycle2"]) * de * de
            + float(p["K_days"]) * np.cos(ang + float(p["phi0_rad"]))
        )
    return np.zeros_like(t_ev)


def _cooks_single_point_leverage_audit(
    best_name: str,
    best_fit: OcModelFit,
    times: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
    eff_bic_thresh: float,
    is_secondary: np.ndarray | None = None,
) -> dict[str, Any]:
    """KIC 9832227 guard: check whether a single point (e.g. earliest historical epoch) drives the entire detection."""
    n = times.size
    if best_name in {"linear", "linear_joint_static_ecc"} or n < 8:
        return {"single_point_leverage": False, "max_cooks_d": 0.0, "most_influential_index": -1, "min_loo_dbic": 0.0}

    order = np.argsort(times)
    # Audit highest-leverage chronological positions (earliest 3, latest 3, plus top 2 largest residuals)
    # Captures early historical anchor points (KIC 9832227) & extreme endpoints in O(8) refits instead of O(N)!
    if n <= 10:
        cand_indices = list(range(n))
    else:
        resid_ord = np.argsort(np.abs(best_fit.residuals_days))[::-1]
        cand_set = set(order[:3].tolist()) | set(order[-3:].tolist()) | set(resid_ord[:2].tolist())
        cand_indices = sorted(cand_set)

    s2_eff = max(float(np.mean(best_fit.residuals_days ** 2)), float(np.median(oc_err) ** 2), 1.0e-14)
    max_d = 0.0
    worst_idx = -1
    min_dbic = float("inf")
    sign_flipped = False

    for drop_i in cand_indices:
        keep = np.arange(n) != drop_i
        t_k, e_k, y_k, s_k = times[keep], epochs[keep], oc_days[keep], oc_err[keep]
        try:
            if best_name == "apsidal_motion" and is_secondary is not None:
                sec_k = is_secondary[keep]
                if int(np.sum(sec_k)) < 3 or int(np.sum(~sec_k)) < 3:
                    continue
                sub_fit, sub_lin, _ = fit_apsidal_motion_oc(t_k, s_k, sec_k, t0=t0, period=period, warm_start=best_fit)
                dbic_i = float(sub_lin.bic - sub_fit.bic)
                d_val = float(np.sum((best_fit.predictions_days[keep] - sub_fit.predictions_days) ** 2)) / (max(best_fit.n_params, 1) * s2_eff)
                if best_fit.params["omega_dot_rad_per_cycle"] * sub_fit.params["omega_dot_rad_per_cycle"] <= 0.0:
                    sign_flipped = True
            else:
                sub_lin = fit_linear_oc(e_k, y_k, s_k, t0=t0, period=period)
                if best_name == "quadratic":
                    sub_fit = fit_quadratic_oc(e_k, y_k, s_k, t0=t0, period=period)
                    if best_fit.params["Q_days_per_cycle2"] * sub_fit.params["Q_days_per_cycle2"] <= 0.0:
                        sign_flipped = True
                elif best_name == "cubic":
                    sub_fit = fit_cubic_oc(e_k, y_k, s_k, t0=t0, period=period)
                elif best_name == "piecewise_jump":
                    sub_fit = fit_piecewise_jump_oc(e_k, y_k, s_k, t0=t0, period=period)
                    if best_fit.params["Delta_P_days"] * sub_fit.params["Delta_P_days"] <= 0.0:
                        sign_flipped = True
                elif best_name == "ltte_circular":
                    sub_fit = fit_ltte_circular_oc(t_k, e_k, y_k, s_k, period_star=period, lin_fit=sub_lin, warm_start=best_fit)
                elif best_name == "ltte_keplerian":
                    sub_fit = fit_ltte_keplerian_oc(t_k, e_k, y_k, s_k, period_star=period, warm_start=best_fit)
                elif best_name == "quadratic_plus_ltte":
                    sub_fit = fit_quadratic_plus_ltte_oc(t_k, e_k, y_k, s_k, period_star=period, warm_start=best_fit)
                else:
                    continue
                dbic_i = float(sub_lin.bic - sub_fit.bic)
                d_val = float(np.sum((best_fit.predictions_days[keep] - sub_fit.predictions_days) ** 2)) / (max(best_fit.n_params, 1) * s2_eff)

            if d_val > max_d:
                max_d = d_val
                worst_idx = int(drop_i)
            if dbic_i < min_dbic:
                min_dbic = dbic_i
        except Exception:
            continue

    if not math.isfinite(min_dbic):
        min_dbic = 0.0
    # Flag single_point_leverage if removing ONE point collapses delta_BIC below 0.65*thresh OR flips sign OR Cook's D > 1.5 with big BIC drop
    flagged = bool(sign_flipped or (min_dbic < 0.65 * eff_bic_thresh) or (max_d > 1.5 and min_dbic < eff_bic_thresh))
    return {
        "single_point_leverage": flagged,
        "max_cooks_d": float(max_d),
        "most_influential_index": int(worst_idx),
        "min_loo_dbic": float(min_dbic),
    }


def _newest_season_holdout_score(
    best_name: str,
    times: np.ndarray,
    epochs: np.ndarray,
    oc_days: np.ndarray,
    oc_err: np.ndarray,
    *,
    t0: float,
    period: float,
    is_secondary: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pulley et al. (2022) guard: fit on earlier seasons and score out-of-sample prediction on newest season."""
    n = times.size
    if best_name in {"linear", "linear_joint_static_ecc"} or n < 12:
        return {
            "holdout_evaluated": False,
            "holdout_rmse_days": float("nan"),
            "holdout_rmse_linear_days": float("nan"),
            "holdout_chi2_red": float("nan"),
            "holdout_improves_over_linear": True,
        }

    groups = _season_groups(times)
    if len(groups) >= 3 and groups[-1].size >= 3 and (n - groups[-1].size) >= 8:
        test_idx = groups[-1]
        train_idx = np.concatenate(groups[:-1])
    else:
        order = np.argsort(times)
        n_test = max(3, int(round(0.18 * n)))
        if n - n_test < 8:
            return {
                "holdout_evaluated": False,
                "holdout_rmse_days": float("nan"),
                "holdout_rmse_linear_days": float("nan"),
                "holdout_chi2_red": float("nan"),
                "holdout_improves_over_linear": True,
            }
        train_idx = order[:-n_test]
        test_idx = order[-n_test:]

    t_tr, e_tr, y_tr, s_tr = times[train_idx], epochs[train_idx], oc_days[train_idx], oc_err[train_idx]
    t_te, e_te, y_te, s_te = times[test_idx], epochs[test_idx], oc_days[test_idx], oc_err[test_idx]

    try:
        if best_name == "apsidal_motion" and is_secondary is not None:
            sec_tr = is_secondary[train_idx]
            sec_te = is_secondary[test_idx]
            if int(np.sum(sec_tr)) < 3 or int(np.sum(~sec_tr)) < 3:
                return {"holdout_evaluated": False, "holdout_rmse_days": float("nan"), "holdout_rmse_linear_days": float("nan"), "holdout_chi2_red": float("nan"), "holdout_improves_over_linear": True}
            aps_tr, lin_tr, _ = fit_apsidal_motion_oc(t_tr, s_tr, sec_tr, t0=t0, period=period)
            P = float(period)
            e_tr_t = np.where(sec_tr, np.round((t_tr - t0) / P - 0.5) + 0.5, np.round((t_tr - t0) / P))
            e_te_t = np.where(sec_te, np.round((t_te - t0) / P - 0.5) + 0.5, np.round((t_te - t0) / P))
            y_te_aps = t_te - (t0 + P * e_te_t)
            e_c = float(np.mean(e_tr_t))
            scale_e = max(float(np.std(e_tr_t)), 1.0)
            u_te = (e_te_t - e_c) / scale_e
            sgn_te = np.where(sec_te, 1.0, -1.0)
            w_te = float(aps_tr.params["omega0_center_rad"]) + float(aps_tr.params["omega_dot_rad_per_cycle"]) * (e_te_t - e_c)
            pred_best = float(aps_tr.params["dT0_center_days"]) + float(aps_tr.params["dP_s_days"]) * (e_te_t - e_c) + gimenez_bastero_apsidal_delay(w_te, float(aps_tr.params["e"]), P, sgn_te)
            pred_lin = float(lin_tr.params["dT0_center_days"]) + float(lin_tr.params["dP_days"]) * (e_te_t - e_c) + float(lin_tr.params["static_sec_half_offset_days"]) * sgn_te
            y_eval = y_te_aps
            jit_use = aps_tr.sigma_jit_days
        else:
            lin_tr = fit_linear_oc(e_tr, y_tr, s_tr, t0=t0, period=period)
            pred_lin = _predict_single_model_on_epochs(lin_tr, e_tr, t_te, e_te, t0=t0, period=period)
            if best_name == "quadratic":
                tr_fit = fit_quadratic_oc(e_tr, y_tr, s_tr, t0=t0, period=period)
            elif best_name == "cubic":
                tr_fit = fit_cubic_oc(e_tr, y_tr, s_tr, t0=t0, period=period)
            elif best_name == "piecewise_jump":
                tr_fit = fit_piecewise_jump_oc(e_tr, y_tr, s_tr, t0=t0, period=period)
            elif best_name == "ltte_circular":
                tr_fit = fit_ltte_circular_oc(t_tr, e_tr, y_tr, s_tr, period_star=period, lin_fit=lin_tr)
            elif best_name == "ltte_keplerian":
                c_tr = fit_ltte_circular_oc(t_tr, e_tr, y_tr, s_tr, period_star=period, lin_fit=lin_tr)
                tr_fit = fit_ltte_keplerian_oc(t_tr, e_tr, y_tr, s_tr, period_star=period, circ_fit=c_tr)
            elif best_name == "quadratic_plus_ltte":
                q_tr = fit_quadratic_oc(e_tr, y_tr, s_tr, t0=t0, period=period)
                tr_fit = fit_quadratic_plus_ltte_oc(t_tr, e_tr, y_tr, s_tr, period_star=period, quad_fit=q_tr)
            else:
                return {"holdout_evaluated": False, "holdout_rmse_days": float("nan"), "holdout_rmse_linear_days": float("nan"), "holdout_chi2_red": float("nan"), "holdout_improves_over_linear": True}
            pred_best = _predict_single_model_on_epochs(tr_fit, e_tr, t_te, e_te, t0=t0, period=period)
            y_eval = y_te
            jit_use = tr_fit.sigma_jit_days

        res_best = y_eval - pred_best
        res_lin = y_eval - pred_lin
        rmse_best = float(np.sqrt(np.mean(res_best * res_best)))
        rmse_lin = float(np.sqrt(np.mean(res_lin * res_lin)))
        var_te = np.maximum(s_te * s_te + jit_use * jit_use, 1.0e-18)
        chi2_red = float(np.mean((res_best * res_best) / var_te))
        return {
            "holdout_evaluated": True,
            "holdout_n_points": int(test_idx.size),
            "holdout_rmse_days": rmse_best,
            "holdout_rmse_linear_days": rmse_lin,
            "holdout_chi2_red": chi2_red,
            "holdout_improves_over_linear": bool(rmse_best <= rmse_lin * 1.15),
        }
    except Exception:
        return {
            "holdout_evaluated": False,
            "holdout_rmse_days": float("nan"),
            "holdout_rmse_linear_days": float("nan"),
            "holdout_chi2_red": float("nan"),
            "holdout_improves_over_linear": True,
        }


# ---------------------------------------------------------------------------
# Full O-C Model Selection & Scientific Vetting Pipeline
# ---------------------------------------------------------------------------


def fit_and_select_oc_models(
    times_bjd: Sequence[float] | np.ndarray,
    times_err: Sequence[float] | np.ndarray,
    *,
    t0: float,
    period: float,
    kinds: Sequence[str] | None = None,
    quality_flags: Sequence[Sequence[str]] | None = None,
    bic_threshold: float = 10.0,
    min_ltte_cycles: float = 1.25,
    n_fap_perms: int = 120,
    n_bootstrap: int = 25,
    is_contact_or_late_type: bool = False,
    clip_isolated_outliers: bool = True,
    binary_params: dict[str, float] | None = None,
) -> OcAnalysisResult:
    """Unwrap epochs, clip isolated bad-night timing outliers, fit physical O-C models with sigma_jit MLE, and vet."""
    t_in = np.asarray(times_bjd, dtype=np.float64).reshape(-1)
    s_raw = np.asarray(times_err, dtype=np.float64).reshape(-1)
    if s_raw.size != t_in.size:
        raise ValueError("times_bjd and times_err must have identical lengths.")
    valid = np.isfinite(t_in)
    valid_idx = np.where(valid)[0]
    t_in = t_in[valid]
    if t_in.size < 2:
        raise ValueError("Need at least 2 finite timing measurements for O-C model fitting.")
    s_sub = s_raw[valid]
    good_s = np.isfinite(s_sub) & (s_sub > 0.0)
    fallback_err = float(np.median(s_sub[good_s])) if np.any(good_s) else max(1.0e-4 * abs(float(period)), 1.0e-4)
    s_in = np.where(good_s, s_sub, fallback_err)
    s_in = np.maximum(s_in, 1.0e-7)
    qflags_in: list[Sequence[str]] | None = None
    if quality_flags is not None:
        qflags_in = [quality_flags[int(i)] for i in valid_idx if int(i) < len(quality_flags)]

    sec_mask: np.ndarray | None = None
    if kinds is not None:
        k_arr = np.asarray(kinds, dtype=object).reshape(-1)[valid]
        sec_mask = np.asarray(["secondary" in str(k).lower() for k in k_arr], dtype=bool)
        if not np.any(sec_mask):
            sec_mask = None

    pri_idx = (~sec_mask) if sec_mask is not None else np.ones(t_in.size, dtype=bool)
    t_pri_raw = t_in[pri_idx]
    s_pri_raw = s_in[pri_idx]
    qf_pri = [qflags_in[i] for i in range(t_in.size) if pri_idx[i]] if qflags_in is not None else None

    unw_raw = unwrap_oc_epochs(t_pri_raw, t0=t0, period=period, times_err=s_pri_raw)

    # H3: Pre-fit isolated timing outlier guard (protects BIC & sigma_jit from 1-2 bad partial nights!)
    clipped_indices: list[int] = []
    if clip_isolated_outliers and t_pri_raw.size >= 8:
        inlier_pri = _detect_isolated_timing_outliers(t_pri_raw, unw_raw.oc_days, s_pri_raw, quality_flags=qf_pri)
        if not np.all(inlier_pri):
            clipped_indices = [int(i) for i in np.where(~inlier_pri)[0]]
            t_pri = t_pri_raw[inlier_pri]
            s_pri = s_pri_raw[inlier_pri]
            unwrapped = unwrap_oc_epochs(t_pri, t0=t0, period=period, times_err=s_pri)
            # Also drop clipped primary indices from joint primary+secondary arrays if present
            if sec_mask is not None:
                keep_all = np.ones(t_in.size, dtype=bool)
                pri_positions = np.where(pri_idx)[0]
                keep_all[pri_positions[~inlier_pri]] = False
                # Also guard secondary branch separately
                sec_pos = np.where(sec_mask)[0]
                if sec_pos.size >= 8:
                    t_s_raw = t_in[sec_pos]
                    s_s_raw = s_in[sec_pos]
                    e_s_tmp = np.round((t_s_raw - t0) / period - 0.5) + 0.5
                    y_s_tmp = t_s_raw - (t0 + period * e_s_tmp)
                    qf_sec = [qflags_in[int(i)] for i in sec_pos] if qflags_in is not None else None
                    inl_s = _detect_isolated_timing_outliers(t_s_raw, y_s_tmp, s_s_raw, quality_flags=qf_sec)
                    keep_all[sec_pos[~inl_s]] = False
                t_in = t_in[keep_all]
                s_in = s_in[keep_all]
                sec_mask = sec_mask[keep_all]
        else:
            t_pri, s_pri, unwrapped = t_pri_raw, s_pri_raw, unw_raw
    else:
        t_pri, s_pri, unwrapped = t_pri_raw, s_pri_raw, unw_raw

    e_pri = unwrapped.epochs
    y_pri = unwrapped.oc_days
    n_pri = t_pri.size
    span = float(np.ptp(t_pri)) if n_pri >= 2 else 0.0

    models: dict[str, OcModelFit] = {}
    lin_fit = fit_linear_oc(e_pri, y_pri, s_pri, t0=t0, period=period)
    models["linear"] = lin_fit

    quad_fit: OcModelFit | None = None
    if n_pri >= 6:
        quad_fit = fit_quadratic_oc(e_pri, y_pri, s_pri, t0=t0, period=period)
        models["quadratic"] = quad_fit
    if n_pri >= 8:
        models["cubic"] = fit_cubic_oc(e_pri, y_pri, s_pri, t0=t0, period=period)
    if n_pri >= 8:
        models["piecewise_jump"] = fit_piecewise_jump_oc(e_pri, y_pri, s_pri, t0=t0, period=period)
    if n_pri >= 9:
        circ_fit = fit_ltte_circular_oc(t_pri, e_pri, y_pri, s_pri, period_star=period, lin_fit=lin_fit)
        models["ltte_circular"] = circ_fit
        if n_pri >= 12:
            models["ltte_keplerian"] = fit_ltte_keplerian_oc(t_pri, e_pri, y_pri, s_pri, period_star=period, circ_fit=circ_fit)
        if n_pri >= 11 and quad_fit is not None:
            models["quadratic_plus_ltte"] = fit_quadratic_plus_ltte_oc(t_pri, e_pri, y_pri, s_pri, period_star=period, quad_fit=quad_fit)

    # Apsidal motion joint primary + secondary analysis
    aps_fit: OcModelFit | None = None
    aps_lin_fit: OcModelFit | None = None
    aps_corr = 0.0
    aps_dbic_vs_lin = 0.0
    aps_beats_inphase = False
    if sec_mask is not None and int(np.sum(sec_mask)) >= 4 and int(np.sum(~sec_mask)) >= 4:
        aps_fit, aps_lin_fit, aps_corr = fit_apsidal_motion_oc(t_in, s_in, sec_mask, t0=t0, period=period)
        models["apsidal_motion"] = aps_fit
        aps_dbic_vs_lin = float(aps_lin_fit.bic - aps_fit.bic)
        e_sec_all = np.where(sec_mask, np.round((t_in - t0) / period - 0.5) + 0.5, np.round((t_in - t0) / period))
        y_all = t_in - (t0 + period * e_sec_all)
        off_sec = float(aps_lin_fit.params["static_sec_half_offset_days"])
        y_all_aligned = y_all - np.where(sec_mask, off_sec, -off_sec)
        inphase_ltte = fit_ltte_circular_oc(t_in, e_sec_all, y_all_aligned, s_in, period_star=period)
        inphase_bic_eff = inphase_ltte.bic + math.log(max(float(t_in.size), 2.0))
        aps_beats_inphase = (inphase_bic_eff - aps_fit.bic) >= 6.0

    # Lomb-Scargle periodogram on linear residuals
    eff_s_lin = np.sqrt(s_pri * s_pri + lin_fit.sigma_jit_days ** 2)
    ls_p, ls_pow, ls_bal, ls_perm = _lomb_scargle_fap(
        t_pri, lin_fit.residuals_days, eff_s_lin, period, n_perms=n_fap_perms
    )

    # Jitter dominance check
    med_err = float(np.median(s_pri)) if n_pri > 0 else 1.0
    jitter_dom = lin_fit.sigma_jit_days > 2.5 * med_err
    eff_bic_thresh = bic_threshold + (4.0 if jitter_dom else 0.0)

    vetting_flags: list[str] = []
    if clipped_indices:
        vetting_flags.append("timing_outliers_clipped")
    if unwrapped.cycle_ambiguity_flag:
        vetting_flags.append("cycle_ambiguity")
    if jitter_dom:
        vetting_flags.append("jitter_dominated")

    best_name = "linear"
    best_dbic = 0.0

    # Check apsidal motion first if strongly confirmed on joint primary + secondary
    aps_confirmed = (
        aps_fit is not None
        and aps_dbic_vs_lin >= eff_bic_thresh
        and aps_corr < -0.35
        and aps_beats_inphase
    )
    if aps_confirmed and aps_fit is not None:
        vetting_flags.append("apsidal_confirmed")
        best_name = "apsidal_motion"
        best_dbic = aps_dbic_vs_lin
    else:
        candidates_order = [
            "quadratic",
            "piecewise_jump",
            "cubic",
            "ltte_circular",
            "ltte_keplerian",
            "quadratic_plus_ltte",
        ]
        scored: list[tuple[float, str, OcModelFit]] = []
        for cname in candidates_order:
            fit = models.get(cname)
            if fit is None:
                continue
            dbic = float(lin_fit.bic - fit.bic)
            # Look-elsewhere trial-factor penalties for scanned changepoints & frequencies (FPR <= 5% guard!)
            req_thresh = eff_bic_thresh
            if cname == "piecewise_jump":
                req_thresh = eff_bic_thresh + 3.0
                if fit.derived.get("Delta_P_sigma", 0.0) < 3.5:
                    continue
            elif cname in {"ltte_circular", "ltte_keplerian", "quadratic_plus_ltte"}:
                req_thresh = eff_bic_thresh + 4.0
                ncyc = float(fit.derived.get("n_cycles", 0.0))
                if ncyc < min_ltte_cycles:
                    if "insufficient_cycle_coverage" not in vetting_flags:
                        vetting_flags.append("insufficient_cycle_coverage")
                    continue
                if ls_perm > 0.03 and dbic < req_thresh + 8.0:
                    continue
            elif cname == "cubic":
                req_thresh = eff_bic_thresh + 2.0
            if dbic < req_thresh:
                continue
            scored.append((dbic, cname, fit))

        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            top_dbic, top_name, top_fit = scored[0]
            for simp in ("quadratic", "piecewise_jump", "ltte_circular"):
                simp_fit = models.get(simp)
                if simp_fit is not None and simp_fit.n_params < top_fit.n_params:
                    simp_dbic = float(lin_fit.bic - simp_fit.bic)
                    if simp_dbic >= eff_bic_thresh and (top_dbic - simp_dbic) < 4.0:
                        top_dbic, top_name, top_fit = simp_dbic, simp, simp_fit
                        break
            best_name = top_name
            best_dbic = top_dbic

    best_fit = models[best_name]

    # Applegate (1992) vs Lanza (2020) energetics for periodic O-C modulations
    applegate_diag: dict[str, Any] = {}
    if best_name in {"ltte_circular", "ltte_keplerian", "quadratic_plus_ltte"}:
        ncyc = float(best_fit.derived.get("n_cycles", 0.0))
        if ncyc < 1.5 and "insufficient_cycle_coverage" not in vetting_flags:
            vetting_flags.append("insufficient_cycle_coverage")
        k_val = float(best_fit.params.get("K_days", best_fit.params.get("A_ltte_days", 0.0)))
        p_mod_d = float(best_fit.params.get("P_3_days", best_fit.params.get("P_mod_days", 0.0)))
        bp = binary_params or {}
        applegate_diag = compute_applegate_lanza_diagnostics(
            k_val,
            p_mod_d,
            period,
            m1_msun=float(bp.get("m1_msun", 1.0)),
            m2_msun=float(bp.get("m2_msun", 0.5)),
            r2_rsun=float(bp.get("r2_rsun", 0.5)),
            l2_lsun=float(bp.get("l2_lsun", 0.05)),
        )
        p_mod_yr = p_mod_d / DAYS_PER_JULIAN_YEAR
        ecc_val = float(best_fit.params.get("e_3", 0.0))
        if (is_contact_or_late_type or period < 0.65) and (1.0 <= p_mod_yr <= 60.0) and ecc_val < 0.25 and applegate_diag.get("lanza_feasible", False):
            vetting_flags.append("likely_applegate_vs_ltte")

    # Leave-One-Season-Out jackknife stability check
    if best_name == "apsidal_motion" and sec_mask is not None:
        loso_ok, loso_frac = _check_loso_stability(
            best_name, best_fit, t_in, np.zeros(t_in.size), np.zeros(t_in.size), s_in, t0=t0, period=period, is_secondary=sec_mask
        )
    else:
        loso_ok, loso_frac = _check_loso_stability(
            best_name, best_fit, t_pri, e_pri, y_pri, s_pri, t0=t0, period=period
        )

    # KIC 9832227 guard: Cook's distance / single-point leverage audit
    if best_name == "apsidal_motion" and sec_mask is not None:
        lev_audit = _cooks_single_point_leverage_audit(
            best_name, best_fit, t_in, np.zeros(t_in.size), np.zeros(t_in.size), s_in, t0=t0, period=period, eff_bic_thresh=eff_bic_thresh, is_secondary=sec_mask
        )
    else:
        lev_audit = _cooks_single_point_leverage_audit(
            best_name, best_fit, t_pri, e_pri, y_pri, s_pri, t0=t0, period=period, eff_bic_thresh=eff_bic_thresh
        )
    if lev_audit.get("single_point_leverage", False) and best_name != "linear":
        vetting_flags.append("single_point_leverage")

    # Pulley et al. (2022) guard: out-of-sample newest-season holdout predictive score
    if best_name == "apsidal_motion" and sec_mask is not None:
        holdout = _newest_season_holdout_score(
            best_name, t_in, np.zeros(t_in.size), np.zeros(t_in.size), s_in, t0=t0, period=period, is_secondary=sec_mask
        )
    else:
        holdout = _newest_season_holdout_score(
            best_name, t_pri, e_pri, y_pri, s_pri, t0=t0, period=period
        )
    if holdout.get("holdout_evaluated", False) and not holdout.get("holdout_improves_over_linear", True):
        vetting_flags.append("holdout_degraded")

    # Demote unstable or single-point-driven borderline false positives back to linear
    if (not loso_ok) and best_name != "linear":
        vetting_flags.append("loso_unstable")
        if best_dbic < eff_bic_thresh + 14.0:
            best_name = "linear"
            best_fit = lin_fit
            best_dbic = 0.0
    elif lev_audit.get("single_point_leverage", False) and best_name != "linear" and best_dbic < eff_bic_thresh + 10.0:
        best_name = "linear"
        best_fit = lin_fit
        best_dbic = 0.0

    # Block-bootstrap uncertainties on winning non-linear model
    if best_name == "apsidal_motion" and sec_mask is not None:
        boot_errs = _block_bootstrap_params(
            best_name, t_in, np.zeros(t_in.size), np.zeros(t_in.size), s_in, t0=t0, period=period, is_secondary=sec_mask, n_bootstrap=n_bootstrap, warm_start=best_fit
        )
    else:
        boot_errs = _block_bootstrap_params(
            best_name, t_pri, e_pri, y_pri, s_pri, t0=t0, period=period, n_bootstrap=n_bootstrap, warm_start=best_fit
        )

    dbic_vs_quad = 0.0
    if quad_fit is not None and best_name != "apsidal_motion":
        dbic_vs_quad = float(quad_fit.bic - best_fit.bic)

    is_sig = (best_name != "linear") and (best_dbic >= eff_bic_thresh) and loso_ok

    return OcAnalysisResult(
        t0_input=float(t0),
        period_input=float(period),
        unwrapped=unwrapped,
        models=models,
        best_model_name=best_name,
        best_model=best_fit,
        is_significant_detection=bool(is_sig),
        delta_bic_vs_linear=float(best_dbic),
        delta_bic_vs_quadratic=float(dbic_vs_quad),
        ls_best_period_days=ls_p,
        ls_max_power=ls_pow,
        ls_fap_baluev=ls_bal,
        ls_fap_perm=ls_perm,
        loso_stable=bool(loso_ok),
        loso_consistency_frac=float(loso_frac),
        bootstrap_uncertainties=boot_errs,
        vetting_flags=tuple(vetting_flags),
        diagnostics={
            "n_primary": int(n_pri),
            "n_secondary": int(np.sum(sec_mask)) if sec_mask is not None else 0,
            "span_days": span,
            "effective_bic_threshold": eff_bic_thresh,
            "apsidal_primary_secondary_corr": aps_corr,
            "apsidal_dbic_vs_joint_linear": aps_dbic_vs_lin,
            "clipped_outlier_indices": clipped_indices,
            **lev_audit,
            **holdout,
            **applegate_diag,
        },
    )


_OC_MODELS_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "fit_oc_random_walk_gp": ("photometry_app.core.oc_stochastic", "fit_oc_random_walk_gp"),
    "compare_deterministic_vs_stochastic_oc": ("photometry_app.core.oc_stochastic", "compare_deterministic_vs_stochastic_oc"),
    "fit_survey_band_offsets": ("photometry_app.core.oc_stochastic", "fit_survey_band_offsets"),
    "fit_deterministic_plus_gp": ("photometry_app.core.oc_advanced", "fit_deterministic_plus_gp"),
    "estimate_eddington_plakidis": ("photometry_app.core.oc_advanced", "estimate_eddington_plakidis"),
    "track_double_peaked_mira_branches": ("photometry_app.core.oc_advanced", "track_double_peaked_mira_branches"),
    "check_window_alias_veto": ("photometry_app.core.oc_advanced", "check_window_alias_veto"),
}


def __getattr__(name: str):
    spec = _OC_MODELS_LAZY_EXPORTS.get(name)
    if spec is not None:
        import importlib

        mod = importlib.import_module(spec[0])
        return getattr(mod, spec[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
