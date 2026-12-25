"""Synthetic variable-star light curve and O-C injection benchmark suite.

Generates physically realistic artificial observations across 10 variable star classes
(EA detached, EB semi-detached, EW contact + drifting O'Connell spots, eccentric
apsidal EA, RRab + Blazhko modulation, HADS, Cepheid, Mira, CV + AR(1) flickering,
Hot Jupiter flat-bottom transit) and 4 survey cadences (TESS 2-min, TESS 30-min,
dense AAVSO nights with partial truncation, and sparse multi-year multi-band ZTF/ASAS-SN/Gaia),
with white noise, time-aware AR(1) red noise, 3% gross outliers, and exact ground-truth O-C signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from photometry_app.core.oc_methods import _mikulasek_profile
from photometry_app.core.oc_models import DAYS_PER_JULIAN_YEAR, irwin_ltte_delay


@dataclass(frozen=True)
class VariableClassSpec:
    name: str
    period_days: float
    kind: str  # "minimum" or "maximum"
    base_mag: float
    typical_white_err: float
    typical_red_amp: float
    typical_red_tau_days: float
    has_secondary: bool = False
    is_contact: bool = False
    eccentricity: float = 0.0


@dataclass(frozen=True)
class OcSignalSpec:
    signal_type: str  # null_clean, null_red_spot_blazhko, linear_drift, quadratic_dpdt, ltte_eccentric, apsidal_motion, piecewise_jump
    params: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SyntheticLightCurve:
    var_class: str
    cadence: str
    signal_type: str
    kind: str
    t0_bjd: float
    period_days: float
    times_bjd: np.ndarray
    mags: np.ndarray
    mag_errs: np.ndarray
    bands: np.ndarray
    true_primary_times: np.ndarray
    true_primary_epochs: np.ndarray
    true_secondary_times: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    true_secondary_epochs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    signal_params: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


VARIABLE_CLASSES: dict[str, VariableClassSpec] = {
    "EA_detached": VariableClassSpec("EA_detached", 2.42, "minimum", 12.0, 0.008, 0.003, 0.03, has_secondary=True),
    "EB_semidetached": VariableClassSpec("EB_semidetached", 0.94, "minimum", 11.8, 0.008, 0.004, 0.04, has_secondary=True),
    "EW_contact_spots": VariableClassSpec("EW_contact_spots", 0.365, "minimum", 12.2, 0.008, 0.005, 0.03, has_secondary=True, is_contact=True),
    "EA_eccentric_apsidal": VariableClassSpec("EA_eccentric_apsidal", 3.12, "minimum", 11.5, 0.006, 0.002, 0.04, has_secondary=True, eccentricity=0.22),
    "RRab_blazhko": VariableClassSpec("RRab_blazhko", 0.542, "maximum", 13.0, 0.012, 0.006, 0.04),
    "HADS": VariableClassSpec("HADS", 0.088, "maximum", 11.5, 0.008, 0.003, 0.015),
    "Cepheid": VariableClassSpec("Cepheid", 5.36, "maximum", 9.5, 0.010, 0.005, 0.25),
    "Mira": VariableClassSpec("Mira", 285.0, "maximum", 10.5, 0.050, 0.040, 12.0),
    "CV_flickering": VariableClassSpec("CV_flickering", 0.162, "minimum", 14.5, 0.025, 0.065, 0.012),
    "HotJupiter_transit": VariableClassSpec("HotJupiter_transit", 1.85, "minimum", 10.2, 0.0012, 0.0007, 0.035),
}


# ---------------------------------------------------------------------------
# Phase-locked noiseless astrophysical waveforms (exact extremum at phase=0)
# ---------------------------------------------------------------------------


def _fourier_sum(phi: np.ndarray, amps: Sequence[float], phases: Sequence[float]) -> np.ndarray:
    out = np.zeros_like(phi, dtype=np.float64)
    for k, (a, p) in enumerate(zip(amps, phases), start=1):
        out = out + float(a) * np.cos(2.0 * np.pi * k * phi + float(p))
    return out


def _lock_fourier_extremum_offset(amps: Sequence[float], phases: Sequence[float], want_min_mag: bool) -> float:
    """Compute exact phase offset so waveform extremum sits identically at phase = 0."""
    grid = np.linspace(0.0, 1.0, 4000, endpoint=False)
    vals = _fourier_sum(grid, amps, phases)
    idx = int(np.argmin(vals) if want_min_mag else np.argmax(vals))
    phi0 = float(grid[idx])
    fn = (lambda p: float(_fourier_sum(np.array([p % 1.0]), amps, phases)[0])) if want_min_mag else (
        lambda p: -float(_fourier_sum(np.array([p % 1.0]), amps, phases)[0])
    )
    res = minimize_scalar(fn, bounds=(phi0 - 0.005, phi0 + 0.005), method="bounded")
    return float(res.x % 1.0) if res.success else phi0


# Pre-locked Fourier harmonics for asymmetric pulsators (steep rise -> slow decline, exact max at phase=0)
_RRAB_AMPS = (0.37, 0.19, 0.125, 0.075, 0.042, 0.022)
_RRAB_PHASES = (0.0, -2.35, -4.75, -0.90, -3.25, -5.55)
_RRAB_OFF = _lock_fourier_extremum_offset(_RRAB_AMPS, _RRAB_PHASES, want_min_mag=True)

_HADS_AMPS = (0.21, 0.072, 0.028, 0.011)
_HADS_PHASES = (0.0, -2.65, -5.30, -1.55)
_HADS_OFF = _lock_fourier_extremum_offset(_HADS_AMPS, _HADS_PHASES, want_min_mag=True)

_CEPH_AMPS = (0.31, 0.115, 0.048, 0.024, 0.012)
_CEPH_PHASES = (0.0, -2.95, -5.85, -2.60, -5.10)
_CEPH_OFF = _lock_fourier_extremum_offset(_CEPH_AMPS, _CEPH_PHASES, want_min_mag=True)

_MIRA_AMPS = (1.55, 0.24, 0.06)
_MIRA_PHASES = (0.0, -2.55, -5.10)
_MIRA_OFF = _lock_fourier_extremum_offset(_MIRA_AMPS, _MIRA_PHASES, want_min_mag=True)


def _signed_phase(phi: np.ndarray, center: float = 0.0) -> np.ndarray:
    return np.mod(phi - center + 0.5, 1.0) - 0.5


def evaluate_variable_waveform(
    var_class: str,
    phase: np.ndarray,
    times_bjd: np.ndarray,
    *,
    t0_bjd: float,
    period_days: float,
    enable_astrophysical_nuisance: bool = True,
    secondary_phase_arr: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Evaluate magnitude waveform with exact primary extremum at phase == 0."""
    spec = VARIABLE_CLASSES[var_class]
    ph = np.mod(np.asarray(phase, dtype=np.float64), 1.0)
    t = np.asarray(times_bjd, dtype=np.float64)
    dt = t - float(t0_bjd)
    m = np.full(ph.shape, spec.base_mag, dtype=np.float64)

    if var_class == "EA_detached":
        dp = _signed_phase(ph, 0.0)
        ds = _signed_phase(ph, 0.5)
        m += 0.85 * _mikulasek_profile(dp, d=0.026, gamma=1.6)
        m += 0.25 * _mikulasek_profile(ds, d=0.026, gamma=1.5)
        m += 0.012 * np.cos(4.0 * np.pi * ph)
        return m

    if var_class == "EB_semidetached":
        dp = _signed_phase(ph, 0.0)
        ds = _signed_phase(ph, 0.5)
        m += 0.14 * np.cos(4.0 * np.pi * ph) - 0.015 * np.cos(2.0 * np.pi * ph)
        m += 0.52 * _mikulasek_profile(dp, d=0.062, gamma=1.2)
        m += 0.18 * _mikulasek_profile(ds, d=0.062, gamma=1.15)
        return m

    if var_class == "EW_contact_spots":
        dp = _signed_phase(ph, 0.0)
        ds = _signed_phase(ph, 0.5)
        m += 0.28 * np.cos(4.0 * np.pi * ph) + 0.025 * np.cos(2.0 * np.pi * ph)
        m += 0.22 * _mikulasek_profile(dp, d=0.085, gamma=1.05)
        m += 0.17 * _mikulasek_profile(ds, d=0.085, gamma=1.05)
        if enable_astrophysical_nuisance:
            # Time-evolving O'Connell starspot wave (drifting phase & slow amplitude envelope)
            spot_amp = 0.042 * (0.75 + 0.25 * np.sin(2.0 * np.pi * dt / 610.0 + 0.4))
            spot_phase = 2.0 * np.pi * dt / 290.0 + 0.7
            m += spot_amp * np.sin(2.0 * np.pi * ph + spot_phase)
        return m

    if var_class == "EA_eccentric_apsidal":
        dp = _signed_phase(ph, 0.0)
        sec_ph = 0.5 if secondary_phase_arr is None else secondary_phase_arr
        ds = _signed_phase(ph, sec_ph)
        m += 0.68 * _mikulasek_profile(dp, d=0.022, gamma=1.7)
        m += 0.48 * _mikulasek_profile(ds, d=0.025, gamma=1.55)
        return m

    if var_class == "RRab_blazhko":
        base_wave = _fourier_sum(ph + _RRAB_OFF, _RRAB_AMPS, _RRAB_PHASES)
        if enable_astrophysical_nuisance:
            # Blazhko modulation (P_Bl ~ 47 d): ~28% amplitude mod + zero-mean peak-shape perturbation
            bl_ph = 2.0 * np.pi * dt / 47.0 + 0.3
            amp_mod = 1.0 + 0.28 * np.sin(bl_ph)
            # Peak flattening/sharpening perturbation localized near the top of the peak (zero mean over cycle)
            dp0 = _signed_phase(ph, 0.0)
            peak_flat = -0.055 * np.sin(bl_ph) * np.exp(-0.5 * (dp0 / 0.045) ** 2)
            m += amp_mod * base_wave + peak_flat + 0.03 * np.sin(bl_ph)
        else:
            m += base_wave
        return m

    if var_class == "HADS":
        return m + _fourier_sum(ph + _HADS_OFF, _HADS_AMPS, _HADS_PHASES)

    if var_class == "Cepheid":
        return m + _fourier_sum(ph + _CEPH_OFF, _CEPH_AMPS, _CEPH_PHASES)

    if var_class == "Mira":
        wave = _fourier_sum(ph + _MIRA_OFF, _MIRA_AMPS, _MIRA_PHASES)
        if enable_astrophysical_nuisance:
            # Cycle-to-cycle Mira amplitude variation (~10%)
            cyc_mod = 1.0 + 0.11 * np.sin(2.0 * np.pi * dt / (3.7 * period_days) + 0.6)
            return m + cyc_mod * wave
        return m + wave

    if var_class == "CV_flickering":
        dp = _signed_phase(ph, 0.0)
        # Sharp white-dwarf/accretion-disk eclipse + pre-eclipse bright-spot orbital hump
        m += 1.35 * _mikulasek_profile(dp, d=0.026, gamma=1.45)
        if enable_astrophysical_nuisance:
            # Bright-spot orbital hump peaking around phase -0.14 (just before ingress!)
            dh = _signed_phase(ph, -0.14)
            m -= 0.18 * np.exp(-0.5 * (dh / 0.11) ** 2)
        return m

    if var_class == "HotJupiter_transit":
        dp = _signed_phase(ph, 0.0)
        # Flat-bottom U-shaped transit (depth 0.018 mag, duty cycle ~ 4.6%, Gamma = 4.8)
        m += 0.018 * _mikulasek_profile(dp, d=0.023, gamma=4.8)
        return m

    raise ValueError(f"Unknown variable class: {var_class!r}")


# ---------------------------------------------------------------------------
# O-C ephemeris shift evaluator & AR(1) red-noise generator
# ---------------------------------------------------------------------------


def evaluate_oc_shift(
    signal: OcSignalSpec,
    times_bjd: np.ndarray,
    *,
    t0_bjd: float,
    period_days: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (primary_oc_days(t), secondary_phase_offset_from_primary(t) or None)."""
    t = np.asarray(times_bjd, dtype=np.float64)
    P = float(period_days)
    e_cont = (t - float(t0_bjd)) / P
    stype = signal.signal_type
    par = signal.params

    if stype in {"null_clean", "null_red_spot_blazhko"}:
        return np.zeros_like(t), None

    if stype == "linear_drift":
        dp = float(par.get("dP_days", 0.0))
        return dp * e_cont, None

    if stype == "quadratic_dpdt":
        q = float(par.get("Q_days_per_cycle2", 0.0))
        dp = float(par.get("dP_days", 0.0))
        return dp * e_cont + q * e_cont * e_cont, None

    if stype == "ltte_eccentric":
        a_ltte = float(par.get("A_ltte_days", 0.008))
        p3 = float(par.get("P_3_days", 900.0))
        ecc = float(par.get("e_3", 0.45))
        omega = float(par.get("omega_3_rad", 0.7))
        tp = float(par.get("T_p_bjd", t0_bjd + 0.25 * p3))
        return irwin_ltte_delay(t, a_ltte, p3, ecc, omega, tp), None

    if stype == "piecewise_jump":
        e_jump = float(par.get("E_jump", 0.0))
        dp_jump = float(par.get("Delta_P_days", 0.0))
        return dp_jump * np.maximum(0.0, e_cont - e_jump), None

    if stype == "apsidal_motion":
        ecc = float(par.get("e", 0.22))
        w0 = float(par.get("omega0_rad", 0.8))
        u_yr = float(par.get("U_aps_yr", 25.0))
        wdot = (2.0 * math.pi * P) / (u_yr * DAYS_PER_JULIAN_YEAR)
        w = w0 + wdot * e_cont
        # Exact Gimenez & Bastero (1995) O(e^5) expansion at i=90 deg
        t1 = 2.0 * ecc * np.cos(w)
        t2 = (0.75 * ecc**2 + 0.125 * ecc**4) * np.sin(2.0 * w)
        t3 = (ecc**3 / 3.0 + 0.125 * ecc**5) * np.cos(3.0 * w)
        t4 = -(5.0 / 32.0) * ecc**4 * np.sin(4.0 * w)
        t5 = (3.0 / 40.0) * ecc**5 * np.cos(5.0 * w)
        oc_pri = (P / (2.0 * math.pi)) * (-t1 + t2 + t3 + t4 - t5)
        oc_sec = (P / (2.0 * math.pi)) * (+t1 + t2 - t3 + t4 + t5)
        # Secondary minus primary phase separation relative to primary
        sec_sep = 0.5 + (oc_sec - oc_pri) / P
        return oc_pri, sec_sep

    raise ValueError(f"Unknown signal_type: {stype!r}")


def generate_ar1_red_noise(
    times_bjd: np.ndarray,
    sigma_red: float,
    tau_days: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Time-aware Ornstein-Uhlenbeck / AR(1) correlated red noise for arbitrary irregular cadences."""
    t = np.asarray(times_bjd, dtype=np.float64)
    n = t.size
    if n == 0 or sigma_red <= 0.0 or tau_days <= 0.0:
        return np.zeros(n, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, sigma_red)
    dt = np.diff(t)
    phi = np.exp(-np.maximum(dt, 0.0) / float(tau_days))
    innov_std = sigma_red * np.sqrt(np.maximum(1.0 - phi * phi, 0.0))
    eps = rng.normal(0.0, 1.0, size=n - 1)
    for i in range(n - 1):
        out[i + 1] = phi[i] * out[i] + innov_std[i] * eps[i]
    return out


# ---------------------------------------------------------------------------
# Realistic cadence timestamp generators
# ---------------------------------------------------------------------------


def _generate_cadence_times(
    cadence: str,
    period_days: float,
    t0_bjd: float,
    *,
    span_days: float,
    n_events_target: int,
    partial_eclipse_frac: float,
    rng: np.random.Generator,
    signal: OcSignalSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (times_bjd, bands) for TESS 2-min, TESS 30-min, dense AAVSO nights, or sparse survey."""
    if cadence == "tess_2min":
        dt = 2.0 / 1440.0
        # Multi-sector TESS if span > 60 d, else single 27-day sector
        if span_days <= 40.0:
            t = np.arange(t0_bjd, t0_bjd + min(span_days, 27.0), dt)
        else:
            # Place 27-day sectors spaced across baseline (e.g. Years 1, 3, 5)
            n_sec = max(2, min(5, int(round(span_days / 365.0)) + 1))
            starts = np.linspace(t0_bjd, t0_bjd + max(span_days - 27.0, 27.0), n_sec)
            segs = [np.arange(s, s + 27.0, dt) for s in starts]
            t = np.concatenate(segs)
        # Drop ~3% data downlink gap
        keep = rng.random(t.size) > 0.03
        t = t[keep]
        return t, np.full(t.size, "TESS", dtype=object)

    if cadence == "tess_30min":
        dt = 30.0 / 1440.0
        if span_days <= 40.0:
            t = np.arange(t0_bjd, t0_bjd + min(span_days, 27.0), dt)
        else:
            n_sec = max(2, min(6, int(round(span_days / 300.0)) + 1))
            starts = np.linspace(t0_bjd, t0_bjd + max(span_days - 27.0, 27.0), n_sec)
            t = np.concatenate([np.arange(s, s + 27.0, dt) for s in starts])
        keep = rng.random(t.size) > 0.02
        t = t[keep]
        return t, np.full(t.size, "TESS", dtype=object)

    if cadence == "aavso_dense":
        # Ground-based CCD observing runs targeted near actual eclipses/maxima across span_days
        # (matching real observers who track ephemeris drift rather than staring at flat out-of-eclipse sky)
        n_ev = max(6, n_events_target)
        max_ep = max(n_ev * 2, int(span_days / period_days))
        chosen_eps = np.unique(np.round(np.linspace(0, max_ep, n_ev)).astype(np.int64))
        runs: list[np.ndarray] = []
        run_half = float(np.clip(0.24 * period_days, 0.035, 0.22))
        dt_cad = float(np.clip(run_half / 22.0, 1.5 / 1440.0, 6.0 / 1440.0))
        for ep in chosen_eps:
            tc_nom = t0_bjd + float(ep) * period_days
            if signal is not None:
                oc_val, _ = evaluate_oc_shift(signal, np.array([tc_nom]), t0_bjd=t0_bjd, period_days=period_days)
                oc_val, _ = evaluate_oc_shift(signal, np.array([tc_nom + float(oc_val[0])]), t0_bjd=t0_bjd, period_days=period_days)
                tc = tc_nom + float(oc_val[0]) + float(rng.uniform(-0.08, 0.08) * run_half)
            else:
                tc = tc_nom
            lo = tc - run_half
            hi = tc + run_half
            # Partial eclipse truncation on a random subset of nights!
            if partial_eclipse_frac > 0.0 and rng.random() < partial_eclipse_frac:
                if rng.random() < 0.5:
                    lo = tc - rng.uniform(0.10, 0.35) * run_half
                else:
                    hi = tc + rng.uniform(0.10, 0.35) * run_half
            ts = np.arange(lo, hi, dt_cad)
            ts = ts + rng.normal(0.0, 0.05 * dt_cad, size=ts.size)
            runs.append(np.sort(ts))
        t = np.sort(np.concatenate(runs))
        return t, np.full(t.size, "V", dtype=object)

    if cadence == "sparse_survey":
        # Multi-year ZTF / ASAS-SN / Gaia cadence: annual visibility seasons (~190d on, ~175d off), multi-band g/r
        n_seasons = max(4, int(round(span_days / 365.25)))
        ts_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for s_idx in range(n_seasons):
            s_start = t0_bjd + s_idx * 365.25
            s_len = 195.0
            n_pts = int(rng.integers(55, 85))
            ts = np.sort(s_start + rng.uniform(0.0, s_len, size=n_pts))
            bs = rng.choice(["r", "g"], size=n_pts, p=[0.6, 0.4]).astype(object)
            ts_list.append(ts)
            b_list.append(bs)
        t = np.concatenate(ts_list)
        b = np.concatenate(b_list)
        order = np.argsort(t)
        return t[order], b[order]

    raise ValueError(f"Unknown cadence: {cadence!r}")


# ---------------------------------------------------------------------------
# Main synthetic light curve generator
# ---------------------------------------------------------------------------


def simulate_variable_star_lightcurve(
    var_class: str,
    cadence: str,
    signal: OcSignalSpec,
    *,
    t0_bjd: float = 2458500.0,
    span_days: float | None = None,
    n_events_target: int = 24,
    outlier_frac: float = 0.03,
    partial_eclipse_frac: float = 0.30,
    underestimate_err_factor: float = 1.0,
    include_red_noise: bool = True,
    seed: int = 42,
) -> SyntheticLightCurve:
    """Simulate a realistic light curve with exact injected ground-truth O-C timings."""
    rng = np.random.default_rng(seed)
    spec = VARIABLE_CLASSES[var_class]
    P = spec.period_days

    if span_days is None:
        if var_class == "Mira":
            span_days = 3650.0  # 10 years for Mira
        elif cadence in {"tess_2min", "tess_30min"}:
            span_days = 27.0 if signal.signal_type in {"null_clean", "null_red_spot_blazhko"} else 1460.0
        elif cadence == "sparse_survey":
            span_days = 2555.0  # 7 years
        else:
            span_days = max(1460.0, n_events_target * P * 4.0)

    # Special handling for Mira (long period -> sparse survey spans 10+ cycles cleanly)
    if var_class == "Mira" and cadence == "sparse_survey":
        span_days = max(span_days, 3650.0)

    times, bands = _generate_cadence_times(
        cadence,
        P,
        t0_bjd,
        span_days=span_days,
        n_events_target=n_events_target,
        partial_eclipse_frac=partial_eclipse_frac,
        rng=rng,
        signal=signal,
    )

    # Evaluate exact O-C shift at every timestamp
    oc_t, sec_sep_t = evaluate_oc_shift(signal, times, t0_bjd=t0_bjd, period_days=P)
    phase = np.mod((times - (t0_bjd + oc_t)) / P, 1.0)

    enable_nuis = signal.signal_type != "null_clean"
    mags_clean = evaluate_variable_waveform(
        var_class,
        phase,
        times,
        t0_bjd=t0_bjd,
        period_days=P,
        enable_astrophysical_nuisance=enable_nuis,
        secondary_phase_arr=sec_sep_t,
        rng=rng,
    )

    # Multi-band zero-point + color amplitude scaling for sparse multi-band surveys
    if np.any(bands == "g"):
        g_mask = bands == "g"
        base_med = spec.base_mag
        # g-band is +0.45 mag fainter with 1.18x larger variability amplitude
        mags_clean[g_mask] = (base_med + 0.45) + 1.18 * (mags_clean[g_mask] - base_med)

    # Photometric white noise + AR(1) red noise + 3% gross outliers
    white_sig = spec.typical_white_err * (0.45 if cadence in {"tess_2min", "tess_30min"} and var_class != "HotJupiter_transit" else 1.0)
    if cadence == "sparse_survey":
        white_sig *= 1.4
    mag_errs_true = white_sig * rng.uniform(0.85, 1.15, size=times.size)
    noise_white = rng.normal(0.0, mag_errs_true)

    red_amp = spec.typical_red_amp if (include_red_noise and signal.signal_type != "null_clean") else 0.0
    noise_red = generate_ar1_red_noise(times, red_amp, spec.typical_red_tau_days, rng)
    mags = mags_clean + noise_white + noise_red

    # Inject gross 3% outliers (cosmic rays / clouds)
    n_out = int(round(outlier_frac * times.size)) if signal.signal_type != "null_clean" else 0
    if n_out > 0:
        out_idx = rng.choice(times.size, size=n_out, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_out)
        mags[out_idx] += signs * rng.uniform(5.5, 14.0, size=n_out) * mag_errs_true[out_idx]

    reported_errs = mag_errs_true / max(underestimate_err_factor, 0.2)

    # Exact ground-truth primary (& secondary) extremum times across observed epochs
    e_lo = int(math.floor((times[0] - t0_bjd) / P)) - 1
    e_hi = int(math.ceil((times[-1] - t0_bjd) / P)) + 1
    if e_hi - e_lo <= 10000:
        all_eps = np.arange(e_lo, e_hi + 1, dtype=np.int64)
    else:
        all_eps = np.unique(np.round((times - t0_bjd) / P).astype(np.int64))
    t_calc = t0_bjd + all_eps.astype(np.float64) * P
    oc_ep, sec_sep_ep = evaluate_oc_shift(signal, t_calc, t0_bjd=t0_bjd, period_days=P)
    # 1 fixed-point refinement so t_true = t_calc + oc(t_true) is exact for time-dependent LTTE
    oc_ep, sec_sep_ep = evaluate_oc_shift(signal, t_calc + oc_ep, t0_bjd=t0_bjd, period_days=P)
    t_pri_true = t_calc + oc_ep

    t_sec_true = np.zeros(0, dtype=np.float64)
    sec_eps = np.zeros(0, dtype=np.int64)
    if spec.has_secondary:
        sec_eps = all_eps.copy()
        if sec_sep_ep is not None:
            t_sec_true = t_pri_true + sec_sep_ep * P
        else:
            t_sec_true = t_pri_true + 0.5 * P

    return SyntheticLightCurve(
        var_class=var_class,
        cadence=cadence,
        signal_type=signal.signal_type,
        kind=spec.kind,
        t0_bjd=float(t0_bjd),
        period_days=float(P),
        times_bjd=times,
        mags=mags,
        mag_errs=reported_errs,
        bands=bands,
        true_primary_times=t_pri_true,
        true_primary_epochs=all_eps,
        true_secondary_times=t_sec_true,
        true_secondary_epochs=sec_eps,
        signal_params=dict(signal.params),
        metadata={
            "white_sig": white_sig,
            "red_amp": red_amp,
            "n_outliers": n_out,
            "span_days": float(times[-1] - times[0]) if times.size >= 2 else 0.0,
        },
    )


def match_true_timing(
    t_est: float,
    true_times: np.ndarray,
    period_days: float,
) -> tuple[float, float]:
    """Return (nearest_true_time, error_days = t_est - t_true)."""
    idx = int(np.argmin(np.abs(true_times - float(t_est))))
    t_tr = float(true_times[idx])
    err = float(t_est) - t_tr
    # Guard against > 0.5 P mismatch if true_times only spans observed epochs
    if abs(err) > 0.5 * period_days:
        n_shift = round(err / period_days)
        t_tr = t_tr + n_shift * period_days
        err = float(t_est) - t_tr
    return t_tr, err


# ---------------------------------------------------------------------------
# Round 3: 7-Case Real-World Archive Stress Suite (modeled on real gold-standard failures)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealWorldStressCase:
    """Structured synthetic stress test mirroring a documented real-archive failure mode."""

    name: str
    real_star_analog: str
    description: str
    payload: dict[str, Any]


def generate_stress_multiyear_gap_archive(seed: int = 301) -> RealWorldStressCase:
    """Case 1: Noisy multi-year archive with 2-8 yr gaps (15k-65k cycle jumps), analog of HW Vir / CY Aqr / AB And."""
    rng = np.random.default_rng(seed)
    t0 = 2445730.556
    P_cat = 0.11671955  # HW Vir-like ultra-short period
    # True slight period offset (+1.8e-7 d) + gentle LTTE (K=0.0028 d, P3=5000 d)
    dp_true = 1.8e-7
    k_ltte = 0.0028
    p3 = 5000.0

    # 4 observing clusters separated by 3.5 yr, 7.5 yr, and 5.0 yr gaps (~11k, 23k, 16k cycle jumps!)
    # First cluster is a noisy 10-point seasonal BAV visual/CCD cluster (short lever arm -> old local slope ran away!)
    clusters_e = [
        np.sort(rng.integers(0, 1200, size=12)),
        np.sort(rng.integers(12500, 16000, size=18)),
        np.sort(rng.integers(42000, 47000, size=22)),
        np.sort(rng.integers(75000, 81000, size=20)),
    ]
    true_epochs = np.unique(np.concatenate(clusters_e)).astype(np.int64)
    t_nom = t0 + true_epochs.astype(np.float64) * P_cat
    oc_true = dp_true * true_epochs.astype(np.float64) + k_ltte * np.sin(2.0 * np.pi * (t_nom - t0) / p3)
    # Realistic heterogeneous archive errors (historical BAV noisy ~0.0012 d -> modern TESS ~0.00015 d)
    errs = np.where(true_epochs < 20000, 0.0012, np.where(true_epochs < 60000, 0.00045, 0.00015))
    noise = rng.normal(0.0, errs)
    # Inject one 3.5-sigma bad visual timing in the initial cluster (triggers naive local-slope runaway!)
    noise[min(5, noise.size - 1)] += 0.0045
    times = t_nom + oc_true + noise

    return RealWorldStressCase(
        name="multiyear_gap_unwrapping",
        real_star_analog="HW Vir / CY Aqr / AB And",
        description="Multi-decade archive with noisy 12-pt early cluster + 3.5-7.5 yr gaps (15k-30k cycles).",
        payload={
            "times_bjd": times,
            "times_err": errs,
            "t0": t0,
            "period": P_cat,
            "true_epochs": true_epochs,
            "true_oc_days": oc_true,
        },
    )


def generate_stress_unmarked_secondaries(seed: int = 302) -> RealWorldStressCase:
    """Case 2: 50% unmarked secondary minima in EW binary (SW Lac / W UMa) + eccentric apsidal guard."""
    rng = np.random.default_rng(seed)
    # Subcase A: SW Lac-like contact binary with 50% unmarked secondaries + O-C modulation
    t0_ew = 2450000.123
    P_ew = 0.320715
    n_ew = 80
    ep_base = np.sort(rng.integers(0, 28000, size=n_ew))
    is_sec_true = rng.random(n_ew) < 0.50
    ep_eff = ep_base.astype(np.float64) + np.where(is_sec_true, 0.5, 0.0)
    t_nom = t0_ew + ep_eff * P_ew
    oc_ew = 0.011 * np.sin(2.0 * np.pi * (t_nom - t0_ew) / 4200.0) + 1.5e-7 * ep_eff
    t_ew = t_nom + oc_ew + rng.normal(0.0, 0.0009, size=n_ew)

    # Subcase B: Eccentric apsidal binary guard (e=0.28, secondary displaced to phase ~0.64)
    t0_ecc = 2452000.5
    P_ecc = 2.3470
    n_ecc = 50
    ep_ecc = np.sort(rng.integers(0, 4000, size=n_ecc))
    is_sec_ecc = rng.random(n_ecc) < 0.48
    e_ecc = 0.28
    # Phase of secondary displaced by +2*e*cos(omega)/pi ~ +0.14 -> phase ~ 0.64
    w_ecc = 0.35 + 0.0003 * ep_ecc
    sec_shift = (2.0 * e_ecc / math.pi) * np.cos(w_ecc)
    t_ecc = t0_ecc + (ep_ecc + np.where(is_sec_ecc, 0.5 + sec_shift, 0.0)) * P_ecc + rng.normal(0.0, 0.0008, size=n_ecc)

    return RealWorldStressCase(
        name="unmarked_secondary_minima",
        real_star_analog="SW Lac / W UMa (+ eccentric guard)",
        description="50% unmarked secondary minima near phase 0.50 plus eccentric binary safety guard.",
        payload={
            "ew_times_bjd": t_ew,
            "ew_t0": t0_ew,
            "ew_period": P_ew,
            "ew_is_secondary_true": is_sec_true,
            "ecc_times_bjd": t_ecc,
            "ecc_t0": t0_ecc,
            "ecc_period": P_ecc,
            "ecc_is_secondary_true": is_sec_ecc,
        },
    )


def generate_stress_double_mode_pulsator(seed: int = 303) -> RealWorldStressCase:
    """Case 3: Double-mode beating HADS (AE UMa analog: F0=11.6256 d^-1, F1=15.0314 d^-1 + combinations)."""
    rng = np.random.default_rng(seed)
    f0 = 11.62560
    P0 = 1.0 / f0
    f1 = 15.031433
    t0 = 2459000.0
    # 12 days at TESS 2-min cadence (~8,640 pts, ~140 cycles)
    dt_cad = 2.0 / 1440.0
    t = t0 + np.arange(0.0, 12.0, dt_cad)
    # Small linear period offset so we verify pre-whitening preserves true O-C!
    dp_true = 2.5e-6  # ~+30 s over 12 days
    oc_t = dp_true * ((t - t0) / P0)

    # Sawtooth primary pulsation (locked to peak at phase 0)
    def _pri_wave(ph: np.ndarray) -> np.ndarray:
        return (
            -0.22 * np.cos(2.0 * np.pi * ph)
            - 0.085 * np.cos(4.0 * np.pi * ph + 0.85)
            - 0.035 * np.cos(6.0 * np.pi * ph + 1.65)
            - 0.015 * np.cos(8.0 * np.pi * ph + 2.45)
        )

    g = np.linspace(0.0, 1.0, 20000, endpoint=False)
    ph_pk = float(g[int(np.argmin(_pri_wave(g)))])
    ph_pri = np.mod((t - (t0 + oc_t)) / P0 + ph_pk, 1.0)
    y_pri = 11.4 + _pri_wave(ph_pri)

    # Strong beating first-overtone F1 + nonlinear combination modes (F1 +/- F0, 2F0 + F1)
    ang1 = 2.0 * np.pi * f1 * (t - t0)
    ang0 = 2.0 * np.pi * f0 * (t - t0)
    y_sec = (
        0.095 * np.cos(ang1 + 0.4)
        + 0.038 * np.cos(ang0 + ang1 - 0.3)
        + 0.028 * np.cos(ang1 - ang0 + 1.1)
        + 0.014 * np.cos(2.0 * ang0 + ang1 + 0.7)
    )
    err = np.full(t.size, 0.004, dtype=np.float64)
    y_obs = y_pri + y_sec + rng.normal(0.0, err)

    e_all = np.arange(0, int(math.floor(12.0 / P0)) + 1, dtype=np.int64)
    t_true = t0 + e_all.astype(np.float64) * (P0 + dp_true)
    return RealWorldStressCase(
        name="double_mode_pulsator_beating",
        real_star_analog="AE UMa",
        description="Double-mode HADS with F1 overtone + nonlinear combinations beating against F0.",
        payload={
            "times_bjd": t,
            "mags": y_obs,
            "mag_errs": err,
            "f0": f0,
            "f1": f1,
            "t0": t0,
            "period": P0,
            "true_max_times": t_true,
        },
    )


def generate_stress_tess_20s_low_snr_transit(seed: int = 304) -> RealWorldStressCase:
    """Case 4: TESS 20-sec low-per-point-SNR flat-bottom transit (WASP-4 b s0028/s0029 analog)."""
    rng = np.random.default_rng(seed)
    t0 = 2459065.42
    P = 1.3382315
    dt_20s = 20.0 / 86400.0
    depth = 0.0245
    # With gamma=6.5, u_half = arccosh(1 - ln(1 - 0.5^(1/6.5))) = 1.86 -> FWHM = 2*1.86*d_tr = 0.090 d (~2.15 hr, exact WASP-4 b!)
    d_tr = 0.0242
    gamma_tr = 6.5  # flat-bottom box-like transit
    sigma_pt = 0.0082  # SNR/pt ~ 2.99 (just like real WASP-4 b 20-sec!)

    windows: list[dict[str, Any]] = []
    # 12 transits including 2 asymmetrically framed (still complete > 1.5*half_width from both edges!)
    for idx in range(12):
        tc = t0 + idx * P
        if idx in {3, 8}:
            # Asymmetric framing: 0.080 d left (> 1.75 * half-duration), 0.176 d right -> ~1,106 pts, 100% complete!
            t_w = np.arange(tc - 0.080, tc + 0.176, dt_20s)
        else:
            # Standard symmetric ~1,106-pt 20-sec window (0.256 d wide)
            t_w = np.arange(tc - 0.128, tc + 0.128, dt_20s)
        psi = _mikulasek_profile(t_w - tc, d_tr, gamma_tr)
        red = generate_ar1_red_noise(t_w, 0.0012, 0.015, rng)
        y_w = 12.5 + depth * psi + rng.normal(0.0, sigma_pt, size=t_w.size) + red
        e_w = np.full(t_w.size, sigma_pt, dtype=np.float64)
        windows.append({"times": t_w, "mags": y_w, "errs": e_w, "t_true": tc, "asymmetric_frame": idx in {3, 8}})

    t_all = np.concatenate([w["times"] for w in windows])
    y_all = np.concatenate([w["mags"] for w in windows])
    e_all = np.concatenate([w["errs"] for w in windows])
    return RealWorldStressCase(
        name="tess_20s_low_snr_transit",
        real_star_analog="WASP-4 b (TESS 20-sec)",
        description="12 TESS 20-sec flat-bottom transits (~1,106 pts each, SNR/pt ~ 3.0) incl. asymmetric framing.",
        payload={
            "windows": windows,
            "times_bjd": t_all,
            "mags": y_all,
            "mag_errs": e_all,
            "t0": t0,
            "period": P,
        },
    )


def generate_stress_sawtooth_single_night_hads(seed: int = 305) -> RealWorldStressCase:
    """Case 5: Single-night sawtooth HADS with template=None (DY Her analog: P=0.1486 d, asym=+0.33)."""
    rng = np.random.default_rng(seed)
    P = 0.148631
    t0 = 2459200.0

    def _wave(ph: np.ndarray) -> np.ndarray:
        return (
            -0.25 * np.cos(2.0 * np.pi * ph)
            - 0.10 * np.cos(4.0 * np.pi * ph + 0.90)
            - 0.045 * np.cos(6.0 * np.pi * ph + 1.70)
            - 0.020 * np.cos(8.0 * np.pi * ph + 2.50)
        )

    g = np.linspace(0.0, 1.0, 40000, endpoint=False)
    ph_pk = float(g[int(np.argmin(_wave(g)))])

    nights: list[dict[str, Any]] = []
    for i in range(24):
        tc = t0 + (i * 19) * P
        # Mix partial (0.56 P) and full-cycle (0.88 P) single-night runs
        hw = (0.28 * P) if (i % 2 == 0) else (0.44 * P)
        n_pts = 44 if (i % 2 == 0) else 62
        t_n = np.linspace(tc - hw, tc + hw, n_pts) + rng.normal(0.0, 0.0001, size=n_pts)
        t_n = np.sort(t_n)
        ph = np.mod((t_n - tc) / P + ph_pk, 1.0)
        e_n = np.full(n_pts, 0.006, dtype=np.float64)
        y_n = 10.4 + _wave(ph) + rng.normal(0.0, e_n)
        nights.append({"times": t_n, "mags": y_n, "errs": e_n, "t_true": tc, "span_phase": float((t_n[-1] - t_n[0]) / P)})

    return RealWorldStressCase(
        name="sawtooth_single_night_hads",
        real_star_analog="DY Her (template=None)",
        description="24 single-night sawtooth HADS maxima evaluated without a master template.",
        payload={"nights": nights, "period": P, "t0": t0},
    )


def generate_stress_phase_gapped_rrab(seed: int = 306) -> RealWorldStressCase:
    """Case 6: Phase-gapped RRab with empty [0.0, 0.45] gap (AAVSO RR Lyr analog)."""
    rng = np.random.default_rng(seed)
    P = 0.5668378
    t0 = 2458800.0

    def _rr_wave(ph: np.ndarray) -> np.ndarray:
        return (
            -0.36 * np.cos(2.0 * np.pi * ph)
            - 0.16 * np.cos(4.0 * np.pi * ph + 1.05)
            - 0.08 * np.cos(6.0 * np.pi * ph + 2.05)
            - 0.035 * np.cos(8.0 * np.pi * ph + 3.00)
        )

    g = np.linspace(0.0, 1.0, 40000, endpoint=False)
    ph_pk = float(g[int(np.argmin(_rr_wave(g)))])

    # Training points strictly in phase [0.45, 1.0) — leaving [0.00, 0.45) 100% EMPTY!
    # Wait: put the maximum peak near phase 0.72 relative to arbitrary t0_init so the peak IS observed
    # while [0.0, 0.45] is completely unobserved (exactly mirroring an AAVSO campaign missing half the phase!).
    phi_peak_obs = 0.72
    ep_tr = rng.integers(0, 800, size=260)
    ph_tr = rng.uniform(0.45, 0.995, size=260)
    t_tr = np.sort(t0 + (ep_tr + ph_tr) * P)
    ph_eval = np.mod((t_tr - t0) / P - phi_peak_obs + ph_pk, 1.0)
    e_tr = np.full(t_tr.size, 0.015, dtype=np.float64)
    y_tr = 7.7 + _rr_wave(ph_eval) + rng.normal(0.0, e_tr)

    # Also build 10 clean test pulses (around the observed peak phase 0.72) to verify timing lock!
    test_pulses: list[dict[str, Any]] = []
    for k in range(10):
        ep_k = 850 + k * 25
        tc = t0 + (ep_k + phi_peak_obs) * P + 0.004 * math.sin(k)
        t_k = np.linspace(tc - 0.25 * P, tc + 0.25 * P, 45)
        ph_k = np.mod((t_k - tc) / P + ph_pk, 1.0)
        e_k = np.full(t_k.size, 0.012, dtype=np.float64)
        y_k = 7.7 + _rr_wave(ph_k) + rng.normal(0.0, e_k)
        test_pulses.append({"times": t_k, "mags": y_k, "errs": e_k, "t_true": tc})

    return RealWorldStressCase(
        name="phase_gapped_rrab_template",
        real_star_analog="RR Lyr (AAVSO empty [0.0, 0.45] gap)",
        description="RRab template built with 45% empty phase gap [0.0, 0.45] under explicit mode='bspline'.",
        payload={
            "train_times": t_tr,
            "train_mags": y_tr,
            "train_errs": e_tr,
            "t0_init": t0,
            "period": P,
            "true_peak_phase": phi_peak_obs,
            "gap_range": (0.0, 0.45),
            "test_pulses": test_pulses,
        },
    )


def generate_stress_extreme_thermal_pulse_mira(seed: int = 307) -> RealWorldStressCase:
    """Case 7: Extreme thermal-pulse Mira dropping -3.2 d/yr (T UMi / R Aql analog, >10 cycle slips)."""
    rng = np.random.default_rng(seed)
    t0 = 2444000.0
    p0 = 315.0
    dp_dyr = -3.2  # -3.2 days/yr thermal pulse (like T UMi!)
    rate_d_per_d = dp_dyr / DAYS_PER_JULIAN_YEAR

    # Exact phase integration for P(t) = p0 + r*(t - t0):
    # Phi(t) = int_{t0}^t du / (p0 + r*(u - t0)) = (1/r) * ln(1 + r*(t - t0)/p0)
    # Invert for exact maximum times t_E where Phi(t_E) = E:
    # t_E = t0 + (p0 / r) * (exp(r * E) - 1)
    true_epochs_all = np.arange(0, 48, dtype=np.int64)
    t_max_exact = t0 + (p0 / rate_d_per_d) * (np.exp(rate_d_per_d * true_epochs_all.astype(np.float64)) - 1.0)
    # Drop 8 cycles (including a 2-cycle and a 3-cycle missing observing gap!) to stress-test unwrapping
    drop_set = {7, 8, 19, 20, 21, 33, 34, 41}
    keep_mask = np.asarray([int(e) not in drop_set for e in true_epochs_all], dtype=bool)
    true_epochs = true_epochs_all[keep_mask]
    t_max_obs = t_max_exact[keep_mask] + rng.normal(0.0, 5.5, size=int(np.sum(keep_mask)))
    t_max_err = np.full(t_max_obs.size, 6.0, dtype=np.float64)

    # Full AAVSO-like 35-year light curve (~650 points) for WWZ P(t) tracking
    t_end = float(t_max_exact[-1]) + 80.0
    t_lc = np.sort(rng.uniform(t0 - 40.0, t_end, size=650))
    phi_lc = (1.0 / rate_d_per_d) * np.log(np.maximum(1.0 + rate_d_per_d * (t_lc - t0) / p0, 0.1))
    y_lc = 11.2 - 2.1 * np.cos(2.0 * np.pi * phi_lc) - 0.35 * np.cos(4.0 * np.pi * phi_lc + 0.5) + rng.normal(0.0, 0.25, size=t_lc.size)

    return RealWorldStressCase(
        name="extreme_thermal_pulse_mira",
        real_star_analog="T UMi / R Aql (-3.2 d/yr)",
        description="35-year thermal-pulse Mira (P: 315 d -> 203 d, >10 cycle drop) with missing-season gaps.",
        payload={
            "max_times_bjd": t_max_obs,
            "max_times_err": t_max_err,
            "true_epochs": true_epochs,
            "lc_times_bjd": t_lc,
            "lc_mags": y_lc,
            "t0": t0,
            "initial_period": p0,
            "true_dp_dyr": dp_dyr,
        },
    )


def generate_real_world_stress_suite(seed: int = 300) -> list[RealWorldStressCase]:
    """Generate all 7 real-world archive stress cases with deterministic sub-seeds."""
    return [
        generate_stress_multiyear_gap_archive(seed=seed + 1),
        generate_stress_unmarked_secondaries(seed=seed + 2),
        generate_stress_double_mode_pulsator(seed=seed + 3),
        generate_stress_tess_20s_low_snr_transit(seed=seed + 4),
        generate_stress_sawtooth_single_night_hads(seed=seed + 5),
        generate_stress_phase_gapped_rrab(seed=seed + 6),
        generate_stress_extreme_thermal_pulse_mira(seed=seed + 7),
    ]
