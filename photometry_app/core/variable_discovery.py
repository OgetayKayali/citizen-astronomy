"""Differential Photometry Discover V3: adaptive ADU tiering, artifact vetting, detrending, and variability scoring.

Implements the cross-field & LODO-CV validated Discover V3 pipeline:
- Adaptive sky-noise & saturation ADU groups: Ideal, Possible, and Extreme End.
- Empirical magnitude-to-ADU calibration for estimating the best magnitude range and Gaia query depth.
- Positional (3") exclusion of known VSX variables and exoplanet hosts.
- Blind PSF-wing crowding/blend detection (with field-wide rigid WCS centroid offset subtraction) and
  universal flare-safe single-frame cosmic-ray masking + contiguity-aware PSF-concentration artifact vetting.
- Leave-one-out blend-free quiet comparison pool screening with 3-step Huber-IRLS weighting and 25% weight cap.
- Empirical per-frame cloud/quality error inflation, self-gated coherent SysRem PDC-MAP common-mode detrending,
  and 2D spatial Pont red-noise scaling.
- Meridian-flip-safe multi-scale time-binned chi2, fine-grid + multi-harmonic (H=1,2,3) Lomb-Scargle partial-F,
  smooth cubic partial-F, gap-aware Stetson L, Irregular Autoregressive (IAR) persistence, single-eclipse box
  matched filter with Tukey biweight high-pass, vectorized 140-knot ADU-binned z-normalization, and smooth ramp.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from photometry_app.core.image_io import read_differential_photometry_image_data, read_header
from photometry_app.core.models import CatalogStar, LightCurveSeries, PhotometryMeasurement
from photometry_app.core.photometry import _estimate_frame_fwhm, _resolve_saturation_threshold


# ---------------------------------------------------------------------------
# Adaptive ADU group constants (cross-field validated on focused & defocused data)
# ---------------------------------------------------------------------------
DISCOVER_TIER_IDEAL = "ideal"
DISCOVER_TIER_POSSIBLE = "possible"
DISCOVER_TIER_EXTREME = "extreme"
DISCOVER_TIER_EXCLUDED_SATURATED = "excluded_saturated"
DISCOVER_TIER_EXCLUDED_FAINT = "excluded_faint"
DISCOVER_TIER_UNCLASSIFIED = "unclassified"

DISCOVER_SELECTABLE_TIERS: tuple[str, ...] = (
    DISCOVER_TIER_IDEAL,
    DISCOVER_TIER_POSSIBLE,
    DISCOVER_TIER_EXTREME,
)
DISCOVER_DEFAULT_TIERS: tuple[str, ...] = (
    DISCOVER_TIER_IDEAL,
    DISCOVER_TIER_POSSIBLE,
)

DISCOVER_TIER_LABELS: dict[str, str] = {
    DISCOVER_TIER_IDEAL: "Ideal",
    DISCOVER_TIER_POSSIBLE: "Possible",
    DISCOVER_TIER_EXTREME: "Extreme End",
    DISCOVER_TIER_EXCLUDED_SATURATED: "Saturated",
    DISCOVER_TIER_EXCLUDED_FAINT: "Below Limit",
    DISCOVER_TIER_UNCLASSIFIED: "raw light curve",
}

IDEAL_MIN_SKY_SIGMA = 18.0
POSSIBLE_MIN_SKY_SIGMA = 7.0
EXTREME_MIN_SKY_SIGMA = 3.5

IDEAL_MAX_SATURATION_FRACTION = 0.80
POSSIBLE_MAX_SATURATION_FRACTION = 0.92
EXTREME_MAX_SATURATION_FRACTION = 0.995

IDEAL_MIN_SNR = 10.0
POSSIBLE_MIN_SNR = 3.5
EXTREME_MIN_SNR = 2.0

DISCOVER_MAX_COMP_WEIGHT = 0.25
DISCOVER_KNOWN_EXCLUSION_ARCSEC = 3.0
DISCOVER_SELF_NEIGHBOR_EXCLUSION_ARCSEC = 25.0
DISCOVER_MAX_EXTREME_GAIA_MAGNITUDE = 18.0
DISCOVER_BLEND_CONTAM_THRESHOLD = 0.15
DISCOVER_TARGET_BLEND_LEAK_THRESHOLD = 0.25
DISCOVER_PAS_EXCESS_MAG_THRESHOLD = 1.0
DISCOVER_COSMETIC_CONC_CORR_THRESHOLD = -0.45
DISCOVER_WIDE_PSF_AEFF_THRESHOLD = 8.0
DISCOVER_FOCUSED_PSF_AEFF_THRESHOLD = 12.0


@dataclass(frozen=True, slots=True)
class DiscoverStarAduStats:
    source_id: str
    median_peak_adu: float | None
    median_sky_adu: float | None
    median_peak_above_sky: float | None
    median_snr: float | None
    median_shift_px: float | None
    saturation_fraction: float
    saturated_frame_fraction: float
    tier: str
    sub_regime: str
    estimated_magnitude: float | None = None


@dataclass(frozen=True, slots=True)
class DiscoverFieldCalibration:
    sky_median_adu: float | None
    sky_std_adu: float | None
    saturation_threshold_adu: float | None
    ideal_min_pas_adu: float | None
    possible_min_pas_adu: float | None
    extreme_min_pas_adu: float | None
    ideal_max_peak_adu: float | None
    adu_mag_slope: float | None
    adu_mag_intercept: float | None
    best_magnitude_range: tuple[float, float] | None
    possible_magnitude_range: tuple[float, float] | None
    extreme_magnitude_range: tuple[float, float] | None
    tier_counts: dict[str, int]
    star_stats: dict[str, DiscoverStarAduStats]
    pixel_scale_arcsec: float | None = None
    fwhm_pixels: float | None = None

    def estimated_extreme_magnitude_limit(self) -> float | None:
        if self.extreme_magnitude_range is not None:
            return float(self.extreme_magnitude_range[1])
        if (
            self.adu_mag_slope is not None
            and self.adu_mag_intercept is not None
            and self.extreme_min_pas_adu is not None
            and self.extreme_min_pas_adu > 0
        ):
            val = float(self.adu_mag_intercept + self.adu_mag_slope * math.log10(self.extreme_min_pas_adu))
            if math.isfinite(val):
                return val
        return None


@dataclass(frozen=True, slots=True)
class DiscoverV2CandidateMetrics:
    source_id: str
    filter_name: str
    v2_score: float
    raw_v2_score: float
    composite_z: float | None
    effective_point_noise: float | None
    binned_chi2: float | None
    binned_rms: float | None
    ls_partial_f: float | None
    ls_period_days: float | None
    cubic_partial_f: float | None
    stetson_j_eff: float | None
    von_neumann_eff: float | None
    conc_corr: float | None
    is_blended: bool
    is_cosmetic_defect: bool
    artifact_flags: tuple[str, ...]
    adu_tier: str
    ls_multiharmonic_f: float | None = None
    iar_persistence: float | None = None
    single_dip_snr: float | None = None
    red_noise_beta: float | None = None


# ---------------------------------------------------------------------------
# Spherical geometry helpers (safe across 0/360 RA wraparound)
# ---------------------------------------------------------------------------
def _unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_rad = np.radians(np.asarray(ra_deg, dtype=float))
    dec_rad = np.radians(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec_rad)
    return np.column_stack((cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad)))


def _chord_radius_for_arcsec(arcsec: float) -> float:
    return 2.0 * math.sin(math.radians(max(0.0, float(arcsec)) / 3600.0) * 0.5)


def angular_separation_deg(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    d_ra = ((float(ra1_deg) - float(ra2_deg) + 180.0) % 360.0) - 180.0
    mean_dec = math.radians(0.5 * (float(dec1_deg) + float(dec2_deg)))
    d_dec = float(dec1_deg) - float(dec2_deg)
    return math.hypot(d_ra * math.cos(mean_dec), d_dec)


# ---------------------------------------------------------------------------
# 1. Known-variable positional exclusion & ADU tier classification
# ---------------------------------------------------------------------------
def exclude_known_variable_positions(
    gaia_stars: Sequence[CatalogStar],
    known_stars: Sequence[CatalogStar],
    *,
    exclusion_radius_arcsec: float = DISCOVER_KNOWN_EXCLUSION_ARCSEC,
) -> list[CatalogStar]:
    """Exclude Gaia stars matching known variables/exoplanets by source_id OR sky position."""
    if not gaia_stars:
        return []
    known_ids = {str(entry.source_id) for entry in known_stars if str(entry.source_id)}
    id_filtered = [entry for entry in gaia_stars if str(entry.source_id) not in known_ids]
    if not known_stars or not id_filtered or exclusion_radius_arcsec <= 0:
        return id_filtered

    known_vecs = _unit_vectors(
        np.array([float(s.ra_deg) for s in known_stars]),
        np.array([float(s.dec_deg) for s in known_stars]),
    )
    cand_vecs = _unit_vectors(
        np.array([float(s.ra_deg) for s in id_filtered]),
        np.array([float(s.dec_deg) for s in id_filtered]),
    )
    tree = cKDTree(known_vecs)
    dists, _ = tree.query(cand_vecs, k=1)
    chord_limit = _chord_radius_for_arcsec(exclusion_radius_arcsec)
    return [star for star, dist in zip(id_filtered, np.atleast_1d(dists)) if float(dist) > chord_limit]


def classify_star_adu_tier(
    peak_adu: float | None,
    sky_adu: float | None,
    sky_std: float | None,
    sat_threshold: float | None,
    *,
    snr: float | None = None,
    saturated_frame_fraction: float = 0.0,
) -> tuple[str, str]:
    """Classify a star into Ideal, Possible, Extreme End, or Excluded using adaptive ADU + SNR bounds."""
    if peak_adu is None or not math.isfinite(float(peak_adu)):
        return DISCOVER_TIER_UNCLASSIFIED, "unclassified"
    pk = float(peak_adu)
    bg = float(sky_adu) if (sky_adu is not None and math.isfinite(float(sky_adu))) else 0.0
    pas = pk - bg
    if not math.isfinite(pas):
        return DISCOVER_TIER_UNCLASSIFIED, "unclassified"

    sat_ratio = 0.0
    if sat_threshold is not None and math.isfinite(float(sat_threshold)) and float(sat_threshold) > 0:
        sat_ratio = pk / float(sat_threshold)
        if sat_ratio >= EXTREME_MAX_SATURATION_FRACTION or saturated_frame_fraction > 0.5:
            return DISCOVER_TIER_EXCLUDED_SATURATED, "saturated"
        if sat_ratio > POSSIBLE_MAX_SATURATION_FRACTION:
            return DISCOVER_TIER_EXTREME, "bright_near_sat"
        if sat_ratio > IDEAL_MAX_SATURATION_FRACTION:
            return DISCOVER_TIER_POSSIBLE, "bright_shoulder"

    if sky_std is not None and math.isfinite(float(sky_std)) and float(sky_std) > 0:
        sigma = pas / float(sky_std)
        snr_ok = snr is not None and math.isfinite(float(snr))
        snr_val = float(snr) if snr_ok else None

        if sigma >= IDEAL_MIN_SKY_SIGMA and saturated_frame_fraction == 0.0:
            if snr_val is None or snr_val >= IDEAL_MIN_SNR:
                return DISCOVER_TIER_IDEAL, "ideal"
            if snr_val >= POSSIBLE_MIN_SNR:
                return DISCOVER_TIER_POSSIBLE, "faint_possible"
            if snr_val >= EXTREME_MIN_SNR:
                return DISCOVER_TIER_EXTREME, "faint_extreme"
            return DISCOVER_TIER_EXCLUDED_FAINT, "below_limit"

        if sigma >= POSSIBLE_MIN_SKY_SIGMA:
            if snr_val is None or snr_val >= POSSIBLE_MIN_SNR:
                return DISCOVER_TIER_POSSIBLE, "faint_possible"
            if snr_val >= EXTREME_MIN_SNR:
                return DISCOVER_TIER_EXTREME, "faint_extreme"
            return DISCOVER_TIER_EXCLUDED_FAINT, "below_limit"

        if sigma >= EXTREME_MIN_SKY_SIGMA:
            if snr_val is None or snr_val >= EXTREME_MIN_SNR:
                return DISCOVER_TIER_EXTREME, "faint_extreme"
            return DISCOVER_TIER_EXCLUDED_FAINT, "below_limit"

        return DISCOVER_TIER_EXCLUDED_FAINT, "below_limit"

    # Fallback if sky_std wasn't populated (legacy raw ADU)
    if pas >= 1000.0 and saturated_frame_fraction == 0.0:
        return DISCOVER_TIER_IDEAL, "ideal"
    if pas >= 300.0:
        return DISCOVER_TIER_POSSIBLE, "faint_possible"
    if pas >= 100.0:
        return DISCOVER_TIER_EXTREME, "faint_extreme"
    return DISCOVER_TIER_EXCLUDED_FAINT, "below_limit"


def calibrate_field_adu_tiers(
    measurements_by_star: Mapping[str, Sequence[PhotometryMeasurement]],
    catalog_stars: Sequence[CatalogStar],
    *,
    default_sky_std: float | None = None,
    default_sat_threshold: float | None = None,
    pixel_scale_arcsec: float | None = None,
    fwhm_pixels: float | None = None,
) -> DiscoverFieldCalibration:
    """Compute adaptive sky-noise ADU tiers and empirical G <-> log10(PAS) calibration from measured rows."""
    sky_meds: list[float] = []
    sky_stds: list[float] = []
    sat_thresholds: list[float] = []

    raw_per_star: dict[str, dict[str, Any]] = {}
    for star in catalog_stars:
        sid = str(star.source_id)
        rows = measurements_by_star.get(sid, ())
        if not rows:
            continue
        pks = [float(r.peak_pixel_value) for r in rows if r.peak_pixel_value is not None and math.isfinite(float(r.peak_pixel_value))]
        bgs = [float(r.background_level) for r in rows if r.background_level is not None and math.isfinite(float(r.background_level))]
        stds = [float(r.background_scatter) for r in rows if r.background_scatter is not None and math.isfinite(float(r.background_scatter)) and float(r.background_scatter) > 0]
        sats = [float(r.saturation_threshold) for r in rows if r.saturation_threshold is not None and math.isfinite(float(r.saturation_threshold)) and float(r.saturation_threshold) > 0]
        snrs = [float(r.snr) for r in rows if r.snr is not None and math.isfinite(float(r.snr))]
        shifts = [float(r.centroid_shift_pixels) for r in rows if r.centroid_shift_pixels is not None and math.isfinite(float(r.centroid_shift_pixels))]
        pas_list = [
            float(r.peak_pixel_value) - float(r.background_level)
            for r in rows
            if r.peak_pixel_value is not None
            and r.background_level is not None
            and math.isfinite(float(r.peak_pixel_value))
            and math.isfinite(float(r.background_level))
        ]
        sat_frac = float(sum(1 for r in rows if r.is_saturated) / max(1, len(rows)))

        if bgs:
            sky_meds.append(float(np.median(bgs)))
        if stds:
            sky_stds.append(float(np.median(stds)))
        if sats:
            sat_thresholds.append(float(np.median(sats)))

        med_pk = float(np.median(pks)) if pks else None
        med_bg = float(np.median(bgs)) if bgs else None
        med_pas = float(np.median(pas_list)) if pas_list else (med_pk - med_bg if (med_pk is not None and med_bg is not None) else None)
        med_snr = float(np.median(snrs)) if snrs else None
        med_shift = float(np.median(shifts)) if shifts else None

        raw_per_star[sid] = {
            "star": star,
            "med_pk": med_pk,
            "med_bg": med_bg,
            "med_pas": med_pas,
            "med_snr": med_snr,
            "med_shift": med_shift,
            "sat_frac": sat_frac,
        }

    frame_sky_med = float(np.median(sky_meds)) if sky_meds else None
    frame_sky_std = float(np.median(sky_stds)) if sky_stds else (float(default_sky_std) if default_sky_std and default_sky_std > 0 else None)
    frame_sat = float(np.median(sat_thresholds)) if sat_thresholds else (float(default_sat_threshold) if default_sat_threshold and default_sat_threshold > 0 else None)

    # Fit empirical G = intercept + slope * log10(PAS) across clean unsaturated stars
    fit_x: list[float] = []
    fit_y: list[float] = []
    min_fit_pas = (5.0 * frame_sky_std) if frame_sky_std is not None else 150.0
    max_fit_pk = (0.75 * frame_sat) if frame_sat is not None else float("inf")
    for item in raw_per_star.values():
        star = item["star"]
        pas = item["med_pas"]
        pk = item["med_pk"]
        if (
            star.magnitude is not None
            and math.isfinite(float(star.magnitude))
            and pas is not None
            and pas >= min_fit_pas
            and (pk is None or pk <= max_fit_pk)
            and item["sat_frac"] == 0.0
        ):
            fit_x.append(math.log10(pas))
            fit_y.append(float(star.magnitude))

    slope: float | None = None
    intercept: float | None = None
    if len(fit_x) >= 6:
        arr_x = np.asarray(fit_x, dtype=float)
        arr_y = np.asarray(fit_y, dtype=float)
        # 2-pass robust fit rejecting bright-neighbor blends
        c1, c0 = np.polyfit(arr_x, arr_y, 1)
        resid = arr_y - (c0 + c1 * arr_x)
        rmad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        if rmad > 0:
            keep = np.abs(resid - np.median(resid)) <= max(0.5, 2.5 * rmad)
            if int(np.count_nonzero(keep)) >= 6:
                c1, c0 = np.polyfit(arr_x[keep], arr_y[keep], 1)
        if math.isfinite(float(c1)) and math.isfinite(float(c0)) and -4.5 <= float(c1) <= -1.2:
            slope, intercept = float(c1), float(c0)

    star_stats: dict[str, DiscoverStarAduStats] = {}
    tier_counts: dict[str, int] = {}
    tier_mags: dict[str, list[float]] = {
        DISCOVER_TIER_IDEAL: [],
        DISCOVER_TIER_POSSIBLE: [],
        DISCOVER_TIER_EXTREME: [],
    }
    for sid, item in raw_per_star.items():
        star = item["star"]
        med_pk = item["med_pk"]
        med_bg = item["med_bg"]
        med_pas = item["med_pas"]
        med_snr = item["med_snr"]
        tier, sub_regime = classify_star_adu_tier(
            med_pk,
            med_bg,
            frame_sky_std,
            frame_sat,
            snr=med_snr,
            saturated_frame_fraction=item["sat_frac"],
        )
        sat_ratio = (med_pk / frame_sat) if (med_pk is not None and frame_sat is not None and frame_sat > 0) else 0.0
        est_mag = float(star.magnitude) if (star.magnitude is not None and math.isfinite(float(star.magnitude))) else None
        if est_mag is None and slope is not None and intercept is not None and med_pas is not None and med_pas > 0:
            est_mag = float(intercept + slope * math.log10(med_pas))
        star_stats[sid] = DiscoverStarAduStats(
            source_id=sid,
            median_peak_adu=med_pk,
            median_sky_adu=med_bg,
            median_peak_above_sky=med_pas,
            median_snr=med_snr,
            median_shift_px=item["med_shift"],
            saturation_fraction=sat_ratio,
            saturated_frame_fraction=item["sat_frac"],
            tier=tier,
            sub_regime=sub_regime,
            estimated_magnitude=est_mag,
        )
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if tier in tier_mags and est_mag is not None and sub_regime not in ("bright_shoulder", "bright_near_sat"):
            # Keep only stars close to the empirical mag-PAS locus for clean magnitude-range reporting
            if slope is not None and intercept is not None and med_pas is not None and med_pas > 0:
                g_pred = intercept + slope * math.log10(med_pas)
                if est_mag - g_pred <= DISCOVER_PAS_EXCESS_MAG_THRESHOLD:
                    tier_mags[tier].append(est_mag)
            else:
                tier_mags[tier].append(est_mag)

    def _mag_range(tier_key: str, min_pas: float | None, max_pas: float | None) -> tuple[float, float] | None:
        vals = tier_mags.get(tier_key, [])
        if len(vals) >= 4:
            lo, hi = np.percentile(vals, [5, 95])
            return (round(float(lo), 2), round(float(hi), 2))
        if slope is not None and intercept is not None and min_pas is not None and max_pas is not None and min_pas > 0 and max_pas > min_pas:
            m_bright = float(intercept + slope * math.log10(max_pas))
            m_faint = float(intercept + slope * math.log10(min_pas))
            return (round(min(m_bright, m_faint), 2), round(max(m_bright, m_faint), 2))
        if vals:
            return (round(float(min(vals)), 2), round(float(max(vals)), 2))
        return None

    ideal_min_pas = (IDEAL_MIN_SKY_SIGMA * frame_sky_std) if frame_sky_std is not None else 1000.0
    possible_min_pas = (POSSIBLE_MIN_SKY_SIGMA * frame_sky_std) if frame_sky_std is not None else 300.0
    extreme_min_pas = (EXTREME_MIN_SKY_SIGMA * frame_sky_std) if frame_sky_std is not None else 100.0
    ideal_max_pk = (IDEAL_MAX_SATURATION_FRACTION * frame_sat) if frame_sat is not None else None
    ideal_max_pas = (ideal_max_pk - (frame_sky_med or 0.0)) if ideal_max_pk is not None else None

    return DiscoverFieldCalibration(
        sky_median_adu=frame_sky_med,
        sky_std_adu=frame_sky_std,
        saturation_threshold_adu=frame_sat,
        ideal_min_pas_adu=ideal_min_pas,
        possible_min_pas_adu=possible_min_pas,
        extreme_min_pas_adu=extreme_min_pas,
        ideal_max_peak_adu=ideal_max_pk,
        adu_mag_slope=slope,
        adu_mag_intercept=intercept,
        best_magnitude_range=_mag_range(DISCOVER_TIER_IDEAL, ideal_min_pas, ideal_max_pas),
        possible_magnitude_range=_mag_range(DISCOVER_TIER_POSSIBLE, possible_min_pas, ideal_min_pas),
        extreme_magnitude_range=_mag_range(DISCOVER_TIER_EXTREME, extreme_min_pas, possible_min_pas),
        tier_counts=tier_counts,
        star_stats=star_stats,
        pixel_scale_arcsec=pixel_scale_arcsec,
        fwhm_pixels=fwhm_pixels,
    )


def preview_frame_adu_calibration(
    image_path: Path,
    wcs_path: Path,
    gaia_stars: Sequence[CatalogStar],
    *,
    edge_margin_percent: float = 5.0,
    max_sample_stars: int = 700,
) -> DiscoverFieldCalibration | None:
    """Fast single-frame ADU-to-magnitude calibration for the Run Discover dialog preview."""
    if not image_path.exists() or not wcs_path.exists() or not gaia_stars:
        return None
    header = read_header(wcs_path)
    source_header = read_header(image_path)
    data = read_differential_photometry_image_data(image_path, dtype=np.float32)
    if data.ndim != 2:
        return None
    h, w = data.shape
    wcs = WCS(header)
    if not getattr(wcs, "has_celestial", False):
        return None
    sat_threshold = _resolve_saturation_threshold(source_header, data, image_path)
    _, sky_med, sky_std = sigma_clipped_stats(data[::6, ::6], sigma=3.0)
    sky_med_f = float(sky_med)
    sky_std_f = max(float(sky_std), 1e-3)

    # Pixel scale from WCS CD matrix
    try:
        cd = wcs.pixel_scale_matrix
        pix_scale = float(math.hypot(cd[0, 0], cd[1, 0]) * 3600.0)
    except Exception:
        pix_scale = None

    sample_fwhm_stars = [
        s for s in gaia_stars if s.magnitude is not None and 10.0 <= float(s.magnitude) <= 13.5
    ][:120]
    fwhm_px = _estimate_frame_fwhm(data.astype(float), wcs, sample_fwhm_stars) if sample_fwhm_stars else None
    r_ap = max(3, min(14, int(round(1.6 * fwhm_px)))) if (fwhm_px is not None and math.isfinite(fwhm_px)) else 5
    r_in = max(r_ap + 3, min(24, int(round(3.0 * fwhm_px)))) if (fwhm_px is not None and math.isfinite(fwhm_px)) else 9
    r_out = max(r_in + 3, min(36, int(round(4.5 * fwhm_px)))) if (fwhm_px is not None and math.isfinite(fwhm_px)) else 13

    edge_x = max(float(r_out) + 2.0, w * max(0.0, float(edge_margin_percent)) / 100.0)
    edge_y = max(float(r_out) + 2.0, h * max(0.0, float(edge_margin_percent)) / 100.0)

    mag_stars = [s for s in gaia_stars if s.magnitude is not None and math.isfinite(float(s.magnitude))]
    if not mag_stars:
        return None
    ras = np.array([float(s.ra_deg) for s in mag_stars])
    decs = np.array([float(s.dec_deg) for s in mag_stars])
    xs, ys = wcs.world_to_pixel_values(ras, decs)
    on_det = (xs >= edge_x) & (xs <= w - edge_x) & (ys >= edge_y) & (ys <= h - edge_y)
    on_indices = np.where(on_det)[0]
    if on_indices.size == 0:
        return None
    if on_indices.size > max_sample_stars:
        # Stratified sample across magnitude so bright, mid, and faint regimes are evenly represented
        mags_on = np.array([float(mag_stars[i].magnitude) for i in on_indices])
        order = np.argsort(mags_on)
        pick = np.linspace(0, on_indices.size - 1, max_sample_stars, dtype=int)
        on_indices = on_indices[order[pick]]

    yy, xx = np.mgrid[-r_out : r_out + 1, -r_out : r_out + 1]
    rr2 = xx * xx + yy * yy
    ap_mask = rr2 <= r_ap * r_ap
    an_mask = (rr2 >= r_in * r_in) & (rr2 <= r_out * r_out)
    ap_area = float(np.count_nonzero(ap_mask))
    egain_raw = source_header.get("EGAIN") or source_header.get("GAIN")
    try:
        egain = float(egain_raw) if egain_raw is not None and float(egain_raw) > 0 else 1.0
    except (TypeError, ValueError):
        egain = 1.0

    mock_measurements: dict[str, list[PhotometryMeasurement]] = {}
    sampled_stars: list[CatalogStar] = []
    for idx in on_indices:
        star = mag_stars[int(idx)]
        xi = int(round(float(xs[idx])))
        yi = int(round(float(ys[idx])))
        cut = data[yi - r_out : yi + r_out + 1, xi - r_out : xi + r_out + 1]
        ap_pix = cut[ap_mask]
        an_pix = cut[an_mask]
        fin_ap = ap_pix[np.isfinite(ap_pix)]
        fin_an = an_pix[np.isfinite(an_pix)]
        if fin_ap.size == 0 or fin_an.size < 10:
            continue
        med_an = float(np.median(fin_an))
        mad_an = float(np.median(np.abs(fin_an - med_an))) * 1.4826
        if mad_an > 0:
            clipped = fin_an[np.abs(fin_an - med_an) <= 3.0 * mad_an]
            if clipped.size >= 5:
                med_an = float(np.median(clipped))
                std_an = float(np.std(clipped, ddof=1)) if clipped.size > 1 else mad_an
            else:
                std_an = mad_an
        else:
            std_an = sky_std_f
        pk = float(np.max(fin_ap))
        net_flux = float(np.sum(fin_ap) - med_an * ap_area)
        var = max(net_flux, 0.0) / egain + ap_area * (std_an ** 2) * (1.0 + (math.pi / 2.0) * ap_area / max(fin_an.size, 1))
        snr_val = net_flux / math.sqrt(max(var, 1e-12))
        sat_cnt = int(np.count_nonzero(fin_ap >= sat_threshold)) if sat_threshold else 0
        sampled_stars.append(star)
        mock_measurements[str(star.source_id)] = [
            PhotometryMeasurement(
                source_id=str(star.source_id),
                source_name=star.name,
                catalog=star.catalog,
                object_name="",
                file_path=image_path,
                observation_time=None,
                filter_name=None,
                ra_deg=float(star.ra_deg),
                dec_deg=float(star.dec_deg),
                x=float(xs[idx]),
                y=float(ys[idx]),
                flux=net_flux,
                flux_error=math.sqrt(max(var, 1e-12)),
                instrumental_magnitude=None,
                differential_magnitude=None,
                is_variable=False,
                is_reference=False,
                snr=snr_val,
                peak_pixel_value=pk,
                saturation_threshold=sat_threshold,
                saturated_pixel_count=sat_cnt,
                is_saturated=sat_cnt > 0,
                background_level=med_an,
                background_scatter=std_an,
            )
        ]

    if not sampled_stars:
        return None
    return calibrate_field_adu_tiers(
        mock_measurements,
        sampled_stars,
        default_sky_std=sky_std_f,
        default_sat_threshold=sat_threshold,
        pixel_scale_arcsec=pix_scale,
        fwhm_pixels=fwhm_px,
    )


def format_adu_calibration_summary(calibration: DiscoverFieldCalibration) -> str:
    """Build a concise user-facing summary of the field's ADU calibration and best magnitude range."""
    parts: list[str] = []
    if calibration.best_magnitude_range is not None:
        m0, m1 = calibration.best_magnitude_range
        parts.append(f"Best mag range (Ideal ADU): G {m0:.1f}–{m1:.1f}")
    if calibration.sky_std_adu is not None:
        parts.append(f"sky σ = {calibration.sky_std_adu:.1f} ADU")
    if calibration.ideal_min_pas_adu is not None and calibration.ideal_max_peak_adu is not None:
        parts.append(f"Ideal PAS ≥ {calibration.ideal_min_pas_adu:.0f} ADU (Peak ≤ {calibration.ideal_max_peak_adu:.0f})")
    if calibration.fwhm_pixels is not None:
        parts.append(f"FWHM {calibration.fwhm_pixels:.2f} px")
    return " · ".join(parts) if parts else "ADU calibration will be measured automatically from the solved frames."


# ---------------------------------------------------------------------------
# 2. Blind Crowding / Blend Vetting & Hot-Pixel Masking
# ---------------------------------------------------------------------------
def detect_blended_stars(
    catalog_stars: Sequence[CatalogStar],
    all_field_gaia_stars: Sequence[CatalogStar],
    calibration: DiscoverFieldCalibration,
    *,
    aperture_radius_px: float,
    pixel_scale_arcsec: float | None = None,
    fwhm_pixels: float | None = None,
    for_comparison_pool: bool = False,
) -> dict[str, list[str]]:
    """Flag stars likely affected by neighbor blending, peak stealing, centroid pull, or partial saturation.

    When ``for_comparison_pool=True``, uses a strict 1.5*r_ap unattenuated overlap check (contam >= 0.15)
    so comparison ensembles stay strictly isolated. When ``for_comparison_pool=False`` (default, for target
    candidate vetting), uses physical PSF-wing aperture flux leakage (extending to 3*r_ap to catch bright
    neighbor halos while avoiding false demotions of clean variables in dense Milky Way clusters).
    """
    reasons_by_id: dict[str, list[str]] = {}
    if not catalog_stars:
        return reasons_by_id

    r_ap = max(1.0, float(aperture_radius_px))
    pix_scale = pixel_scale_arcsec if (pixel_scale_arcsec is not None and pixel_scale_arcsec > 0) else (calibration.pixel_scale_arcsec or 3.0)
    fwhm_val = fwhm_pixels if (fwhm_pixels is not None and fwhm_pixels > 0) else (calibration.fwhm_pixels or 2.0)
    sigma_psf = max(float(fwhm_val) / 2.355, 0.70)

    strict_radius_px = max(1.5 * r_ap, 4.5)
    query_radius_px = strict_radius_px if for_comparison_pool else max(3.0 * r_ap, 5.0)
    chord_rad = _chord_radius_for_arcsec(query_radius_px * pix_scale)

    # Build neighbor index from ALL field Gaia stars with finite magnitudes
    ref_stars = [s for s in all_field_gaia_stars if s.magnitude is not None and math.isfinite(float(s.magnitude))]
    tree = None
    ref_ids: list[str] = []
    ref_mags = np.array([], dtype=float)
    ref_vecs = np.empty((0, 3), dtype=float)
    if ref_stars:
        ref_vecs = _unit_vectors(
            np.array([float(s.ra_deg) for s in ref_stars]),
            np.array([float(s.dec_deg) for s in ref_stars]),
        )
        tree = cKDTree(ref_vecs)
        ref_ids = [str(s.source_id) for s in ref_stars]
        ref_mags = np.array([float(s.magnitude) for s in ref_stars], dtype=float)

    cand_vecs = _unit_vectors(
        np.array([float(s.ra_deg) for s in catalog_stars]),
        np.array([float(s.dec_deg) for s in catalog_stars]),
    )
    nbr_lists = tree.query_ball_point(cand_vecs, r=chord_rad) if tree is not None else [[] for _ in catalog_stars]
    shift_limit = max(2.5, 0.35 * r_ap) if for_comparison_pool else max(1.1, 0.35 * r_ap)

    # Subtract rigid field-wide WCS centroid offset (when >= 10 high-SNR stars exist) so a
    # uniform 1.0–1.5 px global astrometric shift never flags clean isolated stars as blended.
    hi_snr_shifts = [
        float(st.median_shift_px)
        for st in calibration.star_stats.values()
        if st.median_shift_px is not None
        and math.isfinite(float(st.median_shift_px))
        and st.median_snr is not None
        and math.isfinite(float(st.median_snr))
        and float(st.median_snr) >= 10.0
    ]
    field_med_shift = float(np.median(hi_snr_shifts)) if len(hi_snr_shifts) >= 10 else 0.0

    for star, star_vec, nbr_indices in zip(catalog_stars, cand_vecs, nbr_lists):
        sid = str(star.source_id)
        stats = calibration.star_stats.get(sid)
        reasons: list[str] = []

        gi = float(star.magnitude) if (star.magnitude is not None and math.isfinite(float(star.magnitude))) else None
        if gi is not None and nbr_indices:
            contam = 0.0
            for j in nbr_indices:
                if ref_ids[j] == sid:
                    continue
                fr = 10.0 ** (-0.4 * (ref_mags[j] - gi))
                if for_comparison_pool:
                    contam += fr
                else:
                    chord_d = float(np.linalg.norm(ref_vecs[j] - star_vec))
                    sep_px = (2.0 * math.degrees(math.asin(min(1.0, chord_d * 0.5))) * 3600.0) / pix_scale
                    if sep_px <= r_ap:
                        leak = 1.0
                    else:
                        z = (sep_px - r_ap) / sigma_psf
                        leak_core = 0.5 * math.erfc(z / math.sqrt(2.0))
                        leak_halo = 0.015 / (1.0 + ((sep_px - r_ap) / 2.0) ** 2)
                        leak = min(1.0, leak_core + leak_halo)
                    contam += fr * leak
            thr = DISCOVER_BLEND_CONTAM_THRESHOLD if for_comparison_pool else DISCOVER_TARGET_BLEND_LEAK_THRESHOLD
            if contam >= thr:
                reasons.append(f"Blended neighbor ({contam * 100.0:.0f}% flux overlap)")

        if (
            gi is not None
            and stats is not None
            and stats.median_peak_above_sky is not None
            and stats.median_peak_above_sky > 0
            and calibration.adu_mag_slope is not None
            and calibration.adu_mag_intercept is not None
        ):
            g_pred = calibration.adu_mag_intercept + calibration.adu_mag_slope * math.log10(stats.median_peak_above_sky)
            if (gi - g_pred) > DISCOVER_PAS_EXCESS_MAG_THRESHOLD:
                reasons.append(f"Peak excess ({gi - g_pred:+.1f} mag brighter than catalog)")

        if stats is not None:
            snr_ok = stats.median_snr is None or stats.median_snr >= 8.0
            if snr_ok and stats.median_shift_px is not None and math.isfinite(float(stats.median_shift_px)):
                excess_shift = float(stats.median_shift_px) - field_med_shift
                if excess_shift > shift_limit:
                    reasons.append(f"Centroid pull ({excess_shift:.1f} px excess)")
            if stats.saturated_frame_fraction > 0.15:
                reasons.append(f"Partial saturation ({stats.saturated_frame_fraction * 100.0:.0f}% frames)")

        if reasons:
            reasons_by_id[sid] = reasons

    return reasons_by_id


def mask_hot_pixel_measurements(
    measurements_by_star: Mapping[str, Sequence[PhotometryMeasurement]],
    calibration: DiscoverFieldCalibration,
    blended_ids: set[str],
) -> tuple[dict[str, list[PhotometryMeasurement]], float | None, int]:
    """Mask single-pixel hot-pixel spikes inside wide/defocused apertures via effective PSF area A_eff."""
    a_eff_samples: list[float] = []
    star_med_pas: dict[str, float] = {}
    for sid, rows in measurements_by_star.items():
        pas_vals = [
            float(r.peak_pixel_value) - float(r.background_level)
            for r in rows
            if r.peak_pixel_value is not None
            and r.background_level is not None
            and math.isfinite(float(r.peak_pixel_value))
            and math.isfinite(float(r.background_level))
            and (float(r.peak_pixel_value) - float(r.background_level)) > 0
        ]
        if pas_vals:
            star_med_pas[sid] = float(np.median(pas_vals))
        stats = calibration.star_stats.get(sid)
        if sid not in blended_ids and (stats is None or stats.tier == DISCOVER_TIER_IDEAL):
            for r in rows:
                if (
                    r.flux is not None
                    and r.flux > 0
                    and r.peak_pixel_value is not None
                    and r.background_level is not None
                ):
                    pas = float(r.peak_pixel_value) - float(r.background_level)
                    if pas > 0:
                        a_eff = float(r.flux) / pas
                        if math.isfinite(a_eff) and a_eff > 0:
                            a_eff_samples.append(a_eff)

    a_eff_field = float(np.median(a_eff_samples)) if len(a_eff_samples) >= 5 else None
    masked_count = 0
    if a_eff_field is None or a_eff_field < DISCOVER_WIDE_PSF_AEFF_THRESHOLD:
        return {sid: list(rows) for sid, rows in measurements_by_star.items()}, a_eff_field, 0

    sky_std = calibration.sky_std_adu or 1.0
    cleaned: dict[str, list[PhotometryMeasurement]] = {}
    for sid, rows in measurements_by_star.items():
        med_pas = max(star_med_pas.get(sid, 0.0), sky_std)
        out_rows: list[PhotometryMeasurement] = []
        for r in rows:
            is_hot = False
            if (
                r.flux is not None
                and r.flux > 0
                and r.peak_pixel_value is not None
                and r.background_level is not None
            ):
                pas = float(r.peak_pixel_value) - float(r.background_level)
                if pas > 2.2 * med_pas:
                    a_eff = float(r.flux) / pas
                    if math.isfinite(a_eff) and a_eff < 0.30 * a_eff_field:
                        is_hot = True
            if is_hot:
                masked_count += 1
                flags = list(r.flags)
                if "Hot-pixel spike detected in aperture." not in flags:
                    flags.append("Hot-pixel spike detected in aperture.")
                reasons = list(r.exclusion_reasons)
                if "Hot-pixel spike detected in aperture." not in reasons:
                    reasons.append("Hot-pixel spike detected in aperture.")
                out_rows.append(
                    replace(
                        r,
                        excluded_from_analysis=True,
                        flags=flags,
                        exclusion_reasons=reasons,
                    )
                )
            else:
                out_rows.append(r)
        cleaned[sid] = out_rows
    return cleaned, a_eff_field, masked_count


# ---------------------------------------------------------------------------
# 3. Blind Quiet Comparison Pool Screening & WCS Meridian-Flip Detection
# ---------------------------------------------------------------------------
def extract_frame_position_angles(solved_fields_by_path: Mapping[str, Any]) -> dict[str, float]:
    """Read WCS position angle (deg) from each solved frame for meridian-flip detection."""
    pa_by_path: dict[str, float] = {}
    for path_key, solved_field in solved_fields_by_path.items():
        wcs_path = getattr(solved_field, "wcs_path", None)
        if wcs_path is None:
            continue
        try:
            wcs_file = Path(wcs_path)
            if not wcs_file.exists():
                continue
            hdr = read_header(wcs_file)
            cd = WCS(hdr).pixel_scale_matrix
            pa_by_path[path_key] = math.degrees(math.atan2(float(cd[0, 1]), float(cd[0, 0])))
        except Exception:
            continue
    return pa_by_path


def detect_meridian_flip_sides(frame_keys_chrono: Sequence[str], pa_by_path: Mapping[str, float]) -> dict[str, int]:
    """Map each frame path to meridian-flip side (0 or 1); all 0 if no >=90 deg PA flip exists."""
    valid_pas = [(k, pa_by_path[k]) for k in frame_keys_chrono if k in pa_by_path and math.isfinite(pa_by_path[k])]
    if len(valid_pas) < 16:
        return {k: 0 for k in frame_keys_chrono}
    ref_pa = valid_pas[0][1]
    sides: dict[str, int] = {}
    n0 = 0
    n1 = 0
    for k, pa in valid_pas:
        diff = abs(((pa - ref_pa + 180.0) % 360.0) - 180.0)
        s = 1 if diff > 90.0 else 0
        sides[k] = s
        if s == 0:
            n0 += 1
        else:
            n1 += 1
    if n0 < 8 or n1 < 8:
        return {k: 0 for k in frame_keys_chrono}
    return {k: sides.get(k, 0) for k in frame_keys_chrono}


def screen_quiet_reference_ids(
    reference_measurements_by_star: Mapping[str, Sequence[PhotometryMeasurement]],
    reference_magnitudes: Mapping[str, float],
    blended_ids: set[str],
    *,
    min_frame_coverage: float = 0.70,
    min_median_snr: float = 6.0,
    quiet_percentile: float = 70.0,
) -> set[str]:
    """Blindly select non-blended, unsaturated, photometrically quiet stars for the comparison pool."""
    if not reference_measurements_by_star:
        return set()
    all_frames = {
        str(r.file_path)
        for rows in reference_measurements_by_star.values()
        for r in rows
    }
    total_frames = max(1, len(all_frames))

    # Eligibility check
    eligible_flux_by_frame: dict[str, dict[str, float]] = {}
    eligible_ids: list[str] = []
    for sid, rows in reference_measurements_by_star.items():
        if sid in blended_ids:
            continue
        good = [
            r
            for r in rows
            if r.flux is not None
            and r.flux > 0
            and not r.is_saturated
            and not r.is_near_saturated
            and not r.excluded_from_analysis
        ]
        if len(good) / total_frames < min_frame_coverage:
            continue
        snrs = [float(r.snr) for r in good if r.snr is not None and math.isfinite(float(r.snr))]
        if snrs and float(np.median(snrs)) < min_median_snr:
            continue
        med_f = float(np.median([float(r.flux) for r in good]))
        if med_f <= 0:
            continue
        eligible_ids.append(sid)
        for r in good:
            eligible_flux_by_frame.setdefault(str(r.file_path), {})[sid] = float(r.flux) / med_f

    if len(eligible_ids) < 4 or total_frames < 6:
        # Very small/mocked pool: keep all non-blended stars if any, else all available
        if eligible_ids:
            return set(eligible_ids)
        non_blended = {sid for sid in reference_measurements_by_star if sid not in blended_ids}
        return non_blended or set(reference_measurements_by_star)

    # Frame-median transparency curve across all eligible refs
    frame_med: dict[str, float] = {
        fk: float(np.median(list(vals.values())))
        for fk, vals in eligible_flux_by_frame.items()
        if len(vals) >= 3
    }
    if len(frame_med) < 5:
        return set(eligible_ids)

    # Rough normalized magnitude MAD per eligible star
    star_mad: dict[str, float] = {}
    for sid in eligible_ids:
        dm_vals = []
        for fk, fmed in frame_med.items():
            val = eligible_flux_by_frame.get(fk, {}).get(sid)
            if val is not None and val > 0 and fmed > 0:
                dm_vals.append(-2.5 * math.log10(val / fmed))
        if len(dm_vals) >= 5:
            arr = np.asarray(dm_vals, dtype=float)
            star_mad[sid] = float(np.median(np.abs(arr - np.median(arr))) * 1.4826)

    if len(star_mad) <= 6:
        # Small pool (4-6 refs): still reject clear variable outliers while keeping >= 3 quiet refs
        if len(star_mad) >= 4:
            med_mad = float(np.median(list(star_mad.values())))
            outlier_thr = max(0.04, 4.0 * med_mad)
            filtered = {sid for sid, mval in star_mad.items() if mval <= outlier_thr}
            if len(filtered) >= 3:
                return filtered
        return set(eligible_ids)

    # Keep quietest 70% within 0.75-mag bins (preserves bright, mid, and faint quiet comps)
    quiet: set[str] = set()
    mags = [reference_magnitudes.get(sid) for sid in eligible_ids]
    finite_mags = [float(m) for m in mags if m is not None and math.isfinite(float(m))]
    if len(finite_mags) >= 6:
        m_min = math.floor(min(finite_mags))
        m_max = math.ceil(max(finite_mags)) + 0.75
        m0 = float(m_min)
        while m0 < m_max:
            bin_ids = [
                sid
                for sid in eligible_ids
                if sid in star_mad
                and sid in reference_magnitudes
                and m0 <= float(reference_magnitudes[sid]) < m0 + 0.75
            ]
            if len(bin_ids) >= 5:
                thr = float(np.percentile([star_mad[sid] for sid in bin_ids], quiet_percentile))
                for sid in bin_ids:
                    if star_mad[sid] <= thr:
                        quiet.add(sid)
            else:
                quiet.update(bin_ids)
            m0 += 0.75
    if len(quiet) < min(4, len(eligible_ids)):
        thr_all = float(np.percentile(list(star_mad.values()), quiet_percentile))
        quiet = {sid for sid, mval in star_mad.items() if mval <= thr_all}
    return quiet if quiet else set(eligible_ids)


# ---------------------------------------------------------------------------
# 4. Discover V2 Multi-Scale Coherent Variability Scoring
# ---------------------------------------------------------------------------
def _flip_immune_partial_f(
    t_days: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    side: np.ndarray,
    omega_grid: np.ndarray,
) -> tuple[float, float, float]:
    """Weighted partial-F Lomb-Scargle and smooth cubic trend F, invariant to meridian-flip steps."""
    n = y.size
    if n < 10:
        return float("nan"), float("nan"), float("nan")
    w = 1.0 / np.maximum(e * e, 1e-10)
    sw = np.sqrt(w)
    has_flip = len(np.unique(side)) > 1
    if has_flip:
        X0 = np.column_stack(((side == 0).astype(float), (side == 1).astype(float)))
        p0 = 2
    else:
        X0 = np.ones((n, 1), dtype=float)
        p0 = 1
    X0w = X0 * sw[:, None]
    yw = y * sw
    coef0, _, _, _ = np.linalg.lstsq(X0w, yw, rcond=None)
    res0 = yw - X0w @ coef0
    rss0 = float(np.dot(res0, res0))
    if rss0 <= 1e-18:
        return 0.0, float("nan"), 0.0

    # Smooth cubic trend partial-F
    span = float(np.ptp(t_days))
    t_norm = (t_days - float(np.mean(t_days))) / max(span * 0.5, 1e-6)
    X_cub = np.column_stack((X0, t_norm, t_norm ** 2, t_norm ** 3)) * sw[:, None]
    coef_c, _, _, _ = np.linalg.lstsq(X_cub, yw, rcond=None)
    rss_c = float(np.sum((yw - X_cub @ coef_c) ** 2))
    df2_c = max(1, n - (p0 + 3))
    f_cubic = max(0.0, (rss0 - rss_c) / 3.0) / max(rss_c / df2_c, 1e-18)

    # Vectorized weighted partial-F Lomb-Scargle
    Q0, _ = np.linalg.qr(X0w)
    phases = omega_grid[:, None] * (t_days - t_days[0])[None, :]
    C = np.cos(phases) * sw[None, :]
    S = np.sin(phases) * sw[None, :]
    C -= (C @ Q0) @ Q0.T
    S -= (S @ Q0) @ Q0.T

    cc = np.sum(C * C, axis=1)
    ss = np.sum(S * S, axis=1)
    cs = np.sum(C * S, axis=1)
    cy = C @ res0
    sy = S @ res0
    det = cc * ss - cs * cs
    good = det > 1e-14
    rss_drop = np.zeros_like(det)
    rss_drop[good] = (
        ss[good] * cy[good] ** 2
        + cc[good] * sy[good] ** 2
        - 2.0 * cs[good] * cy[good] * sy[good]
    ) / det[good]
    rss_drop = np.clip(rss_drop, 0.0, rss0 * 0.999999)
    df2_ls = max(1, n - (p0 + 2))
    f_vals = (rss_drop / 2.0) / np.maximum((rss0 - rss_drop) / df2_ls, 1e-18)
    best_k = int(np.argmax(f_vals))
    return float(f_vals[best_k]), float(2.0 * math.pi / omega_grid[best_k]), float(f_cubic)


def _binned_chi2_and_rms(
    t_minutes: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    side: np.ndarray,
    bin_minutes: float,
    *,
    within_side: bool,
) -> tuple[float, float]:
    """Inverse-variance time-binned reduced chi2 and RMS."""
    groups = np.unique(side) if within_side else np.array([0])
    chi2_num = 0.0
    dof_tot = 0
    all_bv: list[float] = []
    for g in groups:
        m = (side == g) if within_side else np.ones(y.size, dtype=bool)
        if int(np.count_nonzero(m)) < 6:
            continue
        ts = t_minutes[m] - t_minutes[m][0]
        ys = y[m]
        es = e[m]
        bids = np.floor(ts / max(bin_minutes, 0.5)).astype(int)
        bv: list[float] = []
        be: list[float] = []
        for b in np.unique(bids):
            mb = bids == b
            if int(np.count_nonzero(mb)) < 2:
                continue
            w = 1.0 / np.maximum(es[mb] ** 2, 1e-10)
            ws = float(np.sum(w))
            if ws <= 0:
                continue
            bv.append(float(np.sum(ys[mb] * w) / ws))
            be.append(math.sqrt(1.0 / ws))
        if len(bv) < 3:
            continue
        bva = np.asarray(bv, dtype=float)
        bea = np.asarray(be, dtype=float)
        w = 1.0 / np.maximum(bea ** 2, 1e-10)
        wm = float(np.sum(bva * w) / np.sum(w))
        chi2_num += float(np.sum(((bva - wm) / bea) ** 2))
        dof_tot += len(bva) - 1
        all_bv.extend((bva - wm).tolist())
    if dof_tot < 2 or len(all_bv) < 3:
        return float("nan"), float("nan")
    return float(chi2_num / dof_tot), float(np.std(np.asarray(all_bv, dtype=float), ddof=1))


def _measurement_timestamp_utc(row: PhotometryMeasurement) -> datetime | None:
    dt = row.midpoint_utc
    if dt is not None:
        return dt
    obs = row.observation_time
    if obs is None:
        return None
    return obs if obs.tzinfo is not None else obs.replace(tzinfo=timezone.utc)


def _series_linearized_values_and_errors(
    measurements: Sequence[PhotometryMeasurement],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract time (days), linearized diff mag, error, PSF concentration, centroid shift, and frame path keys."""
    ordered = sorted(
        measurements,
        key=lambda r: (
            _measurement_timestamp_utc(r) is None,
            _measurement_timestamp_utc(r).timestamp() if _measurement_timestamp_utc(r) is not None else 0.0,
            str(r.file_path),
        ),
    )
    scale = 2.5 / math.log(10.0)
    # Build safe linearized curve for low-SNR Extreme End points while matching exact diff_mag for normal points
    ratios: list[float] = []
    for r in ordered:
        if (
            not r.excluded_from_analysis
            and not r.is_saturated
            and r.flux is not None
            and r.flux > 0
            and r.comparison_reference_flux is not None
            and r.comparison_reference_flux > 0
        ):
            ratios.append(float(r.flux) / float(r.comparison_reference_flux))
    med_ratio = float(np.median(ratios)) if ratios else None

    t_list: list[float] = []
    y_list: list[float] = []
    e_list: list[float] = []
    c_list: list[float] = []
    sh_list: list[float] = []
    k_list: list[str] = []

    for idx, r in enumerate(ordered):
        if r.excluded_from_analysis or r.is_saturated:
            continue
        ts_utc = _measurement_timestamp_utc(r)
        t_val = (ts_utc.timestamp() / 86400.0) if ts_utc is not None else (idx / 1440.0)
        y_val: float | None = None
        e_val: float | None = None
        # Unified relative-flux zero-point across ALL SNR values (eliminates SNR=5.0 step discontinuity!)
        if (
            med_ratio is not None
            and med_ratio > 0
            and r.flux is not None
            and math.isfinite(float(r.flux))
            and r.comparison_reference_flux is not None
            and math.isfinite(float(r.comparison_reference_flux))
            and float(r.comparison_reference_flux) > 0
        ):
            rel = (float(r.flux) / float(r.comparison_reference_flux)) / med_ratio
            if rel > 0.25:
                y_val = -2.5 * math.log10(rel)
            else:
                y_val = -2.5 * math.log10(0.25) - scale * (rel - 0.25) / 0.25
            if (
                r.differential_magnitude_error is not None
                and math.isfinite(float(r.differential_magnitude_error))
                and float(r.differential_magnitude_error) > 0
                and rel > 0.25
            ):
                e_val = float(r.differential_magnitude_error)
            elif r.flux_error is not None and math.isfinite(float(r.flux_error)) and float(r.flux_error) > 0:
                ref_f = float(r.comparison_reference_flux)
                f_floor = max(float(r.flux), 0.25 * med_ratio * ref_f, 1e-12)
                ref_e = float(r.comparison_reference_flux_error or 0.0)
                e_val = scale * math.sqrt((float(r.flux_error) / f_floor) ** 2 + (ref_e / ref_f) ** 2)
        elif r.differential_magnitude is not None and math.isfinite(float(r.differential_magnitude)):
            y_val = float(r.differential_magnitude)
            e_val = (
                float(r.differential_magnitude_error)
                if r.differential_magnitude_error is not None
                and math.isfinite(float(r.differential_magnitude_error))
                and float(r.differential_magnitude_error) > 0
                else None
            )
        if y_val is None or not math.isfinite(y_val):
            continue
        conc = float("nan")
        if (
            r.flux is not None
            and r.flux > 0
            and r.peak_pixel_value is not None
            and r.background_level is not None
        ):
            pas = float(r.peak_pixel_value) - float(r.background_level)
            if math.isfinite(pas) and pas > 0:
                conc = pas / float(r.flux)
        sh_val = (
            float(r.centroid_shift_pixels)
            if r.centroid_shift_pixels is not None and math.isfinite(float(r.centroid_shift_pixels))
            else float("nan")
        )
        t_list.append(t_val)
        y_list.append(y_val)
        e_list.append(e_val if e_val is not None else float("nan"))
        c_list.append(conc)
        sh_list.append(sh_val)
        k_list.append(str(r.file_path))

    if not y_list:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty, empty, np.array([], dtype=object)

    y_arr = np.asarray(y_list, dtype=float)
    y_arr = y_arr - float(np.median(y_arr))
    e_arr = np.asarray(e_list, dtype=float)
    fin_e = e_arr[np.isfinite(e_arr) & (e_arr > 0)]
    fallback_e = float(np.median(fin_e)) if fin_e.size else max(float(np.std(y_arr, ddof=1)) if y_arr.size > 1 else 0.05, 0.01)
    e_arr = np.where(np.isfinite(e_arr) & (e_arr > 0), e_arr, fallback_e)
    return (
        np.asarray(t_list, dtype=float),
        y_arr,
        e_arr,
        np.asarray(c_list, dtype=float),
        np.asarray(sh_list, dtype=float),
        np.asarray(k_list, dtype=object),
    )


def _pearson_corr_finite(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(m)) < 8:
        return float("nan")
    aa = a[m] - float(np.mean(a[m]))
    bb = b[m] - float(np.mean(b[m]))
    sa = float(np.dot(aa, aa))
    sb = float(np.dot(bb, bb))
    if sa <= 1e-18 or sb <= 1e-18:
        return float("nan")
    return float(np.dot(aa, bb) / math.sqrt(sa * sb))


# ---------------------------------------------------------------------------
# Discover V3 signal-processing, detrending, vetting, and calibration helpers
# ---------------------------------------------------------------------------
_V3_IAR_PHIS = np.array([0.05, 0.12, 0.22, 0.34, 0.46, 0.58, 0.68, 0.77, 0.84, 0.90, 0.94, 0.97], dtype=float)
_V3_CORE_WEIGHTS: dict[str, float] = {
    "ls1": 0.14,
    "ls_mh": 0.12,
    "cub": 0.09,
    "b1": 0.14,
    "b2": 0.16,
    "b3": 0.09,
    "stet_l": 0.06,
    "iar": 0.12,
    "dip": 0.08,
}


def _multiharmonic_partial_f_1d(
    t_days: np.ndarray,
    y: np.ndarray,
    e_eff: np.ndarray,
    side: np.ndarray,
    omega_fine: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return (ls1_f, ls1_p, ls_mh_f, cub_f): vectorized fine-grid H=1 + H=2,3 multi-harmonic partial-F.

    Multi-harmonic refinement (H=2, 3) checks top-5 peaks + their half-frequencies (essential for EW
    binaries with unequal minima) and is strictly restricted to P <= 0.90 * span so harmonics never
    overfit smooth single-night trends.
    """
    n = y.size
    if n < 15:
        return float("nan"), float("nan"), float("nan"), float("nan")
    w = 1.0 / np.maximum(e_eff * e_eff, 1e-10)
    sw = np.sqrt(w)
    span_d = max(float(np.ptp(t_days)), 1e-6)

    unique_sides = np.unique(side)
    if unique_sides.size >= 2 and min(int(np.count_nonzero(side == s)) for s in unique_sides) >= 5:
        x0 = np.column_stack([(side == s).astype(float) for s in unique_sides])
        df0 = int(unique_sides.size)
    else:
        x0 = np.ones((n, 1), dtype=float)
        df0 = 1

    xw0 = x0 * sw[:, None]
    yw = y * sw
    q0, _ = np.linalg.qr(xw0, mode="reduced")
    y_perp = yw - q0 @ (q0.T @ yw)
    rss0 = float(np.dot(y_perp, y_perp))
    if rss0 <= 1e-12 or n <= df0 + 6:
        return 0.0, float("nan"), 0.0, 0.0

    # Cubic trend partial-F
    t_norm = (t_days - float(np.mean(t_days))) / span_d
    xc = np.column_stack([t_norm, t_norm ** 2, t_norm ** 3]) * sw[:, None]
    xc_p = xc - q0 @ (q0.T @ xc)
    qc, rc = np.linalg.qr(xc_p, mode="reduced")
    rank_c = int(np.count_nonzero(np.abs(np.diag(rc)) > 1e-9))
    if rank_c > 0 and n > df0 + rank_c + 1:
        proj_c = qc[:, :rank_c].T @ y_perp
        rss_c = max(rss0 - float(np.dot(proj_c, proj_c)), 1e-12)
        cub_f = ((rss0 - rss_c) / rank_c) / (rss_c / (n - df0 - rank_c))
    else:
        cub_f = 0.0

    # Stage 1: vectorized H=1 across fine omega grid
    ang = np.outer(t_days, omega_fine)
    cp = np.cos(ang) * sw[:, None]
    sp = np.sin(ang) * sw[:, None]
    cp = cp - q0 @ (q0.T @ cp)
    sp = sp - q0 @ (q0.T @ sp)
    cc = np.sum(cp * cp, axis=0)
    ss = np.sum(sp * sp, axis=0)
    cs = np.sum(cp * sp, axis=0)
    cy = cp.T @ y_perp
    sy = sp.T @ y_perp
    det = cc * ss - cs * cs
    ok = det > 1e-12
    a_h = np.where(ok, (ss * cy - cs * sy) / np.where(ok, det, 1.0), 0.0)
    b_h = np.where(ok, (cc * sy - cs * cy) / np.where(ok, det, 1.0), 0.0)
    red1 = np.clip(np.where(ok, a_h * cy + b_h * sy, 0.0), 0.0, rss0 - 1e-12)

    best_i1 = int(np.argmax(red1))
    rss1 = max(rss0 - float(red1[best_i1]), 1e-12)
    ls1_f = ((rss0 - rss1) / 2.0) / (rss1 / max(1, n - df0 - 2))
    ls1_p = float(2.0 * math.pi / omega_fine[best_i1])

    # Stage 2: multi-harmonic H=2, 3 ONLY for P <= 0.90 * span_d
    order = np.argsort(-red1)
    cand_om: list[float] = []
    om_min_mh = 2.0 * math.pi / (0.90 * span_d)
    min_dom = 2.0 * math.pi / (1.5 * span_d)
    for k in order:
        om = float(omega_fine[k])
        if all(abs(om - c) > min_dom for c in cand_om):
            cand_om.append(om)
            if len(cand_om) >= 5:
                break
    trial_om: list[float] = []
    for om in cand_om:
        if om >= om_min_mh:
            trial_om.append(om)
        if 0.5 * om >= om_min_mh:
            trial_om.append(0.5 * om)

    best_mh_f = ls1_f
    for om in trial_om:
        for h_ord in (2, 3):
            if n <= df0 + 2 * h_ord + 4:
                continue
            cols = []
            for h in range(1, h_ord + 1):
                cols.append(np.cos(h * om * t_days) * sw)
                cols.append(np.sin(h * om * t_days) * sw)
            xh = np.column_stack(cols)
            xh = xh - q0 @ (q0.T @ xh)
            qh, rh = np.linalg.qr(xh, mode="reduced")
            rk = int(np.count_nonzero(np.abs(np.diag(rh)) > 1e-9))
            if rk < 2 * h_ord:
                continue
            proj = qh[:, :rk].T @ y_perp
            rss_h = max(rss0 - float(np.dot(proj, proj)), 1e-12)
            fh = ((rss0 - rss_h) / rk) / (rss_h / (n - df0 - rk))
            if fh > best_mh_f:
                best_mh_f = fh

    return float(ls1_f), float(ls1_p), float(best_mh_f), float(cub_f)


def _stetson_l_and_inv_eta_1d(
    t_days: np.ndarray,
    y: np.ndarray,
    e_eff: np.ndarray,
    side: np.ndarray,
    *,
    within_side: bool = True,
) -> tuple[float, float]:
    """Return gap-aware (stetson_l, inv_eta) across within-side or full sequence."""
    n = y.size
    if n < 12:
        return float("nan"), float("nan")
    cad_d = float(np.median(np.diff(t_days))) if n > 1 else 1e-3
    gap_thr = max(5.0 * cad_d, 0.010)

    groups = np.unique(side) if within_side else np.array([0])
    stet_p: list[np.ndarray] = []
    all_z: list[np.ndarray] = []
    vn_num: list[np.ndarray] = []
    vn_res: list[np.ndarray] = []

    for g in groups:
        mg = (side == g) if within_side else np.ones(n, dtype=bool)
        if int(np.count_nonzero(mg)) < 5:
            continue
        ts, ys, es = t_days[mg], y[mg], e_eff[mg]
        y_med = float(np.median(ys))
        all_z.append((ys - y_med) / np.maximum(es, 1e-4))
        yc_m = ys - float(np.mean(ys))
        vn_num.append(np.diff(ys) ** 2)
        vn_res.append(yc_m)
        dt_ok = np.diff(ts) <= gap_thr
        if np.any(dt_ok):
            res = math.sqrt(ys.size / max(1, ys.size - 1)) * yc_m / es
            pp = res[:-1][dt_ok] * res[1:][dt_ok]
            stet_p.append(np.sign(pp) * np.sqrt(np.abs(pp)))

    stet_l = float("nan")
    if stet_p and all_z:
        z_all = np.concatenate(all_z)
        j_val = float(np.mean(np.concatenate(stet_p)))
        denom_k = math.sqrt(float(np.mean(z_all ** 2)))
        k_val = float(np.mean(np.abs(z_all)) / denom_k) if denom_k > 1e-9 else 0.79788456
        stet_l = j_val * (k_val / 0.79788456)

    inv_eta = float("nan")
    if vn_num and vn_res:
        var_w = float(np.var(np.concatenate(vn_res), ddof=1))
        if var_w > 0:
            eta_w = float(np.mean(np.concatenate(vn_num)) / var_w)
            inv_eta = 1.0 / max(eta_w, 0.02)
    return float(stet_l), float(inv_eta)


def _iar_persistence_1d(
    t_days: np.ndarray,
    y: np.ndarray,
    e_eff: np.ndarray,
    side: np.ndarray,
    *,
    within_side: bool = True,
) -> float:
    """Irregular Autoregressive (IAR) profile log-likelihood ratio (Eyheramendy+ 2018)."""
    n = y.size
    if n < 16:
        return 0.0
    cad_d = max(float(np.median(np.diff(t_days))), 1e-6)
    groups = np.unique(side) if within_side else np.array([0])
    u_prev_list, u_curr_list, d_list = [], [], []
    for g in groups:
        mg = (side == g) if within_side else np.ones(n, dtype=bool)
        if int(np.count_nonzero(mg)) < 8:
            continue
        ts, ys, es = t_days[mg], y[mg], e_eff[mg]
        u = np.clip((ys - float(np.median(ys))) / np.maximum(es, 1e-4), -7.0, 7.0)
        dt = np.diff(ts) / cad_d
        ok = (dt > 0.1) & (dt < 20.0)
        if np.any(ok):
            u_prev_list.append(u[:-1][ok])
            u_curr_list.append(u[1:][ok])
            d_list.append(dt[ok])
    if not u_prev_list:
        return 0.0
    up = np.concatenate(u_prev_list)
    uc = np.concatenate(u_curr_list)
    dd = np.concatenate(d_list)
    m_pairs = up.size
    if m_pairs < 10:
        return 0.0
    v0 = max(float(np.mean(uc * uc)), 1e-9)
    ll0 = -0.5 * m_pairs * (math.log(v0) + 1.0)
    best_ll = ll0
    for phi in _V3_IAR_PHIS:
        pd = phi ** dd
        one_m = np.maximum(1.0 - pd * pd, 1e-6)
        resid = uc - pd * up
        sig2 = max(float(np.mean((resid * resid) / one_m)), 1e-9)
        ll = -0.5 * float(np.sum(np.log(one_m))) - 0.5 * m_pairs * (math.log(sig2) + 1.0)
        if ll > best_ll:
            best_ll = ll
    return float(max(0.0, 2.0 * (best_ll - ll0)))


def _tukey_biweight_highpass_1d(
    t_days: np.ndarray,
    y: np.ndarray,
    side: np.ndarray,
    pt_noise: float,
) -> np.ndarray:
    """Fast per-side sliding Tukey biweight baseline subtraction (Wotan, Hippke+ 2019)."""
    y_hp = y.copy()
    if y.size < 15:
        return y_hp
    t_min = (t_days - t_days[0]) * 1440.0
    for sv in np.unique(side):
        idx = np.where(side == sv)[0]
        m = idx.size
        if m < 12:
            y_hp[idx] = y[idx] - float(np.median(y[idx]))
            continue
        ts, ys = t_min[idx], y[idx]
        span_m = float(ts[-1] - ts[0])
        w_m = min(120.0, max(60.0, 0.38 * span_m))
        half_w = 0.5 * w_m
        if span_m <= w_m * 0.9:
            y_hp[idx] = ys - float(np.median(ys))
            continue
        n_nodes = min(m, max(12, int(math.ceil(span_m / max(w_m * 0.15, 4.0))) + 1))
        t_nodes = np.linspace(ts[0], ts[-1], n_nodes)
        b_nodes = np.empty(n_nodes, dtype=float)
        s_glob = max(float(np.median(np.abs(ys - float(np.median(ys))))) * 1.4826, pt_noise, 1e-4)
        for ni, tn in enumerate(t_nodes):
            in_w = np.abs(ts - tn) <= half_w
            if int(np.count_nonzero(in_w)) < 5:
                b_nodes[ni] = float(np.median(ys))
                continue
            yw = ys[in_w]
            loc = float(np.median(yw))
            sc = max(float(np.median(np.abs(yw - loc))) * 1.4826, pt_noise, 0.5 * s_glob, 1e-4)
            for _ in range(3):
                u = (yw - loc) / (4.685 * sc)
                ok = np.abs(u) < 1.0
                if not np.any(ok):
                    break
                wt = (1.0 - u[ok] ** 2) ** 2
                loc = float(np.sum(wt * yw[ok]) / max(float(np.sum(wt)), 1e-12))
            b_nodes[ni] = loc
        y_hp[idx] = ys - np.interp(ts, t_nodes, b_nodes)
    return y_hp


def _single_dip_matched_filter_1d(
    t_days: np.ndarray,
    y: np.ndarray,
    e_eff: np.ndarray,
    side: np.ndarray,
    pt_noise: float,
) -> float:
    """Prefix-sum multi-width single-eclipse box matched filter with leave-worst-point-out guard."""
    if y.size < 20:
        return 0.0
    t_min = (t_days - t_days[0]) * 1440.0
    w_all = 1.0 / np.maximum(e_eff * e_eff, 1e-10)
    widths_min = (8.0, 16.0, 28.0, 48.0, 75.0, 110.0)

    y_sc = y.copy()
    for sv in np.unique(side):
        ms = side == sv
        if int(np.count_nonzero(ms)) >= 5:
            y_sc[ms] -= float(np.median(y_sc[ms]))
    y_hp = _tukey_biweight_highpass_1d(t_days, y, side, pt_noise)

    best_dip = 0.0
    for y_use in (y_sc, y_hp):
        for sv in np.unique(side):
            idx = np.where(side == sv)[0]
            m = idx.size
            if m < 15:
                continue
            ts, ys, ws = t_min[idx], y_use[idx], w_all[idx]
            p_w = np.concatenate(([0.0], np.cumsum(ws)))
            p_wy = np.concatenate(([0.0], np.cumsum(ws * ys)))
            tot_w = float(p_w[-1])
            tot_wy = float(p_wy[-1])
            span_s = float(ts[-1] - ts[0])
            for wm in widths_min:
                if wm > 0.60 * span_s:
                    continue
                j_arr = np.searchsorted(ts, ts + wm, side="right")
                cnt = j_arr - np.arange(m)
                ok = (cnt >= 3) & (cnt <= int(0.48 * m))
                if not np.any(ok):
                    continue
                i_ok = np.where(ok)[0]
                j_ok = j_arr[i_ok]
                wi = p_w[j_ok] - p_w[i_ok]
                wyi = p_wy[j_ok] - p_wy[i_ok]
                wo = tot_w - wi
                wyo = tot_wy - wyi
                valid = (wi > 0) & (wo > 0)
                if not np.any(valid):
                    continue
                i_ok, j_ok = i_ok[valid], j_ok[valid]
                wi, wyi, wo, wyo = wi[valid], wyi[valid], wo[valid], wyo[valid]
                diff = wyi / wi - wyo / wo
                z_arr = np.where(diff > 0, diff / np.sqrt(1.0 / wi + 1.0 / wo), 0.0)
                k_best = int(np.argmax(z_arr))
                z_max = float(z_arr[k_best])
                if z_max > best_dip:
                    ii, jj = int(i_ok[k_best]), int(j_ok[k_best])
                    if jj - ii >= 3:
                        seg_y, seg_w = ys[ii:jj], ws[ii:jj]
                        worst = int(np.argmax(seg_y))
                        wi_loo = float(wi[k_best] - seg_w[worst])
                        wyi_loo = float(wyi[k_best] - seg_w[worst] * seg_y[worst])
                        if wi_loo > 0:
                            z_loo = max(
                                0.0,
                                (wyi_loo / wi_loo - float(wyo[k_best] / wo[k_best]))
                                / math.sqrt(1.0 / wi_loo + 1.0 / float(wo[k_best])),
                            )
                            z_eff = min(z_max, 1.35 * z_loo)
                            if z_eff > best_dip:
                                best_dip = z_eff
    return float(best_dip)


def _compute_d5plus_cosmetic_vet_1d(
    y: np.ndarray,
    s: np.ndarray,
    conc_rel: np.ndarray,
    shifts: np.ndarray,
    pt_noise: float,
    med_snr: float,
    a_eff_field: float,
) -> tuple[bool, float, str]:
    """D5_plus universal contiguity-aware PSF-concentration artifact vetter.

    Returns (is_cosmetic, conc_corr, flag_label).
    """
    if not math.isfinite(med_snr) or med_snr < 2.0 or y.size < 20:
        return False, float("nan"), ""
    is_focused = a_eff_field < DISCOVER_FOCUSED_PSF_AEFF_THRESHOLD

    yc = y.copy()
    cr = conc_rel.copy()
    for sv in np.unique(s):
        ms = s == sv
        if int(np.count_nonzero(ms)) >= 5:
            yc[ms] -= float(np.median(yc[ms]))
            fcr = cr[ms][np.isfinite(cr[ms]) & (cr[ms] > 0)]
            if fcr.size >= 5:
                cr[ms] /= float(np.median(fcr))

    fin_c = np.isfinite(cr) & (cr > 0)
    n_fc = int(np.count_nonzero(fin_c))
    r_raw = _pearson_corr_finite(yc, cr) if n_fc >= 12 else float("nan")
    c_p95 = float(np.percentile(cr[fin_c], 95)) if n_fc >= 15 else 1.0
    c_p05 = float(np.percentile(cr[fin_c], 5)) if n_fc >= 15 else 1.0
    c_span = c_p95 - c_p05

    # 1. Contiguity-aware universal event-gated hot-pixel check (all PSFs, flip & no-flip, SNR >= 3.5)
    ratio_brt = float("nan")
    if med_snr >= 3.5 and n_fc >= 20:
        yc_c = yc[fin_c]
        cr_c = cr[fin_c]
        base = np.abs(yc_c) <= max(1.3 * pt_noise, 0.025)
        brt = yc_c < -max(3.2 * pt_noise, 0.060)
        nb_base = int(np.count_nonzero(base))
        nb_brt = int(np.count_nonzero(brt))
        n_adj_brt = int(np.count_nonzero(brt[:-1] & brt[1:])) if brt.size >= 2 else 0
        is_coherent_hot = (n_adj_brt >= 1) or (nb_brt >= max(6, int(0.025 * n_fc)) and math.isfinite(r_raw) and r_raw < -0.15)
        if nb_base >= 15 and nb_brt >= 3 and is_coherent_hot:
            c_base_med = float(np.median(cr_c[base]))
            c_base_mad = max(float(np.median(np.abs(cr_c[base] - c_base_med))) * 1.4826, 0.03)
            c_brt_med = float(np.median(cr_c[brt]))
            ratio_brt = c_brt_med / max(c_base_med, 1e-4)
            z_brt = (c_brt_med - c_base_med) / (c_base_mad / math.sqrt(nb_brt) + 0.015)
            thr_ratio = 1.24 if is_focused else 1.30
            corr_ok = (not math.isfinite(r_raw)) or (r_raw < 0.15) or (ratio_brt >= 1.45 and z_brt >= 5.0)
            if ratio_brt >= thr_ratio and z_brt >= 3.8 and corr_ok:
                return True, r_raw, f"PSF/pixel defect (hot-pixel concentration {ratio_brt:.2f}x)"

        # 2. Focused event-gated DPC cold-pixel check (A_eff < 12, SNR >= 5.0)
        if is_focused and med_snr >= 5.0:
            dim = yc_c > max(3.0 * pt_noise, 0.055)
            nb_dim = int(np.count_nonzero(dim))
            if nb_base >= 15 and nb_dim >= 3:
                c_base_med = float(np.median(cr_c[base]))
                c_base_mad = max(float(np.median(np.abs(cr_c[base] - c_base_med))) * 1.4826, 0.03)
                c_dim_med = float(np.median(cr_c[dim]))
                ratio_dim = c_dim_med / max(c_base_med, 1e-4)
                z_dim = (c_base_med - c_dim_med) / (c_base_mad / math.sqrt(nb_dim) + 0.015)
                if ratio_dim <= 0.84 and z_dim >= 3.5 and (not math.isfinite(r_raw) or r_raw < 0.10):
                    return True, r_raw, f"PSF/pixel defect (cold-pixel dip concentration {ratio_dim:.2f}x)"

    # 3. 10-frame binned PSF-concentration diagnostics
    side_bstd: dict[int, float] = {}
    side_rconc: dict[int, float] = {}
    side_rsh: dict[int, float] = {}
    side_cdim: dict[int, float] = {}
    side_cbrt: dict[int, float] = {}
    side_dim: dict[int, float] = {}
    side_brt: dict[int, float] = {}
    side_nb: dict[int, int] = {}
    all_by10: list[float] = []
    all_bc10: list[float] = []

    for sv in np.unique(s):
        idx_s = np.where(s == sv)[0]
        nb10 = idx_s.size // 10
        if nb10 >= 4:
            bys = np.array([float(np.median(yc[idx_s[b * 10 : (b + 1) * 10]])) for b in range(nb10)])
            bcs = np.array([float(np.nanmedian(cr[idx_s[b * 10 : (b + 1) * 10]])) for b in range(nb10)])
            bsh = np.array([float(np.nanmedian(shifts[idx_s[b * 10 : (b + 1) * 10]])) for b in range(nb10)])
            all_by10.extend(bys.tolist())
            all_bc10.extend(bcs.tolist())
            sv_i = int(sv)
            side_nb[sv_i] = nb10
            side_bstd[sv_i] = float(np.std(bys, ddof=1))
            side_rconc[sv_i] = _pearson_corr_finite(bys, bcs)
            side_rsh[sv_i] = _pearson_corr_finite(bys, bsh)
            q90, q10 = float(np.percentile(bys, 90)), float(np.percentile(bys, 10))
            dc, bc = bcs[bys >= q90], bcs[bys <= q10]
            side_cdim[sv_i] = float(np.nanmedian(dc)) if np.any(np.isfinite(dc)) else 1.0
            side_cbrt[sv_i] = float(np.nanmedian(bc)) if np.any(np.isfinite(bc)) else 1.0
            side_dim[sv_i] = float(np.percentile(bys, 98) - np.median(bys))
            side_brt[sv_i] = float(np.median(bys) - np.percentile(bys, 2))

    r_bin = _pearson_corr_finite(np.asarray(all_by10), np.asarray(all_bc10)) if len(all_by10) >= 8 else float("nan")
    conc_out = r_raw if math.isfinite(r_raw) else r_bin

    if med_snr >= 3.5 and n_fc >= 15:
        if is_focused:
            thr_raw = DISCOVER_COSMETIC_CONC_CORR_THRESHOLD if med_snr >= 8.0 else -0.58
            thr_bin = -0.52 if med_snr >= 8.0 else -0.64
            raw_hit = math.isfinite(r_raw) and r_raw < thr_raw
            bin_hit = math.isfinite(r_bin) and r_bin < thr_bin and (not math.isfinite(r_raw) or r_raw < 0.15)
            if c_span >= 0.08 and (raw_hit or bin_hit):
                return True, conc_out, f"PSF/pixel defect (corr={conc_out:.2f})"
        else:
            # Defocused PSF (A_eff >= 12): require genuine hot-pixel concentration amplitude so
            # gentle focus drift on bright stars never triggers false demotions.
            has_hot_amp = (c_p95 >= 1.22) or (math.isfinite(ratio_brt) and ratio_brt >= 1.20)
            if has_hot_amp and (
                (math.isfinite(r_raw) and r_raw < -0.48) or (math.isfinite(r_bin) and r_bin < -0.58)
            ):
                return True, conc_out, f"PSF/pixel defect (defocused hot-pixel corr={conc_out:.2f})"

    # 4. PSF-confirmed one-sided meridian-flip defect check (protects clean single-eclipse EAs & faint flares!)
    if is_focused and (0 in side_bstd) and (1 in side_bstd):
        s_hi = 0 if side_bstd[0] >= side_bstd[1] else 1
        s_lo = 1 - s_hi
        exp_b10 = pt_noise / math.sqrt(10.0)
        ratio = side_bstd[s_hi] / max(side_bstd[s_lo], 1e-4)
        quiet_other = side_bstd[s_lo] <= max(0.015, 2.2 * exp_b10)
        is_brt_spike = side_brt[s_hi] > max(0.06, 1.5 * side_dim[s_hi])
        rc_hi, rsh_hi = side_rconc[s_hi], side_rsh[s_hi]
        if med_snr >= 8.0 and quiet_other and ratio >= 4.5 and side_bstd[s_hi] >= max(0.025, 3.5 * exp_b10):
            has_psf = (
                (math.isfinite(rc_hi) and rc_hi < -0.32)
                or (side_cdim[s_hi] < 0.88)
                or (side_cbrt[s_hi] > 1.12)
                or (
                    side_nb[s_hi] >= 10
                    and math.isfinite(rsh_hi)
                    and abs(rsh_hi) > 0.65
                    and (not math.isfinite(rc_hi) or rc_hi < 0.10)
                )
            )
            if has_psf:
                return True, conc_out, "PSF/pixel defect (one-sided sensor anomaly)"
        elif (
            2.0 <= med_snr < 8.0
            and quiet_other
            and ratio >= 3.5
            and is_brt_spike
            and side_brt[s_hi] >= max(0.35, 3.0 * exp_b10)
        ):
            has_hot_psf = (
                (side_cbrt[s_hi] > 1.16)
                or (math.isfinite(ratio_brt) and ratio_brt > 1.16)
                or (math.isfinite(rc_hi) and rc_hi < -0.35)
            )
            if has_hot_psf:
                return True, conc_out, "PSF/pixel defect (one-sided hot pixel)"

    return False, conc_out, ""


def _apply_v3_field_frame_preprocessing(
    parsed: list[dict[str, Any]],
    blended_reasons_by_id: Mapping[str, Sequence[str]],
    frame_conc_median: Mapping[str, float],
    has_meridian_flip: bool,
    flip_map: Mapping[str, int],
) -> None:
    """In-place V3 Stage A preprocessing across the field candidate matrix:
      1. Universal flare-safe isolated 1-frame cosmic-ray masking (all PSFs).
      2. A6 empirical per-frame cloud/quality error inflation & catastrophic dropout masking.
      3. Self-gated coherent A2 SysRem PDC-MAP common-mode detrending (dR2 >= 3.5%, ac1 >= 0.35).
    """
    n_items = len(parsed)
    # 1. Universal flare-safe isolated 1-frame cosmic-ray masking per candidate
    for p in parsed:
        y = p["y"]
        e = p["e"]
        s = p["side"]
        conc = p["conc"]
        fkeys = p["frame_keys"]
        if y.size < 10:
            continue
        if frame_conc_median:
            f_med = np.array([frame_conc_median.get(str(fk), float("nan")) for fk in fkeys], dtype=float)
            cr = np.where(np.isfinite(f_med) & (f_med > 1e-6), conc / f_med, conc)
        else:
            cr = conc.copy()
        yc = y.copy()
        for sv in np.unique(s):
            ms = s == sv
            if int(np.count_nonzero(ms)) >= 5:
                yc[ms] -= float(np.median(yc[ms]))
                fcr = cr[ms][np.isfinite(cr[ms]) & (cr[ms] > 0)]
                if fcr.size >= 5:
                    cr[ms] /= float(np.median(fcr))
        diffs = [np.diff(yc[s == sv]) for sv in np.unique(s) if int(np.count_nonzero(s == sv)) >= 4]
        pt = max(float(np.median(np.abs(np.concatenate(diffs))) * 1.4826 / math.sqrt(2.0)), 1e-4) if diffs else 0.05
        brt_spike = np.isfinite(yc) & (yc < -max(3.5 * pt, 0.08)) & np.isfinite(cr) & (cr > 1.45)
        if not np.any(brt_spike):
            continue
        brt_any = np.isfinite(yc) & (yc < -max(1.8 * pt, 0.04))
        has_prev = np.zeros_like(brt_any)
        has_next = np.zeros_like(brt_any)
        has_prev[1:] = brt_any[:-1]
        has_next[:-1] = brt_any[1:]
        iso_cr = brt_spike & (~has_prev) & (~has_next)
        if np.any(iso_cr) and int(np.count_nonzero(~iso_cr)) >= 12:
            keep = ~iso_cr
            p["t"] = p["t"][keep]
            p["y"] = p["y"][keep]
            p["e"] = p["e"][keep]
            p["conc"] = p["conc"][keep]
            p["shifts"] = p["shifts"][keep]
            p["frame_keys"] = p["frame_keys"][keep]
            p["side"] = p["side"][keep]

    if n_items < 20:
        return

    # Build aligned (N_frames, N_items) field matrix for A6 cloud weighting & self-gated A2 SysRem
    frame_time_map: dict[str, float] = {}
    for p in parsed:
        for fk, tv in zip(p["frame_keys"], p["t"]):
            k_str = str(fk)
            if k_str not in frame_time_map:
                frame_time_map[k_str] = float(tv)
    if len(frame_time_map) < 20:
        return
    ordered_fkeys = [k for k, _ in sorted(frame_time_map.items(), key=lambda kv: (kv[1], kv[0]))]
    fkey_to_idx = {k: idx for idx, k in enumerate(ordered_fkeys)}
    n_frames = len(ordered_fkeys)
    side_vec = np.array([int(flip_map.get(fk, 0)) for fk in ordered_fkeys], dtype=int) if has_meridian_flip else np.zeros(n_frames, dtype=int)

    dm_mat = np.full((n_frames, n_items), np.nan, dtype=float)
    dme_mat = np.full((n_frames, n_items), np.nan, dtype=float)
    flux_mat = np.full((n_frames, n_items), np.nan, dtype=float)
    med_snr_arr = np.full(n_items, np.nan, dtype=float)
    is_bl_arr = np.array([bool(blended_reasons_by_id.get(p["sid"])) for p in parsed], dtype=bool)

    for i, p in enumerate(parsed):
        st = p["stats"]
        if st is not None and st.median_snr is not None and math.isfinite(float(st.median_snr)):
            med_snr_arr[i] = float(st.median_snr)
        idxs = np.array([fkey_to_idx[str(fk)] for fk in p["frame_keys"]], dtype=int)
        dm_mat[idxs, i] = p["y"]
        dme_mat[idxs, i] = p["e"]
        for r in p["measurements"]:
            if r.excluded_from_analysis or r.is_saturated:
                continue
            fi = fkey_to_idx.get(str(r.file_path))
            if fi is None:
                continue
            if r.flux is not None and math.isfinite(float(r.flux)) and float(r.flux) > 0:
                flux_mat[fi, i] = float(r.flux)

    # Identify quiet unblended stars for empirical frame quality & common-mode estimation
    cov = np.mean(np.isfinite(dm_mat), axis=0)
    elig = (~is_bl_arr) & (cov >= 0.65) & np.isfinite(med_snr_arr) & (med_snr_arr >= 6.0)
    if int(np.count_nonzero(elig)) < 15:
        elig = (~is_bl_arr) & (cov >= 0.50)
    elig_idx = np.where(elig)[0]
    if elig_idx.size < 15:
        return
    star_mad = np.nanmedian(np.abs(dm_mat[:, elig_idx] - np.nanmedian(dm_mat[:, elig_idx], axis=0, keepdims=True)), axis=0) * 1.4826
    med_mad = float(np.nanpercentile(star_mad, 70.0)) if np.any(np.isfinite(star_mad)) else 1.0
    quiet_idx = elig_idx[np.isfinite(star_mad) & (star_mad <= med_mad)]
    if quiet_idx.size < 15:
        quiet_idx = elig_idx

    # 2. A6 Catastrophic cloud dropout mask + baseline-floored empirical per-frame quality weighting.
    #    Mask zero-transmission cloud dropouts FIRST so dead frames never corrupt the clear-frame baseline,
    #    then enforce dme >= dme_base * frame_scale (instead of multiplying already-elevated dme_mat by
    #    frame_scale / sky_std) so bright Full-Moon sky jumps already modeled in flux_err are never double-counted.
    bad_cloud = np.zeros(n_frames, dtype=bool)
    if np.any(np.isfinite(flux_mat[:, quiet_idx])):
        mf_q = np.nanmedian(flux_mat[:, quiet_idx], axis=0)
        valid_mf = np.isfinite(mf_q) & (mf_q > 0)
        if int(np.count_nonzero(valid_mf)) >= 10:
            nf_q = flux_mat[:, quiet_idx[valid_mf]] / np.maximum(mf_q[valid_mf][None, :], 1.0)
            trans_t = np.nanmedian(nf_q, axis=1)
            trans_clear = max(float(np.nanpercentile(trans_t[np.isfinite(trans_t)], 85)), 0.1) if np.any(np.isfinite(trans_t)) else 1.0
            rel_trans = np.where(np.isfinite(trans_t), trans_t / trans_clear, 1.0)
            cand_bad = rel_trans < 0.35
            if int(np.count_nonzero(~cand_bad)) >= max(30, int(0.55 * n_frames)):
                bad_cloud = cand_bad
    if np.any(bad_cloud):
        dm_mat[bad_cloud, :] = np.nan
        dme_mat[bad_cloud, :] = np.nan

    dm_q = dm_mat[:, quiet_idx].copy()
    for sv in np.unique(side_vec):
        ms = side_vec == sv
        if int(np.count_nonzero(ms)) >= 5:
            col_ok = np.any(np.isfinite(dm_q[ms]), axis=0)
            if np.any(col_ok):
                dm_q[np.ix_(ms, col_ok)] -= np.nanmedian(dm_q[np.ix_(ms, col_ok)], axis=0, keepdims=True)
    pt_q = np.nanmedian(np.abs(np.diff(dm_q, axis=0)), axis=0) * 1.4826 / math.sqrt(2.0)
    pt_q = np.where(np.isfinite(pt_q) & (pt_q > 0), np.maximum(pt_q, 0.004), np.nan)
    s_frame = np.full(n_frames, np.nan, dtype=float)
    row_ok = np.any(np.isfinite(dm_q) & np.isfinite(pt_q)[None, :], axis=1)
    if np.any(row_ok):
        s_frame[row_ok] = np.nanmedian(np.abs(dm_q[row_ok]) / pt_q[None, :], axis=1) * 1.4826
    fin_s = s_frame[np.isfinite(s_frame)]
    s_base = max(float(np.percentile(fin_s, 30.0)), 0.5) if fin_s.size >= 5 else 1.0
    frame_scale = np.where(np.isfinite(s_frame), np.clip(s_frame / s_base, 1.0, 5.0), 1.0)
    frame_scale = np.where(frame_scale >= 1.25, frame_scale, 1.0)

    dme_base = np.zeros(n_items, dtype=float)
    valid_e_col = np.any(np.isfinite(dme_mat) & (dme_mat > 0), axis=0)
    if np.any(valid_e_col):
        dme_base[valid_e_col] = np.nanpercentile(
            np.where(dme_mat[:, valid_e_col] > 0, dme_mat[:, valid_e_col], np.nan),
            30.0,
            axis=0,
        )
        dme_base = np.where(np.isfinite(dme_base) & (dme_base > 0), dme_base, 0.0)
    dme_mat = np.where(
        np.isfinite(dme_mat),
        np.maximum(dme_mat, dme_base[None, :] * frame_scale[:, None]),
        np.nan,
    )

    # 3. Self-Gated Coherent A2 SysRem PDC-MAP (dR2 >= 3.5% AND ac1 >= 0.35 -> 0 modes on clean nights!)
    if quiet_idx.size >= 30 and n_frames >= 30:
        r_q = dm_mat[:, quiet_idx].copy()
        e_q = dme_mat[:, quiet_idx].copy()
        for sv in np.unique(side_vec):
            ms = side_vec == sv
            if int(np.count_nonzero(ms)) >= 5:
                mq = np.nanmedian(r_q[ms], axis=0)
                r_q[ms] -= np.where(np.isfinite(mq), mq, 0.0)[None, :]
        pt_sr = np.nanmedian(np.abs(np.diff(r_q, axis=0)), axis=0) * 1.4826 / math.sqrt(2.0)
        pt_sr = np.where(np.isfinite(pt_sr) & (pt_sr > 0), np.maximum(pt_sr, 0.005), 0.05)
        e_sr = np.maximum(np.where(np.isfinite(e_q) & (e_q > 0), e_q, pt_sr[None, :]), pt_sr[None, :])
        w_sr = np.where(np.isfinite(r_q), 1.0 / (e_sr ** 2), 0.0)
        r_work = np.where(np.isfinite(r_q), r_q, 0.0)
        rss_tot = max(float(np.sum(w_sr * (r_work ** 2))), 1e-12)

        modes: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        for k in range(3):
            a = np.sum(w_sr * r_work, axis=1) / np.maximum(np.sum(w_sr, axis=1), 1e-12)
            if float(np.linalg.norm(a)) < 1e-9:
                a = np.cos(np.linspace(0.0, math.pi * (k + 1), n_frames))
            for sv in np.unique(side_vec):
                ms = side_vec == sv
                if int(np.count_nonzero(ms)) >= 5:
                    a[ms] -= float(np.mean(a[ms]))
            nrm = float(np.linalg.norm(a))
            if nrm <= 1e-12:
                break
            a /= nrm
            c = np.zeros(quiet_idx.size, dtype=float)
            for _ in range(10):
                c = ((w_sr * r_work).T @ a) / (w_sr.T @ (a * a) + 1e-9)
                c_cap = max(float(np.percentile(np.abs(c), 97)), 1e-4)
                c = np.clip(c, -c_cap, c_cap)
                a = ((w_sr * r_work) @ c) / (w_sr @ (c * c) + 1e-9)
                for sv in np.unique(side_vec):
                    ms = side_vec == sv
                    if int(np.count_nonzero(ms)) >= 5:
                        a[ms] -= float(np.mean(a[ms]))
                for prev in modes:
                    a -= float(np.dot(a, prev)) * prev
                nrm = float(np.linalg.norm(a))
                if nrm <= 1e-12:
                    break
                a /= nrm
            if nrm <= 1e-12:
                break
            c = ((w_sr * r_work).T @ a) / (w_sr.T @ (a * a) + 1e-9)
            rss_before = float(np.sum(w_sr * (r_work ** 2)))
            r_next = np.where(w_sr > 0, r_work - np.outer(a, c), 0.0)
            rss_after = float(np.sum(w_sr * (r_next ** 2)))
            dr2 = (rss_before - rss_after) / rss_tot
            ac1 = float(np.dot(a[:-1], a[1:]) / max(float(np.dot(a, a)), 1e-12))
            r_work = r_next
            if dr2 >= 0.035 and ac1 >= 0.35:
                modes.append(a.copy())
                c_list.append(c.copy())

        if modes:
            a_mat = np.column_stack(modes)
            c_q = np.column_stack(c_list)
            lp_all = np.array([p["log_pas"] for p in parsed], dtype=float)
            lp_med = float(np.nanmedian(lp_all)) if np.any(np.isfinite(lp_all)) else 3.0
            lp_ok = np.where(np.isfinite(lp_all), lp_all, lp_med)
            ras = np.array([float(p["entry"].ra_deg) for p in parsed], dtype=float)
            decs = np.array([float(p["entry"].dec_deg) for p in parsed], dtype=float)
            ra_n = (ras - float(np.median(ras))) / max(float(np.ptp(ras)) * 0.5, 1e-4)
            dec_n = (decs - float(np.median(decs))) / max(float(np.ptp(decs)) * 0.5, 1e-4)
            r_det = np.clip(np.hypot(ra_n, dec_n) / math.sqrt(2.0), 0.0, 1.2)
            u_all = np.column_stack([lp_ok / 0.35, r_det / 0.35])
            ptree = cKDTree(u_all[quiet_idx])
            _, nn_p = ptree.query(u_all, k=min(60, quiet_idx.size))
            prior_strength = 1.5

            for i in range(n_items):
                y_i = dm_mat[:, i]
                e_i = dme_mat[:, i]
                fin = np.isfinite(y_i) & np.isfinite(e_i) & (e_i > 0)
                if int(np.count_nonzero(fin)) < 25:
                    continue
                yv = y_i[fin].copy()
                s_fin = side_vec[fin]
                dlist = [np.diff(yv[s_fin == sv]) for sv in np.unique(s_fin) if int(np.count_nonzero(s_fin == sv)) >= 4]
                pt_i = max(float(np.median(np.abs(np.concatenate(dlist))) * 1.4826 / math.sqrt(2.0)), 0.004) if dlist else float(np.median(e_i[fin]))
                w0 = 1.0 / (np.maximum(e_i[fin], pt_i) ** 2)
                yc = yv.copy()
                for sv in np.unique(s_fin):
                    ms = s_fin == sv
                    if int(np.count_nonzero(ms)) >= 5:
                        yc[ms] -= float(np.median(yc[ms]))
                c_peers = c_q[nn_p[i]]
                mu_p = np.median(c_peers, axis=0)
                mad_p = np.median(np.abs(c_peers - mu_p[None, :]), axis=0) * 1.4826
                inv_d = np.diag(1.0 / (np.maximum(mad_p ** 2, 1e-6) / prior_strength))
                af = a_mat[fin]
                w = w0.copy()
                theta = mu_p.copy()
                for _ in range(2):
                    atw = af.T * w[None, :]
                    try:
                        theta = np.linalg.solve(atw @ af + inv_d, atw @ yc + inv_d @ mu_p)
                    except np.linalg.LinAlgError:
                        theta = mu_p.copy()
                        break
                    res = yc - af @ theta
                    sc_r = max(float(np.median(np.abs(res))) * 1.4826, pt_i)
                    w = w0 * np.minimum(1.0, (2.0 * sc_r) / np.maximum(np.abs(res), 1e-9))
                excess = np.abs(theta - mu_p) / np.maximum(mad_p, 1e-4)
                theta = np.where(excess > 3.5, mu_p + np.sign(theta - mu_p) * 3.5 * np.maximum(mad_p, 1e-4), theta)
                y_corr = yv - af @ theta
                y_corr -= float(np.median(y_corr))
                dm_mat[fin, i] = y_corr

    # Write updated y, e (and drop any catastrophic-cloud masked frames) back to parsed entries
    for i, p in enumerate(parsed):
        idxs = np.array([fkey_to_idx[str(fk)] for fk in p["frame_keys"]], dtype=int)
        y_new = dm_mat[idxs, i]
        e_new = dme_mat[idxs, i]
        keep = np.isfinite(y_new) & np.isfinite(e_new) & (e_new > 0)
        if int(np.count_nonzero(keep)) >= 12:
            p["t"] = p["t"][keep]
            p["y"] = y_new[keep]
            p["e"] = e_new[keep]
            p["conc"] = p["conc"][keep]
            p["shifts"] = p["shifts"][keep]
            p["frame_keys"] = p["frame_keys"][keep]
            p["side"] = p["side"][keep]


def _spatial_pont_rednoise_floor(
    ras: np.ndarray,
    decs: np.ndarray,
    pt_noise: np.ndarray,
    b2_rms: np.ndarray,
    n_per_bin2: np.ndarray,
    enough: np.ndarray,
    clean_ref: np.ndarray,
) -> np.ndarray:
    """C2: 2D spatial Pont Q_35 red-noise floor beta_red >= 1.0 (Pont+ 2006)."""
    n = ras.size
    beta_red = np.ones(n, dtype=float)
    ok = enough & clean_ref & np.isfinite(b2_rms) & np.isfinite(pt_noise) & (pt_noise > 0) & (n_per_bin2 >= 2.0)
    ok_idx = np.where(ok)[0]
    if ok_idx.size < 25:
        return beta_red
    exp_rms = pt_noise / np.sqrt(np.maximum(n_per_bin2, 2.0))
    ratio_star = np.clip(b2_rms / np.maximum(exp_rms, 1e-5), 1.0, 6.0)
    vecs = _unit_vectors(ras, decs)
    tree = cKDTree(vecs[ok_idx])
    k_use = min(35, ok_idx.size)
    _, nn = tree.query(vecs, k=k_use)
    peer_r = ratio_star[ok_idx][nn]
    q35 = np.percentile(peer_r, 35.0, axis=1)
    beta_red = np.clip(np.where(np.isfinite(q35), q35, 1.0), 1.0, 2.5)
    return beta_red


def _adu_knot_robust_z(
    feat: np.ndarray,
    log_pas: np.ndarray,
    enough: np.ndarray,
    clean_ref: np.ndarray,
    *,
    log_space: bool,
) -> np.ndarray:
    """Vectorized 140-knot exact |d_log_pas| <= 0.18 (min 45 peers) robust z with q90 tail fallback."""
    n = feat.size
    z = np.full(n, np.nan, dtype=float)
    vals = np.log10(np.maximum(feat, 1e-4)) if log_space else feat.copy()
    ref_mask = enough & clean_ref & np.isfinite(vals) & np.isfinite(log_pas)
    ri = np.where(ref_mask)[0]
    if ri.size < 15:
        return z
    eval_idx = np.where(enough & np.isfinite(vals) & np.isfinite(log_pas))[0]
    if eval_idx.size == 0:
        return z

    order = np.argsort(log_pas[ri])
    lpr_s = log_pas[ri][order]
    vr_s = vals[ri][order]
    n_ref = lpr_s.size
    zero_floor = 0.15 if log_space else 0.35

    lp_eval = log_pas[eval_idx]
    lp_min = min(float(lpr_s[0]), float(np.min(lp_eval)))
    lp_max = max(float(lpr_s[-1]), float(np.max(lp_eval)))
    if lp_max - lp_min < 1e-6:
        med_g = float(np.median(vr_s))
        mad_g = float(np.median(np.abs(vr_s - med_g))) * 1.4826
        q90_g = (float(np.percentile(vr_s, 90.0)) - med_g) / 1.28155
        sig_g = mad_g if mad_g > 1e-6 else max(q90_g, zero_floor)
        z[eval_idx] = (vals[eval_idx] - med_g) / sig_g
        return z

    n_knots = min(140, max(30, int(math.ceil((lp_max - lp_min) / 0.025)) + 1))
    knots = np.linspace(lp_min, lp_max, n_knots)
    k_med = np.empty(n_knots, dtype=float)
    k_sig = np.empty(n_knots, dtype=float)
    k_min = min(45, n_ref)
    for ki, xk in enumerate(knots):
        lo = int(np.searchsorted(lpr_s, xk - 0.18, side="left"))
        hi = int(np.searchsorted(lpr_s, xk + 0.18, side="right"))
        if hi - lo < 30:
            pos = int(np.searchsorted(lpr_s, xk))
            lo2 = max(0, min(pos - k_min // 2, n_ref - k_min))
            hi2 = lo2 + k_min
            while lo2 > 0 and abs(lpr_s[lo2 - 1] - xk) < abs(lpr_s[hi2 - 1] - xk):
                lo2 -= 1
                hi2 -= 1
            while hi2 < n_ref and abs(lpr_s[hi2] - xk) < abs(lpr_s[lo2] - xk):
                lo2 += 1
                hi2 += 1
            nv = vr_s[lo2:hi2]
        else:
            nv = vr_s[lo:hi]
        med = float(np.median(nv))
        mad = float(np.median(np.abs(nv - med))) * 1.4826
        if mad > 1e-6:
            sig = mad
        else:
            q90_sc = (float(np.percentile(nv, 90.0)) - med) / 1.28155
            sig = max(q90_sc, zero_floor)
        k_med[ki] = med
        k_sig[ki] = sig

    meds = np.interp(lp_eval, knots, k_med)
    sigs = np.interp(lp_eval, knots, k_sig)
    z[eval_idx] = (vals[eval_idx] - meds) / np.maximum(sigs, 1e-6)
    return z


def score_discover_candidates_v2(
    candidate_items: Sequence[tuple[CatalogStar, list[PhotometryMeasurement], LightCurveSeries]],
    calibration: DiscoverFieldCalibration,
    blended_reasons_by_id: Mapping[str, Sequence[str]],
    *,
    frame_flip_sides: Mapping[str, int] | None = None,
    a_eff_field: float | None = None,
    demote_flagged_artifacts: bool = True,
) -> dict[tuple[str, str], DiscoverV2CandidateMetrics]:
    """Compute cross-field calibrated Discover V3 variability scores across all candidate series.

    Upgrades V2+ with universal flare-safe cosmic-ray masking, empirical per-frame cloud weighting,
    self-gated coherent SysRem PDC-MAP detrending, fine-grid + multi-harmonic (H=1,2,3) Lomb-Scargle,
    gap-aware Stetson L, Irregular Autoregressive (IAR) persistence, prefix-sum single-eclipse dip
    matched filtering, contiguity-aware D5_plus PSF-concentration vetting, 2D spatial Pont red-noise
    scaling, 140-knot ADU-binned z-normalization, and a smooth continuous significance ramp.

    Preserves exact legacy behavior when sequences have too few points (< 12 points) so minimal
    runs and synthetic unit tests keep stable scores.
    """
    n_items = len(candidate_items)
    if n_items == 0:
        return {}

    flip_map = frame_flip_sides or {}
    has_meridian_flip = len(set(flip_map.values())) > 1

    # Extract arrays for every candidate series
    parsed: list[dict[str, Any]] = []
    frame_conc_samples: dict[str, list[float]] = {}
    for entry, measurements, series in candidate_items:
        sid = str(entry.source_id)
        t_days, y, e, conc, shifts, frame_keys = _series_linearized_values_and_errors(measurements)
        side = np.array([int(flip_map.get(str(fk), 0)) for fk in frame_keys], dtype=int) if has_meridian_flip else np.zeros(y.size, dtype=int)
        stats = calibration.star_stats.get(sid)
        pas = stats.median_peak_above_sky if stats is not None else None
        log_pas = math.log10(max(pas, 1.0)) if (pas is not None and math.isfinite(pas) and pas > 0) else float("nan")
        if (
            sid not in blended_reasons_by_id
            and stats is not None
            and stats.median_snr is not None
            and stats.median_snr >= 12.0
        ):
            for fk, cv in zip(frame_keys, conc):
                if math.isfinite(float(cv)) and float(cv) > 0:
                    frame_conc_samples.setdefault(str(fk), []).append(float(cv))
        parsed.append(
            {
                "key": (sid, series.filter_name),
                "sid": sid,
                "entry": entry,
                "measurements": measurements,
                "series": series,
                "t": t_days,
                "y": y,
                "e": e,
                "conc": conc,
                "shifts": shifts,
                "frame_keys": frame_keys,
                "side": side,
                "log_pas": log_pas,
                "stats": stats,
            }
        )

    frame_conc_median: dict[str, float] = {
        fk: float(np.median(vals))
        for fk, vals in frame_conc_samples.items()
        if len(vals) >= 5
    }

    # Local spatial meridian-flip step removal (20 nearest quiet neighbors, leave-one-out)
    ras = np.array([float(p["entry"].ra_deg) for p in parsed], dtype=float)
    decs = np.array([float(p["entry"].dec_deg) for p in parsed], dtype=float)
    if has_meridian_flip and n_items >= 12:
        raw_jumps = np.full(n_items, np.nan, dtype=float)
        for idx, p in enumerate(parsed):
            y, s = p["y"], p["side"]
            m0 = s == 0
            m1 = s == 1
            if int(np.count_nonzero(m0)) >= 6 and int(np.count_nonzero(m1)) >= 6:
                raw_jumps[idx] = float(np.median(y[m1][:25]) - np.median(y[m0][-25:]))
        vecs = _unit_vectors(ras, decs)
        tree = cKDTree(vecs)
        k_nn = min(21, n_items)
        _, nn_idx = tree.query(vecs, k=k_nn)
        for idx, p in enumerate(parsed):
            nbrs = [
                int(j)
                for j in np.atleast_1d(nn_idx[idx])
                if int(j) != idx and parsed[int(j)]["sid"] not in blended_reasons_by_id and math.isfinite(raw_jumps[int(j)])
            ]
            if len(nbrs) >= 5:
                local_step = float(np.median(raw_jumps[nbrs]))
                y_corr = p["y"].copy()
                y_corr[p["side"] == 1] -= local_step
                y_corr -= float(np.median(y_corr))
                p["y"] = y_corr

    # V3 Stage A: Cosmic-ray frame masking -> A6 cloud quality weighting -> Self-gated coherent A2 SysRem MAP
    _apply_v3_field_frame_preprocessing(
        parsed,
        blended_reasons_by_id,
        frame_conc_median,
        has_meridian_flip,
        flip_map,
    )

    # Per-candidate V3 coherent + transient feature extraction & D5_plus artifact vetting
    ls1_f = np.full(n_items, np.nan)
    ls1_p = np.full(n_items, np.nan)
    ls_mh_f = np.full(n_items, np.nan)
    cub_f = np.full(n_items, np.nan)
    b1_chi2 = np.full(n_items, np.nan)
    b2_chi2 = np.full(n_items, np.nan)
    b3_chi2 = np.full(n_items, np.nan)
    b2_rms = np.full(n_items, np.nan)
    n_per_bin2 = np.full(n_items, np.nan)
    stet_l = np.full(n_items, np.nan)
    inv_eta = np.full(n_items, np.nan)
    lam_iar = np.full(n_items, np.nan)
    s_dip = np.full(n_items, np.nan)
    pt_noise_arr = np.full(n_items, np.nan)
    conc_r_arr = np.full(n_items, np.nan)
    is_cosmetic = np.zeros(n_items, dtype=bool)
    cosm_reason_arr: list[str] = ["" for _ in range(n_items)]
    is_blended = np.array([bool(blended_reasons_by_id.get(p["sid"])) for p in parsed], dtype=bool)
    log_pas_arr = np.array([p["log_pas"] for p in parsed], dtype=float)
    enough_frames = np.zeros(n_items, dtype=bool)

    for idx, p in enumerate(parsed):
        t = p["t"]
        y = p["y"]
        e = p["e"]
        s = p["side"]
        conc = p["conc"]
        stats = p["stats"]
        if y.size < 12:
            continue
        span_days = float(np.ptp(t))
        if span_days <= 1e-4:
            continue
        enough_frames[idx] = True
        span_hours = span_days * 24.0

        # Empirical point-to-point noise within each PA side (immune to meridian flip & real trends)
        diffs: list[np.ndarray] = []
        for sv in np.unique(s):
            ys = y[s == sv]
            if ys.size >= 4:
                diffs.append(np.diff(ys))
        if diffs:
            pt_noise = max(float(np.median(np.abs(np.concatenate(diffs))) * 1.4826 / math.sqrt(2.0)), 1e-4)
        else:
            pt_noise = float(np.median(e))
        pt_noise_arr[idx] = pt_noise
        e_eff = np.maximum(e, pt_noise)

        # D5_plus universal contiguity-aware PSF-concentration artifact vetting (focused & defocused)
        if a_eff_field is not None and stats is not None and stats.median_snr is not None:
            frame_keys_star = p["frame_keys"]
            if frame_conc_median:
                f_med = np.array([frame_conc_median.get(str(fk), float("nan")) for fk in frame_keys_star], dtype=float)
                conc_rel = np.where(np.isfinite(f_med) & (f_med > 1e-6), conc / f_med, conc)
            else:
                conc_rel = conc.copy()
            c_flag, c_corr, c_label = _compute_d5plus_cosmetic_vet_1d(
                y, s, conc_rel, p["shifts"], pt_noise, float(stats.median_snr), float(a_eff_field)
            )
            if math.isfinite(c_corr):
                conc_r_arr[idx] = c_corr
            if c_flag:
                is_cosmetic[idx] = True
                cosm_reason_arr[idx] = c_label

        # Flip-immune within-side decision
        use_within_side = False
        if len(np.unique(s)) > 1:
            m0 = s == 0
            m1 = s == 1
            if min(int(np.count_nonzero(m0)), int(np.count_nonzero(m1))) >= 15:
                resid_jump = abs(float(np.median(y[m1][:20]) - np.median(y[m0][-20:])))
                if span_hours >= 4.0 or resid_jump > 3.5 * pt_noise:
                    use_within_side = True

        # Gap-aware Stetson L & inverse Von Neumann ratio
        sl_v, ie_v = _stetson_l_and_inv_eta_1d(t, y, e_eff, s, within_side=use_within_side)
        stet_l[idx] = sl_v
        inv_eta[idx] = ie_v

        # Properly oversampled fine-grid H=1 + multi-harmonic H=2,3 Lomb-Scargle + cubic partial-F
        cad_d = max(float(np.median(np.diff(t))) if t.size > 2 else 0.002, 1e-5)
        p_min = max(0.008, 2.5 * cad_d)
        p_max = min(1.0, max(0.25, 2.2 * span_days))
        if p_max > p_min:
            df = 1.0 / max(5.0 * span_days, 0.5)
            n_freq = int(min(550, max(160, math.ceil((1.0 / p_min - 1.0 / p_max) / df))))
            omega_fine = 2.0 * math.pi * np.linspace(1.0 / p_max, 1.0 / p_min, n_freq)
            s_for_f = s if use_within_side else np.zeros_like(s)
            f1, p1, fmh, cf = _multiharmonic_partial_f_1d(t, y, e_eff, s_for_f, omega_fine)
            ls1_f[idx], ls1_p[idx], ls_mh_f[idx], cub_f[idx] = f1, p1, fmh, cf

        # 3-scale time-binned chi2 & RMS
        t_min = (t - t[0]) * 1440.0
        bin1 = max(4.5, min(10.0, span_hours * 60.0 / 28.0))
        bin2 = max(9.0, min(20.0, span_hours * 60.0 / 13.0))
        bin3 = max(18.0, min(40.0, span_hours * 60.0 / 6.5))
        c1, _ = _binned_chi2_and_rms(t_min, y, e_eff, s, bin1, within_side=use_within_side)
        c2, r2 = _binned_chi2_and_rms(t_min, y, e_eff, s, bin2, within_side=use_within_side)
        c3, _ = _binned_chi2_and_rms(t_min, y, e_eff, s, bin3, within_side=use_within_side)
        b1_chi2[idx], b2_chi2[idx], b3_chi2[idx], b2_rms[idx] = c1, c2, c3, r2
        n_per_bin2[idx] = max(2.0, bin2 / max(cad_d * 1440.0, 0.2))

        # Irregular Autoregressive (IAR) persistence & Prefix-Sum single-eclipse dip matched filter
        lam_iar[idx] = _iar_persistence_1d(t, y, e_eff, s, within_side=use_within_side)
        s_dip[idx] = _single_dip_matched_filter_1d(t, y, e_eff, s, pt_noise)

    # C2: 2D Spatial Pont Q_35 red-noise floor
    clean_ref = (~is_blended) & (~is_cosmetic)
    beta_red = _spatial_pont_rednoise_floor(ras, decs, pt_noise_arr, b2_rms, n_per_bin2, enough_frames, clean_ref)
    beta2 = np.maximum(beta_red, 1.0) ** 2

    clean_valid_count = int(np.count_nonzero(enough_frames & clean_ref & np.isfinite(log_pas_arr)))
    use_field_z = clean_valid_count >= 15
    if use_field_z:
        z_map = {
            "ls1": _adu_knot_robust_z(np.maximum(ls1_f, 0.2), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "ls_mh": _adu_knot_robust_z(np.maximum(ls_mh_f, 0.2), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "cub": _adu_knot_robust_z(np.maximum(cub_f, 0.2), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "b1": _adu_knot_robust_z(np.maximum(b1_chi2 / beta2, 0.1), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "b2": _adu_knot_robust_z(np.maximum(b2_chi2 / beta2, 0.1), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "b3": _adu_knot_robust_z(np.maximum(b3_chi2 / beta2, 0.1), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "stet_l": _adu_knot_robust_z(stet_l, log_pas_arr, enough_frames, clean_ref, log_space=False),
            "iar": _adu_knot_robust_z(np.maximum(lam_iar, 0.1), log_pas_arr, enough_frames, clean_ref, log_space=True),
            "dip": _adu_knot_robust_z(s_dip / np.maximum(beta_red, 1.0), log_pas_arr, enough_frames, clean_ref, log_space=False),
        }

    results: dict[tuple[str, str], DiscoverV2CandidateMetrics] = {}
    for idx, p in enumerate(parsed):
        sid = p["sid"]
        series: LightCurveSeries = p["series"]
        stats = p["stats"]
        adu_tier = stats.tier if stats is not None else DISCOVER_TIER_UNCLASSIFIED

        artifact_flags = list(blended_reasons_by_id.get(sid, ()))
        if is_cosmetic[idx]:
            if cosm_reason_arr[idx]:
                artifact_flags.append(cosm_reason_arr[idx])
            elif math.isfinite(conc_r_arr[idx]):
                artifact_flags.append(f"PSF/pixel defect (corr={conc_r_arr[idx]:.2f})")
            else:
                artifact_flags.append("PSF/pixel defect (one-sided sensor anomaly)")

        comp_z: float | None = None
        b1_adj = (b1_chi2[idx] / beta2[idx]) if math.isfinite(b1_chi2[idx]) else float("nan")
        b2_adj = (b2_chi2[idx] / beta2[idx]) if math.isfinite(b2_chi2[idx]) else float("nan")
        dip_adj = (s_dip[idx] / max(float(beta_red[idx]), 1.0)) if math.isfinite(s_dip[idx]) else float("nan")

        if not enough_frames[idx]:
            raw_score = float(series.candidate_score)
        elif use_field_z:
            terms: list[float] = []
            wgts: list[float] = []
            for k_name, wgt in _V3_CORE_WEIGHTS.items():
                val = z_map[k_name][idx]
                if math.isfinite(val):
                    terms.append(max(-2.0, min(float(val), 25.0)))
                    wgts.append(wgt)
            if terms:
                cz_core = float(np.sum(np.asarray(terms) * np.asarray(wgts)) / np.sum(wgts))
                # C5 smooth continuous significance ramp (eliminates V2's abrupt cz <= 1.5 step cliff!)
                ls_best = max(
                    ls1_f[idx] if math.isfinite(ls1_f[idx]) else 0.0,
                    ls_mh_f[idx] if math.isfinite(ls_mh_f[idx]) else 0.0,
                )
                s_ramp = max(
                    min(max(((b1_adj if math.isfinite(b1_adj) else 0.0) - 1.05) / 0.40, 0.0), 1.0),
                    min(max(((b2_adj if math.isfinite(b2_adj) else 0.0) - 1.05) / 0.40, 0.0), 1.0),
                    min(max((ls_best - 5.5) / 5.5, 0.0), 1.0),
                    min(max(((stet_l[idx] if math.isfinite(stet_l[idx]) else 0.0) - 0.25) / 0.30, 0.0), 1.0),
                    min(max(((lam_iar[idx] if math.isfinite(lam_iar[idx]) else 0.0) - 8.0) / 8.0, 0.0), 1.0),
                    min(max(((dip_adj if math.isfinite(dip_adj) else 0.0) - 3.8) / 1.8, 0.0), 1.0),
                )
                cz = min(cz_core, 1.5) + s_ramp * max(0.0, cz_core - 1.5)
                comp_z = round(cz, 2)
                raw_score = round(100.0 * (1.0 - math.exp(-max(0.0, cz) / 4.5)), 2)
            else:
                raw_score = float(series.candidate_score)
        else:
            # Direct coherent V3 score for small-N runs (no field z-pool needed)
            score_val = 0.0
            best_bchi = max(
                [v for v in (b1_chi2[idx], b2_chi2[idx], b3_chi2[idx]) if math.isfinite(v)],
                default=float("nan"),
            )
            ls_best = max(
                [v for v in (ls1_f[idx], ls_mh_f[idx]) if math.isfinite(v)],
                default=float("nan"),
            )
            if math.isfinite(best_bchi) and best_bchi > 1.0:
                score_val += min(math.log10(best_bchi) / 1.2, 1.0) * 32.0
            if math.isfinite(ls_best) and ls_best > 3.0:
                score_val += min(math.log10(ls_best / 2.5) / 1.3, 1.0) * 28.0
            if math.isfinite(cub_f[idx]) and cub_f[idx] > 3.0:
                score_val += min(math.log10(cub_f[idx] / 2.5) / 1.3, 1.0) * 12.0
            if math.isfinite(stet_l[idx]) and stet_l[idx] > 0:
                score_val += min(stet_l[idx] / 3.5, 1.0) * 10.0
            if math.isfinite(lam_iar[idx]) and lam_iar[idx] > 4.0:
                score_val += min(math.log10(lam_iar[idx] / 3.0) / 1.5, 1.0) * 10.0
            if math.isfinite(s_dip[idx]) and s_dip[idx] > 3.5:
                score_val += min((s_dip[idx] - 3.5) / 6.5, 1.0) * 8.0
            raw_score = round(min(100.0, max(0.0, score_val)), 2)

        flagged = bool(is_blended[idx] or is_cosmetic[idx])
        final_score = round(min(raw_score * 0.20, 15.0), 2) if (demote_flagged_artifacts and flagged) else raw_score

        best_b_chi2 = max(
            [v for v in (b1_chi2[idx], b2_chi2[idx]) if math.isfinite(v)],
            default=float("nan"),
        )
        results[p["key"]] = DiscoverV2CandidateMetrics(
            source_id=sid,
            filter_name=series.filter_name,
            v2_score=final_score,
            raw_v2_score=raw_score,
            composite_z=comp_z,
            effective_point_noise=round(float(pt_noise_arr[idx]), 5) if math.isfinite(pt_noise_arr[idx]) else None,
            binned_chi2=round(float(best_b_chi2), 2) if math.isfinite(best_b_chi2) else None,
            binned_rms=round(float(b2_rms[idx]), 4) if math.isfinite(b2_rms[idx]) else None,
            ls_partial_f=round(float(ls1_f[idx]), 2) if math.isfinite(ls1_f[idx]) else None,
            ls_period_days=round(float(ls1_p[idx]), 5) if math.isfinite(ls1_p[idx]) else None,
            cubic_partial_f=round(float(cub_f[idx]), 2) if math.isfinite(cub_f[idx]) else None,
            stetson_j_eff=round(float(stet_l[idx]), 2) if math.isfinite(stet_l[idx]) else None,
            von_neumann_eff=round(float(1.0 / inv_eta[idx]), 3) if (math.isfinite(inv_eta[idx]) and inv_eta[idx] > 0) else None,
            conc_corr=round(float(conc_r_arr[idx]), 3) if math.isfinite(conc_r_arr[idx]) else None,
            is_blended=bool(is_blended[idx]),
            is_cosmetic_defect=bool(is_cosmetic[idx]),
            artifact_flags=tuple(artifact_flags),
            adu_tier=adu_tier,
            ls_multiharmonic_f=round(float(ls_mh_f[idx]), 2) if math.isfinite(ls_mh_f[idx]) else None,
            iar_persistence=round(float(lam_iar[idx]), 2) if math.isfinite(lam_iar[idx]) else None,
            single_dip_snr=round(float(s_dip[idx]), 2) if math.isfinite(s_dip[idx]) else None,
            red_noise_beta=round(float(beta_red[idx]), 3) if math.isfinite(beta_red[idx]) else None,
        )

    return results


score_discover_candidates_v3 = score_discover_candidates_v2
