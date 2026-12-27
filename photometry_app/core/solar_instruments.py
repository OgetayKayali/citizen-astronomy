"""Unified 6-observatory solar/heliospheric FITS loader, WCS solver, and mask builder.

Supports:
  1. SOHO LASCO C2 & C3 (NRL Level 0.5 full 16-bit FITS)
  2. GOES-19 CCOR-1 (NOAA AWS S3 L2 full-res & L3 binned FITS)
  3. NASA PUNCH (SDAC L3 CNN NFI coronagraph & L2/L3 CTM/CAM wide-field mosaics)
  4. STEREO-A & STEREO-B SECCHI (COR2, HI1, HI2 L0 FITS)
  5. Parker Solar Probe WISPR (Inner & Outer L3 FITS)
  6. Solar Orbiter SoloHI (ESA SOAR L2 FITS detector tiles)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import math
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np

from photometry_app.core import solar_catalogs as cat


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    code: str
    observatory: str
    camera: str
    pixel_scale_arcsec: float
    r_inner_rsun: float         # Inner occulting disk mask in R_sun (0 if heliospheric imager)
    r_outer_rsun: float         # Outer usable circle in R_sun (0 if rectangular FOV)
    pylon_angle_deg: float | None  # Approximate occulter pylon angle (deg CCW from +X detector axis)
    pylon_half_width_deg: float
    border_px: int
    psf_fwhm_px: float
    dog_sigma_low: float
    dog_sigma_high: float
    min_speed_as_h: float       # Blind search min sky-plane speed (arcsec/h)
    max_speed_as_h: float       # Blind search max sky-plane speed (arcsec/h)
    curved_inner: bool          # Enable sub-window & radial gravity curvature refinement
    earth_vicinity: bool        # Can use geocentric/L1 SkyBoT code 500
    bin_default: int = 1        # Optional 2x2 binning for 4096x4096 mosaics


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "soho_c2": InstrumentSpec(
        code="soho_c2", observatory="SOHO", camera="LASCO-C2",
        pixel_scale_arcsec=11.9, r_inner_rsun=2.15, r_outer_rsun=7.5,
        pylon_angle_deg=-135.0, pylon_half_width_deg=9.0, border_px=14,
        psf_fwhm_px=2.3, dog_sigma_low=0.80, dog_sigma_high=2.6,
        min_speed_as_h=35.0, max_speed_as_h=1200.0,
        curved_inner=True, earth_vicinity=True,
    ),
    "soho_c3": InstrumentSpec(
        code="soho_c3", observatory="SOHO", camera="LASCO-C3",
        pixel_scale_arcsec=56.0, r_inner_rsun=4.2, r_outer_rsun=30.0,
        pylon_angle_deg=-135.0, pylon_half_width_deg=7.5, border_px=16,
        psf_fwhm_px=2.2, dog_sigma_low=0.80, dog_sigma_high=2.6,
        min_speed_as_h=60.0, max_speed_as_h=1400.0,
        curved_inner=False, earth_vicinity=True,
    ),
    "goes19_ccor1": InstrumentSpec(
        code="goes19_ccor1", observatory="GOES-19", camera="CCOR-1",
        pixel_scale_arcsec=19.33, r_inner_rsun=3.9, r_outer_rsun=18.5,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=20,
        psf_fwhm_px=2.4, dog_sigma_low=0.85, dog_sigma_high=2.8,
        min_speed_as_h=45.0, max_speed_as_h=1300.0,
        curved_inner=True, earth_vicinity=True,
    ),
    "goes19_ccor1_l3": InstrumentSpec(
        code="goes19_ccor1_l3", observatory="GOES-19", camera="CCOR-1-L3",
        pixel_scale_arcsec=38.66, r_inner_rsun=3.9, r_outer_rsun=18.5,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=12,
        psf_fwhm_px=2.1, dog_sigma_low=0.85, dog_sigma_high=3.8,
        min_speed_as_h=60.0, max_speed_as_h=1300.0,
        curved_inner=True, earth_vicinity=True,
    ),
    "punch_nfi": InstrumentSpec(
        code="punch_nfi", observatory="PUNCH", camera="NFI-L3",
        pixel_scale_arcsec=30.0, r_inner_rsun=6.2, r_outer_rsun=31.5,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=24,
        psf_fwhm_px=2.4, dog_sigma_low=0.85, dog_sigma_high=2.8,
        min_speed_as_h=55.0, max_speed_as_h=1400.0,
        curved_inner=False, earth_vicinity=True,
    ),
    "punch_ctm": InstrumentSpec(
        code="punch_ctm", observatory="PUNCH", camera="WFI+NFI-CTM",
        pixel_scale_arcsec=81.0, r_inner_rsun=6.5, r_outer_rsun=175.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=24,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=75.0, max_speed_as_h=1800.0,
        curved_inner=False, earth_vicinity=True, bin_default=2,
    ),
    "punch_cam": InstrumentSpec(
        code="punch_cam", observatory="PUNCH", camera="WFI+NFI-CAM",
        pixel_scale_arcsec=81.0, r_inner_rsun=6.5, r_outer_rsun=175.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=24,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=75.0, max_speed_as_h=1800.0,
        curved_inner=False, earth_vicinity=True, bin_default=2,
    ),
    "stereo_a_cor2": InstrumentSpec(
        code="stereo_a_cor2", observatory="STEREO-A", camera="SECCHI-COR2",
        pixel_scale_arcsec=14.7, r_inner_rsun=2.8, r_outer_rsun=14.8,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=16,
        psf_fwhm_px=2.3, dog_sigma_low=0.80, dog_sigma_high=2.6,
        min_speed_as_h=45.0, max_speed_as_h=1300.0,
        curved_inner=True, earth_vicinity=False,
    ),
    "stereo_b_cor2": InstrumentSpec(
        code="stereo_b_cor2", observatory="STEREO-B", camera="SECCHI-COR2",
        pixel_scale_arcsec=14.7, r_inner_rsun=2.8, r_outer_rsun=14.8,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=16,
        psf_fwhm_px=2.3, dog_sigma_low=0.80, dog_sigma_high=2.6,
        min_speed_as_h=45.0, max_speed_as_h=1300.0,
        curved_inner=True, earth_vicinity=False,
    ),
    "stereo_a_hi1": InstrumentSpec(
        code="stereo_a_hi1", observatory="STEREO-A", camera="SECCHI-HI1",
        pixel_scale_arcsec=71.84, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=20,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=45.0, max_speed_as_h=1200.0,
        curved_inner=False, earth_vicinity=False,
    ),
    "stereo_b_hi1": InstrumentSpec(
        code="stereo_b_hi1", observatory="STEREO-B", camera="SECCHI-HI1",
        pixel_scale_arcsec=71.84, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=20,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=45.0, max_speed_as_h=1200.0,
        curved_inner=False, earth_vicinity=False,
    ),
    "stereo_a_hi2": InstrumentSpec(
        code="stereo_a_hi2", observatory="STEREO-A", camera="SECCHI-HI2",
        pixel_scale_arcsec=140.0, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=24,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=60.0, max_speed_as_h=1600.0,
        curved_inner=False, earth_vicinity=False,
    ),
    "stereo_b_hi2": InstrumentSpec(
        code="stereo_b_hi2", observatory="STEREO-B", camera="SECCHI-HI2",
        pixel_scale_arcsec=140.0, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=24,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=60.0, max_speed_as_h=1600.0,
        curved_inner=False, earth_vicinity=False,
    ),
    "psp_wispr": InstrumentSpec(
        code="psp_wispr", observatory="PSP", camera="WISPR-L3",
        pixel_scale_arcsec=152.3, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=20,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=90.0, max_speed_as_h=3600.0,
        curved_inner=False, earth_vicinity=False,
    ),
    "solo_solohi": InstrumentSpec(
        code="solo_solohi", observatory="SolarOrbiter", camera="SoloHI-L2",
        pixel_scale_arcsec=74.2, r_inner_rsun=0.0, r_outer_rsun=0.0,
        pylon_angle_deg=None, pylon_half_width_deg=0.0, border_px=20,
        psf_fwhm_px=2.3, dog_sigma_low=0.9, dog_sigma_high=4.2,
        min_speed_as_h=60.0, max_speed_as_h=2400.0,
        curved_inner=False, earth_vicinity=False,
    ),
}

SUPPORTED_INSTRUMENTS = tuple(INSTRUMENTS.keys())


def _parse_datetime(hdr) -> tuple[datetime, float]:
    """Return exposure midpoint (UTC datetime, exptime_s) from standard solar FITS headers."""
    exp = float(hdr.get("EXPTIME", hdr.get("XPOSURE", 0.0)) or 0.0)
    if not math.isfinite(exp) or exp < 0.0:
        exp = 0.0
    date_avg = str(hdr.get("DATE-AVG", "") or "").strip()
    if date_avg and "T" in date_avg:
        dt = datetime.fromisoformat(date_avg.replace("Z", "+00:00").replace("/", "-"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC), exp
    date_obs = str(hdr.get("DATE-OBS", "") or "").strip()
    time_obs = str(hdr.get("TIME-OBS", "") or "").strip()
    if not date_obs:
        raise ValueError("Missing DATE-OBS in solar FITS header")
    date_norm = date_obs.replace("/", "-")
    if "T" in date_norm:
        iso = date_norm
    elif time_obs:
        iso = f"{date_norm}T{time_obs}"
    else:
        iso = f"{date_norm}T00:00:00"
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (dt + timedelta(seconds=0.5 * exp)).astimezone(UTC), exp


def _datetime_to_jd(dt: datetime) -> float:
    return 2440587.5 + dt.astimezone(UTC).timestamp() / 86400.0


def _build_soho_celestial_wcs(hdr, jd_utc: float, bin_factor: int = 1) -> tuple[WCS, dict[str, float]]:
    """Construct an exact ICRS TAN celestial WCS for SOHO LASCO C2/C3 Level 0.5 FITS.

    In LASCO FITS, (CRPIX1, CRPIX2) is the Sun center (1-based), CDELT1/2 are in arcsec/px,
    and CROTA2 is the CCW angle from detector +Y to Solar North (or Solar North to +Y
    depending on roll convention; verified empirically against bright stars).
    """
    sun = cat.sun_apparent_geometry(jd_utc, l1_offset=True)
    cdelt1_deg = abs(float(hdr.get("CDELT1", 11.9))) / 3600.0 * bin_factor
    cdelt2_deg = abs(float(hdr.get("CDELT2", cdelt1_deg * 3600.0 / bin_factor))) / 3600.0 * bin_factor
    crpix1 = (float(hdr.get("CRPIX1", float(hdr["NAXIS1"]) / 2.0)) - 0.5) / bin_factor + 0.5
    crpix2 = (float(hdr.get("CRPIX2", float(hdr["NAXIS2"]) / 2.0)) - 0.5) / bin_factor + 0.5
    crota2 = float(hdr.get("CROTA2", hdr.get("CROTA", 0.0)) or 0.0)
    # Solar North is at celestial PA = sun["p_angle_deg"] (East of Celestial North).
    # In LASCO L0.5, CROTA2 gives CCW spacecraft roll relative to Solar North,
    # so detector +Y sits at celestial PA = p_angle + crota2 (verified against stars).
    theta_deg = sun["p_angle_deg"] + crota2
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crpix = [crpix1, crpix2]
    w.wcs.crval = [sun["ra_deg"], sun["dec_deg"]]
    w.wcs.cdelt = [-cdelt1_deg, cdelt2_deg]
    w.wcs.pc = [[c, -s], [s, c]]
    w.wcs.radesys = "ICRS"
    w.wcs.equinox = 2000.0
    return w, sun


def _rebin_wcs(wcs: WCS, bin_factor: int) -> WCS:
    """Scale a 2D celestial WCS cleanly after integer block averaging."""
    if bin_factor <= 1:
        return wcs
    out = wcs.deepcopy()
    out.wcs.crpix = [(float(p) - 0.5) / bin_factor + 0.5 for p in out.wcs.crpix]
    if out.wcs.has_cd():
        out.wcs.cd = out.wcs.cd * float(bin_factor)
    else:
        out.wcs.cdelt = out.wcs.cdelt * float(bin_factor)
    return out


def _extract_celestial_wcs(hdr, instrument: str, jd_utc: float, bin_factor: int = 1) -> tuple[WCS, dict[str, float]]:
    """Return (celestial_WCS, sun_geom) for any supported solar observatory FITS header."""
    hae = None
    if all(k in hdr for k in ("HAEX_OBS", "HAEY_OBS", "HAEZ_OBS")):
        try:
            hae = [float(hdr["HAEX_OBS"]) / 1000.0, float(hdr["HAEY_OBS"]) / 1000.0, float(hdr["HAEZ_OBS"]) / 1000.0]
        except (TypeError, ValueError):
            hae = None
    l1 = instrument.startswith("soho_")
    sun = cat.sun_apparent_geometry(jd_utc, hae_xyz_km=hae, l1_offset=l1)
    if instrument.startswith("soho_") and "CTYPE1A" not in hdr:
        return _build_soho_celestial_wcs(hdr, jd_utc, bin_factor=bin_factor)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FITSFixedWarning)
        if "CTYPE1A" in hdr and str(hdr["CTYPE1A"]).upper().startswith("RA"):
            w = WCS(hdr, key="A").celestial
        elif str(hdr.get("CTYPE1", "")).upper().startswith("RA"):
            w = WCS(hdr).celestial
        else:
            # Fallback if a header lacks alternate WCS A
            return _build_soho_celestial_wcs(hdr, jd_utc, bin_factor=bin_factor)
    if w.pixel_n_dim != 2:
        raise ValueError(f"Expected 2D celestial WCS for {instrument}")
    return _rebin_wcs(w, bin_factor), sun


def _bin_image(data: np.ndarray, bin_factor: int) -> np.ndarray:
    """Cleanly average bin_factor x bin_factor blocks, preserving NaNs cleanly."""
    if bin_factor <= 1:
        return np.asarray(data, dtype=np.float32)
    h, w = data.shape
    nh, nw = (h // bin_factor) * bin_factor, (w // bin_factor) * bin_factor
    view = data[:nh, :nw].reshape(nh // bin_factor, bin_factor, nw // bin_factor, bin_factor)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out = np.nanmean(view, axis=(1, 3)).astype(np.float32)
    return out


def _sun_pixel_and_radius(hdr, wcs: WCS, sun: dict[str, float], scale_as: float, bin_factor: int) -> tuple[float, float, float]:
    """Return (sun_x, sun_y, rsun_px) in the (possibly binned) image pixel frame."""
    try:
        sx, sy = wcs.all_world2pix(sun["ra_deg"], sun["dec_deg"], 0)
        sx, sy = float(sx), float(sy)
        if not (math.isfinite(sx) and math.isfinite(sy)):
            raise ValueError("Non-finite Sun pixel")
    except Exception:
        # Fallback directly to helioprojective CRPIX when Sun lies far outside wide-field ZPN/AZP domain
        sx = (float(hdr.get("CRPIX1", 512.0)) - 1.0) / bin_factor
        sy = (float(hdr.get("CRPIX2", 512.0)) - 1.0) / bin_factor
    rsun_as = float(hdr.get("RSUN_OBS", sun["rsun_arcsec"]) or sun["rsun_arcsec"])
    rsun_px = max(1.0, rsun_as / max(1e-3, scale_as))
    return sx, sy, rsun_px


def build_static_mask(
    shape: tuple[int, int],
    spec: InstrumentSpec,
    sun_x: float,
    sun_y: float,
    rsun_px: float,
    data: np.ndarray,
) -> np.ndarray:
    """Return boolean mask where True means VALID/USABLE pixel."""
    h, w = shape
    valid = np.isfinite(data)
    # Exclude exact zeros (missing telemetry blocks, unmapped mosaic corners, PUNCH trefoil voids)
    valid &= (data != 0.0)
    # Border margin
    b = min(spec.border_px, min(h, w) // 8)
    if b > 0:
        valid[:b, :] = False
        valid[h - b:, :] = False
        valid[:, :b] = False
        valid[:, w - b:] = False
    if spec.r_inner_rsun > 0.0 or spec.r_outer_rsun > 0.0:
        yy, xx = np.mgrid[:h, :w]
        dx = xx - sun_x
        dy = yy - sun_y
        rad = np.hypot(dx, dy)
        if spec.r_inner_rsun > 0.0:
            valid &= rad >= spec.r_inner_rsun * rsun_px
        if spec.r_outer_rsun > 0.0:
            valid &= rad <= spec.r_outer_rsun * rsun_px
        if spec.pylon_angle_deg is not None and spec.pylon_half_width_deg > 0.0:
            ang = np.degrees(np.arctan2(dy, dx))
            diff = np.abs((ang - spec.pylon_angle_deg + 180.0) % 360.0 - 180.0)
            valid &= diff >= spec.pylon_half_width_deg
    return valid


class MixedSolarDimensions(ValueError):
    """The assigned images cannot be stacked on one detector grid."""


def frame_geometry(shape, spec, bin_factor=None):
    """Use the same effective dimensions for download checks and calibration."""
    bf = spec.bin_default if bin_factor is None else int(bin_factor)
    if bf > 1 and min(shape) // bf < 512:
        bf = 1
    return bf, tuple(n // bf for n in shape)


def read_solar_frame(
    path: Path | str,
    instrument: str,
    *,
    bin_factor: int | None = None,
) -> dict:
    """Read a single solar/heliospheric FITS frame into a uniform calibrated dictionary."""
    if instrument not in INSTRUMENTS:
        raise ValueError(f"Unsupported solar instrument: {instrument}")
    spec = INSTRUMENTS[instrument]
    p = Path(path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
        with fits.open(p, memmap=False) as hdus:
            hdu = next((h for h in hdus if h.is_image and h.data is not None and h.data.ndim == 2), None)
            if hdu is None:
                raise ValueError(f"No 2D image HDU found in {p.name}")
            hdr = hdu.header.copy()
            raw = np.asarray(hdu.data, dtype=np.float32)

    if raw.ndim != 2 or min(raw.shape) < 128:
        raise ValueError(f"Unexpected frame dimensions {raw.shape} for {instrument}")

    # Determine effective binning (never bin below 512 px)
    bf, _ = frame_geometry(raw.shape, spec, bin_factor)
    data = _bin_image(raw, bf)

    mid_dt, exp_s = _parse_datetime(hdr)
    mid_jd = _datetime_to_jd(mid_dt)
    wcs, sun = _extract_celestial_wcs(hdr, instrument, mid_jd, bin_factor=bf)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FITSFixedWarning)
        try:
            scales = proj_plane_pixel_scales(wcs) * 3600.0
            scale_as = float(np.mean(scales))
        except Exception:
            scale_as = spec.pixel_scale_arcsec * bf
    if not math.isfinite(scale_as) or scale_as <= 0.0:
        scale_as = spec.pixel_scale_arcsec * bf

    sun_x, sun_y, rsun_px = _sun_pixel_and_radius(hdr, wcs, sun, scale_as, bf)

    # Exposure-rate normalization for raw/L0/L0.5 coronagraphs where exposure time can vary
    if exp_s > 0.0 and instrument in ("soho_c2", "soho_c3", "stereo_a_cor2", "stereo_b_cor2"):
        data = data / np.float32(exp_s)

    valid = build_static_mask(data.shape, spec, sun_x, sun_y, rsun_px, data)

    hae_km = None
    if all(k in hdr for k in ("HAEX_OBS", "HAEY_OBS", "HAEZ_OBS")):
        try:
            hae_km = [float(hdr["HAEX_OBS"]) / 1000.0, float(hdr["HAEY_OBS"]) / 1000.0, float(hdr["HAEZ_OBS"]) / 1000.0]
        except (TypeError, ValueError):
            hae_km = None

    return {
        "instrument": instrument,
        "spec": spec,
        "data": data,
        "valid": valid,
        "wcs": wcs,
        "utc": mid_dt.isoformat(),
        "mid_jd": mid_jd,
        "exptime_s": exp_s,
        "scale_as": scale_as,
        "bin_factor": bf,
        "sun_x": sun_x,
        "sun_y": sun_y,
        "rsun_px": rsun_px,
        "sun_ra_deg": sun["ra_deg"],
        "sun_dec_deg": sun["dec_deg"],
        "sun_p_angle_deg": sun["p_angle_deg"],
        "dsun_km": sun["dsun_km"],
        "hae_km": hae_km,
        "hgln_deg": float(hdr.get("HGLN_OBS", 0.0) or 0.0),
        "hglt_deg": float(hdr.get("HGLT_OBS", 0.0) or 0.0),
        "shape": data.shape,
    }


def frame_center_radec(frame: dict) -> tuple[float, float]:
    h, w = frame["shape"]
    ra, dec = frame["wcs"].all_pix2world(w * 0.5, h * 0.5, 0)
    return float(ra) % 360.0, float(dec)


def pixel_to_solar_polar(frame: dict, x: float, y: float) -> tuple[float, float]:
    """Return (r_rsun, pa_deg_ccw_from_solar_north) for pixel (x, y).

    For wide-field heliospheric imagers where the Sun lies outside the tangent plane,
    uses exact spherical angular separation & bearing from the Sun's ICRS position.
    """
    ra_deg, dec_deg = frame["wcs"].all_pix2world(float(x), float(y), 0)
    ra_deg, dec_deg = float(ra_deg) % 360.0, float(dec_deg)
    sep_as = cat.sky_separation_arcsec(frame["sun_ra_deg"], frame["sun_dec_deg"], ra_deg, dec_deg)
    rsun_as = frame["rsun_px"] * frame["scale_as"]
    r_rsun = sep_as / max(1.0, rsun_as)
    # Celestial PA of object relative to Sun (East of Celestial North)
    ra0, dec0 = math.radians(frame["sun_ra_deg"]), math.radians(frame["sun_dec_deg"])
    ra1, dec1 = math.radians(ra_deg), math.radians(dec_deg)
    dra = ra1 - ra0
    y_pa = math.sin(dra) * math.cos(dec1)
    x_pa = math.cos(dec0) * math.sin(dec1) - math.sin(dec0) * math.cos(dec1) * math.cos(dra)
    cel_pa_deg = math.degrees(math.atan2(y_pa, x_pa)) % 360.0
    # Helioprojective PA (CCW from Solar North = East of Solar North)
    solar_pa_deg = (cel_pa_deg - frame["sun_p_angle_deg"]) % 360.0
    return r_rsun, solar_pa_deg


def sidereal_drift_velocity(frames: list[dict], x: float | None = None, y: float | None = None) -> tuple[float, float]:
    """Compute local sidereal background-star drift velocity (vx_px_s, vy_px_s) across the cube.

    Projects the fixed celestial sky coordinate at (x, y) in the reference mid-frame into
    every other frame via each frame's celestial WCS and fits a robust linear rate.
    """
    if len(frames) < 2:
        return 0.0, 0.0
    ref = frames[len(frames) // 2]
    h, w = ref["shape"]
    px0 = float(w * 0.5 if x is None else x)
    py0 = float(h * 0.5 if y is None else y)
    ra0, dec0 = ref["wcs"].all_pix2world(px0, py0, 0)
    ra0, dec0 = float(ra0) % 360.0, float(dec0)
    t_s = np.array([(f["mid_jd"] - ref["mid_jd"]) * 86400.0 for f in frames], dtype=float)
    xs, ys, ts = [], [], []
    for f, dt in zip(frames, t_s):
        try:
            xi, yi = f["wcs"].all_world2pix(ra0, dec0, 0)
            xi, yi = float(xi), float(yi)
            if math.isfinite(xi) and math.isfinite(yi):
                xs.append(xi)
                ys.append(yi)
                ts.append(dt)
        except Exception:
            continue
    if len(ts) < 2 or np.ptp(ts) <= 0.0:
        return 0.0, 0.0
    t_arr = np.asarray(ts, dtype=float)
    t_mean = t_arr.mean()
    denom = float(np.sum((t_arr - t_mean) ** 2))
    if denom <= 0.0:
        return 0.0, 0.0
    vx = float(np.sum((t_arr - t_mean) * (np.asarray(xs) - np.mean(xs))) / denom)
    vy = float(np.sum((t_arr - t_mean) * (np.asarray(ys) - np.mean(ys))) / denom)
    return vx, vy
