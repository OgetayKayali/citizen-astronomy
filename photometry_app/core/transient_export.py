"""Long-form forced photometry, one CSV row per candidate and measured frame."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from photometry_app.core.transient import TransientSearchResult


def _text(value: str | None) -> str:
    value = value or ""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def export_transient_curves(result: TransientSearchResult, path: Path) -> int:
    frames = {frame.source_path: frame for frame in result.frame_results}
    fixed = any(frame.is_reference for frame in frames.values())
    count = 0
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "candidate", "ra_deg", "dec_deg", "filter", "change_snr", "confirmation_snr",
            "date_obs_utc", "relative_flux", "flux_error", "source_snr", "peak_detected",
            "exposure_s", "fwhm_px", "sky_noise", "relative_scale", "comparison_count",
            "gaia_offset_warning_arcsec", "file", "direct_change_snr", "difference_snr",
            "difference_flux", "difference_error", "reference_files_json", "subtraction_anchor",
            "subtraction_scale", "registration_dx_px", "registration_dy_px",
            "reference_role", "psf_model", "difference_reference_mode", "difference_psf_model",
            "difference_method", "joint_snr", "joint_science_files_json", "covariance_fit",
            "field_star_count", "field_psf", "field_scale", "field_scale_error", "field_matches",
            "field_calibration",
        ))
        for candidate in result.candidates:
            peaks = {d.source_path for d in candidate.detections if not d.is_difference}
            peak = candidate.difference
            for measurement in candidate.measurements:
                frame = frames[measurement.source_path]
                when = measurement.observation_time
                name = measurement.source_path.relative_to(result.root_path)
                event = peak if peak and peak.source_path == measurement.source_path else None
                writer.writerow((
                    candidate.candidate_id, candidate.ra_deg, candidate.dec_deg, _text(candidate.filter_name),
                    candidate.variability_snr, candidate.confirmation_snr,
                    when.isoformat() if when else "", measurement.flux, measurement.flux_uncertainty,
                    measurement.source_snr, int(measurement.source_path in peaks), frame.metadata.exposure_seconds,
                    frame.fwhm_px, frame.sky_noise, frame.relative_scale, frame.comparison_count,
                    frame.gaia_offset_arcsec, _text(str(name)),
                    candidate.direct_change_snr, event.snr if event else None,
                    event.flux if event else None, event.error if event else None,
                    json.dumps([str(p.relative_to(result.root_path)) for p in event.references]) if event else None,
                    _text(str(peak.anchor.relative_to(result.root_path))) if peak else None,
                    frame.subtraction_scale,
                    frame.registration_dx_px if frame.subtraction_scale else None,
                    frame.registration_dy_px if frame.subtraction_scale else None,
                    ("reference" if frame.is_reference else "science") if fixed else None,
                    ("spatial" if frame.spatial_psf else "global") if frame.subtraction_scale else None,
                    ("pre_event" if event.pre_event else "leave_one_out") if event else None,
                    ("local" if event.joint_fit else "spatial" if event.spatial_psf else "global") if event else None,
                    ("joint_host" if event.joint_fit else "matched") if event else None,
                    event.joint_snr if event and event.joint_snr else None,
                    json.dumps([str(p.relative_to(result.root_path)) for p in event.joint_science])
                    if event and event.joint_science else None,
                    int(event.covariance_fit) if event and event.joint_fit else None,
                    frame.field_star_count if frame.field_psf else None, frame.field_psf,
                    frame.field_scale, frame.field_scale_error,
                    frame.field_matches if frame.field_scale is not None else None,
                    int(event.field_calibration) if event and event.joint_fit else None,
                ))
                count += 1
    return count
