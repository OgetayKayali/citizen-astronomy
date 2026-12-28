from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import math

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np
from scipy.spatial import cKDTree

from photometry_app.core.catalogs import CatalogService, summarize_catalog_service_error
from photometry_app.core.image_io import read_header, read_header_and_shape, read_photometry_image_data
from photometry_app.core.local_wcs import recover_wcs_racing_available_solvers
from photometry_app.core.models import CatalogStar, FileScanResult, ObservationMetadata, SolvedField, WcsStatus
from photometry_app.core.scanner import inspect_fits_file, scan_fits_tree
from photometry_app.core.settings import AppSettings, resolve_astrometry_timeout_seconds
from photometry_app.core.transient_photometry import FrameProfile, detect_peaks, forced_photometry
from photometry_app.core.transient_scene import distinct_hosts, joint_peaks
from photometry_app.core.transient_subtraction import DifferencePeak, SubtractionResult, subtract
from photometry_app.core.wcs import celestial_wcs, extract_solved_field, infer_astrometry_solve_hints, validate_wcs
from photometry_app.core.wcs_sanity import (
    EmbeddedWcsPolicy,
    apply_embedded_wcs_policy,
    options_from_settings,
    resolve_embedded_wcs_with_sanity,
)


_TRANSIENT_ASTROMETRY_CACHE_NAME = "transient-wcs"
_DEFAULT_DETECTION_SIGMA = 5.0
_DEFAULT_DETECTION_FWHM = 3.0
_DEFAULT_GROUPING_RADIUS_ARCSEC = 2.5
_DEFAULT_CATALOG_MATCH_RADIUS_ARCSEC = 2.5
_DEFAULT_EDGE_MARGIN_PX = 6
_DEFAULT_EDGE_MARGIN_FRACTION = 0.0
_DEFAULT_GAIA_VETO_MAGNITUDE_LIMIT = 18.0
_DEFAULT_MAX_FRAME_DETECTIONS = 25_000
_DEFAULT_MAX_CANDIDATE_COUNT = 500


@dataclass(slots=True)
class TransientFrameResult:
    source_path: Path
    metadata: ObservationMetadata
    status: WcsStatus
    solved_field: SolvedField | None
    wcs_path: Path | None
    solved_via_astrometry: bool = False
    reasons: list[str] = field(default_factory=list)
    fwhm_px: float | None = None
    sky_noise: float | None = None
    relative_scale: float | None = None
    comparison_count: int = 0
    gaia_offset_arcsec: float | None = None
    subtraction_scale: float | None = None
    registration_dx_px: float = 0.
    registration_dy_px: float = 0.
    spatial_psf: bool = False
    is_reference: bool = False
    field_star_count: int = 0
    field_psf: str | None = None
    field_scale: float | None = None
    field_scale_error: float | None = None
    field_matches: int = 0


@dataclass(frozen=True, slots=True)
class TransientMeasurement:
    """Forced flux in reference-frame units, including non-detections."""

    source_path: Path
    observation_time: datetime | None
    flux: float
    flux_uncertainty: float
    snr: float
    source_snr: float = 0.


@dataclass(slots=True)
class TransientSourceDetection:
    source_path: Path
    observation_time: datetime | None
    x: float
    y: float
    ra_deg: float
    dec_deg: float
    snr: float
    flux: float
    peak_value: float
    nearest_catalog_name: str | None = None
    nearest_catalog_separation_arcsec: float | None = None
    is_difference: bool = False


@dataclass(slots=True)
class TransientCandidate:
    candidate_id: str
    ra_deg: float
    dec_deg: float
    frame_count: int
    detection_count: int
    first_observation: datetime | None
    last_observation: datetime | None
    median_snr: float
    max_snr: float
    nearest_catalog_name: str | None
    nearest_catalog_separation_arcsec: float | None
    detections: tuple[TransientSourceDetection, ...]
    summary_text: str
    variability_snr: float = 0.0
    flux_ratio: float = 0.0
    blink_paths: tuple[Path, ...] = ()
    measurements: tuple[TransientMeasurement, ...] = ()
    filter_name: str | None = None
    confirmation_snr: float = 0.
    difference: DifferencePeak | None = None
    direct_change_snr: float = 0.


@dataclass(slots=True)
class TransientSearchResult:
    root_path: Path
    frame_results: tuple[TransientFrameResult, ...]
    total_files: int
    solved_frame_count: int
    astrometry_solved_count: int
    detected_source_count: int
    catalog_star_count: int
    candidates: tuple[TransientCandidate, ...]
    notes: tuple[str, ...]
    report_text: str


@dataclass(slots=True)
class _DetectionGroup:
    detections: list[TransientSourceDetection]
    difference: DifferencePeak | None = None
    counterpart: int | None = None

    def center(self) -> tuple[float, float]:
        if self.difference is not None:
            return self.difference.ra_deg, self.difference.dec_deg
        return _mean_sky_position(self.detections)


@dataclass(slots=True)
class _FrameMeasurementContext:
    frame_result: TransientFrameResult
    wcs: WCS
    profile: FrameProfile
    margin: int
    data: np.ndarray | None


def search_transients_in_folder(
    root_path: Path,
    settings: AppSettings,
    *,
    min_frame_count: int = 2,
    detection_sigma: float = _DEFAULT_DETECTION_SIGMA,
    detection_fwhm: float = _DEFAULT_DETECTION_FWHM,
    grouping_radius_arcsec: float = _DEFAULT_GROUPING_RADIUS_ARCSEC,
    catalog_match_radius_arcsec: float = _DEFAULT_CATALOG_MATCH_RADIUS_ARCSEC,
    edge_margin_px: int = _DEFAULT_EDGE_MARGIN_PX,
    edge_margin_fraction: float = _DEFAULT_EDGE_MARGIN_FRACTION,
    gaia_veto_magnitude_limit: float = _DEFAULT_GAIA_VETO_MAGNITUDE_LIMIT,
    max_frame_detections: int = _DEFAULT_MAX_FRAME_DETECTIONS,
    max_candidate_count: int = _DEFAULT_MAX_CANDIDATE_COUNT,
    use_subtraction: bool = True,
    spatial_psf: bool = True,
    reference_frame_count: int = 0,
    joint_fit: bool = True,
    covariance_fit: bool = True,
    field_calibration: bool = True,
    field_photometry: bool = True,
    image_paths: Sequence[Path] | None = None,
    catalog_service: CatalogService | None = None,
    astrometry_client_factory: Callable[[str], object] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> TransientSearchResult:
    """Reserve the first N dated exposures per filter or use leave-one-out at zero.

    With covariance fitting, field_calibration uses comparison stars across
    the image. Set field_photometry=False to keep the independent stellar
    profile but use the host annulus for relative brightness.

    image_paths searches exactly those images, wherever they are, instead of
    scanning root_path. root_path then only labels the result.
    """
    if reference_frame_count and (not use_subtraction or not 2 <= reference_frame_count <= 32
                                  or int(reference_frame_count) != reference_frame_count):
        raise ValueError("A pre-event stack needs subtraction and 2 to 32 reference frames.")
    reference_frame_count = int(reference_frame_count)
    root_path = Path(root_path).expanduser()
    notes: list[str] = []
    min_frame_count = max(2, int(min_frame_count))
    detection_sigma = max(0.5, float(detection_sigma))
    detection_fwhm = max(0.8, float(detection_fwhm))
    grouping_radius_arcsec = max(0.1, float(grouping_radius_arcsec))
    catalog_match_radius_arcsec = max(0.1, float(catalog_match_radius_arcsec))
    edge_margin_px = max(0, int(edge_margin_px))
    edge_margin_fraction = max(0.0, min(0.45, float(edge_margin_fraction)))
    gaia_veto_magnitude_limit = max(-5.0, min(30.0, float(gaia_veto_magnitude_limit)))
    max_frame_detections = max(100, int(max_frame_detections))
    max_candidate_count = max(1, int(max_candidate_count))

    if image_paths is None:
        _emit(progress_callback, f"Scanning {root_path} for supported image files.")
        scan_report = scan_fits_tree(root_path, observation_timezone=settings.observation_timezone)
        files = [file_result for summary in scan_report.object_summaries for file_result in summary.files]
    else:
        _emit(progress_callback, f"Reading {len(image_paths)} selected images.")
        files = []
        for path in dict.fromkeys(Path(item) for item in image_paths):
            _raise_if_cancelled(cancel_callback)
            files.append(inspect_fits_file(path, path.parent.name, observation_timezone=settings.observation_timezone))
    files.sort(key=_file_sort_key)
    if not files:
        notes.append("No supported images were found in the selected folder.")
        return _build_result(root_path, (), 0, 0, 0, 0, 0, (), notes)

    resolved_catalog_service = catalog_service or CatalogService(settings.cache_dir / "catalogs")
    wcs_policies: dict[tuple[object, ...], EmbeddedWcsPolicy] = {}
    wcs_policy_skip_counts: dict[tuple[object, ...], int] = {}
    frame_results: list[TransientFrameResult] = []
    for index, file_result in enumerate(files, start=1):
        _raise_if_cancelled(cancel_callback)
        _emit(progress_callback, f"[WCS {index}/{len(files)}] Checking {file_result.path.name}.")
        frame_result = _resolve_frame_wcs(
            file_result,
            settings,
            catalog_service=resolved_catalog_service,
            wcs_policies=wcs_policies,
            wcs_policy_skip_counts=wcs_policy_skip_counts,
            astrometry_client_factory=astrometry_client_factory,
            progress_callback=progress_callback,
        )
        frame_results.append(frame_result)
        if frame_result.solved_field is None:
            reason = frame_result.reasons[0] if frame_result.reasons else "No usable WCS was available."
            notes.append(f"Skipped {file_result.path.name}: {reason}")

    solved_frames = [frame_result for frame_result in frame_results if frame_result.solved_field is not None]
    astrometry_solved_count = sum(frame.solved_via_astrometry for frame in solved_frames)
    if len(solved_frames) < min_frame_count:
        notes.append(
            f"Transient search needs at least {min_frame_count} solved frame(s); only {len(solved_frames)} were ready."
        )
        return _build_result(root_path, tuple(frame_results), len(files), len(solved_frames), astrometry_solved_count, 0, 0, (), notes)

    by_filter: dict[str, list[TransientFrameResult]] = {}
    for frame in solved_frames:
        by_filter.setdefault((frame.metadata.filter_name or "").strip(), []).append(frame)
    if len(by_filter) > 1:
        notes.append(f"Comparing {len(by_filter)} filters separately, including any unlabelled frames.")
    if all(len(frames) < min_frame_count for frames in by_filter.values()):
        notes.append(f"No single filter has {min_frame_count} solved frames.")
        return _build_result(root_path, tuple(frame_results), len(files), len(solved_frames),
                             astrometry_solved_count, 0, 0, (), notes)

    _raise_if_cancelled(cancel_callback)
    sequence_field = _combined_solved_field(solved_frames)
    gaia_stars = _query_gaia_veto_stars(
        resolved_catalog_service,
        sequence_field,
        gaia_veto_magnitude_limit,
        notes,
        progress_callback,
    )
    candidates: list[TransientCandidate] = []
    detected_count = 0
    for band, frames in by_filter.items():
        if len(frames) < min_frame_count:
            notes.append(f"Skipped {band or 'unlabelled'} with only {len(frames)} frame(s).")
            continue
        if reference_frame_count:
            # Reserve by original acquisition order, before any solve/read/PSF
            # failures. A failed reference must never promote a science visit.
            inventory = [f for f in frame_results if (f.metadata.filter_name or "").strip() == band]
            times = [_coerce_utc(f.metadata.date_obs) for f in inventory]
            label = band or "unlabelled"
            if None in times or len(set(times)) != len(times):
                notes.append(f"Skipped {label}. A fixed stack requires distinct DATE-OBS times for every image.")
                continue
            if len(inventory) <= reference_frame_count:
                notes.append(f"Skipped {label}. No later visit after {reference_frame_count} reference images.")
                continue
            inventory.sort(key=lambda f: _coerce_utc(f.metadata.date_obs))
            for f in inventory[:reference_frame_count]:
                f.is_reference = True
            notes.append(f"{label} pre-event stack reserved {reference_frame_count} exposures through "
                         f"{_coerce_utc(inventory[reference_frame_count-1].metadata.date_obs).isoformat()}.")
        contexts = []
        detections = []
        retained_bytes = 0
        for index, frame in enumerate(frames, start=1):
            _raise_if_cancelled(cancel_callback)
            _emit(progress_callback, f"[Transient {index}/{len(frames)}] Detecting point sources in {frame.source_path.name}.")
            try:
                assert frame.wcs_path is not None
                header = read_header(frame.source_path)
                wcs = celestial_wcs(header if frame.wcs_path == frame.source_path else read_header(frame.wcs_path))
                data = _read_mono(frame.source_path)
                margin = max(edge_margin_px, round(min(data.shape) * edge_margin_fraction))
                profile, peaks = detect_peaks(
                    data, header=header, fallback_fwhm=detection_fwhm, threshold=detection_sigma,
                    margin=margin, limit=max_frame_detections,
                )
                sources = _project_peaks(frame, wcs, peaks, gaia_stars)
            except Exception as exc:
                notes.append(f"Skipped measurement for {frame.source_path.name} ({exc}).")
                continue
            frame.fwhm_px = profile.fwhm
            frame.sky_noise = profile.noise
            if frame.gaia_offset_arcsec is not None:
                notes.append(
                    f"Check WCS for {frame.source_path.name}. Bright peaks show a systematic "
                    f"{frame.gaia_offset_arcsec:.2f} arcsec offset from Gaia. Positions are unchanged."
                )
            # For large sequences reload one image at a time during forced photometry.
            keep = retained_bytes + data.nbytes <= 512 * 1024**2
            contexts.append(_FrameMeasurementContext(frame, wcs, profile, margin, data if keep else None))
            if keep:
                retained_bytes += data.nbytes
            del data
            detections.extend(sources)
            _emit(progress_callback, f"{len(sources)} peaks, FWHM {profile.fwhm:.2f} px.")
        detected_count += len(detections)
        if len(contexts) < min_frame_count:
            continue
        n_ref = sum(c.frame_result.is_reference for c in contexts)
        if not detections and not (joint_fit and n_ref >= 3):
            continue
        if reference_frame_count and (n_ref < 2 or n_ref == len(contexts)):
            notes.append(f"Skipped {band or 'unlabelled'}. Need two usable references and a later visit.")
            continue
        _raise_if_cancelled(cancel_callback)
        widths = [c.profile.fwhm * 3600 * c.wcs.proj_plane_pixel_scales()[0].value for c in contexts]
        radius = min(grouping_radius_arcsec, .85 * float(np.median(widths)))
        groups = _group_detections(detections, grouping_radius_arcsec=radius) if detections else []
        result = None
        if use_subtraction:
            direct_sky = SkyCoord([g.center() for g in groups], unit="deg") if groups else SkyCoord([], [], unit="deg")
            _emit(progress_callback, "Registering stars and measuring same-filter PSFs.")
            try:
                result = subtract(
                    contexts, detections, direct_sky,
                    load=lambda c: c.data if c.data is not None else _read_mono(c.frame_result.source_path),
                    check=lambda: _raise_if_cancelled(cancel_callback),
                    progress=lambda msg: _emit(progress_callback, msg),
                    # Keep extra residuals for the coverage and blend tests
                    # while bounding stamp memory in pathological fields.
                    threshold=detection_sigma, spatial=spatial_psf, check_impulses=joint_fit and n_ref >= 3,
                    limit=min(max_frame_detections, max(2000, 8 * max_candidate_count)),
                )
            except (ValueError, OSError, ArithmeticError) as exc:
                notes.append(f"Registration failed ({exc}). Using direct measurements.")
                result = None
            if result is not None:
                for i, registration in result.registrations.items():
                    frame = contexts[i].frame_result
                    frame.subtraction_scale = registration.scale
                    frame.spatial_psf = registration.field is not None
                    frame.registration_dx_px, frame.registration_dy_px = map(float, registration.offset)
                if spatial_psf:
                    varying = sum(c.frame_result.spatial_psf for c in contexts)
                    notes.append(f"Spatial PSF fit on {varying}/{len(result.registrations)} registered frames. "
                                 "Other registered frames use a constant stellar profile.")
                if n_ref:
                    notes.append(f"Pre-event reference uses up to {result.reference_frames} of "
                                 f"{n_ref} usable earlier visits. Only later visits are searched.")
                notes.append(f"PSF subtraction used {result.frames}/{len(contexts)} {band or 'unlabelled'} "
                             f"frames on {result.anchor.name}, with {len(result.peaks)} residual peaks.")
            else:
                notes.append(f"No reliable matched reference for {band or 'unlabelled'}. Using direct photometry.")
            peaks = list(result.peaks) if result else []
            if joint_fit and n_ref >= 3:
                _emit(progress_callback, "Fitting local galaxy light and point sources.")
                host_peaks, count = joint_peaks(
                    contexts, n_ref, detections, threshold=detection_sigma, covariance=covariance_fit,
                    notes=notes, spatial=spatial_psf, field_calibration=field_calibration and covariance_fit,
                    field_photometry=field_photometry,
                    load=lambda c: c.data if c.data is not None else _read_mono(c.frame_result.source_path),
                    check=lambda: _raise_if_cancelled(cancel_callback),
                    progress=lambda msg: _emit(progress_callback, msg),
                )
                unique = distinct_hosts(host_peaks, peaks)
                peaks.extend(unique)
                if count:
                    notes.append(f"Joint fit used {count} local scenes in {band or 'unlabelled'}. "
                                 f"Added {len(unique)} distinct positive residuals.")
                else:
                    notes.append(f"No suitable local host for a joint fit in {band or 'unlabelled'}.")
            _attach_residuals(groups, direct_sky, peaks, contexts, gaia_stars)
        if not groups:
            continue
        _emit(progress_callback, f"Measuring {len(groups)} fixed sky positions in {band or 'unlabelled'} frames.")
        found = _measure_groups(
            groups, contexts, min_frame_count=min_frame_count, detection_sigma=detection_sigma,
            catalog_match_radius_arcsec=catalog_match_radius_arcsec, notes=notes,
            progress_callback=progress_callback, cancel_callback=cancel_callback,
            subtraction=result,
        )
        notes.append(f"{band or 'Unlabelled'} retained {len(found)} of {len(groups)} sky positions.")
        candidates.extend(found)

    _raise_if_cancelled(cancel_callback)
    candidates.sort(key=lambda c: (-c.variability_snr, -c.flux_ratio, -c.max_snr))
    for index, candidate in enumerate(candidates, start=1):
        candidate.candidate_id = f"TF-{index:03d}"
        candidate.summary_text = f"{candidate.candidate_id}: {candidate.summary_text}"
    catalog_star_count = len({(star.catalog, star.source_id) for star in gaia_stars})
    if not candidates:
        notes.append("No variable point-source candidates were found across the solved frame sequence.")
    elif len(candidates) > max_candidate_count:
        notes.append(
            f"Candidate list capped at the strongest {max_candidate_count} object(s); "
            f"{len(candidates)} variable source group(s) were found before capping."
        )
        candidates = candidates[:max_candidate_count]

    return _build_result(
        root_path,
        tuple(frame_results),
        len(files),
        len(solved_frames),
        astrometry_solved_count,
        detected_count,
        catalog_star_count,
        tuple(candidates),
        notes,
    )


def _embedded_wcs_policy_signature(
    header: Header,
    width: int | None,
    height: int | None,
) -> tuple[object, ...]:
    creator = str(header.get("SWCREATE") or header.get("CREATOR") or header.get("ORIGIN") or "").strip().casefold()
    instrument = str(header.get("INSTRUME") or header.get("TELESCOP") or "").strip().casefold()
    has_cd = any(key in header for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"))
    has_pc = any(key in header for key in ("PC1_1", "PC1_2", "PC2_1", "PC2_2"))
    has_cdelt = "CDELT1" in header and "CDELT2" in header
    has_crota = "CROTA1" in header or "CROTA2" in header
    has_ccvals = "CCVALS1" in header and "CCVALS2" in header
    return (
        creator,
        instrument,
        int(width or 0),
        int(height or 0),
        has_cd,
        has_pc,
        has_cdelt,
        has_crota,
        has_ccvals,
    )


_MAX_SPARSE_WCS_SANITY_PROBES = 3


def _should_cache_embedded_wcs_policy(reasons: list[str]) -> bool:
    for reason in reasons:
        lower = str(reason).casefold()
        if "could not find enough unsaturated, measurable image stars" in lower or "could not detect image stars" in lower:
            return False
    return True


def _resolve_frame_wcs(
    file_result: FileScanResult,
    settings: AppSettings,
    *,
    catalog_service: CatalogService | None = None,
    wcs_policies: dict[tuple[object, ...], EmbeddedWcsPolicy] | None = None,
    wcs_policy_skip_counts: dict[tuple[object, ...], int] | None = None,
    astrometry_client_factory: Callable[[str], object] | None,
    progress_callback: Callable[[str], None] | None,
) -> TransientFrameResult:
    if file_result.wcs_status == WcsStatus.INVALID:
        return TransientFrameResult(
            source_path=file_result.path,
            metadata=file_result.metadata,
            status=WcsStatus.INVALID,
            solved_field=None,
            wcs_path=None,
            reasons=list(file_result.reasons),
        )

    try:
        header, width, height = read_header_and_shape(file_result.path)
    except Exception as exc:
        return TransientFrameResult(
            source_path=file_result.path,
            metadata=file_result.metadata,
            status=WcsStatus.INVALID,
            solved_field=None,
            wcs_path=None,
            reasons=[f"Failed to read image header: {exc}"],
        )

    valid, reasons = validate_wcs(header, file_result.path)
    if valid:
        sanity_options = options_from_settings(settings)
        sanity_cache_dir = settings.cache_dir / _TRANSIENT_ASTROMETRY_CACHE_NAME / "wcs-sanity"
        if not sanity_options.enabled:
            solved_field = extract_solved_field(header, width, height, file_result.path)
            if solved_field is not None:
                _emit(progress_callback, f"Embedded WCS is usable for {file_result.path.name}.")
                return TransientFrameResult(
                    source_path=file_result.path,
                    metadata=file_result.metadata,
                    status=WcsStatus.SOLVED,
                    solved_field=solved_field,
                    wcs_path=solved_field.wcs_path,
                    reasons=reasons,
                )
        else:
            signature = _embedded_wcs_policy_signature(header, width, height)
            cached_policy = wcs_policies.get(signature) if wcs_policies is not None else None
            if cached_policy is None:
                resolution = resolve_embedded_wcs_with_sanity(
                    file_result.path,
                    header,
                    width,
                    height,
                    cache_dir=sanity_cache_dir,
                    options=sanity_options,
                    catalog_service=catalog_service,
                    progress_callback=progress_callback,
                )
                should_cache = _should_cache_embedded_wcs_policy(resolution.reasons)
                if not should_cache and wcs_policy_skip_counts is not None:
                    skip_count = wcs_policy_skip_counts.get(signature, 0) + 1
                    wcs_policy_skip_counts[signature] = skip_count
                    should_cache = skip_count >= _MAX_SPARSE_WCS_SANITY_PROBES
                if wcs_policies is not None and should_cache:
                    if resolution.accepted and resolution.repaired:
                        mode = "ccvals_repair"
                    elif resolution.accepted:
                        mode = "accept"
                    else:
                        mode = "resolve"
                    wcs_policies[signature] = EmbeddedWcsPolicy(mode=mode, reasons=list(resolution.reasons))
            else:
                resolution = apply_embedded_wcs_policy(
                    file_result.path,
                    header,
                    width,
                    height,
                    policy=cached_policy,
                    cache_dir=sanity_cache_dir,
                    max_disagreement_pixels=sanity_options.ccvals_max_disagreement_pixels,
                )
            reasons = list(resolution.reasons)
            if resolution.accepted and resolution.solved_field is not None:
                status_text = (
                    f"Embedded WCS repaired via CCVALS for {file_result.path.name}."
                    if resolution.repaired
                    else f"Embedded WCS is usable for {file_result.path.name}."
                )
                _emit(progress_callback, status_text)
                return TransientFrameResult(
                    source_path=file_result.path,
                    metadata=file_result.metadata,
                    status=WcsStatus.SOLVED,
                    solved_field=resolution.solved_field,
                    wcs_path=resolution.solved_field.wcs_path,
                    reasons=reasons,
                )

    hints = infer_astrometry_solve_hints(header, width, height, file_result.path)
    recovered = recover_wcs_racing_available_solvers(
        file_result.path,
        settings.cache_dir / _TRANSIENT_ASTROMETRY_CACHE_NAME,
        api_key=str(settings.astrometry_api_key or "").strip(),
        hints=hints,
        timeout_seconds=resolve_astrometry_timeout_seconds(settings),
        progress_callback=progress_callback,
        astrometry_client_factory=astrometry_client_factory,
        catalog_service=catalog_service,
    )
    solved_field = recovered.solved_field
    if solved_field is None:
        return TransientFrameResult(
            source_path=file_result.path,
            metadata=file_result.metadata,
            status=recovered.status,
            solved_field=None,
            wcs_path=None,
            reasons=[*reasons, *recovered.reasons],
        )

    solved_via_astrometry = any("astrometry.net" in reason.casefold() for reason in recovered.reasons)
    method = "astrometry.net" if solved_via_astrometry else "metadata-seeded Gaia matching"
    _emit(
        progress_callback,
        f"Solved {file_result.path.name} via {method}; solved FITS saved to {solved_field.wcs_path}.",
    )
    return TransientFrameResult(
        source_path=file_result.path,
        metadata=file_result.metadata,
        status=WcsStatus.SOLVED,
        solved_field=solved_field,
        wcs_path=solved_field.wcs_path,
        solved_via_astrometry=solved_via_astrometry,
        reasons=[*reasons, *recovered.reasons],
    )


def _query_gaia_veto_stars(
    catalog_service: CatalogService,
    solved_field: SolvedField,
    magnitude_limit: float,
    notes: list[str],
    progress_callback: Callable[[str], None] | None,
) -> list[CatalogStar]:
    try:
        limited_query = getattr(catalog_service, "query_gaia_stars_limited", None)
        if callable(limited_query):
            return limited_query(solved_field, magnitude_limit, progress_callback=progress_callback)
        return catalog_service.query_gaia_stars(solved_field, progress_callback=progress_callback)
    except Exception as exc:
        message = f"Gaia lookup unavailable for this field: {summarize_catalog_service_error(exc)}"
        notes.append(message)
        _emit(progress_callback, message)
        return []


def _combined_solved_field(frame_results: list[TransientFrameResult]) -> SolvedField:
    solved_fields = [frame.solved_field for frame in frame_results if frame.solved_field is not None]
    if not solved_fields:
        raise ValueError("No solved frame is available for the transient sequence.")
    center_ra_deg, center_dec_deg = _mean_solved_field_center(solved_fields)
    center_coord = SkyCoord(center_ra_deg * u.deg, center_dec_deg * u.deg)
    radius_deg = max(
        float(center_coord.separation(SkyCoord(field.center_ra_deg * u.deg, field.center_dec_deg * u.deg)).deg) + float(field.radius_deg)
        for field in solved_fields
    )
    reference_field = solved_fields[0]
    return SolvedField(
        center_ra_deg=center_ra_deg,
        center_dec_deg=center_dec_deg,
        radius_deg=radius_deg,
        width=reference_field.width,
        height=reference_field.height,
        wcs_path=reference_field.wcs_path,
    )


def _mean_solved_field_center(solved_fields: list[SolvedField]) -> tuple[float, float]:
    pseudo_detections = [
        TransientSourceDetection(
            source_path=field.wcs_path,
            observation_time=None,
            x=0.0,
            y=0.0,
            ra_deg=field.center_ra_deg,
            dec_deg=field.center_dec_deg,
            snr=0.0,
            flux=0.0,
            peak_value=0.0,
        )
        for field in solved_fields
    ]
    return _mean_sky_position(pseudo_detections)


def _read_mono(path: Path) -> np.ndarray:
    data = read_photometry_image_data(path, dtype=np.float32)
    if data.ndim == 3:
        if data.shape[0] in {1, 3} and data.shape[-1] not in {1, 3}:
            data = np.moveaxis(data, 0, -1)
        data = np.nanmean(data, axis=-1)
    if data.ndim != 2:
        raise ValueError("Expected a single image plane or a colour image.")
    return data


def _gaia_offset_warning(sky: SkyCoord, matched: SkyCoord, indices: np.ndarray,
                         distances: np.ndarray, snr: np.ndarray) -> float | None:
    """Flag a coherent translation only. Never shift a WCS or change the search."""
    # Peaks arrive strongest first. Count each nearby reference at most once.
    close = np.flatnonzero((distances <= 8.) & (snr >= 15.))
    _, first = np.unique(indices[close], return_index=True)
    if len(first) < 12:
        return None
    keep = close[first]
    source_coords = SkyCoord(sky[keep].icrs.ra, sky[keep].icrs.dec, frame="icrs")
    matched_coords = SkyCoord(matched[keep].icrs.ra, matched[keep].icrs.dec, frame="icrs")
    east, north = source_coords.spherical_offsets_to(matched_coords)
    offsets = np.column_stack((east.arcsec, north.arcsec))
    center = np.median(offsets, axis=0)
    distance = float(np.linalg.norm(center))
    spread = np.median(np.linalg.norm(offsets - center, axis=1))
    return distance if distance > max(1., 3*spread) else None


def _project_peaks(frame: TransientFrameResult, wcs: WCS, peaks: np.ndarray,
                   stars: list[CatalogStar]) -> list[TransientSourceDetection]:
    if not len(peaks):
        return []
    raw_sky = wcs.pixel_to_world(peaks[:, 0], peaks[:, 1]).icrs
    valid = np.isfinite(raw_sky.ra.deg) & np.isfinite(raw_sky.dec.deg)
    ra = np.asarray(raw_sky.ra.deg[valid], dtype=float)
    dec = np.asarray(raw_sky.dec.deg[valid], dtype=float)
    sky = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
    catalog = _catalog_coordinates(stars)
    names: list[str | None] = [None] * len(sky)
    distances: list[float | None] = [None] * len(sky)
    if catalog is not None and len(sky):
        indices, separation, _ = sky.match_to_catalog_sky(catalog)
        names = [stars[i].name or stars[i].source_id for i in indices]
        distances = separation.arcsec.tolist()
        frame.gaia_offset_arcsec = _gaia_offset_warning(
            sky, catalog[indices], indices, separation.arcsec, peaks[valid, 2],
        )
    return [
        TransientSourceDetection(
            frame.source_path, _coerce_utc(frame.metadata.date_obs),
            float(x), float(y), float(ra[i]), float(dec[i]), float(snr), float(flux),
            float(peak), names[i], distances[i],
        )
        for i, (x, y, snr, flux, peak) in enumerate(peaks[valid])
    ]


def _group_detections(
    detections: list[TransientSourceDetection], *, grouping_radius_arcsec: float,
) -> list[_DetectionGroup]:
    # Anchor at the strongest remaining peak. Connected components can join an
    # entire trail through a chain of near neighbours and scale poorly in time.
    sky = SkyCoord([d.ra_deg for d in detections], [d.dec_deg for d in detections], unit="deg")
    xyz = sky.cartesian.xyz.value.T
    tree = cKDTree(xyz)
    chord = 2 * math.sin(math.radians(grouping_radius_arcsec / 3600) / 2)
    assigned = np.zeros(len(detections), dtype=bool)
    groups = []
    for i in sorted(range(len(detections)), key=lambda i: -detections[i].snr):
        if assigned[i]:
            continue
        by_path = {}
        for j in tree.query_ball_point(xyz[i], chord):
            if assigned[j]:
                continue
            assigned[j] = True
            d = detections[j]
            if d.source_path not in by_path or d.snr > by_path[d.source_path].snr:
                by_path[d.source_path] = d
        groups.append(_DetectionGroup(sorted(by_path.values(), key=_detection_sort_key)))
    return groups


def _attach_residuals(groups: list[_DetectionGroup], direct_sky: SkyCoord, peaks: list[DifferencePeak],
                      contexts: list[_FrameMeasurementContext], stars: list[CatalogStar]) -> None:
    """Seed positions on extended hosts even when no native peak was detected."""
    if not peaks:
        return
    sky = SkyCoord([p.ra_deg for p in peaks], [p.dec_deg for p in peaks], unit="deg")
    if len(direct_sky):
        nearest, separation, _ = sky.match_to_catalog_sky(direct_sky)
    catalog = _catalog_coordinates(stars)
    if catalog is not None:
        star_indices, distances, _ = sky.match_to_catalog_sky(catalog)
    by_path = {c.frame_result.source_path: c for c in contexts}
    for index, peak in enumerate(peaks):
        # Keep the original groups intact for ensemble calibration and for
        # direct recovery if this residual fails the coverage checks.
        group = _DetectionGroup([], difference=peak)
        groups.append(group)
        if len(direct_sky) and separation[index].arcsec <= peak.radius_arcsec:
            group.counterpart = int(nearest[index])
            if separation[index].arcsec <= .7*peak.radius_arcsec:
                group.detections.extend(groups[group.counterpart].detections)
        context = by_path[peak.source_path]
        x, y = context.wcs.world_to_pixel(sky[index])
        x += context.frame_result.registration_dx_px
        y += context.frame_result.registration_dy_px
        when = _coerce_utc(context.frame_result.metadata.date_obs)
        star = stars[star_indices[index]] if catalog is not None else None
        group.detections.append(TransientSourceDetection(
            peak.source_path, when, float(x), float(y), peak.ra_deg, peak.dec_deg,
            abs(peak.snr), peak.flux, peak.flux,
            (star.name or star.source_id) if star else None,
            float(distances[index].arcsec) if star else None, is_difference=True,
        ))


def _calibrate(contexts: list[_FrameMeasurementContext], flux: np.ndarray,
               error: np.ndarray, notes: list[str] | None, direct: np.ndarray) -> None:
    """Bring the same-filter measurements onto the best ensemble's flux scale."""
    good = (flux > 10 * error) & direct
    reference = int(np.argmax(good.sum(axis=1)))
    exp = [1.0 if c.profile.count_rate else c.frame_result.metadata.exposure_seconds for c in contexts]
    for i, context in enumerate(contexts):
        overlap = good[i] & good[reference]
        ratios = flux[i, overlap] / flux[reference, overlap]
        if len(ratios):
            center = np.median(ratios)
            scatter = np.median(np.abs(ratios - center))
            ratios = ratios[np.abs(ratios - center) <= max(.05*center, 4*scatter)]
        frame = context.frame_result
        if len(ratios) >= 3:
            scale = float(np.median(ratios))
            floor = .025
        else:
            current, base = exp[i], exp[reference]
            if current and base and math.isfinite(current) and math.isfinite(base) and min(current, base) > 0:
                scale = current / base
                method = "exposure scaling"
            else:
                scale = 1.
                method = "unity scaling (unknown exposure)"
            floor = .04
            if notes is not None:
                notes.append(f"{frame.source_path.name} used {method} with fewer than three comparison stars.")
        if notes is not None:
            frame.comparison_count = len(ratios)
            frame.relative_scale = scale
        flux[i] /= scale
        error[i] = np.hypot(error[i] / scale, floor * flux[i])


def _contrasts(flux: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Compare single excursions and contiguous bright/faint intervals.

    These are screening statistics, not calibrated false-alarm probabilities.
    Both sides must carry independent information for a contrast to count.
    """
    valid = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    weight = np.where(valid, 1 / error**2, 0)
    numerator = np.where(valid, weight * flux, 0)
    total_w = weight.sum(axis=0)
    total_f = numerator.sum(axis=0)

    def contrast(w, f):
        rest = total_w - w
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = f/w - (total_f - f)/rest
            return np.where((w > 0) & (rest > 0), delta/np.sqrt(1/w + 1/rest), 0)

    excursions = contrast(weight, numerator)
    if len(flux) < 4:
        return excursions
    steps = contrast(weight.cumsum(axis=0)[1:-2], numerator.cumsum(axis=0)[1:-2])
    return np.vstack((excursions, steps))


def _post_event_contrasts(flux, error, n_ref):
    """Test each later visit and their joint level against the same earlier mean."""
    def weighted(f, e):
        valid = np.isfinite(f) & np.isfinite(e) & (e > 0)
        weights = np.divide(1., e**2, out=np.zeros_like(e), where=valid)
        total = weights.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(valid, weights*f, 0.).sum(axis=0)/total, 1./total

    base, variance = weighted(flux[:n_ref], error[:n_ref])
    later, uncertainty = flux[n_ref:], error[n_ref:]
    scores = (later-base) / np.sqrt(uncertainty**2+variance)
    if len(later) > 1:
        joint, var = weighted(later, uncertainty)
        scores = np.vstack((scores, (joint-base)/np.sqrt(var+variance)))
    return np.where(np.isfinite(scores), scores, 0.)


def _supported_changes(flux, error, check_flux, check_error, cancel_callback, n_ref=0):
    """Evaluate contrasts in chunks so temporary arrays stay bounded."""
    scores = np.zeros(flux.shape[1])
    support = np.zeros_like(scores)
    chunk = max(1, 250_000 // len(flux))
    for start in range(0, len(scores), chunk):
        _raise_if_cancelled(cancel_callback)
        sl = slice(start, start+chunk)
        if n_ref:
            primary = _post_event_contrasts(flux[:, sl], error[:, sl], n_ref)
            secondary = _post_event_contrasts(check_flux[:, sl], check_error[:, sl], n_ref)
        else:
            primary = _contrasts(flux[:, sl], error[:, sl])
            secondary = _contrasts(check_flux[:, sl], check_error[:, sl])
        # Require the same contrast and sign at both angular resolutions.
        # They use the same photons and are not independent evidence.
        same_sign = secondary * np.sign(primary)
        supported = np.where(same_sign >= 3., np.abs(primary), 0)
        best = supported.argmax(axis=0)
        scores[sl] = supported.max(axis=0)
        support[sl] = same_sign[best, np.arange(len(best))]
    return scores, support


def _measure_groups(
    groups: list[_DetectionGroup], contexts: list[_FrameMeasurementContext], *,
    min_frame_count: int, detection_sigma: float, catalog_match_radius_arcsec: float,
    notes: list[str], progress_callback: Callable[[str], None] | None,
    cancel_callback: Callable[[], bool] | None,
    subtraction: SubtractionResult | None = None,
) -> list[TransientCandidate]:
    ra, dec = zip(*(group.center() for group in groups))
    sky = SkyCoord(np.asarray(ra), np.asarray(dec), unit="deg")
    flux = np.full((len(contexts), len(groups)), np.nan)
    error = np.full_like(flux, np.nan)
    check_flux = np.full_like(flux, np.nan)
    check_error = np.full_like(flux, np.nan)
    direct = np.array([g.difference is None for g in groups])
    scales = np.array([context.wcs.proj_plane_pixel_scales()[0].value for context in contexts])
    width = max(scales[i] * c.profile.fwhm for i, c in enumerate(contexts))
    for i, context in enumerate(contexts):
        _raise_if_cancelled(cancel_callback)
        path = context.frame_result.source_path
        _emit(progress_callback, f"[Measure {i+1}/{len(contexts)}] {path.name}")
        try:
            x, y = context.wcs.world_to_pixel(sky)
            # Residual positions are on the anchor grid. The existing
            # direct groups retain their own native WCS convention.
            x[~direct] += context.frame_result.registration_dx_px
            y[~direct] += context.frame_result.registration_dy_px
            data = context.data if context.data is not None else _read_mono(path)
            flux[i], error[i], check_flux[i], check_error[i] = forced_photometry(
                data, x, y, context.profile, context.margin, width / scales[i],
                check_wings=subtraction is not None,
            )
            del data
        except Exception as exc:
            notes.append(f"Skipped forced photometry for {path.name} ({exc}).")
        context.data = None
    _raise_if_cancelled(cancel_callback)
    # Source detection uses statistical noise. The fractional calibration
    # floor is for inter-epoch changes only and must not cap the user's S/N.
    source_snr = flux / error
    _calibrate(contexts, flux, error, notes, direct)
    _calibrate(contexts, check_flux, check_error, None, direct)
    valid = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    snr = flux / error
    n_ref = sum(c.frame_result.is_reference for c in contexts)
    scores, support = _supported_changes(flux, error, check_flux, check_error, cancel_callback, n_ref)
    measured = valid.sum(axis=0)
    threshold = np.sqrt(5.5**2 + 2 * np.log(np.maximum(1, measured-1)))
    above = valid & (source_snr >= detection_sigma)
    by_path = {c.frame_result.source_path: i for i, c in enumerate(contexts)}
    residual = np.array([max(abs(g.difference.snr), g.difference.joint_snr) if g.difference is not None
                         and valid[by_path[g.difference.source_path], j] else 0.
                         for j, g in enumerate(groups)])
    # In a well-covered field a direct flux change should leave some
    # matching residual. Do not veto an event where subtraction lacks data.
    supported = np.ones(len(groups), dtype=bool)
    if subtraction is not None:
        incomplete = np.any(valid[n_ref:, direct] & ~subtraction.coverage[n_ref:], axis=0)
        supported[direct] = incomplete | (subtraction.support >= 4.3)
    eligible = above.any(axis=0)
    for j in np.flatnonzero(residual):
        # A significant positive residual can be visible even if the
        # direct local sky is dominated by galaxy structure.
        peak = groups[j].difference
        if peak.snr > 0:
            eligible[j] = True
            # A stack can qualify even when no single image clears the
            # threshold. Don't count that stack as a separate detection.
            if peak.snr >= detection_sigma:
                above[by_path[peak.source_path], j] = True
        elif groups[j].counterpart is None and residual[j] < 8.:
            # A weak negative wing without a source in the reference is
            # particularly susceptible to subtraction artifacts.
            residual[j] = 0.
    accepted = ((measured >= min_frame_count) & eligible
                & ((direct & supported & (scores >= threshold)) | (residual > 0)))
    if n_ref:
        accepted &= (valid[:n_ref].sum(axis=0) >= 2) & valid[n_ref:].any(axis=0)
    for j in np.flatnonzero(accepted & ~direct):
        if groups[j].counterpart is not None:
            accepted[groups[j].counterpart] = False
    candidates = []
    for j in np.flatnonzero(accepted):
        _raise_if_cancelled(cancel_callback)
        measurements = tuple(
            TransientMeasurement(
                context.frame_result.source_path, _coerce_utc(context.frame_result.metadata.date_obs),
                float(flux[i, j]), float(error[i, j]), float(snr[i, j]), float(source_snr[i, j]),
            )
            for i, context in enumerate(contexts) if valid[i, j]
        )
        paths = tuple(m.source_path for m in measurements)
        detections = tuple(d for d in groups[j].detections if d.source_path in paths and not d.is_difference)
        position = None
        if groups[j].difference:
            position = groups[j].detections[-1]
            if all(d.source_path != position.source_path for d in detections):
                detections = tuple(sorted((*detections, position), key=_detection_sort_key))
        if not detections:
            continue
        brightest = max(measurements, key=lambda m: m.flux)
        faintest = min(measurements, key=lambda m: m.flux)
        ratio = brightest.flux / max(faintest.flux, faintest.flux_uncertainty)
        times = [d.observation_time for d in detections if d.observation_time is not None]
        nearest = position or min(detections, key=lambda d: d.nearest_catalog_separation_arcsec
                      if d.nearest_catalog_separation_arcsec is not None else math.inf)
        distance = nearest.nearest_catalog_separation_arcsec
        catalog_text = "no Gaia comparison"
        if distance is not None:
            label = "Gaia match" if distance <= catalog_match_radius_arcsec else "nearest Gaia"
            catalog_text = f"{label} {nearest.nearest_catalog_name} at {distance:.2f} arcsec"
        count = int(above[:, j].sum())
        band = contexts[0].frame_result.metadata.filter_name
        change = residual[j] if residual[j] else scores[j]
        method = f"PSF difference S/N {groups[j].difference.snr:+.1f}" if residual[j] else f"change S/N {change:.1f}"
        if residual[j] and groups[j].difference.joint_fit:
            method = f"joint host fit S/N {change:+.1f}"
            if groups[j].difference.covariance_fit and groups[j].difference.joint_snr:
                method = f"combined host fit score {change:+.1f}"
        candidates.append(TransientCandidate(
            candidate_id="", ra_deg=ra[j], dec_deg=dec[j],
            frame_count=count, detection_count=len(detections),
            first_observation=min(times, default=None), last_observation=max(times, default=None),
            median_snr=float(np.median([d.snr for d in detections])), max_snr=max(d.snr for d in detections),
            nearest_catalog_name=nearest.nearest_catalog_name,
            nearest_catalog_separation_arcsec=distance, detections=detections,
            summary_text=(f"RA {ra[j]:.6f} deg, Dec {dec[j]:.6f} deg, {band or 'unlabelled'}, "
                          f"{method}, flux ratio {ratio:.1f}, "
                          f"above threshold in {count}/{len(paths)} frames, {catalog_text}."),
            variability_snr=float(change), flux_ratio=ratio, blink_paths=paths,
            measurements=measurements, filter_name=band, confirmation_snr=float(support[j]),
            difference=groups[j].difference if residual[j] else None, direct_change_snr=float(scores[j]),
        ))
    return candidates


def _build_result(
    root_path: Path,
    frame_results: tuple[TransientFrameResult, ...],
    total_files: int,
    solved_frame_count: int,
    astrometry_solved_count: int,
    detected_source_count: int,
    catalog_star_count: int,
    candidates: tuple[TransientCandidate, ...],
    notes: list[str],
) -> TransientSearchResult:
    report_text = _format_report_text(
        total_files=total_files,
        solved_frame_count=solved_frame_count,
        astrometry_solved_count=astrometry_solved_count,
        detected_source_count=detected_source_count,
        catalog_star_count=catalog_star_count,
        candidates=candidates,
        notes=notes,
    )
    return TransientSearchResult(
        root_path=root_path,
        frame_results=frame_results,
        total_files=total_files,
        solved_frame_count=solved_frame_count,
        astrometry_solved_count=astrometry_solved_count,
        detected_source_count=detected_source_count,
        catalog_star_count=catalog_star_count,
        candidates=candidates,
        notes=tuple(notes),
        report_text=report_text,
    )


def _format_report_text(
    *,
    total_files: int,
    solved_frame_count: int,
    astrometry_solved_count: int,
    detected_source_count: int,
    catalog_star_count: int,
    candidates: tuple[TransientCandidate, ...],
    notes: list[str],
) -> str:
    lines = [
        f"Transient Finder scanned {total_files} image(s).",
        f"Solved frames: {solved_frame_count}/{total_files} ({astrometry_solved_count} solved through astrometry.net).",
        f"Gaia comparison sources loaded: {catalog_star_count}.",
        f"Point-source detections retained before variability screening: {detected_source_count}.",
        f"Variable transient candidates retained: {len(candidates)}.",
    ]
    if candidates:
        lines.append("")
        lines.append("Top candidates:")
        lines.extend(candidate.summary_text for candidate in candidates[:12])
    if notes:
        lines.append("")
        lines.append("Notes:")
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def _catalog_coordinates(stars: list[CatalogStar]) -> SkyCoord | None:
    if not stars:
        return None
    return SkyCoord([star.ra_deg for star in stars] * u.deg, [star.dec_deg for star in stars] * u.deg)


def _mean_sky_position(detections: tuple[TransientSourceDetection, ...] | list[TransientSourceDetection]) -> tuple[float, float]:
    if not detections:
        return 0.0, 0.0
    ra_rad = np.deg2rad([detection.ra_deg for detection in detections])
    dec_rad = np.deg2rad([detection.dec_deg for detection in detections])
    x_values = np.cos(dec_rad) * np.cos(ra_rad)
    y_values = np.cos(dec_rad) * np.sin(ra_rad)
    z_values = np.sin(dec_rad)
    x_mean = float(np.mean(x_values))
    y_mean = float(np.mean(y_values))
    z_mean = float(np.mean(z_values))
    hyp = math.hypot(x_mean, y_mean)
    ra_deg = math.degrees(math.atan2(y_mean, x_mean)) % 360.0
    dec_deg = math.degrees(math.atan2(z_mean, hyp))
    return ra_deg, dec_deg


def _file_sort_key(file_result: FileScanResult) -> tuple[datetime, str]:
    timestamp = _coerce_utc(file_result.metadata.date_obs) or datetime.min.replace(tzinfo=UTC)
    return timestamp, file_result.path.name.lower()


def _detection_sort_key(detection: TransientSourceDetection) -> tuple[datetime, str, float]:
    timestamp = detection.observation_time or datetime.min.replace(tzinfo=UTC)
    return timestamp, detection.source_path.name.lower(), -detection.snr


def _coerce_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _raise_if_cancelled(cancel_callback: Callable[[], bool] | None) -> None:
    if cancel_callback is not None and cancel_callback():
        raise RuntimeError("Transient search cancelled.")


def _emit(progress_callback: Callable[[str], None] | None, message: str) -> None:
    if progress_callback is not None:
        progress_callback(message)
