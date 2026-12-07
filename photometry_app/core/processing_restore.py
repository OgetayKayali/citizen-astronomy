"""Restore saved periods and comparison-star fits before indexing photometry results."""
from dataclasses import replace

from .catalogs import LiteraturePeriodResult
from .matching import apply_differential_photometry, apply_measurement_quality_analysis, build_light_curve_series
from .models import LightCurveSeries
from .plotting import FitPeriodInferenceResult, period_result_hits_search_edge


def measurement_key(measurement):
    return (
        measurement.source_id,
        measurement.filter_name or "-",
        measurement.file_path.name,
        measurement.observation_time.isoformat(sep=" ") if measurement.observation_time else "-",
    )


def restore_period_results(report, settings, progress=None):
    if settings is None:
        return {}, {}, set(), set()
    restored_literature: dict[tuple[str, str], LiteraturePeriodResult | None] = {}
    literature_cache = (settings.literature_period_cache or {}).get(report.object_name, {})
    for cache_key, payload in literature_cache.items():
        catalog, separator, source_id = cache_key.partition("|")
        if not separator or not catalog or not source_id or not isinstance(payload, dict):
            continue
        if payload.get("cached"):
            restored_literature[(catalog, source_id)] = None
        period_days = payload.get("period_days")
        if not isinstance(period_days, (float, int)) or period_days <= 0:
            continue
        eclipse_duration_hours = payload.get("eclipse_duration_hours")
        source_name = payload.get("source")
        epoch_hjd = payload.get("epoch_hjd")
        restored_literature[(catalog, source_id)] = LiteraturePeriodResult(
            period_days=float(period_days),
            eclipse_duration_hours=float(eclipse_duration_hours) if isinstance(eclipse_duration_hours, (float, int)) else None,
            source=str(source_name) if isinstance(source_name, str) and source_name.strip() else "",
            epoch_hjd=float(epoch_hjd) if isinstance(epoch_hjd, (float, int)) and float(epoch_hjd) > 0 else None,
        )
    restored_calculated: dict[tuple[str, str], FitPeriodInferenceResult | None] = {}
    calculated_cache = (settings.calculated_period_cache or {}).get(report.object_name, {})
    for cache_key, payload in calculated_cache.items():
        source_id, separator, filter_name = cache_key.partition("|")
        if not separator or not source_id or not filter_name or not isinstance(payload, dict):
            continue
        normalized_filter_name = str(filter_name).strip() or "unknown"
        if payload.get("cached"):
            restored_calculated[(source_id, normalized_filter_name)] = None
        period_hours = payload.get("period_hours")
        if not isinstance(period_hours, (float, int)) or period_hours <= 0:
            continue
        periodic_harmonics = payload.get("periodic_harmonics")
        eclipse_duration_hours = payload.get("eclipse_duration_hours")
        method = payload.get("method")
        fit_result = FitPeriodInferenceResult(
            period_hours=float(period_hours),
            periodic_harmonics=int(periodic_harmonics) if isinstance(periodic_harmonics, int) else None,
            method=str(method) if isinstance(method, str) and method.strip() else "harmonic_fit",
            eclipse_duration_hours=float(eclipse_duration_hours) if isinstance(eclipse_duration_hours, (float, int)) else None,
        )
        series = next(
            (
                item
                for item in report.light_curves
                if item.source_id == source_id and (item.filter_name or "unknown") == normalized_filter_name
            ),
            None,
        )
        if series is not None and period_result_hits_search_edge(series, fit_result):
            restored_calculated[(source_id, normalized_filter_name)] = None
            continue
        restored_calculated[(source_id, normalized_filter_name)] = fit_result
    restored_comparison_fit_keys: set[tuple[str, str]] = set()
    restored_manual_override_keys: set[tuple[str, str]] = set()
    for cache_key, payload in calculated_cache.items():
        source_id, separator, filter_name = cache_key.partition("|")
        if not separator or not source_id or not filter_name or not isinstance(payload, dict):
            continue
        origin = str(payload.get("origin", "")).strip().lower()
        series_key = (source_id, str(filter_name).strip() or "unknown")
        if origin == "comparison_fit":
            restored_comparison_fit_keys.add(series_key)
        elif origin == "manual_override":
            restored_manual_override_keys.add(series_key)
        elif isinstance(payload.get("comparison_source_ids"), list):
            restored_comparison_fit_keys.add(series_key)
    _restore_comparisons(report, calculated_cache, progress)
    refresh_report_transformations(report, settings)
    return restored_literature, restored_calculated, restored_comparison_fit_keys, restored_manual_override_keys


def _restore_comparisons(report, calculated_cache, progress):
    for i, (cache_key, payload) in enumerate(calculated_cache.items()):
        if progress:
            progress("Restoring comparison fits", i, len(calculated_cache))
        source_id, separator, filter_name = cache_key.partition("|")
        if not separator or not source_id or not filter_name or not isinstance(payload, dict):
            continue
        normalized_filter_name = str(filter_name).strip() or "unknown"
        origin = str(payload.get("origin", "")).strip().lower()
        comparison_source_ids = payload.get("comparison_source_ids")
        if not isinstance(comparison_source_ids, list):
            continue
        resolved_comparison_ids = [
            str(source_id_value).strip()
            for source_id_value in comparison_source_ids
            if isinstance(source_id_value, str) and str(source_id_value).strip()
        ]
        if not resolved_comparison_ids:
            continue
        if origin not in {"comparison_fit", ""}:
            continue
        target_measurements = [
            measurement
            for measurement in report.measurements
            if not measurement.is_reference and measurement.source_id == source_id and (measurement.filter_name or "unknown") == normalized_filter_name
        ]
        reference_measurements = [
            measurement
            for measurement in report.measurements
            if measurement.is_reference and (measurement.filter_name or "unknown") == normalized_filter_name
        ]
        if len(target_measurements) < 2 or not reference_measurements:
            continue
        comparison_name_lookup = {measurement.source_id: measurement.source_name for measurement in reference_measurements}
        seeded_target_measurements = [
            replace(
                measurement,
                requested_comparison_source_ids=list(resolved_comparison_ids),
                comparison_source_ids=list(resolved_comparison_ids),
                comparison_source_names=[comparison_name_lookup.get(item, item) for item in resolved_comparison_ids],
            )
            for measurement in target_measurements
        ]
        updated_measurements = apply_differential_photometry(
            seeded_target_measurements + list(reference_measurements),
            nearby_reference_count=max(1, len(resolved_comparison_ids)),
        )
        updated_measurements = apply_measurement_quality_analysis(updated_measurements)
        target_lookup = {
            measurement_key(measurement): measurement
            for measurement in updated_measurements
            if not measurement.is_reference and measurement.source_id == source_id and (measurement.filter_name or "unknown") == normalized_filter_name
        }
        report.measurements = [
            target_lookup.get(measurement_key(measurement), measurement)
            if not measurement.is_reference and measurement.source_id == source_id and (measurement.filter_name or "unknown") == normalized_filter_name
            else measurement
            for measurement in report.measurements
        ]
        restored_series = next(
            (
                series
                for series in build_light_curve_series(updated_measurements)
                if series.source_id == source_id and (series.filter_name or "unknown") == normalized_filter_name
            ),
            None,
        )
        if restored_series is None:
            continue
        series_replaced = False
        updated_series: list[LightCurveSeries] = []
        for series in report.light_curves:
            if series.source_id == source_id and (series.filter_name or "unknown") == normalized_filter_name:
                updated_series.append(restored_series)
                series_replaced = True
            else:
                updated_series.append(series)
        if not series_replaced:
            updated_series.append(restored_series)
        report.light_curves = updated_series


def refresh_report_transformations(report, settings):
    if settings is None or not (settings.transformation_enabled or any(row.transformation for row in report.measurements)):
        return
    from photometry_app.core.transformation import apply_transformations
    radii = {row.file_path: report.field_catalog.radius_deg for row in report.measurements} if report.field_catalog else None
    report.measurements = apply_transformations(report.measurements, settings, field_radii=radii)
    report.light_curves = build_light_curve_series(report.measurements)
    report.transformation_profiles = [p for p in settings.transformation_profiles if p.get("id") == settings.transformation_profile_id]
