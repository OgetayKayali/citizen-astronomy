"""Widget-independent preparation for the Differential Photometry results view."""
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import monotonic
import numpy as np

from photometry_app.core.candidate_training import (
    TRAINING_MODE_DIFFERENTIAL, differential_source_training_features, differential_source_training_key,
)
from photometry_app.core.matching import measurement_has_usable_value
from photometry_app.core.models import LightCurveSeries
from photometry_app.core.processing_restore import restore_period_results

_MIN_TIME = datetime.min.replace(tzinfo=UTC)

@dataclass
class SourceIndex:
    measurements: dict
    references: dict
    checks: dict
    reference_keys: dict
    entries: list
    scores: dict
    bands: list[str]

    @classmethod
    def build(cls, report, progress=None):
        measurements, references, checks = defaultdict(list), defaultdict(dict), defaultdict(dict)
        reference_keys, usable, bands = {}, set(), set()
        total = len(report.measurements)
        for i, row in enumerate(report.measurements):
            if progress and i % 8192 == 0:
                progress("Indexing measurements", i, total)
            key = (row.catalog, row.source_id)
            bands.add(row.filter_name or "-")
            measurements[key].append(row)
            if measurement_has_usable_value(row):
                usable.add(key)
            frame = (row.file_path, row.filter_name)
            if row.is_check:
                checks[row.source_id].setdefault(frame, row)
            if row.is_reference:
                references[row.source_id].setdefault(frame, row)
                reference_keys.setdefault(row.source_id, f"{row.catalog}:{row.source_id}")
        catalog = report.field_catalog
        stars = [*catalog.variable_stars, *catalog.exoplanets] if catalog else []
        entries = [e for e in (*stars, *report.reference_stars) if (e.catalog, e.source_id) in usable]
        best = {}
        for series in report.light_curves:
            if series.source_id not in best or series.candidate_score > best[series.source_id]:
                best[series.source_id] = series.candidate_score
        scores = {(e.catalog, e.source_id): best[e.source_id] for e in entries if e.source_id in best}
        return cls(measurements, references, checks, reference_keys, entries, scores, sorted(bands))


@dataclass(frozen=True)
class MeasurementViewFilter:
    band: str
    search: str
    hide_saturated: bool
    quality: object

    def accepts(self, row):
        if self.band and (row.filter_name or "-") != self.band:
            return False
        if self.search and self.search not in row.source_name.lower():
            return False
        if self.hide_saturated and row.is_saturated:
            return False
        q = self.quality
        if q is None:
            return True
        if q.hide_excluded and row.excluded_from_analysis:
            return False
        error = row.calibrated_magnitude_error if row.calibrated_magnitude_error is not None else row.differential_magnitude_error
        if q.max_error_enabled and error is not None and float(error) > q.max_error_magnitude:
            return False
        mag = row.calibrated_magnitude if row.calibrated_magnitude is not None else row.differential_magnitude
        if q.outlier_filter_enabled and mag is not None:
            if q.min_magnitude is not None and float(mag) < q.min_magnitude:
                return False
            if q.max_magnitude is not None and float(mag) > q.max_magnitude:
                return False
        return True


def measurement_order_key(row):
    return row.observation_time or _MIN_TIME, row.file_path.name, row.source_name.lower()


def filtered_curves(report, filters, progress=None, selected_rows=None):
    keys = set()
    count = 0
    for i, row in enumerate(report.measurements):
        if progress and i % 8192 == 0:
            progress("Filtering measurements", i, len(report.measurements))
        if filters.accepts(row):
            count += 1
            if selected_rows is not None:
                selected_rows.append(row)
            if not row.is_reference:
                keys.add((row.source_id, row.filter_name or "-", row.file_path.name,
                          row.observation_time.isoformat() if row.observation_time else None))
    curves = []
    for i, series in enumerate(report.light_curves):
        if progress:
            progress("Preparing light curves", i, len(report.light_curves))
        points = [p for p in series.points if (series.source_id, series.filter_name, p.file_path.name,
                  p.observation_time.isoformat() if p.observation_time else None) in keys]
        if points:
            curves.append(LightCurveSeries(series.object_name, series.source_id, series.source_name, series.filter_name, points))
    return count, curves


def file_result_rows(report, visible_sources=None, progress=None):
    counts = {}
    for i, row in enumerate(report.measurements):
        if progress and i % 8192 == 0:
            progress("Preparing File Results", i, len(report.measurements))
        if visible_sources is not None and (row.catalog, row.source_id) not in visible_sources:
            continue
        summary = counts.setdefault(row.file_path.name, [row.filter_name or "-", 0, 0, 0])
        summary[1] += 1
        summary[2] += bool(row.is_variable)
        summary[3] += bool(row.flags)
    return [(name, *map(str, counts.get(name, ["-", 0, 0, 0])), " | ".join(report.file_notes.get(name, [])) or "-")
            for name in sorted(set(counts) | set(report.file_notes))]


def source_statistics(rows):
    filters = sorted({r.filter_name or "-" for r in rows})
    flagged = sum(1 for r in rows if r.flags)
    snr = [float(r.snr) for r in rows if r.snr is not None and np.isfinite(r.snr)]
    return filters, flagged, float(np.median(snr)) if snr else None


@dataclass
class PreparedProcessingViews:
    periods: tuple
    index: SourceIndex
    file_rows: list
    labels: dict
    predictions: dict
    statistics: dict
    training_keys: dict
    filters: MeasurementViewFilter
    count: int
    curves: list
    ordered_rows: list | None

    @classmethod
    def build(cls, report, root, files, settings, store, filters, notify, cancelled, include_measurements=False):
        last_stage, last_update = "", 0.

        def progress(stage, done, total):
            nonlocal last_stage, last_update
            if cancelled():
                raise InterruptedError("Loading cached results was cancelled.")
            now = monotonic()
            if stage != last_stage or now - last_update >= .12 or done == total:
                notify(stage, f"{report.object_name} · {done:,} of {total:,}")
                last_stage, last_update = stage, now

        progress("Restoring saved fits", 0, 1)
        periods = restore_period_results(report, settings, progress)
        index = SourceIndex.build(report, progress)
        if filters.band and filters.band not in index.bands:
            filters = replace(filters, band="")
        file_rows = file_result_rows(report, progress=progress)
        predictor = store.load_predictor(TRAINING_MODE_DIFFERENTIAL)
        scanned = {f.path.resolve(): f for f in files} if predictor else {}
        resolved = {}
        series_by_id = defaultdict(list)
        for series in report.light_curves:
            series_by_id[series.source_id].append(series)
        labels, predictions, statistics, training_keys = {}, {}, {}, {}
        for i, entry in enumerate(index.entries):
            progress("Preparing Source Results", i, len(index.entries))
            rows = index.measurements[entry.catalog, entry.source_id]
            key = differential_source_training_key(root, report.object_name, entry, rows)
            source = (entry.catalog, entry.source_id)
            statistics[source] = source_statistics(rows)
            training_keys[source] = key
            labels[source] = store.label_for_key(TRAINING_MODE_DIFFERENTIAL, key)
            prediction = None
            if predictor:
                paths, scan_results = set(), {}
                for path in dict.fromkeys(row.file_path for row in rows):
                    if path not in resolved:
                        resolved[path] = (path.resolve(), path.exists())
                    canonical, exists = resolved[path]
                    if exists:
                        paths.add(canonical)
                    if canonical in scanned:
                        scan_results[canonical] = scanned[canonical]
                features = differential_source_training_features(
                    entry=entry, measurements=rows, settings=settings, series_list=series_by_id[entry.source_id],
                    scan_results=list(scan_results.values()), unique_file_count=len(paths),
                )
                prediction = predictor(features)
            predictions[key] = prediction
        progress("Preparing Source Results", len(index.entries), len(index.entries))
        ordered_rows = [] if include_measurements else None
        count, curves = filtered_curves(report, filters, progress, ordered_rows)
        if ordered_rows is not None:
            progress("Sorting measurement rows", 0, count)
            ordered_rows.sort(key=measurement_order_key)
            progress("Sorting measurement rows", count, count)
        return cls(periods, index, file_rows, labels, predictions, statistics, training_keys, filters, count, curves, ordered_rows)
