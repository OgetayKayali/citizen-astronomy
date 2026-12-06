"""Regressions for zooming beyond the bright Sky Atlas startup catalog."""
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import MaskedColumn, Table

from photometry_app.core.sky_atlas import (
    SkyAtlasObject, _download_tycho2_star_objects, _gaia_cache_dtype,
    _load_or_download_named_star_catalog, _store_cached_scientific_star_objects,
)
from photometry_app.core.sky_atlas_star_field import StarField, cached_star_field_covers_limit, read_cached_star_field


def _night_canvas():
    from photometry_app.ui.main_window import _SkyAtlasViewWidget

    canvas = _SkyAtlasViewWidget()
    canvas.set_observer_context(41, -74, 100, configured=True)
    canvas.set_observation_time(datetime(2026, 12, 6, 4, tzinfo=UTC))
    return canvas


def _write_cache(root: Path, prefix: str, limit: float, stars: list[SkyAtlasObject]):
    depth = str(limit).replace(".", "p")
    path = root / "sky-atlas" / f"{prefix}_vmag_le_{depth}.json"
    _store_cached_scientific_star_objects(path, tuple(stars), limit, catalog_label=prefix)
    return path


def test_tycho_published_columns_and_observed_position_fallback():
    table = Table(dict(TYC1=[3320, 3320], TYC2=[1128, 2], TYC3=[1, 1],
                       VTmag=[9.034, 11.0], BTmag=[9.3, 11.4], HIP=[100, 200]))
    table["RA(ICRS)"] = [53., 54.]
    table["DE(ICRS)"] = [48., 49.]
    table["RAmdeg"] = MaskedColumn([51., 0.], mask=[False, True])
    table["DEmdeg"] = MaskedColumn([50., 0.], mask=[False, True])
    with patch("photometry_app.core.sky_atlas.Vizier") as vizier:
        vizier.return_value.query_constraints.return_value = [table]
        stars = _download_tycho2_star_objects(12.5)
    assert {"RAmdeg", "DEmdeg"}.issubset(vizier.call_args.kwargs["columns"])
    assert [(star.ra_deg, star.dec_deg) for star in stars] == [(51., 50.), (54., 49.)]
    assert "HIP 100" in stars[0].aliases


def test_zoomed_field_crosses_ra_zero_deduplicates_and_reloads_changed_catalog(tmp_path):
    hip = SkyAtlasObject("HD 20919", "Star", 359.9, 50., 9., "Hipparcos", aliases=("HIP 12",))
    duplicate = SkyAtlasObject("TYC 1-1-1", "Star", 359.9004, 50., 9.05, "Tycho-2", aliases=("HIP 12",))
    tycho = SkyAtlasObject("TYC 1-2-1", "Star", 0.1, 50., 10., "Tycho-2")
    other = SkyAtlasObject("Far", "Star", 5., 50., 9., "Tycho-2")
    _write_cache(tmp_path, "hipparcos", 12.0, [hip])
    _write_cache(tmp_path, "tycho2", 12.5, [duplicate, tycho, other])
    rows = np.array([(1234567890123456789, 0.05, 50., 12.92, 0.4),
                     (2, 0.05, 50., 13.2, 0.1)], dtype=_gaia_cache_dtype())
    np.save(tmp_path / "sky-atlas" / "gaia_dr3_vmag_le_13p0.npy", rows)
    field = StarField(0., 50., 0.5, 13.)
    assert cached_star_field_covers_limit(tmp_path, 13.)
    assert {star.name for star in read_cached_star_field(tmp_path, field)} == {
        "HD 20919", "TYC 1-2-1", "Gaia DR3 1234567890123456789"}
    assert field.padded().covers(StarField(359.98, 50., 0.5, 12.))
    assert not field.padded().covers(StarField(20., 50., 0.5, 12.))
    assert len(read_cached_star_field(tmp_path, StarField(0., 50., 0.5, 9.5))) == 1
    _write_cache(tmp_path, "tycho2", 12.5, [])
    assert not cached_star_field_covers_limit(tmp_path, 13.)
    assert tycho.name not in {star.name for star in read_cached_star_field(tmp_path, field)}


def test_empty_download_does_not_create_a_working_catalog(tmp_path):
    stars, achieved = _load_or_download_named_star_catalog(
        tmp_path, catalog_key="tycho2", catalog_label="Tycho-2", maximum_magnitude=12.5,
        download_if_missing=True, downloader=lambda maximum: (),
    )
    assert stars == () and achieved == 0.
    assert not list(tmp_path.glob("*.json"))

def test_named_star_does_not_hide_faint_neighbours():
    from photometry_app.core.sky_atlas import _merge_packaged_targets_with_scientific_stars
    target = SkyAtlasObject("Mirfak", "Star", 51.08, 49.86, 1.79, "Bright Star")
    counterpart = SkyAtlasObject("HIP 15863", "Star", 51.0805, 49.86, 1.79, "Hipparcos", aliases=("Mirfak",))
    neighbour = SkyAtlasObject("TYC field star", "Star", 51.10, 49.87, 9.03, "Tycho-2")
    merged, other = _merge_packaged_targets_with_scientific_stars([target], (counterpart, neighbour))
    assert merged.name == target.name and "HIP 15863" in merged.aliases
    assert other == neighbour

def test_zoom_loads_installed_stars_after_a_bright_startup(tmp_path):
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    mirfak = SkyAtlasObject("Mirfak", "Star", 51.0807, 49.8612, 1.79, "Hipparcos")
    neighbour = SkyAtlasObject("HD 20919", "Star", 51.3, 49.6, 9.0, "Hipparcos")
    _write_cache(tmp_path, "hipparcos", 12.0, [mirfak, neighbour])
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.set_objects((mirfak,))
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=13.0))
    canvas._set_camera_target(51.0807, 49.8612, 60., animate=False)
    canvas._refresh_cached_star_field()
    assert canvas._field_future is None
    canvas._set_camera_target(51.0807, 49.8612, 2.5, animate=False)
    canvas._refresh_cached_star_field()
    canvas._field_future.result(timeout=10)
    canvas._refresh_cached_star_field()
    assert [star.name for star in canvas._objects] == ["Mirfak", "HD 20919"]
    canvas._set_camera_target(180., 20., 2.5, animate=False)
    canvas._refresh_cached_star_field()
    canvas._field_future.result(timeout=10)
    canvas._refresh_cached_star_field()
    assert [star.name for star in canvas._objects] == ["Mirfak"]

    # Revisiting a recent field reuses its catalog data without another disk read.
    canvas._set_camera_target(51.0807, 49.8612, 2.5, animate=False)
    canvas._refresh_cached_star_field()
    assert canvas._field_future is None
    assert neighbour.name in {star.name for star in canvas._objects}

    canvas.close()


def test_wheel_requests_destination_before_camera_settles_and_only_arrivals_fade(tmp_path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    mirfak = SkyAtlasObject("Mirfak", "Star", 51.0807, 49.8612, 1.79, "Hipparcos")
    neighbour = SkyAtlasObject("HD 20919", "Star", 51.3, 49.6, 9., "Hipparcos")
    _write_cache(tmp_path, "hipparcos", 12.0, [mirfak, neighbour])
    canvas.set_objects((mirfak,))
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=13., star_twinkle=0))
    canvas._set_camera_target(mirfak.ra_deg, mirfak.dec_deg, 60., animate=False)
    wheel = QWheelEvent(QPointF(), QPointF(), QPoint(), QPoint(0, 6000), Qt.NoButton,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    canvas.wheelEvent(wheel)
    assert canvas._camera_animation_timer.isActive()
    assert canvas._field_width_deg > canvas._target_field_width_deg
    assert canvas._pending_field.limit == 13.
    canvas._field_future.result(timeout=10)
    canvas._refresh_cached_star_field()
    installed = next(star for star in canvas._objects if star.name == neighbour.name)
    assert canvas._star_arrival_alpha(mirfak) == 1.
    assert canvas._star_arrival_alpha(installed) == 0.
    data = canvas._star_renderer._catalog_cpu_data
    assert list(data[:, 9]) == [1., 0.]
    with patch("photometry_app.ui.main_window.monotonic", side_effect=[100., 100.06, 100.12, 100.18, 100.24, 100.30]):
        canvas._advance_field_fade()
        canvas._advance_field_fade()
        assert 0 < canvas._star_arrival_alpha(installed) < 1.
        # A second read during a transition preserves the flux of overlapping stars.
        level = canvas._star_arrival_alpha(installed)
        canvas._install_star_field(previous_field=canvas._field_stars)
        assert canvas._star_arrival_alpha(installed) == level
        for _ in range(4):
            canvas._advance_field_fade()
    assert abs(canvas._star_arrival_alpha(installed) - 1.) < 1e-6
    canvas.close()


def test_continuous_zoom_can_use_a_shallower_completed_field(tmp_path):
    from concurrent.futures import Future
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=13.))
    canvas._set_camera_target(51., 50., 10., animate=False)
    medium, deep = Future(), Future()
    star = SkyAtlasObject("HIP 12", "Star", 51., 50., 9., "Hipparcos")
    with patch.object(canvas._field_executor, "submit", side_effect=[medium, deep]) as submit:
        canvas._refresh_cached_star_field()
        canvas._set_camera_target(51., 50., 2., animate=False)
        canvas._refresh_cached_star_field()
        assert submit.call_count == 1
        medium.set_result((star,))
        canvas._refresh_cached_star_field()
        assert canvas._field_stars == (star,) and canvas._field_future is deep
        assert canvas._pending_field.limit == 13.
        # A late completion for Mirfak cannot replace the active field after a pan.
        deep.set_result((star,))
        canvas._set_camera_target(180., 20., 2., animate=False)
        with patch.object(canvas._field_executor, "submit", return_value=Future()):
            canvas._refresh_cached_star_field()
        assert canvas._field_coverage.limit < 13.
        assert canvas._pending_field.ra == 180.
    canvas.close()
