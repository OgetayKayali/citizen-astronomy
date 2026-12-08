"""Regressions for zooming beyond the bright Sky Atlas startup catalog."""
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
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


def test_magnitude_18_resumes_sections_and_reads_only_the_requested_field(tmp_path):
    from unittest.mock import MagicMock
    from photometry_app.core import sky_atlas_gaia_tiles as tiles
    from photometry_app.core.sky_atlas import SkyAtlasStarCatalogError, load_sky_atlas_objects

    hip = SkyAtlasObject("HIP 1", "Star", 0., 0., 3., "Hipparcos")
    tycho = SkyAtlasObject("TYC 1", "Star", 1., 0., 11., "Tycho-2")
    _write_cache(tmp_path, "hipparcos", 12.0, [hip])
    _write_cache(tmp_path, "tycho2", 12.5, [tycho])
    root = tmp_path / "sky-atlas"
    np.save(root / "gaia_dr3_vmag_le_17p0.npy",
            np.array([(1, .1, 0., 16., 0.)], dtype=_gaia_cache_dtype()))
    requests_made = []
    truncate = True

    def download(_url, *, params, **kwargs):
        start, end = map(float, params["phot_g_mean_mag"].split(","))
        requests_made.append((start, end))
        rows = ["source_id,ra,dec,phot_g_mean_mag,bp_rp",
                f"{int(end * 10)},359.9,{(end - 17) / 10},{end},",
                f"{int(end * 100)},85,0,{end},0.5"]
        if truncate and end == 18.0:
            rows.pop()
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.return_value = iter(rows)
        return response

    def load():
        achieved = []
        load_sky_atlas_objects(tmp_path, maximum_scientific_magnitude=18., enabled_deep_sky_catalogs=(),
                               download_if_missing=True, star_magnitude_achieved=achieved)
        assert achieved == [18.]

    with patch.object(tiles, "_count_gaia_flathub_stars", return_value=2), patch.object(tiles.requests, "get", download):
        with pytest.raises(SkyAtlasStarCatalogError, match="Incomplete Gaia section"):
            load()
        assert not cached_star_field_covers_limit(tmp_path, 18.)
        assert cached_star_field_covers_limit(tmp_path, 17.5)
        truncate = False
        load()
        load()
    assert requests_made == [(17., 17.5), (17.5, 18.), (17.5, 18.)]
    assert cached_star_field_covers_limit(tmp_path, 18.)
    field = read_cached_star_field(tmp_path, StarField(0., 0., .5, 18.))
    assert {s.name for s in field if s.catalog == "Gaia DR3"} == {"Gaia DR3 1", "Gaia DR3 175", "Gaia DR3 180"}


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


def test_widening_reads_cover_visible_fade_and_reversing_restores_extra_depth(tmp_path):
    from concurrent.futures import Future
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui.main_window import STAR_VISIBILITY_FADE_WINDOW_MAG
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=12))
    with patch.object(canvas._field_executor, "submit", side_effect=lambda *_: Future()):
        for ra, width, zoom_in in ((51., 16., False), (51., 24., False), (51., 8., True), (52., 8., False)):
            canvas._set_camera_target(ra, 50., width, animate=False)
            canvas._refresh_cached_star_field(prefetch_only=True)
            visible = min(12., canvas._star_visible_magnitude_limit_for_current_fov(width) + STAR_VISIBILITY_FADE_WINDOW_MAG)
            if zoom_in:
                assert canvas._pending_field.limit > visible
            else:
                assert canvas._pending_field.limit == pytest.approx(visible)
            canvas._discard_prepared_fields()
    canvas.close()


def test_outgrown_read_is_cancelled_and_its_partial_field_is_never_installed(tmp_path):
    from concurrent.futures import Future
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui import sky_atlas_draw_catalog as draw
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=12))
    small, wide = Future(), Future()
    with patch.object(canvas._field_executor, "submit", side_effect=[small, wide]) as submit:
        canvas._set_camera_target(51., 50., 8., animate=False)
        canvas._refresh_cached_star_field()
        worker, root, request, base, cancelled, idle = submit.call_args.args
        assert not cancelled.is_set()
        canvas._set_camera_target(51., 50., 45., animate=False)
        canvas._refresh_cached_star_field()
        assert cancelled.is_set()
        with patch.object(draw, "prepare_draw_catalog") as prepare:
            small.set_result(worker(root, request, base, cancelled, idle))
            prepare.assert_not_called()
        canvas._refresh_cached_star_field()
        assert canvas._field_coverage is None and not canvas._recent_star_fields
        assert canvas._field_future is wide and canvas._pending_field.radius > request.radius
        worker, root, request, base, token, idle = submit.call_args.args
        assert not token.is_set()
        edge_star = SkyAtlasObject("HIP 17", "Star", 67., 50., request.limit - 0.01, "Hipparcos")
        _write_cache(tmp_path, "hipparcos", 12., [edge_star])
        wide.set_result(worker(root, request, base, token, idle))
        canvas._refresh_cached_star_field()
        assert canvas._field_coverage == request and canvas._field_future is None
        assert any(star.ra_deg == edge_star.ra_deg for star in canvas._field_stars)
    canvas.close()


def test_tycho_identifiers_keep_crossmatches_and_display_flags():
    from photometry_app.core import sky_atlas

    entry = dict(name="TYC 6828-1404-1", ra_deg=267., dec_deg=-24., magnitude=11.69, catalog="Tycho-2",
                 searchable=True, selectable=True)
    with patch.object(sky_atlas, "_resolve_sky_atlas_name_and_aliases", wraps=sky_atlas._resolve_sky_atlas_name_and_aliases) as resolve:
        lone = sky_atlas._cached_star_from_entry(entry)
        resolve.assert_not_called()
        paired = sky_atlas._cached_star_from_entry(dict(entry, aliases=["HIP 123"]))
        resolve.assert_called_once()
    assert (lone.name, lone.aliases, lone.searchable, lone.selectable) == (entry["name"], (), True, True)
    assert {entry["name"], "HIP 123"}.issubset({paired.name, *paired.aliases})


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
    from photometry_app.ui.sky_atlas_draw_catalog import prepare_draw_catalog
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
        result = prepare_draw_catalog((star,), canvas._current_draw_base())
        medium.set_result(result)
        canvas._refresh_cached_star_field()
        assert canvas._field_stars == (star,) and canvas._field_future is deep
        assert canvas._pending_field.limit == 13.
        # A late completion for Mirfak cannot replace the active field after a pan.
        deep.set_result(result)
        canvas._set_camera_target(180., 20., 2., animate=False)
        with patch.object(canvas._field_executor, "submit", return_value=Future()):
            canvas._refresh_cached_star_field()
        assert canvas._field_coverage.limit < 13.
        assert canvas._pending_field.ra == 180.
    canvas.close()


def test_prepared_field_is_reused_and_superseded_reads_cannot_restore_old_base(tmp_path):
    from concurrent.futures import Future
    from PySide6.QtWidgets import QApplication
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings
    from photometry_app.ui.sky_atlas_draw_catalog import prepare_draw_catalog

    app = QApplication.instance() or QApplication([])
    canvas = _night_canvas()
    first = SkyAtlasObject("base", "Star", 51., 50., 2., "named")
    second = SkyAtlasObject("new base", "Star", 51., 50., 1., "named")
    faint = SkyAtlasObject("field", "Star", 51.1, 50., 10., "Tycho-2")
    canvas.set_objects((first,))
    canvas.configure_cached_star_field(tmp_path, 6.5)
    canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=12))
    canvas._set_camera_target(51., 50., 2., animate=False)
    stale = Future()
    stale.set_running_or_notify_cancel()
    with patch.object(canvas._field_executor, "submit", return_value=stale):
        canvas._refresh_cached_star_field()
    obsolete = prepare_draw_catalog((faint,), canvas._current_draw_base())
    canvas.set_objects((second,))
    stale.set_result(obsolete)
    current = Future()
    current.set_result(prepare_draw_catalog((faint,), canvas._current_draw_base()))
    with patch.object(canvas._field_executor, "submit", return_value=current), patch(
        "photometry_app.ui.main_window.prepare_draw_catalog", side_effect=AssertionError("UI rebuilt catalog")
    ):
        canvas._refresh_cached_star_field()
        canvas._refresh_cached_star_field()
        assert canvas._objects == (second, faint)
        assert list(canvas._star_renderer._catalog_cpu_data[:, 9]) == [1., 0.]
        np.testing.assert_array_equal(current.result().vertices[:, 9], [1., 1.])
    canvas.close()


@pytest.mark.parametrize("max_static", [2, 100])
def test_incremental_index_matches_full_catalog_including_selected_faint_star(max_static):
    from photometry_app.ui.sky_atlas_draw_catalog import prepare_base, prepare_draw_catalog

    named = SkyAtlasObject("Bright", "Star", 4., 2., 4., "named", aliases=("HIP 11",))
    duplicate = SkyAtlasObject("hip 11", "Star", 4.001, 2., 4., "Hipparcos")
    anonymous = SkyAtlasObject("TYC 1", "Star", 5., 1., 8., "Tycho-2",
                               searchable=False, label_visible=False, selectable=False)
    selected = SkyAtlasObject("target", "Star", 175., 1., 12., "Tycho-2")
    excluded = SkyAtlasObject("too faint", "Star", 175., 2., 13., "Tycho-2")
    galaxy = SkyAtlasObject("M31", "Galaxy", 10., 40., 3.4, "Messier")
    cloud = SkyAtlasObject("dark", "Nebula", 35., 12., None, "local")
    base = prepare_base((named, galaxy, cloud), 9.5, selected, 6., max_static)
    field = prepare_draw_catalog((anonymous, duplicate, excluded, selected), base)
    full = prepare_draw_catalog((), prepare_base((cloud, selected, excluded, anonymous, galaxy, named),
                                                9.5, selected, 6., max_static))
    assert field.catalog == full.catalog
    assert field.index == full.index
    assert field.static_ids == full.static_ids
    np.testing.assert_array_equal(field.vertices, full.vertices)
    assert selected in field.index.objects and excluded not in field.index.objects
    assert field.index.finite_bins is base.index.finite_bins
    assert field.index.unmeasured_bins is base.index.unmeasured_bins


def test_interleaved_stars_preserve_packed_ids_and_reuse_only_the_common_prefix():
    from photometry_app.ui import sky_atlas_draw_catalog as draw

    def star(name, magnitude, ra):
        return SkyAtlasObject(name, "star", ra, 1., magnitude, "Local")

    base_stars = (star("Bright", 1., 12.), star("A", 5., 13.), star("Z", 5., 14.), star("Dim", 9., 18.))
    extra = (star("M", 5., 20.), star("New", 10., 21.))
    base = draw.prepare_base(base_stars, 12., None, 6., 100)
    with patch.object(draw, "pack_stars", wraps=draw.pack_stars) as pack:
        result = draw.prepare_draw_catalog(extra, base)
        pack.assert_called_once_with((extra[0], base_stars[2], base_stars[3], extra[1]), 2)
    expected = draw.ordered((*base_stars, *extra))
    assert result.static_stars == result.catalog == expected
    np.testing.assert_array_equal(result.vertices, draw.pack_stars(expected))
    np.testing.assert_array_equal(result.vertices[result.arrival_rows, 8], [3, 6])


def test_superseded_field_stops_during_index_preparation(tmp_path):
    from threading import Event
    from photometry_app.ui import sky_atlas_draw_catalog as draw

    base = draw.prepare_base((), 12., None, 6., 100)
    star = SkyAtlasObject("A", "Star", 0., 0., 7., "Local")
    cancel = Event()
    build = draw.build_index

    def supersede(*args, **kwargs):
        cancel.set()
        return build(*args, **kwargs)

    with patch.object(draw, "read_cached_star_field", return_value=(star,)), \
         patch.object(draw, "build_index", side_effect=supersede), patch.object(draw, "pack_stars") as pack:
        assert draw.load_draw_catalog(tmp_path, StarField(0., 0., 3., 12.), base, cancel) is None
        pack.assert_not_called()


def test_worker_completes_if_interactive_paints_continue(tmp_path):
    from threading import Event
    from unittest.mock import Mock
    from photometry_app.ui import sky_atlas_draw_catalog as draw

    base = draw.prepare_base((), 12., None, 6., 100)
    star = SkyAtlasObject("Field star", "Star", 1., 0., 7., "Local")
    paint_idle = Mock(spec=Event)
    paint_idle.is_set.return_value = False
    paint_idle.wait.return_value = False
    with patch.object(draw, "read_cached_star_field", return_value=(star,)):
        field = draw.load_draw_catalog(tmp_path, StarField(1., 0., 3., 12.), base, Event(), paint_idle)
    assert field.catalog == (star,)
    assert paint_idle.wait.called
    assert all(0 < c.kwargs["timeout"] < 1/60 for c in paint_idle.wait.call_args_list)
