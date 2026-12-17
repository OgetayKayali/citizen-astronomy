from datetime import UTC, datetime

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas import SkyAtlasObject, load_sky_atlas_objects
from photometry_app.ui.main_window import _SkyAtlasViewWidget


@pytest.fixture
def atlas():
    app = QApplication.instance() or QApplication([])
    view = _SkyAtlasViewWidget()
    view.resize(1000, 640)
    view.set_observer_context(41.0, -74.0, 100, configured=True)
    view.set_observation_time(datetime(2026, 12, 6, 4, tzinfo=UTC))
    view.set_show_ground(False)
    view._set_camera_state(83.8, -5.0, 60.0)
    yield view
    view.close()
    app.processEvents()


def test_bortle_changes_visible_objects_in_the_same_orion_field(atlas):
    packaged = load_sky_atlas_objects(enabled_deep_sky_catalogs={"Messier"})
    # The small packaged fallback contains only bright named stars. Sample the
    # fainter range without requiring a downloaded stellar catalog in CI.
    faint = tuple(
        SkyAtlasObject(f"Field {i}", "Star", 84.0 + i / 8, -5.0, 3.5 + i / 8, "test")
        for i in range(28)
    )
    atlas.set_objects((*packaged, *faint))
    rect = QRectF(atlas.rect())
    counts = []
    for bortle in (1, 5, 9):
        atlas.set_bortle_class(bortle)
        visible = [item for item in atlas._collect_visible_objects(rect) if item.visibility_alpha >= 0.08]
        stars = sum(item.sky_object.object_type.casefold() == "star" for item in visible)
        counts.append((stars, len(visible) - stars))
    assert counts[0][0] > counts[1][0] > counts[2][0]
    assert counts[0][1] > counts[2][1]
    atlas.set_atmosphere_enabled(False)
    assert len([item for item in atlas._collect_visible_objects(rect) if item.visibility_alpha >= 0.08]) == sum(counts[0])


def test_skyglow_updates_selection_candidates_without_changing_catalog_limit(atlas):
    atlas._star_magnitude_limit = 13.0
    star = SkyAtlasObject("Test star", "Star", 83.8, -5.0, 5.1, "test")
    nebula = SkyAtlasObject("Nebula", "Dark Nebula", 84.0, -5.0, None, "LDN")
    unclassified = SkyAtlasObject("NGC 2234", "-", 97.325, 16.683, None, "NGC")
    atlas.set_objects((star, nebula, unclassified))
    atlas.set_bortle_class(1)
    visible = atlas._collect_visible_objects(atlas._view_rect())
    target = next(item for item in visible if item.sky_object == star)
    atlas._star_hit_grid.insert(target.x, target.y, 5.0, star)
    assert atlas._object_at_position(target.x, target.y) == star
    atlas._star_renderer._available = True
    atlas._star_renderer._use_instancing = True
    assert [hit[-1] for hit in atlas._static_gpu_star_hit_candidates(target.x, target.y)] == [star]
    atlas.set_bortle_class(9)
    assert atlas._object_at_position(target.x, target.y) is None
    assert not atlas._static_gpu_star_hit_candidates(target.x, target.y)
    assert not atlas._is_object_visible_at_current_zoom(star)
    assert not atlas._is_object_visible_at_current_zoom(nebula)
    assert not atlas._is_object_visible_at_current_zoom(unclassified)
    assert atlas._collect_visible_objects(atlas._view_rect()) == []
    assert atlas._star_magnitude_limit == 13.0
    assert atlas._star_visible_magnitude_limit_for_current_fov(60.0) == pytest.approx(3.2)
    assert atlas._star_visible_magnitude_limit_for_current_fov(2.0) > 9.5
    atlas.set_atmosphere_enabled(False)
    assert atlas._star_visible_magnitude_limit_for_current_fov(2.0) == pytest.approx(13.0)
    assert atlas._is_object_visible_at_current_zoom(star)
    assert atlas._is_object_visible_at_current_zoom(nebula)


def test_extinction_requires_horizon_and_atmosphere(atlas):
    # With Horizon hidden (show_ground=False), stars stay uniformly bright above and below 0°.
    assert atlas._atmospheric_extinction_alpha(80.0) == 1.0
    assert atlas._atmospheric_extinction_alpha(4.0) == 1.0
    assert atlas._atmospheric_extinction_alpha(-25.0) == 1.0

    # With Horizon enabled and Atmosphere enabled, low-altitude extinction applies above the horizon.
    atlas.set_show_ground(True)
    assert atlas._atmospheric_extinction_alpha(4.0) < atlas._atmospheric_extinction_alpha(80.0)
    assert atlas._atmospheric_extinction_alpha(-25.0) == 0.0

    # Disabling Atmosphere removes extinction even with the Horizon enabled.
    atlas.set_atmosphere_enabled(False)
    assert atlas._atmospheric_extinction_alpha(4.0) == 1.0


def test_atmosphere_gates_scintillation_and_preserves_twinkle_preference(atlas):
    star = SkyAtlasObject("Bright star", "Star", 84.0, -5.0, 1.0, "test")
    atlas._star_twinkle_amount = 0.63
    atlas._twinkle_frame_index = 30
    gain = atlas._twinkle_gain(star, 8.0, 1.0)
    assert gain < 1.0
    atlas.set_atmosphere_enabled(False)
    assert atlas._effective_star_twinkle_amount() == 0.0
    assert atlas._twinkle_gain(star, 8.0, 1.0) == 1.0
    atlas.set_atmosphere_enabled(True)
    assert atlas._effective_star_twinkle_amount() == 0.63
    assert atlas._twinkle_gain(star, 8.0, 1.0) == gain
