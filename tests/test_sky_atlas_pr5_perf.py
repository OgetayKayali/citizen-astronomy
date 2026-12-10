from __future__ import annotations

from datetime import UTC, datetime
import math
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.sky_atlas_sun import daylight_rgb, lighting, terrain_skylight, solar_position
from photometry_app.ui.constellation_overlay import (
    ConstellationDataLoader,
    ConstellationOverlay,
    ConstellationOverlaySettings,
)
from photometry_app.ui.main_window import (
    _SkyAtlasViewWidget,
    _SkyViewCollectDetailWindow,
    _SkyVisibleObject,
)
from photometry_app.ui.sky_atlas_landscape import _panorama, terrain_covers
from photometry_app.ui.sky_view_label_renderer import FontAtlas, GpuLabelDraw, SkyViewLabelRenderer
from photometry_app.ui.sky_view_star_renderer import StarRenderer


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_vectorized_collect_matches_scalar_detail_collect_exact_parity() -> None:
    _app()
    widget = _SkyAtlasViewWidget()
    widget.resize(1280, 720)
    rect = QRectF(0.0, 0.0, 1280.0, 720.0)
    widget.set_observer_context(40.7, -74.0, 10.0, site_name="NY", configured=True)
    widget.set_observation_time(datetime(2026, 7, 14, 4, 30, tzinfo=UTC))

    objs: list[SkyAtlasObject] = []
    # Mix of bright/medium/faint stars, DSOs, and unmeasured nebulae across the sky
    for i in range(180):
        objs.append(
            SkyAtlasObject(
                name=f"Star {i}",
                object_type="Star",
                ra_deg=(220.0 + (i * 7.3) % 90.0) % 360.0,
                dec_deg=-15.0 + (i * 1.1) % 85.0,
                magnitude=0.5 + (i % 24) * 0.4,
                catalog="Local",
                searchable=True,
                label_visible=(i < 25),
                selectable=True,
            )
        )
    for i in range(60):
        objs.append(
            SkyAtlasObject(
                name=f"NGC {100 + i}",
                object_type="Galaxy",
                ra_deg=(225.0 + (i * 5.7) % 80.0) % 360.0,
                dec_deg=-10.0 + (i * 1.6) % 75.0,
                magnitude=None if i % 6 == 0 else (4.0 + (i % 20) * 0.35),
                catalog="NGC",
                searchable=True,
                label_visible=True,
                selectable=True,
            )
        )
    faint_selected = SkyAtlasObject(
        name="Selected Faint",
        object_type="Star",
        ra_deg=265.0,
        dec_deg=28.0,
        magnitude=15.5,
        catalog="Local",
        searchable=True,
        label_visible=True,
        selectable=True,
    )
    objs.append(faint_selected)
    widget.set_objects(tuple(objs))
    widget._selected_object = faint_selected

    try:
        for fov, show_ground in ((60.0, True), (140.0, True), (140.0, False)):
            widget.set_show_ground(show_ground)
            widget._set_camera_state(265.0, 28.0, fov)
            # 1. Vectorized fast path (collect_detail_window is None)
            widget._sky_view_collect_detail_window = None
            widget._visible_objects_cache_key = None
            vec_res = [
                (v.sky_object, v.x, v.y, v.visibility_alpha, v.magnitude, v.altitude_deg, v.is_star)
                for v in widget._collect_visible_objects(rect)
            ]

            # 2. Scalar reference path (collect_detail_window active)
            widget._sky_view_collect_detail_window = _SkyViewCollectDetailWindow()
            widget._visible_objects_cache_key = None
            ref_res = [
                (v.sky_object, v.x, v.y, v.visibility_alpha, v.magnitude, v.altitude_deg, v.is_star)
                for v in widget._collect_visible_objects(rect)
            ]
            widget._sky_view_collect_detail_window = None

            assert len(vec_res) == len(ref_res), f"Count mismatch at fov={fov} ground={show_ground}"
            assert len(vec_res) > 10
            for (vo, vx, vy, va, vm, valt, vs), (ro, rx, ry, ra, rm, ralt, rs) in zip(vec_res, ref_res, strict=True):
                assert vo is ro
                assert vs is rs
                assert abs(vx - rx) <= 1.0e-4
                assert abs(vy - ry) <= 1.0e-4
                assert abs(va - ra) <= 1.0e-6
                assert abs(vm - rm) <= 1.0e-6
                assert abs(valt - ralt) <= 1.0e-4
    finally:
        widget.close()


def test_lazy_hit_grid_defers_insert_during_paint_and_materializes_on_pick() -> None:
    _app()
    widget = _SkyAtlasViewWidget()
    widget.resize(640, 420)
    widget.set_show_ground(False)
    faint_star = SkyAtlasObject(
        name="HIP 999999",
        object_type="Star",
        ra_deg=83.8,
        dec_deg=-5.0,
        magnitude=7.5,
        catalog="Hipparcos",
        searchable=False,
        label_visible=False,
        selectable=False,
    )
    bright_dso = SkyAtlasObject(
        name="M 42",
        object_type="Nebula",
        ra_deg=83.82,
        dec_deg=-5.39,
        magnitude=4.0,
        catalog="Messier",
        searchable=True,
        label_visible=True,
        selectable=True,
    )
    widget.set_objects((faint_star, bright_dso))
    rich_objects = [_SkyVisibleObject(bright_dso, 180.0, 160.0, 1.0, 4.0, 45.0)]
    all_visible = [_SkyVisibleObject(faint_star, 250.0, 210.0, 0.85, 7.5, 45.0), *rich_objects]

    image = QImage(640, 420, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    try:
        with patch.object(widget._star_hit_grid, "insert", wraps=widget._star_hit_grid.insert) as spy_insert:
            widget._draw_object_overlays(
                painter,
                rich_objects,
                QRectF(0.0, 0.0, 640.0, 420.0),
                draw_star_sprites=False,
                ground_geometry=None,
                all_visible_objects=all_visible,
            )
            # Zero hit-grid insertions happen during paintGL!
            assert spy_insert.call_count == 0
            assert widget._pending_hit_targets_dirty is True

            # Picking materializes lazily and finds both fast-path star and rich DSO.
            assert widget._object_at_position(250.0, 210.0) is faint_star
            assert spy_insert.call_count == 2
            assert widget._pending_hit_targets_dirty is False
            assert widget._object_at_position(180.0, 160.0) is bright_dso
            assert spy_insert.call_count == 2  # Already materialized, no duplicate rebuild.
    finally:
        painter.end()
        widget.close()


def test_compact_radius_for_magnitude_matches_appearance_without_replace() -> None:
    renderer = StarRenderer()
    with patch("photometry_app.ui.sky_view_star_renderer.replace", side_effect=AssertionError("must not call replace")):
        for mag in (-1.4, 0.0, 2.5, 5.5, 8.0, 11.5):
            for vis in (0.0, 0.05, 0.5, 1.0):
                fast_r = renderer.compact_radius_for_magnitude(mag, visibility=vis)
                assert fast_r >= 0.0

    for mag in (-1.4, 0.0, 2.5, 5.5, 8.0, 11.5):
        for vis in (0.0, 0.05, 0.5, 1.0):
            ref = renderer.appearance_for_magnitude(mag, visibility=vis)
            expected = ref.compact_radius_px if (ref.visible and ref.compact_radius_px > 0.0) else 0.0
            assert renderer.compact_radius_for_magnitude(mag, visibility=vis) == pytest.approx(expected, abs=1.0e-7)


def test_label_renderer_mid_frame_atlas_overflow_resets_and_keeps_labels() -> None:
    _app()
    renderer = SkyViewLabelRenderer()
    renderer.atlas = FontAtlas(width=128, height=56)
    font = QFont("Segoe UI")
    font.setPointSizeF(10.0)
    color = QColor(240, 240, 255, 255)
    # Fill most of the small atlas with earlier labels first
    for idx in range(6):
        renderer.atlas.sprite(font, f"OldLabel {idx}")
    # Now pack a new label that overflows mid-frame
    new_labels = (
        GpuLabelDraw(font, 10.0, 20.0, "FreshAlpha", color),
        GpuLabelDraw(font, 50.0, 40.0, "FreshBeta", color),
    )
    packed = renderer.pack_instances(new_labels)
    assert packed.shape[0] == 2


def test_constellation_loader_throttles_stat_and_faded_labels_skip_fallback() -> None:
    _app()
    loader = ConstellationDataLoader()
    first = loader.load()
    with patch.object(loader, "_source_key", side_effect=AssertionError("should not stat within throttle window")):
        second = loader.load()
    assert first is second
    assert loader.last_cache_status == "hit"

    overlay = ConstellationOverlay(data_loader=loader)
    scene = SimpleNamespace(
        viewport_rect=QRectF(0.0, 0.0, 800.0, 450.0),
        device_pixel_ratio=1.0,
        field_width_deg=165.0,  # >= 148 deg -> labels completely faded out
        field_height_deg=92.0,
        camera_forward=(0.0, 1.0, 0.0),
        camera_up=(0.0, 0.0, 1.0),
        equatorial_to_horizon_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    settings = ConstellationOverlaySettings(enabled=True, show_lines=False, show_labels=True)
    image = QImage(800, 450, QImage.Format.Format_RGBA8888)
    image.fill(0)
    painter = QPainter(image)
    try:
        with patch.object(
            overlay._label_renderer,
            "draw",
            side_effect=AssertionError("faded-out labels should not fall back to CPU draw"),
        ):
            metrics = overlay.draw(painter, scene, settings, gpu_label_drawer=lambda *_args: True)
        assert metrics.drawn_label_count == 0
    finally:
        painter.end()


def test_float32_daylight_rgb_and_terrain_covers_alpha_array() -> None:
    light = lighting(15.0, 3, True)
    up_2d = np.linspace(0.0, 1.0, 120, dtype=np.float32).reshape((10, 12))
    cos_2d = np.linspace(-0.5, 0.99, 120, dtype=np.float32).reshape((10, 12))
    rgb = daylight_rgb(up_2d, cos_2d, 15.0, light)
    assert rgb.shape == (10, 12, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 50

    # Scalar up + 1D cosine path used by terrain_skylight
    sun = solar_position(datetime(2026, 7, 14, 15, 0, tzinfo=UTC), ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    skylight = terrain_skylight(sun, light)
    assert skylight.haze >= 0.0

    # Verify terrain_covers uses pre-extracted alpha ndarray without calling PIL.Image.load()
    pano = _panorama()
    assert pano is not None
    assert pano.alpha.dtype == np.uint8
    assert pano.alpha.ndim == 2
    with patch.object(pano.pixels, "load", side_effect=AssertionError("terrain_covers must not call PIL load()")):
        covered = terrain_covers((0.0, math.cos(math.radians(2.0)), math.sin(math.radians(2.0))))
        assert isinstance(covered, bool)


def test_live_gl_star_shader_and_tonemap_discard_render_cleanly() -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().casefold() == "offscreen":
        pytest.skip("Live QOpenGLWidget rendering requires a native OpenGL platform")
    _app()
    widget = _SkyAtlasViewWidget()
    widget.resize(640, 360)
    stars = tuple(
        SkyAtlasObject(
            name=f"Bright {i}",
            object_type="Star",
            ra_deg=(85.0 + i * 2.5) % 360.0,
            dec_deg=15.0 + (i % 5) * 2.0,
            magnitude=0.2 + i * 0.4,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        for i in range(12)
    )
    widget.set_objects(stars)
    widget.set_show_ground(False)
    widget.set_atmosphere_enabled(True)
    widget.set_milky_way_enabled(True)
    widget.set_milky_way_render_mode("full")
    widget.set_show_equatorial_grid(True)
    widget.set_show_constellation_lines(True)
    widget._set_camera_state(95.0, 20.0, 50.0)
    widget.show()
    QApplication.processEvents()
    try:
        img = widget.grabFramebuffer()
        assert not img.isNull()
        assert widget._star_renderer.available is True
        assert not widget._sky_view_star_renderer_disabled_for_session
        conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
        arr = np.frombuffer(conv.constBits(), dtype=np.uint8).reshape((conv.height(), conv.bytesPerLine()))
        rgba = np.array(arr[:, : conv.width() * 4].reshape((conv.height(), conv.width(), 4)), copy=True)
        # Stars should produce bright non-zero pixels and keep opaque framebuffer alpha across the sky.
        assert int(rgba[:, :, :3].max()) > 150
        assert float(np.median(rgba[:, :, 3])) == 255.0
    finally:
        widget.close()
        QApplication.processEvents()
