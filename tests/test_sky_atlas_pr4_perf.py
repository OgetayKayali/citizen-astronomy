from __future__ import annotations

from datetime import UTC, datetime, timedelta
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.ui.constellation_overlay import (
    ConstellationOverlay,
    ConstellationOverlaySettings,
)
from photometry_app.ui.main_window import _SkyAtlasViewWidget
from photometry_app.ui.sky_view_grid import (
    build_grid_path,
    compute_viewport_grid_annotations,
)
from photometry_app.ui.sky_view_line_renderer import (
    SkyViewLineCameraUniforms,
    SkyViewLineDrawBatch,
    SkyViewLineLayerStyle,
    SkyViewLineRenderer,
    build_spherical_grid_segments,
)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_build_spherical_grid_segments_equatorial_and_horizon_unit_vectors() -> None:
    eq_segs = build_spherical_grid_segments(
        (0.0, 90.0),
        (-30.0, 0.0, 30.0, 90.0, -90.0),
        lat_min_deg=-90.0,
        lat_max_deg=90.0,
        lon_min_deg=0.0,
        lon_max_deg=360.0,
        angular_pitch_deg=30.0,
        coordinate_system="equatorial",
    )
    assert eq_segs.dtype == np.float32
    assert eq_segs.ndim == 3 and eq_segs.shape[1:] == (2, 3)
    assert eq_segs.shape[0] > 20
    norms = np.linalg.norm(eq_segs.reshape((-1, 3)), axis=1)
    assert np.allclose(norms, 1.0, atol=1.0e-5)
    # First meridian (RA=0, Dec=-90 -> -60): starts at (0, 0, -1), moves along +X (cos Dec, 0, sin Dec)
    assert np.allclose(eq_segs[0, 0], (0.0, 0.0, -1.0), atol=1.0e-5)
    assert np.allclose(eq_segs[0, 1], (math.cos(math.radians(-60.0)), 0.0, math.sin(math.radians(-60.0))), atol=1.0e-5)

    hor_segs = build_spherical_grid_segments(
        (0.0, 90.0),
        (0.0,),
        lat_min_deg=0.0,
        lat_max_deg=90.0,
        lon_min_deg=0.0,
        lon_max_deg=180.0,
        angular_pitch_deg=45.0,
        coordinate_system="horizon",
    )
    assert hor_segs.dtype == np.float32
    # Az=0, Alt=0 is North = (0, 1, 0); Az=90, Alt=0 is East = (1, 0, 0).
    assert np.allclose(hor_segs[0, 0], (0.0, 1.0, 0.0), atol=1.0e-5)
    # Second meridian starts at index 2 (since lat 0..90 with pitch 45 has 4 segments min -> index 4)
    assert np.allclose(hor_segs[4, 0], (1.0, 0.0, 0.0), atol=1.0e-5)

    empty = build_spherical_grid_segments((), (), coordinate_system="equatorial")
    assert empty.shape == (0, 2, 3)


def test_build_spherical_grid_segments_deep_zoom_bounded_count() -> None:
    segs = build_spherical_grid_segments(
        (359.5, 359.75, 0.0, 0.25, 0.5),
        (19.5, 19.75, 20.0, 20.25, 20.5),
        lat_min_deg=18.5,
        lat_max_deg=21.5,
        lon_min_deg=-1.5,
        lon_max_deg=1.5,
        angular_pitch_deg=0.1,
        coordinate_system="equatorial",
    )
    assert 100 < segs.shape[0] < 1000
    assert np.all(np.isfinite(segs))


def test_compute_viewport_grid_annotations_matches_build_grid_path_across_views() -> None:
    _app()
    widget = _SkyAtlasViewWidget()
    rect = QRectF(0.0, 0.0, 1280.0, 720.0)
    widget.resize(1280, 720)

    test_cases = (
        # (center_ra, center_dec, fov_deg, coord_sys)
        (140.0, 25.0, 60.0, "equatorial"),
        (1.5, 12.0, 45.0, "equatorial"),      # RA 0h seam wrap
        (45.0, 82.0, 35.0, "equatorial"),     # North Celestial Pole + closed polar ring
        (120.0, 35.0, 2.0, "equatorial"),     # Deep zoom arcminute labels
        (180.0, 35.0, 60.0, "horizon"),       # Horizon Alt/Az
    )

    for ra_deg, dec_deg, fov_deg, coord_sys in test_cases:
        widget._set_camera_state(ra_deg, dec_deg, fov_deg)
        field_height = widget._field_height_deg(rect)
        lon_step = widget._grid_axis_step(fov_deg)
        lat_step = widget._grid_axis_step(field_height)

        if coord_sys == "equatorial":
            lon_values = widget._equatorial_grid_ra_values(rect, lon_step)
            lat_values = widget._equatorial_grid_dec_values(rect, lat_step)
            latitudes, lon_bounds, pitch = widget._grid_sampling_window(
                rect, widget._center_ra_deg, widget._center_dec_deg
            )
            projector = widget._make_equatorial_projector(rect, widget._GRID_PROJECTION_MARGIN)
            curves = []
            coords = []
            for lon in lon_values:
                curves.append(tuple(projector(lon, lat) for lat in latitudes))
                coords.append(("RA", lon))
            for lat in lat_values:
                if abs(abs(lat) - 90.0) <= 1.0e-9:
                    continue
                curves.append(
                    tuple(projector(lon % 360.0, lat) for lon in widget._grid_parallel_samples(lon_bounds, lat, pitch))
                )
                coords.append(("Dec", lat))
            lon_axis, lat_axis = "RA", "Dec"
        else:
            lon_values = widget._horizon_grid_azimuth_values(rect, lon_step)
            lat_values = widget._horizon_grid_altitude_values(rect, lat_step)
            center_alt = math.degrees(math.asin(max(-1.0, min(1.0, widget._camera_forward[2]))))
            latitudes, lon_bounds, pitch = widget._grid_sampling_window(
                rect, widget._current_view_azimuth_deg(), center_alt
            )
            projector = widget._make_horizon_projector(rect, widget._GRID_PROJECTION_MARGIN)
            curves = []
            coords = []
            for lon in lon_values:
                curves.append(tuple(projector(widget._horizon_vector_from_az_alt(lon, lat)) for lat in latitudes))
                coords.append(("Az", lon))
            for lat in lat_values:
                if abs(abs(lat) - 90.0) <= 1.0e-9:
                    continue
                curves.append(
                    tuple(
                        projector(widget._horizon_vector_from_az_alt(lon, lat))
                        for lon in widget._grid_parallel_samples(lon_bounds, lat, pitch)
                    )
                )
                coords.append(("Alt", lat))
            lon_axis, lat_axis = "Az", "Alt"

        _path, ref_annotations = build_grid_path(
            curves,
            coords,
            rect,
            (fov_deg / rect.width(), field_height / rect.height()),
        )
        camera = widget._sky_view_line_camera_uniforms(rect, coordinate_system=coord_sys)
        fast_annotations = compute_viewport_grid_annotations(
            rect=rect,
            cam_forward=camera.cam_forward,
            cam_right=camera.cam_right,
            cam_up=camera.cam_up,
            half_width_rad=camera.half_horizontal_fov_rad,
            half_height_rad=camera.half_vertical_fov_rad,
            lon_axis=lon_axis,
            lat_axis=lat_axis,
            lon_values=lon_values,
            lat_values=lat_values,
            coordinate_system=coord_sys,
        )

        ref_by_text = {ann.text: ann.anchors for ann in ref_annotations}
        fast_by_text = {ann.text: ann.anchors for ann in fast_annotations}
        assert set(fast_by_text.keys()) == set(ref_by_text.keys()), (
            f"Label mismatch for {coord_sys} ({ra_deg}, {dec_deg}, fov={fov_deg}): "
            f"missing={set(ref_by_text) - set(fast_by_text)} extra={set(fast_by_text) - set(ref_by_text)}"
        )
        for text, ref_anchors in ref_by_text.items():
            fast_anchors = fast_by_text[text]
            assert fast_anchors
            # Every primary reference anchor should have a close match in fast_anchors.
            rx, ry = ref_anchors[0]
            on_edge = (
                abs(rx - rect.left()) < 1.0
                or abs(rx - rect.right()) < 1.0
                or abs(ry - rect.top()) < 1.0
                or abs(ry - rect.bottom()) < 1.0
            )
            min_dist = min(math.hypot(fx - rx, fy - ry) for fx, fy in fast_anchors)
            tol = 2.5 if on_edge else 12.0
            assert min_dist <= tol, f"Anchor drift {min_dist:.2f}px for {text} in {coord_sys} fov={fov_deg}"


def test_constellation_overlay_gpu_line_drawer_skips_cpu_line_projection() -> None:
    _app()
    overlay = ConstellationOverlay()
    scene = SimpleNamespace(
        viewport_rect=QRectF(0.0, 0.0, 800.0, 450.0),
        device_pixel_ratio=1.0,
        field_width_deg=90.0,
        field_height_deg=50.0,
        camera_forward=(0.0, 1.0, 0.0),
        camera_up=(0.0, 0.0, 1.0),
        equatorial_to_horizon_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    settings = ConstellationOverlaySettings(enabled=True, show_lines=True, show_labels=True)
    image = QImage(800, 450, QImage.Format.Format_RGBA8888)
    image.fill(0)

    gpu_calls: list[int] = []

    def _gpu_lines(data, _settings, _rect) -> int:
        count = int(data.line_unit_vectors.shape[0])
        gpu_calls.append(count)
        return count

    painter = QPainter(image)
    try:
        with patch.object(overlay, "_project_lines", side_effect=AssertionError("CPU _project_lines should be skipped")):
            metrics = overlay.draw(painter, scene, settings, gpu_line_drawer=_gpu_lines)
    finally:
        painter.end()

    assert len(gpu_calls) == 1
    assert metrics.drawn_line_count == gpu_calls[0]
    assert metrics.drawn_line_count > 300
    assert metrics.projected_line_count == 0
    assert metrics.drawn_label_count > 0

    # Verify seamless CPU fallback when gpu_line_drawer declines by returning None.
    painter = QPainter(image)
    try:
        fallback_metrics = overlay.draw(painter, scene, settings, gpu_line_drawer=lambda *_args: None)
    finally:
        painter.end()

    assert fallback_metrics.drawn_line_count > 0
    assert fallback_metrics.projected_line_count == fallback_metrics.drawn_line_count


def test_sky_view_gl_lines_env_opt_out_and_raster_fallback() -> None:
    _app()
    default_widget = _SkyAtlasViewWidget()
    assert default_widget._sky_view_gl_lines_requested is True

    with patch.dict(os.environ, {"CITIZEN_PHOTOMETRY_SKY_VIEW_GL_LINES": "0"}):
        opt_out_widget = _SkyAtlasViewWidget()
    assert opt_out_widget._sky_view_gl_lines_requested is False

    # Raster QPainter(QImage) must always fall back to CPU QPainter grid path.
    image = QImage(320, 200, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    try:
        assert default_widget._can_use_gpu_lines(painter) is False
    finally:
        painter.end()


def test_sky_view_line_renderer_unavailable_returns_false_cleanly() -> None:
    renderer = SkyViewLineRenderer()
    assert renderer.available is False
    assert renderer.initialize(None) is False
    camera = SkyViewLineCameraUniforms(
        viewport_rect=QRectF(0.0, 0.0, 640.0, 360.0),
        device_pixel_ratio=1.0,
        cam_forward=(0.0, 1.0, 0.0),
        cam_right=(1.0, 0.0, 0.0),
        cam_up=(0.0, 0.0, 1.0),
        half_horizontal_fov_rad=math.radians(30.0),
        half_vertical_fov_rad=math.radians(17.0),
    )
    batch = SkyViewLineDrawBatch(
        mesh_key=("test-mesh",),
        segments_provider=lambda: np.zeros((1, 2, 3), dtype=np.float32),
        camera=camera,
        style=SkyViewLineLayerStyle(color=QColor(255, 255, 255, 128)),
    )
    assert renderer.draw_batches((batch,)) is False
    assert renderer.metrics.backend == "cpu"


def test_live_gl_grids_and_constellations_vbo_cache_and_render() -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().casefold() == "offscreen":
        pytest.skip("Live QOpenGLWidget rendering requires a native OpenGL platform")
    _app()
    widget = _SkyAtlasViewWidget()
    widget.resize(640, 360)
    widget.set_show_equatorial_grid(True)
    widget.set_show_alt_az_grid(True)
    widget.set_show_constellation_lines(True)
    widget._set_camera_state(90.0, 20.0, 60.0)
    widget.show()
    QApplication.processEvents()
    try:
        img_gpu = widget.grabFramebuffer()
        assert not img_gpu.isNull()
        assert widget._gl_line_renderer.available is True
        assert not widget._sky_view_gl_lines_disabled_for_session
        assert len(widget._grid_annotation_bounds) > 0
        # Expect cached VBOs for constellations + equatorial grid + alt/az grid.
        initial_keys = set(widget._gl_line_renderer.vbo_cache_keys)
        assert len(initial_keys) >= 3

        # Advance sidereal time (like 600x playback) and pan camera: zero VBO misses on wide full-sphere meshes!
        widget.set_observation_time(widget._observation_time_utc + timedelta(minutes=20))
        widget._set_camera_state(105.0, 28.0, 60.0)
        _img_after_pan = widget.grabFramebuffer()
        assert widget._gl_line_renderer.metrics.vbo_cache_misses == 0
        assert widget._gl_line_renderer.metrics.vbo_cache_hits >= 1
        assert set(widget._gl_line_renderer.vbo_cache_keys) == initial_keys

        # Deep zoom (2 deg) exercises local padded spherical patch and reuses it on small pan!
        widget._set_camera_state(105.0, 28.0, 2.0)
        _img_zoom = widget.grabFramebuffer()
        assert any(key[0] == "grid-patch-v1" for key in widget._gl_line_renderer.vbo_cache_keys)
        widget._set_camera_state(105.15, 28.08, 2.0)
        _img_zoom_small_pan = widget.grabFramebuffer()
        assert widget._gl_line_renderer.metrics.vbo_cache_misses == 0
        assert widget._gl_line_renderer.metrics.vbo_cache_hits >= 1
    finally:
        widget.close()
        QApplication.processEvents()
