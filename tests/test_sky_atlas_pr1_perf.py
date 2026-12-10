from __future__ import annotations

import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.ui.gl_runtime import GL_DEBUG_ENV_VAR, get_gl_integerv, gl_debug_errors_enabled
from photometry_app.ui.main_window import _OpenGLAtmosphereMaskLayer, _SkyAtlasViewWidget
from photometry_app.ui.moon_system import MoonRendererGL
from photometry_app.ui.sky_view_label_renderer import SkyViewLabelRenderer
from photometry_app.ui.sky_view_milky_way_gl import OpenGLMilkyWayLayer
from photometry_app.ui.sky_view_star_renderer import StarRenderer

_APP = QApplication.instance() or QApplication([])


class SkyAtlasPr1PerfTests(unittest.TestCase):
    def test_gl_atmosphere_enabled_by_default_with_env_opt_out(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(_SkyAtlasViewWidget._SKY_VIEW_GL_ATMOSPHERE_ENV_VAR, None)
            widget = _SkyAtlasViewWidget()
            try:
                self.assertTrue(widget._sky_view_gl_atmosphere_requested)
            finally:
                widget.close()

        with patch.dict(os.environ, {_SkyAtlasViewWidget._SKY_VIEW_GL_ATMOSPHERE_ENV_VAR: "0"}):
            widget = _SkyAtlasViewWidget()
            try:
                self.assertFalse(widget._sky_view_gl_atmosphere_requested)
            finally:
                widget.close()

    def test_msaa_defaults_to_zero_and_honors_env_override(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CITIZEN_PHOTOMETRY_SKY_VIEW_GL_SAMPLES", None)
            widget = _SkyAtlasViewWidget()
            try:
                self.assertEqual(widget.format().samples(), 0)
            finally:
                widget.close()

        with patch.dict(os.environ, {"CITIZEN_PHOTOMETRY_SKY_VIEW_GL_SAMPLES": "4"}):
            widget = _SkyAtlasViewWidget()
            try:
                self.assertEqual(widget.format().samples(), 4)
            finally:
                widget.close()

    def test_horizon_atmosphere_fallback_reuses_cached_sky_clip_and_skips_daylight(self) -> None:
        widget = _SkyAtlasViewWidget()
        try:
            widget.resize(640, 420)
            widget.set_observer_context(35.0, -105.0, 1500.0, configured=True)
            widget.set_observation_time(datetime(2026, 5, 21, 6, 0, tzinfo=UTC))  # night in NM
            widget._set_camera_orientation_state(
                widget._horizon_vector_from_az_alt(180.0, 5.0),
                (0.0, 0.0, 1.0),
                60.0,
            )
            rect = QRectF(0.0, 0.0, 640.0, 420.0)
            ground_path = widget._ground_mask_path(rect)
            self.assertIsNotNone(ground_path)
            image = QImage(640, 420, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(0)
            with QPainter(image) as painter:
                with patch.object(
                    widget,
                    "_full_rect_path",
                    side_effect=AssertionError("should reuse cached geometry.sky_clip_path"),
                ):
                    widget._draw_horizon_atmosphere(painter, rect, ground_path=ground_path)

            # In broad daylight (night_fraction ~ 0), _draw_horizon_atmosphere should early-out.
            widget.set_observation_time(datetime(2026, 5, 21, 19, 0, tzinfo=UTC))  # midday in NM
            self.assertLess(widget._sunlight.night_fraction, 1.0e-6)
            with QPainter(image) as painter:
                with patch.object(
                    widget,
                    "_horizon_atmosphere_image",
                    side_effect=AssertionError("daylight should skip night skyglow image"),
                ):
                    widget._draw_horizon_atmosphere(painter, rect, ground_path=ground_path)
        finally:
            widget.close()

    def test_get_gl_integerv_handles_numpy_array_without_retry(self) -> None:
        class FakeGl:
            def __init__(self) -> None:
                self.calls = 0

            def glGetIntegerv(self, enum_value: int, out=None):
                self.calls += 1
                if out is not None:
                    raise AssertionError("should not fall back to 2-arg call for ndarray")
                if enum_value == 0x0BA2:
                    return np.array([0, 0, 3840, 2160], dtype=np.int32)
                return np.int32(7)

        gl = FakeGl()
        self.assertEqual(get_gl_integerv(gl, 0x0BA2, 4), [0, 0, 3840, 2160])
        self.assertEqual(get_gl_integerv(gl, 0x8B8D, 1), [7])
        self.assertEqual(gl.calls, 2)

        class TwoArgGl:
            def glGetIntegerv(self, enum_value: int, out=None):
                if out is None:
                    raise TypeError("needs buffer")
                for i in range(len(out)):
                    out[i] = 10 + i

        self.assertEqual(get_gl_integerv(TwoArgGl(), 0x0BA2, 4), [10, 11, 12, 13])

    def test_per_frame_gl_error_checks_gated_behind_debug_env(self) -> None:
        class FakeFunctions:
            def __init__(self) -> None:
                self.calls = 0

            def glGetError(self) -> int:
                self.calls += 1
                return 0x0502

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(GL_DEBUG_ENV_VAR, None)
            self.assertFalse(gl_debug_errors_enabled())
            fns = FakeFunctions()
            _OpenGLAtmosphereMaskLayer()._check_gl_error(fns, "test")
            OpenGLMilkyWayLayer()._check_gl_error(fns, "test")
            MoonRendererGL()._check_gl_error(fns, "test")

            star = StarRenderer()
            star._functions = fns
            star._gl = MagicMock()
            star._gl_vao_id = 11
            star._ensure_vao_bound()
            star._check_gl_error("test")

            label = SkyViewLabelRenderer()
            label._functions = fns
            label._gl = MagicMock()
            label._gl_vao_id = 12
            label._ensure_vao_bound()

            self.assertEqual(fns.calls, 0)

        with patch.dict(os.environ, {GL_DEBUG_ENV_VAR: "1"}):
            self.assertTrue(gl_debug_errors_enabled())
            fns = FakeFunctions()
            with self.assertRaises(RuntimeError):
                _OpenGLAtmosphereMaskLayer()._check_gl_error(fns, "test")
            self.assertGreaterEqual(fns.calls, 1)

    def test_simulation_ticks_preserve_alt_az_grid_and_quantize_equatorial_grid(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CITIZEN_PHOTOMETRY_SKY_VIEW_TIMING": "1",
                "CITIZEN_PHOTOMETRY_SKY_VIEW_GRID_DETAIL": "1",
            },
        ):
            widget = _SkyAtlasViewWidget()
        try:
            rect = QRectF(0.0, 0.0, 1280.0, 720.0)
            widget.resize(1280, 720)
            widget.set_observer_context(35.0, -105.0, 1500.0, configured=True)
            t0 = datetime(2026, 5, 21, 4, 0, tzinfo=UTC)
            widget.set_observation_time(t0)
            widget._set_camera_state(303.224, 38.857, 60.0)
            widget.set_show_equatorial_grid(True)
            widget.set_show_alt_az_grid(True)

            image = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(0)
            with QPainter(image) as painter:
                # Initial draw: 1 miss for each grid.
                widget._draw_grid(painter, rect)
                alt_az_entry = widget._alt_az_projected_grid_cache
                eq_entry = widget._equatorial_projected_grid_cache
                self.assertIsNotNone(alt_az_entry)
                self.assertIsNotNone(eq_entry)

                # Small 1x tick (16 ms => 0.00007 deg << 0.15 px): BOTH caches must hit.
                widget.set_simulation_frame_time(t0 + timedelta(milliseconds=16), time_rate=1.0, playing=True)
                self.assertIs(widget._alt_az_projected_grid_cache, alt_az_entry)
                self.assertIs(widget._equatorial_projected_grid_cache, eq_entry)
                widget._draw_grid(painter, rect)

                # Large 600x tick (+10 min => 2.5 deg >> 0.15 px): equatorial misses, Alt/Az STILL hits!
                widget.set_simulation_frame_time(t0 + timedelta(minutes=10), time_rate=600.0, playing=True)
                self.assertIs(widget._alt_az_projected_grid_cache, alt_az_entry)
                self.assertIsNone(widget._equatorial_projected_grid_cache)
                widget._draw_grid(painter, rect)

            timing = widget._sky_view_timing_window
            assert timing is not None
            self.assertEqual(timing.alt_az_grid_detail.projected_cache_miss_count, 1)
            self.assertEqual(timing.alt_az_grid_detail.projected_cache_hit_count, 2)
            self.assertEqual(timing.equatorial_grid_detail.projected_cache_miss_count, 2)
            self.assertEqual(timing.equatorial_grid_detail.projected_cache_hit_count, 1)
        finally:
            widget.close()


if __name__ == "__main__":
    unittest.main()
