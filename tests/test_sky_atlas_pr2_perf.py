from __future__ import annotations

from dataclasses import replace
import math
import os
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from astropy.utils import iers
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QToolButton

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.variable_ephemeris import _observer_location, _sample_tonight_schedule
from photometry_app.ui.main_window import _SkyAtlasOverlayContainer, _SkyAtlasViewWidget
from photometry_app.ui.moon_system import (
    DEFAULT_MOON_VALIDATION_CASES,
    MoonAsyncEphemerisSampler,
    MoonCache,
    MoonEphemeris,
)
from photometry_app.ui.sky_atlas_dock import SkyAtlasDock
from photometry_app.ui.sky_atlas_object_card import ObjectNightPanel, _track

_APP = QApplication.instance() or QApplication([])


class _CountingExecutor:
    def __init__(self) -> None:
        self.submit_count = 0

    def submit(self, fn, *args, **kwargs):
        self.submit_count += 1
        raise AssertionError("fast playback analytic Moon path should not submit Astropy jobs")


class SkyAtlasPr2PerfTests(unittest.TestCase):
    def test_analytic_moon_ephemeris_agrees_with_astropy(self) -> None:
        ephemeris = MoonEphemeris()
        with iers.conf.set_temp("auto_download", False):
            for case in DEFAULT_MOON_VALIDATION_CASES:
                ref = MoonEphemeris._compute_precise_state(
                    case.observation_time_utc,
                    case.latitude_deg,
                    case.longitude_deg,
                    case.elevation_m,
                )
                fast = ephemeris.analytic_state_at(
                    case.observation_time_utc,
                    case.latitude_deg,
                    case.longitude_deg,
                    case.elevation_m,
                )
                dra = abs(((fast.ra_deg - ref.ra_deg + 180.0) % 360.0) - 180.0)
                ddec = abs(fast.dec_deg - ref.dec_deg)
                dalt = abs(fast.altitude_deg - ref.altitude_deg)
                daz = abs(((fast.azimuth_deg - ref.azimuth_deg + 180.0) % 360.0) - 180.0)
                dphase = abs(fast.phase_angle_deg - ref.phase_angle_deg)
                ddiam = abs(fast.angular_diameter_deg - ref.angular_diameter_deg)
                self.assertLess(dra, 0.01, case.label)
                self.assertLess(ddec, 0.01, case.label)
                self.assertLess(dalt, 0.01, case.label)
                self.assertLess(daz, 0.02, case.label)
                self.assertLess(dphase, 0.05, case.label)
                self.assertLess(ddiam, 0.005, case.label)

    def test_fast_playback_moon_sampler_uses_analytic_path_without_gil_storm(self) -> None:
        ephemeris = MoonEphemeris()
        executor = _CountingExecutor()
        sampler = MoonAsyncEphemerisSampler(ephemeris, executor=executor)  # type: ignore[arg-type]
        try:
            t0 = datetime(2026, 7, 14, 4, 30, tzinfo=UTC)
            for rate in (3600.0, 86400.0, -86400.0):
                for step in range(5):
                    t = t0 + timedelta(seconds=step * rate / 60.0)
                    state = sampler.state_at_nonblocking(
                        t, 40.7, -74.0, 10.0, moon_diameter_px=900.0, pixels_per_degree=500.0, time_rate=rate
                    )
                    self.assertIsNotNone(state)
                    self.assertEqual(sampler.diagnostics.cache_status, "analytic_fast_playback")
                    self.assertEqual(sampler.diagnostics.pending_sample_count, 0)
            self.assertEqual(executor.submit_count, 0)
        finally:
            sampler.shutdown()

    def test_offscreen_moon_at_narrow_fov_uses_zero_sampling_diameter(self) -> None:
        widget = _SkyAtlasViewWidget()
        try:
            widget.resize(1920, 1080)
            widget.set_observer_context(40.7, -74.0, 10.0, configured=True)
            t0 = datetime(2026, 7, 14, 4, 30, tzinfo=UTC)
            widget.set_observation_time(t0)
            moon_state = widget._moon_ephemeris.analytic_state_at(t0, 40.7, -74.0, 10.0)
            widget._sky_view_moon_last_state = moon_state
            widget._sky_view_moon_last_draw_state = None
            # Point camera directly opposite the Moon at narrow 2 deg FOV.
            opp_az = (moon_state.azimuth_deg + 180.0) % 360.0
            opp_vec = widget._horizon_vector_from_az_alt(opp_az, 45.0)
            widget._set_camera_orientation_state(opp_vec, widget._camera_up_for_forward(opp_vec), 2.0)
            rect = QRectF(0.0, 0.0, 1920.0, 1080.0)
            self.assertEqual(widget._visible_moon_diameter_px_for_sampling(rect), 0.0)
            self.assertEqual(MoonAsyncEphemerisSampler.update_interval_seconds(0.0), 300)
        finally:
            widget.close()

    def test_moon_prepare_skips_uv_raycast_when_collect_diagnostics_false(self) -> None:
        cache = MoonCache()
        try:
            t0 = datetime(2026, 7, 14, 4, 30, tzinfo=UTC)
            moon_state = MoonEphemeris(cache).analytic_state_at(t0, 40.7, -74.0, 10.0)
            draw_state = SimpleNamespace(diameter_px=40.0)
            with patch.object(
                cache.tile_manager,
                "_coverage_report",
                side_effect=AssertionError("_coverage_report should be skipped when collect_diagnostics=False"),
            ):
                diag = cache.prepare_tiled_textures(
                    draw_state,  # type: ignore[arg-type]
                    moon_state,
                    normal_maps_active=True,
                    collect_diagnostics=False,
                )
            self.assertFalse(diag.tiled_mode_active)
        finally:
            cache.shutdown()

    def test_vectorized_overnight_track_agrees_with_astropy_for_star_sun_and_moon(self) -> None:
        day = date(2026, 7, 14)
        start_utc = datetime(2026, 7, 14, 16, 0, tzinfo=UTC)
        end_utc = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)
        loc = _observer_location(40.7, -74.0, 10.0)
        with iers.conf.set_temp("auto_download", False):
            # Fixed deep-sky target (M8)
            fast_star = _track((day, "America/New_York", 40.7, -74.0, 10.0, 270.9, -24.38, None))
            ref_star = _sample_tonight_schedule(start_utc, end_utc, loc, ra_deg=270.9, dec_deg=-24.38, sample_count=289, include_moon=False)
            self.assertEqual(len(fast_star), 289)
            max_star_err = max(abs(a.star_altitude_deg - b.star_altitude_deg) for a, b in zip(fast_star, ref_star))
            max_sun_err = max(abs(a.sun_altitude_deg - b.sun_altitude_deg) for a, b in zip(fast_star, ref_star))
            self.assertLess(max_star_err, 0.05)
            self.assertLess(max_sun_err, 0.05)

            # Moon track
            fast_moon = _track((day, "America/New_York", 40.7, -74.0, 10.0, None, None, "moon"))
            ref_moon = _sample_tonight_schedule(start_utc, end_utc, loc, body="moon", sample_count=289, include_moon=False)
            max_moon_err = max(abs(a.star_altitude_deg - b.star_altitude_deg) for a, b in zip(fast_moon, ref_moon))
            self.assertLess(max_moon_err, 0.05)

    def test_altitude_plot_caches_backdrop_and_night_panel_avoids_fast_playback_collapse(self) -> None:
        panel = ObjectNightPanel(None)
        try:
            day1 = date(2026, 7, 14)
            samples = _track((day1, "America/New_York", 40.7, -74.0, 10.0, 270.9, -24.38, None))
            panel._display(samples)
            panel.chart.resize(345, 142)
            img = QImage(345, 142, QImage.Format.Format_ARGB32_Premultiplied)
            panel.chart.now = samples[10].local
            panel.chart.render(img)
            first_backdrop = panel.chart._backdrop_pixmap
            self.assertIsNotNone(first_backdrop)
            panel.chart.now = samples[40].local
            panel.chart.render(img)
            self.assertIs(panel.chart._backdrop_pixmap, first_backdrop)

            # Fast playback day rollover on same object must NOT collapse/clear chart.samples
            obj = SkyAtlasObject("M8", "Nebula", 270.9, -24.38, 6.0, "Messier")
            canvas = SimpleNamespace(
                _observer_site_configured=True,
                _observation_time_utc=datetime(2026, 7, 14, 20, 0, tzinfo=UTC),
                _observer_latitude_deg=40.7,
                _observer_longitude_deg=-74.0,
                _observer_elevation_m=10.0,
                _sky_view_simulation_playing=True,
                _sky_view_simulation_time_rate=86400.0,
            )
            panel._cache[(day1, "America/New_York", 40.7, -74.0, 10.0, 270.9, -24.38, None)] = samples
            panel.set_target(obj, canvas, "America/New_York")
            self.assertTrue(panel.chart.samples)
            canvas._observation_time_utc = datetime(2026, 7, 15, 20, 0, tzinfo=UTC)
            with patch.object(panel, "_request"):
                panel.set_target(obj, canvas, "America/New_York")
            self.assertTrue(panel.chart.samples)
        finally:
            panel.close()

    def test_overlay_reposition_skips_redundant_canvas_geometry_and_dock_fit_caches(self) -> None:
        canvas = _SkyAtlasViewWidget()
        dock = SkyAtlasDock(None)
        buttons = [QToolButton() for _ in range(12)]
        dock.set_commands(tuple((btn, f"Btn {idx}") for idx, btn in enumerate(buttons)))
        container = _SkyAtlasOverlayContainer(canvas, dock)
        try:
            container.resize(1280, 720)
            container.reposition_overlays()
            with patch.object(canvas, "setGeometry", side_effect=AssertionError("canvas geometry unchanged")):
                with patch.object(dock, "ensurePolished", side_effect=AssertionError("dock fit_width should be cached")):
                    container.reposition_overlays()
        finally:
            container.close()

    def test_visible_objects_cache_key_quantizes_magnitude_limit_jitter(self) -> None:
        widget = _SkyAtlasViewWidget()
        try:
            rect = QRectF(0.0, 0.0, 1280.0, 720.0)
            state1 = widget._sky_view_collect_frame_state(rect)
            state2 = replace(state1, star_visible_magnitude_limit=state1.star_visible_magnitude_limit + 1.0e-5)
            k1 = widget._sky_view_visible_objects_cache_key(rect, state1)
            k2 = widget._sky_view_visible_objects_cache_key(rect, state2)
            self.assertEqual(k1, k2)
        finally:
            widget.close()


if __name__ == "__main__":
    unittest.main()
