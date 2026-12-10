"""Regression tests for the Sky Atlas right-side toolbar: Tracking toggle, FOV calculator, and Screenshots."""
from __future__ import annotations

from datetime import UTC, datetime
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QPoint, QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from photometry_app.core.models import AppMode
from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.ui.main_window import MainWindow
from photometry_app.ui.sky_atlas_controls import AtlasPanelComboBox
from photometry_app.ui.sky_atlas_fov import (
    SKY_ATLAS_SENSOR_PRESETS,
    SkyAtlasFovConfig,
    build_sky_fov_frame_geometry,
    compute_sky_atlas_fov,
    interpolate_fov_config,
    matching_sensor_preset_key,
    normalize_rotation_deg,
    rotation_deg_from_canvas_point,
    shortest_angle_delta_deg,
)


def _ensure_qapp() -> QApplication:
    if QCoreApplication.instance() is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _wait_ms(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _make_sky_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    app = _ensure_qapp()
    cfg = tmp_path / "settings.json"
    state = tmp_path / "state.json"
    cfg.write_text(
        json.dumps({"show_mode_launcher_on_startup": False, "default_settings": {"show_mode_launcher_on_startup": False}}),
        encoding="utf-8",
    )
    state.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_STATE_PATH", str(state))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_TRAINING_DB", str(tmp_path / "training.sqlite3"))

    win = MainWindow()
    win.resize(1280, 800)
    win.show()
    app.processEvents()
    win._handle_mode_launcher_selection(AppMode.SKY_VIEW)
    app.processEvents()
    _wait_ms(120)
    win._set_sky_view_time_flow_enabled(False)
    win._sky_view_canvas.set_observer_context(40.7, -74.0, 10.0, site_name="New York", configured=True)
    win._sky_view_canvas.set_simulation_frame_time(datetime(2026, 7, 14, 4, 30, tzinfo=UTC), time_rate=1.0, playing=False)
    app.processEvents()
    return win


def test_fov_calculator_math_presets_and_rotation_roundtrip() -> None:
    # Exact rectilinear FOV for 500 mm + Full Frame (36 x 24 mm)
    ff = compute_sky_atlas_fov(500.0, 36.0, 24.0)
    assert ff.width_deg == pytest.approx(math.degrees(2.0 * math.atan(36.0 / 1000.0)), abs=1e-6)
    assert ff.height_deg == pytest.approx(math.degrees(2.0 * math.atan(24.0 / 1000.0)), abs=1e-6)
    assert ff.diagonal_deg == pytest.approx(math.degrees(2.0 * math.atan(math.hypot(36.0, 24.0) / 1000.0)), abs=1e-6)
    assert ff.width_deg == pytest.approx(4.1235, abs=1e-3)
    assert ff.height_deg == pytest.approx(2.7497, abs=1e-3)

    # Wide-angle 14 mm Full Frame stays accurate beyond small-angle approximation
    wide = compute_sky_atlas_fov(14.0, 36.0, 24.0)
    assert wide.width_deg == pytest.approx(104.25, abs=0.05)
    assert wide.height_deg == pytest.approx(81.20, abs=0.05)

    # Narrow telephoto formats sub-degree sizes in arcminutes
    narrow = compute_sky_atlas_fov(2000.0, 7.4, 5.0)
    assert "′" in narrow.compact_dimensions()

    # Preset lookup and rotation normalization
    assert matching_sensor_preset_key(36.0, 24.0) == "full_frame"
    assert matching_sensor_preset_key(11.3, 11.3) == "imx533"
    assert matching_sensor_preset_key(19.9, 12.1) == "custom"
    assert normalize_rotation_deg(-90.0) == pytest.approx(270.0)
    assert normalize_rotation_deg(360.0) == pytest.approx(0.0)
    assert normalize_rotation_deg(405.5) == pytest.approx(45.5)
    assert shortest_angle_delta_deg(350.0, 10.0) == pytest.approx(20.0)
    assert shortest_angle_delta_deg(10.0, 350.0) == pytest.approx(-20.0)
    mid_cfg, settled = interpolate_fov_config(
        SkyAtlasFovConfig(enabled=True, focal_length_mm=500.0, sensor_width_mm=36.0, sensor_height_mm=24.0, rotation_deg=350.0),
        SkyAtlasFovConfig(enabled=True, focal_length_mm=500.0, sensor_width_mm=24.0, sensor_height_mm=36.0, rotation_deg=10.0),
        0.5,
    )
    assert not settled
    assert mid_cfg.rotation_deg == pytest.approx(0.0, abs=1e-4)
    assert mid_cfg.sensor_width_mm == pytest.approx(30.0, abs=1e-4)
    assert mid_cfg.sensor_height_mm == pytest.approx(30.0, abs=1e-4)
    assert len(SKY_ATLAS_SENSOR_PRESETS) >= 8

    # Project rotated sensor frames and confirm PA round-trips through handle position
    viewport = QRectF(0.0, 0.0, 1000.0, 800.0)
    cam_fwd = (0.0, 1.0, 0.0)
    cam_up = (0.0, 0.0, 1.0)
    ncp = (0.0, 0.0, 1.0)

    def simple_proj(vec: tuple[float, float, float]) -> tuple[float, float] | None:
        # Forward=(0,1,0), Up=(0,0,1), Right=fwd x up=(1,0,0)
        if vec[1] <= 0.0:
            return None
        scale = 1000.0 / math.radians(10.0)
        return (500.0 + (vec[0] / vec[1]) * scale, 400.0 - (vec[2] / vec[1]) * scale)

    for pa_deg in (0.0, 35.0, 90.0, 180.0, 270.0, 325.0):
        cfg = SkyAtlasFovConfig(enabled=True, focal_length_mm=500.0, sensor_width_mm=36.0, sensor_height_mm=24.0, rotation_deg=pa_deg)
        geom = build_sky_fov_frame_geometry(
            cfg,
            camera_forward=cam_fwd,
            camera_up=cam_up,
            north_celestial_pole_horizon=ncp,
            project=simple_proj,
            viewport_rect=viewport,
        )
        assert geom is not None
        assert len(geom.edges) == 4
        assert geom.handle_px is not None
        recovered = rotation_deg_from_canvas_point(geom, geom.handle_px)
        assert recovered is not None
        diff = ((recovered - pa_deg + 180.0) % 360.0) - 180.0
        assert abs(diff) < 0.5


def test_right_toolbar_collapsible_hover_and_smooth_tracking_slew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _ensure_qapp()
    win = _make_sky_window(tmp_path, monkeypatch)
    try:
        canvas = win._sky_view_canvas
        oc = win._sky_view_overlay_container
        track_btn = win._sky_view_right_track_button
        toolbar = win._sky_view_right_toolbar

        # Right toolbar starts collapsed at the right edge (only peeking grip visible)
        assert toolbar.isVisible()
        assert oc.get_right_toolbar_reveal() == pytest.approx(0.0)
        assert toolbar.x() == oc.width() - 8

        # Hovering near the right edge smoothly reveals the right toolbar
        oc._update_right_toolbar_visibility(QPoint(oc.width() - 20, oc.height() // 2))
        _wait_ms(320)
        app.processEvents()
        assert oc.get_right_toolbar_reveal() > 0.95
        assert toolbar.geometry().right() <= oc.rect().right()

        # Moving pointer away collapses it cleanly back to the right edge
        oc._update_right_toolbar_visibility(QPoint(oc.width() // 2, oc.height() // 2))
        _wait_ms(320)
        app.processEvents()
        assert oc.get_right_toolbar_reveal() < 0.05
        assert toolbar.x() >= oc.width() - 12

        assert not track_btn.isEnabled()
        assert not track_btn.isChecked()
        assert track_btn.text() == "Track"

        # Aim camera ~12° away from Vega, select Vega, and press Space -> must smoothly slew (not snap!)
        target = SkyAtlasObject("Vega", "Star", 279.2347, 38.7837, 0.03, "Hipparcos")
        canvas.set_objects((target,))
        canvas._set_camera_state(target.ra_deg - 12.0, target.dec_deg - 4.0, 20.0)
        canvas._sync_camera_targets_to_current()
        canvas.set_selected_object(target)
        win._sync_sky_view_object_panel(target)
        app.processEvents()

        assert track_btn.isEnabled()
        assert not track_btn.isChecked()

        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key.Key_Space)
        app.processEvents()
        assert canvas.is_tracking_selected()
        assert track_btn.isChecked()
        assert track_btn.text() == "Tracking"
        assert canvas._tracking_slewing
        assert canvas._camera_animation_timer.isActive()
        # Did NOT snap instantaneously to Vega!
        target_vec = canvas._tracking_target_direction(target)
        initial_err_deg = math.degrees(canvas._vector_angle(canvas._camera_forward, target_vec))
        assert initial_err_deg > 2.0

        # Let smooth slew glide all the way onto Vega
        _wait_ms(900)
        app.processEvents()
        settled_err_deg = math.degrees(canvas._vector_angle(canvas._camera_forward, canvas._tracking_target_direction(target)))
        assert settled_err_deg < 0.1
        assert not canvas._tracking_slewing

        # Space key disables tracking; clicking toolbar button toggles tracking on and off
        QTest.keyClick(canvas, Qt.Key.Key_Space)
        app.processEvents()
        assert not canvas.is_tracking_selected()
        assert not track_btn.isChecked()
        assert track_btn.text() == "Track"

        track_btn.click()
        app.processEvents()
        assert canvas.is_tracking_selected()
        assert track_btn.isChecked()

        # Panning while tracking disables tracking and unhighlights the button
        canvas._apply_drag_rotation(30.0, 12.0, canvas._view_rect())
        app.processEvents()
        assert not canvas.is_tracking_selected()
        assert not track_btn.isChecked()

        # Clearing selection disables the button
        canvas.set_selected_object(None)
        win._sync_sky_view_object_panel(None)
        app.processEvents()
        assert not track_btn.isEnabled()
        assert not track_btn.isChecked()
    finally:
        win.close()
        app.processEvents()


def test_right_toolbar_fov_calculator_popup_and_drag_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _ensure_qapp()
    win = _make_sky_window(tmp_path, monkeypatch)
    try:
        canvas = win._sky_view_canvas
        assert isinstance(win._sky_view_fov_preset_combo, AtlasPanelComboBox)

        # Open FOV popup from right toolbar -> keeps right toolbar expanded, anchored left of toolbar, never (1, 1)
        oc = win._sky_view_overlay_container
        win._show_sky_view_fov_popup()
        app.processEvents()
        _wait_ms(280)
        assert win._sky_view_fullscreen_popup_overlay.isVisible()
        assert oc._right_popup_active and not oc._popup_active
        fov_card = win._sky_view_popup_card_widget(win._sky_view_fov_menu)
        assert fov_card is not None and fov_card.isVisible()
        tb_rect = oc.right_toolbar_visible_rect()
        assert fov_card.geometry().right() < tb_rect.left()
        assert fov_card.x() > tb_rect.left() - fov_card.width() - 40

        # Enable frame, change optics, preset, and rotation -> card must stay anchored beside toolbar
        win._sky_view_fov_enabled_checkbox.setChecked(True)
        win._sky_view_fov_focal_spin.setValue(400.0)
        idx_ff = win._sky_view_fov_preset_combo.findData("full_frame")
        win._sky_view_fov_preset_combo.setCurrentIndex(idx_ff)
        win._sky_view_fov_rotation_spin.setValue(45.0)
        app.processEvents()
        _wait_ms(60)

        assert win._sky_view_fov_button.isChecked()
        assert fov_card.x() > tb_rect.left() - fov_card.width() - 40
        cfg = canvas.fov_config()
        assert cfg.enabled
        assert cfg.focal_length_mm == pytest.approx(400.0)
        assert cfg.sensor_width_mm == pytest.approx(36.0)
        assert cfg.sensor_height_mm == pytest.approx(24.0)
        assert cfg.rotation_deg == pytest.approx(45.0)

        # Quick rotation (+90° / -15° / +15° / -90°) smoothly animates display config toward exact target
        win._sky_view_fov_rot_cw_button.click()
        app.processEvents()
        assert canvas.fov_config().rotation_deg == pytest.approx(135.0)
        assert canvas._fov_animation_timer.isActive()
        _wait_ms(450)
        app.processEvents()
        assert canvas._fov_display_config.rotation_deg == pytest.approx(135.0, abs=0.2)

        win._sky_view_fov_rot_nudge_ccw_button.click()
        app.processEvents()
        assert canvas.fov_config().rotation_deg == pytest.approx(120.0)
        win._sky_view_fov_rot_nudge_cw_button.click()
        app.processEvents()
        assert canvas.fov_config().rotation_deg == pytest.approx(135.0)

        win._sky_view_fov_rot_ccw_button.click()
        app.processEvents()
        assert canvas.fov_config().rotation_deg == pytest.approx(45.0)
        win._sky_view_fov_swap_button.click()
        app.processEvents()
        assert canvas.fov_config().sensor_width_mm == pytest.approx(24.0)
        assert canvas.fov_config().sensor_height_mm == pytest.approx(36.0)
        assert win._sky_view_fov_preset_combo.currentData() == "custom"
        _wait_ms(450)
        app.processEvents()

        # Dismiss popup and drag the on-canvas rotate handle directly
        win._hide_sky_view_fullscreen_popup()
        app.processEvents()
        canvas._set_camera_state(270.9, -24.38, 12.0)
        canvas._sync_camera_targets_to_current()
        canvas.repaint()
        app.processEvents()

        geom = canvas._fov_frame_geometry
        assert geom is not None and geom.handle_px is not None
        start_rot = canvas.fov_config().rotation_deg
        canvas.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                geom.handle_px,
                geom.handle_px,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert canvas._fov_handle_dragging
        drag_pt = QPointF(geom.handle_px.x() + 90.0, geom.handle_px.y() + 45.0)
        canvas.mouseMoveEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                drag_pt,
                drag_pt,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        canvas.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                drag_pt,
                drag_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        app.processEvents()
        assert not canvas._fov_handle_dragging
        assert abs(canvas.fov_config().rotation_deg - start_rot) > 5.0
        assert win._sky_view_fov_rotation_spin.value() == pytest.approx(canvas.fov_config().rotation_deg, abs=0.2)
    finally:
        win.close()
        app.processEvents()


def test_right_toolbar_screenshots_screen_vs_field_only_and_local_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _ensure_qapp()
    win = _make_sky_window(tmp_path, monkeypatch)
    try:
        canvas = win._sky_view_canvas
        canvas.set_show_ground(False)
        canvas.set_show_constellation_lines(True)
        canvas.set_show_alt_az_grid(True)

        target = SkyAtlasObject("Lagoon Nebula", "Nebula", 270.9, -24.38, 6.0, "Messier", aliases=("M8",))
        canvas.set_objects((target,))
        canvas._set_camera_state(target.ra_deg, target.dec_deg, 12.0)
        canvas._sync_camera_targets_to_current()
        canvas.set_selected_object(target)
        canvas.set_tracking_selected(True)
        win._sync_sky_view_object_panel(target)
        canvas.set_fov_config(SkyAtlasFovConfig(enabled=True, focal_length_mm=500.0, sensor_width_mm=36.0, sensor_height_mm=24.0, rotation_deg=20.0))
        app.processEvents()

        # Screenshot popup anchors cleanly to the left of the expanded right toolbar
        oc = win._sky_view_overlay_container
        win._show_sky_view_screenshot_popup()
        app.processEvents()
        _wait_ms(280)
        ss_card = win._sky_view_popup_card_widget(win._sky_view_screenshot_menu)
        assert ss_card is not None and ss_card.isVisible()
        tb_rect = oc.right_toolbar_visible_rect()
        assert ss_card.geometry().right() < tb_rect.left()
        assert ss_card.x() > tb_rect.left() - ss_card.width() - 40
        assert win._sky_view_screenshot_screen_button.text() == "Capture screen (with menus and text)"
        assert win._sky_view_screenshot_field_button.text() == "Capture field only"

        # Reveal right toolbar while testing full-screen vs field-only capture
        oc.set_right_toolbar_reveal(1.0)
        app.processEvents()
        screen_img = win._capture_sky_view_screenshot_image(field_only=False)
        field_img = win._capture_sky_view_screenshot_image(field_only=True)
        assert not screen_img.isNull() and not field_img.isNull()
        assert screen_img.size() == field_img.size()
        assert not win._sky_view_fullscreen_popup_overlay.isVisible()

        q_scr = screen_img.convertToFormat(QImage.Format.Format_RGBA8888)
        q_fld = field_img.convertToFormat(QImage.Format.Format_RGBA8888)
        a_scr = np.frombuffer(q_scr.constBits(), dtype=np.uint8).reshape(q_scr.height(), q_scr.width(), 4)
        a_fld = np.frombuffer(q_fld.constBits(), dtype=np.uint8).reshape(q_fld.height(), q_fld.width(), 4)

        # Screen capture includes Object Card (top-left) and right toolbar (right-middle); field-only removes both
        tl_diff = float(np.abs(a_scr[24:220, 24:320, :3].astype(np.float32) - a_fld[24:220, 24:320, :3].astype(np.float32)).mean())
        mid_y = a_scr.shape[0] // 2
        rt_diff = float(np.abs(a_scr[mid_y - 90:mid_y + 90, -110:-20, :3].astype(np.float32) - a_fld[mid_y - 90:mid_y + 90, -110:-20, :3].astype(np.float32)).mean())
        assert tl_diff > 8.0
        assert rt_diff > 8.0

        # Field-only still renders non-blank sky content (grid, FOV rectangle, nebula/stars)
        assert float(a_fld[..., :3].std()) > 2.0

        # Local file save (PNG with auto-suffix + JPEG + user cancel)
        out_png_no_ext = tmp_path / "my_field_shot"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(out_png_no_ext), "PNG Image (*.png)")):
            saved_png = win._save_sky_view_screenshot(field_only=True)
        assert saved_png == tmp_path / "my_field_shot.png"
        assert saved_png.is_file()
        loaded = QImage(str(saved_png))
        assert not loaded.isNull()
        assert loaded.size() == field_img.size()
        assert win._sky_view_last_screenshot_dir == tmp_path

        out_jpg = tmp_path / "screen_capture.jpg"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(out_jpg), "JPEG Image (*.jpg *.jpeg)")):
            saved_jpg = win._save_sky_view_screenshot(field_only=False)
        assert saved_jpg == out_jpg
        assert saved_jpg.is_file()

        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")):
            assert win._save_sky_view_screenshot(field_only=True) is None
    finally:
        win.close()
        app.processEvents()
