from __future__ import annotations

import ctypes
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photometry_app.core.models import AppMode
from photometry_app.ui.main_window import MainWindow
from photometry_app.ui.sky_atlas_controls import AtlasPanelComboBox


def _click_combo_option(combo: AtlasPanelComboBox, value: object) -> None:
    QTest.mouseClick(combo, Qt.MouseButton.LeftButton)
    view = combo.view()
    assert view.isVisible(), f"Combo popup view did not become visible for {combo.accessibleName()!r}"
    assert QApplication.activePopupWidget() is view.window()
    row = combo.findData(value)
    assert row >= 0, f"Value {value!r} not found in combo {combo.accessibleName()!r}"
    index = combo.model().index(row, combo.modelColumn())
    view.scrollTo(index)
    point = view.visualRect(index).center()
    QTest.mouseMove(view.viewport(), point)
    QTest.qWait(QApplication.doubleClickInterval() + 10)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert combo.currentData() == value
    assert not view.isVisible()


class SkyAtlasPopupFullscreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if QCoreApplication.instance() is None:
            QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        cls._app = QApplication.instance() or QApplication([])

    def _make_window(self, root: Path) -> MainWindow:
        config = root / "settings.json"
        state = root / "state.json"
        config.write_text(
            json.dumps(
                {
                    "show_mode_launcher_on_startup": False,
                    "default_settings": {"show_mode_launcher_on_startup": False},
                }
            ),
            encoding="utf-8",
        )
        state.write_text("{}", encoding="utf-8")
        self._env_patch = patch.dict(
            os.environ,
            {
                "CITIZEN_PHOTOMETRY_CONFIG_PATH": str(config),
                "CITIZEN_PHOTOMETRY_STATE_PATH": str(state),
                "CITIZEN_PHOTOMETRY_TRAINING_DB": str(root / "training.sqlite3"),
            },
        )
        self._env_patch.start()
        win = MainWindow()
        win.show()
        QTest.qWaitForWindowExposed(win)
        win._handle_mode_launcher_selection(AppMode.SKY_VIEW)
        QTest.qWait(150)
        return win

    def _cleanup_window(self, win: MainWindow) -> None:
        try:
            win.close()
            self._app.processEvents()
        finally:
            self._env_patch.stop()

    def test_appearance_menu_and_dropdowns_survive_fullscreen_windowed_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            win = self._make_window(Path(tmp_dir))
            try:
                # All Sky Atlas Appearance / Custom Overlay / Moon Debug combos use AtlasPanelComboBox.
                for combo in (
                    win._sky_view_milky_way_render_mode_combo,
                    win._sky_view_milky_way_resolution_combo,
                    win._sky_view_milky_way_tone_preset_combo,
                    win._sky_view_constellation_color_combo,
                    win._sky_view_custom_overlay_survey_combo,
                    win._sky_view_moon_debug_render_mode_combo,
                ):
                    self.assertIsInstance(combo, AtlasPanelComboBox)

                mode_combo = win._sky_view_milky_way_render_mode_combo
                mode_options = [(mode_combo.itemText(i), mode_combo.itemData(i)) for i in range(mode_combo.count())]
                self.assertEqual(
                    mode_options,
                    [
                        ("Diffuse Milky Way", "full"),
                        ("High Detail Milky Way (32k)", "advanced_high_detail"),
                    ],
                )
                self.assertEqual(mode_combo.currentData(), "full")

                card = win._sky_view_options_menu_action.defaultWidget()
                self.assertIsNotNone(card)
                assert card is not None

                for cycle, mode_value in enumerate(("advanced_high_detail", "full", "advanced_high_detail"), start=1):
                    # Full Screen
                    win.showFullScreen()
                    QTest.qWait(200)
                    self.assertTrue(win.isFullScreen())

                    if os.name == "nt" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
                        GWL_STYLE = -16
                        WS_BORDER = 0x00800000
                        style = ctypes.windll.user32.GetWindowLongPtrW(int(win.winId()), GWL_STYLE)
                        self.assertTrue(
                            bool(style & WS_BORDER),
                            msg="Windows fullscreen HWND must retain WS_BORDER so popups render above QOpenGLWidget",
                        )

                    win._show_sky_view_options_popup()
                    QTest.qWait(100)
                    self.assertTrue(win._sky_view_fullscreen_popup_overlay.isVisible(), msg=f"FS cycle {cycle}")
                    self.assertTrue(card.isVisible(), msg=f"FS cycle {cycle}")
                    win._sky_view_appearance_tabs.setCurrentIndex(0)
                    QTest.qWait(50)
                    _click_combo_option(win._sky_view_milky_way_render_mode_combo, mode_value)
                    self.assertTrue(card.isVisible())
                    win._hide_sky_view_fullscreen_popup()
                    QTest.qWait(80)

                    # Windowed
                    win.showNormal()
                    QTest.qWait(200)
                    self.assertFalse(win.isFullScreen())

                    win._show_sky_view_options_popup()
                    QTest.qWait(100)
                    self.assertTrue(win._sky_view_fullscreen_popup_overlay.isVisible(), msg=f"WIN cycle {cycle}")
                    self.assertTrue(card.isVisible(), msg=f"WIN cycle {cycle}")
                    self.assertGreaterEqual(card.width(), 330)
                    _click_combo_option(win._sky_view_milky_way_resolution_combo, "medium" if cycle % 2 else "high")
                    self.assertTrue(card.isVisible())
                    win._hide_sky_view_fullscreen_popup()
                    QTest.qWait(80)
            finally:
                self._cleanup_window(win)

    def test_qmenu_hosted_popup_remains_visible_after_repeated_fullscreen_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            win = self._make_window(Path(tmp_dir))
            try:
                menu = win._sky_view_date_time_menu
                card = win._sky_view_popup_card_widget(menu)
                self.assertIsNotNone(card)
                assert card is not None

                for cycle in range(1, 4):
                    win.showFullScreen()
                    QTest.qWait(180)
                    win._show_sky_view_date_time_popup()
                    QTest.qWait(100)
                    self.assertTrue(win._sky_view_fullscreen_popup_overlay.isVisible(), msg=f"FS cycle {cycle}")
                    self.assertTrue(card.isVisible(), msg=f"FS cycle {cycle}")
                    win._hide_sky_view_fullscreen_popup()
                    QTest.qWait(80)

                    win.showNormal()
                    QTest.qWait(180)
                    win._show_sky_view_date_time_popup()
                    QTest.qWait(100)
                    self.assertTrue(menu.isVisible(), msg=f"WIN cycle {cycle}")
                    self.assertTrue(card.isVisible(), msg=f"WIN cycle {cycle} card must stay visible in QMenu")
                    self.assertFalse(card.isHidden(), msg=f"WIN cycle {cycle}")
                    self.assertTrue(menu.rect().contains(card.geometry()), msg=f"WIN cycle {cycle} geom={card.geometry()} menu={menu.rect()}")
                    menu.close()
                    QTest.qWait(80)
            finally:
                self._cleanup_window(win)

    def test_fullscreen_toggle_closes_open_popup_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            win = self._make_window(Path(tmp_dir))
            try:
                win.showFullScreen()
                QTest.qWait(180)
                win._show_sky_view_options_popup()
                QTest.qWait(100)
                self.assertTrue(win._sky_view_fullscreen_popup_overlay.isVisible())

                # Toggle directly to Windowed while popup is open.
                win._handle_toggle_sky_view_full_screen()
                QTest.qWait(200)
                self.assertFalse(win.isFullScreen())
                self.assertFalse(win._sky_view_fullscreen_popup_overlay.isVisible())

                # Re-opening Appearance in Windowed mode works cleanly.
                win._show_sky_view_options_popup()
                QTest.qWait(100)
                card = win._sky_view_options_menu_action.defaultWidget()
                self.assertIsNotNone(card)
                assert card is not None
                self.assertTrue(win._sky_view_fullscreen_popup_overlay.isVisible())
                self.assertTrue(card.isVisible())
            finally:
                self._cleanup_window(win)


if __name__ == "__main__":
    unittest.main()
