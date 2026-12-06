import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photometry_app.core.models import AppMode
from photometry_app.core.settings import AppSettings
from photometry_app.ui.main_window import MainWindow


def click_dropdown_option(combo, value):
    QTest.mouseClick(combo, Qt.MouseButton.LeftButton)
    view = combo.view()
    assert view.isVisible() and QApplication.activePopupWidget() is view.window()
    index = combo.model().index(combo.findData(value), combo.modelColumn())
    view.scrollTo(index)
    point = view.visualRect(index).center()
    QTest.mouseMove(view.viewport(), point)
    QTest.qWait(QApplication.doubleClickInterval() + 10)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert combo.currentData() == value and not view.isVisible()


@pytest.mark.parametrize("fullscreen", [False, True], ids=["windowed", "fullscreen"])
def test_atmosphere_popup_updates_canvas_and_restores_preferences(tmp_path, monkeypatch, fullscreen):
    def offline(_when):
        raise OSError("SDO offline")
    monkeypatch.setattr("photometry_app.ui.sky_atlas_sun.fetch_observation", offline)
    app = QApplication.instance() or QApplication([])
    config = tmp_path / "settings.json"
    state = tmp_path / "state.json"
    config.write_text(json.dumps({"show_mode_launcher_on_startup": False,
                                  "default_settings": {"show_mode_launcher_on_startup": False}}))
    state.write_text("{}")
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_CONFIG_PATH", str(config))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_STATE_PATH", str(state))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_TRAINING_DB", str(tmp_path / "training.sqlite3"))

    window = MainWindow()
    try:
        window.show()
        assert QTest.qWaitForWindowExposed(window)
        window._handle_mode_launcher_selection(AppMode.SKY_VIEW)
        if fullscreen:
            window.showFullScreen()
        else:
            window.showNormal()
        assert QTest.qWaitForWindowExposed(window)
        canvas = window._sky_view_canvas
        button = window._sky_view_atmosphere_button
        checkbox = window._sky_view_atmosphere_checkbox
        combo = window._sky_view_bortle_combo
        assert button.text() == "Atmosphere"
        assert not button.icon().isNull()
        window._sky_view_overlay_container._set_dock_visible(True)
        QTest.qWait(window._sky_view_overlay_container._DOCK_ANIMATION_MS + 20)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        panel = window._sky_view_fullscreen_popup_overlay
        assert panel.isVisible() and QApplication.activePopupWidget() is None
        assert checkbox.isChecked() and canvas.atmosphere_enabled()
        assert combo.currentData() == canvas.bortle_class() == 3
        sun = window._sky_view_sun_combo
        assert sun.currentData() == "observed"
        click_dropdown_option(combo, 5)
        assert canvas.bortle_class() == 5 and panel.isVisible()
        click_dropdown_option(sun, "spotless")
        assert canvas._solar_surface.mode == "spotless"
        solar_result = window._sky_view_special_search_results("Sun", magnitude_limit=99)[0]
        window._go_to_sky_view_search_result(solar_result)
        assert canvas.selected_object().name == "Sun"
        assert solar_result not in canvas._catalog_objects
        assert [combo.itemData(i) for i in range(combo.count())] == list(range(1, 10))
        click_dropdown_option(combo, 9)
        checkbox.click()
        assert not combo.isEnabled()
        assert not canvas.atmosphere_enabled()
        assert canvas.bortle_class() == 9
        saved = AppSettings.from_root(tmp_path)
        assert not saved.sky_atlas_atmosphere_enabled
        assert saved.sky_atlas_bortle_class == 9
        assert not saved.sky_atlas_observed_sun
        window._close_sky_view_popup(window._sky_view_atmosphere_menu)
    finally:
        window.close()

    reopened = MainWindow()
    try:
        reopened._handle_app_mode_changed(AppMode.SKY_VIEW)
        assert not reopened._sky_view_atmosphere_checkbox.isChecked()
        assert not reopened._sky_view_canvas.atmosphere_enabled()
        assert reopened._sky_view_bortle_combo.currentData() == reopened._sky_view_canvas.bortle_class() == 9
        assert reopened._sky_view_sun_combo.currentData() == reopened._sky_view_canvas._solar_surface.mode == "spotless"
        reopened._sky_view_atmosphere_checkbox.click()
        assert reopened._sky_view_bortle_combo.isEnabled()
        assert reopened._sky_view_canvas.atmosphere_enabled()
    finally:
        reopened.close()
