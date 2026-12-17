"""Check the explicit v2 preset without modifying persisted user settings."""
from PySide6.QtWidgets import QApplication

from photometry_app.core.settings import AppSettings
from photometry_app.ui.dialogs import SettingsDialog


def test_faint_preset_is_explicit_and_preserves_other_options(tmp_path,monkeypatch):
    monkeypatch.setattr("photometry_app.core.settings._settings_config_path",lambda: tmp_path/"settings.json")
    app = QApplication.instance() or QApplication([])
    settings = AppSettings.defaults(tmp_path)
    settings.asteroid_discovery_max_residuals_per_frame = 47
    settings.asteroid_discovery_detection_sigma = 6.5
    settings.asteroid_discovery_detection_fwhm = 2.7
    dialog = SettingsDialog(tmp_path,settings)
    try:
        previous = dialog.build_settings()
        assert previous.asteroid_discovery_detector_mode=="hybrid"
        assert previous.asteroid_discovery_detection_sigma==6.5
        assert previous.asteroid_discovery_detection_fwhm==2.7
        dialog._asteroid_discovery_faint_button.click()
        revised = dialog.build_settings()
        assert revised.asteroid_discovery_detector_mode=="v2"
        assert revised.asteroid_discovery_detection_sigma==2.8
        assert revised.asteroid_discovery_detection_fwhm==4.5
        assert revised.asteroid_discovery_max_residuals_per_frame==47
        assert settings.asteroid_discovery_detector_mode=="hybrid"
        assert settings.asteroid_discovery_detection_sigma==6.5
        revised.save(tmp_path)
        loaded = AppSettings.from_root(tmp_path)
        assert loaded.asteroid_discovery_detector_mode=="v2"
        assert loaded.asteroid_discovery_detection_sigma==2.8
        assert loaded.asteroid_discovery_detection_fwhm==4.5
        assert loaded.asteroid_discovery_max_residuals_per_frame==47
    finally:
        dialog.reject()
        dialog.deleteLater()
        app.processEvents()
