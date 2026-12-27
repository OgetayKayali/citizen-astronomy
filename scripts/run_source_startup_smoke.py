"""Source-tree startup smoke used by packaging/publish_github_update.ps1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULT_PATH = ROOT / "_tmp_startup_smoke_result.json"


def main() -> int:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from photometry_app.app_metadata import APP_DISPLAY_NAME, APP_VERSION, APP_WINDOW_TITLE_NAME
    from photometry_app.main import (
        _configure_qt_application_attributes,
        _configure_qt_application_style,
        _set_windows_app_user_model_id,
    )
    from photometry_app.ui.main_window import MainWindow

    _configure_qt_application_attributes()
    _set_windows_app_user_model_id()

    app = QApplication.instance() or QApplication(sys.argv)
    _configure_qt_application_style(app)
    app.setApplicationName(APP_WINDOW_TITLE_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)
    app.setApplicationVersion(APP_VERSION)

    window = MainWindow()
    window.show()

    outcome = {"success": False, "version": APP_VERSION, "visible": False}

    def finish() -> None:
        outcome["visible"] = bool(window.isVisible())
        outcome["success"] = outcome["visible"]
        RESULT_PATH.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        app.quit()

    QTimer.singleShot(3000, finish)
    app.exec()

    if not outcome["success"] or not RESULT_PATH.is_file():
        print("Startup smoke did not write a result file.", file=sys.stderr)
        return 1

    payload = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    print(json.dumps(payload, indent=2))
    return 0 if bool(payload.get("success")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
