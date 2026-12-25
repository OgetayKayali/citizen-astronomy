from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QImage, QImageReader
from PySide6.QtWidgets import QApplication

from photometry_app.core.image_io import read_header_and_shape, read_photometry_image_data
from photometry_app.core.qt_image_format_smoke import build_qt_image_format_smoke_result


def _fixture_path(fixtures_dir: Path, name: str) -> Path:
    return (fixtures_dir / name).resolve()


def _check_qt_image_file(path: Path) -> dict[str, object]:
    reader = QImageReader(str(path))
    image = reader.read()
    if image.isNull():
        return {
            "success": False,
            "path": str(path),
            "error": reader.errorString() or "QImageReader returned a null image",
            "dimensions": [0, 0],
        }
    return {
        "success": True,
        "path": str(path),
        "error": "",
        "dimensions": [int(image.width()), int(image.height())],
    }


def _check_fits_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"success": False, "path": str(path), "error": "fixture missing", "dimensions": [0, 0]}
    try:
        _header, width, height = read_header_and_shape(path)
        if width is None or height is None:
            raise ValueError("FITS header did not expose image dimensions")
        return {
            "success": True,
            "path": str(path),
            "error": "",
            "dimensions": [int(width), int(height)],
        }
    except Exception as exc:
        return {
            "success": False,
            "path": str(path),
            "error": str(exc),
            "dimensions": [0, 0],
        }


def _check_xisf_import() -> dict[str, object]:
    try:
        from xisf import XISF  # noqa: F401

        return {"success": True, "error": ""}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _check_aperture_photometry() -> dict[str, object]:
    """Exercise the compiled aperture code used by the main window."""
    try:
        from photutils.aperture import CircularAperture, aperture_photometry

        apertures = CircularAperture([(4, 4), (10, 10)], r=2)
        table = aperture_photometry(np.ones((15, 15)), apertures)
        sums = np.asarray(table["aperture_sum"])
        # Each aperture on a uniform unit image should sum to its area.
        if sums.shape != (2,) or not np.allclose(sums, 4 * np.pi):
            raise ValueError(f"Unexpected aperture sums: {sums}")
        return {"success": True, "aperture_sums": sums.tolist()}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _check_transit_report_support() -> dict[str, object]:
    """Exercise the compiled kernels, distribution metadata and both shipped tables."""
    from importlib.metadata import version
    try:
        from photometry_app.core.transit_catalog import DATA, limb_coefficients
        from photometry_app.core.transit_fit import _model, fit_transit
        planets = json.loads((DATA / "exoclock_transits.json").read_text(encoding="utf-8"))["planets"]
        planet = next(p for p in planets if p["name"] == "WASP-77Ab")
        limb = limb_coefficients("R", planet["teff"], planet["logg"])
        times = np.linspace(-.1, .1, 101)
        exposures = np.full(len(times), 90.)
        injected = _model(planet, times, exposures, limb)(.001, .12)
        fit = fit_transit(planet["t0_bjd_tdb"] + times, injected, np.full_like(times, .001),
                          exposures, np.ones_like(times), planet, limb)
        ok = fit["fitted"] and abs(fit["oc_min"] - 1.44) < .01 and abs(fit["radius"] - .12) < .0001
        return {"success": bool(ok), "batman_version": version("batman-package"),
                "oc_min": fit.get("oc_min"), "radius_ratio": fit.get("radius")}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _check_xisf_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {
            "success": False,
            "path": str(path),
            "error": "fixture missing; add packaging/fixtures/smoke_tiny.xisf",
            "dimensions": [0, 0],
            "placeholder": True,
        }
    try:
        _header, width, height = read_header_and_shape(path)
        data = read_photometry_image_data(path)
        if width is None or height is None:
            raise ValueError("XISF header did not expose image dimensions")
        if data.size == 0:
            raise ValueError("XISF image data is empty")
        return {
            "success": True,
            "path": str(path),
            "error": "",
            "dimensions": [int(width), int(height)],
            "data_shape": list(data.shape),
            "placeholder": False,
        }
    except Exception as exc:
        return {
            "success": False,
            "path": str(path),
            "error": str(exc),
            "dimensions": [0, 0],
            "placeholder": False,
        }


def build_packaged_format_smoke_result(*, fixtures_dir: str | Path) -> dict[str, object]:
    if QCoreApplication.instance() is None:
        _app = QApplication([])

    resolved_fixtures_dir = Path(fixtures_dir).resolve()
    qt_result = build_qt_image_format_smoke_result()
    qt_support = qt_result.get("qt_image_support", {})

    png_result = _check_qt_image_file(_fixture_path(resolved_fixtures_dir, "smoke_tiny.png"))
    webp_result = _check_qt_image_file(_fixture_path(resolved_fixtures_dir, "smoke_tiny.webp"))
    fits_result = _check_fits_file(_fixture_path(resolved_fixtures_dir, "smoke_tiny.fits"))
    xisf_import = _check_xisf_import()
    xisf_result = _check_xisf_file(_fixture_path(resolved_fixtures_dir, "smoke_tiny.xisf"))
    aperture_result = _check_aperture_photometry()
    transit_result = _check_transit_report_support()

    success = bool(
        qt_result.get("success")
        and png_result.get("success")
        and webp_result.get("success")
        and fits_result.get("success")
        and xisf_import.get("success")
        and xisf_result.get("success")
        and aperture_result.get("success")
        and transit_result.get("success")
    )

    return {
        "success": success,
        "fixtures_dir": str(resolved_fixtures_dir),
        "qt_tiff_lzw": qt_result,
        "png": png_result,
        "webp": webp_result,
        "fits": fits_result,
        "xisf_import": xisf_import,
        "xisf": xisf_result,
        "aperture_photometry": aperture_result,
        "transit_report": transit_result,
        "qt_image_support": qt_support,
    }


def run_packaged_format_smoke(*, fixtures_dir: str | Path, output_path: str | Path) -> dict[str, object]:
    result = build_packaged_format_smoke_result(fixtures_dir=fixtures_dir)
    resolved_output_path = Path(output_path).resolve()
    resolved_output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def about_dialog_content() -> tuple[str, str]:
    from photometry_app.app_metadata import APP_DISCORD_INVITE_URL, APP_DISPLAY_NAME, APP_VERSION

    return (
        f"About {APP_DISPLAY_NAME}",
        f"Version {APP_VERSION}\n\n"
        "Developed by Ogetay. For more info, please visit: https://github.com/OgetayKayali/citizen-astronomy\n\n"
        "Logo designed by Ege Palaz (https://palaz.se).\n\n"
        "Join the Discord to ask questions and follow updates: "
        f"{APP_DISCORD_INVITE_URL}\n"
        "We answer questions there and share more detail about the app.\n\n"
        "Alpha build only.",
    )


def run_about_dialog_smoke() -> dict[str, object]:
    from photometry_app.app_metadata import APP_DISCORD_INVITE_URL, APP_VERSION
    from PySide6.QtWidgets import QMessageBox

    title, message = about_dialog_content()
    if f"Version {APP_VERSION}" not in message:
        return {"success": False, "error": "application version missing from About dialog text"}
    if "Alpha build only." not in message:
        return {"success": False, "error": "alpha-build notice missing from About dialog text"}
    if APP_DISCORD_INVITE_URL not in message:
        return {"success": False, "error": "discord invite missing from About dialog text"}

    existing = QCoreApplication.instance()
    if existing is None:
        app = QApplication([])
    elif isinstance(existing, QApplication):
        app = existing
    else:
        return {
            "success": False,
            "error": "About dialog smoke requires QApplication; found a plain QCoreApplication",
            "title": title,
            "version": APP_VERSION,
        }

    # Exercise the same QMessageBox construction path without a blocking modal.
    box = QMessageBox(QMessageBox.Icon.Information, title, message)
    box.setModal(False)
    app.processEvents()
    box.close()
    return {"success": True, "error": "", "title": title, "version": APP_VERSION}
