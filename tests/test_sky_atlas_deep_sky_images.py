from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QPainter, QImage
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas import SkyAtlasObject, load_local_sky_atlas_objects, load_sky_atlas_objects
from photometry_app.ui.main_window import AppMode, MainWindow, _SkyAtlasViewWidget
from photometry_app.ui.sky_atlas_deep_sky_images import (
    DEEP_SKY_IMAGES,
    DESI_LEGACY_SURVEYS_CREDIT,
    DESI_NGC_ARCHIVE_FILENAME,
    KAY_OGETAY_CREDIT,
    deep_sky_image_for_object,
    format_deep_sky_image_credit_html,
    load_deep_sky_image_bytes,
    load_desi_ngc_images,
)


def test_curated_images_carry_kay_ogetay_credit_and_astrobin_link():
    for catalog, name in (
        ("Messier", "M8"),
        ("Messier", "M20"),
        ("Messier", "M21"),
        ("Barnard", "Barnard 33"),
        ("NGC", "NGC 2024"),
        ("Messier", "M31"),
        ("Messier", "M32"),
        ("Messier", "M110"),
        ("Messier", "M33"),
        ("Messier", "M42"),
        ("Messier", "M43"),
    ):
        asset = DEEP_SKY_IMAGES[(catalog, name)]
        assert asset.credit == KAY_OGETAY_CREDIT
        html = format_deep_sky_image_credit_html(asset)
        assert "Kay Ogetay" in html
        assert "https://app.astrobin.com/u/OgetayKayali" in html


def test_packaged_desi_ngc_catalog_has_150_clean_galaxies_and_proper_credit():
    desi_map = load_desi_ngc_images()
    unique_assets = set(desi_map.values())
    assert len(unique_assets) == 150

    for messier_key in ("M58", "M59", "M61", "M89", "M91", "M95", "M98", "M99"):
        asset = DEEP_SKY_IMAGES[("Messier", messier_key)]
        assert asset.archive == DESI_NGC_ARCHIVE_FILENAME
        assert asset.credit == DESI_LEGACY_SURVEYS_CREDIT

    for primary, companion in (
        ("NGC 5194", "NGC 5195"),
        ("NGC 4649", "NGC 4647"),
        ("NGC 4631", "NGC 4627"),
        ("NGC 1316", "NGC 1317"),
        ("NGC 4038", "NGC 4039"),
        ("NGC 4438", "NGC 4435"),
        ("NGC 1512", "NGC 1510"),
        ("NGC 3607", "NGC 3605"),
        ("NGC 5566", "NGC 5569"),
        ("NGC 772", "NGC 770"),
        ("NGC 3640", "NGC 3641"),
        ("NGC 1332", "NGC 1331"),
    ):
        assert desi_map[("NGC", companion)] is desi_map[("NGC", primary)]

    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    matched_assets = {
        asset
        for obj in objects
        if (asset := deep_sky_image_for_object(obj)) is not None and asset.archive == DESI_NGC_ARCHIVE_FILENAME
    }
    assert matched_assets == unique_assets

    for asset in unique_assets:
        assert asset.archive == DESI_NGC_ARCHIVE_FILENAME
        assert len(asset.corners) == 4
        assert asset.credit == DESI_LEGACY_SURVEYS_CREDIT
        html = format_deep_sky_image_credit_html(asset)
        assert "DESI Legacy Imaging Surveys" in html
        assert "Legacy Surveys / D. Lang (Perimeter Institute)" in html
        assert "CC BY 4.0" in html
        assert "https://www.legacysurvey.org/acknowledgment/" in html

        raw = load_deep_sky_image_bytes(asset)
        assert raw is not None and len(raw) > 2_000
        arr = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        assert arr.shape[0] >= 384 and arr.shape[1] >= 384
        # Additive textures must fade cleanly to black along all 4 borders.
        border_max = int(max(arr[0].max(), arr[-1].max(), arr[:, 0].max(), arr[:, -1].max()))
        assert border_max <= 2, f"{asset.filename} has non-black edge ({border_max})"


def test_sky_view_renders_desi_ngc_galaxies_at_catalog_coordinates():
    app = QApplication.instance() or QApplication([])
    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    widget = _SkyAtlasViewWidget()
    widget.set_atmosphere_enabled(False)
    widget._object_magnitude_limit = 12.0
    widget.set_objects(objects)

    # Render Whirlpool Galaxy (M51 / NGC 5194) and companion NGC 5195
    widget._set_camera_state(202.4696, 47.22, 0.75)
    target = QImage(720, 520, QImage.Format.Format_ARGB32_Premultiplied)
    background = QColor("#102030")
    target.fill(background)
    rect = QRectF(target.rect())
    scene = widget._build_sky_view_render_scene(rect, [], {}, [], [], timing_enabled=False)
    painter = QPainter(target)
    widget._draw_deep_sky_images(painter, scene)
    painter.end()

    assert "desi_ngc/ngc5194.jpg" in widget._deep_sky_textures
    project = widget._make_equatorial_projector(rect, 1.0)
    for ra, dec in ((202.4696, 47.1953), (202.4983, 47.2661)):  # NGC 5194 and NGC 5195
        x, y = project(ra, dec)
        px = target.pixelColor(round(x), round(y))
        assert max(px.red(), px.green(), px.blue()) > background.blue() + 60
    assert target.pixelColor(4, 4) == background
    widget.close()
    app.processEvents()


def test_sky_view_renders_faint_desi_galaxies_at_default_magnitude_limit():
    from datetime import UTC, datetime

    app = QApplication.instance() or QApplication([])
    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    ngc4038 = next(o for o in objects if o.name == "NGC 4038")
    assert ngc4038.magnitude is not None and ngc4038.magnitude >= 10.5

    widget = _SkyAtlasViewWidget()
    widget.set_observer_context(41.0, -74.0, 100.0, configured=True)
    widget.set_observation_time(datetime(2026, 4, 15, 5, 0, tzinfo=UTC))
    widget.set_show_ground(False)
    widget.set_atmosphere_enabled(False)
    widget.set_objects(objects)
    # Keep default object_magnitude_limit (10.0) without raising it manually.
    assert widget._object_magnitude_limit == 10.0

    # Zoomed in under dark sky: Antennae (NGC 4038, mag 10.7) renders cleanly unselected.
    widget._set_camera_state(ngc4038.ra_deg, ngc4038.dec_deg, 0.45)
    assert widget._deep_sky_image_visibility_alpha(ngc4038) >= 0.95
    target = QImage(640, 480, QImage.Format.Format_ARGB32_Premultiplied)
    background = QColor("#102030")
    target.fill(background)
    rect = QRectF(target.rect())
    scene = widget._build_sky_view_render_scene(rect, [], {}, [], [], timing_enabled=False)
    painter = QPainter(target)
    widget._draw_deep_sky_images(painter, scene)
    painter.end()

    assert "desi_ngc/ngc4038.jpg" in widget._deep_sky_textures
    project = widget._make_equatorial_projector(rect, 1.0)
    x, y = project(ngc4038.ra_deg, ngc4038.dec_deg)
    px = target.pixelColor(round(x), round(y))
    assert max(px.red(), px.green(), px.blue()) > background.blue() + 60
    assert target.pixelColor(4, 4) == background

    # Wide field or Bortle 9 light pollution still suppresses faint deep-sky textures.
    widget.set_atmosphere_enabled(True)
    widget.set_bortle_class(3)
    widget._set_camera_state(ngc4038.ra_deg, ngc4038.dec_deg, 60.0)
    assert widget._deep_sky_image_visibility_alpha(ngc4038) < 0.05

    widget._set_camera_state(ngc4038.ra_deg, ngc4038.dec_deg, 0.45)
    widget.set_bortle_class(9)
    assert widget._deep_sky_image_visibility_alpha(ngc4038) < 0.05

    widget.close()
    app.processEvents()


def test_object_card_displays_image_credits_and_hides_for_non_imaged_objects():
    app = QApplication.instance() or QApplication([])
    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    window = MainWindow()
    with patch("photometry_app.ui.main_window.load_sky_atlas_objects", return_value=load_local_sky_atlas_objects()):
        window._handle_app_mode_changed(AppMode.SKY_VIEW)

    m31 = next(o for o in objects if "M31" in (o.name, *o.aliases))
    m51 = next(o for o in objects if "M51" in (o.name, *o.aliases))
    ngc1365 = next(o for o in objects if o.name == "NGC 1365")
    sirius = next(o for o in objects if o.name == "Sirius")

    # Curated Kay Ogetay photo
    window._sync_sky_view_object_panel(m31)
    assert not window._sky_view_image_credit_label.isHidden()
    assert not window._sky_view_image_credit_rule.isHidden()
    assert "Kay Ogetay" in window._sky_view_image_credit_label.text()
    assert "https://app.astrobin.com/u/OgetayKayali" in window._sky_view_image_credit_label.text()

    # DESI Legacy Surveys Messier-aliased galaxy (M51 / NGC 5194)
    window._sync_sky_view_object_panel(m51)
    assert not window._sky_view_image_credit_label.isHidden()
    assert "DESI Legacy Imaging Surveys" in window._sky_view_image_credit_label.text()
    assert "Legacy Surveys / D. Lang (Perimeter Institute)" in window._sky_view_image_credit_label.text()
    assert "CC BY 4.0" in window._sky_view_image_credit_label.text()

    # DESI Legacy Surveys standalone NGC galaxy (NGC 1365) and shared companion (NGC 4039)
    window._sync_sky_view_object_panel(ngc1365)
    assert not window._sky_view_image_credit_label.isHidden()
    assert "DESI Legacy Imaging Surveys" in window._sky_view_image_credit_label.text()

    ngc4039 = next(o for o in objects if o.name == "NGC 4039")
    window._sync_sky_view_object_panel(ngc4039)
    assert not window._sky_view_image_credit_label.isHidden()
    assert "DESI Legacy Imaging Surveys" in window._sky_view_image_credit_label.text()

    # Non-imaged object (Sirius) hides the credit section cleanly
    window._sync_sky_view_object_panel(sirius)
    assert window._sky_view_image_credit_label.isHidden()
    assert window._sky_view_image_credit_rule.isHidden()
    assert window._sky_view_image_credit_label.text() == ""

    # Clearing selection also hides the credit section
    window._sync_sky_view_object_panel(None)
    assert window._sky_view_image_credit_label.isHidden()
    assert window._sky_view_image_credit_rule.isHidden()

    window.close()
    app.processEvents()
