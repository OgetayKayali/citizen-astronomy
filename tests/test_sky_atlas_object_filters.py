"""Tests for Sky Atlas right-toolbar Objects filter panel, taxonomy, icons, and canvas filtering."""
from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QRect, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

from photometry_app.core.models import AppMode
from photometry_app.core.sky_atlas import (
    SkyAtlasObject,
    _load_packaged_messier_objects,
    _load_packaged_named_sky_atlas_objects,
    _load_packaged_ngc_objects,
)
from photometry_app.core.sky_atlas_bodies import MINOR_PLANETS, MOONS, PLANETS
from photometry_app.core.sky_atlas_object_filters import (
    ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS,
    SKY_ATLAS_OBJECT_GROUPS,
    SKY_ATLAS_OBJECT_GROUP_BY_KEY,
    classify_sky_atlas_object,
    count_objects_by_subtype,
    filter_sky_atlas_search_results,
    is_object_filter_active,
    is_unverified_historical_entry,
    resolve_sky_atlas_object_type,
    resolved_sky_atlas_object_type_label,
    sky_atlas_object_filter_summary,
)
from photometry_app.ui.main_window import MainWindow
from photometry_app.ui.sky_atlas_dock import dock_icon
from photometry_app.ui.sky_atlas_object_filter_panel import (
    SkyAtlasObjectFilterPanel,
    sky_atlas_object_type_icon,
    sky_atlas_object_type_pixmap,
)
from photometry_app.ui.sky_atlas_search_dialog import SkyAtlasSearchDialog, _SkyResultDelegate
from photometry_app.ui.sky_view_label_renderer import MarkerShape, sky_marker_shape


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
    win._sky_view_canvas.set_simulation_frame_time(datetime(2026, 4, 15, 4, 0, tzinfo=UTC), time_rate=1.0, playing=False)
    app.processEvents()
    return win


def test_every_packaged_sky_atlas_object_classifies_cleanly() -> None:
    all_objects = (
        *_load_packaged_named_sky_atlas_objects(),
        *_load_packaged_messier_objects(),
        *_load_packaged_ngc_objects(),
    )
    assert len(all_objects) > 7900
    seen_subtypes: set[str] = set()
    other_count = 0
    for obj in all_objects:
        subtype = classify_sky_atlas_object(obj)
        assert subtype in ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS, f"Unexpected subtype {subtype!r} for {obj}"
        seen_subtypes.add(subtype)
        if subtype == "other_unclassified":
            other_count += 1

    # Modern SIMBAD + NED resolution eliminates >85% of raw 1988 NGC 2000.0 unclassified rows
    assert other_count < 120, f"Too many unclassified NGC objects remaining: {other_count}"

    # Verify NGC 6580 (formerly blank 'Deep Sky Object' in NGC 2000.0) resolves as a Galaxy end-to-end
    ngc_by_name = {obj.name: obj for obj in _load_packaged_ngc_objects()}
    ngc_6580 = ngc_by_name["NGC 6580"]
    assert ngc_6580.object_type == "Galaxy"
    assert sky_marker_shape(ngc_6580.object_type) == MarkerShape.GALAXY
    assert classify_sky_atlas_object(ngc_6580) == "galaxy_other"
    # Verify raw NGC 2000.0 codes expand cleanly
    assert ngc_by_name["NGC 104"].object_type == "Globular Cluster"
    assert ngc_by_name["NGC 281"].object_type == "Cluster with Nebulosity"
    assert ngc_by_name["NGC 7801"].object_type == "Open Cluster"
    assert ngc_by_name["NGC 7804"].object_type == "Double Star"

    # Confirm rich subtype coverage across galaxies, nebulae, clusters, stars, and other
    for expected in (
        "galaxy_spiral",
        "galaxy_elliptical",
        "galaxy_lenticular",
        "galaxy_irregular",
        "galaxy_other",
        "nebula_emission",
        "nebula_reflection",
        "nebula_dark",
        "nebula_planetary",
        "nebula_snr",
        "nebula_other",
        "cluster_open",
        "cluster_globular",
        "cluster_nebula",
        "cluster_asterism",
        "star_single",
        "star_multiple",
        "other_unclassified",
    ):
        assert expected in seen_subtypes, f"Expected packaged catalogs to populate subtype {expected}"


def test_specific_object_subtype_classification_rules() -> None:
    cases = [
        # Galaxies (Hubble morphology lookup + fallback)
        (SkyAtlasObject("M31 Andromeda Galaxy", "Galaxy", 10.68, 41.27, 3.4, "Messier", aliases=("M31", "NGC 224")), "galaxy_spiral"),
        (SkyAtlasObject("M51 Whirlpool Galaxy", "Galaxy", 202.47, 47.20, 8.4, "Messier", aliases=("M51", "NGC 5194")), "galaxy_spiral"),
        (SkyAtlasObject("M87", "Galaxy", 187.71, 12.39, 8.6, "Messier", aliases=("M87", "NGC 4486")), "galaxy_elliptical"),
        (SkyAtlasObject("M32", "Galaxy", 10.67, 40.87, 8.1, "Messier", aliases=("M32", "NGC 221")), "galaxy_elliptical"),
        (SkyAtlasObject("M85", "Galaxy", 186.35, 18.19, 9.1, "Messier", aliases=("M85", "NGC 4382")), "galaxy_lenticular"),
        (SkyAtlasObject("M82 Cigar Galaxy", "Galaxy", 148.97, 69.68, 8.4, "Messier", aliases=("M82", "NGC 3034")), "galaxy_irregular"),
        (SkyAtlasObject("Unclassified Galaxy", "Galaxy", 120.0, 20.0, 14.0, "Custom"), "galaxy_other"),
        # Nebulae (Emission, Reflection, Dark, Planetary, SNR, Diffuse/Other)
        (SkyAtlasObject("M42 Orion Nebula", "Nebula", 83.82, -5.39, 4.0, "Messier", aliases=("M42", "NGC 1976")), "nebula_emission"),
        (SkyAtlasObject("Lagoon Nebula", "Nebula", 270.9, -24.38, 6.0, "Messier", aliases=("M8", "NGC 6523")), "nebula_emission"),
        (SkyAtlasObject("Sh2-155", "HII Region", 344.2, 62.6, None, "Sharpless"), "nebula_emission"),
        (SkyAtlasObject("RCW 38", "HII Region", 134.8, -47.5, None, "RCW"), "nebula_emission"),
        (SkyAtlasObject("M78", "Nebula", 86.69, 0.08, 8.3, "Messier", aliases=("M78", "NGC 2068")), "nebula_reflection"),
        (SkyAtlasObject("VdB 142", "Reflection Nebula", 324.0, 57.5, 9.0, "VdB"), "nebula_reflection"),
        (SkyAtlasObject("Horsehead Nebula", "Dark Nebula", 85.24, -2.46, None, "Barnard", aliases=("Barnard 33", "B33")), "nebula_dark"),
        (SkyAtlasObject("LDN 1251", "Dark Nebula", 338.0, 75.2, None, "LDN"), "nebula_dark"),
        (SkyAtlasObject("M57 Ring Nebula", "Planetary Nebula", 283.4, 33.03, 8.8, "Messier", aliases=("M57", "NGC 6720")), "nebula_planetary"),
        (SkyAtlasObject("M1 Crab Nebula", "Supernova Remnant", 83.63, 22.01, 8.4, "Messier", aliases=("M1", "NGC 1952")), "nebula_snr"),
        (SkyAtlasObject("NGC 6960", "Nebula", 311.4, 30.7, None, "NGC"), "nebula_snr"),
        (SkyAtlasObject("LBN 438", "Bright Nebula", 310.0, 44.0, None, "LBN"), "nebula_other"),
        # Star Clusters
        (SkyAtlasObject("M45 Pleiades", "Open Cluster", 56.75, 24.12, 1.6, "Messier"), "cluster_open"),
        (SkyAtlasObject("NGC 104", "GB", 6.02, -72.08, 4.0, "NGC"), "cluster_globular"),
        (SkyAtlasObject("NGC 281", "C+N", 13.2, 56.6, 7.4, "NGC"), "cluster_nebula"),
        (SkyAtlasObject("M73", "Asterism", 314.7, -12.6, 9.0, "Messier"), "cluster_asterism"),
        (SkyAtlasObject("M24", "Star Cloud", 274.2, -18.5, 4.6, "Messier"), "cluster_asterism"),
        # Stars & Double Stars
        (SkyAtlasObject("Sirius", "Star", 101.29, -16.72, -1.46, "Bright Star"), "star_single"),
        (SkyAtlasObject("NGC 7830", "*", 1.5, 8.3, None, "NGC"), "star_single"),
        (SkyAtlasObject("M40", "Double Star", 185.55, 58.08, 8.4, "Messier"), "star_multiple"),
        (SkyAtlasObject("NGC 7839", "D*", 1.8, 27.6, None, "NGC"), "star_multiple"),
        (SkyAtlasObject("NGC 377", "***", 16.5, -20.3, None, "NGC"), "star_multiple"),
        # Solar System (Sun has object_type="Star" + catalog="Solar System"!)
        (SkyAtlasObject("Sun", "Star", 20.0, 8.0, -26.74, "Solar System", aliases=("Sol",)), "solar_sun"),
        (SkyAtlasObject("Moon", "Natural Satellite", 40.0, 12.0, -12.7, "Solar System", aliases=("Luna",)), "solar_moon"),
        (SkyAtlasObject("Luna", "Moon", 40.0, 12.0, -12.7, "Solar System"), "solar_moon"),
        (SkyAtlasObject("Jupiter", "Planet", 90.0, 22.0, -2.4, "Solar System"), "solar_planet"),
        (SkyAtlasObject("Io", "Natural Satellite", 90.0, 22.0, 5.1, "Solar System"), "solar_satellite"),
        (SkyAtlasObject("Titan", "Moon", 90.0, 22.0, 8.4, "Solar System"), "solar_satellite"),
        (SkyAtlasObject("Pluto", "Dwarf Planet", 90.0, 22.0, 14.0, "Solar System"), "solar_other"),
        (SkyAtlasObject("Vesta", "Asteroid", 90.0, 22.0, 6.8, "Solar System"), "solar_other"),
        # Generic/unverified NGC 2000.0 entries resolved via SIMBAD + NED
        (SkyAtlasObject("NGC 6580", "Deep Sky Object", 273.1, 21.43, None, "NGC"), "galaxy_other"),
        (SkyAtlasObject("NGC 19", "-", 2.68, 32.98, None, "NGC"), "galaxy_spiral"),
        (SkyAtlasObject("NGC 7801", "-", 0.1, 50.7, None, "NGC"), "cluster_open"),
        (SkyAtlasObject("NGC 7804", "Deep Sky Object", 0.32, 7.75, None, "NGC"), "star_multiple"),
        # Other / Unclassified (truly nonexistent/unverified entries — no object left out)
        (SkyAtlasObject("NGC 1458", "Deep Sky Object", 56.7, -18.2, None, "NGC"), "other_unclassified"),
        (SkyAtlasObject("HASH 999", "HASH Object (X)", 100.0, -10.0, None, "HASH PN"), "other_unclassified"),
        (SkyAtlasObject("Mystery Object", "Exotic Thing", 10.0, 10.0, None, "Custom"), "other_unclassified"),
    ]
    for obj, expected in cases:
        assert classify_sky_atlas_object(obj) == expected, f"{obj.name} ({obj.object_type}) expected {expected}"

    assert resolve_sky_atlas_object_type("NGC 6580", "Deep Sky Object", ("NGC 6580",)) == "Galaxy"
    assert resolve_sky_atlas_object_type("NGC 7830", "*", ("NGC 7830",)) == "Single Star"


def test_solar_system_filters_keep_planets_and_both_kinds_of_moons_independent() -> None:
    moon = SkyAtlasObject("Moon", "Natural Satellite", 40.0, 12.0, -12.7, "Solar System")
    planets = tuple(body.as_object() for body in PLANETS)
    satellites = tuple(body.as_object() for body in MOONS)
    minor = tuple(body.as_object() for body in MINOR_PLANETS)
    objects = (moon, *planets, *satellites, *minor)
    for key, expected in (("solar_moon", (moon,)), ("solar_planet", planets),
                          ("solar_satellite", satellites), ("solar_other", minor)):
        assert filter_sky_atlas_search_results(objects, enabled_subtypes={key}) == expected
    assert filter_sky_atlas_search_results(
        objects, enabled_subtypes={"solar_planet", "solar_satellite"},
        imaged_only=True, imaged_predicate=lambda obj: False,
    ) == ()

    # Counts include all live targets, even if only one is selected or pinned.
    for entries in ((), (moon, planets[0], satellites[0]), objects):
        counts = count_objects_by_subtype(entries)
        assert counts["solar_sun"] == counts["solar_moon"] == 1
        assert counts["solar_planet"] == len(PLANETS) == 7
        assert counts["solar_satellite"] == len(MOONS) == 25
        assert counts["solar_other"] == len(MINOR_PLANETS) == 9
        assert counts["solar_comet"] == 5
    counts = count_objects_by_subtype((moon, satellites[0]), include_solar_system_defaults=False)
    assert counts["solar_sun"] == counts["solar_planet"] == 0
    assert counts["solar_moon"] == counts["solar_satellite"] == 1


def test_solar_system_panel_counts_and_search_chips() -> None:
    _ensure_qapp()
    panel = SkyAtlasObjectFilterPanel()
    try:
        panel.set_object_counts(count_objects_by_subtype(()))
        panel.set_group_expanded("solar_system", True)
        assert panel._group_count_labels["solar_system"].text() == "48"
        panel._subtype_only_buttons["solar_planet"].click()
        assert panel.enabled_subtypes() == {"solar_planet"}
        assert panel._summary_pill.text() == "Solar System: Planets"
        assert panel._subtype_count_labels["solar_planet"].text() == "7"
        panel._subtype_checkboxes["solar_satellite"].click()
        assert panel.enabled_subtypes() == {"solar_planet", "solar_satellite"}
        assert panel._summary_pill.text() == "Planets and planetary moons"
        assert panel._subtype_count_labels["solar_satellite"].text() == "25"
        assert panel._group_checkboxes["solar_system"].checkState() == Qt.CheckState.PartiallyChecked
        panel._group_only_buttons["solar_system"].click()
        assert panel.enabled_subtypes() == set(SKY_ATLAS_OBJECT_GROUP_BY_KEY["solar_system"].subtype_keys)
    finally:
        panel.close()


def test_all_object_icons_and_toolbar_glyph_render_valid_pixmaps() -> None:
    _ensure_qapp()
    toolbar_icon = dock_icon("objects")
    assert not toolbar_icon.isNull()
    assert not toolbar_icon.pixmap(24, 24).isNull()

    for group in SKY_ATLAS_OBJECT_GROUPS:
        g_icon = sky_atlas_object_type_icon(group.icon_key, group.color, size=18)
        g_pm = sky_atlas_object_type_pixmap(group.icon_key, group.color, size=18)
        assert not g_icon.isNull() and not g_pm.isNull() and g_pm.width() > 0
        for sub in group.subtypes:
            s_icon = sky_atlas_object_type_icon(sub.icon_key, sub.color, size=16)
            s_pm = sky_atlas_object_type_pixmap(sub.icon_key, sub.color, size=16)
            assert not s_icon.isNull() and not s_pm.isNull() and s_pm.width() > 0


def test_filter_panel_tristate_only_and_summary_behavior() -> None:
    app = _ensure_qapp()
    panel = SkyAtlasObjectFilterPanel()
    emitted: list[frozenset[str]] = []
    panel.filterChanged.connect(lambda value: emitted.append(value))
    try:
        assert panel.enabled_subtypes() == ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
        assert not is_object_filter_active(panel.enabled_subtypes())
        assert sky_atlas_object_filter_summary(panel.enabled_subtypes()) == "All objects"
        assert panel._group_checkboxes["galaxies"].checkState() == Qt.CheckState.Checked

        # Clicking "Only" on Galaxies isolates all galaxy subtypes in one click
        panel._group_only_buttons["galaxies"].click()
        app.processEvents()
        gal_keys = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)
        assert panel.enabled_subtypes() == gal_keys
        assert sky_atlas_object_filter_summary(panel.enabled_subtypes()) == "Galaxies only"
        assert panel._group_checkboxes["galaxies"].checkState() == Qt.CheckState.Checked
        assert panel._group_checkboxes["nebulae"].checkState() == Qt.CheckState.Unchecked
        assert emitted[-1] == gal_keys

        # Clicking "Only" on Spiral isolates Spiral Galaxies and shows PartiallyChecked on Galaxies parent
        panel._subtype_only_buttons["galaxy_spiral"].click()
        app.processEvents()
        assert panel.enabled_subtypes() == frozenset({"galaxy_spiral"})
        assert sky_atlas_object_filter_summary(panel.enabled_subtypes()) == "Galaxies: Spiral"
        assert panel._group_checkboxes["galaxies"].checkState() == Qt.CheckState.PartiallyChecked

        # Clicking a PartiallyChecked parent turns ON all subtypes in that group (no awkward 3-click cycle)
        panel._group_checkboxes["galaxies"].click()
        app.processEvents()
        assert panel.enabled_subtypes() == gal_keys
        assert panel._group_checkboxes["galaxies"].checkState() == Qt.CheckState.Checked

        # Clicking Checked parent turns OFF all subtypes in that group
        panel._group_checkboxes["galaxies"].click()
        app.processEvents()
        assert panel.enabled_subtypes() == frozenset()
        assert sky_atlas_object_filter_summary(panel.enabled_subtypes()) == "None shown"

        # Show all restores everything
        panel.show_all_button.click()
        app.processEvents()
        assert panel.enabled_subtypes() == ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
        assert not is_object_filter_active(panel.enabled_subtypes())
    finally:
        panel.close()
        app.processEvents()


def test_right_toolbar_objects_popup_and_live_canvas_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _ensure_qapp()
    win = _make_sky_window(tmp_path, monkeypatch)
    try:
        canvas = win._sky_view_canvas
        oc = win._sky_view_overlay_container
        obj_btn = win._sky_view_objects_button
        obj_panel = win._sky_view_objects_panel

        assert obj_btn.text() == "Objects"
        assert not obj_btn.isChecked()

        # Populate a rich mixed sky region centered near RA=85, Dec=0
        spiral = SkyAtlasObject("M51 Whirlpool Galaxy", "Galaxy", 84.5, 1.0, 8.4, "Messier", aliases=("M51", "NGC 5194"))
        elliptical = SkyAtlasObject("M87", "Galaxy", 85.5, 1.0, 8.6, "Messier", aliases=("M87", "NGC 4486"))
        emission = SkyAtlasObject("M42 Orion Nebula", "Nebula", 84.0, -1.0, 4.0, "Messier", aliases=("M42", "NGC 1976"))
        reflection = SkyAtlasObject("M78", "Nebula", 86.0, -1.0, 8.3, "Messier", aliases=("M78", "NGC 2068"))
        dark = SkyAtlasObject("Horsehead Nebula", "Dark Nebula", 85.0, -2.0, None, "Barnard", aliases=("Barnard 33", "B33"))
        cluster = SkyAtlasObject("M45 Pleiades", "Open Cluster", 83.5, 2.0, 1.6, "Messier")
        bright_star = SkyAtlasObject("Rigel", "Star", 85.0, 0.0, 0.13, "Bright Star", searchable=True, label_visible=True)
        other_obj = SkyAtlasObject("NGC 1458", "-", 86.5, 2.0, None, "NGC")

        all_items = (spiral, elliptical, emission, reflection, dark, cluster, bright_star, other_obj)
        canvas.set_show_ground(False)
        canvas.set_atmosphere_enabled(False)
        canvas._object_label_magnitude_limit = 10.0
        canvas.set_objects(all_items)
        canvas._set_camera_state(85.0, 0.0, 18.0)
        canvas._sync_camera_targets_to_current()
        canvas.set_selected_object(None)
        app.processEvents()

        # Open Objects popup from right toolbar -> anchored left of expanded right toolbar
        win._show_sky_view_objects_popup()
        app.processEvents()
        _wait_ms(260)
        assert win._sky_view_fullscreen_popup_overlay.isVisible()
        assert oc._right_popup_active
        card = win._sky_view_popup_card_widget(win._sky_view_objects_menu)
        assert card is obj_panel and card.isVisible()
        tb_rect = oc.right_toolbar_visible_rect()
        assert card.geometry().right() < tb_rect.left()
        assert not obj_btn.isChecked()

        # Counts reflect loaded catalog objects
        counts = count_objects_by_subtype(all_items)
        assert counts["galaxy_spiral"] == 1
        assert counts["galaxy_elliptical"] == 1
        assert counts["nebula_emission"] == 1
        assert counts["nebula_reflection"] == 1
        assert counts["nebula_dark"] == 1
        assert counts["other_unclassified"] == 1

        view_rect = QRectF(canvas.rect())

        # 1. Default (all enabled): every non-star marker + star label is present
        visible_all = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        for item in all_items:
            assert item in visible_all
        assert canvas._should_label_object(bright_star)

        # 2. Galaxies only -> only spiral + elliptical non-stars collected; star remains in starfield but its label is hidden!
        obj_panel.select_only_group("galaxies")
        app.processEvents()
        assert obj_btn.isChecked()
        visible_gal = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        assert spiral in visible_gal and elliptical in visible_gal
        assert emission not in visible_gal
        assert reflection not in visible_gal
        assert dark not in visible_gal
        assert cluster not in visible_gal
        assert other_obj not in visible_gal
        # Physical starfield dot remains collected, while its label is suppressed
        assert bright_star in visible_gal
        assert not canvas._should_label_object(bright_star)
        assert canvas._should_label_object(spiral)
        assert canvas._should_label_object(elliptical)

        # 3. Spiral Galaxies only -> elliptical M87 also filtered out
        obj_panel.select_only_subtype("galaxy_spiral")
        app.processEvents()
        visible_spiral = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        assert spiral in visible_spiral
        assert elliptical not in visible_spiral
        assert not canvas._should_label_object(elliptical)

        # 4. Reflection Nebulae only -> only M78 among non-stars
        obj_panel.select_only_subtype("nebula_reflection")
        app.processEvents()
        visible_ref = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        assert reflection in visible_ref
        assert emission not in visible_ref
        assert dark not in visible_ref
        assert spiral not in visible_ref

        # 5. Dark Nebulae only -> only Horsehead among non-stars
        obj_panel.select_only_subtype("nebula_dark")
        app.processEvents()
        visible_dark = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        assert dark in visible_dark
        assert emission not in visible_dark
        assert reflection not in visible_dark

        # 6. Other / Unclassified only -> NGC '-' entry is filterable and not left out
        obj_panel.select_only_group("other")
        app.processEvents()
        visible_other = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        assert other_obj in visible_other
        assert spiral not in visible_other
        assert emission not in visible_other

        # 7. Show all restores everything and unchecks right-toolbar button
        obj_panel.show_all_button.click()
        app.processEvents()
        assert not obj_btn.isChecked()
        visible_restored = {v.sky_object for v in canvas._collect_visible_objects(view_rect)}
        for item in all_items:
            assert item in visible_restored
        assert canvas._should_label_object(bright_star)
    finally:
        win.close()
        app.processEvents()


def test_unverified_historical_and_resolved_type_labels() -> None:
    ngc_56_raw = SkyAtlasObject("NGC 56", "-", 3.83, 12.44, None, "NGC")
    ngc_7833_dso = SkyAtlasObject("NGC 7833", "Deep Sky Object", 1.63, 27.64, None, "NGC")
    ngc_6580_raw = SkyAtlasObject("NGC 6580", "-", 273.1, 21.43, None, "NGC")
    m31 = SkyAtlasObject("M31 Andromeda Galaxy", "Galaxy", 10.68, 41.27, 3.4, "Messier", aliases=("M31", "NGC 224"))
    m87 = SkyAtlasObject("M87", "Galaxy", 187.71, 12.39, 8.6, "Messier", aliases=("M87", "NGC 4486"))
    m85 = SkyAtlasObject("M85", "Galaxy", 186.35, 18.19, 9.1, "Messier", aliases=("M85", "NGC 4382"))
    m82 = SkyAtlasObject("M82 Cigar Galaxy", "Galaxy", 148.97, 69.68, 8.4, "Messier", aliases=("M82", "NGC 3034"))
    unknown_galaxy = SkyAtlasObject("Unclassified Galaxy", "Galaxy", 120.0, 20.0, 14.0, "Custom")
    ngc_7801_raw = SkyAtlasObject("NGC 7801", "-", 0.1, 50.7, None, "NGC")
    ngc_7804_raw = SkyAtlasObject("NGC 7804", "Deep Sky Object", 0.32, 7.75, None, "NGC")
    m57 = SkyAtlasObject("M57 Ring Nebula", "Planetary Nebula", 283.4, 33.03, 8.8, "Messier", aliases=("M57", "NGC 6720"))
    mag_unclassified = SkyAtlasObject("NGC 1458", "-", 56.7, -18.2, 13.4, "NGC")
    hash_exotic = SkyAtlasObject("HASH 999", "HASH Object (X)", 100.0, -10.0, None, "HASH PN")

    assert is_unverified_historical_entry(ngc_56_raw)
    assert is_unverified_historical_entry(ngc_7833_dso)
    assert not is_unverified_historical_entry(ngc_6580_raw)
    assert not is_unverified_historical_entry(m31)
    assert not is_unverified_historical_entry(mag_unclassified)
    assert not is_unverified_historical_entry(hash_exotic)

    assert resolved_sky_atlas_object_type_label(ngc_56_raw) == "Unverified / Historical"
    assert resolved_sky_atlas_object_type_label(ngc_7833_dso) == "Unverified / Historical"
    assert resolved_sky_atlas_object_type_label(ngc_6580_raw) == "Galaxy"
    assert resolved_sky_atlas_object_type_label(m31) == "Spiral Galaxy"
    assert resolved_sky_atlas_object_type_label(m87) == "Elliptical Galaxy"
    assert resolved_sky_atlas_object_type_label(m85) == "Lenticular Galaxy"
    assert resolved_sky_atlas_object_type_label(m82) == "Irregular Galaxy"
    assert resolved_sky_atlas_object_type_label(unknown_galaxy) == "Galaxy"
    assert resolved_sky_atlas_object_type_label(ngc_7801_raw) == "Open Cluster"
    assert resolved_sky_atlas_object_type_label(ngc_7804_raw) == "Double Star"
    assert resolved_sky_atlas_object_type_label(m57) == "Planetary Nebula"
    assert resolved_sky_atlas_object_type_label(mag_unclassified) == "Deep Sky Object"
    assert resolved_sky_atlas_object_type_label(hash_exotic) == "HASH Object (X)"

    # Verify packaged NGC entries classify historical unverified rows cleanly
    ngc_by_name = {obj.name: obj for obj in _load_packaged_ngc_objects()}
    assert is_unverified_historical_entry(ngc_by_name["NGC 56"])
    assert is_unverified_historical_entry(ngc_by_name["NGC 7833"])
    assert not is_unverified_historical_entry(ngc_by_name["NGC 6580"])
    unverified_total = sum(1 for obj in ngc_by_name.values() if is_unverified_historical_entry(obj))
    assert 50 <= unverified_total <= 120


def test_filter_sky_atlas_search_results_and_imaged_summary() -> None:
    m31 = SkyAtlasObject("M31 Andromeda Galaxy", "Galaxy", 10.68, 41.27, 3.4, "Messier", aliases=("M31", "NGC 224"))
    m87 = SkyAtlasObject("M87", "Galaxy", 187.71, 12.39, 8.6, "Messier", aliases=("M87", "NGC 4486"))
    m42 = SkyAtlasObject("M42 Orion Nebula", "Nebula", 83.82, -5.39, 4.0, "Messier", aliases=("M42", "NGC 1976"))
    ngc_56 = SkyAtlasObject("NGC 56", "-", 3.83, 12.44, None, "NGC")
    items = (m31, m87, m42, ngc_56)
    imaged_names = {m31.name, m42.name}

    assert filter_sky_atlas_search_results(items) == items
    assert filter_sky_atlas_search_results(
        items,
        enabled_subtypes=frozenset({"galaxy_spiral", "galaxy_elliptical"}),
    ) == (m31, m87)
    assert filter_sky_atlas_search_results(
        items,
        imaged_only=True,
        imaged_predicate=lambda obj: obj.name in imaged_names,
    ) == (m31, m42)
    assert filter_sky_atlas_search_results(
        items,
        enabled_subtypes=frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys),
        imaged_only=True,
        imaged_predicate=lambda obj: obj.name in imaged_names,
    ) == (m31,)
    assert filter_sky_atlas_search_results(items, hide_unverified=True) == (m31, m87, m42)
    assert filter_sky_atlas_search_results(items, enabled_subtypes=frozenset()) == ()

    gal_keys = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)
    assert sky_atlas_object_filter_summary(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS) == "All objects"
    assert sky_atlas_object_filter_summary(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS, imaged_only=True) == "Imaged only"
    assert sky_atlas_object_filter_summary(gal_keys, imaged_only=False) == "Galaxies only"
    assert sky_atlas_object_filter_summary(gal_keys, imaged_only=True) == "Galaxies · Imaged"
    assert sky_atlas_object_filter_summary(frozenset({"galaxy_spiral"}), imaged_only=True) == "Galaxies: Spiral · Imaged"
    assert sky_atlas_object_filter_summary(frozenset(), imaged_only=True) == "None shown"
    assert is_object_filter_active(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS, imaged_only=True)


def test_filter_panel_imaged_only_and_hide_unverified_quick_filters() -> None:
    app = _ensure_qapp()
    panel = SkyAtlasObjectFilterPanel()
    imaged_events: list[bool] = []
    filter_events: list[frozenset[str]] = []
    panel.imagedOnlyChanged.connect(lambda value: imaged_events.append(value))
    panel.filterChanged.connect(lambda value: filter_events.append(value))
    try:
        assert not panel.imaged_only()
        assert panel.imaged_only_button.text() == "Imaged only"
        assert not panel.hide_unverified_button.isChecked()

        # Live imaged count updates button label
        panel.set_imaged_count(156)
        assert panel.imaged_only_button.text() == "Imaged only (156)"

        # Toggling Imaged only emits imagedOnlyChanged and updates summary pill + Show all button
        panel.imaged_only_button.click()
        app.processEvents()
        assert panel.imaged_only()
        assert imaged_events == [True]
        assert panel._summary_pill.text() == "Imaged only"
        assert panel._summary_pill.property("filtered") is True
        assert panel.show_all_button.isEnabled()

        # Combining with Galaxies only shows "Galaxies · Imaged" and checks Hide unverified
        panel.select_only_group("galaxies")
        app.processEvents()
        assert panel._summary_pill.text() == "Galaxies · Imaged"
        assert panel.hide_unverified_button.isChecked()
        assert "other_unclassified" not in panel.enabled_subtypes()

        # Clicking Show all resets BOTH subtypes and imaged_only
        panel.show_all_button.click()
        app.processEvents()
        assert not panel.imaged_only()
        assert panel.enabled_subtypes() == ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
        assert imaged_events[-1] is False
        assert not panel.hide_unverified_button.isChecked()
        assert panel._summary_pill.text() == "All objects"
        assert panel._summary_pill.property("filtered") is False

        # Clicking Hide unverified unchecks other_unclassified; clicking again restores it
        panel.hide_unverified_button.click()
        app.processEvents()
        assert panel.hide_unverified_button.isChecked()
        assert "other_unclassified" not in panel.enabled_subtypes()
        assert panel._group_checkboxes["other"].checkState() == Qt.CheckState.Unchecked
        assert filter_events[-1] == ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS - {"other_unclassified"}

        panel.hide_unverified_button.click()
        app.processEvents()
        assert not panel.hide_unverified_button.isChecked()
        assert "other_unclassified" in panel.enabled_subtypes()
        assert panel._group_checkboxes["other"].checkState() == Qt.CheckState.Checked

        # Unchecking Other / Unclassified directly syncs Hide unverified to checked
        panel._group_checkboxes["other"].click()
        app.processEvents()
        assert panel.hide_unverified_button.isChecked()

        # Programmatic set_imaged_only(emit=False) updates state without emitting
        before_len = len(imaged_events)
        panel.set_imaged_only(True, emit=False)
        assert panel.imaged_only()
        assert panel.imaged_only_button.isChecked()
        assert len(imaged_events) == before_len
    finally:
        panel.close()
        app.processEvents()


def test_search_dialog_filters_browse_mode_and_delegate_rendering() -> None:
    app = _ensure_qapp()
    m31 = SkyAtlasObject("M31 Andromeda Galaxy", "Galaxy", 10.68, 41.27, 3.4, "Messier", aliases=("M31", "NGC 224"))
    m51 = SkyAtlasObject("M51 Whirlpool Galaxy", "Galaxy", 202.47, 47.20, 8.4, "Messier", aliases=("M51", "NGC 5194"))
    m42 = SkyAtlasObject("M42 Orion Nebula", "Nebula", 83.82, -5.39, 4.0, "Messier", aliases=("M42", "NGC 1976"))
    ngc_6580 = SkyAtlasObject("NGC 6580", "-", 273.1, 21.43, None, "NGC")
    ngc_7833 = SkyAtlasObject("NGC 7833", "-", 1.63, 27.64, None, "NGC")
    catalog = (m51, ngc_7833, m42, m31, ngc_6580)
    imaged_names = {m31.name, m42.name, m51.name}

    def _is_imaged(obj: SkyAtlasObject) -> bool:
        return obj.name in imaged_names

    # 1. Backwards compatibility when constructed with no new args
    legacy = SkyAtlasSearchDialog(lambda _q: (m31, m42))
    try:
        assert legacy._filter_bar.isHidden()
        assert legacy.results == ()
        legacy.set_query("m")
        assert legacy.results == (m31, m42)
    finally:
        legacy.close()
        app.processEvents()

    # 2. Imaged-only browse mode on empty query (sorted by brightness: M31 3.4, M42 4.0, M51 8.4)
    gal_keys = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)
    dialog = SkyAtlasSearchDialog(
        lambda _q: catalog,
        browse_callback=lambda: catalog,
        active_filter_subtypes=gal_keys,
        active_imaged_only=False,
        imaged_predicate=_is_imaged,
    )
    try:
        assert not dialog._filter_bar.isHidden()
        assert dialog.use_object_filter_button.isChecked()
        assert dialog.use_object_filter_button.text() == "Filter: Galaxies only"
        assert not dialog.imaged_only_button.isChecked()
        # Opened with active Galaxies filter + browse_callback -> immediately browses galaxies (imaged/brightest first)
        assert [obj.name for obj in dialog.results] == [m31.name, m51.name, ngc_6580.name]

        # Turning ON Imaged only narrows empty-query browse to photographed galaxies only
        dialog.imaged_only_button.click()
        app.processEvents()
        assert [obj.name for obj in dialog.results] == [m31.name, m51.name]

        # Turning OFF Objects filter while Imaged only stays ON browses ALL photographed objects sorted by brightness
        dialog.use_object_filter_button.click()
        app.processEvents()
        assert [obj.name for obj in dialog.results] == [m31.name, m42.name, m51.name]

        # Querying while Imaged only is ON filters search results and shows helpful status when none match
        dialog.set_query("ngc")
        assert [obj.name for obj in dialog.results] == [m31.name, m51.name, m42.name] or set(dialog.results) == {
            m31,
            m42,
            m51,
        }
        assert ngc_6580 not in dialog.results and ngc_7833 not in dialog.results

        # Toggling Imaged only OFF immediately restores all unfiltered query matches without re-searching
        dialog.set_filter_state(imaged_only=False)
        assert dialog.results == catalog

        # Empty-match message when Imaged only hides all results for a non-imaged query
        only_unimaged = SkyAtlasSearchDialog(
            lambda _q: (ngc_6580, ngc_7833),
            imaged_predicate=_is_imaged,
            active_imaged_only=True,
        )
        try:
            only_unimaged.set_query("ngc")
            assert only_unimaged.results == ()
            assert "Imaged only" in only_unimaged._status_label.text()
            only_unimaged.imaged_only_button.click()
            app.processEvents()
            assert only_unimaged.results == (ngc_6580, ngc_7833)
        finally:
            only_unimaged.close()

        # 3. Delegate resolves type labels and paints crisp teal Photo badge for imaged objects
        delegate = dialog._results_list.itemDelegate()
        assert isinstance(delegate, _SkyResultDelegate)
        assert delegate.resolved_type_label(m31) == "Spiral Galaxy"
        assert delegate.resolved_type_label(ngc_6580) == "Galaxy"
        assert delegate.resolved_type_label(ngc_7833) == "Unverified / Historical"
        assert delegate.has_photo_badge(m31) is True
        assert delegate.has_photo_badge(ngc_6580) is False

        # Paint both an imaged item (M31) and non-imaged item (NGC 6580) and verify teal badge pixels appear
        dialog.set_query("all")
        m31_row = next(i for i, obj in enumerate(dialog.results) if obj == m31)
        ngc_row = next(i for i, obj in enumerate(dialog.results) if obj == ngc_6580)

        def _count_teal_badge_pixels(row: int) -> int:
            pm = QPixmap(460, 48)
            pm.fill(QColor("#101925"))
            opt = QStyleOptionViewItem()
            opt.widget = dialog._results_list
            opt.rect = QRect(0, 0, 460, 48)
            opt.font = dialog._results_list.font()
            painter = QPainter(pm)
            delegate.paint(painter, opt, dialog._results_list.model().index(row, 0))
            painter.end()
            img = pm.toImage()
            teal_pixels = 0
            for y in range(img.height()):
                for x in range(img.width()):
                    c = img.pixelColor(x, y)
                    # Matches the teal Photo badge border/fill (#5bc9bf / #143f48)
                    if c.green() > c.red() + 25 and c.blue() > c.red() + 20 and c.green() >= 55:
                        teal_pixels += 1
            return teal_pixels

        assert _count_teal_badge_pixels(m31_row) > _count_teal_badge_pixels(ngc_row) + 150
    finally:
        dialog.close()
        app.processEvents()
