"""Offscreen Qt widget tests for SkyAtlasPlannerPanel and its custom target delegate."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QRect, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.sky_atlas_object_filters import (
    ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS,
    SKY_ATLAS_OBJECT_GROUP_BY_KEY,
)
from photometry_app.core.sky_atlas_planner import (
    DEFAULT_PLANNER_DSO_SUBTYPES,
    PlannedTarget,
    PlannerNightWindow,
)
from photometry_app.ui.sky_atlas_fov import compute_sky_atlas_fov
from photometry_app.ui.sky_atlas_planner_panel import (
    SkyAtlasPlannerPanel,
    _secondary_designation,
)


def _ensure_qapp() -> QApplication:
    if QCoreApplication.instance() is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_night_window(
    *,
    twilight_mode: str = "astronomical",
    dark_hours: float = 8.6,
    moon_illumination: float = 0.18,
    moon_phase_name: str = "Waxing Crescent",
    moon_max_altitude_deg: float = 34.0,
) -> PlannerNightWindow:
    # 2026-04-15 00:42 UTC == 2026-04-14 20:42 EDT (America/New_York, UTC-4)
    # 2026-04-15 09:18 UTC == 2026-04-15 05:18 EDT
    night_start = datetime(2026, 4, 14, 23, 0, tzinfo=UTC)
    night_end = datetime(2026, 4, 15, 11, 0, tzinfo=UTC)
    dark_start = None if twilight_mode == "daylight" else datetime(2026, 4, 15, 0, 42, tzinfo=UTC)
    dark_end = None if twilight_mode == "daylight" else datetime(2026, 4, 15, 9, 18, tzinfo=UTC)
    times = tuple(night_start + timedelta(hours=i) for i in range(13))
    sun_alts = tuple(-24.0 if 2 <= i <= 10 else -4.0 for i in range(13))
    moon_alts = tuple(max(-10.0, moon_max_altitude_deg - abs(i - 5) * 8.0) for i in range(13))
    dark_mask = tuple(2 <= i <= 10 for i in range(13))
    return PlannerNightWindow(
        night_start_utc=night_start,
        night_end_utc=night_end,
        dark_start_utc=dark_start,
        dark_end_utc=dark_end,
        twilight_mode=twilight_mode,
        dark_hours=dark_hours,
        moon_illumination=moon_illumination,
        moon_phase_name=moon_phase_name,
        moon_max_altitude_deg=moon_max_altitude_deg,
        sample_times_utc=times,
        sun_altitudes_deg=sun_alts,
        moon_altitudes_deg=moon_alts,
        dark_mask=dark_mask,
    )


def _make_sample_targets() -> list[PlannedTarget]:
    m51 = SkyAtlasObject(
        name="M51 Whirlpool Galaxy",
        object_type="Galaxy",
        ra_deg=202.47,
        dec_deg=47.20,
        magnitude=8.4,
        catalog="Messier",
        aliases=("M51", "NGC 5194"),
        constellation="Canes Venatici",
    )
    sh2_155 = SkyAtlasObject(
        name="Cave Nebula",
        object_type="Emission Nebula",
        ra_deg=344.2,
        dec_deg=62.6,
        magnitude=None,
        catalog="Sharpless",
        aliases=("Sh2-155", "Caldwell 9"),
        constellation="Cepheus",
    )
    m13 = SkyAtlasObject(
        name="M13 Hercules Cluster",
        object_type="Globular Cluster",
        ra_deg=250.42,
        dec_deg=36.46,
        magnitude=5.8,
        catalog="Messier",
        aliases=("M13", "NGC 6205"),
        constellation="Hercules",
    )
    return [
        PlannedTarget(
            sky_object=m51,
            subtype_key="galaxy_spiral",
            group_key="galaxies",
            subtype_label="Spiral",
            has_photo=True,
            score=91.4,
            peak_altitude_deg=78.2,
            transit_time_utc=datetime(2026, 4, 15, 4, 15, tzinfo=UTC),
            window_start_utc=datetime(2026, 4, 15, 0, 42, tzinfo=UTC),
            window_end_utc=datetime(2026, 4, 15, 8, 30, tzinfo=UTC),
            observable_hours=7.8,
            current_altitude_deg=54.0,
            moon_separation_deg=118.0,
            moon_interference="Clear",
            angular_size_arcmin=11.2,
            fov_fill_ratio=0.14,
            fov_fit_label="Ideal fit",
            dark_altitude_curve=(18.0, 28.0, 42.0, 58.0, 72.0, 78.2, 71.0, 55.0, 38.0, 24.0),
        ),
        PlannedTarget(
            sky_object=sh2_155,
            subtype_key="nebula_emission",
            group_key="nebulae",
            subtype_label="Emission",
            has_photo=False,
            score=64.0,
            peak_altitude_deg=52.5,
            transit_time_utc=datetime(2026, 4, 15, 6, 40, tzinfo=UTC),
            window_start_utc=datetime(2026, 4, 15, 3, 10, tzinfo=UTC),
            window_end_utc=datetime(2026, 4, 15, 9, 10, tzinfo=UTC),
            observable_hours=6.0,
            current_altitude_deg=31.0,
            moon_separation_deg=72.0,
            moon_interference="Low",
            angular_size_arcmin=50.0,
            fov_fill_ratio=0.45,
            fov_fit_label="Good fit",
            dark_altitude_curve=(45.0,),
        ),
        PlannedTarget(
            sky_object=m13,
            subtype_key="cluster_globular",
            group_key="clusters",
            subtype_label="Globular Cluster",
            has_photo=True,
            score=42.0,
            peak_altitude_deg=66.0,
            transit_time_utc=None,
            window_start_utc=None,
            window_end_utc=None,
            observable_hours=4.2,
            current_altitude_deg=22.0,
            moon_separation_deg=35.0,
            moon_interference="Moderate",
            angular_size_arcmin=20.0,
            fov_fill_ratio=None,
            fov_fit_label="",
            dark_altitude_curve=(),
        ),
    ]


def test_default_criteria_and_panel_geometry() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    assert panel.objectName() == "skyViewPopupCard"
    assert 480 <= panel.minimumWidth() <= 550
    assert 480 <= panel.maximumWidth() <= 550

    # Required public testing attributes exist and buttons start disabled with no plan
    assert panel.target_list.count() == 0
    assert panel.selected_target() is None
    assert not panel.go_button.isEnabled()
    assert not panel.frame_button.isEnabled()

    crit = panel.criteria()
    assert crit.min_altitude_deg == pytest.approx(30.0)
    assert crit.min_dark_window_hours == pytest.approx(0.5)
    assert crit.min_moon_separation_deg == pytest.approx(0.0)
    assert crit.enabled_subtypes == DEFAULT_PLANNER_DSO_SUBTYPES
    assert crit.imaged_only is False
    assert crit.fov_width_arcmin is None
    assert crit.fov_height_arcmin is None
    assert crit.fov_fit_only is False
    assert crit.bortle_class == 3
    assert crit.sort_mode == "best"
    assert crit.limit == 60
    assert crit.include_stars is False


def test_filter_controls_emit_criteria_changed_and_update_criteria() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    emissions: list[int] = []
    panel.criteriaChanged.connect(lambda: emissions.append(1))

    # Category chips
    panel.galaxies_chip.click()
    assert len(emissions) == 1
    assert panel.criteria().enabled_subtypes == frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)

    # Clicking already-checked chip does not re-emit
    panel.galaxies_chip.click()
    assert len(emissions) == 1

    panel.nebulae_chip.click()
    assert len(emissions) == 2
    assert panel.criteria().enabled_subtypes == frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["nebulae"].subtype_keys)

    panel.clusters_chip.click()
    assert len(emissions) == 3
    assert panel.criteria().enabled_subtypes == frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["clusters"].subtype_keys)

    panel.all_dso_chip.click()
    assert len(emissions) == 4
    assert panel.criteria().enabled_subtypes == DEFAULT_PLANNER_DSO_SUBTYPES

    # Independent toggle chips: Photo & Fits FOV
    panel.imaged_chip.click()
    assert len(emissions) == 5
    assert panel.criteria().imaged_only is True

    panel.fov_fit_chip.click()
    assert len(emissions) == 6
    assert panel.criteria().fov_fit_only is True

    # Min alt dropdown
    alt_idx = panel.min_alt_combo.findData(50.0)
    assert alt_idx >= 0
    panel.min_alt_combo.setCurrentIndex(alt_idx)
    assert len(emissions) == 7
    assert panel.criteria().min_altitude_deg == pytest.approx(50.0)

    # Moon separation dropdown
    moon_idx = panel.moon_sep_combo.findData(60.0)
    assert moon_idx >= 0
    panel.moon_sep_combo.setCurrentIndex(moon_idx)
    assert len(emissions) == 8
    assert panel.criteria().min_moon_separation_deg == pytest.approx(60.0)

    # Sort dropdown
    sort_idx = panel.sort_combo.findData("transit")
    assert sort_idx >= 0
    panel.sort_combo.setCurrentIndex(sort_idx)
    assert len(emissions) == 9
    assert panel.criteria().sort_mode == "transit"


def test_set_category_mode_and_sync_from_object_filter() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    emissions: list[int] = []
    panel.criteriaChanged.connect(lambda: emissions.append(1))

    # Non-emitting category switch
    panel.set_category_mode("nebulae", emit=False)
    assert len(emissions) == 0
    assert panel.nebulae_chip.isChecked()
    assert panel.criteria().enabled_subtypes == frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["nebulae"].subtype_keys)

    # Emitting category switch
    panel.set_category_mode("galaxies", emit=True)
    assert len(emissions) == 1
    assert panel.galaxies_chip.isChecked()

    # Sync custom subset including a star subtype -> shows Objects chip + include_stars=True
    custom = frozenset({"nebula_planetary", "star_multiple"})
    panel.sync_from_object_filter(custom, imaged_only=True, emit=False)
    assert len(emissions) == 1
    assert not panel.custom_filter_chip.isHidden()
    assert panel.custom_filter_chip.isChecked()
    crit = panel.criteria()
    assert crit.enabled_subtypes == custom
    assert crit.include_stars is True
    assert crit.imaged_only is True

    # Sync back to all subtypes with emit=True -> hides Objects chip and returns to All DSO
    panel.sync_from_object_filter(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS, imaged_only=False, emit=True)
    assert len(emissions) == 2
    assert panel.custom_filter_chip.isHidden()
    assert panel.all_dso_chip.isChecked()
    assert panel.criteria().enabled_subtypes == DEFAULT_PLANNER_DSO_SUBTYPES
    assert panel.criteria().include_stars is False
    assert panel.criteria().imaged_only is False


def test_set_fov_metrics_updates_criteria_and_tooltip() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    metrics = compute_sky_atlas_fov(500.0, 23.5, 15.7)
    panel.set_fov_metrics(metrics, enabled=True)

    crit = panel.criteria()
    assert crit.fov_width_arcmin == pytest.approx(metrics.width_arcmin)
    assert crit.fov_height_arcmin == pytest.approx(metrics.height_arcmin)
    assert metrics.compact_dimensions() in panel.fov_fit_chip.toolTip()
    assert "active" in panel.fov_fit_chip.toolTip().casefold()

    panel.set_fov_metrics(metrics, enabled=False)
    assert metrics.compact_dimensions() in panel.fov_fit_chip.toolTip()
    assert panel.criteria().fov_width_arcmin == pytest.approx(metrics.width_arcmin)

    panel.set_fov_metrics(None)
    assert panel.criteria().fov_width_arcmin is None
    assert panel.criteria().fov_height_arcmin is None


def test_set_plan_populates_summary_list_and_paints_delegate_cleanly() -> None:
    app = _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    window = _make_night_window()
    targets = _make_sample_targets()
    layout_signals: list[int] = []
    panel.layoutSizeChanged.connect(lambda: layout_signals.append(1))

    panel.set_plan(window, targets, timezone_name="America/New_York", bortle_class=4)
    app.processEvents()

    assert len(layout_signals) >= 1
    assert panel.night_summary_pill.text() == "Dark 20:42–05:18 (8.6h)"
    assert "Moon 18% Waxing Crescent" in panel.subtitle_label.text()
    assert "max 34°" in panel.subtitle_label.text()
    assert "Bortle 4" in panel.subtitle_label.text()
    assert panel.criteria().bortle_class == 4
    assert panel.target_list.count() == 3
    assert not panel.target_list.isHidden()
    assert panel._empty_frame.isHidden()
    assert panel.selected_target() == targets[0]
    assert panel.go_button.isEnabled()
    assert panel.frame_button.isEnabled()
    assert "3 targets" in panel.status_label.text()

    # Verify bottom line formatting (local time conversion + None magnitude omission)
    line0 = panel._delegate._format_bottom_line(targets[0])
    assert "Spiral" in line0
    assert "mag 8.4" in line0
    assert "Peak 78° at 00:15" in line0
    assert "7.8h" in line0
    assert "Moon 118°" in line0

    line1 = panel._delegate._format_bottom_line(targets[1])
    assert "mag" not in line1
    assert "Peak 52° at 02:40" in line1 or "Peak 53° at 02:40" in line1

    # Verify secondary designation helper picks concise non-redundant catalog ID
    assert _secondary_designation(targets[0].sky_object) == "NGC 5194"
    assert _secondary_designation(targets[1].sky_object) == "Sh2-155"

    # Paint every delegate row (normal + selected + hovered) cleanly onto an offscreen QPixmap
    delegate = panel.target_list.itemDelegate()
    for row in range(panel.target_list.count()):
        for state in (
            QStyle.StateFlag.State_Enabled,
            QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected,
            QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_MouseOver,
        ):
            pixmap = QPixmap(462, 62)
            pixmap.fill(QColor("#101925"))
            painter = QPainter(pixmap)
            option = QStyleOptionViewItem()
            option.rect = QRect(0, 0, 462, 62)
            option.state = state
            option.font = panel.target_list.font()
            option.widget = panel.target_list
            index = panel.target_list.model().index(row, 0)
            delegate.paint(painter, option, index)
            painter.end()

            img: QImage = pixmap.toImage()
            bg_rgb = QColor("#101925").rgb()
            non_bg = sum(
                1
                for y in range(0, img.height(), 4)
                for x in range(0, img.width(), 4)
                if img.pixel(x, y) != bg_rgb
            )
            assert non_bg > 50, f"Expected painted delegate pixels for row {row}"


def test_twilight_modes_and_below_horizon_moon_summary() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()

    nautical = _make_night_window(twilight_mode="nautical", dark_hours=3.2, moon_max_altitude_deg=-12.0)
    panel.set_plan(nautical, [], timezone_name="UTC", bortle_class=2)
    assert "Nautical" in panel.night_summary_pill.text()
    assert "3.2h" in panel.night_summary_pill.text()
    assert "below horizon" in panel.subtitle_label.text()

    daylight = _make_night_window(twilight_mode="daylight", dark_hours=0.0)
    panel.set_plan(daylight, [], timezone_name="UTC", bortle_class=5)
    assert "No darkness" in panel.night_summary_pill.text()

    panel.set_plan(None, [], timezone_name="UTC", bortle_class=6)
    assert "No site" in panel.night_summary_pill.text()


def test_target_selection_buttons_double_click_and_return_key() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    targets = _make_sample_targets()
    panel.set_plan(_make_night_window(), targets, timezone_name="UTC")

    selected_events: list[SkyAtlasObject] = []
    framed_events: list[SkyAtlasObject] = []
    panel.targetSelected.connect(selected_events.append)
    panel.targetFrameRequested.connect(framed_events.append)

    # Go to button emits first selected target
    panel.go_button.click()
    assert selected_events == [targets[0].sky_object]

    # Change selection to second row and click Go & Frame FOV
    panel.target_list.setCurrentRow(1)
    assert panel.selected_target() == targets[1]
    panel.frame_button.click()
    assert framed_events == [targets[1].sky_object]

    # Double-clicking third row emits targetSelected with that item's sky_object
    panel.target_list.itemDoubleClicked.emit(panel.target_list.item(2))
    assert selected_events == [targets[0].sky_object, targets[2].sky_object]

    # Pressing Return emits targetSelected for current row
    key_event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    panel.target_list.keyPressEvent(key_event)
    assert selected_events == [targets[0].sky_object, targets[2].sky_object, targets[1].sky_object]


def test_empty_target_list_shows_empty_state_and_disables_actions() -> None:
    _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    targets = _make_sample_targets()
    window = _make_night_window()

    panel.set_plan(window, targets)
    assert panel.go_button.isEnabled()
    assert panel.frame_button.isEnabled()

    # Transition to empty results
    panel.set_plan(window, [])
    assert panel.target_list.count() == 0
    assert panel.target_list.isHidden()
    assert not panel._empty_frame.isHidden()
    assert "No targets match" in panel.empty_label.text()
    assert panel.selected_target() is None
    assert not panel.go_button.isEnabled()
    assert not panel.frame_button.isEnabled()
    assert "0 targets" in panel.status_label.text()

    # Custom empty message override
    panel.set_plan(window, [], empty_message="Wait for astronomical twilight.")
    assert panel.empty_label.text() == "Wait for astronomical twilight."

    # Disabled buttons emit nothing
    emitted: list[object] = []
    panel.targetSelected.connect(emitted.append)
    panel.targetFrameRequested.connect(emitted.append)
    panel.go_button.click()
    panel.frame_button.click()
    assert emitted == []


def test_panel_height_fits_800px_window_and_renders_full_widget() -> None:
    app = _ensure_qapp()
    panel = SkyAtlasPlannerPanel()
    window = _make_night_window()
    base_targets = _make_sample_targets()
    many_targets = [base_targets[i % len(base_targets)] for i in range(25)]

    panel.set_fov_metrics(compute_sky_atlas_fov(500.0, 23.5, 15.7), enabled=True)
    panel.set_plan(window, many_targets, timezone_name="America/New_York", bortle_class=3)
    panel.resize(panel.sizeHint())
    app.processEvents()

    assert 480 <= panel.width() <= 550
    assert panel.height() <= 680, f"Panel height {panel.height()}px should fit comfortably inside an 800px window"

    pixmap = QPixmap(panel.size())
    pixmap.fill(QColor("#000000"))
    panel.render(pixmap)
    assert not pixmap.isNull()
    img = pixmap.toImage()
    black_rgb = QColor("#000000").rgb()
    painted = sum(
        1
        for y in range(0, img.height(), 8)
        for x in range(0, img.width(), 8)
        if img.pixel(x, y) != black_rgb
    )
    assert painted > 200


def test_main_window_tonight_planner_imaged_filter_and_search_integration() -> None:
    from unittest.mock import patch

    from photometry_app.core.models import AppMode
    from photometry_app.core.sky_atlas import load_sky_atlas_objects
    from photometry_app.ui.main_window import MainWindow

    app = _ensure_qapp()
    objects = load_sky_atlas_objects(None, enabled_deep_sky_catalogs={"Messier", "NGC"})
    win = MainWindow()
    with patch("photometry_app.ui.main_window.load_sky_atlas_objects", return_value=objects):
        win._handle_app_mode_changed(AppMode.SKY_VIEW)
    app.processEvents()

    canvas = win._sky_view_canvas
    canvas.set_observer_context(40.7, -74.0, 10.0, site_name="New York", configured=True)
    canvas.set_simulation_frame_time(datetime(2026, 4, 15, 5, 0, tzinfo=UTC), time_rate=1.0, playing=False)
    canvas.set_bortle_class(3)

    # 1. Right toolbar hosts the Tonight button and refreshes a real ranked plan
    assert hasattr(win, "_sky_view_tonight_button")
    assert not win._sky_view_tonight_button.icon().isNull()
    win._refresh_sky_view_tonight_plan()
    tonight_panel = win._sky_view_tonight_panel
    assert tonight_panel.target_list.count() >= 10
    first_planned = tonight_panel.selected_target()
    assert first_planned is not None
    assert first_planned.peak_altitude_deg >= 30.0

    # 2. Clicking "Go & Frame FOV" selects the target, enables FOV overlay, and frames it
    assert not canvas.fov_config().enabled
    tonight_panel.frame_button.click()
    app.processEvents()
    assert canvas.selected_object() is not None
    assert canvas.selected_object().name == first_planned.sky_object.name
    assert canvas.fov_config().enabled

    # 3. Objects panel "Imaged only" filter filters canvas & updates right toolbar badge
    win._refresh_sky_view_object_filter_counts()
    obj_panel = win._sky_view_objects_panel
    assert "Imaged only (" in obj_panel.imaged_only_button.text()
    obj_panel.imaged_only_button.click()
    app.processEvents()
    assert canvas.imaged_only_filter() is True
    assert win._sky_view_objects_button.isChecked()
    assert "Imaged only" in win._sky_view_objects_button.toolTip()

    m31 = next(o for o in objects if "M31" in (o.name, *o.aliases))
    ngc6580 = next(o for o in objects if o.name == "NGC 6580")
    assert canvas._is_object_enabled_by_filter(m31) is True
    assert canvas._is_object_enabled_by_filter(ngc6580) is False

    # 4. Object card shows resolved type label ("Galaxy") for formerly coded NGC 6580 ("-")
    win._sync_sky_view_object_panel(ngc6580)
    assert win._sky_view_object_type_pill.text() == "Galaxy"

    # 5. Search dialog inherits active Imaged-only filter and browses imaged objects on empty query
    win._show_sky_view_search_popup()
    app.processEvents()
    dlg = win._sky_view_search_dialog
    assert dlg is not None
    assert dlg.imaged_only_button.isChecked()
    assert len(dlg.results) >= 150
    result_names = {obj.name for obj in dlg.results}
    # Distinct targets sharing a wide texture (e.g. M8 Lagoon & M20 Trifid) stay separately browsable
    assert any("M8" in (o.name, *o.aliases) for o in dlg.results)
    assert any("M20" in (o.name, *o.aliases) for o in dlg.results)
    assert len(result_names) == len(dlg.results)
    dlg.reject()

    # Reset via Show all clears imaged_only cleanly
    obj_panel.show_all_button.click()
    app.processEvents()
    assert canvas.imaged_only_filter() is False
    assert not win._sky_view_objects_button.isChecked()

    win.close()
    app.processEvents()


