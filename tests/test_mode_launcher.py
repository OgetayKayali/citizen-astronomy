from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QEnterEvent, QImage, QPainter, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from photometry_app.core.deck_summary import DeckSummary, save_deck_summary
from photometry_app.app_metadata import APP_WINDOW_TITLE_NAME, APP_VERSION
from photometry_app.core.models import AppMode
from photometry_app.core.settings import AppSettings
from photometry_app.ui.mode_launcher import (
    EXPLORE_LEARN_ENTRIES,
    MODE_LAUNCHER_ENTRIES,
    SCIENCE_WORKFLOW_ENTRIES,
    SCIENCE_WORKFLOW_LABEL,
    SIMULATION_ENTRIES,
    SIMULATIONS_LABEL,
    VISUALIZATIONS_TOOLS_LABEL,
    _CONTENT_MAX_WIDTH,
    ModeLauncherWidget,
    ModeLauncherCard,
    launcher_content_width,
    _draw_cover_pixmap,
    _resolve_mode_launcher_image,
    launcher_grid_column_count,
)


class ModeLauncherSettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._config_dir = tempfile.TemporaryDirectory()
        self._previous_config_path = os.environ.get("CITIZEN_PHOTOMETRY_CONFIG_PATH")
        os.environ["CITIZEN_PHOTOMETRY_CONFIG_PATH"] = str(Path(self._config_dir.name) / "settings.json")

    def tearDown(self) -> None:
        if self._previous_config_path is None:
            os.environ.pop("CITIZEN_PHOTOMETRY_CONFIG_PATH", None)
        else:
            os.environ["CITIZEN_PHOTOMETRY_CONFIG_PATH"] = self._previous_config_path
        self._config_dir.cleanup()

    def test_show_mode_launcher_defaults_to_true(self) -> None:
        settings = AppSettings.defaults(Path(self._config_dir.name))
        self.assertTrue(settings.show_mode_launcher_on_startup)


class ModeLauncherWidgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_launcher_lists_primary_modes(self) -> None:
        modes = {entry.mode for entry in MODE_LAUNCHER_ENTRIES}
        self.assertEqual(
            modes,
            {
                AppMode.DIFFERENTIAL_PHOTOMETRY,
                AppMode.ASTEROID_COMET_DETECTION,
                AppMode.HR_DIAGRAM,
                AppMode.TRANSIENT_FINDER,
                AppMode.SKY_EXPLORER,
                AppMode.SKY_VIEW,
                AppMode.DISTANCE_MAP,
                AppMode.ASTROSTACK,
                AppMode.BLACK_HOLE,
                AppMode.GALAXY_MERGER,
                AppMode.CLUSTER_FLOW,
                AppMode.BINARY_LIGHT_LAB,
                AppMode.AURORA_MAGNETOSPHERE,
            },
        )

    def test_science_workflow_row_order(self) -> None:
        science_titles = [entry.title for entry in SCIENCE_WORKFLOW_ENTRIES]
        self.assertEqual(
            science_titles,
            ["Differential Photometry", "Asteroid / Comet Detection", "Transient Finder"],
        )

    def test_visualizations_tools_row_order(self) -> None:
        explore_titles = [entry.title for entry in EXPLORE_LEARN_ENTRIES]
        self.assertEqual(
            explore_titles,
            ["Sky Atlas", "Sky Explorer", "HR Diagram", "Distance Map", "Deep Stack"],
        )

    def test_section_labels_name_the_workflows(self) -> None:
        self.assertEqual(SCIENCE_WORKFLOW_LABEL, "Detect & Measure")
        self.assertEqual(VISUALIZATIONS_TOOLS_LABEL, "Explore & Process")
        self.assertEqual(SIMULATIONS_LABEL, "Interactive Simulations")
        self.assertEqual([entry.title for entry in SIMULATION_ENTRIES], ["Black Hole", "Galaxy Merger", "Cluster Flow", "Binary Light Lab", "Aurora & Magnetosphere Lab"])

    def test_launcher_header_names_the_app_and_version(self) -> None:
        launcher = ModeLauncherWidget()
        title = launcher.findChild(QLabel, "modeLauncherHeaderTitle")
        self.assertEqual(title.text(), APP_WINDOW_TITLE_NAME)
        self.assertIn(APP_VERSION, title.toolTip())
        self.assertTrue(launcher.navigation.home.isChecked())
        self.assertFalse(launcher.activity.isHidden())
        self.assertEqual(launcher.navigation.research.text(), "Research Network")

    def test_network_bar_stays_on_home_when_signed_out_and_scrolling(self) -> None:
        launcher = ModeLauncherWidget()
        self.addCleanup(launcher.close)
        launcher.resize(2556, 1316)
        launcher.show()
        self._app.processEvents()
        bar = launcher.activity
        self.assertEqual(launcher._status_row.width(), launcher._content_column.width())
        self.assertLess(bar.geometry().right(), launcher.deck_activity.geometry().left())
        launcher.resize(900, 650)
        self._app.processEvents()
        self.assertEqual(launcher.width(), 900)
        self.assertEqual(launcher._status_row.width(), launcher._content_column.width())
        self.assertLess(bar.geometry().right(), launcher.deck_activity.geometry().left())
        self.assertTrue(bar.heading.isVisible())
        self.assertTrue(bar.open_network.isVisible())
        self.assertIn("Sign in", bar.open_network.text())
        self.assertFalse(bar.pause.isVisible())
        self.assertFalse(bar.bar.isVisible())
        self.assertFalse(bar.view.isVisible())
        position = bar.mapTo(launcher, bar.rect().topLeft())
        scroll = launcher._scroll_area.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        scroll.setValue(scroll.maximum())
        self._app.processEvents()
        self.assertEqual(bar.mapTo(launcher, bar.rect().topLeft()), position)
        self.assertTrue(bar.isVisible())
        requests = []
        launcher.research_requested.connect(lambda: requests.append("network"))
        launcher.view_run_requested.connect(lambda: requests.append("worker"))
        bar.open_network.click()
        self.assertEqual(requests, ["network"])

    def _with_summary(self, summary, *, library: bool = True) -> ModeLauncherWidget:
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        deck = Path(temp.name) / "deck.json"
        environment = patch.dict(os.environ, {"CITIZEN_PHOTOMETRY_OBSERVATION_DECK_PATH": str(deck)})
        environment.start()
        self.addCleanup(environment.stop)
        if library:
            deck.write_text("{}", encoding="utf-8")
        if summary is not None:
            save_deck_summary(summary)
        launcher = ModeLauncherWidget()
        self.addCleanup(launcher.close)
        launcher.resize(1440, 960)
        launcher.show()
        self._app.processEvents()
        return launcher

    def test_top_bar_order_puts_the_deck_after_the_research_network(self) -> None:
        launcher = self._with_summary(None, library=False)
        bar = launcher.navigation
        ordered = sorted((bar.home, bar.research, bar.deck, bar.assistant, bar.tutorials), key=lambda button: button.x())
        self.assertEqual([button.text() for button in ordered], ["Home", "Research Network", "Observation Deck", "AI Assistant", "Tutorials"])
        self.assertLess(launcher.activity.x(), launcher.deck_activity.x())

    def test_deck_strip_shows_the_archive_and_opens_the_right_page(self) -> None:
        launcher = self._with_summary(DeckSummary(191.2 * 3600, 10, 2))
        opened = []
        launcher.deck_requested.connect(opened.append)
        strip = launcher.deck_activity
        self.assertEqual(strip.detail.text(), "191.2 h on 10 objects")
        self.assertEqual(strip.review.text(), "2 to review")
        self.assertEqual(launcher.navigation.deck._count, 2)
        for button in (strip.open_deck, strip.review, launcher.navigation.deck):
            button.click()
        self.assertEqual(opened, ["overview", "briefing", "overview"])

    def test_deck_strip_invites_a_first_folder(self) -> None:
        for summary in (None, DeckSummary()):
            with self.subTest(summary=summary):
                launcher = self._with_summary(summary, library=False)
                opened = []
                launcher.deck_requested.connect(opened.append)
                self.assertIn("Add a folder", launcher.deck_activity.detail.text())
                self.assertFalse(launcher.deck_activity.review.isVisible())
                self.assertEqual(launcher.navigation.deck._count, 0)
                launcher.deck_activity.open_deck.click()
                self.assertEqual(opened, ["add"])

    def test_an_older_library_without_a_summary_can_be_opened(self) -> None:
        launcher = self._with_summary(None)
        opened = []
        launcher.deck_requested.connect(opened.append)
        launcher.deck_activity.open_deck.click()
        self.assertEqual(opened, ["overview"])

    def test_top_bar_and_strips_fit_at_every_width(self) -> None:
        launcher = self._with_summary(DeckSummary(1234 * 3600, 118, 120))
        bar = launcher.navigation
        for width in (2560, 1920, 1440, 1300, 1200, 1100, 1024, 960, 900, 820, 760, 700, 640, 560, 480):
            launcher.resize(width, 900)
            self._app.processEvents()
            with self.subTest(width=width):
                shown = [w for w in (bar.logo, bar.title, bar.home, bar.research, bar.deck, bar.assistant, bar.tutorials, bar.settings) if w.isVisible()]
                for left, right in zip(shown, shown[1:]):
                    self.assertLessEqual(left.geometry().right(), right.geometry().left() + 1)
                self.assertLessEqual(shown[-1].geometry().right(), bar.width())
                for button in shown[2:] if bar.logo.isVisible() else shown:
                    if hasattr(button, "minimumSizeHint") and getattr(button, "text", None) and button.text():
                        self.assertGreaterEqual(button.width(), button.minimumSizeHint().width() - 1, button.text())
                strip = launcher.deck_activity
                if strip.isVisible():
                    self.assertLessEqual(strip.open_deck.geometry().right(), strip.width())
                    self.assertGreaterEqual(strip.heading.width(), strip.heading.sizeHint().width() - 1)

    def test_launcher_places_section_headings_with_their_cards(self) -> None:
        launcher = ModeLauncherWidget()
        launcher.resize(1675, 895)
        launcher.show()
        QApplication.processEvents()
        try:
            science_title = launcher.findChild(QLabel, "modeLauncherSectionScience")
            explore_title = launcher.findChild(QLabel, "modeLauncherSectionExplore")
            simulation_title = launcher.findChild(QLabel, "modeLauncherSectionSimulations")
            self.assertIsNotNone(science_title)
            self.assertIsNotNone(explore_title)
            self.assertIsNotNone(simulation_title)
            assert science_title is not None and explore_title is not None and simulation_title is not None
            self.assertEqual(science_title.text(), "Detect & Measure")
            self.assertEqual(explore_title.text(), "Explore & Process")
            self.assertEqual(simulation_title.text(), "Interactive Simulations")
            self.assertIs(launcher.findChild(QWidget, "modeLauncherEditorialScience"), None)
            self.assertIs(launcher.findChild(QWidget, "modeLauncherEditorialExplore"), None)
            science_card = launcher._cards_by_mode[AppMode.DIFFERENTIAL_PHOTOMETRY]  # noqa: SLF001
            explore_card = launcher._cards_by_mode[AppMode.SKY_VIEW]  # noqa: SLF001
            simulation_card = launcher._cards_by_mode[AppMode.BLACK_HOLE]  # noqa: SLF001
            science_title_pos = science_title.mapTo(launcher, science_title.rect().topLeft())
            science_card_pos = science_card.mapTo(launcher, science_card.rect().topLeft())
            explore_title_pos = explore_title.mapTo(launcher, explore_title.rect().topLeft())
            explore_card_pos = explore_card.mapTo(launcher, explore_card.rect().topLeft())
            simulation_title_pos = simulation_title.mapTo(launcher, simulation_title.rect().topLeft())
            simulation_card_pos = simulation_card.mapTo(launcher, simulation_card.rect().topLeft())
            self.assertLess(science_title_pos.y(), science_card_pos.y())
            self.assertLess(explore_title_pos.y(), explore_card_pos.y())
            self.assertLess(explore_card_pos.y(), simulation_title_pos.y())
            self.assertLess(simulation_title_pos.y(), simulation_card_pos.y())
            self.assertLess(abs(science_title_pos.x() - science_card_pos.x()), 32)
            self.assertLess(abs(explore_title_pos.x() - explore_card_pos.x()), 32)
            self.assertLess(abs(simulation_title_pos.x() - simulation_card_pos.x()), 32)
        finally:
            launcher.close()

    def test_primary_cards_are_larger_and_text_sits_below_the_image(self) -> None:
        launcher = ModeLauncherWidget()
        launcher.resize(1675, 895)
        launcher.show()
        QApplication.processEvents()
        try:
            science_card = launcher._cards_by_mode[AppMode.DIFFERENTIAL_PHOTOMETRY]  # noqa: SLF001
            explore_card = launcher._cards_by_mode[AppMode.ASTROSTACK]  # noqa: SLF001
            black_hole_card = launcher._cards_by_mode[AppMode.BLACK_HOLE]  # noqa: SLF001
            self.assertEqual(black_hole_card.width(), explore_card.width())
            self.assertGreater(science_card.width(), explore_card.width())
            self.assertGreater(science_card.height(), explore_card.height())
            self.assertLess(science_card.height(), 520)
            self.assertGreaterEqual(science_card.width(), 400)
            self.assertLessEqual(science_card.width(), 470)
            self.assertGreaterEqual(explore_card.width(), 230)
            self.assertLessEqual(explore_card.width(), 280)
            scroll = launcher._scroll_area.verticalScrollBar()  # noqa: SLF001
            self.assertEqual(scroll.maximum(), 0)
            self.assertGreater(science_card.image_band_height(), explore_card.image_band_height())
            for card in (science_card, explore_card):
                self.assertGreater(card.footer_band_height(), 36)
                self.assertGreaterEqual(card.height(), card.image_band_height() + card.footer_band_height())
        finally:
            launcher.close()

    def test_mode_launcher_wrapped_rows_scroll_in_small_window(self) -> None:
        launcher = ModeLauncherWidget()
        self.addCleanup(launcher.close)
        launcher.resize(960, 690)
        launcher.show()
        QApplication.processEvents()
        self.assertGreater(launcher._scroll_area.verticalScrollBar().maximum(), 0)
        self.assertLess(launcher._science_row.geometry().bottom(), launcher._explore_heading.y())
        self.assertLess(launcher._explore_row.geometry().bottom(), launcher._simulation_heading.y())
        launcher.resize(1440, 900)
        QApplication.processEvents()
        self.assertEqual(launcher._scroll_area.verticalScrollBar().maximum(), 0)

    def test_launcher_emits_selected_mode(self) -> None:
        launcher = ModeLauncherWidget()
        received: list[AppMode] = []
        launcher.mode_selected.connect(received.append)
        card = launcher._cards_by_mode[AppMode.TRANSIENT_FINDER]  # noqa: SLF001
        card.click()
        self.assertEqual(received, [AppMode.TRANSIENT_FINDER])

    def test_launcher_content_max_width_is_desktop_friendly(self) -> None:
        self.assertGreaterEqual(_CONTENT_MAX_WIDTH, 1250)
        self.assertLessEqual(_CONTENT_MAX_WIDTH, 2200)
        self.assertGreater(launcher_content_width(2556), 2000)
        self.assertEqual(launcher_content_width(3840), _CONTENT_MAX_WIDTH)
        reference = launcher_content_width(1650)
        self.assertGreaterEqual(reference, 1300)
        self.assertLessEqual(reference, 1400)

    def test_launcher_uses_wide_desktop_without_a_large_top_gap(self):
        launcher = ModeLauncherWidget()
        self.addCleanup(launcher.close)
        launcher.resize(2556, 1316)
        launcher.show()
        QApplication.processEvents()
        self.assertGreater(launcher._content_column.width(), 2000)
        self.assertLessEqual(launcher._content_column.y(), 36)
        self.assertEqual(launcher._scroll_area.verticalScrollBar().maximum(), 0)
        self.assertGreater(launcher._simulation_row.height(), 280)

    def test_launcher_grid_breakpoints(self) -> None:
        self.assertEqual(launcher_grid_column_count(1500, tier="explore", card_count=5), 5)
        self.assertEqual(launcher_grid_column_count(1720, tier="explore", card_count=5), 5)
        self.assertEqual(launcher_grid_column_count(900, tier="explore", card_count=5), 3)
        self.assertEqual(launcher_grid_column_count(1720, tier="science"), 3)
        self.assertEqual(launcher_grid_column_count(1720, tier="explore"), 3)
        self.assertEqual(launcher_grid_column_count(700, tier="science"), 2)
        self.assertEqual(launcher_grid_column_count(480, tier="science"), 1)

    def test_launcher_emits_every_mode(self) -> None:
        launcher = ModeLauncherWidget()
        received: list[AppMode] = []
        launcher.mode_selected.connect(received.append)
        for mode in (
            AppMode.DIFFERENTIAL_PHOTOMETRY,
            AppMode.ASTEROID_COMET_DETECTION,
            AppMode.TRANSIENT_FINDER,
            AppMode.SKY_VIEW,
            AppMode.SKY_EXPLORER,
            AppMode.HR_DIAGRAM,
            AppMode.DISTANCE_MAP,
            AppMode.ASTROSTACK,
            AppMode.BLACK_HOLE,
            AppMode.GALAXY_MERGER,
            AppMode.CLUSTER_FLOW,
            AppMode.BINARY_LIGHT_LAB,
            AppMode.AURORA_MAGNETOSPHERE,
        ):
            received.clear()
            launcher._cards_by_mode[mode].click()  # noqa: SLF001
            self.assertEqual(received, [mode])

    def test_previews_do_not_block_selection_or_survive_a_hidden_launcher(self) -> None:
        with patch("photometry_app.ui.mode_launcher.QThreadPool") as pool:
            launcher = ModeLauncherWidget()
            self.addCleanup(launcher.close)
            self.assertFalse(pool.globalInstance.called)
            launcher.show()
            pool.globalInstance.return_value.start.assert_called_once()
            mode = AppMode.ASTEROID_COMET_DETECTION
            card = launcher._cards_by_mode[mode]
            selected = []
            launcher.mode_selected.connect(selected.append)
            card.click()
            self.assertEqual(selected, [mode])
            previous = launcher._previews
            image = QImage(32, 32, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.red)
            previous.publish(mode, image)
            launcher.hide()
            self.assertTrue(previous.cancelled)
            launcher.show()
            self._app.processEvents()
            self.assertTrue(card._master.isNull(), "Stale preview from the previous session")
            self.assertIsNot(previous, launcher._previews)

    def test_hover_highlights_cards_without_changing_posters_or_showing_tooltips(self) -> None:
        launcher = ModeLauncherWidget()
        self.addCleanup(launcher.close)
        launcher.resize(1600, 970)
        launcher.show()
        cards = list(launcher._cards_by_mode.values())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self._app.processEvents()
            if all(not c._master.isNull() for c in cards):
                break
            time.sleep(.01)
        self.assertTrue(all(not c._master.isNull() for c in cards))
        # A card can be off the desktop or under another window. Exercise its
        # actual enter/leave handlers without taking over the user's pointer.
        for card in cards:
            QApplication.sendEvent(card, QEvent(QEvent.Type.Leave))
        QTest.qWait(200)  # Let the resize refinement timer settle before comparing pixels.
        for card in cards:
            with self.subTest(mode=card.entry.mode):
                self.assertEqual(card._image_path.parent.name, "cards")
                self.assertEqual(card._image_path.stem, Path(card.entry.image_names[0]).stem.lower())
                self.assertEqual(card.toolTip(), "")
                self.assertEqual(card.accessibleDescription(), card.entry.detail or card.entry.subtitle)
                footer = card._footer_rect().toAlignedRect()
                before = card.grab(footer).toImage()
                poster = card._ensure_cover().toImage()
                center = QPointF(card.rect().center())
                QApplication.sendEvent(card, QEnterEvent(
                    center, card.mapTo(launcher, center), card.mapToGlobal(center)))
                QTest.qWait(100)
                self.assertNotEqual(card.grab(footer).toImage(), before)
                self.assertEqual(card._ensure_cover().toImage(), poster)
                QApplication.sendEvent(card, QEvent(QEvent.Type.Leave))
        QTest.qWait(250)
        self.assertTrue(all(c._hover_progress == 0 for c in cards))
        launcher.hide()
        self.assertTrue(all(not c._master.isNull() for c in cards))


class ModeLauncherAssetResolutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_resolve_mode_launcher_image_is_case_insensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            assets_dir = Path(tmp_dir) / "assets" / "mode_launcher"
            assets_dir.mkdir(parents=True)
            image_path = assets_dir / "Sky_Explorer.png"
            image_path.write_bytes(b"placeholder")
            with patch("photometry_app.ui.mode_launcher.application_root_path", return_value=Path(tmp_dir)):
                resolved = _resolve_mode_launcher_image(("sky_explorer.png",))
            self.assertEqual(resolved, image_path)

    def test_card_uses_original_when_poster_is_missing(self) -> None:
        entry = SIMULATION_ENTRIES[0]
        with tempfile.TemporaryDirectory() as tmp_dir:
            original = Path(tmp_dir) / "assets" / "mode_launcher" / entry.image_names[0]
            original.parent.mkdir(parents=True)
            original.touch()
            with patch("photometry_app.ui.mode_launcher.application_root_path", return_value=Path(tmp_dir)):
                card = ModeLauncherCard(entry)
                self.addCleanup(card.close)
                self.assertEqual(card._image_path, original)

    def test_chart_posters_fit_both_tall_and_wide_cards(self) -> None:
        entry = SCIENCE_WORKFLOW_ENTRIES[0]
        card = ModeLauncherCard(entry)
        self.addCleanup(card.close)
        image = QImage(300, 100, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        card.set_preview(image)
        for width, height in ((200, 125), (480, 90)):
            with self.subTest(width=width, height=height):
                card.resize(width, height + card.footer_band_height() + 2)
                card.set_band_heights(image_height=height, footer_height=card.footer_band_height())
                cover = card._ensure_cover().toImage()
                # The entire 3:1 image should fit without cropping or stretching.
                white = QColor(Qt.GlobalColor.white)
                w, h = cover.width(), cover.height()
                line = sum(cover.pixelColor(x, h // 2) == white for x in range(w))
                column = sum(cover.pixelColor(w // 2, y) == white for y in range(h))
                self.assertAlmostEqual(line, 3 * column, delta=3)
                self.assertTrue(line == w or column == h)

    def test_mode_entries_reference_user_asset_names(self) -> None:
        image_names = {entry.mode: entry.image_names[0] for entry in MODE_LAUNCHER_ENTRIES}
        self.assertEqual(image_names[AppMode.DIFFERENTIAL_PHOTOMETRY], "differential_photometry.jpg")
        self.assertEqual(image_names[AppMode.ASTEROID_COMET_DETECTION], "asteroid.gif")
        self.assertEqual(image_names[AppMode.HR_DIAGRAM], "hr_diagram.png")
        self.assertEqual(image_names[AppMode.TRANSIENT_FINDER], "Transient.gif")
        self.assertEqual(image_names[AppMode.SKY_EXPLORER], "Sky_Explorer.png")
        self.assertEqual(image_names[AppMode.SKY_VIEW], "sky_atlas.jpg")
        self.assertEqual(image_names[AppMode.DISTANCE_MAP], "distance_map.png")
        self.assertEqual(image_names[AppMode.ASTROSTACK], "astrostack.gif")
        self.assertEqual(image_names[AppMode.BLACK_HOLE], "black_hole.jpg")
        self.assertEqual(image_names[AppMode.GALAXY_MERGER], "galaxy_merger.jpg")
        self.assertEqual(image_names[AppMode.CLUSTER_FLOW], "cluster_flow.jpg")

    def test_sky_atlas_subtitle_mentions_all_sky_map(self) -> None:
        sky_atlas_entry = next(entry for entry in MODE_LAUNCHER_ENTRIES if entry.mode is AppMode.SKY_VIEW)
        self.assertIn("all-sky map", sky_atlas_entry.subtitle)

    def test_draw_cover_pixmap_preserves_aspect_ratio(self) -> None:
        source = QPixmap(200, 100)
        source.fill(QColor("white"))
        scaled = source.scaled(
            QSize(100, 100),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.assertEqual(scaled.width(), 200)
        self.assertEqual(scaled.height(), 100)

        target = QRectF(0.0, 0.0, 100.0, 100.0)
        image = QImage(100, 100, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        _draw_cover_pixmap(painter, source, target)
        painter.end()
        self.assertGreater(image.pixelColor(0, 50).alpha(), 0)
        self.assertGreater(image.pixelColor(99, 50).alpha(), 0)
