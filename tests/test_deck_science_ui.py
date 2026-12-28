"""The assistant's deck search tools, the Science tab, and their wiring into the main window."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from photometry_app.assistant.credentials import API_KEY_ENV_VAR, set_credential_store
from photometry_app.assistant.deck_science_tools import DeckSearchState, deck_science_tools
from photometry_app.assistant.file_guard import GuardedFileWriter
from photometry_app.assistant.messages import ToolCall
from photometry_app.assistant.tools import ApprovalDecision, ToolContext, ToolRegistry, execute_tool_call
from photometry_app.core.deck_science import FOLLOW_UP, run_deck_search
from photometry_app.core.models import AppMode
from photometry_app.core.observation_deck import scan_observation_deck, set_observation_deck_exclusions, update_deck_images
from photometry_app.ui.deck_science_view import DeckScienceView
from photometry_app.ui.main_window import MainWindow  # Must load before the QApplication exists.
from tests.test_deck_science import RA, DeckScienceCase, FakeAsteroids, FakeCatalog


def offline_search(series, settings, **options):
    return run_deck_search(series, settings, **{**options, "catalog_service": FakeCatalog(), "asteroid_service": FakeAsteroids()})


class FakeBridge:
    def __init__(self, library, settings) -> None:
        self.library, self.settings = library, settings
        self.mode = AppMode.SKY_EXPLORER
        self.started: list[tuple] = []
        self.stored = 0
        self.cancelled = 0
        self.state = DeckSearchState(running=False)
        self.never_finish = False

    def current_mode(self, _cancel): return self.mode
    def mode_switch_notes(self, _mode, _cancel): return ("Anything loaded in Sky Explorer is cleared when you leave it.",)
    def deck_library(self, _cancel): return self.library
    def deck_busy(self, _cancel): return False
    def open_deck(self, _cancel): self.mode = AppMode.ASTRO_TOOLS

    def store_deck_index(self, images, _cancel):
        self.stored += len(images)
        self.library = update_deck_images(self.library, images)

    def start_deck_search(self, series, goal, _cancel):
        self.started.append(series)
        self.state = DeckSearchState(running=True, message="Working")

    def deck_search_state(self, _cancel):
        state = self.state
        if state.running and self.started and not self.never_finish:
            self.state = DeckSearchState(running=False, report=offline_search(self.started[-1], self.settings).report)
        return state

    def cancel_deck_search(self): self.cancelled += 1


class DeckScienceToolsTest(DeckScienceCase):
    def setUp(self) -> None:
        super().setUp()
        self.nights([0, 0, 400, 300])
        self.bridge = FakeBridge(scan_observation_deck(self.root), self.settings)
        self.registry = ToolRegistry(deck_science_tools(self.bridge, sleep=lambda _seconds: None))
        self.context = ToolContext(writer=GuardedFileWriter())
        self.plans: list = []

    def call(self, name, arguments=None, approve=True):
        def approver(_tool, plan):
            self.plans.append(plan)
            return ApprovalDecision(approved=approve)

        result = execute_tool_call(self.registry, self.context, ToolCall("c", name, arguments or {}), approver)
        return result.status, json.loads(result.content)

    def test_plan_run_and_report(self) -> None:
        status, plan = self.call("plan_deck_search")
        self.assertEqual((status, plan["searchable_series"], self.plans), ("ok", 1, []))
        series = plan["series"][0]
        self.assertEqual((series["nights"], series["images_to_compare"]), (4, 8))

        status, report = self.call("run_deck_search", {"series": [series["id"]]})

        self.assertEqual(status, "ok")
        self.assertEqual(report["counts"]["Worth following up"], 1)
        self.assertEqual(report["candidates"][0]["grade"], "Worth following up")
        self.assertIn("wis-tns.org", report["candidates"][0]["transient_name_server"])
        details = " ".join(self.plans[0].details)
        self.assertIn("never uploaded", details)
        self.assertIn("SkyBoT", details)
        self.assertIn("cleared when you leave", details)
        self.assertEqual(self.call("get_deck_search_report")[1]["counts"], report["counts"])

    def test_nothing_runs_without_approval_or_a_plan(self) -> None:
        status, error = self.call("run_deck_search", {"series": ["m101-l-made-up"]})
        self.assertEqual(status, "error")
        self.assertIn("plan_deck_search", error["message"])
        ident = self.call("plan_deck_search")[1]["series"][0]["id"]
        self.assertEqual(self.call("run_deck_search", {"series": [ident]}, approve=False)[0], "declined")
        self.assertEqual(self.bridge.started, [])

    def test_a_changed_deck_needs_a_new_plan(self) -> None:
        ident = self.call("plan_deck_search")[1]["series"][0]["id"]
        library = self.bridge.library
        self.bridge.library, _changed = set_observation_deck_exclusions(library, [library.images[0].path], excluded=True)
        status, error = self.call("run_deck_search", {"series": [ident]})
        self.assertEqual(status, "error")
        self.assertIn("deck changed", error["message"])

    def test_stop_in_the_chat_stops_the_search(self) -> None:
        self.bridge.never_finish = True
        ident = self.call("plan_deck_search")[1]["series"][0]["id"]
        timer = threading.Timer(0.2, self.context.cancel_event.set)
        timer.start()
        self.assertEqual(self.call("run_deck_search", {"series": [ident]})[0], "cancelled")
        self.assertEqual(self.bridge.cancelled, 1)

    def test_old_library_positions_are_read_once_and_kept(self) -> None:
        old = self.bridge.library
        self.bridge.library = replace(old, images=tuple(
            replace(image, sky_indexed=False, ra_deg=None, dec_deg=None, pixel_scale_arcsec=None, observed_at=None) for image in old.images
        ))
        self.assertEqual(self.call("plan_deck_search")[1]["searchable_series"], 1)
        self.call("plan_deck_search")
        self.assertEqual(self.bridge.stored, 8)

    def test_query_answers_what_was_observed(self) -> None:
        self.nights([0, 0], folder="M51", band="Ha", ra=RA - 8)
        self.bridge.library = scan_observation_deck(self.root)
        by_target = self.call("query_observation_deck")[1]
        self.assertEqual([(row["target"], row["frames"], row["hours_by_filter"]) for row in by_target["rows"]],
                         [("M101", 8, {"L": 0.67}), ("M51", 4, {"Ha": 0.33})])
        self.assertEqual(self.call("query_observation_deck", {"filters": ["Ha"], "group_by": "month"})[1]["rows"][0]["targets"], ["M51"])
        status, error = self.call("query_observation_deck", {"targets": ["NGC 7000"]})
        self.assertEqual(status, "error")
        self.assertIn("M101", error["message"])
        self.assertEqual(self.call("query_observation_deck", {"date_from": "spring"})[0], "error")


def pump(until, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not until():
        QApplication.processEvents()
        if time.monotonic() > deadline:
            raise AssertionError("Timed out")
        time.sleep(0.01)
    QApplication.processEvents()


class DeckScienceWindowTest(DeckScienceCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = QApplication.instance() or QApplication([])
        # No stored API key, and no provider: a test must never reach a real AI service.
        store = MagicMock()
        store.get.return_value = None
        set_credential_store(store)
        self.addCleanup(set_credential_store, None)
        key = patch.dict(os.environ)
        key.start()
        self.addCleanup(key.stop)
        os.environ.pop(API_KEY_ENV_VAR, None)
        self.provider = patch("photometry_app.ui.assistant_panel.AssistantTurnWorker", side_effect=AssertionError("A test tried to contact an AI provider")).start()
        self.addCleanup(patch.stopall)
        search = patch("photometry_app.ui.deck_science_view.run_deck_search", offline_search)
        search.start()
        self.addCleanup(search.stop)

    def view(self, library):
        view = DeckScienceView()
        # As when the app closes. Otherwise a cutout may still be reading an image that the test is deleting.
        self.addCleanup(view.shutdown)
        view.show()
        view.set_library(library)
        pump(lambda: view._plan is not None and view._plan_worker is None)
        return view

    def test_search_from_the_briefing_and_reload_in_a_new_session(self) -> None:
        self.nights([0, 0, 400, 300])
        self.nights([0], folder="M51", ra=RA - 8)
        library = scan_observation_deck(self.root)
        view = self.view(library)
        self.assertEqual(view._field_table.rowCount(), 2)
        self.assertIn("one night only", view._field_table.item(1, 5).text())
        self.assertTrue(view._search_button.isEnabled())
        opened = []
        view.open_candidate_requested.connect(lambda result, ident: opened.append((result, ident)))

        self.assertTrue(view.start_search(view.checked_series(), "supernova", self.settings))
        self.assertFalse(view.start_search(view.checked_series(), "supernova", self.settings))
        pump(lambda: not view.is_running())

        self.assertEqual(view.selected_candidate().grade, FOLLOW_UP)
        view._open_button.click()
        self.assertEqual(opened[0][1], view.selected_candidate().engine_id)
        report = view.report
        view.close()

        again = self.view(library)
        self.assertEqual(again.report, report)
        self.assertIn("Possible supernova", again._review_title.text())
        pump(lambda: all(view._image is not None for view in again._cutouts))
        self.assertEqual(sum(point[3] for point in again._curve._points), 4)
        again._dismiss_button.click()
        self.assertNotIn(FOLLOW_UP, [getattr(again._list.item(row).data(256), "grade", "") for row in range(again._list.count())])
        again._show_unlikely.setChecked(True)
        self.assertIn("Dismissed", " ".join(again._list.item(row).text() for row in range(again._list.count())))
        again._list.setCurrentRow(0)
        self.assertFalse(again._open_button.isEnabled())
        self.assertIn("earlier session", again._open_button.toolTip())

    def test_nothing_checked_means_no_search(self) -> None:
        self.nights([0])
        view = self.view(scan_observation_deck(self.root))
        self.assertFalse(view._search_button.isEnabled())
        self.assertIn("No field can be compared", view._plan_label.text())

    def test_stopping_the_chat_never_waits_for_the_window(self) -> None:
        from types import SimpleNamespace

        from photometry_app.ui.assistant_bridge import MainWindowAssistantBridge, UiInvoker

        stopped = []
        bridge = MainWindowAssistantBridge.__new__(MainWindowAssistantBridge)
        bridge._invoker = UiInvoker()
        science = SimpleNamespace(cancel_search=lambda: stopped.append(threading.current_thread()))
        bridge._window = SimpleNamespace(_astro_tools_panel_widget=SimpleNamespace(observation_map_tool=SimpleNamespace(science=science)))
        chat = threading.Thread(target=bridge.cancel_deck_search)
        chat.start()
        chat.join(5)  # The window's event loop is not running here.
        self.assertFalse(chat.is_alive())
        pump(lambda: bool(stopped), 5)
        self.assertEqual(stopped, [threading.main_thread()])

    def test_home_opens_the_deck_where_it_was_asked_to(self) -> None:
        window = MainWindow()
        window._settings = self.settings
        window.show()
        window._show_mode_launcher_screen()
        launcher = window._mode_launcher
        launcher.navigation.deck.click()
        panel = window._ensure_astro_tools_panel()
        self.assertEqual((window._current_app_mode(), window._launcher_is_visible()), (AppMode.ASTRO_TOOLS, False))
        self.assertTrue(panel._tabs["overview"].isChecked())
        window._show_mode_launcher_screen()
        launcher.deck_requested.emit("briefing")
        self.assertTrue(panel._tabs["briefing"].isChecked())
        window._show_mode_launcher_screen()
        with patch.object(panel, "browse_for_folder") as browse:
            launcher.deck_activity.open_deck.click()
            pump(lambda: browse.called)
        self.assertTrue(panel._tabs["overview"].isChecked())
        window.close()
        window.deleteLater()

    def test_ask_box_and_candidates_reach_the_rest_of_cast(self) -> None:
        self.nights([0, 0, 400, 300])
        window = MainWindow()
        window._settings = self.settings
        window._handle_app_mode_changed(AppMode.ASTRO_TOOLS)
        panel = window._ensure_astro_tools_panel()
        deck = panel.observation_map_tool
        pump(lambda: not deck.is_busy())
        deck._apply_library(scan_observation_deck(self.root))
        window.show()
        panel.show_page("briefing")
        pump(lambda: deck.science._plan is not None and deck.science._plan_worker is None)

        panel._ask_input.setText("Check my deck for supernovae")
        panel._ask()
        self.provider.assert_not_called()
        self.assertEqual(window._assistant_panel._input.toPlainText(), "Check my deck for supernovae")
        names = window._assistant_panel._registry_factory().names()
        self.assertIn("run_deck_search", names)

        self.assertTrue(deck.start_science_search(deck.science.checked_series(), "supernova"))
        pump(lambda: not deck.science.is_running())
        entry = deck.science.selected_candidate()
        deck.science._open_button.click()
        QApplication.processEvents()

        self.assertEqual(window._current_app_mode(), AppMode.TRANSIENT_FINDER)
        self.assertEqual(window._selected_transient_candidate().candidate_id, entry.engine_id)
        self.assertIsNotNone(deck.library)
        window.close()
        window.deleteLater()


if __name__ == "__main__":
    unittest.main()
