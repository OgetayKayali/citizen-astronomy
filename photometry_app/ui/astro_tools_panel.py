"""Observation Deck: the panel with its pages, and the workspace that keeps the library of scanned folders."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QImage
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.deck_moves import MovedImages, apply_moved_images
from photometry_app.core.deck_objects import merged_exposures
from photometry_app.core.deck_summary import DeckSummary, deck_picture_path, load_deck_summary, save_deck_summary
from photometry_app.core.observation_deck import (
    ObservationDeckLibrary,
    carry_observation_deck_exclusions,
    count_deck_images,
    load_observation_deck_library,
    merge_observation_deck_libraries,
    path_key,
    remove_observation_deck_root,
    save_observation_deck_library,
    scan_observation_deck,
    set_observation_deck_exclusions,
    update_deck_images,
)
from photometry_app.ui.deck_overview import DeckOverview
from photometry_app.ui.deck_science_view import DeckScienceView
from photometry_app.ui.deck_style import deck_stylesheet


class ObservationDeckScanWorker(QThread):
    progress_updated = Signal(int, int, str)
    scan_completed = Signal(object)
    scan_failed = Signal(str)

    def __init__(
        self,
        root_paths: Path | tuple[Path, ...],
        *,
        observation_timezone: str = "UTC",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if isinstance(root_paths, Path):
            self._root_paths: tuple[Path, ...] = (root_paths,)
        else:
            self._root_paths = tuple(root_paths)
        self._observation_timezone = observation_timezone

    def run(self) -> None:
        try:
            def progress(index: int, total: int, path: Path) -> None:
                self.progress_updated.emit(index, total, str(path.name))

            result = scan_observation_deck(
                self._root_paths,
                observation_timezone=self._observation_timezone,
                progress_callback=progress,
            )
        except Exception as exc:
            self.scan_failed.emit(str(exc).strip() or exc.__class__.__name__)
            return
        self.scan_completed.emit(result)


class ObservationDeckCacheWorker(QThread):
    load_completed = Signal(object)
    load_failed = Signal(str)

    def run(self) -> None:
        try:
            self.load_completed.emit(load_observation_deck_library())
        except Exception as exc:
            self.load_failed.emit(str(exc).strip() or exc.__class__.__name__)


class ObservationDeckWorkspace(QWidget):
    """Loads, scans and saves the library, and owns the two pages that show it. The panel places them."""

    library_changed = Signal()
    page_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._library: ObservationDeckLibrary | None = None
        self._worker: ObservationDeckScanWorker | None = None
        self._load_worker: ObservationDeckCacheWorker | None = None
        self._cache_load_pending = False
        self._progress_dialog: QProgressDialog | None = None
        self._scan_merge = False
        self._waiting = 0

        self.overview = DeckOverview(self)
        self.overview.sky_index_ready.connect(self.store_sky_index)
        self.overview.images_moved.connect(self.store_moved_images)
        self.overview.add_folder_requested.connect(self.browse_for_folder)
        self.overview.objects_changed.connect(self._handle_objects_changed)
        self.overview.object_opened.connect(self._mark_object_seen)
        self.overview.picture_ready.connect(self._save_summary_picture)
        self.overview.review_requested.connect(self._review_object)
        self.science = DeckScienceView(self)
        self.science.sky_index_ready.connect(self.store_sky_index)
        self.science.search_requested.connect(self.start_science_search)
        self.science.attention_changed.connect(self._handle_attention_changed)
        self.science.show_object_requested.connect(self._show_object)

    def load_cached_library(self) -> None:
        if self._library is not None:
            return
        if self._load_worker is not None and self._load_worker.isRunning():
            return
        self.overview.set_loading("Opening your archive…")
        self._cache_load_pending = True
        QTimer.singleShot(0, self._start_cache_load)

    @property
    def library(self) -> ObservationDeckLibrary | None:
        return self._library

    def is_busy(self) -> bool:
        """True while the saved library is loading or a folder scan is running."""
        return self._cache_load_pending or any(
            worker is not None and worker.isRunning() for worker in (self._worker, self._load_worker)
        )

    def set_images_excluded(self, paths, *, excluded: bool) -> int:
        """Leave images out of the statistics, or count them again. The files themselves are not touched."""
        if self._library is None:
            return 0
        library, changed = set_observation_deck_exclusions(self._library, paths, excluded=excluded)
        if not changed:
            return 0
        self._library = library
        self._set_page_library(library)
        self._persist_library()
        self.library_changed.emit()
        return changed

    def _handle_objects_changed(self, objects) -> None:
        self.science.set_objects(objects)
        self.overview.set_new_images(self.science.new_image_keys())
        self._save_summary()

    def _handle_attention_changed(self, count: int, findings) -> None:
        self._waiting = count
        self.overview.set_findings(findings)
        self._save_summary()

    def _mark_object_seen(self, key: str) -> None:
        if key in self.science.new_image_keys():
            self.science.mark_seen(key)
            self.overview.set_new_images(self.science.new_image_keys())

    def _save_summary(self) -> None:
        """Keep the few numbers Home shows. An archive that is still loading must not overwrite them."""
        objects = self.overview.objects
        if not objects:
            return
        stored = load_deck_summary()
        picture = stored.picture_key if stored is not None and stored.picture_key == objects[0].key else ""
        seconds = sum(group.total_seconds for group in merged_exposures(objects))
        save_deck_summary(DeckSummary(round(seconds, 1), len(objects), self._waiting, picture))

    def _save_summary_picture(self, key: str, picture: QImage) -> None:
        stored = load_deck_summary()
        if stored is None or not self.overview.objects or key != self.overview.objects[0].key:
            return
        if picture.save(str(deck_picture_path()), "PNG"):
            save_deck_summary(replace(stored, picture_key=key))

    def _review_object(self, key: str) -> None:
        self.science.show_finding_for(key)
        self.page_requested.emit("briefing")

    def _show_object(self, key: str) -> None:
        self.page_requested.emit("overview")
        self.overview.select(key)

    def _set_page_library(self, library: ObservationDeckLibrary | None) -> None:
        if library is not None and not library.images:
            save_deck_summary(DeckSummary())  # The last folder was removed.
        self.overview.set_library(library, timezone=self._observation_timezone())
        self.science.set_library(library)

    def store_moved_images(self, found: MovedImages) -> None:
        """Remember where moved images are now, so pictures, folders and searches work again."""
        if self._library is not None and not self.is_busy():
            self._apply_library(apply_moved_images(self._library, found))

    def store_sky_index(self, images) -> None:
        """Keep sky positions read for a library saved by an older CAst, so they are only read once."""
        if self._library is None:
            return
        self._library = update_deck_images(self._library, images)
        self.overview.adopt_library(self._library)
        self.science.adopt_library(self._library)
        self._persist_library()

    def start_science_search(self, series, goal: str) -> bool:
        """Run a planned search and show it in the Briefing. False when the deck cannot start one now."""
        settings = self._app_settings()
        if settings is None or self.is_busy() or not self.science.start_search(series, goal, settings):
            return False
        self.page_requested.emit("briefing")
        return True

    def _start_cache_load(self) -> None:
        self._cache_load_pending = False
        if self._library is not None:
            return
        if self._load_worker is not None and self._load_worker.isRunning():
            return
        worker = ObservationDeckCacheWorker(self)
        worker.load_completed.connect(self._handle_cache_loaded)
        worker.load_failed.connect(self._handle_cache_failed)
        self._load_worker = worker
        worker.start()

    def _handle_cache_loaded(self, stored: object) -> None:
        self._load_worker = None
        if isinstance(stored, ObservationDeckLibrary) and stored.root_paths:
            self._apply_library(stored, persist=False)
        else:
            self._set_page_library(None)

    def _handle_cache_failed(self, message: str) -> None:
        self._load_worker = None
        self._set_page_library(None)
        self.overview.show_problem("Your saved archive could not be opened", message)

    def apply_theme(self) -> None:
        self.overview.apply_theme()
        self.science.apply_theme()

    def stop_background_work(self) -> None:
        self._close_progress()
        self.overview.stop_background_work()
        self.science.stop_background_work()
        for attr in ("_worker", "_load_worker"):
            worker = getattr(self, attr, None)
            if worker is None:
                continue
            try:
                worker.blockSignals(True)
            except RuntimeError:
                pass
            setattr(self, attr, None)

    def browse_for_folder(self) -> None:
        start = str(Path.home())
        if self._library is not None and self._library.root_paths:
            start = str(self._library.root_paths[-1])
        selected = QFileDialog.getExistingDirectory(self, "Add master imaging folder", start)
        if not selected:
            return
        self.add_master_folder(Path(selected).expanduser())

    def add_master_folder(self, root_path: Path) -> None:
        self._start_scan((root_path,), merge=True, title="Add master folder")

    def scan_folder(self, root_path: Path) -> None:
        self.add_master_folder(root_path)

    def rescan(self) -> None:
        if self._library is None or not self._library.root_paths:
            QMessageBox.information(self, "Observation Deck", "Add a master folder before rescanning.")
            return
        self._start_scan(self._library.root_paths, merge=False, title="Rescan library")

    def remove_master_folder(self, root: Path) -> None:
        """Take a folder out of the deck. Its files stay where they are."""
        if self._library is not None and path_key(root) in {path_key(path) for path in self._library.root_paths}:
            self._apply_library(remove_observation_deck_root(self._library, root))

    def _start_scan(self, root_paths: tuple[Path, ...], *, merge: bool, title: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Scan in progress", "An Observation Deck scan is already running.")
            return
        resolved: list[Path] = []
        for root_path in root_paths:
            path = root_path.expanduser().resolve()
            if not path.is_dir():
                QMessageBox.warning(self, "Folder not found", f"Could not find:\n{path}")
                return
            resolved.append(path)
        if not resolved:
            return
        self._scan_merge = merge
        progress = QProgressDialog("Scanning master folders...", "", 0, 0, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setRange(0, 0)
        progress.show()
        self._progress_dialog = progress
        self._worker = ObservationDeckScanWorker(
            tuple(resolved),
            observation_timezone=self._observation_timezone(),
            parent=self,
        )
        self._worker.progress_updated.connect(self._handle_progress)
        self._worker.scan_completed.connect(self._handle_scan_completed)
        self._worker.scan_failed.connect(self._handle_scan_failed)
        self._worker.start()

    def clear_loaded_work(self) -> None:
        self.stop_background_work()
        self._library = None
        self._set_page_library(None)
        self.library_changed.emit()

    def _app_settings(self):
        window = self.window()
        ensure = getattr(window, "_ensure_settings", None)
        if callable(ensure):
            try:
                return ensure()
            except Exception:
                return None
        return None

    def _observation_timezone(self) -> str:
        window = self.window()
        ensure = getattr(window, "_ensure_settings", None)
        if callable(ensure):
            try:
                settings = ensure()
            except Exception:
                settings = None
            timezone = getattr(settings, "observation_timezone", None)
            if timezone:
                return str(timezone)
        return "UTC"

    def _handle_progress(self, index: int, total: int, name: str) -> None:
        if self._progress_dialog is None:
            return
        if total > 0:
            self._progress_dialog.setRange(0, total)
            self._progress_dialog.setValue(index)
        self._progress_dialog.setLabelText(f"Scanning {index}/{max(total, 1)}: {name}")

    def _close_progress(self) -> None:
        if self._progress_dialog is None:
            return
        self._progress_dialog.close()
        self._progress_dialog.deleteLater()
        self._progress_dialog = None

    def _handle_scan_completed(self, result: object) -> None:
        self._worker = None
        self._close_progress()
        if not isinstance(result, ObservationDeckLibrary):
            QMessageBox.warning(self, "Observation Deck", "Scan returned an unexpected result.")
            return
        library = result
        if self._scan_merge:
            library = merge_observation_deck_libraries(self._library, result)
        else:
            library = carry_observation_deck_exclusions(self._library, result)
        self._apply_library(library)

    def _apply_library(self, library: ObservationDeckLibrary, *, persist: bool = True) -> None:
        self._library = library
        self._set_page_library(library)
        self.library_changed.emit()
        if persist:
            self._persist_library()

    def _persist_library(self) -> None:
        if self._library is None:
            return
        try:
            save_observation_deck_library(self._library)
        except OSError as exc:
            QMessageBox.warning(self, "Observation Deck", f"Could not save the library database:\n{exc}")

    def _handle_scan_failed(self, message: str) -> None:
        self._worker = None
        self._close_progress()
        QMessageBox.warning(self, "Observation Deck scan failed", message)


class AstroToolsPanel(QWidget):
    ask_requested = Signal(str)

    _PAGES = (("overview", "Overview"), ("briefing", "Briefing"))

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("observationDeckPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(deck_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        chrome = QWidget(self)
        chrome.setObjectName("observationDeckChrome")
        chrome.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        chrome_layout = QHBoxLayout(chrome)
        chrome_layout.setContentsMargins(20, 0, 14, 0)
        chrome_layout.setSpacing(8)
        title = QLabel("Observation Deck")
        title_font = QFont(title.font())
        title_font.setPointSize(title_font.pointSize() + 3)
        title_font.setBold(True)
        title.setFont(title_font)
        chrome_layout.addWidget(title)
        chrome_layout.addSpacing(14)
        self._tabs: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for name, label in self._PAGES:
            tab = QPushButton(label)
            tab.setObjectName("deckTab")
            tab.setCheckable(True)
            tab.clicked.connect(lambda _checked=False, name=name: self.show_page(name))
            group.addButton(tab)
            chrome_layout.addWidget(tab)
            self._tabs[name] = tab
        self._badge = QLabel()
        self._badge.setObjectName("deckBadge")
        self._badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._badge.hide()
        chrome_layout.insertWidget(chrome_layout.indexOf(self._tabs["briefing"]) + 1, self._badge)
        chrome_layout.addStretch(1)
        self._ask_input = QLineEdit(chrome)
        self._ask_input.setPlaceholderText("Ask about your archive")
        self._ask_input.setToolTip("Ask the AI Assistant, for example: Check my deck for possible supernovae")
        self._ask_input.setAccessibleName("Ask about your archive")
        self._ask_input.setClearButtonEnabled(True)
        self._ask_input.setMaximumWidth(420)
        self._ask_input.returnPressed.connect(self._ask)
        chrome_layout.addWidget(self._ask_input, 2)
        self._ask_button = QPushButton("Ask AI")
        self._ask_button.clicked.connect(self._ask)
        chrome_layout.addWidget(self._ask_button)
        self._add_button = QPushButton("Add Folder")
        self._add_button.clicked.connect(self.browse_for_folder)
        chrome_layout.addWidget(self._add_button)
        self._overflow_button = QToolButton(chrome)
        self._overflow_button.setText("•••")
        self._overflow_button.setAutoRaise(True)
        self._overflow_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._overflow_button.setToolTip("More Observation Deck actions")
        overflow = QMenu(self._overflow_button)
        self._rescan_action = overflow.addAction("Rescan Folders")
        self._rescan_action.setToolTip("Re-read every master folder and update the saved Observation Deck database.")
        self._rescan_action.triggered.connect(self.rescan)
        self._remove_menu = overflow.addMenu("Remove Folder")
        self._counted_action = overflow.addAction("What Is Counted…")
        self._counted_action.triggered.connect(self._show_counted)
        self._include_action = overflow.addAction("")
        self._include_action.triggered.connect(self._include_all_images)
        self._overflow_button.setMenu(overflow)
        chrome_layout.addWidget(self._overflow_button)
        layout.addWidget(chrome)

        self._workspace = ObservationDeckWorkspace(self)
        self._workspace.hide()
        self._workspace.library_changed.connect(self._sync_chrome_actions)
        self._workspace.page_requested.connect(self.show_page)
        self._workspace.science.attention_changed.connect(lambda count, _findings: self._show_attention(count))

        self._pages = QStackedWidget(self)
        self._page_widgets = {"overview": self._workspace.overview, "briefing": self._workspace.science}
        for name, _label in self._PAGES:
            self._pages.addWidget(self._page_widgets[name])
        layout.addWidget(self._pages, 1)
        self.show_page("overview")
        self._sync_chrome_actions()

    def apply_theme(self) -> None:
        """Follow the CAst theme. Called after the application's palette changes."""
        style = deck_stylesheet()
        if style == self.styleSheet():
            return
        self.setStyleSheet(style)
        self._workspace.apply_theme()

    def show_page(self, name: str) -> None:
        self._pages.setCurrentWidget(self._page_widgets[name])
        self._tabs[name].setChecked(True)

    def _show_attention(self, count: int) -> None:
        self._badge.setText(f"{count:,}")
        self._badge.setVisible(count > 0)
        self._tabs["briefing"].setAccessibleName(f"Briefing, {count} to look at" if count else "Briefing")

    def _ask(self) -> None:
        text = self._ask_input.text().strip()
        if text:
            self._ask_input.clear()
            self.ask_requested.emit(text)

    @property
    def observation_map_tool(self) -> ObservationDeckWorkspace:
        return self._workspace

    def browse_for_folder(self) -> None:
        self._workspace.browse_for_folder()

    def load_cached_library(self) -> None:
        self._workspace.load_cached_library()

    def stop_background_work(self) -> None:
        self._workspace.stop_background_work()

    def scan_folder(self, root_path: Path) -> None:
        self._workspace.scan_folder(root_path)

    def rescan(self) -> None:
        self._workspace.rescan()

    def _sync_chrome_actions(self) -> None:
        library = self._workspace.library
        roots = library.root_paths if library is not None else ()
        self._rescan_action.setEnabled(bool(roots))
        self._counted_action.setEnabled(bool(roots))
        self._remove_menu.clear()
        self._remove_menu.setEnabled(bool(roots))
        for root in roots:
            self._remove_menu.addAction(str(root)).triggered.connect(lambda _checked=False, root=root: self._remove_folder(root))
        excluded = len(library.excluded_keys) if library is not None else 0
        self._include_action.setText(f"Count {excluded:,} Excluded Image{'s' if excluded != 1 else ''} Again")
        self._include_action.setVisible(excluded > 0)

    def _remove_folder(self, root: Path) -> None:
        answer = QMessageBox.question(self, "Remove Folder", f"Remove this folder from Observation Deck?\n{root}\n\nYour files stay where they are.")
        if answer == QMessageBox.StandardButton.Yes:
            self._workspace.remove_master_folder(root)

    def _show_counted(self) -> None:
        library = self._workspace.library
        if library is None:
            return
        count = count_deck_images(library.counted())
        hours = sum(image.exposure_seconds or 0.0 for image in count.counted) / 3600.0
        reasons = (
            (count.copies, "copies of an exposure already counted"),
            (count.pictures, "JPEG, PNG or TIFF pictures"),
            (count.processed, "processed images and stacks"),
            (count.calibration, "calibration frames"),
            (count.incomplete, "without an exposure time or a date"),
            (library.excluded_images, "excluded by you"),
        )
        box = QMessageBox(self)
        box.setWindowTitle("What Is Counted")
        box.setIcon(QMessageBox.Icon.Information)
        counted = f"{len(count.counted):,} raw image{' counts' if len(count.counted) == 1 else 's count'}"
        box.setText(f"{counted} toward your totals, {hours:,.1f} hours in all. Each exposure counts once.")
        left_out = "\n".join(f"{len(images):,} {text}" for images, text in reasons if images)
        if left_out:
            box.setInformativeText(f"Not counted:\n{left_out}")
        box.exec()

    def _include_all_images(self) -> None:
        library = self._workspace.library
        if library is not None:
            self._workspace.set_images_excluded([image.path for image in library.excluded_images], excluded=False)

    def clear_loaded_work(self) -> None:
        self._workspace.clear_loaded_work()
