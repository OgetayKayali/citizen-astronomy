"""The Observation Deck's Briefing: what needs a look, the evidence for it, and searches of the archive."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
import math
from threading import Event

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.deck_cutouts import make_cutouts
from photometry_app.core.deck_objects import DeckObject
from photometry_app.core.deck_reports import DISMISS, WATCH, DeckMemory, load_latest_deck_report, save_deck_report
from photometry_app.core.deck_science import (
    CHECK,
    DEFAULT_MAX_SERIES,
    FOLLOW_UP,
    GRADE_LABELS,
    SUPERNOVA,
    UNLIKELY,
    DeckCandidate,
    DeckSearchOutcome,
    DeckSearchReport,
    SearchPlan,
    SearchSeries,
    build_search_plan,
    nearest_galaxy_lookup,
    run_deck_search,
    separation_arcsec,
    transient_name_server_url,
)
from photometry_app.core.observation_deck import ObservationDeckLibrary, index_deck_images, update_deck_images
from photometry_app.core.settings import AppSettings
from photometry_app.core.transient import TransientSearchResult
from photometry_app.ui.deck_style import SKY, deck_theme


_ROLE = int(Qt.ItemDataRole.UserRole)


class _Stopped(Exception):
    pass


class DeckPlanWorker(QThread):
    planned = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, library: ObservationDeckLibrary, *, load_report: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._library = library
        self._load_report = load_report
        self._stop = Event()

    def request_cancel(self) -> None:
        self._stop.set()

    def _check(self) -> None:
        if self._stop.is_set():
            raise _Stopped

    def run(self) -> None:
        try:
            updated = index_deck_images(self._library.images, check_cancelled=self._check)
            plan = build_search_plan(update_deck_images(self._library, updated).counted())
            report = load_latest_deck_report() if self._load_report else None
        except _Stopped:
            return
        except Exception as exc:
            self.failed.emit(str(exc).strip() or type(exc).__name__)
            return
        if not self._stop.is_set():
            self.planned.emit(updated, plan, report)


class DeckSearchWorker(QThread):
    progress_updated = Signal(str)
    search_completed = Signal(object)
    search_failed = Signal(str)

    def __init__(self, series: Sequence[SearchSeries], goal: str, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._series = tuple(series)
        self._goal = goal
        self._settings = settings
        self._stop = Event()

    def request_cancel(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            outcome = run_deck_search(
                self._series,
                self._settings,
                goal=self._goal,
                galaxy_lookup=nearest_galaxy_lookup(),
                progress=self.progress_updated.emit,
                cancelled=self._stop.is_set,
            )
        except Exception as exc:
            self.search_failed.emit(str(exc).strip() or type(exc).__name__)
            return
        self.search_completed.emit(outcome)


class CutoutWorker(QThread):
    cutouts_ready = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, candidate: DeckCandidate, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._candidate = candidate

    def request_cancel(self) -> None:
        pass  # Two image reads: short enough to finish on their own.

    def run(self) -> None:
        try:
            self.cutouts_ready.emit(self._candidate.candidate_id, make_cutouts(self._candidate))
        except FileNotFoundError:
            self.failed.emit(self._candidate.candidate_id, "The images were not found. The drive may be disconnected.")
        except Exception as exc:
            self.failed.emit(self._candidate.candidate_id, str(exc).strip() or type(exc).__name__)


class CutoutView(QWidget):
    """One square picture with a ring around the finding."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self._image: QImage | None = None
        self._message = ""
        self.setAccessibleName(title)
        self.setMinimumSize(130, 130)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMaximumSize(330, 330)

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return True

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        return width

    def show_image(self, pixels: np.ndarray | None, message: str = "") -> None:
        self._message = message
        self._image = None
        if pixels is not None:
            height, width = pixels.shape
            self._image = QImage(pixels.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        side = min(self.width(), self.height())
        box = QRectF((self.width() - side) / 2, 0, side, side)
        painter.fillRect(box, QColor(SKY))
        if self._image is None:
            painter.setPen(QColor("#b4b9c0"))
            painter.drawText(box.adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._message)
            return
        painter.drawImage(box, self._image)
        painter.setPen(QPen(deck_theme().sky_accent, 1.6))
        painter.drawEllipse(box.center(), side * 0.1, side * 0.1)


class BrightnessChart(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._points: list[tuple[datetime, float, float, bool]] = []
        self.setMinimumHeight(150)
        self.setMouseTracking(True)

    def set_curve(self, curve: Sequence[Sequence]) -> None:
        self._points = [(datetime.fromisoformat(time), float(flux), float(error), bool(bright)) for time, flux, error, bright in curve]
        bright = sum(point[3] for point in self._points)
        self.setAccessibleName(f"Brightness in {len(self._points)} images, {bright} of them brighter than before")
        self.update()

    def _layout(self) -> list[tuple[QPointF, float, bool, str]]:
        if not self._points:
            return []
        plot = QRectF(18, 14, self.width() - 36, self.height() - 46)
        start, end = self._points[0][0], self._points[-1][0]
        span = max(3600.0, (end - start).total_seconds())
        low = min(flux - error for _t, flux, error, _b in self._points)
        high = max(flux + error for _t, flux, error, _b in self._points)
        height = max(1e-12, high - low)
        return [
            (
                QPointF(plot.left() + (time - start).total_seconds() / span * plot.width(), plot.bottom() - (flux - low) / height * plot.height()),
                error / height * plot.height(),
                bright,
                f"{time:%Y-%m-%d %H:%M} UTC",
            )
            for time, flux, error, bright in self._points
        ]

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        near = min(((math.hypot(p.x() - event.position().x(), p.y() - event.position().y()), text) for p, _e, _b, text in self._layout()), default=None)
        self.setToolTip(near[1] if near is not None and near[0] < 14 else "")

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        points = self._layout()
        colors = deck_theme()
        painter.setPen(colors.muted)
        if not points:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "This report has no brightness curve. Search the object again to see it.")
            return
        floor = self.height() - 28
        painter.setPen(QPen(colors.line, 1.0))
        painter.drawLine(QPointF(18, floor), QPointF(self.width() - 18, floor))
        for point, error, bright, _text in points:
            color = colors.accent_text if bright else colors.muted
            painter.setPen(QPen(color, 1.4))
            painter.drawLine(QPointF(point.x(), point.y() - error), QPointF(point.x(), point.y() + error))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(point, 4.5, 4.5)
        painter.setPen(colors.muted)
        painter.drawText(QRectF(18, floor + 4, 200, 22), Qt.AlignmentFlag.AlignLeft, f"{self._points[0][0]:%d %b %Y}")
        painter.drawText(QRectF(self.width() - 218, floor + 4, 200, 22), Qt.AlignmentFlag.AlignRight, f"{self._points[-1][0]:%d %b %Y}")


class DeckScienceView(QWidget):
    sky_index_ready = Signal(object)
    search_requested = Signal(object, str)
    open_candidate_requested = Signal(object, str)
    show_object_requested = Signal(str)
    attention_changed = Signal(int, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("deckPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._library: ObservationDeckLibrary | None = None
        self._plan_stale = False
        self._report_loaded = False
        self._plan: SearchPlan | None = None
        self._plan_worker: DeckPlanWorker | None = None
        self._search_worker: DeckSearchWorker | None = None
        self._cutout_worker: CutoutWorker | None = None
        self._results: dict[str, TransientSearchResult] = {}
        self._objects: tuple[DeckObject, ...] = ()
        self._new_images: dict[str, int] = {}
        self._memory: DeckMemory | None = None
        self.report: DeckSearchReport | None = None
        self.last_error = ""
        self.progress_message = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_rail())
        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_quiet_page())
        self._pages.addWidget(self._build_review_page())
        self._pages.addWidget(self._build_fields_page())
        layout.addWidget(self._pages, 1)
        self._fill_list()

    def _build_rail(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("deckRail")
        rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        rail.setFixedWidth(330)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(8)
        self._count_label = _named("", "deckTitle")
        layout.addWidget(self._count_label)
        self._list = QListWidget()
        self._list.setAccessibleName("Things to look at")
        self._list.setWordWrap(True)
        self._list.setSpacing(2)
        self._list.setObjectName("deckBriefing")
        self._list.currentItemChanged.connect(lambda _now, _before: self._show_choice())
        self._list.itemActivated.connect(lambda _item: self._open_new_images())
        layout.addWidget(self._list, 1)
        self._show_unlikely = QCheckBox("Show ruled out and dismissed")
        self._show_unlikely.toggled.connect(lambda _on: self._fill_list())
        layout.addWidget(self._show_unlikely)
        self._result_label = _muted("No search yet.")
        layout.addWidget(self._result_label)

        card = QFrame()
        card.setObjectName("deckCard")
        box = QVBoxLayout(card)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(8)
        box.addWidget(_title("Supernova Search"))
        self._plan_label = _muted("Add a folder to see which objects can be searched.")
        box.addWidget(self._plan_label)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.hide()
        box.addWidget(self._progress_bar)
        self._status_label = _muted("")
        self._status_label.hide()
        box.addWidget(self._status_label)
        self._search_button = QPushButton("Find Supernova Candidates")
        self._search_button.setObjectName("primary")
        self._search_button.setToolTip("Compare the checked fields across nights with Transient Finder. Images are only read, never uploaded.")
        self._search_button.clicked.connect(self._request_search)
        box.addWidget(self._search_button)
        self._stop_button = QPushButton("Stop")
        self._stop_button.clicked.connect(self.cancel_search)
        self._stop_button.hide()
        box.addWidget(self._stop_button)
        self._choose_button = QPushButton("Choose Fields…")
        self._choose_button.clicked.connect(self._show_fields)
        box.addWidget(self._choose_button)
        layout.addWidget(card)
        return rail

    def _build_quiet_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        self._quiet_title = _named("", "deckTitle")
        self._quiet_text = _muted("")
        for label in (self._quiet_title, self._quiet_text):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        self._quiet_button = QPushButton("Show on the Map")
        self._quiet_button.clicked.connect(self._open_new_images)
        layout.addSpacing(8)
        layout.addWidget(self._quiet_button, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addStretch(2)
        return page

    def _build_review_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(16)
        head = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(2)
        self._review_title = _named("", "deckTitle")
        self._review_place = _muted("")
        self._review_place.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        text.addWidget(self._review_title)
        text.addWidget(self._review_place)
        head.addLayout(text, 1)
        self._grade_label = _named("", "amber")
        self._grade_label.setWordWrap(False)
        head.addWidget(self._grade_label, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addSpacing(10)
        self._open_button = QPushButton("Blink Images")
        self._open_button.clicked.connect(self._open_candidate)
        head.addWidget(self._open_button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        pictures = QHBoxLayout()
        pictures.setSpacing(14)
        self._cutouts: list[CutoutView] = []
        self._cutout_captions: list[QLabel] = []
        for name in ("Before", "Now", "What Changed"):
            column = QVBoxLayout()
            column.setSpacing(5)
            view, caption = CutoutView(name), _muted("")
            column.addWidget(view)
            column.addWidget(_title(name))
            column.addWidget(caption)
            column.addStretch(1)
            pictures.addLayout(column, 1)
            self._cutouts.append(view)
            self._cutout_captions.append(caption)
        layout.addLayout(pictures)

        card = QFrame()
        card.setObjectName("deckCard")
        box = QVBoxLayout(card)
        box.setContentsMargins(16, 12, 16, 8)
        self._curve_title = _title("")
        box.addWidget(self._curve_title)
        self._curve = BrightnessChart()
        box.addWidget(self._curve, 1)
        layout.addWidget(card, 1)

        below = QHBoxLayout()
        below.setSpacing(28)
        checks = QVBoxLayout()
        checks.addWidget(_title("What CAst Checked"))
        self._detail_label = QLabel("")
        self._detail_label.setWordWrap(True)
        self._detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        checks.addWidget(self._detail_label)
        checks.addStretch(1)
        below.addLayout(checks, 3)
        decide = QVBoxLayout()
        decide.addWidget(_title("Your Decision"))
        buttons = QHBoxLayout()
        self._watch_button = QPushButton("Keep Watching")
        self._dismiss_button = QPushButton("Dismiss")
        for button, decision in ((self._watch_button, WATCH), (self._dismiss_button, DISMISS)):
            button.setCheckable(True)
            button.clicked.connect(lambda _on=False, decision=decision: self._decide(decision))
            buttons.addWidget(button)
        buttons.addStretch(1)
        decide.addLayout(buttons)
        self._decision_label = _muted("")
        decide.addWidget(self._decision_label)
        self._name_server_button = QPushButton("Check Transient Name Server")
        self._name_server_button.setToolTip("Open the public list of reported transients at this position in your browser.")
        self._name_server_button.clicked.connect(self._open_name_server)
        decide.addWidget(self._name_server_button, 0, Qt.AlignmentFlag.AlignLeft)
        decide.addStretch(1)
        below.addLayout(decide, 2)
        layout.addLayout(below)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(page)
        return area

    def _build_fields_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(10)
        layout.addWidget(_named("Choose what to search", "deckTitle"))
        layout.addWidget(_muted("Each row is one patch of sky through one camera and filter. A search compares its nights with each other."))
        self._field_table = _table(("Target", "Filter", "Nights", "Dates (UTC)", "Images", "Notes"), stretch=5)
        self._field_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self._field_table.setColumnWidth(0, 170)
        self._field_table.itemChanged.connect(lambda _item: self._sync_controls())
        layout.addWidget(self._field_table, 1)
        return page

    # Library and planning

    def set_library(self, library: ObservationDeckLibrary | None) -> None:
        self._library = library
        self._plan_stale = True
        if library is None or not library.images:
            self._plan = None
            self._field_table.setRowCount(0)
            self._plan_label.setText("Add a folder to see which objects can be searched.")
            self._sync_controls()
        elif self.isVisible():
            self._start_planning()

    def adopt_library(self, library: ObservationDeckLibrary) -> None:
        """The same images with their sky positions filled in. Nothing needs to be planned again."""
        self._library = library

    def showEvent(self, event: QShowEvent) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._plan_stale:
            self._start_planning()

    def _start_planning(self) -> None:
        if self._library is None or not self._library.images:
            return
        self._drop_worker("_plan_worker")
        self._plan_stale = False
        self._plan_label.setText("Finding fields imaged on more than one night…")
        worker = DeckPlanWorker(self._library, load_report=not self._report_loaded, parent=self)
        worker.planned.connect(self._handle_planned)
        worker.failed.connect(lambda message: self._plan_label.setText(f"Could not plan a search: {message}"))
        self._plan_worker = worker
        worker.start()

    def _handle_planned(self, updated: object, plan: SearchPlan, report: DeckSearchReport | None) -> None:
        self._plan_worker = None
        self._plan = plan
        self._report_loaded = True
        self._fill_fields()
        if report is not None and self.report is None and not self.is_running():
            self.report = report
            self._fill_list()
        if updated:
            self.sky_index_ready.emit(updated)

    def _fill_fields(self) -> None:
        plan = self._plan
        assert plan is not None
        table = self._field_table
        table.blockSignals(True)
        table.setRowCount(len(plan.series) + len(plan.skipped))
        for row, item in enumerate(plan.series):
            first = QTableWidgetItem(item.target)
            first.setData(_ROLE, item)
            first.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            first.setCheckState(Qt.CheckState.Checked if row < DEFAULT_MAX_SERIES else Qt.CheckState.Unchecked)
            values = (item.filter_label, str(item.night_count), f"{item.first_night} – {item.last_night}",
                      f"{len(item.frames)} of {item.available_frames}", " ".join((item.setup + ".", *item.notes)))
            table.setItem(row, 0, first)
            for column, value in enumerate(values, start=1):
                table.setItem(row, column, _cell(value))
        muted = deck_theme().muted
        for row, item in enumerate(plan.skipped, start=len(plan.series)):
            for column, value in enumerate((item.target, item.filter_name or "Unlabelled", "", "", str(item.images), item.reason)):
                cell = _cell(value)
                cell.setForeground(muted)
                table.setItem(row, column, cell)
        table.blockSignals(False)
        if plan.series:
            fields = len(plan.series)
            text = f"{fields} field{'s' if fields != 1 else ''} imaged on more than one night can be compared."
            if plan.skipped:
                text += f" {len(plan.skipped)} cannot."
        else:
            text = "No field can be compared yet. Choose Fields shows what is missing."
        self._plan_label.setText(text)
        self._sync_controls()

    def checked_series(self) -> tuple[SearchSeries, ...]:
        chosen = []
        for row in range(self._field_table.rowCount()):
            cell = self._field_table.item(row, 0)
            series = cell.data(_ROLE) if cell is not None else None
            if isinstance(series, SearchSeries) and cell.checkState() == Qt.CheckState.Checked:
                chosen.append(series)
        return tuple(chosen)

    def apply_theme(self) -> None:
        """Cells and list rows keep the color they were given, so color them again."""
        colors = deck_theme()
        for row in range(len(self._plan.series) if self._plan is not None else 0, self._field_table.rowCount()):
            for column in range(self._field_table.columnCount()):
                self._field_table.item(row, column).setForeground(colors.muted)
        for row in range(self._list.count()):
            entry = self._list.item(row).data(_ROLE)
            if isinstance(entry, DeckCandidate) and self._is_open(entry):
                self._list.item(row).setForeground(colors.alert)
        self.update()

    # Searching

    def is_running(self) -> bool:
        return self._search_worker is not None

    def _request_search(self) -> None:
        series = self.checked_series()
        if series:
            self.search_requested.emit(series, SUPERNOVA)

    def start_search(self, series: Sequence[SearchSeries], goal: str, settings: AppSettings) -> bool:
        if self.is_running() or not series:
            return False
        self.report = None
        self.last_error = ""
        self._results = {}
        self._report_loaded = True
        self._fill_list()
        worker = DeckSearchWorker(series, goal, settings, parent=self)
        worker.progress_updated.connect(self._handle_progress)
        worker.search_completed.connect(self._handle_completed)
        worker.search_failed.connect(self._handle_failed)
        self._search_worker = worker
        self._handle_progress(f"Searching {len(series)} field{'s' if len(series) != 1 else ''}…")
        self._sync_controls()
        worker.start()
        return True

    def cancel_search(self) -> None:
        if self._search_worker is not None:
            self._search_worker.request_cancel()
            self._stop_button.setEnabled(False)
            self._handle_progress("Stopping after the current step…")

    def _handle_progress(self, message: str) -> None:
        self.progress_message = message
        self._status_label.setText(message)

    def _handle_completed(self, outcome: DeckSearchOutcome) -> None:
        self._search_worker = None
        self.report = outcome.report
        self._results = outcome.results
        self._handle_progress("")
        if outcome.report.series:
            try:
                save_deck_report(outcome.report)
            except OSError as exc:
                self.report.notes.append(f"The report could not be saved: {exc}")
        self._fill_list()
        self._sync_controls()

    def _handle_failed(self, message: str) -> None:
        self._search_worker = None
        self.last_error = message
        self._handle_progress("")
        self._result_label.setText(f"The search failed: {message}")
        self._sync_controls()

    def stop_background_work(self) -> None:
        """Stop quietly when the mode closes. A finished report stays."""
        running = self.is_running()
        self._drop_worker("_plan_worker")
        self._drop_worker("_search_worker")
        self._drop_worker("_cutout_worker")
        if self._plan is None:
            self._plan_stale = True
        if running:
            self._result_label.setText("The search was stopped.")
        self._handle_progress("")
        self._sync_controls()

    def shutdown(self, wait_ms: int = 2000) -> None:
        for worker in (self._plan_worker, self._search_worker, self._cutout_worker):
            if worker is None:
                continue
            worker.blockSignals(True)
            worker.request_cancel()
            if not worker.wait(wait_ms):
                worker.terminate()
                worker.wait(500)

    def _drop_worker(self, name: str) -> None:
        worker = getattr(self, name)
        if worker is None:
            return
        worker.blockSignals(True)
        worker.request_cancel()
        setattr(self, name, None)

    # What needs a look

    @property
    def memory(self) -> DeckMemory:
        if self._memory is None:
            self._memory = DeckMemory()
        return self._memory

    def set_objects(self, objects: Sequence[DeckObject]) -> None:
        self._objects = tuple(objects)
        self._new_images = self.memory.new_images({item.key: len(item.images) for item in objects}) if objects else {}
        self._load_saved_report()
        self._fill_list()

    def _load_saved_report(self) -> None:
        if not self._report_loaded and self._objects and not self.is_running():
            self._report_loaded = True
            self.report = load_latest_deck_report()

    def mark_seen(self, key: str) -> None:
        """The user opened this object, so its images are no longer news."""
        if self._new_images.pop(key, None) is not None:
            item = next((entry for entry in self._objects if entry.key == key), None)
            if item is not None:
                self.memory.mark_seen(key, len(item.images))
            self._fill_list()

    def object_for(self, candidate: DeckCandidate) -> DeckObject | None:
        """The object whose frame covers this finding."""
        near = [
            (separation_arcsec(item.ra_deg, item.dec_deg, candidate.ra_deg, candidate.dec_deg), item)
            for item in self._objects
            if item.ra_deg is not None and item.dec_deg is not None and item.frames
        ]
        found = min(near, key=lambda entry: entry[0], default=None)
        if found is None:
            return None
        reach = 1800.0 * math.hypot(found[1].frames[0].width_deg, found[1].frames[0].height_deg)
        return found[1] if found[0] <= reach else None

    def _candidate_name(self, candidate: DeckCandidate) -> str:
        item = self.object_for(candidate)
        return item.name if item is not None else candidate.target

    def _is_open(self, candidate: DeckCandidate) -> bool:
        return candidate.grade != UNLIKELY and self.memory.decision(candidate) != DISMISS

    @staticmethod
    def _headline(candidate: DeckCandidate) -> str:
        return {FOLLOW_UP: "Possible supernova", CHECK: "Something changed"}.get(candidate.grade, "Ruled out")

    def show_finding_for(self, key: str) -> None:
        for row in range(self._list.count()):
            entry = self._list.item(row).data(_ROLE)
            item = self.object_for(entry) if isinstance(entry, DeckCandidate) else None
            if item is not None and item.key == key:
                self._list.setCurrentRow(row)
                return

    def _fill_list(self) -> None:
        before = self._list.currentItem().data(_ROLE) if self._list.currentItem() is not None else None
        report = self.report
        candidates = list(report.candidates) if report is not None else []
        open_ones = [entry for entry in candidates if self._is_open(entry)]
        shown = candidates if self._show_unlikely.isChecked() else open_ones
        self._list.blockSignals(True)
        self._list.clear()
        for entry in shown:
            decision = self.memory.decision(entry)
            state = "Dismissed" if decision == DISMISS else GRADE_LABELS[entry.grade] + (", watching" if decision == WATCH else "")
            nights = f"{entry.bright_nights} night{'s' if entry.bright_nights != 1 else ''}"
            row = QListWidgetItem(f"{self._headline(entry)} in {self._candidate_name(entry)}\n{state}. Bright on {nights}, {entry.filter_name}.")
            row.setData(_ROLE, entry)
            if self._is_open(entry):
                row.setForeground(deck_theme().alert)
            self._list.addItem(row)
        for item in self._objects:
            count = self._new_images.get(item.key, 0)
            if count:
                row = QListWidgetItem(f"{count:,} new image{'s' if count != 1 else ''} of {item.name}\nAdded since you last looked.")
                row.setData(_ROLE, item)
                self._list.addItem(row)
        same = next((row for row in range(self._list.count()) if self._list.item(row).data(_ROLE) == before), 0) if before is not None else 0
        if self._list.count():
            self._list.setCurrentRow(same)
        self._list.blockSignals(False)
        waiting = len(open_ones) + sum(1 for item in self._objects if self._new_images.get(item.key))
        self._count_label.setText(f"{waiting} thing{'s' if waiting != 1 else ''} to look at" if waiting else "All caught up")
        self._fill_result_label()
        findings: dict[str, str] = {}
        for entry in open_ones:
            item = self.object_for(entry)
            if item is not None:
                findings.setdefault(item.key, self._headline(entry))
        self.attention_changed.emit(waiting, findings)
        if self._pages.currentIndex() != 2:
            self._show_choice()
        self._sync_controls()

    def new_image_keys(self) -> tuple[str, ...]:
        return tuple(self._new_images)

    def _fill_result_label(self) -> None:
        report = self.report
        if report is None:
            self._result_label.setText("Searching…" if self.is_running() else "No search yet.")
            self._result_label.setToolTip("")
            return
        counts = Counter(entry.grade for entry in report.candidates)
        searched = sum(item.status == "searched" for item in report.series)
        when = datetime.fromisoformat(report.created_at).astimezone().strftime("%Y-%m-%d %H:%M")
        text = f"Last search {when}: {searched} of {len(report.series) + len(report.not_searched)} fields searched. "
        text += f"{counts[FOLLOW_UP]} worth following up, {counts[CHECK]} to check, {counts[UNLIKELY]} ruled out."
        self._result_label.setText("Stopped early. " + text if report.status == "stopped" else text)
        self._result_label.setToolTip("\n".join(
            [f"{item.target} {item.filter_name}: {item.status.replace('_', ' ')}. {' '.join(item.notes[:3])}" for item in report.series]
            + report.notes
        ))

    def _show_fields(self) -> None:
        if self._pages.currentIndex() == 2:
            self._show_choice()
        else:
            self._pages.setCurrentIndex(2)
        self._sync_controls()

    def _show_choice(self) -> None:
        row = self._list.currentItem()
        entry = row.data(_ROLE) if row is not None else None
        if isinstance(entry, DeckCandidate):
            self._fill_review(entry)
            self._pages.setCurrentIndex(1)
        else:
            self._quiet_button.setVisible(isinstance(entry, DeckObject))
            if isinstance(entry, DeckObject):
                self._quiet_title.setText(f"{entry.name} has new images")
                self._quiet_text.setText("Search them for changes, or see them on the map.")
            else:
                self._quiet_title.setText("Nothing needs a look")
                self._quiet_text.setText("New images and findings from your searches appear here.")
            self._pages.setCurrentIndex(0)
        self._sync_controls()

    def selected_candidate(self) -> DeckCandidate | None:
        row = self._list.currentItem()
        entry = row.data(_ROLE) if row is not None else None
        return entry if isinstance(entry, DeckCandidate) else None

    def _open_new_images(self) -> None:
        row = self._list.currentItem()
        entry = row.data(_ROLE) if row is not None else None
        if isinstance(entry, DeckObject):
            self.show_object_requested.emit(entry.key)

    def _fill_review(self, entry: DeckCandidate) -> None:
        self._review_title.setText(f"{self._headline(entry)} in {self._candidate_name(entry)}")
        first = f"First seen {datetime.fromisoformat(entry.first_bright):%d %B %Y}. " if entry.first_bright else ""
        self._review_place.setText(f"{first}RA {entry.ra_deg:.5f}°, Dec {entry.dec_deg:+.5f}°, filter {entry.filter_name}")
        self._grade_label.setText(GRADE_LABELS[entry.grade])
        checks = [*entry.reasons, *([f"Nearest cataloged galaxy: {entry.nearest_galaxy}."] if entry.nearest_galaxy else [])]
        self._detail_label.setText("\n".join(f"•  {line}" for line in checks) + "\n\nA candidate is not a discovery. Blink the images before trusting it.")
        self._curve_title.setText(f"Brightness in {len(entry.curve)} Images" if entry.curve else "Brightness")
        self._curve.set_curve(entry.curve)
        decision = self.memory.decision(entry)
        self._watch_button.setChecked(decision == WATCH)
        self._dismiss_button.setChecked(decision == DISMISS)
        self._decision_label.setText({
            WATCH: "Stays in this list. Search the object again when you have new images of it.",
            DISMISS: "Hidden from now on, also in later searches. Click Dismiss again to undo.",
        }.get(decision or "", "Your decision is remembered for this place on the sky."))
        for view, caption, source in zip(self._cutouts, self._cutout_captions, (entry.before, entry.now, None)):
            view.show_image(None, "Loading…" if entry.now else "Search the object again to see its pictures.")
            caption.setText("Now minus before" if source is None else f"{datetime.fromisoformat(source[2]):%d %B %Y, %H:%M} UTC" if len(source) > 2 else "")
            caption.setToolTip(source[0] if source else "")
        self._drop_worker("_cutout_worker")
        if entry.now and entry.before:
            worker = CutoutWorker(entry, self)
            worker.cutouts_ready.connect(self._handle_cutouts)
            worker.failed.connect(self._handle_cutout_failure)
            self._cutout_worker = worker
            worker.start()

    def _handle_cutouts(self, ident: str, cutouts: object) -> None:
        entry = self.selected_candidate()
        if entry is None or entry.candidate_id != ident:
            return
        before, now, change, width = cutouts  # type: ignore[misc]
        for view, pixels in zip(self._cutouts, (before, now, change)):
            view.show_image(pixels)
            view.setToolTip(f"{width / 60:.1f}′ across. North is up." if width >= 60 else f"{width:.0f}″ across. North is up.")

    def _handle_cutout_failure(self, ident: str, message: str) -> None:
        entry = self.selected_candidate()
        if entry is not None and entry.candidate_id == ident:
            for view in self._cutouts:
                view.show_image(None, message)

    def _decide(self, decision: str) -> None:
        entry = self.selected_candidate()
        if entry is not None:
            self.memory.decide(entry, None if self.memory.decision(entry) == decision else decision)
            self._fill_list()

    def _open_candidate(self) -> None:
        entry = self.selected_candidate()
        result = self._results.get(entry.series_id) if entry is not None else None
        if entry is not None and result is not None:
            self.open_candidate_requested.emit(result, entry.engine_id)

    def _open_name_server(self) -> None:
        entry = self.selected_candidate()
        if entry is not None:
            QDesktopServices.openUrl(QUrl(transient_name_server_url(entry.ra_deg, entry.dec_deg)))

    def _sync_controls(self) -> None:
        running = self.is_running()
        self._search_button.setVisible(not running)
        self._search_button.setEnabled(bool(self.checked_series()))
        self._choose_button.setText("Back to Findings" if self._pages.currentIndex() == 2 else "Choose Fields…")
        self._choose_button.setEnabled(self._field_table.rowCount() > 0)
        self._stop_button.setVisible(running)
        if not running:
            self._stop_button.setEnabled(True)
        self._progress_bar.setVisible(running)
        self._status_label.setVisible(running)
        entry = self.selected_candidate()
        can_open = entry is not None and entry.series_id in self._results
        self._open_button.setEnabled(can_open)
        self._open_button.setToolTip(
            "Open Transient Finder to blink the images and see the light curve." if can_open or entry is None
            else "This report is from an earlier session. Search the field again to blink its images."
        )


def _named(text: str, name: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    return label


def _title(text: str) -> QLabel:
    return _named(text, "heading")


def _muted(text: str) -> QLabel:
    return _named(text, "muted")


def _cell(text: str) -> QTableWidgetItem:
    cell = QTableWidgetItem(text)
    cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    cell.setToolTip(text)
    return cell


def _table(headers: tuple[str, ...], *, stretch: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(26)
    for column in range(len(headers)):
        mode = QHeaderView.ResizeMode.Stretch if column == stretch else QHeaderView.ResizeMode.ResizeToContents
        table.horizontalHeader().setSectionResizeMode(column, mode)
    return table
