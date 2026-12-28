"""The Observation Deck's Overview: objects on the left, the sky map above, and what was taken below."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event

import numpy as np
from PySide6.QtCore import QAbstractListModel, QEvent, QModelIndex, QPointF, QRect, QRectF, QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.deck_objects import (
    DeckNight,
    DeckObject,
    ExposureGroup,
    build_deck_objects,
    merged_exposures,
    night_count,
    seconds_by_filter,
)
from photometry_app.core.deck_moves import MovedImages, find_moved_images
from photometry_app.core.deck_previews import load_first_preview, preview_sources
from photometry_app.core.observation_deck import ObservationDeckLibrary, index_deck_images, update_deck_images
from photometry_app.ui.deck_charts import BarRow, BarRows, MonthChart, PictureBox, paint_parts, pill
from photometry_app.ui.deck_sky_map import DeckSkyMap
from photometry_app.ui.deck_style import SKY, deck_theme, filter_color, format_hours
from photometry_app.ui.flow_layout import WrappingToolbarLayout


_OBJECT = int(Qt.ItemDataRole.UserRole)
_FOLDER = _OBJECT + 1
_ALL = "everything"
_MAX_AREAS = 12
_MANY_UNREAD = 200
_SAVE_EVERY = 2500  # Positions read so far are kept if CAst closes.
_CARD_EDGE = 8  # Rows use this much on each side for their highlight. Everything else is inset by it.
_COMPACT_WIDTH = 1250
_FULL_SHEET_HEIGHT = 330
_LEAST_PICTURE = 90
_BROADBAND = frozenset({"L", "R", "G", "B"})
_NARROWBAND = frozenset({"Ha", "OIII", "SII"})
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def day_text(day: date | None) -> str:
    return "Unknown date" if day is None or day == date.min else f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def count_text(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


# Background work


class DeckObjectsWorker(QThread):
    """Groups the images into objects. Sky positions still missing are read first, or after a first look when
    there are many of them."""

    progress_updated = Signal(int, int)
    first_look_ready = Signal(object)
    part_read = Signal(object)
    objects_ready = Signal(object, object)
    failed = Signal(str)

    def __init__(self, library: ObservationDeckLibrary, timezone: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._library, self._timezone, self._stop = library, timezone, Event()

    def request_cancel(self) -> None:
        self._stop.set()

    def run(self) -> None:
        class Stopped(Exception):
            pass

        def check() -> None:
            if self._stop.is_set():
                raise Stopped

        try:
            unread = [image for image in self._library.images if not image.sky_indexed and image.path.is_file()]
            library = self._library
            if len(unread) > _MANY_UNREAD:
                objects = build_deck_objects(library, timezone=self._timezone)
                check()
                if objects:
                    self.first_look_ready.emit(objects)
            updated: tuple = ()
            for start in range(0, len(unread), _SAVE_EVERY):
                updated = index_deck_images(
                    unread[start : start + _SAVE_EVERY], check_cancelled=check, progress_callback=lambda index, _total, _path, start=start: self.progress_updated.emit(start + index, len(unread))
                )
                library = update_deck_images(library, updated)
                if start + _SAVE_EVERY < len(unread):
                    self.part_read.emit(updated)
            objects = build_deck_objects(library, timezone=self._timezone)
        except Stopped:
            return
        except Exception as exc:
            self.failed.emit(str(exc).strip() or type(exc).__name__)
            return
        if not self._stop.is_set():
            self.objects_ready.emit(objects, updated)


class MovedImagesWorker(QThread):
    """Looks for images that are no longer where the deck last saw them."""

    done = Signal(object)

    def __init__(self, library: ObservationDeckLibrary, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._library, self._stop = library, Event()

    def request_cancel(self) -> None:
        self._stop.set()

    def run(self) -> None:
        class Stopped(Exception):
            pass

        def check() -> None:
            if self._stop.is_set():
                raise Stopped

        try:
            found = find_moved_images(self._library, check_cancelled=check)
        except (Stopped, OSError):
            return
        if not self._stop.is_set():
            self.done.emit(found)


class PreviewWorker(QThread):
    """Builds object pictures one at a time."""

    preview_ready = Signal(str, object, bool)
    preview_missing = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._requests: SimpleQueue = SimpleQueue()
        self._stop = Event()

    def request(self, key: str, paths: Sequence[Path], frame: Path | None) -> None:
        """Show the first of these images that can be read. Only the frame's own image fits on the map."""
        self._requests.put((key, paths, frame))

    def request_cancel(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                key, paths, frame = self._requests.get_nowait()
            except Empty:
                return
            try:
                path, pixels = load_first_preview(paths)
            except Exception as exc:
                if not self._stop.is_set():
                    self.preview_missing.emit(key, str(exc))
                continue
            if not self._stop.is_set():
                self.preview_ready.emit(key, pixels, path == frame)


def to_image(pixels: np.ndarray) -> QImage:
    height, width, _channels = pixels.shape
    return QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


# Object list


class DeckObjectModel(QAbstractListModel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.objects: list[DeckObject] = []
        self.thumbs: dict[str, QImage] = {}
        self.no_picture: dict[str, str] = {}  # Why an object has no picture.
        self.tags: dict[str, str] = {}

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self.objects)

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)):
        if not index.isValid():
            return None
        item = self.objects[index.row()]
        if role == _OBJECT:
            return item
        if role in (int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.AccessibleTextRole)):
            return f"{item.name}, {format_hours(item.total_seconds)}, {count_text(len(item.nights), 'night')}"
        if role == int(Qt.ItemDataRole.ToolTipRole):
            parts = [f"{item.name}, {item.common_name}" if item.common_name else item.name]
            parts += [f"{name}: {format_hours(seconds)}" for name, seconds in item.seconds_by_filter.items()]
            if not item.frames:
                parts.append("No sky position in the headers, so it is not on the map.")
            return "\n".join(parts)
        return None

    def set_objects(self, objects: Sequence[DeckObject]) -> None:
        self.beginResetModel()
        self.objects = list(objects)
        self.endResetModel()

    def set_thumb(self, key: str, thumb: QImage) -> None:
        self.thumbs[key] = thumb
        for row, item in enumerate(self.objects):
            if item.key == key:
                self.dataChanged.emit(self.index(row), self.index(row))

    def row_of(self, key: str | None) -> int:
        return next((row for row, item in enumerate(self.objects) if item.key == key), -1)


class DeckObjectDelegate(QStyledItemDelegate):
    def sizeHint(self, _option, _index) -> QSize:  # type: ignore[override]
        return QSize(220, 66)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:  # type: ignore[override]
        item: DeckObject = index.data(_OBJECT)
        model: DeckObjectModel = index.model()  # type: ignore[assignment]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        colors = deck_theme()
        box = QRectF(option.rect).adjusted(1, 2, -1, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(QPen(colors.accent, 1.0) if selected else Qt.PenStyle.NoPen)
            painter.setBrush(colors.tint if selected else colors.panel)
            painter.drawRoundedRect(box, 6, 6)

        frame = QRectF(box.left() + 7, box.top() + 6, 72, 50)
        clip = QPainterPath()
        clip.addRoundedRect(frame, 4, 4)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(frame, QColor(SKY))
        thumb = model.thumbs.get(item.key)
        if thumb is not None and not thumb.isNull():
            scale = max(frame.width() / thumb.width(), frame.height() / thumb.height())
            w, h = thumb.width() * scale, thumb.height() * scale
            painter.drawImage(QRectF(frame.center().x() - w / 2, frame.center().y() - h / 2, w, h), thumb)
        elif item.key in model.no_picture:
            small = QFont(option.font)
            small.setPointSizeF(max(6.5, small.pointSizeF() * 0.85))
            painter.setFont(small)
            painter.setPen(QColor("#9aa0a8"))
            painter.drawText(frame.adjusted(3, 2, -3, -2), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, model.no_picture[item.key])
        painter.restore()

        left = frame.right() + 12
        width = box.right() - 9 - left
        metrics = option.fontMetrics
        line = metrics.height()
        bold = QFont(option.font)
        bold.setBold(True)
        tag = model.tags.get(item.key)
        tag_text = {"finding": "To review", "new": "New"}.get(tag or "", "")
        tag_width = metrics.horizontalAdvance(tag_text) + 6 if tag_text else 0
        y = box.top() + (box.height() - 2 * line - 11) / 2
        painter.setFont(bold)
        painter.setPen(colors.text)
        name = painter.fontMetrics().elidedText(item.name, Qt.TextElideMode.ElideRight, int(width - tag_width))
        painter.drawText(QRectF(left, y, width, line), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        painter.setFont(option.font)
        if tag_text:
            painter.setPen(colors.alert if tag == "finding" else colors.accent_text)
            painter.drawText(QRectF(left, y, width, line), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tag_text)
        painter.setPen(colors.muted)
        detail = f"{format_hours(item.total_seconds)}, {count_text(len(item.nights), 'night')}" if item.nights else "No dated exposures"
        painter.drawText(QRectF(left, y + line, width, line), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(detail, Qt.TextElideMode.ElideRight, int(width)))
        paint_filter_share(painter, QRectF(left, y + 2 * line + 5, width, 5), item.seconds_by_filter)
        painter.restore()


def paint_filter_share(painter: QPainter, box: QRectF, seconds: dict[str, float]) -> None:
    paint_parts(painter, pill(box), box, tuple(seconds.items()))


# The page


class DeckOverview(QWidget):
    show_in_atlas_requested = Signal(object)
    review_requested = Signal(str)
    add_folder_requested = Signal()
    sky_index_ready = Signal(object)
    objects_changed = Signal(object)
    object_opened = Signal(str)
    picture_ready = Signal(str, QImage)
    images_moved = Signal(object)

    def __init__(self, parent: QWidget | None = None, *, open_folder: Callable[[Path], None] | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("deckPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._open_folder_with = open_folder or (lambda path: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))
        self._library: ObservationDeckLibrary | None = None
        self._timezone = "UTC"
        self._stale = False
        self._objects: tuple[DeckObject, ...] = ()
        self._tags: dict[str, str] = {}
        self._findings: dict[str, str] = {}
        self._selected: str | None = None
        self._filter: str | None = None
        self._worker: DeckObjectsWorker | None = None
        self._previews: PreviewWorker | None = None
        self._moves: MovedImagesWorker | None = None
        self._moved_count = 0
        self._pictures: dict[str, tuple[QImage, bool]] = {}  # As stored, and whether that is the right way up.

        self._stack = QStackedWidget(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._stack)
        self._stack.addWidget(self._build_empty())
        self._stack.addWidget(self._build_main())

    # Building

    def _build_empty(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        self._empty_title = _label("See everything you have imaged", "deckTitle")
        self._empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_text = _label("Add the folder that holds your imaging sessions. CAst only reads your images.", "muted")
        self._empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._empty_title)
        layout.addWidget(self._empty_text)
        self._empty_button = QPushButton("Add Folder…")
        self._empty_button.setObjectName("primary")
        self._empty_button.clicked.connect(self.add_folder_requested)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self._empty_button)
        row.addStretch(1)
        layout.addSpacing(10)
        layout.addLayout(row)
        layout.addStretch(2)
        return page

    def _build_main(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        rail = QWidget()
        rail.setObjectName("deckRail")
        rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(12, 14, 12, 12)
        rail_layout.setSpacing(8)
        self._search = QLineEdit()
        self._search.setPlaceholderText("Find an object")
        self._search.setClearButtonEnabled(True)
        self._search.setAccessibleName("Find an object")
        self._search.textChanged.connect(self._filter_list)
        rail_layout.addWidget(self._search)
        self._all_button = QPushButton()
        self._all_button.setCheckable(True)
        self._all_button.clicked.connect(lambda: self.select(None))
        rail_layout.addWidget(self._all_button)
        self._model = DeckObjectModel(self)
        self._list = QListView()
        self._list.setAccessibleName("Objects you imaged")
        self._list.setModel(self._model)
        self._list.setItemDelegate(DeckObjectDelegate(self._list))
        self._list.setMouseTracking(True)
        self._list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.selectionModel().currentChanged.connect(self._handle_list_choice)
        self._list.clicked.connect(self._handle_list_click)
        rail_layout.addWidget(self._list, 1)
        self._no_match = _label("No object with that name.", "muted")
        self._no_match.hide()
        rail_layout.addWidget(self._no_match)
        self._notice = _label("", "muted")
        self._notice.hide()
        rail_layout.addWidget(self._notice)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        chips = QWidget()
        chips.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._chip_layout = WrappingToolbarLayout(chips)
        self._chip_layout.setContentsMargins(16, 10, 16, 10)
        self._chips: list[tuple[QPushButton, str]] = []
        self._chip_buttons: list[QPushButton] = []
        for index in range(_MAX_AREAS + 1):
            button = QPushButton()
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, index=index: self._show_area(self._chips[index][1]))
            button.hide()
            self._chip_layout.addWidget(button)
            self._chip_buttons.append(button)
        right_layout.addWidget(chips)
        self.map = DeckSkyMap()
        self.map.object_clicked.connect(self.select)
        self.map.show_in_atlas_requested.connect(self._show_in_atlas)
        self.map.view_changed.connect(self._sync_chips)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        split.setObjectName("deckSplit")
        split.setHandleWidth(6)
        split.addWidget(self.map)
        split.addWidget(self._build_sheet())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([510, 350])
        right_layout.addWidget(split, 1)

        across = QSplitter(Qt.Orientation.Horizontal)
        across.setChildrenCollapsible(False)
        across.setHandleWidth(1)
        rail.setMinimumWidth(230)
        across.addWidget(rail)
        across.addWidget(right)
        across.setStretchFactor(0, 0)
        across.setStretchFactor(1, 1)
        across.setSizes([280, 1160])
        layout.addWidget(across)
        return page

    def _build_sheet(self) -> QWidget:
        sheet = _Sheet()
        sheet.resized.connect(self._fit_sheet)
        sheet.setObjectName("deckSheet")
        sheet.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        sheet.setMinimumHeight(250)
        row = QHBoxLayout(sheet)
        row.setContentsMargins(12, 6, 12, 12)
        row.setSpacing(12)
        self._about = QStackedWidget()
        self._about.addWidget(self._build_archive_card())
        self._about.addWidget(self._build_object_card())
        row.addWidget(self._about, 11)
        row.addWidget(self._build_filter_card(), 11)
        row.addWidget(self._build_history_card(), 20)
        return sheet

    def _build_archive_card(self) -> QWidget:
        card, layout = _card()
        _card_head(layout, _label("Your Archive", "deckHeading", wrap=False))
        self._archive_stats = _Stats(4)
        layout.addLayout(_inset(self._archive_stats))
        gap = QWidget()
        gap.setFixedHeight(4)
        layout.addWidget(gap)
        self._top_title = _label("", "muted", wrap=False)
        layout.addLayout(_inset(self._top_title))
        self._top_objects = BarRows("Most imaged", only_what_fits=True)
        self._top_objects.chosen.connect(self.select)
        layout.addWidget(self._top_objects, 1)
        return card

    def _build_object_card(self) -> QWidget:
        self._object_card = card = _ObjectCard()
        card.review.clicked.connect(lambda: self._selected and self.review_requested.emit(self._selected))
        card.folder.clicked.connect(self._open_object_folder)
        return card

    def _build_filter_card(self) -> QWidget:
        card, layout = _card()
        self._filter_title = _label("", "deckHeading", wrap=False)
        self._all_filters_button = QPushButton("Show All")
        self._all_filters_button.setObjectName("deckLink")
        self._all_filters_button.clicked.connect(lambda: self._choose_filter(self._filter))
        _card_head(layout, self._filter_title, self._all_filters_button)
        self._filter_stats = _Stats(4)
        self._filter_note = _label("", "muted", wrap=False)
        layout.addLayout(_inset(self._filter_stats))
        self._filter_gap = QWidget()
        self._filter_gap.setFixedHeight(4)
        layout.addWidget(self._filter_gap)
        layout.addLayout(_inset(self._filter_note))
        self._filter_rows = BarRows("Exposure by filter")
        self._filter_rows.chosen.connect(self._choose_filter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(self._filter_rows)
        layout.addWidget(scroll, 1)
        return card

    def _build_history_card(self) -> QWidget:
        card, layout = _card()
        self._side_text = _label("", "muted", wrap=False)
        self._side_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._night_folder_button = QPushButton("Open Night Folder")
        self._night_folder_button.setObjectName("deckLink")
        self._night_folder_button.clicked.connect(self._open_night_folder)
        self._night_folder_button.hide()
        switch = QFrame()
        switch.setObjectName("deckSwitch")
        switch_row = QHBoxLayout(switch)
        switch_row.setContentsMargins(2, 2, 2, 2)
        switch_row.setSpacing(2)
        self._month_button = QPushButton("Months")
        self._night_button = QPushButton("Nights")
        self._side_group = QButtonGroup(self)
        self._show_nights = {False: False, True: True}  # Remembered separately for the archive and for one object.
        for index, button in enumerate((self._month_button, self._night_button)):
            button.setCheckable(True)
            self._side_group.addButton(button, index)
            switch_row.addWidget(button)
        self._side_group.idClicked.connect(self._choose_side)
        _card_head(layout, _label("Imaging History", "deckHeading", wrap=False), self._side_text, self._night_folder_button, switch, stretch=1)
        self._side_stack = QStackedWidget()
        self._month_chart = MonthChart()
        self._side_stack.addWidget(self._month_chart)
        self._night_table = _table(("Night", "Exposures", "Folder", "Total"), stretch=1)
        self._night_table.setAccessibleName("Nights")
        self._night_table.itemDoubleClicked.connect(lambda _item: self._open_night_folder())
        self._night_table.itemSelectionChanged.connect(self._sync_folder_button)
        self._side_stack.addWidget(self._night_table)
        layout.addSpacing(4)
        history = _inset(self._side_stack)
        layout.addLayout(history, 1)
        return card

    # Library

    @property
    def objects(self) -> tuple[DeckObject, ...]:
        return self._objects

    @property
    def selected(self) -> str | None:
        return self._selected

    def set_library(self, library: ObservationDeckLibrary | None, *, timezone: str = "UTC") -> None:
        self._library, self._timezone = library, timezone
        self._stale = True
        if library is None or not library.images:
            self._drop(("_worker", "_previews", "_moves"))
            self._notice.hide()
            self._set_objects(())
            self._set_empty("See everything you have imaged", "Add the folder that holds your imaging sessions. CAst only reads your images.", True)
        elif self.isVisible():
            self._start_grouping()

    def adopt_library(self, library: ObservationDeckLibrary) -> None:
        """The same images with their sky positions filled in. The objects already use them."""
        self._library = library

    def set_loading(self, text: str) -> None:
        if not self._objects:
            self._set_empty(text, "Your folders are not being scanned.", False)

    def show_problem(self, title: str, text: str) -> None:
        self._set_empty(title, text, True)

    def _set_empty(self, title: str, text: str, can_add: bool) -> None:
        self._empty_title.setText(title)
        self._empty_text.setText(text)
        self._empty_button.setVisible(can_add)
        self._stack.setCurrentIndex(0)

    def set_findings(self, findings: dict[str, str]) -> None:
        """What still needs a look, by object key: a short text such as 'Possible supernova'."""
        self._findings = dict(findings)
        self._apply_tags()

    def set_new_images(self, keys: Sequence[str]) -> None:
        self._tags = {key: "new" for key in keys}
        self._apply_tags()

    def _apply_tags(self) -> None:
        tags = {**self._tags, **{key: "finding" for key in self._findings}}
        self._model.tags = tags
        self._list.viewport().update()
        self.map.set_objects(self._objects, tags)
        self.map.set_selected(self._selected)
        self._fill_sheet()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._stale and self._library is not None and self._library.images:
            self._start_grouping()

    def is_grouping(self) -> bool:
        return self._worker is not None

    def _start_grouping(self) -> None:
        assert self._library is not None
        self._drop(("_worker", "_previews", "_moves"))
        self._stale = False
        if not self._objects:
            self._set_empty("Finding your objects…", "Grouping images by what they show.", False)
        worker = DeckObjectsWorker(self._library, self._timezone, self)
        worker.progress_updated.connect(self._handle_progress)
        worker.first_look_ready.connect(self._show_first_look)
        worker.part_read.connect(self.sky_index_ready)
        worker.objects_ready.connect(self._handle_objects)
        worker.failed.connect(lambda message: self._set_empty("The overview could not be built", message, False))
        self._worker = worker
        worker.start()

    def _handle_progress(self, index: int, total: int) -> None:
        if index == total or index % 25 == 0:
            text = f"Reading sky positions, {index:,} of {total:,}. This is needed only once."
            self._empty_text.setText(text)
            self._notice.setText(text)
            self._notice.setVisible(True)

    def _show_first_look(self, objects: tuple[DeckObject, ...]) -> None:
        self._set_objects(objects)
        self._stack.setCurrentIndex(1)
        self._request_previews()

    def _handle_objects(self, objects: tuple[DeckObject, ...], updated: object) -> None:
        self._worker = None
        self._notice.hide()
        self._set_objects(objects)
        if objects:
            self._stack.setCurrentIndex(1)
            self._request_previews()
            self._look_for_moved_images()
        else:
            self._set_empty("No light images found", "The folders in the deck hold only calibration frames or unreadable files.", True)
        if updated:
            self.sky_index_ready.emit(updated)
        self.objects_changed.emit(objects)

    def _set_objects(self, objects: tuple[DeckObject, ...]) -> None:
        self._objects = objects
        keys = {item.key for item in objects}
        if self._selected not in keys:
            self._selected = None
        self._model.thumbs = {key: thumb for key, thumb in self._model.thumbs.items() if key in keys}
        self._pictures = {key: entry for key, entry in self._pictures.items() if key in keys}
        nights = [night.night for item in objects for night in item.nights if night.night != date.min]
        self._span = (min(nights), max(nights)) if nights else None
        self._filter_list()
        self._build_chips()
        self._apply_tags()

    # Pictures

    def _request_previews(self) -> None:
        self._drop(("_previews",))
        self._model.no_picture = {}
        worker = PreviewWorker(self)
        worker.preview_ready.connect(self._handle_preview)
        worker.preview_missing.connect(self._handle_no_picture)
        for item in self._objects:
            sources = [image.path for image in preview_sources(item)]
            frame = item.frames[0] if item.frames else None
            worker.request(item.key, sources, frame.image.path if frame is not None else None)
            if frame is not None and frame.solved and sources[0] != frame.image.path:
                worker.request("\0" + item.key, [frame.image.path], frame.image.path)
        self._previews = worker
        worker.start(QThread.Priority.LowPriority)

    def _handle_no_picture(self, key: str, reason: str) -> None:
        if key.startswith("\0") or key in self._model.thumbs:
            return
        self._model.no_picture[key] = reason
        self._list.viewport().update()
        if key == self._selected:
            self._show_picture(key)

    def _look_for_moved_images(self) -> None:
        self._drop(("_moves",))
        assert self._library is not None
        self._moves = MovedImagesWorker(self._library, self)
        self._moves.done.connect(self._handle_moves)
        self._moves.start(QThread.Priority.LowPriority)

    def _handle_moves(self, found: MovedImages) -> None:
        self._moves = None
        self._moved_count += len(found.moved)
        said = []
        if self._moved_count:
            said.append(f"Found {count_text(self._moved_count, 'image')} in a new folder.")
        if found.still_missing:
            said.append(f"{count_text(found.still_missing, 'image')} can no longer be found. They still count here until you choose Rescan Folders.")
        self._notice.setText(" ".join(said))
        self._notice.setVisible(bool(said))
        if found.moved:
            self.images_moved.emit(found)

    def _handle_preview(self, key: str, pixels: np.ndarray, places_frame: bool) -> None:
        picture = to_image(pixels)
        plain = key.lstrip("\0")
        item = next((entry for entry in self._objects if entry.key == plain), None)
        if item is None:
            return
        if places_frame:
            self.map.set_picture(plain, picture)
        if key == plain:
            # FITS rows usually run upward, so show those the right way up in the list.
            upright = item.frames[0].rows_clockwise if item.frames and item.frames[0].solved else True
            thumb = picture if upright else _turned_over(picture)
            self._pictures[key] = (picture, upright)
            thumb = thumb.scaled(216, 216, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            self._model.no_picture.pop(key, None)
            self._model.set_thumb(key, thumb)
            if key == self._selected:
                self._show_picture(key)
            self.picture_ready.emit(key, thumb)

    # Choosing

    def _filter_list(self) -> None:
        found = [item for item in self._objects if item.matches(self._search.text())]
        self._list.selectionModel().blockSignals(True)
        self._model.set_objects(found)
        self._list.selectionModel().blockSignals(False)
        self._no_match.setVisible(bool(self._objects) and not found)
        self._sync_list()

    def _sync_list(self) -> None:
        selection = self._list.selectionModel()
        selection.blockSignals(True)
        row = self._model.row_of(self._selected)
        if row >= 0:
            self._list.setCurrentIndex(self._model.index(row))
            self._list.scrollTo(self._model.index(row))
        else:
            self._list.clearSelection()
            self._list.setCurrentIndex(QModelIndex())
        selection.blockSignals(False)
        self._list.viewport().update()
        self._all_button.setText(f"Everything I Imaged  ({len(self._objects):,})")
        self._all_button.setChecked(self._selected is None)

    def _handle_list_choice(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self.select(current.data(_OBJECT).key)

    def _handle_list_click(self, index: QModelIndex) -> None:
        # Clicking the chosen object again brings the map back to it.
        if index.data(_OBJECT).key == self._selected:
            self.map.show_object(self._selected)

    def select(self, key: str | None) -> None:
        item = self._object(key)
        again = item is not None and key == self._selected
        self._selected = item.key if item is not None else None
        if item is not None and self._model.row_of(item.key) < 0:
            self._search.clear()
        self._sync_list()
        self.map.set_selected(self._selected)
        if item is None:
            self.map.show_whole_sky()
        elif again:
            self.map.toggle_close_up()
        else:
            self.map.show_object(item.key)
        self._fill_sheet()
        if item is not None:
            self.object_opened.emit(item.key)

    def _object(self, key: str | None) -> DeckObject | None:
        return next((item for item in self._objects if item.key == key), None)

    def _show_in_atlas(self, key: str) -> None:
        item = self._object(key)
        if item is not None and item.ra_deg is not None:
            self.show_in_atlas_requested.emit(item)

    def _build_chips(self) -> None:
        areas = Counter(item.constellation for item in self._objects if item.constellation)
        ordered = sorted(areas, key=lambda name: (-areas[name], name))[:_MAX_AREAS]
        self._chips = list(zip(self._chip_buttons, (_ALL, *ordered)))
        for button, area in self._chips:
            button.setText("Whole Sky" if area == _ALL else f"{area}  {areas[area]}")
        for index, button in enumerate(self._chip_buttons):
            button.setVisible(index < len(self._chips))
        self._sync_chips()

    def _area_view(self, area: str) -> tuple[float, float, float]:
        members = [item for item in self._objects if item.constellation == area and item.ra_deg is not None]
        vectors = np.array([[np.cos(np.radians(m.dec_deg)) * np.cos(np.radians(m.ra_deg)), np.cos(np.radians(m.dec_deg)) * np.sin(np.radians(m.ra_deg)), np.sin(np.radians(m.dec_deg))] for m in members])
        middle = vectors.mean(axis=0)
        ra = float(np.degrees(np.arctan2(middle[1], middle[0])) % 360.0)
        dec = float(np.degrees(np.arctan2(middle[2], np.hypot(middle[0], middle[1]))))
        spread = float(np.degrees(np.arccos(np.clip(vectors @ (middle / np.linalg.norm(middle)), -1, 1))).max())
        return ra, dec, max(36.0, spread * 5.0)

    def _show_area(self, area: str) -> None:
        if area == _ALL:
            self.map.show_whole_sky()
        else:
            self.map.show_position(*self._area_view(area))
        self._sync_chips()

    def _sync_chips(self) -> None:
        whole = self.map.is_whole_sky()
        now = self.map._projection()
        ra, dec = self.map._center_ra(), now.view.dec
        nearest = None
        if not whole and now.view_width_deg < 75:
            near = [
                (abs((item.ra_deg - ra + 180) % 360 - 180) * np.cos(np.radians(dec)) + abs((item.dec_deg or 0) - dec), item.constellation)
                for item in self._objects
                if item.ra_deg is not None
            ]
            closest = min(near, default=None)
            nearest = closest[1] if closest is not None and closest[0] < 25 else None
        for button, area in self._chips:
            button.setChecked(whole if area == _ALL else area == nearest)

    # Bottom panel

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._night_table.setColumnHidden(2, self.width() < _COMPACT_WIDTH)  # The numbers matter more than the folder names.

    def _choose_side(self, index: int) -> None:
        self._show_nights[self._selected is not None] = index == 1
        self._fill_sheet()

    def _choose_filter(self, name: str | None) -> None:
        """Show one filter everywhere in the panel. Choosing it again shows all of them."""
        self._filter = None if name == self._filter else name
        self._fill_sheet()

    def _fill_sheet(self) -> None:
        item = self._object(self._selected)
        shown = (item,) if item is not None else self._objects
        exposures = item.exposures if item is not None else merged_exposures(shown)
        by_filter = seconds_by_filter(exposures)
        if self._filter not in by_filter:
            self._filter = None
        seconds = sum(by_filter.values())
        nights = len(item.nights) if item is not None else night_count(shown)
        images = f"{sum(group.count for group in exposures):,}"
        self._about.setCurrentIndex(0 if item is None else 1)
        if item is None:
            self._archive_stats.set_values((format_hours(seconds), "Exposure"), (f"{len(shown):,}", "Objects"), (f"{nights:,}", "Nights"), (images, "Images"))
            self._fill_top_objects()
        else:
            self._fill_object(item, ((format_hours(seconds), "Exposure"), (f"{nights:,}", "Nights"), (images, "Images")))

        self._filter_title.setText("What You Took" if item is not None else "Exposure by Filter")
        self._all_filters_button.setVisible(self._filter is not None)
        self._filter_note.setText("Exposures and hours" if item is not None else "Share and hours")
        self._fill_filter_stats(by_filter, exposures)
        details = {name: ", ".join(group.text for group in exposures if group.filter_name == name) if item is not None else f"{100 * value / seconds:.0f}%" if seconds else ""
                   for name, value in by_filter.items()}  # fmt: skip
        self._filter_rows.set_rows([BarRow(name, name, value, details[name], ((name, value),)) for name, value in by_filter.items()], self._filter)

        rows = sorted((night for entry in shown for night in entry.nights if self._filter is None or any(group.filter_name == self._filter for group in night.exposures)),
                      key=lambda night: (night.night, night.object_name), reverse=True)  # fmt: skip
        show_nights = self._show_nights[item is not None]
        (self._night_button if show_nights else self._month_button).setChecked(True)
        self._side_stack.setCurrentIndex(1 if show_nights else 0)
        if self._filter is None:
            self._side_text.setText("")
        else:
            self._side_text.setText(f"{self._filter} only: {format_hours(by_filter[self._filter])} on {count_text(len({night.night for night in rows}), 'night')}")
        self._month_chart.set_nights(rows, getattr(self, "_span", None), self._filter)
        if show_nights:
            self._fill_nights(rows, with_names=item is None)
        self._sync_folder_button()

    def _fill_filter_stats(self, by_filter: dict[str, float], exposures: Sequence[ExposureGroup]) -> None:
        total = sum(by_filter.values())
        kinds = {"Broadband": 0.0, "Narrowband": 0.0, "Other": 0.0}
        for name, seconds in by_filter.items():
            kinds["Broadband" if name in _BROADBAND else "Narrowband" if name in _NARROWBAND else "Other"] += seconds
        stats = [(format_hours(seconds), f"{kind}, {100 * seconds / total:.0f}%") for kind, seconds in kinds.items() if seconds]
        counts: Counter[float] = Counter()
        for group in exposures:
            counts[group.exposure_seconds] += group.count
        if counts:
            stats.append((f"{counts.most_common(1)[0][0]:g} s", "Usual exposure"))
        self._filter_stats.set_values(*stats)

    def _fit_sheet(self, height: int) -> None:
        """Short panels keep room for every filter."""
        for part in (self._filter_stats, self._filter_gap, self._filter_note):
            part.setVisible(height >= _FULL_SHEET_HEIGHT)

    def _fill_top_objects(self) -> None:
        rows = []
        for item in self._objects:
            parts = tuple((name, seconds) for name, seconds in item.seconds_by_filter.items() if self._filter in (None, name) and seconds > 0)
            if parts:
                rows.append(BarRow(item.key, item.name, sum(seconds for _name, seconds in parts), parts=parts))
        self._top_title.setText("Most imaged" if self._filter is None else f"Most imaged in {self._filter}")
        self._top_objects.set_rows(sorted(rows, key=lambda row: -row.value)[:12])

    def _fill_object(self, item: DeckObject, stats: tuple[tuple[str, str], ...]) -> None:
        about = []
        if item.nights:
            about.append(day_text(item.last_night) if item.first_night == item.last_night else f"{day_text(item.first_night)} to {day_text(item.last_night)}")
        about.extend(item.equipment[:2])
        if item.frames:
            frame = item.frames[0]
            about.append(f"Frame covers {frame.width_deg:.1f}° × {frame.height_deg:.1f}°" + ("" if frame.solved else ". Not plate-solved, so its angle is unknown."))
        else:
            about.append("Not on the map: no sky position in the headers.")
        self._object_card.show_object(item.name, item.common_name, stats, "\n".join(about), self._findings.get(item.key, ""))
        self._show_picture(item.key)

    def _show_picture(self, key: str) -> None:
        picture, upright = self._pictures.get(key, (None, True))
        if picture is not None and not upright:
            picture = _turned_over(picture)
        self._object_card.show_picture(picture, self._model.no_picture.get(key, ""))

    def apply_theme(self) -> None:
        self._list.viewport().update()
        self._fill_sheet()
        self.update()

    def _fill_nights(self, nights: Sequence[DeckNight], *, with_names: bool) -> None:
        table = self._night_table
        table.setHorizontalHeaderItem(1, QTableWidgetItem("Object and Exposures" if with_names else "Exposures"))
        table.horizontalHeaderItem(1).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        table.setUpdatesEnabled(False)
        table.clearSelection()
        table.setRowCount(len(nights))
        for row, night in enumerate(nights):
            exposures = [group for group in night.exposures if self._filter in (None, group.filter_name)]
            listed = ", ".join(f"{group.filter_name} {group.text}" for group in exposures)
            folder = self._short_folder(night.folders[0]) + (f" and {len(night.folders) - 1} more" if len(night.folders) > 1 else "")
            first = _cell(day_text(night.night))
            first.setData(_FOLDER, night.folders[0])
            for column, cell in enumerate((first, _cell(f"{night.object_name}: {listed}" if with_names else listed), _cell(folder), _cell(format_hours(sum(group.total_seconds for group in exposures)), right=True))):
                table.setItem(row, column, cell)
            for column in (0, 2):
                table.item(row, column).setToolTip("\n".join(str(path) for path in night.folders))
        table.setUpdatesEnabled(True)

    def _short_folder(self, folder: Path) -> str:
        for root in self._library.root_paths if self._library is not None else ():
            try:
                return str(folder.relative_to(root)) if folder != root else root.name
            except ValueError:
                continue
        return str(folder)

    def _chosen_night_folder(self) -> Path | None:
        rows = self._night_table.selectionModel().selectedRows() if self._side_stack.currentIndex() == 1 else []
        cell = self._night_table.item(rows[0].row(), 0) if rows else None
        return cell.data(_FOLDER) if cell is not None else None

    def _sync_folder_button(self) -> None:
        self._night_folder_button.setVisible(self._chosen_night_folder() is not None)

    def _open_object_folder(self) -> None:
        item = self._object(self._selected)
        if item is not None:
            self._open_folder(item.folder, self._object_card.folder)

    def _open_night_folder(self) -> None:
        folder = self._chosen_night_folder()
        if folder is not None:
            self._open_folder(folder, self._night_folder_button)

    def _open_folder(self, folder: Path, near: QWidget) -> None:
        if not folder.is_dir():
            QToolTip.showText(near.mapToGlobal(near.rect().topLeft()), f"Folder not found. The drive may be disconnected.\n{folder}")
            return
        self._open_folder_with(folder)

    # Stopping

    def _drop(self, names: Sequence[str]) -> None:
        for name in names:
            worker = getattr(self, name)
            if worker is None:
                continue
            worker.blockSignals(True)
            worker.request_cancel()
            setattr(self, name, None)

    def stop_background_work(self) -> None:
        if self._worker is not None:
            self._stale = True
        self._drop(("_worker", "_previews", "_moves"))

    def shutdown(self, wait_ms: int = 2000) -> None:
        for worker in (self._worker, self._previews, self._moves):
            if worker is not None:
                worker.blockSignals(True)
                worker.request_cancel()
                if not worker.wait(wait_ms):
                    worker.terminate()
                    worker.wait(500)


def _label(text: str, name: str = "", *, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(wrap)
    if name:
        label.setObjectName(name)
    return label


def _cell(text: str, *, right: bool = False) -> QTableWidgetItem:
    cell = QTableWidgetItem(text)
    cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    cell.setToolTip(text)
    if right:
        cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return cell


def _card() -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("deckPanel")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(_CARD_EDGE, 10, _CARD_EDGE, 12)
    layout.setSpacing(6)
    return card, layout


def _card_head(layout: QVBoxLayout, *widgets: QWidget, stretch: int = 0) -> None:
    """The title line of a card. The same height everywhere, so titles line up from card to card."""
    head = QWidget()
    head.setFixedHeight(34)
    row = QHBoxLayout(head)
    row.setContentsMargins(_CARD_EDGE, 0, _CARD_EDGE, 0)
    row.setSpacing(10)
    for index, widget in enumerate(widgets):
        row.addWidget(widget, 1 if index == stretch else 0)
    layout.addWidget(head)


def _inset(widget: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(_CARD_EDGE, 0, _CARD_EDGE, 0)
    row.addWidget(widget)
    return row


def _turned_over(picture: QImage) -> QImage:
    return picture.flipped(Qt.Orientation.Vertical) if hasattr(picture, "flipped") else picture.mirrored(False, True)


class _ObjectCard(QFrame):
    """The chosen object: its name, its whole picture as large as the card allows, and its numbers beside it."""

    _COLUMN = 128  # The least room for the numbers.

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("deckPanel")
        self.setMinimumSize(220, 200)
        self.title = _label("", "deckTitle", wrap=False)
        self.subtitle = _label("", "muted", wrap=False)
        self.folder = QPushButton("Open Folder")
        self.folder.setObjectName("primary")
        self.finding = QFrame()
        self.finding.setObjectName("deckFinding")
        row = QHBoxLayout(self.finding)
        row.setContentsMargins(12, 5, 6, 5)
        self.finding_text = _label("", "amber")
        row.addWidget(self.finding_text, 1)
        self.review = QPushButton("Review")
        row.addWidget(self.review)
        self.picture = PictureBox()
        self.stats = _Stats(3)
        self.about = _label("", "muted")
        self.about.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._name = ""
        for child in (self.title, self.subtitle, self.folder, self.finding, self.picture, self.stats, self.about):
            child.setParent(self)

    def show_object(self, name: str, common_name: str, stats: tuple[tuple[str, str], ...], about: str, finding: str) -> None:
        self._name = name
        self.title.setToolTip(name)
        self.subtitle.setText(common_name)
        self.stats.set_values(*stats)
        self.about.setText(about)
        self.finding_text.setText(finding)
        self.finding.setVisible(bool(finding))
        self._arrange()

    def show_picture(self, picture: QImage | None, message: str) -> None:
        self.picture.set_picture(picture, message)
        self._arrange()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._arrange()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._arrange()  # The theme's fonts are known only now.

    def _arrange(self) -> None:
        left, gap = 2 * _CARD_EDGE, 14
        width, y, bottom = self.width() - 2 * left, 14, self.height() - 14
        button = self.folder.sizeHint()
        line = max(self.title.sizeHint().height(), button.height())
        self.folder.setGeometry(left + width - button.width(), y + (line - button.height()) // 2, button.width(), button.height())
        room = max(0, width - button.width() - gap)
        self.title.setGeometry(left, y, room, line)
        self.title.setText(self.title.fontMetrics().elidedText(self._name, Qt.TextElideMode.ElideRight, room))
        y += line
        self.subtitle.setVisible(bool(self.subtitle.text()))
        if self.subtitle.text():
            self.subtitle.setGeometry(left, y, width, self.subtitle.sizeHint().height())
            y += self.subtitle.sizeHint().height()
        y += 10
        if self.finding.isVisibleTo(self):
            height = max(self.finding.sizeHint().height(), self.finding.heightForWidth(width))
            self.finding.setGeometry(left, y, width, height)
            y += height + 10

        space = max(0, bottom - y)
        ratio = min(4.0, max(0.25, self.picture.shape_ratio()))
        numbers = self._numbers_height(False)
        about = max(0, self.about.heightForWidth(width))
        # Beside the numbers, or above them. Whichever shows the picture larger.
        beside = min(width - self._COLUMN - gap, space * ratio)
        above = min(width, (space - numbers - about - 18) * ratio)
        stacked = above > 1.1 * beside
        shown = max(0, above if stacked else beside)
        self.picture.setVisible(shown >= _LEAST_PICTURE)
        if shown < _LEAST_PICTURE:
            shown = 0
        tall = round(shown / ratio)
        self.picture.setGeometry(left, y, round(shown), tall)
        if stacked or not shown:
            y += tall + 10 if shown else 0
            self.stats.set_stacked(False)
            self.stats.setGeometry(left, y, width, numbers)
            y += numbers + 8
            self.about.setGeometry(left, y, width, max(0, bottom - y))
            return
        column, room = left + round(shown) + gap, width - round(shown) - gap
        numbers = self._numbers_height(room < 210)
        self.stats.setGeometry(column, y, room, numbers)
        # The dates and equipment go under the picture when there is room, otherwise under the numbers.
        if space - tall - 10 >= about:
            self.about.setGeometry(left, y + tall + 10, width, space - tall - 10)
        else:
            self.about.setGeometry(column, y + numbers + 8, room, max(0, space - numbers - 8))

    def _numbers_height(self, stacked: bool) -> int:
        self.stats.set_stacked(stacked)
        return self.stats.sizeHint().height()


class _Sheet(QWidget):
    resized = Signal(int)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.resized.emit(self.height())


class _Stats(QWidget):
    """Numbers spread evenly across a card, each with a word under it."""

    def __init__(self, most: int) -> None:
        super().__init__()
        self._row = row = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self._columns = []
        for _ in range(most):
            box = QWidget()
            column = QVBoxLayout(box)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            value, caption = _label("", "deckStat", wrap=False), _label("", "muted", wrap=False)
            column.addWidget(value)
            column.addWidget(caption)
            row.addWidget(box, 1)
            self._columns.append((box, value, caption))

    def set_stacked(self, stacked: bool) -> None:
        self._row.setDirection(QBoxLayout.Direction.TopToBottom if stacked else QBoxLayout.Direction.LeftToRight)

    def set_values(self, *stats: tuple[str, str]) -> None:
        for index, (box, value, caption) in enumerate(self._columns):
            box.setVisible(index < len(stats))
            if index < len(stats):
                value.setText(stats[index][0])
                caption.setText(stats[index][1])
                value.setAccessibleName(f"{stats[index][1]}: {stats[index][0]}")

    def values(self) -> tuple[str, ...]:
        return tuple(value.text() for box, value, _caption in self._columns if not box.isHidden())


def _table(headers: tuple[str, ...], *, stretch: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.setAlternatingRowColors(False)
    table.setWordWrap(False)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(29)
    table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    for column in range(len(headers)):
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch if column == stretch else QHeaderView.ResizeMode.ResizeToContents)
    return table
