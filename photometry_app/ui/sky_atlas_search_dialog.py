from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QModelIndex, QObject, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.sky_atlas import (
    SKY_ATLAS_MARKER_COLORS, SkyAtlasObject, format_sky_atlas_search_result_title,
    search_hash_pn_online, sky_atlas_marker_color, sky_atlas_search_catalog_caption,
)
from photometry_app.core.sky_atlas_bodies import BODIES, atlas_body, comet_body
from photometry_app.ui.sky_atlas_comet_dialog import CometDialog
from photometry_app.core.sky_atlas_object_filters import (
    filter_sky_atlas_search_results,
    is_object_filter_active,
    is_unverified_historical_entry,
    normalize_enabled_object_subtypes,
    resolved_sky_atlas_object_type_label,
    sky_atlas_object_filter_summary,
)
from photometry_app.ui.sky_atlas_controls import ATLAS_SETTINGS_STYLE, panel_heading
from photometry_app.ui.sky_atlas_dock import dock_icon
from photometry_app.ui.sky_view_label_renderer import GpuMarkerDraw, MarkerShape, sky_marker_shape

_CURATED_BROWSE_CATALOGS: frozenset[str] = frozenset({"Messier", "Local", "Bright Star", "Solar System"})
_MAX_BROWSE_RESULTS = 250


class _SearchResultBridge(QObject):
    completed = Signal(int, str, object)


class _SkyResultDelegate(QStyledItemDelegate):
    """Keep the target name prominent and its catalog details on a second line."""

    def __init__(
        self,
        parent: QWidget,
        marker_colors: dict[str, str],
        imaged_predicate: Callable[[SkyAtlasObject], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._marker_colors = marker_colors
        self._imaged_predicate = imaged_predicate

    def resolved_type_label(self, target: SkyAtlasObject) -> str:
        body = atlas_body(target)
        if body is not None and body.parent_id:
            return "Moon of " + BODIES[body.parent_id].name
        return resolved_sky_atlas_object_type_label(target)

    def has_photo_badge(self, target: SkyAtlasObject) -> bool:
        return bool(self._imaged_predicate is not None and self._imaged_predicate(target))

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(1, 2 * option.fontMetrics.height() + 16)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        target = index.data(Qt.ItemDataRole.UserRole)
        if not isinstance(target, SkyAtlasObject) or option.widget is None:
            super().paint(painter, option, index)
            return
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        _, _, details = index.data(Qt.ItemDataRole.DisplayRole).partition("\n")
        styled.text = ""
        option.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, option.widget)

        painter.save()
        bounds = option.rect.adjusted(11, 5, -11, -5)
        painter.setClipRect(bounds)
        resolved_type = self.resolved_type_label(target)
        shape = sky_marker_shape(resolved_type)
        color = QColor(sky_atlas_marker_color(target, self._marker_colors))
        radius = 4 if shape == MarkerShape.CIRCLE else 10
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        GpuMarkerDraw(bounds.left() + 10, bounds.center().y(), radius, color, color, shape=shape).paint(painter)
        bounds.adjust(30, 0, 0, 0)
        font = QFont(option.font)
        metrics = QFontMetrics(font)
        height = metrics.height()
        align_left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        align_right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

        max_type_width = max(0, int(bounds.width() * 0.38))
        type_width = min(metrics.horizontalAdvance(resolved_type) + 4, max_type_width)
        type_color = QColor("#8ea3b6") if is_unverified_historical_entry(target) else QColor("#a4cad5")
        painter.setPen(type_color)
        type_text = metrics.elidedText(resolved_type, Qt.TextElideMode.ElideRight, type_width)
        painter.drawText(QRect(bounds.right() - type_width + 1, bounds.top(), type_width, height), align_right, type_text)

        right_reserved = type_width + 10
        if self.has_photo_badge(target):
            badge_font = QFont(option.font)
            if badge_font.pointSizeF() > 0:
                badge_font.setPointSizeF(max(7.5, badge_font.pointSizeF() - 1.5))
            elif badge_font.pixelSize() > 0:
                badge_font.setPixelSize(max(9, badge_font.pixelSize() - 2))
            badge_font.setWeight(QFont.Weight.DemiBold)
            badge_metrics = QFontMetrics(badge_font)
            badge_text = "Photo"
            badge_w = badge_metrics.horizontalAdvance(badge_text) + 12
            badge_h = min(float(height), float(badge_metrics.height() + 3))
            badge_x = float(bounds.right() - type_width - 8 - badge_w)
            if badge_x > bounds.left() + 48:
                badge_y = float(bounds.top()) + (height - badge_h) * 0.5
                badge_rect = QRectF(badge_x, badge_y, float(badge_w), badge_h)
                painter.setPen(QPen(QColor("#5bc9bf"), 1.0))
                painter.setBrush(QColor("#143f48"))
                painter.drawRoundedRect(badge_rect, badge_h * 0.5, badge_h * 0.5)
                painter.setFont(badge_font)
                painter.setPen(QColor("#c2faf3"))
                painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
                right_reserved += badge_w + 8

        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        name_width = max(0, bounds.width() - right_reserved)
        name = QFontMetrics(font).elidedText(target.display_name, Qt.TextElideMode.ElideRight, name_width)
        painter.setPen(QColor("#f2f7ff"))
        painter.drawText(QRect(bounds.left(), bounds.top(), name_width, height), align_left, name)
        painter.setFont(option.font)
        painter.setPen(QColor("#aec0ce"))
        painter.drawText(bounds.adjusted(0, height, 0, 0), align_left,
                         metrics.elidedText(details, Qt.TextElideMode.ElideRight, bounds.width()))
        painter.restore()


class SkyAtlasSearchDialog(QDialog):
    """Centered Sky Atlas search palette with ranked results from every catalog."""

    objectChosen = Signal(object)
    cometsChanged = Signal()

    def __init__(
        self,
        search_callback: Callable[[str], tuple[SkyAtlasObject, ...]],
        *,
        parent: QWidget | None = None,
        marker_color_overrides: dict[str, str] | None = None,
        browse_callback: Callable[[], tuple[SkyAtlasObject, ...]] | None = None,
        active_filter_subtypes: frozenset[str] | None = None,
        active_imaged_only: bool = False,
        imaged_predicate: Callable[[SkyAtlasObject], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._search_callback = search_callback
        self._browse_callback = browse_callback
        self._imaged_predicate = imaged_predicate
        self._active_filter_subtypes: frozenset[str] | None = (
            normalize_enabled_object_subtypes(active_filter_subtypes)
            if active_filter_subtypes is not None
            else None
        )
        self._has_active_object_filter: bool = (
            self._active_filter_subtypes is not None
            and is_object_filter_active(self._active_filter_subtypes)
        )
        self._use_object_filter: bool = self._has_active_object_filter
        self._imaged_only: bool = bool(active_imaged_only) and self._imaged_predicate is not None
        self._syncing_filters = False

        self._results: tuple[SkyAtlasObject, ...] = ()
        self._raw_results: tuple[SkyAtlasObject, ...] = ()
        self._raw_results_source = ""
        self._browse_cache: tuple[SkyAtlasObject, ...] | None = None
        self._applied_query = ""
        self._search_token = 0
        self._online_tokens: set[int] = set()
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(90)
        self._debounce.timeout.connect(self._dispatch_search)
        self._bridge = _SearchResultBridge(self)
        self._bridge.completed.connect(self._on_search_completed, Qt.ConnectionType.QueuedConnection)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sky-atlas-search")
        self.setObjectName("skyAtlasSearchDialog")
        self.setWindowTitle("Search the Sky")
        self.setModal(True)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        available = self.screen().availableGeometry()
        self.setFixedWidth(min(520, available.width() - 24))

        shell = QFrame(self)
        shell.setObjectName("skyAtlasSearchShell")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(shell)

        layout = QVBoxLayout(shell)
        self._content_layout = layout
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(9)
        header = QHBoxLayout()
        header.addWidget(panel_heading("Search the sky", title=True))
        header.addStretch(1)
        self._count_label = QLabel()
        self._count_label.setObjectName("skyAtlasSearchCount")
        header.addWidget(self._count_label)
        self._hash_button = QPushButton("Search HASH PN online")
        self._hash_button.setObjectName("skyAtlasSearchOnline")
        self._hash_button.setAutoDefault(False)
        self._hash_button.setEnabled(False)
        self._hash_button.clicked.connect(lambda: self._dispatch_search(online=True))
        close_button = QPushButton("×")
        close_button.setObjectName("skyAtlasSearchClose")
        close_button.setAccessibleName("Close search")
        close_button.setToolTip("Close search (Esc)")
        close_button.setFixedSize(26, 26)
        close_button.setAutoDefault(False)
        close_button.clicked.connect(self.reject)
        header.addWidget(close_button)
        layout.addLayout(header)

        self._search_input = QLineEdit()
        self._search_input.setObjectName("skyAtlasSearchInput")
        self._search_input.setPlaceholderText("Type a name, catalog ID, or alias…")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.setAccessibleName("Object name, catalog ID or alias")
        self._search_input.addAction(dock_icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self._search_input.textChanged.connect(self._on_query_changed)
        self._search_input.returnPressed.connect(self._accept_current)

        self._filter_bar = QWidget(shell)
        self._filter_bar.setObjectName("skyAtlasSearchFilterBar")
        filter_bar_layout = QHBoxLayout(self._filter_bar)
        filter_bar_layout.setContentsMargins(0, 0, 0, 0)
        filter_bar_layout.setSpacing(6)

        self._use_object_filter_button = QPushButton("Objects filter", self._filter_bar)
        self._use_object_filter_button.setObjectName("skyAtlasSearchChip")
        self._use_object_filter_button.setProperty("chipKind", "objects")
        self._use_object_filter_button.setCheckable(True)
        self._use_object_filter_button.setAutoDefault(False)
        self._use_object_filter_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._use_object_filter_button.setToolTip(
            "Match the active Sky Atlas Objects filter (turn off to search all object types)"
        )
        self._use_object_filter_button.toggled.connect(self._on_use_object_filter_toggled)

        self._imaged_only_button = QPushButton("Imaged only", self._filter_bar)
        self._imaged_only_button.setObjectName("skyAtlasSearchChip")
        self._imaged_only_button.setProperty("chipKind", "imaged")
        self._imaged_only_button.setCheckable(True)
        self._imaged_only_button.setAutoDefault(False)
        self._imaged_only_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._imaged_only_button.setToolTip(
            "Show only objects with bundled Sky Atlas photography (leave search blank to browse)"
        )
        self._imaged_only_button.toggled.connect(self._on_imaged_only_toggled)

        filter_bar_layout.addWidget(self._use_object_filter_button)
        filter_bar_layout.addWidget(self._imaged_only_button)
        filter_bar_layout.addStretch(1)

        self._status_label = QLabel()
        self._status_label.setObjectName("skyAtlasSearchStatus")
        self._status_label.setWordWrap(True)
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)

        self._results_list = QListWidget()
        self._results_list.setObjectName("skyAtlasSearchResults")
        marker_colors = SKY_ATLAS_MARKER_COLORS | (marker_color_overrides or {})
        self._results_list.setItemDelegate(
            _SkyResultDelegate(self._results_list, marker_colors, imaged_predicate=self._imaged_predicate)
        )
        self._results_list.setAccessibleName("Matching sky objects")
        self._results_list.setUniformItemSizes(True)
        self._results_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._results_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results_list.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._apply_results_palette()
        self._results_list.itemActivated.connect(self._accept_item)
        self._results_list.itemClicked.connect(self._accept_item)

        hint = QLabel("↑ ↓  Select     Enter  Go")
        hint.setObjectName("skyAtlasSearchHint")
        self._keyboard_hint = hint
        layout.addWidget(self._search_input)
        layout.addWidget(self._filter_bar)
        layout.addWidget(self._status_label)
        layout.addWidget(self._results_list)
        footer = QHBoxLayout()
        footer.addWidget(hint)
        footer.addStretch(1)
        self._comet_button = QPushButton("Comets…")
        self._comet_button.setAccessibleName("Add or manage comets")
        self._comet_button.setObjectName("skyAtlasSearchOnline")
        self._comet_button.setAutoDefault(False)
        self._comet_button.clicked.connect(self._manage_comets)
        footer.addWidget(self._comet_button)
        footer.addWidget(self._hash_button)
        layout.addLayout(footer)
        self.setStyleSheet(ATLAS_SETTINGS_STYLE + """
            QFrame#skyAtlasSearchShell { background: #101925; border: 1px solid #43596c; border-radius: 8px; }
            QWidget#skyAtlasSearchFilterBar { background: transparent; }
            QLabel#skyAtlasSearchHint, QLabel#skyAtlasSearchCount,
            QLabel#skyAtlasSearchStatus { color: #afc2d1; }
            QPushButton#skyAtlasSearchClose, QPushButton#skyAtlasSearchOnline {
                color: #9fd4e2; background: transparent; border: 1px solid transparent;
                padding: 2px 5px; border-radius: 4px; min-height: 0;
            }
            QPushButton#skyAtlasSearchClose { font-size: 17px; padding: 0; }
            QPushButton#skyAtlasSearchClose:hover, QPushButton#skyAtlasSearchOnline:hover,
            QPushButton#skyAtlasSearchClose:focus, QPushButton#skyAtlasSearchOnline:focus {
                background: #203440; border-color: #557e8d;
            }
            QPushButton#skyAtlasSearchOnline:disabled { color: #7c90a0; }
            QPushButton#skyAtlasSearchChip {
                background: #162433; border: 1px solid #3c566e; border-radius: 11px;
                color: #b4cde2; font-size: 11px; font-weight: 600;
                padding: 3px 10px; min-height: 0;
            }
            QPushButton#skyAtlasSearchChip:hover {
                background: #1f3649; border-color: #6ab5c2; color: #eaf7fc;
            }
            QPushButton#skyAtlasSearchChip:checked {
                background: #1c3d52; border: 1px solid #6ec2d8; color: #e4f8ff;
            }
            QPushButton#skyAtlasSearchChip[chipKind="imaged"]:checked {
                background: #16444e; border: 1px solid #61cfc6; color: #d6fffb;
            }
            QPushButton#skyAtlasSearchChip[chipKind="imaged"]:checked:hover {
                background: #1b525e; border-color: #82e3db; color: #effefd;
            }
            QLineEdit#skyAtlasSearchInput {
                color: #edf6ff; background: #192632; border: 1px solid #43596c;
                border-radius: 5px; padding: 5px 7px; min-height: 24px;
                selection-background-color: #2f6172; selection-color: white;
            }
            QLineEdit#skyAtlasSearchInput:focus { border-color: #86cfdf; }
            QListWidget#skyAtlasSearchResults {
                background: #101925; border: none; padding: 0;
                outline: none;
            }
            QListWidget#skyAtlasSearchResults::item { border: 1px solid transparent; border-radius: 4px; }
            QListWidget#skyAtlasSearchResults::item:hover { background: #1d2d3a; }
            QListWidget#skyAtlasSearchResults::item:selected,
            QListWidget#skyAtlasSearchResults::item:selected:!active {
                border: 1px solid #557e8d; background: #203a47; color: #f8fbff;
            }
        """)
        self._sync_filter_bar()
        self._refresh_empty_state()
        self.setTabOrder(self._search_input, self._results_list)
        self.setTabOrder(self._results_list, self._comet_button)
        self.setTabOrder(self._comet_button, self._hash_button)
        self.setTabOrder(self._hash_button, close_button)

    def _manage_comets(self):
        dialog = CometDialog(self._search_input.text().strip(), self)
        dialog.changed.connect(self._comets_changed)
        if dialog.exec() and dialog.chosen:
            self.objectChosen.emit(comet_body(dialog.chosen).as_object())
            self.accept()
        dialog.deleteLater()

    def _comets_changed(self):
        self._browse_cache = None
        self.cometsChanged.emit()
        self.set_query(self._search_input.text())

    def _fit_results(self, count: int, *, total_count: int | None = None) -> None:
        self._results_list.setVisible(count > 0)
        self._status_label.setVisible(count == 0)
        self._count_label.setVisible(count > 0)
        self._keyboard_hint.setVisible(count > 0)
        if count:
            if total_count is not None and total_count > count:
                self._count_label.setText(f"{count} of {total_count:,} matches")
            else:
                self._count_label.setText(f"{count} match{'es' if count != 1 else ''}")
            height = min(count, 5) * self._results_list.sizeHintForRow(0) + 2 * self._results_list.frameWidth()
            self._results_list.setFixedHeight(min(height, max(80, self.screen().availableGeometry().height() - 200)))
        self._content_layout.invalidate()
        self._content_layout.activate()
        if self._content_layout.hasHeightForWidth():
            height = self._content_layout.totalHeightForWidth(self.width())
        else:
            height = self._content_layout.totalSizeHint().height()
        self.setFixedHeight(height)
        if self.isVisible():
            screen = self.screen().availableGeometry()
            if self.frameGeometry().bottom() > screen.bottom():
                self.move(self.x(), max(screen.top(), screen.bottom() - self.height() + 1))

    def _apply_results_palette(self) -> None:
        palette = self._results_list.palette()
        ink = QColor("#203a47")
        text = QColor("#f8fbff")
        muted = QColor("#e2e8f0")
        palette.setColor(QPalette.ColorRole.Text, muted)
        palette.setColor(QPalette.ColorRole.HighlightedText, text)
        palette.setColor(QPalette.ColorRole.Highlight, ink)
        palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.HighlightedText, text)
        palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, ink)
        self._results_list.setPalette(palette)

    @property
    def search_input(self) -> QLineEdit:
        return self._search_input

    @property
    def results(self) -> tuple[SkyAtlasObject, ...]:
        return self._results

    @property
    def use_object_filter_button(self) -> QPushButton:
        return self._use_object_filter_button

    @property
    def imaged_only_button(self) -> QPushButton:
        return self._imaged_only_button

    def set_filter_state(
        self,
        *,
        use_object_filter: bool | None = None,
        imaged_only: bool | None = None,
    ) -> None:
        changed = False
        if use_object_filter is not None:
            target_obj = bool(use_object_filter) and self._has_active_object_filter
            if target_obj != self._use_object_filter:
                self._use_object_filter = target_obj
                changed = True
        if imaged_only is not None:
            target_img = bool(imaged_only) and self._imaged_predicate is not None
            if target_img != self._imaged_only:
                self._imaged_only = target_img
                changed = True
        self._sync_filter_bar()
        if changed:
            self._reapply_filters()

    def _sync_filter_bar(self) -> None:
        self._syncing_filters = True
        try:
            show_object_chip = self._has_active_object_filter
            if show_object_chip and self._active_filter_subtypes is not None:
                summary = sky_atlas_object_filter_summary(self._active_filter_subtypes)
                self._use_object_filter_button.setText(f"Filter: {summary}")
                self._use_object_filter_button.setAccessibleName(f"Filter: {summary}")
            self._use_object_filter_button.setVisible(show_object_chip)
            self._use_object_filter_button.blockSignals(True)
            self._use_object_filter_button.setChecked(self._use_object_filter)
            self._use_object_filter_button.blockSignals(False)

            show_imaged_chip = self._imaged_predicate is not None
            self._imaged_only_button.setVisible(show_imaged_chip)
            self._imaged_only_button.blockSignals(True)
            self._imaged_only_button.setChecked(self._imaged_only)
            self._imaged_only_button.blockSignals(False)

            self._filter_bar.setVisible(show_object_chip or show_imaged_chip)
        finally:
            self._syncing_filters = False

    def _effective_enabled_subtypes(self) -> frozenset[str] | None:
        if self._use_object_filter and self._active_filter_subtypes is not None:
            return self._active_filter_subtypes
        return None

    def _has_any_active_filter(self) -> bool:
        return self._effective_enabled_subtypes() is not None or (
            self._imaged_only and self._imaged_predicate is not None
        )

    def _on_use_object_filter_toggled(self, checked: bool) -> None:
        if self._syncing_filters:
            return
        self._use_object_filter = bool(checked) and self._has_active_object_filter
        self._reapply_filters()

    def _on_imaged_only_toggled(self, checked: bool) -> None:
        if self._syncing_filters:
            return
        self._imaged_only = bool(checked) and self._imaged_predicate is not None
        self._reapply_filters()

    def _reapply_filters(self) -> None:
        query = str(self._search_input.text() or "").strip()
        if not query:
            self._refresh_empty_state()
            return
        if self._applied_query == query and self._raw_results_source == "search":
            self._apply_results(query, self._raw_results, source="search")
        elif self._raw_results_source != "online":
            self._dispatch_search()

    def _get_browse_objects(self) -> tuple[SkyAtlasObject, ...]:
        if self._browse_callback is None:
            return ()
        if self._browse_cache is None:
            try:
                self._browse_cache = tuple(self._browse_callback())
            except Exception:
                self._browse_cache = ()
        return self._browse_cache

    def _sort_browse_objects(self, objects: tuple[SkyAtlasObject, ...]) -> tuple[SkyAtlasObject, ...]:
        imaged_predicate = self._imaged_predicate

        def _sort_key(obj: SkyAtlasObject) -> tuple[int, int, float, int, str]:
            imaged_rank = 0 if (imaged_predicate is not None and imaged_predicate(obj)) else 1
            has_mag = 0 if obj.magnitude is not None else 1
            mag = float(obj.magnitude) if obj.magnitude is not None else 99.0
            curated_rank = 0 if obj.catalog in _CURATED_BROWSE_CATALOGS else 1
            return (imaged_rank, has_mag, mag, curated_rank, obj.display_name.casefold())

        return tuple(sorted(objects, key=_sort_key))

    def _refresh_empty_state(self) -> None:
        if not self._has_any_active_filter():
            self._show_empty_prompt()
            return
        if self._browse_callback is None:
            self._results = ()
            self._raw_results = ()
            self._raw_results_source = ""
            self._applied_query = ""
            self._results_list.clear()
            if self._imaged_only and self._use_object_filter:
                self._status_label.setText(
                    "Type to search imaged objects within the active Objects filter."
                )
            elif self._imaged_only:
                self._status_label.setText(
                    "Type to search imaged objects, or turn off “Imaged only” to search all catalogs."
                )
            else:
                self._status_label.setText(
                    "Type to search within the active Objects filter, or turn off the filter chip to search all catalogs."
                )
            self._fit_results(0)
            return

        candidates = self._get_browse_objects()
        matched = filter_sky_atlas_search_results(
            candidates,
            enabled_subtypes=self._effective_enabled_subtypes(),
            imaged_only=self._imaged_only,
            imaged_predicate=self._imaged_predicate,
        )
        sorted_matches = self._sort_browse_objects(matched)
        total_count = len(sorted_matches)
        displayed = sorted_matches[:_MAX_BROWSE_RESULTS]
        self._applied_query = ""
        self._raw_results = candidates
        self._raw_results_source = "browse"
        self._results = displayed
        self._results_list.clear()
        if not displayed:
            if self._imaged_only and self._use_object_filter:
                self._status_label.setText(
                    "No imaged objects match the active filter — turn off a filter chip to browse all catalogs."
                )
            elif self._imaged_only:
                self._status_label.setText(
                    "No imaged objects are available — turn off “Imaged only” to search all catalogs."
                )
            else:
                self._status_label.setText(
                    "No objects match the active filter — turn off the filter chip to search all catalogs."
                )
            self._fit_results(0)
            return
        self._populate_results_list(displayed)
        self._fit_results(len(displayed), total_count=total_count)

    def _populate_results_list(self, objects: tuple[SkyAtlasObject, ...]) -> None:
        for sky_object in objects:
            item = QListWidgetItem(self._format_result_text(sky_object))
            item.setData(Qt.ItemDataRole.UserRole, sky_object)
            self._results_list.addItem(item)
        if objects:
            self._results_list.setCurrentRow(0)

    def selected_object(self) -> SkyAtlasObject | None:
        item = self._results_list.currentItem()
        if item is None:
            return self._results[0] if self._results else None
        payload = item.data(Qt.ItemDataRole.UserRole)
        return payload if isinstance(payload, SkyAtlasObject) else None

    def set_query(self, query: str) -> None:
        self._hash_button.setEnabled(bool(query.strip()))
        self._debounce.stop()
        self._search_input.blockSignals(True)
        self._search_input.setText(query)
        self._search_input.blockSignals(False)
        stripped = str(query or "").strip()
        self._search_token += 1
        if not stripped:
            self._refresh_empty_state()
            return
        self._apply_results(stripped, tuple(self._search_callback(stripped)), source="search")

    def center_on_widget(self, widget: QWidget) -> None:
        frame = widget.window().frameGeometry()
        top_left = frame.center() - self.rect().center()
        self.move(top_left)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        parent = self.parentWidget()
        if parent is not None:
            self.center_on_widget(parent)
        self._search_input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        self._search_input.selectAll()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up) and self._search_input.hasFocus():
            if self._results_list.count() > 0:
                self._results_list.setFocus(Qt.FocusReason.TabFocusReason)
                if self._results_list.currentRow() < 0:
                    self._results_list.setCurrentRow(0)
            return
        super().keyPressEvent(event)

    def _show_empty_prompt(self) -> None:
        self._results = ()
        self._raw_results = ()
        self._raw_results_source = ""
        self._applied_query = ""
        self._results_list.clear()
        self._status_label.setText("Search includes all catalogs, even hidden layers.")
        self._fit_results(0)

    def _on_query_changed(self, query: str) -> None:
        stripped = str(query or "").strip()
        self._hash_button.setEnabled(bool(stripped))
        self._debounce.stop()
        if not stripped:
            self._search_token += 1
            self._refresh_empty_state()
            return
        self._results = ()
        self._raw_results = ()
        self._raw_results_source = ""
        self._applied_query = ""
        self._results_list.clear()
        self._status_label.setText("Searching…")
        self._fit_results(0)
        self._debounce.start()

    def _dispatch_search(self, *, online: bool = False) -> None:
        self._debounce.stop()
        query = str(self._search_input.text() or "").strip()
        if not query:
            self._refresh_empty_state()
            return
        self._search_token += 1
        token = self._search_token
        callback = search_hash_pn_online if online else self._search_callback
        if online:
            self._online_tokens.add(token)
            self._results = ()
            self._raw_results = ()
            self._raw_results_source = "online"
            self._applied_query = query
            self._results_list.clear()
            self._hash_button.setEnabled(False)
            self._status_label.setText("Searching HASH PN online…")
            self._fit_results(0)
        bridge = self._bridge

        def _run() -> None:
            try:
                results = tuple(callback(query))
            except Exception as exc:
                results = str(exc) if online else ()
            try:
                bridge.completed.emit(token, query, results)
            except RuntimeError:
                pass  # The search window closed during the request.

        self._executor.submit(_run)

    def _on_search_completed(self, token: int, query: str, results: object) -> None:
        is_online = token in self._online_tokens
        self._online_tokens.discard(token)
        if token != self._search_token:
            return
        if str(query or "").strip() != str(self._search_input.text() or "").strip():
            return
        self._hash_button.setEnabled(bool(query))
        if isinstance(results, str):
            self._status_label.setText(results)
            self._fit_results(0)
            return
        payload = results if isinstance(results, tuple) else ()
        self._apply_results(str(query), payload, source="online" if is_online else "search")

    def _no_match_message(self, query: str) -> str:
        if self._imaged_only and self._use_object_filter:
            return f"No imaged objects match “{query}” under the active filter — turn off filter chips to search all catalogs."
        if self._imaged_only:
            return f"No imaged objects match “{query}” — turn off “Imaged only” to search all catalogs."
        if self._use_object_filter:
            label = self._use_object_filter_button.text()
            return f"No objects match “{query}” under the active filter — turn off “{label}” to search all catalogs."
        return f"No objects match “{query}”."

    def _apply_results(self, query: str, results: tuple[SkyAtlasObject, ...], *, source: str = "search") -> None:
        self._applied_query = str(query or "").strip()
        self._raw_results = tuple(results)
        self._raw_results_source = source
        if source == "online":
            filtered = self._raw_results
        else:
            filtered = filter_sky_atlas_search_results(
                self._raw_results,
                enabled_subtypes=self._effective_enabled_subtypes(),
                imaged_only=self._imaged_only,
                imaged_predicate=self._imaged_predicate,
            )
        self._results = filtered
        self._results_list.clear()
        if not self._results:
            self._status_label.setText(
                f"No objects match “{self._applied_query}”."
                if source == "online"
                else self._no_match_message(self._applied_query)
            )
            self._fit_results(0)
            return
        self._populate_results_list(self._results)
        self._fit_results(len(self._results))

    def _format_result_text(self, sky_object: SkyAtlasObject) -> str:
        title = format_sky_atlas_search_result_title(sky_object)
        details: list[str] = []
        catalog = sky_atlas_search_catalog_caption(sky_object)
        if catalog:
            details.append(catalog)
        if sky_object.magnitude is not None:
            details.append(f"{float(sky_object.magnitude):.2f} mag")
        constellation = str(sky_object.constellation or "").strip()
        if constellation:
            details.append(constellation)
        if not details:
            return title
        return f"{title}\n{' · '.join(details)}"

    def _accept_item(self, item: QListWidgetItem | None = None) -> None:
        payload = None if item is None else item.data(Qt.ItemDataRole.UserRole)
        sky_object = payload if isinstance(payload, SkyAtlasObject) else self.selected_object()
        if sky_object is None:
            return
        self.objectChosen.emit(sky_object)
        self.accept()

    def _accept_current(self) -> None:
        query = str(self._search_input.text() or "").strip()
        if query and self._applied_query != query:
            self._debounce.stop()
            self._search_token += 1
            try:
                self._apply_results(query, tuple(self._search_callback(query)))
            except Exception:
                self._apply_results(query, ())
        self._accept_item(self._results_list.currentItem())

    def done(self, result: int) -> None:  # type: ignore[override]
        self._debounce.stop()
        self._search_token += 1
        super().done(result)
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            self._executor.shutdown(wait=False)
