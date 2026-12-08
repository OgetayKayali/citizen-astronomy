from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QModelIndex, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QPainter, QPalette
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
from photometry_app.ui.sky_atlas_controls import ATLAS_SETTINGS_STYLE, panel_heading
from photometry_app.ui.sky_atlas_dock import dock_icon
from photometry_app.ui.sky_view_label_renderer import GpuMarkerDraw, MarkerShape, sky_marker_shape


class _SearchResultBridge(QObject):
    completed = Signal(int, str, object)


class _SkyResultDelegate(QStyledItemDelegate):
    """Keep the target name prominent and its catalog details on a second line."""

    def __init__(self, parent: QWidget, marker_colors: dict[str, str]) -> None:
        super().__init__(parent)
        self._marker_colors = marker_colors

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
        shape = sky_marker_shape(target.object_type)
        color = QColor(sky_atlas_marker_color(target, self._marker_colors))
        radius = 4 if shape == MarkerShape.CIRCLE else 10
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        GpuMarkerDraw(bounds.left() + 10, bounds.center().y(), radius, color, color, shape=shape).paint(painter)
        bounds.adjust(30, 0, 0, 0)
        font = QFont(option.font)
        metrics = QFontMetrics(font)
        height = metrics.height()
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        type_width = min(metrics.horizontalAdvance(target.object_type) + 4, bounds.width() // 3)
        painter.setPen(QColor("#a4cad5"))
        type_text = metrics.elidedText(target.object_type, Qt.TextElideMode.ElideRight, type_width)
        painter.drawText(QRect(bounds.right() - type_width + 1, bounds.top(), type_width, height), align, type_text)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        name_width = max(0, bounds.width() - type_width - 12)
        name = QFontMetrics(font).elidedText(target.display_name, Qt.TextElideMode.ElideRight, name_width)
        painter.setPen(QColor("#f2f7ff"))
        painter.drawText(QRect(bounds.left(), bounds.top(), name_width, height), align, name)
        painter.setFont(option.font)
        painter.setPen(QColor("#aec0ce"))
        painter.drawText(bounds.adjusted(0, height, 0, 0), align,
                         metrics.elidedText(details, Qt.TextElideMode.ElideRight, bounds.width()))
        painter.restore()


class SkyAtlasSearchDialog(QDialog):
    """Centered Sky Atlas search palette with ranked results from every catalog."""

    objectChosen = Signal(object)

    def __init__(
        self,
        search_callback: Callable[[str], tuple[SkyAtlasObject, ...]],
        *,
        parent: QWidget | None = None,
        marker_color_overrides: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self._search_callback = search_callback
        self._results: tuple[SkyAtlasObject, ...] = ()
        self._applied_query = ""
        self._search_token = 0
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

        self._status_label = QLabel()
        self._status_label.setObjectName("skyAtlasSearchStatus")
        self._status_label.setWordWrap(True)
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)

        self._results_list = QListWidget()
        self._results_list.setObjectName("skyAtlasSearchResults")
        marker_colors = SKY_ATLAS_MARKER_COLORS | (marker_color_overrides or {})
        self._results_list.setItemDelegate(_SkyResultDelegate(self._results_list, marker_colors))
        self._results_list.setAccessibleName("Matching sky objects")
        self._results_list.setUniformItemSizes(True)
        self._results_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._results_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results_list.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._apply_results_palette()
        self._results_list.itemActivated.connect(self._accept_item)
        self._results_list.itemClicked.connect(self._accept_item)

        hint = QLabel("↑ ↓  Select     Enter  Go to object")
        hint.setObjectName("skyAtlasSearchHint")
        self._keyboard_hint = hint
        layout.addWidget(self._search_input)
        layout.addWidget(self._status_label)
        layout.addWidget(self._results_list)
        footer = QHBoxLayout()
        footer.addWidget(hint)
        footer.addStretch(1)
        footer.addWidget(self._hash_button)
        layout.addLayout(footer)
        self.setStyleSheet(ATLAS_SETTINGS_STYLE + """
            QFrame#skyAtlasSearchShell { background: #101925; border: 1px solid #43596c; border-radius: 8px; }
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
        self._show_empty_prompt()
        self.setTabOrder(self._search_input, self._results_list)
        self.setTabOrder(self._results_list, self._hash_button)
        self.setTabOrder(self._hash_button, close_button)

    def _fit_results(self, count: int) -> None:
        self._results_list.setVisible(count > 0)
        self._status_label.setVisible(count == 0)
        self._count_label.setVisible(count > 0)
        self._keyboard_hint.setVisible(count > 0)
        if count:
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
            self._show_empty_prompt()
            return
        self._apply_results(stripped, tuple(self._search_callback(stripped)))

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
            self._show_empty_prompt()
            return
        self._results = ()
        self._applied_query = ""
        self._results_list.clear()
        self._status_label.setText("Searching…")
        self._fit_results(0)
        self._debounce.start()

    def _dispatch_search(self, *, online: bool = False) -> None:
        self._debounce.stop()
        query = str(self._search_input.text() or "").strip()
        if not query:
            self._show_empty_prompt()
            return
        self._search_token += 1
        token = self._search_token
        callback = search_hash_pn_online if online else self._search_callback
        if online:
            self._results = ()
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
        self._apply_results(str(query), payload)

    def _apply_results(self, query: str, results: tuple[SkyAtlasObject, ...]) -> None:
        self._applied_query = str(query or "").strip()
        self._results = tuple(results)
        self._results_list.clear()
        if not self._results:
            self._status_label.setText(f"No objects match “{self._applied_query}”.")
            self._fit_results(0)
            return
        count = len(self._results)
        for sky_object in self._results:
            item = QListWidgetItem(self._format_result_text(sky_object))
            item.setData(Qt.ItemDataRole.UserRole, sky_object)
            self._results_list.addItem(item)
        self._results_list.setCurrentRow(0)
        self._fit_results(count)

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
