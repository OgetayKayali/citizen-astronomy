"""Labeled commands for the Sky Atlas overlay."""

from functools import lru_cache

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget


# Each illustration uses the same 24-unit grid. The accent picks out the part
# of the instrument or sky symbol that distinguishes its function.
_GLYPHS = {
    "search": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/><path class="accent" d="m9.5 7 .8 2.1 2.2.8-2.2.8-.8 2.1-.8-2.1-2.1-.8 2.1-.8Z"/>',
    "datetime": '<rect x="3" y="5.5" width="17.5" height="15" rx="3"/><path d="M7.5 3v5m9-5v5M3.5 10.5H20"/><path class="accent" d="M7.5 14.5h2m3 2.5h3"/>',
    "time-play": '<path class="solid" d="M7 4.8q0-1 1-.4l12 7q1 .6 0 1.2l-12 7q-1 .6-1-.4Z"/>',
    "time-play-backward": '<path class="solid" d="M17 4.8q0-1-1-.4l-12 7q-1 .6 0 1.2l12 7q1 .6 1-.4Z"/>',
    "time-pause": '<rect class="solid" x="6" y="4" width="4" height="16" rx="1.5"/><rect class="solid" x="14" y="4" width="4" height="16" rx="1.5"/>',
    "time-reverse": '<path d="m12 6-7 6 7 6"/><path class="accent" d="m19 6-7 6 7 6"/>',
    "time-forward": '<path d="m5 6 7 6-7 6"/><path class="accent" d="m12 6 7 6-7 6"/>',
    "location": '<path d="M18.6 9c0 4.3-6.6 10.6-6.6 10.6S5.4 13.3 5.4 9A6.6 6.6 0 0 1 18.6 9Z"/><circle class="accent" cx="12" cy="9" r="2.2"/><path class="accent" d="M7.4 20.3q4.6 2 9.2 0"/>',
    "equatorial-grid": '<g transform="rotate(-28 12 12)"><circle cx="12" cy="12" r="8.2"/><ellipse cx="12" cy="12" rx="4" ry="8.2"/><path class="accent" d="M2.1 12h19.8M12 1.8v2m0 16.4v2"/></g>',
    "altaz-grid": '<path d="M3.2 17a8.8 8.8 0 1 1 17.6 0M7.5 17q0-5.8 4.5-8.8 4.5 3 4.5 8.8M5 12.3q7 3 14 0"/><path class="accent" d="M2 18h20m-10 0v2.5"/>',
    "constellation": '<path d="m3.3 7.8 4.4-.9 3.6 3.5 4.1 1.1 4.6-2.2-1.3 6.2-4.6.8-2.8-5.9"/><g class="solid"><circle cx="3.3" cy="7.8" r="1.5"/><circle cx="7.7" cy="6.9" r="1.35"/><circle cx="11.3" cy="10.4" r="1.5"/><circle cx="15.4" cy="11.5" r="1.4"/><circle cx="20" cy="9.3" r="1.65"/><circle cx="18.7" cy="15.5" r="1.5"/><circle cx="14.1" cy="16.3" r="1.5"/></g>',
    "ground": '<path class="accent" d="M14 10a3.7 3.7 0 0 0 5.2-5.1A4 4 0 0 1 14 10Z"/><path d="m2 18 6.5-9 5 6.5 2.4-3.1 6.1 6.9H2m4.2-7 2.3 1 1.6-1"/>',
    "atmosphere": '<path d="M2 19q10-8 20 0"/><path class="accent" d="M3 14.5q9-7 18 0M5 9.7q7-5 14 0"/><circle class="solid" cx="16" cy="3.5" r="1"/>',
    "mosaic": '<path d="m2.5 8.5 9.5-5 9.5 5-9.5 5Z"/><path class="accent" d="m2.8 12.7 9.2 4.9 9.2-4.9"/><path d="m2.8 16.8 9.2 4.9 9.2-4.9"/>',
    "gear": '<path d="M2.5 5.2q5.2-1.8 9.5 1.2 4.3-3 9.5-1.2v14q-5.4-1.6-9.5 1.1-4.1-2.7-9.5-1.1Zm9.5 1.2v13.9"/><path class="accent" d="m6.8 8.2.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8Zm8.3 2 3.2-.6m-3.2 4.2 3.2-.6"/>',
    "options": '<path d="M3.5 6h4m4.5 0h8.5m-17 6H14m4.5 0h2m-17 6h2m4.5 0h10.5"/><g class="accent"><circle cx="9.7" cy="6" r="2.2"/><circle cx="16.2" cy="12" r="2.2"/><circle cx="7.7" cy="18" r="2.2"/></g>',
    "fullscreen": '<path d="M14.3 3.8h5.9v5.9m0-5.9-6.4 6.4M9.7 20.2H3.8v-5.9m0 5.9 6.4-6.4"/>',
    "fullscreen-exit": '<path d="M20.2 3.8 14 10m0-5.8V10h5.8M3.8 20.2 10 14m0 5.8V14H4.2"/>',
    "track": '<circle cx="12" cy="12" r="6.8"/><path class="accent" d="M12 2.4v3.4M12 18.2v3.4M2.4 12h3.4M18.2 12h3.4"/><circle class="solid" cx="12" cy="12" r="2.1"/>',
    "objects": '<path class="accent" d="M9.4 12.6c-.9-2.4 1-4.8 3.8-5 1.4-.1 2.7.4 3.5 1.2M9.4 12.6c.9 2.4-1 4.8-3.8 5-1.4.1-2.7-.4-3.5-1.2"/><circle class="solid" cx="9.4" cy="12.6" r="1.45"/><path d="M18.2 3.3l.75 2.05 2.05.75-2.05.75-.75 2.05-.75-2.05-2.05-.75 2.05-.75Z"/><circle cx="18.2" cy="16.8" r="2.7"/><circle class="solid" cx="18.2" cy="16.8" r="0.85"/>',
    "tonight": '<path d="M14.8 15.6A6.3 6.3 0 0 1 8.4 6.2a6.6 6.6 0 1 0 9.0 8.9 6.2 6.2 0 0 1-2.6.5Z"/><path class="accent" d="M16.8 3.6l.85 2.35 2.35.85-2.35.85-.85 2.35-.85-2.35-2.35-.85 2.35-.85Z"/><path class="accent" d="M19.2 12.6l.5 1.35 1.35.5-1.35.5-.5 1.35-.5-1.35-1.35-.5 1.35-.5Z"/>',
    "fov": '<path d="M4.2 8.8V5.8h3.4M19.8 8.8V5.8h-3.4M4.2 15.2v3h3.4M19.8 15.2v3h-3.4"/><rect class="accent" x="5.4" y="7" width="13.2" height="10" rx="1.2"/><path class="accent" d="M12 10.2v3.6M10.2 12h3.6"/>',
    "screenshot": '<path d="M3.6 8.2a2 2 0 0 1 2-2h2.2l1.4-2h5.6l1.4 2h2.2a2 2 0 0 1 2 2v9.6a2 2 0 0 1-2 2H5.6a2 2 0 0 1-2-2Z"/><circle class="accent" cx="12" cy="12.8" r="3.4"/><circle class="solid" cx="17.5" cy="9.2" r="0.9"/>',
}


@lru_cache(maxsize=len(_GLYPHS))
def dock_icon(kind: str) -> QIcon:
    accent = "#a4d7e7"
    if kind in ("equatorial-grid", "altaz-grid", "constellation", "ground", "atmosphere"):
        accent = "#c6b7ed"
    drawing = _GLYPHS[kind].replace('class="accent"', f'stroke="{accent}"')
    drawing = drawing.replace('class="solid"', f'fill="{accent}" stroke="none"')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" '
           f'stroke="#e3ebf5" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'
           f'{drawing}</g></svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode("ascii")))
    icon = QIcon()
    for scale in (1, 2, 3):
        pixmap = QPixmap(24 * scale, 24 * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        pixmap.setDevicePixelRatio(scale)
        icon.addPixmap(pixmap)
    return icon


class AtlasPlaybackControl(QFrame):
    """A single dock item with three independent keyboard and pointer targets."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("skyDockTransport")
        self.setAccessibleName("Time playback")
        self.backward = QToolButton(self)
        self.toggle = QToolButton(self)
        self.forward = QToolButton(self)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(0)
        for button, icon, name in (
            (self.backward, "time-reverse", "Decrease playback rate"),
            (self.toggle, "time-pause", "Pause time"),
            (self.forward, "time-forward", "Increase playback rate"),
        ):
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setIcon(dock_icon(icon))
            button.setIconSize(QSize(18, 18))
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedWidth(30)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            row.addWidget(button)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.toggle.setFixedWidth(max(58, self.toggle.fontMetrics().horizontalAdvance("−10 min/s") + 10))
        self.toggle.setCheckable(True)
        self.setFixedWidth(row.sizeHint().width())
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)


class SkyAtlasDock(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("skyViewBottomDock")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._buttons: tuple[QWidget, ...] = ()
        self._row_count = 1
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 3, 9, 6)
        layout.setSpacing(3)
        grip = QFrame(self)
        grip.setObjectName("skyDockGrip")
        grip.setFixedSize(34, 2)
        layout.addWidget(grip, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._grid = QGridLayout()
        self._grid.setSpacing(2)
        layout.addLayout(self._grid)
        self._dividers = (QFrame(self), QFrame(self))
        for divider in self._dividers:
            divider.setObjectName("skyDockDivider")
            divider.setFixedSize(1, 29)

    def set_commands(self, commands: tuple[tuple[QWidget, str], ...]) -> None:
        self._last_fit_key = None
        self._buttons = tuple(button for button, _ in commands)
        for button, label in commands:
            if isinstance(button, AtlasPlaybackControl):
                continue
            button.setText(label)
            button.setAccessibleName(button.toolTip())
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(23, 23))
            button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._arrange()

    def fit_width(self, available: int) -> None:
        if not self._buttons:
            return
        fit_key = (int(available), tuple((id(w), w.text() if hasattr(w, "text") else None) for w in self._buttons))
        if getattr(self, "_last_fit_key", None) == fit_key:
            return
        self._last_fit_key = fit_key
        self.ensurePolished()
        margins = self.layout().contentsMargins()
        usable = available - margins.left() - margins.right() - 4
        widths = {widget: max(widget.minimumWidth(), widget.sizeHint().width())
                  for widget in (*self._buttons, *self._dividers)}
        for count in (1, 2, 3):
            columns = {}
            for row in self._rows(count):
                for column, widget in enumerate(row):
                    columns[column] = max(columns.get(column, 0), widths[widget])
            if sum(columns.values()) + (len(columns) - 1) * self._grid.spacing() <= usable:
                break
        if count != self._row_count:
            self._row_count = count
            self._arrange()
        self.layout().activate()

    def _rows(self, count: int) -> tuple:
        observing, layers, view = self._buttons[:4], self._buttons[4:-4], self._buttons[-4:]
        first, second = self._dividers
        if count == 1:
            return (observing + (first,) + layers + (second,) + view,)
        if count == 2:
            return (observing + (first, view[-1]), layers + view[:-1])
        return observing, layers, view

    def _arrange(self) -> None:
        while self._grid.count():
            self._grid.takeAt(0)
        rows = self._rows(self._row_count)
        for divider in self._dividers:
            divider.setVisible(any(divider in row for row in rows))
        previous = None
        for row, widgets in enumerate(rows):
            for column, widget in enumerate(widgets):
                if widget in self._dividers:
                    self._grid.addWidget(widget, row, column, Qt.AlignmentFlag.AlignCenter)
                    continue
                self._grid.addWidget(widget, row, column, Qt.AlignmentFlag.AlignHCenter)
                targets = (widget.backward, widget.toggle, widget.forward) if isinstance(widget, AtlasPlaybackControl) else (widget,)
                for target in targets:
                    if previous is not None:
                        QWidget.setTabOrder(previous, target)
                    previous = target
        self.layout().invalidate()


class SkyAtlasSideToolbar(QWidget):
    """Collapsible right-side vertical toolbar for Sky Atlas tracking status and tools."""

    _BUTTON_WIDTH_PX = 74

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("skyViewRightToolbar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._buttons: tuple[QToolButton, ...] = ()
        outer = QHBoxLayout(self)
        outer.setContentsMargins(3, 8, 7, 8)
        outer.setSpacing(4)
        self._grip = QFrame(self)
        self._grip.setObjectName("skySideToolbarGrip")
        self._grip.setFixedSize(2, 34)
        outer.addWidget(self._grip, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._layout = QVBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        outer.addLayout(self._layout)

    def set_tracking_indicator(self, active: bool) -> None:
        self._grip.setProperty("tracking", bool(active))
        self._grip.style().unpolish(self._grip)
        self._grip.style().polish(self._grip)
        self._grip.update()

    def set_commands(self, commands: tuple[tuple[QToolButton, str], ...], *, divider_after: tuple[int, ...] = (0,)) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget.objectName() == "skySideToolbarDivider":
                widget.deleteLater()
        self._buttons = tuple(button for button, _ in commands)
        divider_indices = set(divider_after)
        previous: QToolButton | None = None
        for index, (button, label) in enumerate(commands):
            button.setText(label)
            if not button.accessibleName():
                button.setAccessibleName(button.toolTip() or label)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(22, 22))
            button.setFixedWidth(self._BUTTON_WIDTH_PX)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self._layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignHCenter)
            if previous is not None:
                QWidget.setTabOrder(previous, button)
            previous = button
            if index in divider_indices and index < len(commands) - 1:
                divider = QFrame(self)
                divider.setObjectName("skySideToolbarDivider")
                divider.setFixedSize(46, 1)
                self._layout.addWidget(divider, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._layout.invalidate()
        self.adjustSize()
