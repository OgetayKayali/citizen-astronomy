"""Frame transport and marker picker for reviewing transient candidates."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMenu, QPushButton, QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from photometry_app.core.target_markers import (
    TARGET_FIELD_MARKER_NONE, TARGET_FIELD_MARKER_STYLE_LABELS, TARGET_FIELD_MARKER_STYLES,
)

MARKER_COLORS = (
    ("Red", "#ef4444"), ("Amber", "#f59e0b"), ("Green", "#4ade80"),
    ("Cyan", "#22d3ee"), ("Magenta", "#e879f9"), ("White", "#ffffff"),
)
_ICON = 20


def _canvas(size: int) -> tuple[QPixmap, QPainter]:
    # Draw at 3x so the shapes stay sharp on scaled displays.
    pixmap = QPixmap(size*3, size*3)
    pixmap.setDevicePixelRatio(3)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    return pixmap, painter


def _transport_pixmap(kind: str, color: str) -> QPixmap:
    pixmap, p = _canvas(_ICON)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    if kind == "pause":
        p.drawRoundedRect(QRectF(5, 4, 3.6, 12), 1, 1)
        p.drawRoundedRect(QRectF(11.4, 4, 3.6, 12), 1, 1)
    elif kind == "play":
        p.drawPolygon(QPolygonF([QPointF(6, 3.5), QPointF(16, 10), QPointF(6, 16.5)]))
    else:
        if kind == "previous":
            p.translate(_ICON, 0)
            p.scale(-1, 1)
        p.drawPolygon(QPolygonF([QPointF(4.5, 4), QPointF(13, 10), QPointF(4.5, 16)]))
        p.drawRoundedRect(QRectF(13.4, 4, 2.4, 12), 1, 1)
    p.end()
    return pixmap


def transport_icon(kind: str, color: str, disabled: str, checked: str | None = None) -> QIcon:
    """A play icon turns into pause in the checked color while its button is checked."""
    icon = QIcon()
    icon.addPixmap(_transport_pixmap(kind, color), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_transport_pixmap(kind, disabled), QIcon.Mode.Disabled, QIcon.State.Off)
    if checked is not None:
        icon.addPixmap(_transport_pixmap("pause", checked), QIcon.Mode.Normal, QIcon.State.On)
    return icon


def _marker_icon(style: str, color: str) -> QIcon:
    size = 34
    pixmap, p = _canvas(size)
    c = size/2
    if style != TARGET_FIELD_MARKER_NONE:
        # A faint star shows how much of the source each shape leaves clear.
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color).lighter(150))
        p.drawEllipse(QPointF(c, c), 1.8, 1.8)
    p.setPen(QPen(QColor(color), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
    p.setBrush(Qt.BrushStyle.NoBrush)

    def line(x0, y0, x1, y1):
        p.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    if style == "target":
        p.drawRect(QRectF(c-7, c-7, 14, 14))
        for sign in (-1, 1):
            line(c+sign*10, c, c+sign*16, c)
            line(c, c+sign*10, c, c+sign*16)
    elif style == "circle":
        p.drawEllipse(QPointF(c, c), 10, 10)
    elif style == "brackets":
        for sx in (-1, 1):
            for sy in (-1, 1):
                line(c+sx*10, c+sy*10, c+sx*4, c+sy*10)
                line(c+sx*10, c+sy*10, c+sx*10, c+sy*4)
    elif style == "crosshair":
        for sign in (-1, 1):
            line(c+sign*5, c, c+sign*14, c)
            line(c, c+sign*5, c, c+sign*14)
    elif style == "pointer":
        line(1, c, c-6, c)
        line(c, 1, c, c-6)
    else:
        p.setOpacity(.55)
        p.drawEllipse(QPointF(c, c), 9, 9)
        line(c-6.4, c+6.4, c+6.4, c-6.4)
    p.end()
    return QIcon(pixmap)


def _color_icon(color: str, selected: bool, ink: str) -> QIcon:
    pixmap, p = _canvas(_ICON)
    p.setPen(QPen(QColor(ink), 1.6) if selected else Qt.PenStyle.NoPen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(10, 10), 9, 9)
    edge = QColor(ink)
    edge.setAlpha(90)
    p.setPen(QPen(edge, .7))
    p.setBrush(QColor(color))
    p.drawEllipse(QPointF(10, 10), 6.2, 6.2)
    p.end()
    return QIcon(pixmap)


class MarkerPanel(QWidget):
    """Choose the shape, color and weight of the candidate marker."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.style = "target"
        self.color = "#ef4444"
        self._ink = "#f5f5f5"
        self._shapes = QButtonGroup(self)
        shapes = QGridLayout()
        shapes.setSpacing(4)
        for index, style in enumerate((*TARGET_FIELD_MARKER_STYLES[1:], TARGET_FIELD_MARKER_NONE)):
            button = QToolButton()
            button.setCheckable(True)
            button.setText(TARGET_FIELD_MARKER_STYLE_LABELS[style])
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(34, 34))
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setProperty("markerStyle", style)
            self._shapes.addButton(button)
            shapes.addWidget(button, index//3, index % 3)
        self._shapes.buttonClicked.connect(self._pick_shape)

        colors = QHBoxLayout()
        colors.setSpacing(2)
        self._swatches: list[tuple[QToolButton, str]] = []
        for name, value in MARKER_COLORS:
            swatch = QToolButton()
            swatch.setAutoRaise(True)
            swatch.setIconSize(QSize(_ICON, _ICON))
            swatch.setToolTip(name)
            swatch.setAccessibleName(f"{name} marker")
            swatch.clicked.connect(lambda _checked=False, value=value: self._pick_color(value))
            self._swatches.append((swatch, value))
            colors.addWidget(swatch)
        self.custom = QPushButton("Custom…")
        self.custom.clicked.connect(self._pick_custom)
        colors.addWidget(self.custom)
        colors.addStretch(1)

        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(.5, 8)
        self.width_spin.setSingleStep(.5)
        self.width_spin.setDecimals(1)
        self.width_spin.setSuffix(" px")
        self.width_spin.setAccessibleName("Marker thickness")
        self.width_spin.valueChanged.connect(self.changed)
        self.labels = QCheckBox("Show candidate names")
        self.labels.toggled.connect(self.changed)

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.addWidget(QLabel("Color"), 0, 0)
        form.addLayout(colors, 0, 1)
        form.addWidget(QLabel("Thickness"), 1, 0)
        form.addWidget(self.width_spin, 1, 1, Qt.AlignmentFlag.AlignLeft)
        form.addWidget(self.labels, 2, 0, 1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)
        layout.addLayout(shapes)
        layout.addLayout(form)
        self.set_values("target", self.color, 2., True)

    def set_values(self, style: str, color: str, width: float, labels: bool) -> None:
        self.style, self.color = style, color.lower()
        for widget, value in ((self.width_spin, width), (self.labels, labels)):
            widget.blockSignals(True)
            widget.setValue(value) if widget is self.width_spin else widget.setChecked(value)
            widget.blockSignals(False)
        self._refresh()

    def set_ink(self, ink: str) -> None:
        self._ink = ink
        self._refresh()

    def _refresh(self) -> None:
        for button in self._shapes.buttons():
            style = button.property("markerStyle")
            button.setIcon(_marker_icon(style, self._ink if style == TARGET_FIELD_MARKER_NONE else self.color))
            button.setChecked(style == self.style)
        for swatch, value in self._swatches:
            swatch.setIcon(_color_icon(value, value == self.color, self._ink))
        listed = any(value == self.color for _swatch, value in self._swatches)
        self.custom.setIcon(QIcon() if listed else _color_icon(self.color, True, self._ink))

    def _pick_shape(self, button) -> None:
        self.style = button.property("markerStyle")
        self.changed.emit()

    def _pick_color(self, value: str) -> None:
        self.color = value.lower()
        self._refresh()
        self.changed.emit()

    def _pick_custom(self) -> None:
        color = QColorDialog.getColor(QColor(self.color), self.window(), "Marker color")
        if color.isValid():
            self._pick_color(color.name())


class ElidedLabel(QLabel):
    """Keep the full text while painting only what fits."""

    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, rect.width())
        p.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class FrameBar(QWidget):
    """Step through exposures, jump to one, and choose which ones blink.

    Previous, Next and Blink follow the checked frames. The slider and the
    list reach every frame.
    """

    frame_selected = Signal(object)
    blink_frames_changed = Signal()

    def __init__(self, blink_button: QPushButton, speed_combo: QComboBox):
        super().__init__()
        self._paths: tuple[Path, ...] = ()
        self._index = -1
        self._syncing = False
        self._toggled = False
        self.blink_button = blink_button
        self.previous = QPushButton()
        self.previous.setAccessibleName("Previous frame")
        self.previous.setToolTip("Previous frame. With the image selected, press the left arrow key.")
        self.next = QPushButton()
        self.next.setAccessibleName("Next frame")
        self.next.setToolTip("Next frame. With the image selected, press the right arrow key.")
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        for button in (self.previous, blink_button, self.next):
            button.setIconSize(QSize(_ICON, _ICON))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Frame")
        self.slider.setToolTip("Drag to move through the frames in time order.")
        self.slider.setPageStep(1)
        self.slider.setMinimumWidth(60)
        self.slider.valueChanged.connect(self._slide)

        self.list = QListWidget()
        self.list.setAccessibleName("Frames")
        self.list.itemPressed.connect(self._press)
        self.list.itemChanged.connect(self._toggle)
        self.list.itemClicked.connect(self._click)
        self.list.itemActivated.connect(self._show_item)
        self.check_all = QPushButton("Check all")
        self.check_all.clicked.connect(lambda: self._check_every(True))
        self.clear_checks = QPushButton("Clear")
        self.clear_checks.clicked.connect(lambda: self._check_every(False))
        popup = QWidget()
        popup_layout = QVBoxLayout(popup)
        popup_layout.setContentsMargins(10, 10, 10, 10)
        popup_layout.setSpacing(8)
        popup_layout.addWidget(QLabel("Click a frame to show it. Check at least two to blink."))
        popup_layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.check_all)
        buttons.addWidget(self.clear_checks)
        buttons.addStretch(1)
        popup_layout.addLayout(buttons)
        self.picker = QPushButton()
        self.picker.setToolTip("Choose the frame to show and the frames to blink.")
        self.menu = QMenu(self.picker)
        action = QWidgetAction(self.menu)
        action.setDefaultWidget(popup)
        self.menu.addAction(action)
        self.menu.aboutToShow.connect(self._fit_list)
        self.picker.setMenu(self.menu)
        self.name = ElidedLabel()
        self.time = QLabel()
        self.time.hide()

        transport = QHBoxLayout()
        transport.setSpacing(6)
        transport.addWidget(self.previous)
        transport.addWidget(blink_button)
        transport.addWidget(self.next)
        transport.addWidget(self.slider, 1)
        transport.addWidget(speed_combo)
        details = QHBoxLayout()
        details.setSpacing(10)
        details.addWidget(self.picker)
        details.addWidget(self.name, 1)
        details.addWidget(self.time)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(transport)
        layout.addLayout(details)
        self._sync()

    @property
    def paths(self) -> tuple[Path, ...]:
        return self._paths

    def set_frames(self, paths: Sequence[Path], labels: Sequence[str]) -> None:
        """Replace the list. The same images keep their checks across candidates."""
        paths = tuple(paths)
        texts = [f"{i}.  {label}" for i, label in enumerate(labels, 1)]
        if paths == self._paths and texts == [self.list.item(i).text() for i in range(self.list.count())]:
            return
        unchecked = set(self._paths)-set(self.checked_paths()) if paths == self._paths else set()
        current = self._paths[self._index] if self._index >= 0 else None
        self._syncing = True
        self._paths = paths
        self.list.clear()
        for path, text in zip(paths, texts, strict=True):
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if path in unchecked else Qt.CheckState.Checked)
            item.setToolTip(str(path))
            self.list.addItem(item)
        self.slider.setRange(0, max(0, len(paths)-1))
        self._syncing = False
        self.set_current(current)

    def set_current(self, path: Path | None) -> None:
        self._index = self._paths.index(path) if path in self._paths else -1
        self._syncing = True
        self.list.setCurrentRow(self._index)
        self.slider.setValue(max(0, self._index))
        self._syncing = False
        self._sync()

    def checked_paths(self) -> list[Path]:
        return [path for i, path in enumerate(self._paths) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def neighbor(self, delta: int) -> Path | None:
        """Return the adjacent checked frame, wrapping at the ends."""
        if not self._paths:
            return None
        checked = set(self.checked_paths())
        order = [i for i, path in enumerate(self._paths) if len(checked) < 2 or path in checked]
        if delta > 0:
            index = next((i for i in order if i > self._index), order[0])
        else:
            index = next((i for i in reversed(order) if i < self._index), order[-1])
        return self._paths[index]

    def step(self, delta: int) -> None:
        path = self.neighbor(delta)
        if path is not None and len(self._paths) > 1:
            self.frame_selected.emit(path)

    def set_icon_colors(self, ink: str, disabled: str, checked: str) -> None:
        self.previous.setIcon(transport_icon("previous", ink, disabled))
        self.next.setIcon(transport_icon("next", ink, disabled))
        self.blink_button.setIcon(transport_icon("play", ink, disabled, checked))

    def _sync(self) -> None:
        total, checked = len(self._paths), len(self.checked_paths())
        for widget in (self.previous, self.next, self.slider):
            widget.setEnabled(total > 1)
        self.picker.setEnabled(total > 0)
        position = str(self._index+1) if self._index >= 0 else "–"
        text = f"Frame {position} of {total}" if total else "No frames"
        self.picker.setText(text + (f"  ·  {checked} to blink" if checked < total else "") + "  ▾")

    def _fit_list(self) -> None:
        rows = min(12, max(3, self.list.count()))
        row_height = max(self.list.sizeHintForRow(0), self.fontMetrics().height()+6)
        self.list.setFixedHeight(rows*row_height + 2*self.list.frameWidth() + 4)
        self.list.setMinimumWidth(min(620, max(340, self.list.sizeHintForColumn(0)+40)))
        self.list.scrollToItem(self.list.currentItem())

    def _slide(self, index: int) -> None:
        if not self._syncing and 0 <= index < len(self._paths):
            self.frame_selected.emit(self._paths[index])

    def _press(self, _item) -> None:
        self._toggled = False

    def _toggle(self, _item) -> None:
        # A click on the checkbox reports the change before the click itself.
        if not self._syncing:
            self._toggled = True
            self._sync()
            self.blink_frames_changed.emit()

    def _click(self, item) -> None:
        if self._toggled:
            self._toggled = False
            self.set_current(self._paths[self._index] if self._index >= 0 else None)
        else:
            self._show_item(item)

    def _show_item(self, item) -> None:
        self.frame_selected.emit(self._paths[self.list.row(item)])

    def _check_every(self, checked: bool) -> None:
        self._syncing = True
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._syncing = False
        self._sync()
        self.blink_frames_changed.emit()
