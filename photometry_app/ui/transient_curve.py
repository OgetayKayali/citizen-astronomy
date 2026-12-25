"""Review the full forced light curve alongside the current source image."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QToolTip, QVBoxLayout, QWidget

from photometry_app.core.transient import TransientCandidate, TransientMeasurement


def _measurement_text(m: TransientMeasurement) -> str:
    stamp = m.observation_time.strftime("%Y-%m-%d %H:%M:%S UTC") if m.observation_time else m.source_path.name
    return f"{stamp}    {m.flux:,.5g} ± {m.flux_uncertainty:,.3g}"


def _axis(points: tuple[TransientMeasurement, ...]) -> tuple[list[float], str]:
    times = [m.observation_time for m in points]
    if all(times) and times[-1] > times[0]:
        seconds = [(t - times[0]).total_seconds() for t in times]
        divisor, unit = next((n, name) for n, name in (
            (86400, "days"), (3600, "hours"), (60, "minutes"), (1, "seconds"),
        ) if seconds[-1] >= n or n == 1)
        return [s / divisor for s in seconds], f"Elapsed {unit}"
    return list(range(1, len(points)+1)), "Frame"


class _FluxPlot(QWidget):
    selected = Signal(object)

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Relative flux. Select an observation with the left and right arrow keys.")
        self.setMinimumHeight(80)
        self.points: tuple[TransientMeasurement, ...] = ()
        self.positions: list[QPointF] = []
        self.current = -1
        self.ink = self.palette().text().color()
        self.accent = self.palette().highlight().color()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(self.ink)
        self.positions = []
        if not self.points:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a candidate to inspect its light curve.")
            return
        xs, label = _axis(self.points)
        lo = min(m.flux-m.flux_uncertainty for m in self.points)
        hi = max(m.flux+m.flux_uncertainty for m in self.points)
        span = max(1e-12, hi-lo)
        height = painter.fontMetrics().height()
        left = max(painter.fontMetrics().horizontalAdvance(f"{v:.3g}") for v in (lo, hi, (lo+hi)/2)) + 15
        area = QRectF(left, 10, max(1, self.width()-left-24), max(1, self.height()-height-26))
        grid = QColor(self.ink)
        grid.setAlpha(45)
        center = Qt.AlignmentFlag.AlignCenter
        for fraction in ((0, .5, 1) if area.height() >= 3*height else (0, 1)):
            y = area.bottom() - fraction*area.height()
            painter.setPen(grid)
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(self.ink)
            painter.drawText(QRectF(0, y-height/2, left-10, height), Qt.AlignmentFlag.AlignRight |
                             Qt.AlignmentFlag.AlignVCenter, f"{lo+fraction*span:.3g}")
        if lo < 0 < hi:
            zero = area.bottom() + lo*area.height()/span
            painter.setPen(QPen(self.ink, 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(area.left(), zero), QPointF(area.right(), zero))
        painter.setPen(self.ink)
        for x, value in ((area.left(), xs[0]), (area.right(), xs[-1])):
            painter.drawText(QRectF(x-24, area.bottom()+6, 48, height), center, f"{value:.3g}")
        if area.width() > 170:
            painter.drawText(QRectF(area.left(), area.bottom()+6, area.width(), height), center, label)
        for x, m in zip(xs, self.points, strict=True):
            point = QPointF(area.left()+(x-xs[0])*area.width()/max(1e-12, xs[-1]-xs[0]),
                            area.bottom()-(m.flux-lo)*area.height()/span)
            self.positions.append(point)
            err = QPointF(0, m.flux_uncertainty*area.height()/span)
            cap = QPointF(3, 0)
            painter.setPen(QPen(self.ink, 1.3))
            painter.drawLine(point-err, point+err)
            for end in (point-err, point+err):
                painter.drawLine(end-cap, end+cap)
            painter.setBrush(self.ink)
            painter.drawEllipse(point, 3, 3)
        if self.current >= 0:
            p = self.positions[self.current]
            painter.setPen(QPen(self.accent, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(p, 7, 7)
        if self.hasFocus():
            painter.setPen(QPen(self.accent, 1, Qt.PenStyle.DotLine))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _nearest(self, pos):
        if not self.positions:
            return None
        index = min(range(len(self.positions)), key=lambda i: (self.positions[i]-pos).manhattanLength())
        return index if (self.positions[index]-pos).manhattanLength() <= 22 else None

    def mouseMoveEvent(self, event):
        index = self._nearest(event.position())
        if index is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            QToolTip.showText(event.globalPosition().toPoint(), _measurement_text(self.points[index]), self)
        else:
            self.unsetCursor()
            QToolTip.hideText()

    def mousePressEvent(self, event):
        index = self._nearest(event.position())
        if event.button() == Qt.MouseButton.LeftButton and index is not None:
            self.selected.emit(self.points[index].source_path)
        else:
            super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if self.points and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            delta = 1 if event.key() == Qt.Key.Key_Right else -1
            self.selected.emit(self.points[(self.current+delta) % len(self.points)].source_path)
        else:
            super().keyPressEvent(event)


class TransientCurvePanel(QWidget):
    frame_selected = Signal(object)

    def __init__(self):
        super().__init__()
        self.plot = _FluxPlot()
        self.plot.selected.connect(self.frame_selected)
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setMinimumWidth(0)
        self.heading = QLabel("Relative flux  ± 1σ")
        self.heading.setToolTip("PSF flux on the reference frame's scale. Click a point or use the arrow keys to review its image.")
        self.faint = QPushButton("Faintest")
        self.bright = QPushButton("Brightest")
        self.faint.clicked.connect(lambda: self._jump(min))
        self.bright.clicked.connect(lambda: self._jump(max))
        controls = QHBoxLayout()
        controls.addWidget(self.heading)
        controls.addStretch(1)
        controls.addWidget(self.faint)
        controls.addWidget(self.bright)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(4)
        layout.addLayout(controls)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.readout)
        self.show_candidate(None, None)

    def set_colors(self, ink: str, accent: str):
        self.plot.ink, self.plot.accent = QColor(ink), QColor(accent)
        self.plot.update()

    def _jump(self, choose):
        if self.plot.points:
            self.frame_selected.emit(choose(self.plot.points, key=lambda m: m.flux).source_path)

    def show_candidate(self, candidate: TransientCandidate | None, path: Path | None):
        self.plot.points = candidate.measurements if candidate else ()
        self.plot.positions = []
        for button in (self.faint, self.bright):
            button.setEnabled(bool(self.plot.points))
        self.show_frame(path)

    def show_frame(self, path: Path | None):
        self.plot.current = next((i for i, m in enumerate(self.plot.points) if m.source_path == path), -1)
        if self.plot.current >= 0:
            index = self.plot.current
            measurement = self.plot.points[index]
            self.readout.setText(f"{index+1}/{len(self.plot.points)}    {_measurement_text(measurement)}")
            self.readout.setToolTip(str(measurement.source_path))
        else:
            self.readout.setText("Click a point to view its image." if self.plot.points else "")
            self.readout.setToolTip("")
        self.plot.update()
