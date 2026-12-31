"""Small native illustrations and accessible progress graphics for Research Network."""
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QWidget

from photometry_app.ui.research_progress import completed_batches

TEAL = "#7adfd2"
LILAC = "#acb6ff"
TRACK = "#30455f"
AMBER = "#ffd294"
MUTED = "#adbed1"


_NEED_PALETTE = {
    3: (AMBER, "rgba(255, 210, 148, 120)", "rgba(255, 210, 148, 22)"),
    2: ("#8cebd5", "rgba(140, 235, 213, 110)", "rgba(140, 235, 213, 18)"),
    1: (MUTED, "rgba(173, 190, 209, 75)", "rgba(173, 190, 209, 12)"),
}


class _SignalBars(QWidget):
    """Crisp 3-bar signal strength icon for campaign need levels."""

    def __init__(self, level: int, color: str):
        super().__init__()
        self._level = max(1, min(3, int(level)))
        self._color = QColor(color)
        self.setFixedSize(13, 11)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        heights = (4.0, 7.5, 11.0)
        for i, h in enumerate(heights):
            c = QColor(self._color)
            if i + 1 > self._level:
                c.setAlpha(64)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(i * 4.5, 11.0 - h, 3.0, h), 1.2, 1.2)
        p.end()


class NeedMeter(QFrame):
    """Compact pill badge with 3-bar signal meter showing live campaign need."""

    def __init__(self, level: int, label: str, reason: str = "", *, compact: bool = False):
        super().__init__()
        tier = max(1, min(3, int(level)))
        fg, border, bg = _NEED_PALETTE[tier]
        self.setObjectName("needMeter")
        self.setProperty("needLevel", tier)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"QFrame#needMeter {{background: {bg}; border: 1px solid {border}; border-radius: 8px;}}"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(6 if compact else 8, 2, 7 if compact else 9, 2)
        row.setSpacing(5)
        row.addWidget(_SignalBars(tier, fg), 0, Qt.AlignmentFlag.AlignVCenter)
        text = QLabel()
        text.setObjectName("needLabel")
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setText(label)
        weight = 600 if tier >= 2 else 500
        size = 11 if compact else 12
        text.setStyleSheet(
            f"QLabel#needLabel {{color: {fg}; font-size: {size}px; font-weight: {weight};"
            " background: transparent; border: none; padding: 0;}}"
        )
        row.addWidget(text, 0, Qt.AlignmentFlag.AlignVCenter)
        tip = reason.strip() if isinstance(reason, str) else ""
        if tip:
            self.setToolTip(tip)
            self.setAccessibleName(f"{label}. {tip}")
        else:
            self.setToolTip(label)
            self.setAccessibleName(label)


class SessionBar(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(10)
        self.counts = (0, 0, False)
        self.setAccessibleName("Session progress")

    def sync(self, completed, limit, running):
        self.setVisible(bool(limit))
        self.counts = completed, limit, running
        self.setAccessibleDescription(f"{completed} of {limit} batches submitted")
        self.update()

    def paintEvent(self, event):
        completed, total, running = self.counts
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        step = (self.width()+5) / max(total, 1)
        for i in range(total):
            current = i == completed and running
            p.setBrush(QColor(TEAL if i < completed else LILAC if current else TRACK))
            rect = QRectF(i*step, 0, step-5, self.height())
            p.drawRoundedRect(rect, 3, 3)
            if current:
                p.fillRect(rect, Qt.BrushStyle.BDiagPattern)
        p.end()


def _batch_cell(painter, rect, done, verified, total):
    """Verified batches are a subset of completed ones, never an extra segment."""
    clip = QPainterPath()
    clip.addRoundedRect(rect, 3, 3)
    painter.save()
    painter.setClipPath(clip)
    painter.fillRect(rect, QColor(TRACK))
    for count, color in ((done, LILAC), (verified, TEAL)):
        if total and count > 0:
            fill = QRectF(rect)
            fill.setWidth(rect.width() * min(count, total) / total)
            painter.fillRect(fill, QColor(color))
    painter.restore()


class BatchProgress(QProgressBar):
    def __init__(self, *, segmented=False):
        super().__init__()
        self.segmented = segmented
        self.done = self.total = self.verified = 0
        self.setAccessibleName("Completed batches")
        self.setTextVisible(False)
        self.setRange(0, 1000)

    def sync(self, campaign):
        self.total = campaign["units"]
        self.done = completed_batches(campaign)
        self.verified = campaign["verified"]
        self.setValue(1000 * self.done // self.total if self.total else 0)
        text = (f"{self.done:,} of {self.total:,} completed · {self.verified:,} verified"
                f" · {self.done-self.verified:,} awaiting verification")
        self.setAccessibleDescription(text)
        self.setToolTip(text)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.segmented and 0 < self.total <= 20:
            step = (self.width() + 5) / self.total
            for i in range(self.total):
                _batch_cell(painter, QRectF(i * step, 0, step - 5, self.height()),
                            self.done - i, self.verified - i, 1)
        else:
            _batch_cell(painter, QRectF(self.rect()), self.done, self.verified, self.total)
        painter.end()


class BatchMap(QWidget):
    """Each cell is one group of batches. Shade partial groups proportionally."""

    def __init__(self, name, completed, verified, total, group):
        super().__init__()
        self.completed, self.verified, self.total, self.group = completed, verified, total, group
        self.cells = math.ceil(total/group)
        self.setFixedHeight(max(1, math.ceil(self.cells / 30)) * 14)
        self.setAccessibleName(name)
        self.setAccessibleDescription(f"{completed} of {total} completed, {verified} verified")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        rows = max(1, math.ceil(self.cells / 30))
        width = self.width() / max(1, math.ceil(self.cells / rows))
        # Fill by columns so full rows together form a horizontal progress bar.
        for i in range(self.cells):
            col, row = divmod(i, rows)
            start = i*self.group
            rect = QRectF(col*width, row*14, width-3, 11)
            _batch_cell(p, rect, self.completed - start, self.verified - start, min(self.total-start, self.group))
        p.end()
