"""Small native illustrations and accessible progress graphics for Research Network."""
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QProgressBar, QWidget

from photometry_app.ui.research_progress import completed_batches

TEAL = "#7adfd2"
LILAC = "#acb6ff"
TRACK = "#30455f"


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
