"""Compact campaign, session and activity views shared by the Research Network tabs."""
from time import monotonic

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QTextBlockFormat, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QFrame, QHBoxLayout, QTextEdit, QVBoxLayout, QWidget

from photometry_app.ui.research_community import ResearchCard, _button, _label
from photometry_app.ui.research_progress import completed_batches, pace_hint, percent, session_estimate
from photometry_app.ui.research_visuals import BatchProgress, SessionBar


class CampaignSummary(ResearchCard):
    details = Signal(str)

    def __init__(self):
        super().__init__(lambda: self.details.emit(self.campaign))
        self.campaign = ""
        self.box.setContentsMargins(20, 17, 20, 17)
        self.box.setSpacing(13)
        self.setMaximumHeight(230)
        top = QHBoxLayout()
        self.heading = _label("Whole campaign", "campaignTitle")
        top.addWidget(self.heading)
        self.verified = _label("", "positive")
        self.verified.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.verified, 1)
        top.addWidget(_label("›", "positive"))
        self.box.addLayout(top)
        self.bar = BatchProgress(segmented=True)
        self.box.addWidget(self.bar)
        metrics = QHBoxLayout()
        self.values = []
        self.captions = []
        for caption, align in (("Verified", Qt.AlignmentFlag.AlignLeft),
                               ("Est. time left", Qt.AlignmentFlag.AlignHCenter),
                               ("Your reports", Qt.AlignmentFlag.AlignRight)):
            column = QVBoxLayout()
            column.setSpacing(3)
            value = _label("", "number")
            self.values.append(value)
            self.captions.append(_label(caption))
            for label in (value, self.captions[-1]):
                label.setAlignment(align)
                column.addWidget(label)
            metrics.addLayout(column, 1)
        self.box.addLayout(metrics)
        self.setToolTip("View campaign details")

    def sync(self, c, *, checking_for_work=False):
        self.setVisible("members" in c)
        if "members" not in c:
            return
        self.campaign = c["id"]
        done, total = completed_batches(c), c["units"]
        self.bar.sync(c)
        self.verified.setText(f"{done:,} of {total:,} completed   ·   {percent(done, total)}")
        self.setAccessibleName(f"View campaign details. {self.bar.accessibleDescription()}")
        self.values[0].setText(f"{c['verified']:,}")
        self.captions[1].setText("Volunteers" if checking_for_work else "Est. time left")
        self.values[1].setText(f"{c['members']:,}" if checking_for_work else c.get("estimate", "—"))
        self.setToolTip("View campaign details\n" + self.bar.accessibleDescription() +
                        ("" if checking_for_work else "\n" + pace_hint(c)))
        self.values[2].setText(f"{c['my_reports']:,}")


class _Timeline(QTextEdit):
    """Align wrapped messages and draw a marker at the first line of each entry."""

    _stamp_width = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._align_timestamps()

    def _align_timestamps(self):
        # A hanging indent aligns wrapped lines even when the wide layout uses a larger font.
        width = QFontMetricsF(self.font()).horizontalAdvance("00:00:00    ")
        if width == self._stamp_width:
            return
        self._stamp_width = width
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        block = QTextBlockFormat()
        block.setLeftMargin(24 + width)
        block.setTextIndent(-width)
        block.setBottomMargin(20)
        cursor.setBlockFormat(block)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.document().isEmpty():
            return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        block = self.cursorForPosition(self.viewport().rect().topLeft()).block()
        previous = -8 if block.blockNumber() else None
        while block.isValid():
            y = self.cursorRect(QTextCursor(block)).center().y()
            if previous is not None:
                painter.fillRect(9, previous + 6, 1, y - previous - 12, QColor("#354961"))
            previous = y
            if y > self.viewport().height() + 6:
                break
            if y >= -6:
                if block.blockNumber() == 0:
                    painter.setBrush(QColor("#23515b"))
                    painter.drawEllipse(2, y-7, 14, 14)
                painter.setBrush(QColor("#80e6d5" if block.blockNumber() == 0 else "#48617b"))
                painter.drawEllipse(5, y-4, 8, 8)
            block = block.next()
        painter.end()


class ActivityLog(QWidget):
    """Selectable, newest first. The available panel height sets the visible history."""
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(_label("This session", "campaignTitle", wrap=False), 1)
        self.state = _label("", "positive", wrap=False)
        top.addWidget(self.state)
        box.addLayout(top)
        self.log = _Timeline()
        self.log.setReadOnly(True)
        self.log.setUndoRedoEnabled(False)
        self.log.setAccessibleName("Session activity, latest event first")
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.log.setPlaceholderText("Session events will appear here.")
        box.addWidget(self.log, 1)
        self.resources = _label("", wrap=False)
        self.resources.setStyleSheet("border-top:1px solid #354961; padding-top:12px;")
        box.addWidget(self.resources)
        self.previous = ()

    def sync(self, events):
        current = tuple(events)
        if current == self.previous:
            return
        bar = self.log.verticalScrollBar()
        # Keep the reader's place if they scrolled down to an older event.
        index = None
        if bar.value() and self.previous:
            anchor = self.log.cursorForPosition(self.log.viewport().rect().topLeft()).block()
            offset = self.log.cursorRect(QTextCursor(anchor)).top()
            # One update can add several events, even when the history is full.
            added = next((i for i, event in enumerate(reversed(current))
                          if event == self.previous[-1]), len(current))
            index = anchor.blockNumber() + added
        self.previous = current
        cursor = QTextCursor(self.log.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.removeSelectedText()
        if not current:
            return
        self.log._align_timestamps()
        stamp_format = QTextCharFormat()
        stamp_format.setForeground(QColor("#a6bed6"))
        accent = QTextCharFormat()
        accent.setForeground(QColor("#80e6d5"))
        accent.setFontWeight(QFont.Weight.DemiBold)
        normal = QTextCharFormat()
        cursor.beginEditBlock()
        for i, (stamp, message) in enumerate(reversed(current)):
            if i:
                cursor.insertBlock()
            cursor.insertText(stamp + "    ", stamp_format)
            lead = message.startswith(("Possible asteroid candidate", "Possible exoplanet transit",
                                       "Possible eclipsing binary", "Another dip matches"))
            cursor.insertText(message, accent if not i or lead else normal)
        cursor.endEditBlock()
        if index is None:
            bar.setValue(0)
        else:
            document = self.log.document()
            block = document.findBlockByNumber(min(index, document.blockCount() - 1))
            bar.setValue(bar.value() + self.log.cursorRect(QTextCursor(block)).top() - offset)


class SessionDock(QFrame):
    """The same live worker stays controllable while browsing campaigns and their details."""
    def __init__(self, worker, show_worker):
        super().__init__()
        self.setObjectName("campaign")
        self.worker = worker
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 10, 15, 12)
        top = QHBoxLayout()
        labels = QVBoxLayout()
        self.title = _label("", "campaignTitle")
        self.info = _label("")
        labels.addWidget(self.title)
        labels.addWidget(self.info)
        top.addLayout(labels, 1)
        self.view = _button("Worker  ›", show_worker, "link")
        self.pause = _button("Pause", worker.pause.click, "primary")
        self.stop = _button("Stop", worker.stop.click, "stop")
        for button in (self.view, self.pause, self.stop):
            top.addWidget(button)
        layout.addLayout(top)
        self.segments = SessionBar()
        layout.addWidget(self.segments)
        self.step = _label("")
        layout.addWidget(self.step)
        self.sync()

    def sync(self):
        worker = self.worker
        run = worker.run
        self.setVisible(run.active)
        if not run.active:
            return
        headline, basis = session_estimate(run, monotonic())
        self.title.setText("This session · " + headline)
        self.title.setToolTip(basis)
        summary = worker.check_summary() if run.checking_for_work else worker.session_count()
        self.info.setText(worker.campaign.currentText() + " · " + summary)
        self.segments.sync(run.completed, 0 if run.waiting else worker.target(), bool(run.batch))
        self.step.setText(worker.batch_label())
        self.pause.setText(worker.pause.text())
        self.pause.setEnabled(worker.pause.isEnabled())
        self.stop.setText(worker.stop.text())
        self.stop.setEnabled(worker.stop.isEnabled())
