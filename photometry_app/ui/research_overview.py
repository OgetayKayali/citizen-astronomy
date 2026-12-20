"""Read-only campaign previews and controls for the current worker."""
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QBoxLayout, QHBoxLayout, QProgressBar, QVBoxLayout, QWidget,
)

from photometry_app.ui.research_community import FieldIcon, _button, _label, clear_rows, metrics, panel, progress


class _Orbit(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedWidth(240)
        self.art = QSvgRenderer(b"""
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 170">
              <defs><radialGradient id="sphere" cx="30%" cy="10%" r="95%">
                <stop stop-color="#5ac2c6"/><stop offset="1" stop-color="#0a2332"/>
              </radialGradient></defs>
              <g transform="translate(120 85) rotate(-20)" fill="none" stroke="#67d5ca">
                <ellipse rx="124" ry="58" opacity=".25"/>
                <ellipse rx="95" ry="48" opacity=".4"/>
                <ellipse rx="113" ry="26" opacity=".6"/>
                <g transform="rotate(42)" stroke-opacity=".4">
                  <circle r="41" fill="url(#sphere)"/>
                  <ellipse rx="30" ry="41"/><ellipse rx="12" ry="41"/>
                  <path d="M-41 0 Q0 12 41 0 M-34 23 Q0 33 34 23 M-34 -23 Q0 -13 34 -23"/>
                </g>
                <path d="M-113 0 A113 26 0 0 0 113 0"/>
                <g fill="#befff5" stroke-width="2">
                  <circle cx="-84" cy="17.4" r="3"/><circle cx="74" cy="-30" r="3"/>
                  <circle cx="22" cy="25.5" r="3"/><circle cx="-62" cy="-50" r="2"/>
                </g>
              </g>
            </svg>""")

    def drawing_rect(self):
        bounds = QRectF(self.rect())
        size = self.art.viewBoxF().size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF(0, 0, size.width(), size.height())
        target.moveCenter(bounds.center())
        return target

    def paintEvent(self, event):
        painter = QPainter(self)
        self.art.render(painter, self.drawing_rect())
        painter.end()


class ResearchOverview(QWidget):
    browse = Signal(str)
    view_worker = Signal()
    view_history = Signal()

    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 6)
        layout.setSpacing(12)
        self.summary = QHBoxLayout()
        self.summary.setSpacing(18)
        layout.addLayout(self.summary, 2)
        current, body = panel()
        current.setObjectName("highlight")
        current.setStyleSheet("#highlight {background:#102b37; border:1px solid #28515e; border-radius:10px;}")
        body.setContentsMargins(22, 16, 22, 16)
        row = QHBoxLayout()
        body.addLayout(row)
        box = QVBoxLayout()
        box.setSpacing(8)
        row.addLayout(box, 1)
        self.orbit = _Orbit()
        row.addWidget(self.orbit)
        self.summary.addWidget(current, 2)
        self.heading = _label("CURRENT CAMPAIGN", "eyebrow")
        self.name = _label("", "heading")
        self.stage = _label("")
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Current batch progress")
        self.progress.setTextVisible(False)
        for widget in (self.heading, self.name, self.stage, self.progress):
            box.addWidget(widget)
        self.detail = _label("")
        self.timing = _label("")
        box.addWidget(self.detail)
        box.addWidget(self.timing)
        buttons = QHBoxLayout()
        self.pause = _button("Pause", worker.pause.click, "primary")
        buttons.addWidget(self.pause)
        buttons.addWidget(_button("Worker settings  →", self.view_worker.emit))
        buttons.addStretch()
        box.addLayout(buttons)

        stats, box = panel()
        self.summary.addWidget(stats, 1)
        box.setContentsMargins(22, 16, 22, 16)
        box.setSpacing(8)
        box.addWidget(_label("Your contribution", "heading"))
        self.values = []
        for text in ("Credited runs", "Research credits", "Campaigns joined"):
            row = QHBoxLayout()
            box.addLayout(row)
            row.addWidget(_label(text), 1)
            value = _label("—", "campaignTitle")
            row.addWidget(value)
            self.values.append(value)
        box.addWidget(_button("My research  →", self.view_history.emit, "segment"))

        heading = QHBoxLayout()
        heading.addWidget(_label("Available campaigns", "heading"), 1)
        heading.addWidget(_button("Browse campaigns  →", lambda: self.browse.emit(""), "segment"))
        layout.addLayout(heading)
        self.cards = QHBoxLayout()
        self.cards.setSpacing(18)
        layout.addLayout(self.cards, 3)
        self.sync_worker()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = (QBoxLayout.Direction.LeftToRight if event.size().width() >= 860
                     else QBoxLayout.Direction.TopToBottom)
        self.orbit.setVisible(event.size().width() >= 1060)
        self.orbit.setFixedWidth(max(240, min(510, event.size().width() // 4)))
        for row in (self.summary, self.cards):
            row.setDirection(direction)

    def sync_worker(self):
        worker = self.worker
        run = worker.run
        self.pause.setVisible(run.active)
        self.pause.setEnabled(worker.pause.isEnabled())
        self.pause.setText(worker.pause.text())
        self.progress.setVisible(run.active and not run.next_claim)
        self.progress.setValue(run.percent)
        self.detail.setVisible(run.active)
        self.timing.setVisible(run.active)
        if run.active:
            self.heading.setText("CURRENT CAMPAIGN")
            self.name.setText(worker.active_campaign.text())
            self.stage.setText(worker.status.text())
            self.detail.setText(worker.detail.text())
            self.timing.setText(worker.timing.text())
        else:
            self.heading.setText("RESEARCH ON THIS COMPUTER")
            self.name.setText("No active campaign")
            self.stage.setText("Browse campaigns to choose a search. You can set CPU and time limits in Worker.")

    def sync_catalog(self, campaigns, totals):
        for label, value in zip(self.values, (totals.get("credited"), totals.get("earned"),
                                              sum(row["joined"] for row in campaigns))):
            label.setText(f"{value:,}" if value is not None else "—")
        clear_rows(self.cards)
        available = [row for row in campaigns if row["state"] == "open"]
        for row in available[:3]:
            card, box = panel()
            self.cards.addWidget(card, 1)
            box.addWidget(FieldIcon(row["id"], banner=True), 1)
            box.addWidget(_label(row["title"], "campaignTitle"))
            count = row["units"]
            units = "batch" if count == 1 else "batches"
            box.addWidget(_label(row.get("objective") or f"{count:,} {units} in this campaign", "bodyText"))
            if "members" in row:
                box.addLayout(metrics([
                    ("Accepted runs", f"{row['accepted']:,} / {row['runs']:,}"),
                    ("Available runs", f"{row['available']:,}"),
                    ("Under review", f"{row['pending']:,}"),
                ]))
                box.addWidget(progress("Accepted runs", row["accepted"], row["runs"]))
            box.addWidget(_button("View campaign  →", lambda checked=False, title=row["title"]: self.browse.emit(title), "segment"))
        if not available:
            self.cards.addWidget(_label("No campaigns are open right now. Check back later or refresh the list."))
