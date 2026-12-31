"""Science spotlight and the running session on the Research Network home tab."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QBoxLayout, QGridLayout, QHBoxLayout, QProgressBar, QSizePolicy, QVBoxLayout, QWidget,
)

from photometry_app.ui.research_art import CampaignArt, TransitExample, campaign_kind
from photometry_app.ui.research_community import (
    _button, _label, clear_rows, compatible, ResearchCard, WIDE_STYLE, WIDE_WIDTH,
)
from photometry_app.ui.research_language import research_finding, stage_text
from photometry_app.ui.research_progress import campaign_for_display, completed_batches, pace_hint, percent
from photometry_app.ui.research_visuals import BatchProgress, NeedMeter


_STORIES = {
    "exoplanet": ("Searching for\ndistant worlds",
                  "Your computer checks starlight for tiny, repeating dips that could reveal a planet crossing its star."),
    "binary": ("Watching stars\neclipse each other",
               "Your computer looks for alternating dips in brightness as two stars take turns blocking each other’s light."),
    "asteroid": ("Tracking asteroids\nacross the sky",
                 "Your computer compares images to find points of light that move against the background stars."),
    "near_earth": ("Looking for near-Earth\nasteroids",
                   "Your computer scans short image sequences for fast-moving asteroids that pass near Earth’s orbit."),
    "solar": ("Hunting comets and asteroids\nnear the Sun",
              "Your computer combines solar coronagraph and heliospheric images across SOHO, GOES-19, PUNCH, STEREO, Parker Solar Probe and Solar Orbiter to reveal faint comets and near-Sun asteroids."),
    "observatory": ("Explore the sky\nwith other volunteers",
                    "Help astronomers study telescope observations with your computer."),
}


class ResearchOverview(QWidget):
    browse = Signal(str)
    breakdown = Signal(str)
    view_worker = Signal()
    view_settings = Signal()
    view_history = Signal()
    view_report = Signal()

    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        self.featured = {}
        self._shelf_key = None
        self._columns = 0
        self._available = []
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 14, 6, 12)
        self.body = QWidget()
        self._wide = False
        self.body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        outer.addWidget(self.body)
        layout = QVBoxLayout(self.body)
        layout.setSpacing(16)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._spotlight(), 1)
        self.summary = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.summary.setSpacing(16)
        self.summary.addWidget(self._highlight(), 6)
        self.summary.addWidget(self._network(), 5)
        layout.addLayout(self.summary)
        self.shelf = QWidget()
        shelf = QVBoxLayout(self.shelf)
        shelf.setContentsMargins(0, 0, 0, 0)
        shelf.setSpacing(9)
        header = QHBoxLayout()
        header.addWidget(_label("Explore campaigns", "heading"), 1)
        header.addWidget(_button("Browse campaigns  →", lambda: self.browse.emit(""), "link"))
        shelf.addLayout(header)
        self.cards = QGridLayout()
        self.cards.setSpacing(12)
        shelf.addLayout(self.cards)
        layout.addWidget(self.shelf)
        self.sync_highlight(None)
        self.sync_catalog([], {})

    def _spotlight(self):
        self.hero = CampaignArt(banner=True)
        self.hero.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.hero_layout = QHBoxLayout(self.hero)
        self.hero_layout.setSpacing(0)
        self.copy = QWidget()
        box = QVBoxLayout(self.copy)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(11)
        self.heading = _label("", "eyebrow")
        self.name = _label("", "title")
        self.description = _label("", "bodyText")
        self.description.setStyleSheet("color: #d4e2f3; font-size: 15px;")
        box.addWidget(self.heading)
        box.addWidget(self.name)
        box.addWidget(self.description)
        self.live = QWidget()
        run = QVBoxLayout(self.live)
        run.setContentsMargins(0, 6, 0, 4)
        run.setSpacing(6)
        top = QHBoxLayout()
        self.batch = _label("", "bodyText")
        self.pct = _label("", "bodyText", wrap=False)
        top.addWidget(self.batch, 1)
        top.addWidget(self.pct)
        run.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Current batch progress")
        self.progress.setTextVisible(False)
        run.addWidget(self.progress)
        status = QHBoxLayout()
        self.stage = _label("")
        self.timing = _label("", "subtle")
        self.timing.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        status.addWidget(self.stage, 3)
        status.addWidget(self.timing, 2)
        run.addLayout(status)
        self.detail = _label("")
        run.addWidget(self.detail)
        box.addWidget(self.live)
        buttons = QHBoxLayout()
        self.primary = _button("View campaign  →", self._open_featured, "primary")
        self.pause = _button("Pause", self.worker.pause.click)
        self.settings = _button("Worker settings", self.view_settings.emit)
        for button in (self.primary, self.pause, self.settings):
            buttons.addWidget(button)
        buttons.addStretch()
        box.addLayout(buttons)
        self.hero_layout.addWidget(self.copy, 1, Qt.AlignmentFlag.AlignVCenter)
        self.hero_layout.addStretch()
        self.credit = _label("Artist’s impression", wrap=False)
        self.credit.setStyleSheet("color:#e2ebf6; background:rgba(7, 19, 36, 165); font-size:11px; padding:2px 6px; border-radius:4px;")
        self.credit.setParent(self.hero)
        return self.hero

    def _highlight(self):
        self.highlight_card = ResearchCard(self._open_history)
        box = self.highlight_card.box
        box.setContentsMargins(20, 17, 20, 17)
        line = QHBoxLayout()
        self.highlight_label = _label("", "eyebrow")
        self.verdict = _label("", "amber", wrap=False)
        line.addWidget(self.highlight_label, 1)
        line.addWidget(self.verdict)
        box.addLayout(line)
        row = QHBoxLayout()
        row.setSpacing(14)
        text = QVBoxLayout()
        text.setSpacing(5)
        text.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.highlight_title = _label("", "heading")
        self.highlight_body = _label("")
        text.addWidget(self.highlight_title)
        text.addWidget(self.highlight_body)
        row.addLayout(text, 1)
        self.example = TransitExample()
        row.addWidget(self.example)
        self.highlight_art = CampaignArt()
        self.highlight_art.setFixedSize(102, 74)
        row.addWidget(self.highlight_art)
        box.addLayout(row, 1)
        self.totals = QWidget()
        stats = QHBoxLayout(self.totals)
        stats.setContentsMargins(0, 0, 0, 0)
        self.values = []
        for caption in ("Credited runs", "Research credits", "Campaigns joined"):
            column = QVBoxLayout()
            column.setSpacing(2)
            value = _label("—", "number")
            self.values.append(value)
            column.addWidget(value)
            column.addWidget(_label(caption))
            stats.addLayout(column, 1)
        box.addWidget(self.totals)
        return self.highlight_card

    def _network(self):
        self.network_card = ResearchCard(self._open_breakdown)
        box = self.network_card.box
        box.setContentsMargins(20, 17, 20, 17)
        box.addWidget(_label("ACROSS THE NETWORK", "eyebrow"))
        counts = QHBoxLayout()
        self.verified = _label("", "heading")
        self.fraction = _label("", "positive", wrap=False)
        counts.addWidget(self.verified, 1)
        counts.addWidget(self.fraction)
        box.addLayout(counts, 1)
        self.network_bar = BatchProgress()
        box.addWidget(self.network_bar)
        self.pace = _label("")
        box.addWidget(self.pace, 1)
        return self.network_card

    def _open_featured(self):
        if self.worker.run.active:
            self.view_worker.emit()
        else:
            self._view_campaign(self.featured)

    def _view_campaign(self, row):
        if "members" in row:
            self.breakdown.emit(row["id"])
        else:
            self.browse.emit(row.get("title", ""))

    def _open_breakdown(self):
        if "members" in self.featured:
            self.breakdown.emit(self.featured["id"])
        else:
            self.browse.emit("")

    def _open_history(self):
        if self._has_report:
            self.view_report.emit()
        else:
            self.view_history.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = self.width() - 6
        narrow, wide = width < 700, width >= WIDE_WIDTH
        if wide != self._wide:
            self._wide = wide
            self.body.setStyleSheet(WIDE_STYLE if wide else "")
            self.description.setStyleSheet(f"color:#d4e2f3; font-size:{18 if wide else 15}px;")
            self.highlight_art.setFixedSize(154 if wide else 102, 106 if wide else 74)
            for card in (self.highlight_card, self.network_card):
                pad = 30 if wide else 20
                card.box.setContentsMargins(pad, pad - 3, pad, pad - 3)
            self.body.layout().setSpacing(20 if wide else 16)
            self.cards.setSpacing(18 if wide else 12)
        self.summary.setDirection(QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight)
        self.hero_layout.setContentsMargins(20 if narrow else 50 if wide else 34, 163 if narrow else 26, 20, 24)
        self.hero_layout.setStretch(1, 0 if narrow else 1)
        self.copy.setMaximumWidth(width if narrow else 740 if wide else 560)
        self.hero.setMinimumHeight(max(314, min(420, width // 4)))
        size = 29 if narrow else min(58 if wide else 46, width // 23)
        self.name.setStyleSheet(f"font-size:{size}px; font-weight:600; color:#f6faff;")
        self.credit.adjustSize()
        self.credit.move(max(0, width - self.credit.width() - 12), 10)
        columns = 4 if width >= 1130 else 3 if width >= 855 else 2 if width >= 570 else 1
        if columns != self._columns or not self._shelf_key or self._shelf_key[0] != wide:
            self._columns = columns
            self._campaign_cards()

    def sync_worker(self):
        worker = self.worker
        run = worker.run
        active = run.active
        title = self.featured.get("title", "")
        if active:
            state = run.state_label
            self.heading.setText(f"●  {state.upper()}   ·   {title or worker.active_campaign.text()}")
        else:
            state = "JOINED" if self.featured.get("joined") else "OPEN"
            self.heading.setText(f"{state}   ·   {title}" if title else "RESEARCH NETWORK")
        self.primary.setText("View worker  →" if active else "View campaign  →" if title else "Browse campaigns  →")
        self.pause.setVisible(active)
        self.pause.setEnabled(worker.pause.isEnabled())
        self.pause.setText(worker.pause.text())
        self.settings.setVisible(not active)
        self.live.setVisible(active)
        in_batch = active and bool(run.batch) and not run.waiting and not run.reason
        self.progress.setVisible(in_batch)
        self.batch.setVisible(in_batch)
        self.pct.setVisible(in_batch)
        self.detail.setVisible(run.waiting)
        if not active:
            return
        self.progress.setValue(run.percent)
        self.pct.setText(f"{run.percent}%")
        target = worker.target()
        count = f" of {target}" if target else ""
        self.batch.setText(f"Batch {run.completed+1}{count}")
        self.stage.setText(stage_text(run.stage) if in_batch else worker.status.text())
        self.detail.setText(worker.detail.text())
        estimate, basis = worker.session_eta
        if run.pausing and in_batch:
            estimate = f"{run.completed} submitted this session"
        elif estimate.endswith(" left"):
            estimate += " in session"
        self.timing.setText(estimate)
        self.timing.setToolTip(basis)
        self.timing.setVisible(not run.waiting)

    def sync_highlight(self, entry):
        """Only show a possible signal when the same report qualifies in My research."""
        self._has_report = entry is not None
        self.highlight_label.setText("RESEARCH HIGHLIGHT" if entry else "YOUR CONTRIBUTION")
        action = "View report for " + entry["title"] if entry else "Open your observing journal"
        self.highlight_card.setAccessibleName(action)
        self.highlight_card.setToolTip(action)
        self.totals.setVisible(not entry)
        lead = research_finding(entry) if entry else None
        transit = bool(lead and entry.get("finding") in {"transit", "transit_repeat"})
        self.example.setVisible(transit)
        self.highlight_art.setVisible(bool(entry) and not transit)
        self.verdict.setVisible(bool(entry))
        if not entry:
            self.highlight_title.setText("Every search counts")
            self.highlight_body.setText("Each report helps the team track which observations have been checked.")
            self.verdict.clear()
            return
        self.highlight_art.set_campaign(entry)
        if transit:
            self.highlight_title.setText("A dip in starlight" if entry["finding"] == "transit" else "A repeating dip")
            self.highlight_body.setText(lead[0] + ". The cause still needs checking.")
        else:
            self.highlight_title.setText(lead[0] if lead else f"Your computer earned {entry['earned']:,} RC")
            self.highlight_body.setText(lead[1] if lead else entry["title"])
        self.verdict.setText("Under review" if entry["verdict"] == "pending" else "Report accepted")

    def sync_catalog(self, campaigns, totals):
        for label, value in zip(self.values, (totals.get("credited"), totals.get("earned"),
                                              sum(c["joined"] for c in campaigns))):
            label.setText(f"{value:,}" if value is not None else "—")
        self._available = [c for c in campaigns if c["state"] == "open"]
        run = self.worker.run
        if run.active:
            row = next((c for c in campaigns if c["id"] == run.campaign), None)
            if row is None:
                row = dict(title=self.worker.active_campaign.text(), engine_version=run.campaign_engine)
        else:
            selected = self.worker.campaign.currentData()
            row = max(self._available, default={}, key=lambda c: (
                compatible(c, gpu=run.gpu_available), c["id"] == selected, c["joined"]))
        self.featured = row
        self.hero.set_campaign(row)
        headline, description = _STORIES[self.hero.kind]
        self.name.setText(headline)
        if self.hero.kind == "observatory" and not row:
            description = "No campaigns are open right now. Check back later for new observations."
        if not run.active:
            description = description.replace("Your computer ", "In this search, your computer ", 1)
        self.description.setText(description)
        self._update_network(campaign_for_display(row, run))
        self._campaign_cards()
        self.sync_worker()

    def _update_network(self, row):
        total, verified = row.get("units", 0), row.get("verified")
        measured = verified is not None and total > 0
        self.network_bar.setVisible(measured)
        self.fraction.setVisible(measured)
        if measured:
            done = completed_batches(row)
            self.verified.setText(f"{done:,} of {total:,} completed")
            self.fraction.setText(percent(done, total))
            self.network_bar.sync(row)
        elif row:
            self.verified.setText(f"{total:,} batches" if total else "Waiting for batches")
        else:
            self.verified.setText("No open campaigns")
        members = row.get("members")
        estimate = row.get("estimate")
        bits = [f"{verified:,} verified"] if measured else []
        if members is not None:
            bits.append(f"{members:,} volunteer" + ("s" if members != 1 else ""))
        if estimate and estimate != "—":
            bits.append(estimate + (" left" if estimate.startswith(("~", "<")) else ""))
        count = row.get("my_reports")
        if count is not None:
            bits.append(f"{count:,} report{'s' if count != 1 else ''} from you")
        self.pace.setText("   ·   ".join(bits) or "Campaign progress will appear here.")
        action = "View campaign progress for " + row["title"] if members is not None else "Browse campaigns"
        self.network_card.setAccessibleName(action + ". " + self.verified.text() + ". " + self.pace.text())
        self.network_card.setToolTip(action + ("\n" + pace_hint(row) if estimate else ""))

    def _campaign_cards(self):
        if not self._columns:
            return
        rows = self._available
        columns = 2 if len(rows) == 4 and self._columns == 3 else self._columns
        key = self._wide, columns, [(c["id"], c["title"], campaign_kind(c), "members" in c,
                                     c.get("need_level", 0), c.get("need_label", ""), c.get("need_reason", ""))
                                    for c in rows]
        if self._shelf_key == key:
            return
        self._shelf_key = key
        clear_rows(self.cards)
        self.shelf.setVisible(len(rows) > 1)
        for col in range(4):
            self.cards.setColumnStretch(col, int(col < min(columns, len(rows))))
        for i, row in enumerate(rows):
            title = row["title"]
            card = ResearchCard(lambda checked=False, campaign=row: self._view_campaign(campaign))
            card.setAccessibleName("View campaign " + title)
            card.setToolTip("View campaign " + title)
            line = QHBoxLayout()
            art = CampaignArt(row)
            art.setFixedSize(116 if self._wide else 76, 94 if self._wide else 64)
            line.addWidget(art)
            line.setSpacing(12)
            if row.get("need_level") and row.get("need_label"):
                meta = QVBoxLayout()
                meta.setContentsMargins(0, 0, 0, 0)
                meta.setSpacing(4)
                meta.setAlignment(Qt.AlignmentFlag.AlignVCenter)
                meta.addWidget(_label(title, "campaignTitle"))
                meta.addWidget(
                    NeedMeter(row["need_level"], row["need_label"], row.get("need_reason", ""), compact=True),
                    0, Qt.AlignmentFlag.AlignLeft,
                )
                line.addLayout(meta, 1)
            else:
                line.addWidget(_label(title, "campaignTitle"), 1)
            card.box.addLayout(line)
            self.cards.addWidget(card, *divmod(i, columns))
