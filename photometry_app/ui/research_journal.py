"""A member's dated contributions, derived from current screened results."""
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QBoxLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from photometry_app.ui.research_art import CampaignArt, TransitExample, campaign_kind
from photometry_app.ui.research_community import ResearchCard, _button, _label, panel, WIDE_WIDTH
from photometry_app.ui.research_language import observations, research_finding


_SUBJECT = {
    "exoplanet": ("Exoplanets", "Your computer checked starlight for dips that might reveal a passing planet."),
    "binary": ("Binary stars", "Your computer searched for repeating eclipses as two stars orbit each other."),
    "near_earth": ("Near-Earth asteroids", "You helped check telescope images for fast-moving objects near Earth’s orbit."),
    "asteroid": ("Asteroids", "You helped compare images for points of light moving against the background stars."),
    "solar": ("Solar comets & asteroids", "Your computer scanned solar coronagraph and heliospheric images for comets and near-Sun asteroids."),
    "observatory": ("Survey", "Your reports help the team keep track of observations that have been checked."),
}
_LEADS = {
    "transit": "A possible transit", "transit_repeat": "Dips in multiple sectors",
    "motion": "A possible moving object", "asteroid": "An asteroid candidate",
    "followup": "New evidence from follow-up",
}
_VERDICTS = {"accepted": "Report accepted", "pending": "Under review", "rejected": "Requeued"}


def _reports(n):
    return f"{n:,} report{'s' if n != 1 else ''}"


def _day(row):
    return datetime.fromisoformat(row["received_at"].replace("Z", "+00:00")).astimezone(timezone.utc).date()


def report_key(row):
    return row.get("id") or (row["title"], row["batch_key"], row["received_at"], row["label"])


@dataclass
class Entry:
    key: tuple
    report: dict
    title: str
    heading: str
    description: str
    status: str
    note: str
    count: int = 1


def journal_entries(rows):
    """Rows are newest first. A finding keeps its identity as the evidence changes."""
    days = {}
    result = []
    leads = {}
    for row in rows:
        day = _day(row)
        key = (day, row.get("campaign_id") or row["title"])
        days.setdefault(key, []).append(row)
        lead = research_finding(row)
        if lead:
            note = ("Two volunteers obtained matching results." if row["analysis"] == "reproduced"
                    else "One computer completed this search.")
            entry = Entry(("lead", report_key(row)), row, _LEADS[row["finding"]],
                          *lead, _VERDICTS[row["verdict"]], note)
            leads[report_key(row)] = entry
            result.append(entry)
    for key, group in days.items():
        row = group[0]
        # Older pages can contain a lead whose daily summary was on an earlier page.
        if row.get("day_rank", 1) != 1:
            continue
        count = row.get("day_reports", len(group))
        earned = row.get("day_earned", sum(r.get("earned", 0) for r in group))
        accepted = row.get("day_accepted", sum(r["verdict"] == "accepted" for r in group))
        pending = row.get("day_pending", sum(r["verdict"] == "pending" for r in group))
        matched = row.get("day_reproduced", sum(r.get("analysis") == "reproduced" and
                                                r["verdict"] != "rejected" for r in group))
        # Only the complete server rollup knows which day crossed a campaign milestone.
        total = row.get("campaign_reports", 0)
        through = total - row.get("campaign_rank", 1) + 1
        milestone = max((n for n in (1, 10, 50, 100, 250, 500, 1000, 2500, 5000, 10000)
                         if through - count < n <= through), default=0)
        closed = row.get("campaign_state") == "closed" and through == total
        if count == 1 and report_key(row) in leads:
            lead = leads[report_key(row)]
            if closed:
                lead.note += f" Campaign closed with {_reports(total)} from you."
            elif milestone == 1:
                lead.note += " Your first report for this campaign."
            elif milestone:
                lead.note += f" You reached {_reports(milestone)} in this campaign."
            continue
        title = _reports(count) + " submitted"
        heading = "You sent " + _reports(count) + " for review"
        description = _SUBJECT.get(campaign_kind(row), _SUBJECT["observatory"])[1]
        if closed:
            title = "Campaign closed"
            heading = "You contributed " + _reports(total) + " to this campaign"
        elif milestone:
            title = "Your first report" if milestone == 1 else f"{milestone:,} reports reached"
            heading = ("Your first report for this campaign" if milestone == 1 else
                       f"You reached {milestone:,} reports in this campaign")
        elif matched:
            title = "An independent check" if matched == 1 else f"{matched:,} matching results"
        checks = []
        if matched:
            checks.append("Another volunteer obtained a matching result." if matched == 1 else
                          f"Independent checks matched {matched:,} results.")
        if count > 1:
            checks.append(f"{accepted:,} accepted   ·   {pending:,} under review")
            if count > accepted + pending:
                checks.append(f"{count-accepted-pending:,} requeued")
        elif not matched:
            checks.append(_VERDICTS[row["verdict"]])
        status = f"+{earned:,} RC" if earned else "Daily summary"
        result.append(Entry(("day", *key), row, title, heading, description, status,
                            "   ".join(checks), count))
    # Keep leads above routine work on the same day.
    result.sort(key=lambda e: _day(e.report), reverse=True)
    return result


class ObservingJournal(QWidget):
    open_report = Signal(dict)
    page_requested = Signal(bool)
    entry_activated = Signal()
    PAGE_SIZE = 4

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.entries = []
        self.selection = None
        self.before = None
        self.offset = 0
        self.archived = False
        self._wide = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 6, 12)
        layout.setSpacing(16)
        self.cover = CampaignArt(banner=True)
        cover = QVBoxLayout(self.cover)
        cover.setContentsMargins(28, 23, 24, 24)
        cover.setSpacing(6)
        tagline = _label("MY RESEARCH", "eyebrow")
        tagline.setStyleSheet("color:#ffda98;")
        cover.addWidget(tagline)
        self.title = _label("Your observing journal")
        cover.addWidget(self.title)
        self.totals = _label("", "bodyText")
        cover.addWidget(self.totals)
        layout.addWidget(self.cover)

        self.empty, empty = panel()
        empty.addWidget(_label("Your first entry starts with a report", "heading"))
        empty.addWidget(_label("After you submit a batch, come back here to see what you helped study and follow its review."))
        layout.addWidget(self.empty)
        self.pages = QWidget()
        self.columns = QBoxLayout(QBoxLayout.Direction.LeftToRight, self.pages)
        self.columns.setContentsMargins(0, 0, 0, 0)
        self.columns.setSpacing(22)
        self.columns.addWidget(self._timeline(), 5)
        self.reader = self._reader()
        self.columns.addWidget(self.reader, 6, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.pages)
        layout.addStretch(1)

    def _timeline(self):
        timeline = QWidget()
        box = QVBoxLayout(timeline)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        line = QHBoxLayout()
        self.caption = _label("Recent entries", "heading")
        line.addWidget(self.caption, 1)
        self.previous = _button("‹  Newer", lambda: self._page(False), "link")
        self.older = _button("Older  ›", lambda: self._page(True), "link")
        line.addWidget(self.previous)
        line.addWidget(self.older)
        box.addLayout(line)
        self.cards = []
        for i in range(self.PAGE_SIZE):
            button = ResearchCard(lambda checked=False, index=i: self._activate(index))
            button.setCheckable(True)
            button.box.setContentsMargins(12, 10, 12, 10)
            row = QHBoxLayout()
            row.setSpacing(13)
            art = CampaignArt()
            art.setFixedSize(46, 46)
            row.addWidget(art)
            labels = QVBoxLayout()
            labels.setSpacing(2)
            date = _label("")
            title = _label("", "campaignTitle")
            labels.addWidget(date)
            labels.addWidget(title)
            row.addLayout(labels, 1)
            row.addWidget(_label("›", "positive"))
            button.box.addLayout(row)
            box.addWidget(button)
            self.cards.append((button, art, date, title))
        self.notice = _label("")
        box.addWidget(self.notice)
        box.addStretch(1)
        return timeline

    def _reader(self):
        card, box = panel()
        box.setContentsMargins(21, 18, 21, 18)
        box.setSpacing(11)
        top = QHBoxLayout()
        self.campaign = _label("", "campaignTitle")
        self.status = _label("", "amber", wrap=False)
        top.addWidget(self.campaign, 1)
        top.addWidget(self.status)
        box.addLayout(top)
        self.example = TransitExample(wide=True)
        box.addWidget(self.example)
        self.art = CampaignArt()
        self.art.setFixedSize(132, 97)
        self.heading = _label("", "heading")
        self.heading.setStyleSheet("font-family: Georgia, serif; font-weight: normal; font-size: 23px;")
        main = QHBoxLayout()
        main.setSpacing(18)
        main.addWidget(self.art)
        main.addWidget(self.heading, 1)
        box.addLayout(main)
        self.description = _label("", "bodyText")
        self.note = _label("", "positive")
        self.source = _label("")
        box.addWidget(self.description)
        box.addWidget(self.note)
        box.addWidget(self.source)
        self.view = _button("", self._view_report)
        box.addWidget(self.view, 0, Qt.AlignmentFlag.AlignLeft)
        return card

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < 755
        self.columns.setDirection(QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight)
        wide = self.width() >= WIDE_WIDTH
        if wide != self._wide:
            self._wide = wide
            self.columns.setSpacing(24 if wide else 16)
            self.columns.setStretch(0, 4 if wide else 5)
            for button, art, *_ in self.cards:
                edge = 80 if wide else 46
                art.setFixedSize(edge, edge)
                pad = 20 if wide else 12
                button.box.setContentsMargins(pad, pad - 2, pad, pad - 2)
            self.art.setFixedSize(206 if wide else 132, 150 if wide else 97)
            self.heading.setStyleSheet(f"font-family: Georgia, serif; font-weight: normal; font-size:{32 if wide else 23}px;")
            self.reader.layout().setSpacing(17 if wide else 11)
            self.example.setFixedHeight(125 if wide else 76)
        size = max(26, min(54 if wide else 42, self.width() // 24))
        self.title.setStyleSheet(f"font-family: Georgia, serif; font-size:{size}px; color:#fffaf1;")
        self.cover.setMinimumHeight(max(146, min(310, self.width() // 6)))

    def sync(self, history, totals, journal, archived):
        rows = journal.get("older", [])
        if not archived:
            rows = history + rows
        reports = totals.get("reports", len(history))
        credits = totals.get("earned", sum(r.get("earned", 0) for r in history))
        campaigns = totals.get("campaigns")
        if campaigns is None and reports == len(history):
            campaigns = len({r.get("campaign_id") or r["title"] for r in history})
        stats = [_reports(reports)]
        if campaigns is not None:
            stats.append(f"{campaigns:,} campaign{'s' if campaigns != 1 else ''}")
        stats.append(f"{credits:,} RC earned")
        self.totals.setText("     |     ".join(stats))
        self.notice.setVisible(not journal and reports > len(history))
        self.notice.setText(f"This server shows only the latest {len(history):,} reports.")
        self.entries = journal_entries(rows)
        self.before = str(UUID(journal["before"])) if journal.get("before") else None
        self.archived = archived
        self.empty.setVisible(not self.entries and not archived)
        self.pages.setVisible(bool(self.entries) or archived)
        index = next((i for i, e in enumerate(self.entries) if e.key == self.selection), 0)
        self._select(index)

    def _page(self, older):
        offset = self.offset + (self.PAGE_SIZE if older else -self.PAGE_SIZE)
        if 0 <= offset < len(self.entries):
            self._select(offset)
        else:
            self.page_requested.emit(older)

    def _activate(self, index):
        self._select(self.offset + index)
        if self.columns.direction() == QBoxLayout.Direction.TopToBottom:
            self.entry_activated.emit()

    def _view_report(self):
        self.open_report.emit(self.entries[self.index].report)

    def _select(self, index):
        self.index = index
        self.offset = index // self.PAGE_SIZE * self.PAGE_SIZE
        self.caption.setText("Earlier entries" if self.archived or self.offset else "Recent entries")
        self.previous.setVisible(self.archived or self.offset > 0)
        self.older.setVisible(bool(self.before) or self.offset + self.PAGE_SIZE < len(self.entries))
        today = datetime.now(timezone.utc).date()
        for i, (button, art, date, title) in enumerate(self.cards, self.offset):
            button.setVisible(i < len(self.entries))
            button.setChecked(i == index and bool(self.entries))
            if i >= len(self.entries):
                date.clear()
                title.clear()
                button.setAccessibleName("")
                button.setToolTip("")
                art.set_campaign({})
                continue
            entry = self.entries[i]
            row = entry.report
            art.set_campaign(row)
            day = _day(row)
            when = {0: "Today", 1: "Yesterday"}.get((today-day).days, day.strftime("%d %b %Y"))
            date.setText(when + "   ·   " + _SUBJECT.get(art.kind, _SUBJECT["observatory"])[0])
            title.setText(entry.title)
            button.setAccessibleName(f"{when}, {row['title']}, {entry.title}")
            button.setToolTip(row["title"])
        if not self.entries:
            self.selection = None
            for label in (self.campaign, self.heading, self.note, self.status, self.source):
                label.clear()
            self.art.set_campaign({})
            self.art.hide()
            self.example.hide()
            self.view.hide()
            self.description.setText("No earlier entries. Choose Newer to return to recent work.")
            return
        entry = self.entries[index]
        self.selection = entry.key
        row = entry.report
        self.campaign.setText(row["title"])
        self.status.setText(entry.status)
        transit = entry.key[0] == "lead" and row["finding"] in ("transit", "transit_repeat")
        self.art.set_campaign(row)
        self.example.setVisible(transit)
        self.art.setVisible(not transit)
        self.heading.setText(entry.heading)
        self.description.setText(entry.description)
        self.note.setText(entry.note)
        stamp = _day(row).strftime("%d %b %Y") + " UTC"
        detail = observations(row["batch_key"]) if entry.count == 1 else _reports(entry.count) + " submitted"
        self.source.setText(f"{stamp}   ·   {detail}")
        self.view.setText("View latest report" if entry.count > 1 else "View report")
        self.view.show()
