"""Campaign participation, personal research credits and private community views."""
import math
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QBoxLayout, QFrame, QLabel, QPushButton, QScrollArea, QSizePolicy, QProgressBar, QWidget, QGridLayout, QHBoxLayout,
    QVBoxLayout, QComboBox, QInputDialog, QMessageBox,
)
from photometry_app.core.research_cpu import available_cpus
from photometry_app.ui.research_art import CampaignArt
from photometry_app.ui.research_progress import campaign_finished, completed_batches, pace_hint, percent
from photometry_app.ui.research_visuals import BatchMap, BatchProgress, LILAC, NeedMeter, TEAL


def _label(text: str, style: str = "subtle", *, wrap: bool = True) -> QLabel:
    label = QLabel()
    label.setObjectName(style)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    label.setText(text)
    return label


def _button(text: str, slot, style: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.setObjectName(style)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if slot is not None:
        button.clicked.connect(slot)
    return button


def _scroll(body: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body.setObjectName("networkBody")
    area.setWidget(body)
    return area


RANKS = ((0, "Observer"), (1000, "Sky Surveyor"), (5000, "Explorer"),
         (15000, "Researcher"), (50000, "Senior Researcher"), (100000, "Astronomer"),
         (250000, "Senior Astronomer"), (500000, "Discovery Specialist"),
         (1000000, "Master Observer"), (5000000, "Stellar Pioneer"), (10000000, "CAst Legend"))


def clear_rows(layout):
    while layout.count():
        item = layout.takeAt(0).widget()
        if item:
            item.hide()
            item.deleteLater()


class ResearchCard(QPushButton):
    """One accessible action for the whole card, including artwork and text."""

    def __init__(self, slot):
        super().__init__()
        self.setObjectName("researchCard")
        self.setAutoDefault(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.clicked.connect(slot)
        shell = QVBoxLayout(self)
        shell.setContentsMargins(1, 1, 1, 1)
        content = QWidget()
        content.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        shell.addWidget(content)
        self.box = QVBoxLayout(content)
        self.box.setContentsMargins(15, 13, 15, 13)
        self.box.setSpacing(9)

    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not event.isAutoRepeat():
                self.click()
            event.accept()
        else:
            super().keyPressEvent(event)


# Keep the same visual scale as the Worker on a wide desktop. Qt measures in logical pixels.
WIDE_WIDTH = 1480
WIDE_STYLE = """
    QLabel#title {font-size:34px;}
    QLabel#heading, QLabel#number {font-size:24px;}
    QLabel#campaignTitle {font-size:20px;}
    QLabel#bodyText, QLabel#subtle, QLabel#positive, QLabel#joined, QLabel#amber {font-size:16px;}
    QLabel#eyebrow {font-size:14px;}
    QPushButton, QComboBox, QLineEdit {font-size:16px; padding:11px 18px;}
    QPushButton#researchCard {padding:0;}
"""


class _SummaryLayout(QBoxLayout):
    """Follow scrolling and layout changes without reserving space above the list."""

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self.pin_summary()

    def pin_summary(self):
        if not self.count():
            return
        # Only pin a column that fits. Tall summaries must scroll with the list.
        content = self.parentWidget()
        viewport = content.parentWidget()
        summary = self.itemAt(0).widget()
        pin = (self.direction() == self.Direction.LeftToRight and viewport is not None
               and summary.height() <= viewport.height())
        summary.move(0, max(0, -content.y()) if pin else 0)


class ResearchColumns(QWidget):
    """Keep the summary and list together in one scroll area, stacking on smaller screens."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.columns = _SummaryLayout(QBoxLayout.Direction.TopToBottom, self)
        self.columns.setContentsMargins(0, 0, 6, 0)
        self.summary = self._column()
        self.rows = self._column()

    def _column(self):
        body = QWidget()
        body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.columns.addWidget(body, 0, Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        return layout

    def clear(self):
        clear_rows(self.summary)
        clear_rows(self.rows)
        self.summary.parentWidget().hide()

    def add_summary(self, card):
        self.summary.addWidget(card)
        card.show()
        self.summary.parentWidget().show()

    def add_row(self, card):
        # A refresh replaces the rows at once. Do not let the scroll range briefly
        # collapse to zero while Qt waits to show newly inserted child widgets.
        self.rows.addWidget(card)
        card.show()

    def moveEvent(self, event):
        super().moveEvent(event)
        self.columns.pin_summary()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        split = self.width() >= 1180
        self.columns.setDirection(QBoxLayout.Direction.LeftToRight if split else QBoxLayout.Direction.TopToBottom)
        self.columns.setStretch(0, 2 if split else 0)
        self.columns.setStretch(1, 3 if split else 0)
        self.columns.setSpacing(20 if split else 12)
        self.rows.setSpacing(14 if split else 8)
        self.summary.setSpacing(16 if split else 10)


def panel():
    widget = QFrame()
    widget.setObjectName("campaign")
    box = QVBoxLayout(widget)
    box.setContentsMargins(15, 13, 15, 13)
    box.setSpacing(9)
    return widget, box


def progress(name, value, total):
    bar = QProgressBar()
    bar.setTextVisible(False)
    bar.setAccessibleName(name)
    bar.setRange(0, 1000)
    bar.setValue(1000 * value // total if total else 0)
    return bar


def metrics(items, columns=3):
    grid = QGridLayout()
    grid.setHorizontalSpacing(9)
    grid.setVerticalSpacing(3)
    for i,(caption,value) in enumerate(items):
        row,col = divmod(i,columns)
        grid.setColumnStretch(col,1)
        grid.addWidget(_label(caption),row*2,col)
        grid.addWidget(_label(value,"number"),row*2+1,col)
    return grid


def compatible(c, *, gpu=False):
    hw = set(c.get("hardware", ["CPU"]))
    if hw & {"CPU", "CPU_OR_GPU"}:
        return True
    return bool(gpu and (hw & {"GPU", "CPU+GPU"}))


def _hardware_label(items):
    def fmt(h):
        if h == "GPU":
            return "NVIDIA GPU"
        if h == "CPU_OR_GPU":
            return "CPU or GPU"
        return h.replace("+", " + ")
    return " / ".join(fmt(h) for h in items)


ROW_WIDTH = 880
_COLUMNS = (("Completed batches", 136), ("Est. time left", 90), ("My reports", 76))


def campaign_headings():
    title, values = QHBoxLayout(), QHBoxLayout()
    title.addWidget(_label("Campaign"))
    values.setSpacing(18)
    for caption, width in _COLUMNS:
        label = _label(caption)
        label.setMinimumWidth(width)
        values.addWidget(label)
    header = _CampaignRow(title, values, QHBoxLayout(), [])
    header.row.setContentsMargins(16, 2, 16, 0)
    return header


class _CampaignRow(QWidget):
    """The shared header and rows use the same proportions, including the action column."""
    def __init__(self, title, values, actions, captions, art=None):
        super().__init__()
        self.captions = captions
        self.art = art
        self.values = values
        self.row = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(14)
        self.row.addLayout(title, 1)
        self.row.addLayout(values)
        self.buttons = QWidget()
        actions.setContentsMargins(0, 0, 0, 0)
        self.buttons.setLayout(actions)
        self.buttons.setMinimumWidth(182)
        self.row.addWidget(self.buttons)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = self.row.contentsRect().width()
        stacked = width < ROW_WIDTH
        for label in self.captions:
            label.setVisible(stacked)
        self.row.setDirection(QBoxLayout.Direction.TopToBottom if stacked else QBoxLayout.Direction.LeftToRight)
        if self.values.count():
            # Grow the progress bar with the window. Keep actions and counts aligned.
            roomy = width >= 1140
            self.row.setStretch(0, 5 if roomy else 1)
            self.row.setStretch(1, 5 if roomy else 0)
            self.buttons.setMinimumWidth(260 if width >= 1400 else 202 if roomy else 182)
            self.values.setStretch(0, 5 if roomy else 1)
            self.values.setStretch(1, 3 if roomy else 0)
            self.values.setStretch(2, 2 if roomy else 0)
        if self.art:
            edge = max(46, min(116, width // 16)) if not stacked else 46
            self.art.setFixedSize(edge * 4 // 3 if edge > 60 else edge, edge)


def campaign_map(c, box):
    total, done, verified = c["units"], completed_batches(c), c["verified"]
    fup, checked = c["followups"], c["verified_followups"]
    head = QHBoxLayout()
    head.addWidget(_label(percent(done, total), "bigProgress", wrap=False))
    head.addLayout(metrics([("Completed batches", f"{done:,} / {total:,}"),
                            ("Verified", f"{verified:,}"),
                            ("Est. time left", c.get("estimate", "—"))]), 1)
    box.addLayout(head)
    bar = BatchProgress()
    bar.sync(c)
    box.addWidget(bar)
    key = QHBoxLayout()
    for color, text in ((TEAL, f"{verified:,} verified"), (LILAC, f"{done-verified:,} awaiting verification")):
        label = _label("■  " + text, wrap=False)
        label.setStyleSheet(f"color:{color}")
        key.addWidget(label)
    key.addStretch()
    box.addLayout(key)
    group = max(1, math.ceil(total / 300))
    # Older servers do not split unverified reports by survey and follow-up.
    split_known = not fup or "completed_followups" in c or done == total
    follow_done = c.get("completed_followups", fup if done == total else checked)
    survey_done = done - follow_done if split_known else verified - checked
    for label, completed, confirmed, count in (("Survey", survey_done, verified-checked, total-fup),
                                                ("Follow-ups", follow_done, checked, fup)):
        if not count:
            continue
        line = QHBoxLayout()
        line.addWidget(_label(label, "campaignTitle"), 1)
        unit = "completed" if split_known else "verified"
        line.addWidget(_label(f"{completed:,} / {count:,} {unit}    ·    {percent(completed, count)}",
                              "bodyText", wrap=False))
        box.addLayout(line)
        box.addWidget(BatchMap(label, completed, confirmed, count, group))
    legend = _label(f"Each block represents up to {group:,} {'batch' if group == 1 else 'batches'}."
                    "   New follow-ups can add work.")
    legend.setToolTip(pace_hint(c))
    box.addWidget(legend)


class _Cover(CampaignArt):
    def __init__(self, campaign=None):
        super().__init__(campaign, session=True)
        self.setToolTip("Artist’s impression")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setMinimumHeight(max(194, min(390, self.width() // 2)))


def campaign_card(c, join, start, active_campaign, show_details, *, detail=False, gpu=False, gpu_note=""):
    frame, box = panel()
    current = active_campaign == c["id"]
    frame.setProperty("running", current)
    frame.setProperty("summary", "members" in c and not detail)
    captions = []
    title = QHBoxLayout()
    art = _Cover(c) if detail else CampaignArt(c)
    if not detail:
        title.addWidget(art)
    name = QVBoxLayout()
    name.setSpacing(6)
    if not detail:
        name.addStretch()
    title_row = QHBoxLayout()
    title_row.setContentsMargins(0, 0, 0, 0)
    title_row.setSpacing(8)
    title_row.addWidget(_label(c["title"], "title" if detail else "campaignTitle"))
    if c.get("need_level") and c.get("need_label"):
        title_row.addWidget(NeedMeter(c["need_level"], c["need_label"], c.get("need_reason", "")),
                            0, Qt.AlignmentFlag.AlignVCenter)
    title_row.addStretch(1)
    name.addLayout(title_row)
    status = "Active" if current else "Joined" if c["joined"] and c["state"] == "open" else c["state"].capitalize()
    units = c["units"]
    hardware = _hardware_label(c.get("hardware", ["CPU"]))
    is_compat = compatible(c, gpu=gpu)
    is_nea = c.get("engine_version") == "cast-nea-track-v1"
    is_binary = c.get("engine_version") == "cast-tess-eb-v1"
    is_tess = is_binary or c.get("engine_version") == "cast-tess-diff-v1"
    is_solar = c.get("engine_version") == "cast-solar-survey-v1"
    size = "0.25" if is_solar else "1.71" if is_tess else "1.92"
    size_label = (f"{size} GB max" if "members" in c and not detail else f"Up to {size} GB per batch")
    subtitle = _label(f"{status} · {hardware} · {size_label}", "joined" if current else "subtle")
    subtitle.setToolTip(f"Up to {size} GB per survey batch, excluding retries")
    name.addWidget(subtitle)
    title.addLayout(name, 1)
    values = QHBoxLayout()
    values.setSpacing(18)
    top = QHBoxLayout()
    top.setSpacing(5)
    can_restart = c["joined"] and c["state"] == "open" and is_compat and "members" in c
    finished = campaign_finished(c)
    if finished and not current and not c.get("permanent"):
        if detail and c["joined"]:
            leave = _button("Leave", lambda: join(c), "segment")
            leave.setEnabled(not active_campaign)
            top.addWidget(leave)
    elif can_restart:
        button = _button("View worker" if current else "Start", lambda:start(c["id"]), "primary")
        button.setEnabled(not active_campaign or current)
        top.addWidget(button)
    elif c["joined"] or (c["state"]=="open" and is_compat):
        caption = "Leave" if c["joined"] else "Join & start"
        button = _button(caption,lambda:join(c),"" if c["joined"] else "primary")
        button.setText(caption.replace("&", "&&"))
        button.setEnabled(not active_campaign)
        if active_campaign:
            button.setToolTip("Stop the worker before changing campaigns.")
        button.setAccessibleName(f"{caption} {c['title']}")
        top.addWidget(button)
    if "members" in c:
        if not detail:
            details_button = _button("Details", lambda: show_details(c["id"]), "segment")
            details_button.setAccessibleName("Details for " + c["title"])
            top.addWidget(details_button)
            done = completed_batches(c)
            block = QVBoxLayout()
            block.setSpacing(8)
            block.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            line = QHBoxLayout()
            line.addWidget(_label(f"{done:,} / {units:,}", "bodyText", wrap=False), 1)
            line.addWidget(_label(percent(done, units), "joined", wrap=False))
            block.addLayout(line)
            bar = BatchProgress()
            bar.sync(c)
            bar.setMinimumWidth(_COLUMNS[0][1])
            block.addWidget(bar)
            block.addWidget(_label(f"■  {c['verified']:,} verified", "positive"))
            captions.append(_label(_COLUMNS[0][0]))
            block.addWidget(captions[-1])
            values.addLayout(block, 1)
            for text, (caption, width) in zip((c.get("estimate", "—"), f"{c['my_reports']:,}"), _COLUMNS[1:]):
                column = QVBoxLayout()
                value = _label(text, "positive" if text == "Finished" else "bodyText")
                value.setMinimumWidth(width)
                if caption == "Est. time left":
                    value.setToolTip(pace_hint(c))
                column.addWidget(value)
                value.setAccessibleName(f"{caption} · {text}")
                captions.append(_label(caption))
                column.addWidget(captions[-1])
                values.addLayout(column)
        elif can_restart and not active_campaign and (not finished or c.get("permanent")):
            top.addWidget(_button("Leave", lambda: join(c), "segment"))
    else:
        name.addWidget(_label(f"{units:,} batches"))
    if detail:
        columns = ResearchColumns()
        box.addWidget(columns)
        hero = QVBoxLayout(art)
        hero.setContentsMargins(22, 24, 22, 22)
        hero.setSpacing(16)
        title.addStretch(1)
        title.setStretch(0, 2)
        hero.addLayout(title)
        hero.addStretch()
        top.addStretch()
        hero.addLayout(top)
        columns.add_summary(art)
        box = columns.rows
    else:
        name.addStretch()
        box.addWidget(_CampaignRow(title, values, top, captions, art))
    if c.get("archive_mode") == "both" and not is_nea and not is_tess and not is_solar:
        box.addWidget(_label("DECam follow-up · Up to 6.2 GB, one exposure at a time.", "amber"))
    if not is_compat:
        reason = gpu_note or "These tasks require a compatible NVIDIA GPU with CUDA driver support."
        box.addWidget(_label(reason, "negative"))
    if "members" in c:
        if not detail:
            return frame
        campaign_map(c, box)
        columns.summary.addLayout(metrics([("Your reports", f"{c['my_reports']:,}"),
                                            ("Open to others" if finished else "Open runs across network", f"{c['available']:,}"),
                                            ("Runs under review", f"{c['pending']:,}")]))
        if finished:
            columns.add_summary(_label(pace_hint(c), "positive"))
        box.addWidget(_label("Science, credits and participants", "campaignTitle"))
    if c.get("objective"):
        box.addWidget(_label(c["objective"],"bodyText"))
    if is_binary and not c.get("objective"):
        box.addWidget(_label("Search TESS images for repeated eclipses in binary stars.", "bodyText"))
    elif is_tess and not c.get("objective"):
        box.addWidget(_label("Search NASA TESS full-frame image tiles for transiting exoplanets using true differential photometry, "
                             "quiet comparison ensembles, inverted-flux controls, and pixel-level centroid vetting.", "bodyText"))
    elif is_nea and not c.get("objective"):
        box.addWidget(_label("Search high-cadence DECam and ZTF telescope sequences for fast-moving near-Earth asteroids "
                             "using GPU synthetic tracking. Your computer checks multiple speed bands and time-shuffled controls.", "bodyText"))
    elif is_solar and not c.get("objective"):
        box.addWidget(_label("Scan SOHO, GOES-19 CCOR-1, NASA PUNCH, STEREO, Parker Solar Probe and Solar Orbiter "
                             "sequences for near-Sun comets and inner-heliosphere asteroids.", "bodyText"))
    elif (not is_nea) and (not is_tess) and (not is_solar) and ("ZTF" in c["title"] or c.get("copies")) and "Zwicky Transient Facility" not in (c.get("objective") or ""):
        box.addWidget(_label("Help look for asteroids in images from the Zwicky Transient Facility (ZTF). "
                             "Your computer looks for objects that move against the background stars.","bodyText"))
    if "members" in c:
        def rate(field, default=0):
            values = c.get("rates", {}).get(field) or [c.get(field, default)]
            return " / ".join(f"{n:,}" for n in values)
        rates = [f"Initial search {rate('survey_rc')} RC"]
        if is_solar:
            if c["archive_mode"] != "off":
                rates.append(f"Cross-observatory follow-up {rate('tess_rc', 80)} RC")
        elif is_tess:
            if c["archive_mode"] != "off":
                rates.append(f"TESS follow-up {rate('tess_rc', 50)} RC")
        else:
            if c["archive_mode"]!="off":
                rates.append(f"ZTF follow-up {rate('ztf_rc')} RC")
            if c["archive_mode"]=="both":
                rates.append(f"Dark Energy Camera follow-up {rate('decam_rc')} RC")
        price = "Research credits per completed search   ·   "+"   ·   ".join(rates) if c["survey_rc"] else "Practice campaign without points"
        box.addWidget(_label(price,"joined"))
        box.addLayout(metrics([("Joined now",f"{c['members']:,}"),("People who submitted",f"{c['finished']:,}"),
                                ("Accepted runs",f"{c['accepted']:,} / {c['runs']:,}")]))
        box.addWidget(progress("Accepted runs",c["accepted"],c["runs"]))
    if c.get("catalog_enabled"):
        if is_solar:
            box.addWidget(_label("CAst screens moving candidates against JPL planet ephemerides and known Sungrazer comet catalogs."))
        elif is_tess:
            box.addWidget(_label("CAst checks vetted transit candidates against NASA Exoplanet Archive, ExoFOP-TESS, "
                                 "eclipsing binary catalogs, and Gaia DR3."))
        else:
            box.addWidget(_label("CAst sends positions and observation times to NASA’s Jet Propulsion Laboratory "
                                 "and the Minor Planet Center to check for known objects."))
    if "members" not in c:
        return frame
    details = QWidget()
    lay = QVBoxLayout(details)
    lay.setContentsMargins(0,4,0,2)
    lay.setSpacing(7)
    lay.addLayout(metrics([("People assigned",f"{c['holders']:,}"),("Assigned PCs",f"{c['devices']:,}"),
                            ("Awaiting verification",f"{completed_batches(c) - c['verified']:,}")]))
    lay.addWidget(_label(
        "Two members independently check each new batch. If the comparison is inconclusive, a third member can check the same data."
        if c.get("copies")==2 else "One run per batch", "bodyText"))
    if c["archive_mode"]!="off":
        lay.addWidget(_label(
            "When CAst finds an unmatched transit candidate, it checks other TESS sectors that observed the same star and queues compact follow-up cutouts."
            if is_tess else
            "When CAst estimates an object's path, it looks for other nights when a telescope "
            "photographed that part of the sky. Each new set of images can add a follow-up task."))
    if c.get("copies") and "pairs" in c and not is_binary:
        if is_solar:
            lay.addWidget(_label(f"Solar candidates   {c['pairs']:,}     ·     Unmatched leads   {c['fitted']:,}"
                                 f"     ·     Cross-observatory links   {c['refined']:,}", "bodyText"))
        elif is_tess:
            lay.addWidget(_label(f"Transit candidates   {c['pairs']:,}     ·     Unmatched leads   {c['fitted']:,}"
                                 f"     ·     Multi-sector confirmed   {c['refined']:,}","bodyText"))
        else:
            lead_caption = ("Asteroid leads" if c.get("permanent") else
                            "NEA candidates triaged" if is_nea else "Possible matches across two nights")
            lay.addWidget(_label(f"{lead_caption}   {c['pairs']:,}     ·     First estimates of an orbit   {c['fitted']:,}"
                                 f"     ·     Orbits updated with more observations   {c['refined']:,}","bodyText"))
    if is_compat:
        if (is_nea or is_solar) and gpu and gpu_note:
            label = "GPU/CPU worker" if is_solar else "GPU worker"
            lay.addWidget(_label(f"{label}   ·   {gpu_note}"))
        else:
            n = available_cpus()
            lay.addWidget(_label(f"CPU worker   ·   {n} logical CPU{'s' if n != 1 else ''} available on this PC"))
    if c["joined"] or c["my_reports"]:
        pending = f"   ·   {c['my_pending']:,} RC pending" if c["my_pending"] else ""
        lay.addWidget(_label(f"Your work   ·   {c['my_reports']:,} reports   ·   {c['my_rc']:,} RC earned{pending}","joined"))
    lay.addWidget(_label("People who submitted includes former members. "
                         "An assigned PC may be paused. Open runs are shared across the campaign."))
    box.addWidget(details)
    return frame


def personal_summary(data):
    t = data["totals"]
    points = t["earned"]
    pos = max(i for i,(threshold,_) in enumerate(RANKS) if points>=threshold)
    card,box = panel()
    line = QHBoxLayout()
    line.addWidget(_label("YOUR RESEARCH CREDITS","eyebrow"),1)
    line.addWidget(_label(RANKS[pos][1],"joined"))
    box.addLayout(line)
    activity = (("Pending credits",f"{t['pending']:,} RC") if t["pending"]
                else ("Reports submitted", f"{t['reports']:,}"))
    box.addLayout(metrics([("Earned",f"{points:,} RC"),activity,
                            ("Credited runs",f"{t['credited']:,}")]))
    team = next((r["name"] for r in data["teams"] if r["mine"]),"Independent")
    standing = ("Network rank #"+str(1+sum(r["earned"]>points for r in data["people"]))
                if points else "Unranked")
    box.addWidget(_label(f"{standing}   ·   {team}","bodyText"))
    if pos+1<len(RANKS):
        target,title = RANKS[pos+1]
        box.addWidget(progress("Progress toward "+title,points,target))
        reports = "report" if t["reports"] == 1 else "reports"
        followups = "follow-up" if t["followups"] == 1 else "follow-ups"
        box.addWidget(_label(f"{target-points:,} RC to {title}   ·   {t['reports']:,} career {reports}   ·   "
                             f"{t['followups']:,} credited {followups}"))
    badges = [(t["credited"]>=1, "First Light", "1 credited run"),
              (t["credited"]>=100, "Night Owl", "100 credited runs"),
              (t["credited"]>=1000, "Survey Veteran", "1,000 credited runs"),
              (points>=1000000, "Millionaire", "1,000,000 RC")]
    if t["credited"]:
        earned = QGridLayout()
        for i,(_,name,caption) in enumerate(b for b in badges if b[0]):
            badge = _label(name+"   ·   "+caption,"hardware")
            earned.addWidget(badge,i//2,i%2)
        box.addLayout(earned)
    else:
        box.addWidget(_label("First Light unlocks with your first credited run.","joined"))
    box.addWidget(_label("The credit rate is the same whether or not a search finds a candidate. Only earned RC count toward rank."))
    return card


class _CommunityCover(_Cover):
    """Member context sits next to the directory on wide screens."""

    def __init__(self, caption, title, detail):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 22, 24, 24)
        box.setSpacing(10)
        box.addWidget(_label(caption, "eyebrow"))
        box.addStretch()
        box.addWidget(_label(title, "title"))
        box.addWidget(_label(detail, "bodyText"))



class _RankBanner(CampaignArt):
    def __init__(self, caption, title, detail):
        super().__init__(banner=True)
        box = QVBoxLayout(self)
        box.setContentsMargins(28, 23, 24, 24)
        box.setSpacing(6)
        tagline = _label(caption, "eyebrow")
        tagline.setStyleSheet("color:#ffda98;")
        box.addWidget(tagline)
        self.title = _label(title)
        box.addWidget(self.title)
        box.addWidget(_label(detail, "bodyText"))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        size = max(26, min(54 if self.width() >= WIDE_WIDTH else 42, self.width() // 24))
        self.title.setStyleSheet(f"font-family: Georgia, serif; font-size:{size}px; color:#fffaf1;")
        self.setMinimumHeight(max(146, min(310, self.width() // 6)))


class Community:
    def __init__(self,tabs,send):
        self.send = send
        self.data = {}
        self.board,self.team_page = QWidget(), QWidget()
        board = QVBoxLayout(self.board)
        team = QVBoxLayout(self.team_page)
        self.scope = QComboBox()
        self.scope.addItems(["Researchers","Teams"])
        self.scope.setAccessibleName("Ranking category")
        self.period = QComboBox()
        self.period.addItems(["All time","This week"])
        self.period.setAccessibleName("Ranking period")
        controls = QHBoxLayout()
        for control in (self.scope, self.period):
            control.setMaximumWidth(280)
            controls.addWidget(control, 1)
        controls.addStretch()
        board.addLayout(controls)
        self.rank_view = QWidget()
        self.rank_view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.ranks = QVBoxLayout(self.rank_view)
        self.ranks.setContentsMargins(0, 0, 6, 12)
        self.ranks.setSpacing(12)
        self.ranks.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.team_view = ResearchColumns()
        for outer, view in ((board, self.rank_view), (team, self.team_view)):
            outer.setContentsMargins(0, 14, 0, 0)
            outer.addWidget(_scroll(view), 1)
        tabs.addTab(self.board,"Rankings")
        tabs.addTab(self.team_page,"Teams")
        self.scope.currentIndexChanged.connect(self.rankings)
        self.period.currentIndexChanged.connect(self.rankings)

    def update(self,data):
        self.data = data
        self.rankings()
        self.team_view.clear()
        if not data:
            self.period.setCurrentIndex(0)
            self.scope.setCurrentIndex(0)
            return
        teams = data["teams"]
        current = next((t for t in teams if t["mine"]),None)
        name = current["name"] if current else "Independent"
        stats = (f"{current['members']:,} {'member' if current['members']==1 else 'members'}   ·   {current['earned']:,} RC earned"
                 if current else "You’re contributing on your own.")
        self.team_view.add_summary(_CommunityCover("YOUR TEAM", name, stats))
        header, box = panel()
        box.addWidget(_label("Team membership", "campaignTitle"))
        box.addWidget(_label("Join one team at a time. Your personal points stay with you. "
                             "Your credits also count toward the team you belonged to at submission."))
        if current:
            box.addWidget(_button("Leave team", lambda: self.leave(current)), 0, Qt.AlignmentFlag.AlignLeft)
        elif not any(t["founded"] for t in teams):
            box.addWidget(_button("Create team", self.create_team, "primary"), 0, Qt.AlignmentFlag.AlignLeft)
        else:
            box.addWidget(_label("You can rejoin your team or join another. Each member may found one team."))
        self.team_view.add_summary(header)
        self.team_view.add_row(_label(f"Private network   ·   {len(teams):,} {'team' if len(teams)==1 else 'teams'}","campaignTitle"))
        for t in teams:
            count = t["members"]
            card,line = self.row(t["name"],f"{count:,} {'member' if count==1 else 'members'}   ·   {t['earned']:,} RC",t["mine"])
            if not current:
                line.addWidget(_button("Join",lambda checked=False,tid=t["id"]:self.send("community",body=dict(operation="join",team=tid))))
            elif t["mine"]:
                line.addWidget(_label("Your team","joined"))
            self.team_view.add_row(card)
        if not teams:
            self.team_view.add_row(_label("No teams yet. Create a team to get started."))

    @staticmethod
    def row(name,sub,mine):
        card = QFrame()
        card.setObjectName("highlight" if mine else "campaign")
        line = QHBoxLayout(card)
        line.setContentsMargins(18, 15, 18, 15)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(_label(name,"campaignTitle"))
        text.addWidget(_label(sub))
        line.addLayout(text,1)
        return card,line

    def _rank_row(self, widget):
        self.ranks.addWidget(widget)
        widget.show()

    def rankings(self):
        clear_rows(self.ranks)
        if not self.data:
            return
        teams = self.scope.currentIndex()==1
        key = "weekly" if self.period.currentIndex() else "earned"
        rows = self.data["teams" if teams else "people"]
        ordered = sorted(rows,key=lambda r:(-r[key],r["name"].casefold()))
        me = next((r for r in rows if r["mine"]), None)
        period = "this week" if key == "weekly" else "all time"
        if me:
            place = 1 + sum(r[key] > me[key] for r in rows)
            position = f"Rank #{place}" if me[key] else "Unranked"
            title = me["name"]
            detail = f"{position}   ·   {me[key]:,} RC {period}"
        else:
            title = "Team rankings" if teams else "Researcher rankings"
            detail = f"{len(rows):,} {'teams' if teams else 'researchers'}   ·   {period.capitalize()}"
        caption = "YOUR TEAM" if teams else "YOUR RANKING"
        self._rank_row(_RankBanner(caption if me else "ACROSS THE NETWORK", title, detail))
        self._rank_row(_label("Week starts Monday at 00:00 UTC. Credits count when awarded." if key=="weekly"
                              else "All earned credits   ·   Equal scores share a rank"))
        rank,last = 0,None
        for i,r in enumerate(ordered,1):
            if last!=r[key]:
                rank,last=i,r[key]
            suffix = ("   ·   Your team" if teams else "   ·   You") if r["mine"] else ""
            card,line = self.row(r["name"],(f"#{rank}" if last else "Unranked")+suffix,r["mine"])
            line.addWidget(_label(f"{last:,} RC","number"))
            self._rank_row(card)
        if not rows:
            self._rank_row(_label("No teams yet." if teams else "No scores available."))

    def create_team(self):
        name, ok = QInputDialog.getText(self.team_page, "Create and join a team",
                                        "Team name (2–48 characters) visible to private members")
        if ok:
            self.send("community", body=dict(operation="create", name=name.strip()))

    def leave(self,team):
        if QMessageBox.question(self.team_page,"Leave team","Leave this team? Earlier submissions keep their original team.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)==QMessageBox.StandardButton.Yes:
            self.send("community",body=dict(operation="leave",team=team["id"]))
