"""Campaign participation, personal research credits and private community views."""
import random
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QRadialGradient
from PySide6.QtWidgets import (
    QFrame, QLabel, QPushButton, QScrollArea, QProgressBar, QWidget, QGridLayout, QHBoxLayout,
    QVBoxLayout, QComboBox, QInputDialog, QMessageBox,
)
from photometry_app.core.research_cpu import available_cpus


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


class FieldIcon(QWidget):
    """A small decorative star field, stable for a given campaign."""
    def __init__(self, key, *, banner=False):
        super().__init__()
        self.key = key
        self.banner = banner
        if banner:
            self.setMinimumHeight(44)
            self.setMaximumHeight(280)
        else:
            self.setFixedSize(46, 46)

    def paintEvent(self,event):
        rng = random.Random(self.key)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        shade = (QRadialGradient(width * .42, height * .6, width * .65)
                 if self.banner else QRadialGradient(20, 24, 33))
        shade.setColorAt(0,QColor(rng.choice(["#29577a","#245e65","#514578"])))
        shade.setColorAt(1,QColor("#0a1422"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(shade)
        p.drawRoundedRect(self.rect(),7,7)
        for _ in range(400 if self.banner else 94):
            x = rng.uniform(3, width - 3)
            y = rng.uniform(3, height - 3)
            if self.banner and rng.random() < .55:
                y = rng.gauss(height * (.85 - .7 * x / width), 12)
            center = QPointF(x, y)
            size = rng.random() ** (12 if self.banner else 6)
            if size>.75:
                glow = QRadialGradient(center,5)
                glow.setColorAt(0,QColor("#c9ebff"))
                glow.setColorAt(1,QColor(120,190,255,0))
                p.setBrush(glow)
                p.drawEllipse(center,5.,5.)
            p.setBrush(QColor(221,242,255,round(100+155*size)))
            p.drawEllipse(center,.34+size,.34+size)
        p.end()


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


def campaign_card(c, join, expanded, start, active_campaign, *, gpu=False, gpu_note=""):
    frame, box = panel()
    top = QHBoxLayout()
    top.setSpacing(12)
    top.addWidget(FieldIcon(c["id"]))
    name = QVBoxLayout()
    name.setSpacing(3)
    name.addWidget(_label(c["title"],"campaignTitle"))
    status = c["state"].capitalize() + ("   ·   Joined" if c["joined"] else "")
    units = c["units"]
    name.addWidget(_label(f"{status}   ·   {units:,} {'batch' if units == 1 else 'batches'}",
                          "joined" if c["joined"] else "subtle"))
    top.addLayout(name,1)
    hw_list = c.get("hardware", ["CPU"])
    hardware = _hardware_label(hw_list)
    top.addWidget(_label(hardware,"hardware"),0,Qt.AlignmentFlag.AlignVCenter)
    is_compat = compatible(c, gpu=gpu)
    is_nea = c.get("engine_version") == "cast-nea-track-v1"
    is_binary = c.get("engine_version") == "cast-tess-eb-v1"
    is_tess = is_binary or c.get("engine_version") == "cast-tess-diff-v1"
    can_restart = c["joined"] and c["state"] == "open" and is_compat and "members" in c
    if can_restart:
        current = active_campaign == c["id"]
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
    box.addLayout(top)
    if not is_compat:
        reason = gpu_note or "These tasks require a compatible NVIDIA GPU with CUDA driver support."
        box.addWidget(_label(reason, "negative"))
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
    elif (not is_nea) and (not is_tess) and ("ZTF" in c["title"] or c.get("copies")) and "Zwicky Transient Facility" not in (c.get("objective") or ""):
        box.addWidget(_label("Help look for asteroids in images from the Zwicky Transient Facility (ZTF). "
                             "Your computer looks for objects that move against the background stars.","bodyText"))
    if "members" in c:
        rates = [f"Initial search {c['survey_rc']:,} RC"]
        if is_tess:
            if c["archive_mode"] != "off":
                rates.append(f"TESS follow-up {c.get('tess_rc', 50):,} RC")
        else:
            if c["archive_mode"]!="off":
                rates.append(f"ZTF follow-up {c['ztf_rc']:,} RC")
            if c["archive_mode"]=="both":
                rates.append(f"Dark Energy Camera follow-up {c['decam_rc']:,} RC")
        price = "Research credits per completed search   ·   "+"   ·   ".join(rates) if c["survey_rc"] else "Practice campaign without points"
        box.addWidget(_label(price,"joined"))
        box.addLayout(metrics([("Joined now",f"{c['members']:,}"),("People who submitted",f"{c['finished']:,}"),
                                ("Accepted runs",f"{c['accepted']:,} / {c['runs']:,}")]))
        box.addWidget(progress("Accepted runs",c["accepted"],c["runs"]))
    # Accepted archive payloads, excluding retries and catalog queries. A TESS
    # tile has at most 64² pixels × 50,000 cadences × 8 bytes plus FITS metadata.
    survey_size = "1.71" if is_tess else "1.92"
    box.addWidget(_label(f"Survey images   ·   Up to {survey_size} GB per batch before retries"))
    if c.get("archive_mode")=="both" and not is_nea and not is_tess:
        box.addWidget(_label("A Dark Energy Camera follow-up can download up to 6.2 GB, one exposure at a time.", "amber"))
    if c.get("catalog_enabled"):
        if is_tess:
            box.addWidget(_label("CAst checks vetted transit candidates against NASA Exoplanet Archive, ExoFOP-TESS, "
                                 "eclipsing binary catalogs, and Gaia DR3."))
        else:
            box.addWidget(_label("CAst sends positions and observation times to NASA’s Jet Propulsion Laboratory "
                                 "and the Minor Planet Center to check for known objects."))
    if "members" not in c:
        return frame
    bottom = QHBoxLayout()
    slots = c["available"]
    bottom.addWidget(_label(f"{slots:,} {'run' if slots==1 else 'runs'} available   ·   {c['pending']:,} under review"),1)
    if can_restart and not active_campaign:
        bottom.addWidget(_button("Leave",lambda:join(c),"segment"))
    more = _button("Details",None,"segment")
    more.setCheckable(True)
    more.setAccessibleName("Details for "+c["title"])
    bottom.addWidget(more)
    box.addLayout(bottom)
    details = QWidget()
    lay = QVBoxLayout(details)
    lay.setContentsMargins(0,4,0,2)
    lay.setSpacing(7)
    lay.addLayout(metrics([("People assigned",f"{c['holders']:,}"),("Assigned PCs",f"{c['devices']:,}"),
                            ("Verified batches",f"{c['verified']:,} / {c['units']:,}")]))
    lay.addWidget(_label("Two independent runs per batch" if c.get("copies")==2 else "One run per batch","bodyText"))
    if c["archive_mode"]!="off":
        lay.addWidget(_label(f"Survey verified   {c['verified']-c['verified_followups']:,} / {c['units']-c['followups']:,}"
                             f"     ·     Follow-up verified   {c['verified_followups']:,} / {c['followups']:,}"))
        lay.addWidget(_label(
            "When CAst finds an unmatched transit candidate, it checks other TESS sectors that observed the same star and queues compact follow-up cutouts."
            if is_tess else
            "When CAst estimates an object's path, it looks for other nights when a telescope "
            "photographed that part of the sky. Each new set of images can add a follow-up task."))
    if c.get("copies") and "pairs" in c and not is_binary:
        if is_tess:
            lay.addWidget(_label(f"Transit candidates   {c['pairs']:,}     ·     Unmatched leads   {c['fitted']:,}"
                                 f"     ·     Multi-sector confirmed   {c['refined']:,}","bodyText"))
        else:
            lead_caption = "NEA candidates triaged" if is_nea else "Possible matches across two nights"
            lay.addWidget(_label(f"{lead_caption}   {c['pairs']:,}     ·     First estimates of an orbit   {c['fitted']:,}"
                                 f"     ·     Orbits updated with more observations   {c['refined']:,}","bodyText"))
    if is_compat:
        if is_nea and gpu and gpu_note:
            lay.addWidget(_label(f"GPU worker   ·   {gpu_note}"))
        else:
            n = available_cpus()
            lay.addWidget(_label(f"CPU worker   ·   {n} logical CPU{'s' if n != 1 else ''} available on this PC"))
    if c["joined"] or c["my_reports"]:
        pending = f"   ·   {c['my_pending']:,} RC pending" if c["my_pending"] else ""
        lay.addWidget(_label(f"Your work   ·   {c['my_reports']:,} reports   ·   {c['my_rc']:,} RC earned{pending}","joined"))
    lay.addWidget(_label("People who submitted includes former members. "
                         "An assigned PC may be paused. Available runs are shared across the campaign."))
    box.addWidget(details)
    def toggle(on):
        (expanded.add if on else expanded.discard)(c["id"])
        details.setVisible(on)
        more.setText("Less" if on else "Details")
    more.toggled.connect(toggle)
    details.hide()
    more.setChecked(c["id"] in expanded)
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
        box.addWidget(_label(f"{target-points:,} RC to {title}   ·   {t['reports']:,} career reports   ·   "
                             f"{t['followups']:,} credited follow-ups"))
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


class Community:
    def __init__(self,tabs,send):
        self.send = send
        self.nickname = ""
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
        controls.addWidget(self.scope,1)
        controls.addWidget(self.period,1)
        board.addLayout(controls)
        for page,outer,attr in ((self.board,board,"rank_rows"),(self.team_page,team,"team_rows")):
            outer.setContentsMargins(0,14,0,0)
            content = QWidget()
            rows = QVBoxLayout(content)
            rows.setContentsMargins(0,0,6,0)
            rows.setSpacing(8)
            setattr(self,attr,rows)
            outer.addWidget(_scroll(content),1)
        tabs.addTab(self.board,"Rankings")
        tabs.addTab(self.team_page,"Teams")
        self.scope.currentIndexChanged.connect(self.rankings)
        self.period.currentIndexChanged.connect(self.rankings)

    def update(self,data):
        self.data = data
        self.rankings()
        clear_rows(self.team_rows)
        if not data:
            self.period.setCurrentIndex(0)
            self.scope.setCurrentIndex(0)
            return
        teams = data["teams"]
        current = next((t for t in teams if t["mine"]),None)
        header,box = panel()
        box.addWidget(_label("YOUR TEAM","eyebrow"))
        box.addWidget(_label(current["name"] if current else "Independent","campaignTitle"))
        box.addWidget(_label("Join one team at a time. Your personal points stay with you. "
                             "Your credits also count toward the team you belonged to at submission."))
        if current:
            box.addWidget(_button("Leave team",lambda:self.leave(current)))
        elif not any(t["founded"] for t in teams):
            box.addWidget(_button("Create team",lambda:self.name(True),"primary"))
        else:
            box.addWidget(_label("You can rejoin your team or join another. Each member may found one team."))
        self.team_rows.addWidget(header)
        self.team_rows.addWidget(_label(f"Private network   ·   {len(teams):,} {'team' if len(teams)==1 else 'teams'}","campaignTitle"))
        for t in teams:
            count = t["members"]
            card,line = self.row(t["name"],f"{count:,} {'member' if count==1 else 'members'}   ·   {t['earned']:,} RC",t["mine"])
            if not current:
                line.addWidget(_button("Join",lambda checked=False,tid=t["id"]:self.send("community",body=dict(operation="join",team=tid))))
            elif t["mine"]:
                line.addWidget(_label("Your team","joined"))
            self.team_rows.addWidget(card)
        self.team_rows.addStretch()

    @staticmethod
    def row(name,sub,mine):
        card = QFrame()
        card.setObjectName("highlight" if mine else "campaign")
        line = QHBoxLayout(card)
        line.setContentsMargins(14,10,14,10)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(_label(name,"campaignTitle"))
        text.addWidget(_label(sub))
        line.addLayout(text,1)
        return card,line

    def rankings(self):
        clear_rows(self.rank_rows)
        if not self.data:
            return
        teams = self.scope.currentIndex()==1
        key = "weekly" if self.period.currentIndex() else "earned"
        rows = self.data["teams" if teams else "people"]
        ordered = sorted(rows,key=lambda r:(-r[key],r["name"].casefold()))
        if not teams:
            me = next((r for r in rows if r["mine"]),None)
            card,box = panel()
            box.addWidget(_label("Your ranking name   ·   "+me["name"] if me else "Network rankings","campaignTitle"))
            box.addWidget(_label("All members appear here. Use a nickname or an anonymous handle. Your credits stay the same."))
            actions = QHBoxLayout()
            actions.addWidget(_button("Change nickname",lambda:self.name(False)))
            if me and not me.get("anonymous"):
                actions.addWidget(_button("Use anonymous handle",lambda:self.send("community",body=dict(operation="hide"))))
            box.addLayout(actions)
            self.rank_rows.addWidget(card)
        self.rank_rows.addWidget(_label("Week starts Monday at 00:00 UTC. Credits count when awarded." if key=="weekly"
                                        else "All earned credits   ·   Equal scores share a rank"))
        rank,last = 0,None
        for i,r in enumerate(ordered,1):
            if last!=r[key]:
                rank,last=i,r[key]
            suffix = ("   ·   Your team" if teams else "   ·   You") if r["mine"] else ""
            card,line = self.row(r["name"],(f"#{rank}" if last else "Unranked")+suffix,r["mine"])
            line.addWidget(_label(f"{last:,} RC","number"))
            self.rank_rows.addWidget(card)
        if not rows:
            self.rank_rows.addWidget(_label("No teams yet." if teams else "No scores available."))
        self.rank_rows.addStretch()

    def name(self,team):
        title = "Create and join a team" if team else "Publish a ranking nickname"
        label = ("Team name (2–48 characters)" if team else "Nickname (2–32 characters)") + " visible to private members"
        name,ok = QInputDialog.getText(self.team_page if team else self.board,title,label,text="" if team else self.nickname)
        if ok:
            self.send("community",body=dict(operation="create" if team else "publish", name=name.strip()))

    def leave(self,team):
        if QMessageBox.question(self.team_page,"Leave team","Leave this team? Earlier submissions keep their original team.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)==QMessageBox.StandardButton.Yes:
            self.send("community",body=dict(operation="leave",team=team["id"]))
