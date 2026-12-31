"""Member account and campaign controls for the private CAst network."""
from __future__ import annotations

import math
import os
import random
import re
from datetime import datetime
from functools import partial
from time import monotonic
from uuid import UUID

from PySide6.QtCore import QEvent, QPointF, QSignalBlocker, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QBoxLayout, QButtonGroup, QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
    QComboBox, QSpinBox, QProgressBar, QTabWidget, QInputDialog, QGridLayout,
)

from photometry_app.core.research_gpu import GpuCapability, cached_gpu_capability
from photometry_app.core.research_storage import GB, results_size
from photometry_app.ui.launcher_navigation import launcher_content_width
from photometry_app.ui.research_art import CampaignArt, campaign_family
from photometry_app.ui.research_community import (
    _button, _label, _scroll, clear_rows, Community, campaign_card, campaign_headings, compatible,
    personal_summary, ResearchColumns, ROW_WIDTH, WIDE_STYLE, WIDE_WIDTH,
)
from photometry_app.ui.research_connection import ResearchConnection
from photometry_app.ui.research_controls import LoadControls, WorkerTray
from photometry_app.ui.research_journal import ObservingJournal, report_key
from photometry_app.ui.research_login import member_vault
from photometry_app.ui.research_overview import ResearchOverview
from photometry_app.ui.research_progress import CampaignPace, campaign_finished, campaign_for_display, session_estimate
from photometry_app.ui.research_session import ActivityLog, CampaignSummary, SessionDock
from photometry_app.ui.research_visuals import SessionBar
from photometry_app.ui.research_language import observations, report_summary, research_finding, stage_text
from photometry_app.ui.research_run import POLL_SECONDS, WorkerRun, seconds_left
from photometry_app.ui.research_storage import (
    RECONCILE_CHUNK, ReconcileClean, ReconcileScan, cleanup_on_startup, reconcile_history,
)
from photometry_app.ui.research_job import ENGINE, SUPPORTED_ENGINES, WORKER_UNAVAILABLE


_STYLE = """
QDialog#researchNetwork, QWidget#networkBody {background: #101b2a;}
QCheckBox {color: #d9e6f5; font-size: 13px;}
QLabel {color: #eff5fb; font-size: 14px; background: transparent; border: none; padding: 0;}
QLabel#subtle {color: #adbed1; font-size: 13px;}
QLabel#bigProgress {font-size: 36px; font-weight: 600; color: #80ded8;}
QScrollArea#workerSettings, QScrollArea#workerSettings > QWidget > QWidget {background: #1b2a3e;}
QTextEdit#workerLog {color:#d9e6f5; background:transparent; border:none; font-size:14px;}
QFrame#campaign[running="true"] {background: #1a3445; border-color: #4a8d91;}
QPushButton#link {background: transparent; color: #83e5d5; padding: 3px 4px; border-color: transparent;}
QPushButton#link:hover {background: #213b50; color: white;}
QPushButton#link:checked {background: #274665;}
QPushButton#link:focus {border-color: #80ded8;}
QLabel#heading {font-size: 19px; font-weight: 600;}
QLabel#title {font-size: 26px; font-weight: 600; color: white;}
QLabel#eyebrow {font-size: 11px; font-weight: 700; letter-spacing: 1.5px; color: #85e2d9;}
QLabel#campaignTitle {font-size: 16px; font-weight: 600;}
QLabel#positive {color: #88e8d0; font-size: 13px;}
QLabel#negative {color: #ffb5a3; font-size: 13px;}
QLabel#joined {color: #8cebd5; font-weight: 600; font-size: 12px;}
QFrame#campaign {background: #1b2a3e; border: 1px solid #31455d; border-radius: 10px;}
QFrame#campaign:focus {border-color: #80ded8;}
QLabel#number {font-size: 18px; font-weight: 600; color: #f3f8ff;}
QLabel#hardware {font-size: 12px; font-weight: 600; background: #153e44; color: #8cebd5; border-radius: 6px; padding: 5px 9px;}
QLabel#amber {font-size: 13px; color: #ffd294;}
QFrame#highlight {background: #163843; border: 1px solid #62c4bb; border-radius: 10px;}
QFrame#switch {background: #0a1422; border: 1px solid #2b405a; border-radius: 9px;}
QPushButton {background: #1b2d42; color: #d9e6f5; font-size: 13px; font-weight: 600;
 border: 1px solid #3a506a; border-radius: 6px; padding: 8px 14px; min-height: 17px;}
QPushButton:hover {background: #263d57; border-color: #6089b1;}
QPushButton#researchCard {background: #1b2a3e; border: 1px solid #31455d; border-radius: 10px;
 padding: 0; min-height: 0;}
QPushButton#researchCard:checked {background: #193943; border-color: #427f83;}
QPushButton#researchCard:hover {background: #223b50; border-color: #75d5cd;}
QPushButton#researchCard:focus {border: 2px solid #8cebd5;}
QPushButton#researchCard:pressed {background: #163e49;}
QPushButton#segment {background: transparent; border-color: transparent; color: #b1c3da;}
QPushButton#segment:hover {color: white;}
QPushButton#segment:checked {background: #264464; color: white;}
QPushButton#primary {background: #80ded8; border-color: #80ded8; color: #0b2333;}
QPushButton#primary:hover {background: #9aeee6;}
QPushButton:focus, QPushButton#segment:focus, QPushButton#primary:focus {border-color: white;}
QPushButton:disabled, QPushButton#primary:disabled {color: #8a9caf; background: #243449; border-color: #324357;}
QLineEdit {background: #0b1523; color: #f2f7fd; border: 1px solid #3c5068; border-radius: 6px;
 padding: 8px 10px; min-height: 20px; font-size: 14px; selection-background-color: #305d87;}
QLineEdit:focus {border-color: #80ded8;}
QScrollBar:vertical {background: #101b2a; width: 10px; margin: 0;}
QScrollBar::handle:vertical {background: #415871; min-height: 22px; border-radius: 4px;}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height: 0;}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {background: transparent;}
QScrollArea, QScrollArea > QWidget > QWidget {border: none; background: #101b2a;}
QStackedWidget {background: transparent; border: none;}
QTabWidget::pane {border: none; border-top: 1px solid #31455d; background: #101b2a;}
QTabBar::tab {background: #101b2a; color: #adbed1; padding: 9px 14px; font-size: 14px;
 font-weight: 600; border-bottom: 2px solid transparent;}
QTabBar::tab:hover {background: #213c53; color: #ecffff; border-bottom-color: #528b9c;}
QTabBar::tab:selected {color: #8cebd5; border-bottom-color: #80ded8;}
QTabBar::tab:disabled {color: #75859a;}
QComboBox, QSpinBox {background: #0b1523; color: #eff5fb; padding: 6px 9px;
 border: 1px solid #3c5068; border-radius: 5px; font-size: 14px; min-height: 21px;}
QComboBox:disabled, QSpinBox:disabled {color: #98aabc;}
QComboBox QAbstractItemView {background: #16243a; color: #eff5fb; selection-background-color: #305d87;}
QProgressBar {border: none; background: #32465c; border-radius: 4px; min-height: 8px; max-height: 8px;}
QProgressBar::chunk {background: #80ded8; border-radius: 4px;}
QPushButton#stop:enabled {color: #ffc1b6; border-color: #80504e; background: #432f38;}
"""

_ATTRIBUTION = ("Your full name is required for discovery credit. Only you and administrators can see it in CAst. "
                "All members appear in rankings. Choose a public nickname or leave it blank for an anonymous handle.")


def _valid_name(value, single):
    return (bool(value) and value.isprintable() and "@" not in value and any(c.isalpha() for c in value)
            and (single or len(value.split()) > 1))


_MESSAGES = {
    "reset_code": "The code is invalid or expired. Check your email address and code, or request a new code.",
    "name_taken": "That name is unavailable. Choose another name.",
    "community_name": "Start with a letter or number. Use letters, numbers, spaces, dots, dashes or underscores.",
    "team_changed": "Membership changed. Refresh the team list.",
    "connect": "Could not connect securely to research.ogetay.com. Check your internet connection and try again.",
    "timeout": "The server took too long to respond and the connection timed out. Sign in again and try once more.",
    "server_timeout": "The server took too long to respond. Wait a moment and try again.",
    "lost": "Disconnected. Sign in again to check whether your last change was saved.",
    "protocol": "The research service returned an unexpected response. Reconnect to continue.",
    "credentials": "Sign-in failed. Check your email and password. Repeated failures temporarily lock sign-in.",
    "expired": "Your session ended. Please sign in again.",
    "pending": "Your application is awaiting approval. Try signing in later. You only need to apply once.",
    "fields": "Check your email address and the information you entered.",
    "limited": "Too many requests. Wait a moment and try again.",
    "unavailable": "This campaign has changed. Refresh to see its current status.",
    "device_limit": "The account has eight devices. Select an existing device.",
    "duplicate": "That device name is already in use. Choose another name.",
    "busy": "This device has unfinished work in another campaign.",
    "lease": "The assignment expired or was already returned.",
    "engine": "The worker needs a compatible CAst version.",
    "report": "The server rejected this report.",
    "service": "The Research Network server ran into a temporary problem. Wait a moment and try again.",
}


def _worker_error_message(action: str, reason: str) -> str:
    """Return a clear, honest worker error message without blaming the user's account."""
    if action == "claim":
        if reason == "server_timeout":
            return "The server took too long to assign a batch. Wait a moment and try again."
        if reason == "service":
            return "The Research Network server couldn’t assign a batch right now. Wait a moment and try again."
    elif action == "submit":
        if reason == "server_timeout":
            return "The server took too long to confirm your report. Check My research before retrying."
        if reason == "service":
            return "The Research Network server couldn’t confirm your report. Check My research before retrying."
    elif action == "release":
        if reason == "server_timeout":
            return "The server took too long to confirm returning this batch. Refresh before retrying."
        if reason == "service":
            return "The Research Network server couldn’t confirm returning this batch. Refresh before retrying."
    return _MESSAGES.get(reason, _MESSAGES["service"])


class _Banner(QWidget):
    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(22, 8, 22, 8)
        row.addWidget(_label("CAst", "eyebrow", wrap=False))
        row.addWidget(_label("Research Network", "heading", wrap=False), 1)
        self.account = _button("Account", None, "segment")
        self.account.setCheckable(True)
        self.account.hide()
        row.addWidget(self.account)
        self.toggle_window = _button("Pop out window  ↗", None)
        self.toggle_window.hide()
        row.addWidget(self.toggle_window)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        sky = QLinearGradient(0, 0, self.width(), 0)
        sky.setColorAt(0, "#172d48")
        sky.setColorAt(1, "#203c60")
        painter.fillRect(self.rect(), sky)
        rng = random.Random(19)
        painter.setPen(Qt.PenStyle.NoPen)
        for _ in range(70):
            painter.setBrush(QColor(213, 244, 255, rng.randrange(65, 205)))
            painter.drawEllipse(QPointF(rng.uniform(295, self.width()), rng.uniform(0, self.height())), .85, .85)
        if self.account.isVisible() or self.width() < 730:
            painter.end()
            return
        painter.translate(self.width() - (410 if self.toggle_window.isVisible() else 206), self.height()/2)
        painter.rotate(-20)
        for radius, angle, color in [(62, .35, "#8aeada"), (109, 2.8, "#ffc691"), (164, 1.9, "#aacbff")]:
            painter.setPen(QPen(QColor(154, 214, 255, 110), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(), radius, radius*.32)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(QPointF(radius*math.cos(angle), radius*.32*math.sin(angle)), 3.6, 3.6)
        globe = QRadialGradient(QPointF(-16, -20), 47)
        globe.setColorAt(0, "#b2fff2")
        globe.setColorAt(.32, "#449ba7")
        globe.setColorAt(1, "#162943")
        painter.setBrush(globe)
        painter.drawEllipse(QPointF(), 25, 25)
        painter.end()


_TWO_COLUMN_WIDTH = 1060


class _CampaignList(QWidget):
    def __init__(self):
        super().__init__()
        # Let the viewport shrink below the old two-column minimum before reflow.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 6, 0)
        self.grid.setSpacing(8)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.columns = 1
        self.full_rows = False
        self.grouped = False
        self.header = None

    def set_cards(self, cards):
        clear_rows(self.grid)
        self.grouped = any(card.objectName() == "campaignGroup" for card in cards)
        self.full_rows = not self.grouped and any(card.property("summary") for card in cards)
        self.header = campaign_headings() if self.full_rows else None
        if self.header:
            self.grid.addWidget(self.header, 0, 0)
            self.header.setVisible(self.width() >= ROW_WIDTH + 38)
        self._arrange(cards)

    def _arrange(self, cards):
        self.columns = 2 if not self.grouped and not self.full_rows and self.width() >= _TWO_COLUMN_WIDTH and len(cards) > 1 else 1
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, int(self.columns == 2))
        for index, card in enumerate(cards):
            row, column = divmod(index, self.columns)
            self.grid.addWidget(card, row + int(self.full_rows), column, Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.header:
            self.header.setVisible(self.width() >= ROW_WIDTH + 38)
        wide = not self.grouped and not self.full_rows and event.size().width() >= _TWO_COLUMN_WIDTH and self.grid.count() > 1
        if wide != (self.columns == 2):
            # Reflow the existing widgets, retaining focus and expanded details.
            cards = [self.grid.takeAt(0).widget() for _ in range(self.grid.count())]
            self._arrange(cards)


class ResearchNetworkPanel(QDialog):
    home_requested = Signal()
    activity_changed = Signal()

    def __init__(self, parent: QWidget | None = None, *, connection=None, vault=None, gpu=None):
        super().__init__(parent)
        self.setObjectName("researchNetwork")
        self._owner = parent
        self._floating_flags = None
        self.overview = None
        self._highlight_card = None
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowTitle("CAst · Research Network")
        self.setStyleSheet(_STYLE)
        self.setMinimumSize(510, 460)
        self.resize(min(890,self.screen().availableGeometry().width()-50), min(815, self.screen().availableGeometry().height()-80))
        self._persist = connection is None
        if isinstance(gpu, GpuCapability):
            self._gpu = gpu
        elif gpu is True:
            self._gpu = GpuCapability(True, name="NVIDIA CUDA GPU", compute_major=7, compute_minor=5, total_vram_mb=8192, free_vram_mb=6144, arch="sm_75")
        elif gpu is False or connection is not None:
            self._gpu = GpuCapability(False, reason="These tasks require a GPU worker. This version supports CPU tasks.")
        else:
            self._gpu = cached_gpu_capability()
        self._vault = member_vault() if connection is None else vault
        self._saved_email = ""
        self._using_saved_email = False
        self._save_after_login = None
        self._used_saved = False
        self._vault_warning = ""
        self._autostart = ""
        self._queued_worker = None
        self._queued_action = None
        self._refresh_later = False
        self._reconcile_queue: list[list[str]] = []
        self._reconcile_started = False
        self._reconcile_done = False
        self._reconcile_gen = 0
        self._reconcile_scan = None
        self._reconcile_clean = None
        self._start_after_reconcile = ""
        self._reconcile_timer = QTimer(self, singleShot=True, interval=350)
        self._reconcile_timer.timeout.connect(self._pump_reconcile)
        self._was_running = self._was_checking = False
        self._connection = connection if connection is not None else ResearchConnection(self)
        self._connection.response.connect(self._received)
        self._connection.disconnected.connect(self._disconnected)
        self._private_name = ""
        self._name_dialog = None
        self._registering = False
        self._campaigns: list[dict] = []
        self._detail_id = None
        self._snapshot = {}
        self._updated_at = 0.
        self._refresh_timer = QTimer(self,interval=60_000)
        self._refresh_timer.timeout.connect(self._refresh_counts)
        self._loaded = False
        self._pending = ""
        self._target = ""
        self._closing = False
        self._quit_after_stop = False
        self.run = WorkerRun(self)
        self.run.gpu_available = self._gpu.available
        self.run.free_vram_mb = self._gpu.free_vram_mb
        self.run.request.connect(lambda action, data: self._send(action, **data))
        self.run.finished.connect(self._run_finished)
        self._session_timer = QTimer(self, singleShot=True)
        self._session_timer.timeout.connect(lambda: self._disconnected("expired"))

        shell = QHBoxLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        column = QWidget()
        self._column = column
        self._wide_tabs = False
        column.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        shell.addWidget(column)
        root = QVBoxLayout(column)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.banner = _Banner()
        root.addWidget(self.banner)
        self._pages = QStackedWidget()
        root.addWidget(self._pages, 1)
        self._pages.addWidget(self._account_page())
        self._pages.addWidget(self._campaign_page())
        self._pages.currentChanged.connect(lambda _: self.activity_changed.emit())
        self._pages.currentChanged.connect(lambda i: self.banner.account.setVisible(i == 1))
        self.tray = WorkerTray(self)
        self.notice = _label("")
        self.notice.setAccessibleName("Network status")
        self.notice.setContentsMargins(28, 4, 28, 18)
        root.addWidget(self.notice)
        self.finished.connect(self.shutdown)
        self._set_mode(False)

    def _account_page(self) -> QWidget:
        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(26, 18, 26, 18)
        form = QWidget()
        self._account_form = form
        form.setFixedWidth(424)
        form.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        outer.addStretch(1)
        outer.addWidget(form, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(2)
        layout = QVBoxLayout(form)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        switch = QFrame()
        switch.setObjectName("switch")
        tabs = QHBoxLayout(switch)
        tabs.setContentsMargins(4, 4, 4, 4)
        self.login_tab = _button("Sign in", lambda: self._set_mode(False), "segment")
        self.register_tab = _button("Register", lambda: self._set_mode(True), "segment")
        group = QButtonGroup(self)
        for tab in (self.login_tab, self.register_tab):
            tab.setCheckable(True)
            group.addButton(tab)
            tabs.addWidget(tab, 1)
        layout.addWidget(switch)
        self.hint = _label("")
        layout.addWidget(self.hint)

        def field(name: str, hint: str, maximum: int, secret: bool = False):
            block = QWidget()
            stack = QVBoxLayout(block)
            stack.setContentsMargins(0, 0, 0, 0)
            stack.setSpacing(5)
            title = _label(name, "", wrap=False)
            title.setFixedHeight(21)
            edit = QLineEdit()
            edit.setFixedHeight(40)
            edit.setAccessibleName(name)
            edit.setPlaceholderText(hint)
            edit.setMaxLength(maximum)
            if secret:
                edit.setEchoMode(QLineEdit.EchoMode.Password)
            title.setBuddy(edit)
            stack.addWidget(title)
            stack.addWidget(edit)
            block.setFixedHeight(66)
            return block, edit

        self._full_block, self.full_name = field("Full name (required)", "Name for discovery credit", 120)
        self._name_block, self.name = field("Nickname (optional)", "e.g. Starwatcher", 32)
        self.single_name = QCheckBox("My full name consists of one name")
        self._code_block, self.code = field("One-time reset code", "Paste the code from your email", 64, True)
        email_block, self.email = field("Email address", "you@example.org", 254)
        password_block, self.password = field("Password", "", 512, True)
        self._confirm_block, self.confirm = field("Confirm password", "Repeat password", 512, True)
        names = QHBoxLayout()
        names.addWidget(self._full_block, 1)
        names.addWidget(self._name_block, 1)
        layout.addLayout(names)
        layout.addWidget(self.single_name)
        layout.addWidget(email_block)
        layout.addWidget(self._code_block)
        self._password_block = password_block
        self._password_title = password_block.findChild(QLabel)
        self.email.returnPressed.connect(self._email_entered)
        self.code.returnPressed.connect(self.password.setFocus)
        passwords = QHBoxLayout()
        passwords.addWidget(password_block, 1)
        passwords.addWidget(self._confirm_block, 1)
        layout.addLayout(passwords)
        self.remember = QCheckBox("Remember sign-in on this PC")
        self.remember.setToolTip("Save in Windows Credential Manager. Only use this on a trusted Windows account.")
        self.remember.setEnabled(self._vault is not None)
        self.remember.clicked.connect(self._remember_clicked)
        self.email.textChanged.connect(self._email_changed)
        layout.addWidget(self.remember)
        self.remember_note = _label("")
        layout.addWidget(self.remember_note)
        self.password.returnPressed.connect(self._password_entered)
        self.confirm.returnPressed.connect(self._authenticate)
        self.submit = _button("", self._authenticate, "primary")
        self.submit.setMinimumHeight(24)
        layout.addWidget(self.submit)
        self.forgot = _button("Forgot password?", lambda: self._set_mode(False, "request"), "segment")
        self.have_code = _button("I already have a code", lambda: self._set_mode(False, "redeem"))
        self.new_code = _button("Request a new code", lambda: self._set_mode(False, "request"))
        for button in (self.forgot, self.have_code, self.new_code):
            layout.addWidget(button)
        layout.addWidget(_label("New accounts need approval. Once approved, sign in and "
                                "choose Join & start in Campaigns to contribute."))
        return _scroll(body)

    def _campaign_page(self) -> QWidget:
        body = QWidget()
        body.setObjectName("networkBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(22, 4, 22, 10)
        layout.setSpacing(5)
        account = QWidget()
        account.hide()
        self.banner.account.toggled.connect(account.setVisible)
        layout.addWidget(account)
        account_layout = QVBoxLayout(account)
        profile = QHBoxLayout()
        identity = QVBoxLayout()
        identity.setSpacing(2)
        self.display_name = _label("", "campaignTitle")
        self.address = _label("")
        identity.addWidget(self.display_name)
        identity.addWidget(self.address)
        profile.addLayout(identity, 1)
        self.attribution = _button("Add full name", self._edit_attribution)
        profile.addWidget(self.attribution)
        self.refresh = _button("Refresh", lambda: self._send("catalog"))
        self.logout = _button("Sign out", self._sign_out)
        self.logout.setToolTip("Sign out and forget this account on this PC")
        profile.addWidget(self.logout)
        account_layout.addLayout(profile)
        self.stamp = _label("")
        account_layout.addWidget(self.stamp)
        self.tabs = QTabWidget()
        self.tabs.setCornerWidget(self.refresh)
        layout.addWidget(self.tabs, 1)
        browse = QWidget()
        self.browse_page = browse
        self.tabs.addTab(browse, "Campaigns")
        self.tabs.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
        self.worker = WorkerPage(self.run, self._persist, gpu=self._gpu,
                                 before_start=self._defer_start_for_cleanup)
        self.worker.register_and_start.connect(self._prepare_start)
        self.worker.summary.details.connect(self._show_details)
        self.worker.details_button.clicked.connect(lambda: self._show_details(
            self.run.campaign if self.run.active else self.worker.campaign.currentData()))
        self.pace = CampaignPace(self.worker.load.store)
        self.worker.minimize.clicked.connect(self.showMinimized)
        self.worker.add_device.clicked.connect(self._register_device)
        self.worker.give_back.clicked.connect(self._return_lease)
        self.run.changed.connect(self._running)
        self.worker_page = QStackedWidget()
        self.worker_area = _scroll(self.worker)
        self.worker_page.addWidget(self.worker_area)
        self._build_campaign_details()
        self.tabs.addTab(self.worker_page, "Worker")
        self._build_history()
        self.tabs.addTab(self.history_page, "My research")
        self.community = Community(self.tabs,self._send)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.tabBarClicked.connect(self._tab_clicked)
        layout = QVBoxLayout(browse)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(12)
        self.filters = QWidget()
        self.search_row = search_row = QHBoxLayout(self.filters)
        search_row.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search campaigns")
        self.search.setAccessibleName("Search campaigns")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._render)
        self.joined_only = _button("Joined", self._render, "segment")
        self.joined_only.setCheckable(True)
        search_row.addWidget(self.search, 1)
        self.compatible_only = _button("Compatible" if self._gpu.available else "CPU compatible", self._render, "segment")
        self.compatible_only.setCheckable(True)
        search_row.addWidget(self.compatible_only)
        search_row.addWidget(self.joined_only)
        search_row.addStretch(0)
        layout.addWidget(self.filters)
        self.policy_hint = _button("", self._show_settings, "link")
        self.campaign_hint = _label("")
        self.worker.load.changed.connect(self._load_hint)
        self.worker.batch_limit.valueChanged.connect(self._load_hint)
        self.worker.minutes.valueChanged.connect(self._load_hint)
        self._load_hint()
        instructions = QHBoxLayout()
        instructions.addWidget(self.campaign_hint, 1)
        instructions.addWidget(self.policy_hint)
        layout.addLayout(instructions)
        self.results = _CampaignList()
        self.list_area = _scroll(self.results)
        layout.addWidget(self.list_area, 1)
        self.dock = SessionDock(self.worker, self.show_worker)
        layout.addWidget(self.dock)
        return body

    def _build_campaign_details(self):
        self.details_page = QWidget()
        layout = QVBoxLayout(self.details_page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(12)
        controls = QHBoxLayout()
        controls.addWidget(_label("Campaign", "", wrap=False))
        self.detail_campaign = QComboBox()
        self.detail_campaign.setAccessibleName("Campaign details")
        self.detail_campaign.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.detail_campaign.setMinimumContentsLength(8)
        self.detail_campaign.currentIndexChanged.connect(lambda: self._show_details(self.detail_campaign.currentData()))
        controls.addWidget(self.detail_campaign, 1)
        self.back_to_session = _button("Back to session", self.show_worker)
        controls.addWidget(self.back_to_session)
        layout.addLayout(controls)
        self.detail_body = QWidget()
        self.detail_body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail_layout = QVBoxLayout(self.detail_body)
        self.detail_layout.setContentsMargins(0, 0, 6, 0)
        self.detail_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.detail_area = _scroll(self.detail_body)
        layout.addWidget(self.detail_area, 1)
        self.detail_dock = SessionDock(self.worker, self.show_worker)
        layout.addWidget(self.detail_dock)
        self.worker_page.addWidget(self.details_page)

    @property
    def signed_in(self) -> bool:
        return self._pages.currentIndex() == 1

    def enable_navigation(self):
        """Add the main application's dashboard without duplicating the session."""
        self.banner.toggle_window.setText("Return to Home window")
        self.banner.toggle_window.show()
        self.overview = ResearchOverview(self.worker)
        self.overview.browse.connect(self._browse_campaigns)
        self.overview.breakdown.connect(self._show_details)
        self.overview.view_worker.connect(self.show_worker)
        self.overview.view_settings.connect(self._show_settings)
        self.overview.view_history.connect(self._show_journal)
        self.overview.view_report.connect(self._show_highlight)
        self.tabs.insertTab(0, _scroll(self.overview), "Overview")
        self._fit_pages()
        self.tabs.setCurrentIndex(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_pages()

    def _fit_pages(self):
        # The outer 24 px gutters are already inside the Research Network page.
        width = min(self.width(), launcher_content_width(self.width()) + 48)
        self._column.setMaximumWidth(width)
        # Use the same edges as the Worker. Let each tab reflow its own content.
        wide = width - 48 >= WIDE_WIDTH
        if wide != self._wide_tabs:
            self._wide_tabs = wide
            for page in (self.browse_page, self.details_page, self.history_page,
                         self.community.board, self.community.team_page):
                page.setStyleSheet(WIDE_STYLE if wide else "")
            self.search_row.setStretch(3, int(wide))
            self.results.grid.setSpacing(16 if wide else 8)

    def _show_settings(self):
        self.show_worker()
        self.worker.settings.setChecked(True)
        # Wait for the newly visible Worker tab to adopt the current window width.
        QTimer.singleShot(0, self._reveal_settings)

    def _reveal_settings(self):
        if self.worker.settings_area.isVisible():
            self.worker.settings_area.ensureWidgetVisible(self.worker.load.browse_folder)
            self.worker_area.ensureWidgetVisible(self.worker.sidebar)

    def _show_details(self, cid):
        if not cid or not any(c["id"] == cid and "members" in c for c in self._campaigns):
            return
        # The details picker can preview paused, unjoined and incompatible campaigns.
        # Only a runnable campaign can become the idle worker's selection.
        index = self.worker.campaign.findData(cid)
        if not self.run.active and index >= 0:
            self.worker.campaign.setCurrentIndex(index)
        self._detail_id = cid
        self._render_details()
        self.worker_page.setCurrentWidget(self.details_page)
        self.tabs.setCurrentWidget(self.worker_page)
        self.detail_area.verticalScrollBar().setValue(0)

    def _render_details(self):
        if not self._detail_id:
            return
        rows = [c for c in self._campaigns if "members" in c]
        selected = next((c for c in rows if c["id"] == self._detail_id), None)
        if selected is None:
            self._close_details()
            return
        with QSignalBlocker(self.detail_campaign):
            self.detail_campaign.clear()
            for campaign in rows:
                self.detail_campaign.addItem(campaign["title"], campaign["id"])
            self.detail_campaign.setCurrentIndex(self.detail_campaign.findData(self._detail_id))
        clear_rows(self.detail_layout)
        card = self._card(selected, detail=True)
        self.detail_layout.addWidget(card)
        card.show()

    def _close_details(self):
        self.worker_page.setCurrentWidget(self.worker_area)
        self._detail_id = None
        clear_rows(self.detail_layout)
        with QSignalBlocker(self.detail_campaign):
            self.detail_campaign.clear()

    def _reset_catalog(self, title=""):
        if self.joined_only.isChecked() or self.compatible_only.isChecked() or self.search.text() != title:
            self.joined_only.setChecked(False)
            self.compatible_only.setChecked(False)
            with QSignalBlocker(self.search):
                self.search.setText(title)
            self._render()
        self.list_area.verticalScrollBar().setValue(0)

    def _browse_campaigns(self, title):
        self.tabs.setCurrentWidget(self.browse_page)
        self._reset_catalog(title)

    def show_worker(self):
        self._close_details()
        self.tabs.setCurrentWidget(self.worker_page)

    def embed(self, parent):
        if self.isWindow():
            self.tray.hide()
            self._floating_flags = self.windowFlags()
            self._floating_size = self.size()
            self.setWindowState(Qt.WindowState.WindowNoState)
            self.setParent(parent, Qt.WindowType.Widget)
            self.worker.minimize.hide()
            self.banner.toggle_window.setText("Pop out window  ↗")

    def detach(self):
        if not self.isWindow():
            self.setParent(self._owner, self._floating_flags)
            self.resize(self._floating_size)
            self.worker.minimize.show()
            self.banner.toggle_window.setText("Return to Home window")

    def keyPressEvent(self, event):
        if not self.isWindow() and event.key() == Qt.Key.Key_Escape:
            self.home_requested.emit()
            return
        super().keyPressEvent(event)

    def _load_hint(self):
        self.campaign_hint.setText("Choose a download folder in Worker. " + self.worker.run_plan())
        self.policy_hint.setText(f"{self.worker.load.mode} load   ·   Worker settings")

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and self.isMinimized():
            QTimer.singleShot(0, self._show_tray)
        elif (event.type() == QEvent.Type.ActivationChange and self.isActiveWindow()
              and getattr(self, "_loaded", False)):
            # Let a returning modal dialog send its user action first.
            QTimer.singleShot(0, self._refresh_counts)

    def _show_tray(self):
        if self.isMinimized() and self.isVisible() and self._pages.currentIndex() == 1:
            if self.tray.present():
                self.hide()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.isMinimized():
            self.tray.hide()
            self._restore_saved_account()

    def _restore_saved_account(self):
        if (self._pages.currentIndex() != 0 or self._registering or self._recovery
                or self._pending or self.email.text() or not self._vault):
            return
        try:
            self._saved_email = self._vault.email()
        except Exception:
            self._saved_email = ""
            self._message("Saved sign-in is unavailable. Enter your email and password.", error=True)
            return
        if self._saved_email:
            self.email.setText(self._saved_email)
            self.submit.setFocus()

    def _email_changed(self):
        if self._registering or self._recovery:
            return
        saved = bool(self._saved_email and self.email.text().strip().lower() == self._saved_email.lower())
        if saved != self._using_saved_email:
            self._using_saved_email = saved
            self.password.clear()
            self.remember.setChecked(saved)
        self._password_block.setVisible(not saved)
        self.submit.setText("Sign in with saved password" if saved else "Sign in")
        self._remember_note()
        self._fit_account_form()

    def _remember_note(self):
        if not self._vault:
            text = "Secure sign-in storage is unavailable on this PC."
        elif self._using_saved_email:
            text = "Uncheck this box or sign out to forget your saved password."
        else:
            text = "Anyone using this Windows account can sign in if you save your password."
        self.remember_note.setText(text)
        self.remember_note.setMinimumHeight(self.remember_note.heightForWidth(424))

    def _remember_clicked(self, checked):
        if not checked and self._using_saved_email:
            self._forget_saved(self._saved_email)
            self._email_changed()
            if self._vault_warning:
                self.remember.setChecked(True)
                self._message(self._vault_warning, error=True)
                self._vault_warning = ""
        self._remember_note()

    def _forget_saved(self, email):
        if not self._vault or not self._saved_email or self._saved_email.lower() != email.strip().lower():
            return
        try:
            self._vault.forget(self._saved_email)
            self._saved_email = ""
        except Exception:
            self._vault_warning = "Could not remove the saved sign-in. Check Windows Credential Manager."

    def _sign_out(self):
        self._forget_saved(self.address.text())
        self._send("logout")

    def restore_panel(self):
        self.tray.hide()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _message(self, text: str = "", *, error: bool = False) -> None:
        self.notice.setObjectName("negative" if error else "positive")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _clear_secrets(self) -> None:
        for edit in (self.password, self.confirm, self.code):
            edit.clear()

    def _set_mode(self, register: bool, recovery: str = "") -> None:
        self._registering = register
        self._recovery = recovery
        self._clear_secrets()
        self._message()
        self.register_tab.setChecked(register)
        self.login_tab.setChecked(not register)
        if not register:
            self.full_name.clear()
            self.single_name.setChecked(False)
            self.name.clear()
        for block in (self._name_block, self._full_block, self.single_name):
            block.setVisible(register)
        request, redeem = recovery == "request", recovery == "redeem"
        self.remember.setVisible(not register and not recovery)
        self.remember_note.setVisible(not register and not recovery)
        self._using_saved_email = False
        self.remember.setChecked(False)
        self._code_block.setVisible(redeem)
        self._password_block.setVisible(not request)
        self._confirm_block.setVisible(register or redeem)
        self.forgot.setVisible(not register and not recovery)
        self.have_code.setVisible(request)
        self.new_code.setVisible(redeem)
        if register:
            hint, submit = _ATTRIBUTION + " Some applications need manual review.", "Submit application"
        elif request:
            hint = "Enter the email address on your approved account to receive a one-time reset code."
            submit = "Request reset code"
        elif redeem:
            hint = ("Enter your code and a new password within 15 minutes of your request. "
                    "Resetting signs you out on all devices.")
            submit = "Reset password"
        else:
            hint, submit = "Sign in to browse campaigns or register to request access.", "Sign in"
        self.hint.setText(hint)
        self.hint.setMinimumHeight(self.hint.heightForWidth(424))
        self._password_title.setText("New password" if redeem else "Password")
        self.password.setAccessibleName(self._password_title.text())
        self.password.setPlaceholderText("15–256 characters" if register or redeem else "Member password")
        self.submit.setText(submit)
        if not register and not recovery:
            self._email_changed()
        else:
            self._fit_account_form()
        (self.full_name if register else self.code if redeem and self.email.text() else self.email).setFocus()

    def _fit_account_form(self):
        # Respect wrapping and hidden fields when switching modes inside the scroll area.
        form = self._account_form
        form.layout().invalidate()
        form.setFixedHeight(form.layout().totalHeightForWidth(form.width()))

    def _email_entered(self):
        if self._recovery == "request" or self._using_saved_email:
            self._authenticate()
        else:
            (self.code if self._recovery else self.password).setFocus()

    def _password_entered(self) -> None:
        if self._registering or self._recovery:
            self.confirm.setFocus()
        else:
            self._authenticate()

    def _set_attribution(self, name):
        self._private_name = name or ""
        self.attribution.setText("Discovery credit" if name else "Add full name")
        self.attribution.setToolTip("Edit your private full name for discovery credit")

    def _edit_attribution(self):
        dialog = QDialog(self)
        self._name_dialog = dialog
        dialog.setObjectName("researchNetwork")
        dialog.setWindowTitle("Discovery credit")
        dialog.setFixedWidth(410)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.addWidget(_label("Full name for discovery credit", "heading"))
        layout.addWidget(_label(_ATTRIBUTION))
        edit = QLineEdit(self._private_name)
        edit.setAccessibleName("Full name")
        edit.setMaxLength(120)
        layout.addWidget(edit)
        single = QCheckBox("My full name consists of one name")
        single.setChecked(len(self._private_name.split()) == 1)
        layout.addWidget(single)
        buttons = QHBoxLayout()
        buttons.addWidget(_button("Cancel", dialog.reject))
        save = _button("Save name", dialog.accept, "primary")
        buttons.addWidget(save)
        layout.addLayout(buttons)

        def validate():
            save.setEnabled(_valid_name(edit.text().strip(), single.isChecked()))

        edit.textChanged.connect(validate)
        single.toggled.connect(validate)
        validate()
        accepted = dialog.exec()
        self._name_dialog = None
        if accepted and self._pages.currentIndex() == 1 and save.isEnabled():
            self._send("attribution", body={"full_name": edit.text().strip(), "single_name": single.isChecked()})
        edit.clear()
        dialog.deleteLater()

    def _authenticate(self) -> None:
        if self._pending:
            return
        email, password = self.email.text().strip(), self.password.text()
        body = {"email": email, "password": password}
        if email.count("@") != 1 or not all(email.split("@")) or any(c.isspace() for c in email):
            self._message("Enter a valid email address.", error=True)
            return
        if self._recovery == "request":
            self._send("request_reset", body={"email": email})
            return
        if self._registering:
            full = self.full_name.text().strip()
            if not _valid_name(full, self.single_name.isChecked()):
                self._message("Enter your full name for discovery credit. If you have one name, tick the box.", error=True)
                return
            body.update(full_name=full, single_name=self.single_name.isChecked())
            nickname = self.name.text().strip()
            if nickname:
                if (not 2 <= len(nickname) <= 32 or not nickname[0].isalnum()
                        or any(not (c.isalnum() or c in " ._-") for c in nickname)):
                    self._message("Choose a 2–32 character nickname. " + _MESSAGES["community_name"], error=True)
                    return
                if nickname.casefold() == full.casefold():
                    self._message("Choose a different nickname or leave it blank to stay anonymous.", error=True)
                    return
                body.update(display_name=nickname, ranking_alias=True)
        if self._recovery:
            body.update(code=self.code.text().strip())
            if not body["code"]:
                self._message("Enter your one-time reset code.", error=True)
                return
        if self._registering or self._recovery:
            if not 15 <= len(password) <= 256 or not password.strip():
                self._message("Choose a password with 15 to 256 characters.", error=True)
                return
            if password != self.confirm.text():
                self._message("The passwords don’t match.", error=True)
                return
        else:
            self._save_after_login = None
            self._used_saved = False
            if not password and self.remember.isChecked() and self._using_saved_email:
                try:
                    password = self._vault.password(self._saved_email)
                except Exception:
                    password = ""
                if not password:
                    self._saved_email = ""
                    self._email_changed()
                    self.password.setFocus()
                    self._message("Saved sign-in is unavailable. Enter your member password.", error=True)
                    return
                self._used_saved = True
                body["password"] = password
            elif not password:
                self._message("Enter your member password.", error=True)
                return
            elif self.remember.isChecked() and self._vault:
                self._save_after_login = password
        self._clear_secrets()
        self._send("register" if self._registering else "reset" if self._recovery else "login", body=body)

    def _tab_clicked(self, index):
        if index == self.tabs.currentIndex() and self.tabs.widget(index) is self.browse_page:
            self._reset_catalog()

    def _tab_changed(self, index):
        if self.tabs.widget(index) is not self.worker_page and self._detail_id:
            self._close_details()
        if self.tabs.widget(index) is self.browse_page:
            self._reset_catalog()
        # My research and Rankings display the same server-side credit ledger.
        ledger = self.tabs.widget(index) in (self.history_page, self.community.board)
        self._refresh_timer.setInterval(15_000 if ledger else 60_000)
        if ledger:
            self._refresh_counts()

    def _refresh_counts(self):
        if (self._loaded and self.isVisible() and not self.isMinimized()
                and self.isActiveWindow() and not self.search.hasFocus()
                and monotonic() - self._updated_at >= 3
                and (not self._pending or self._pending in self.run.operations)):
            self._send("catalog")

    def _send(self, action: str, **fields) -> None:
        if self._pending:
            # One member request at a time. A finishing batch must never lose its submit
            # or release because a member was refreshing the leaderboard.
            if action in self.run.operations:
                self._queued_worker = (action, fields)
            elif action == "catalog":
                self._refresh_later = True
            elif action == "reconcile":
                return
            elif self._pending == "reconcile":
                self._queued_action = (action, fields)
            else:
                self._message("The network is busy. Try again in a moment.", error=True)
            return
        if self.run.active and action not in (*self.run.operations, "catalog", "community", "reconcile"):
            return
        if action == "catalog":
            pages = self._journal_pages if self._requested_pages is None else self._requested_pages
            if pages:
                fields["id"] = pages[-1][0]
        self._pending = action
        if action in self.run.operations:
            self._message()
            self._connection.request(action, **fields)
            return
        if action == "reconcile":
            self._connection.request("reconcile", **fields)
            return
        if not self.run.active:
            self._pages.setEnabled(False)
        self._message({
            "device": "Registering device…", "return": "Returning unfinished batch…",
            "request_reset": "Requesting a reset code…",
            "reset": "Resetting your password…", "attribution": "Saving your private name…",
            "register": "Submitting application… Unlock the research key if prompted.",
            "login": "Signing in… Unlock the research key if prompted.",
            "community": "Updating community settings…", "catalog": "Loading campaigns…", "join": "Joining campaign…",
            "leave": "Leaving campaign…", "logout": "Signing out…",
        }[action])
        self._connection.request("release" if action == "return" else action, **fields)

    def _received(self, action: str, data: dict) -> None:
        self._handle_response(action, data)
        if not self._pending and self._queued_worker:
            next_action, fields = self._queued_worker
            self._queued_worker = None
            self._send(next_action, **fields)
        if not self._pending and self._queued_action:
            next_action, fields = self._queued_action
            self._queued_action = None
            self._send(next_action, **fields)
        if not self._pending and self._refresh_later:
            self._refresh_later = False
            self._send("catalog")
        if (not self._pending and self._reconcile_queue
                and self._reconcile_clean is None and not self._reconcile_timer.isActive()):
            self._reconcile_timer.start(100 if self._start_after_reconcile else 350)
        self.tray.sync()

    def _handle_response(self, action: str, data: dict) -> None:
        if action == "release" and self._pending == "return":
            action = "return"
        if action != self._pending:
            return
        self._pending = ""
        password_to_save, self._save_after_login = self._save_after_login, None
        used_saved, self._used_saved = self._used_saved, False
        self._pages.setEnabled(True)
        if action != "reconcile" or not self._start_after_reconcile:
            self._message()
        if "error" in data and data["error"] == "expired":
            self._disconnected("expired")
            return
        if action == "reconcile":
            if "error" in data or not isinstance(data.get("confirmed"), list):
                self._finish_reconcile()
                return
            rows = data["confirmed"]
            if rows:
                worker = ReconcileClean(self._reconcile_gen, rows)
                self._reconcile_clean = worker
                worker.finished.connect(self._reconcile_chunk_done)
                QThreadPool.globalInstance().start(worker.run)
            else:
                self._reconcile_chunk_done(self._reconcile_gen, 0)
            return
        if action in self.run.operations:
            error = _worker_error_message(action, data.get("error", "service")) if "error" in data else ""
            if action == "claim" and not error and self._session_timer.remainingTime() < 90 * 60 * 1000:
                self._session_timer.start(90 * 60 * 1000)
            self.run.receive(action, data, error)
            return
        if "error" in data:
            self._requested_pages = None
            self._autostart = ""
            reason = data["error"]
            if action == "login" and reason == "credentials" and used_saved:
                self._forget_saved(self.email.text())
                self._saved_email = ""
                self._email_changed()
                self.password.setFocus()
                self._message(self._vault_warning or "Saved sign-in failed. Enter your password again.", error=True)
                self._vault_warning = ""
            elif reason == "pending":
                self._message(_MESSAGES["pending"])
            elif action == "logout":
                self._disconnected(reason)
            elif action == "catalog" and reason in ("service", "server_timeout"):
                self._message("Couldn’t load campaigns and report history. Select Refresh to try again.", error=True)
            else:
                self._message(_MESSAGES.get(reason, _MESSAGES["service"]), error=True)
            return
        try:
            if action == "register":
                if data.get("received") is not True:
                    raise ValueError()
                self._set_mode(False)
                self.name.clear()
                self.email.setText(self.email.text().strip())
                self.password.setFocus()
                self._message("Request received. Wait for approval before signing in. "
                              "Eligible applications can be approved automatically. You only need to apply once.")
            elif action == "request_reset":
                if data.get("received") is not True:
                    raise ValueError()
                self._set_mode(False, "redeem")
                self._message("If the account is eligible, check your inbox and spam folder for the reset code.")
            elif action == "reset":
                if data.get("sign_in_required") is not True:
                    raise ValueError()
                self._forget_saved(self.email.text())
                self._set_mode(False)
                self.password.setFocus()
                self._message(self._vault_warning or "Password reset. Sign in with your new password.",
                              error=bool(self._vault_warning))
                self._vault_warning = ""
            elif action == "attribution":
                self._set_attribution(data["full_name"])
                self._message("Private name saved for discovery credit. Your nickname is unchanged.")
            elif action == "login":
                if password_to_save:
                    try:
                        self._vault.save(data["email"], password_to_save)
                        self._saved_email = data["email"]
                    except Exception:
                        self._vault_warning = "Signed in, but Windows could not save your sign-in on this PC."
                self._set_attribution(data.get("full_name"))
                self.display_name.setText(data["name"])
                self.address.setText(data["email"])
                self._pages.setCurrentIndex(1)
                self._session_timer.start(24 * 3600 * 1000)
                self._send("catalog")
            elif action == "catalog":
                self.run.scheduling_enabled = data.get("scheduling_version") == 1
                self._campaigns = [self._campaign(row) for row in data["campaigns"]]
                self.pace.update(self._campaigns)
                if not self.run.active:
                    self.worker.update_catalog(self._campaigns, data)
                else:
                    self.worker.refresh_progress(self._campaigns)
                self._snapshot = data.get("community",{})
                mine = next((p for p in self._snapshot.get("people", []) if p["mine"]), None)
                if mine and not mine.get("anonymous"):
                    self.display_name.setText(mine["name"])
                self.community.update(self._snapshot)
                if self._persist and (not self._loaded or self._requested_pages is not None):
                    rows = list((data.get("journal") or {}).get("older", []))
                    if not self._loaded:
                        rows.extend(data.get("history", []))
                    if rows:
                        QThreadPool.globalInstance().start(partial(reconcile_history, rows))
                if self._persist and not self._reconcile_started:
                    self._begin_reconcile()
                if self._requested_pages is not None:
                    returning = len(self._requested_pages) < len(self._journal_pages)
                    self.journal.selection = self._journal_pages[-1][1] if returning else None
                    self._journal_pages, self._requested_pages = self._requested_pages, None
                self._history(data.get("history", []), data.get("journal", {}))
                self._updated_at = monotonic()
                totals = self._snapshot.get("totals")
                credit = (f"{totals['earned']:,} RC earned   ·   {totals['pending']:,} RC pending   ·   "
                          if totals else "")
                self.stamp.setText(f"{credit}Updated {datetime.now():%H:%M:%S}")
                self.stamp.setToolTip("Research credits reflect your computing work. Refresh to check now. "
                                      "My research and Rankings update every 15 seconds while active.")
                self._refresh_timer.start()
                self._loaded = True
                self._render()
                if self._autostart:
                    self._start_selected(self._autostart)
                if self._vault_warning:
                    self._message(self._vault_warning, error=True)
                    self._vault_warning = ""
            elif action == "community":
                if data.get("saved") is not True:
                    raise ValueError()
                self._send("catalog")
            elif action == "device":
                self.worker.new_device = str(UUID(data["id"]))
                self.worker.remember(self.worker.new_device)
                self._send("catalog")
            elif action == "return":
                self._send("catalog")
            elif action in ("join", "leave"):
                selected = next(c for c in self._campaigns if c["id"] == self._target)
                if data["id"] != self._target or data["joined"] is not (action == "join"):
                    raise ValueError()
                selected["joined"] = data["joined"]
                if selected["state"] == "paused" and action == "leave" and not selected.get("permanent"):
                    self._campaigns.remove(selected)
                self._message("Campaign joined." if action == "join" else "You left the campaign.")
                self.worker.update_memberships(self._campaigns)
                self._render()
                if action == "join" and self.worker.engine_ready() and ENGINE:
                    self._prepare_start(self._target)
                elif "members" in selected:
                    self._send("catalog")
            elif action == "logout":
                self.shutdown()
                self._message(self._vault_warning or "Signed out.", error=bool(self._vault_warning))
                self._vault_warning = ""
        except (KeyError, TypeError, ValueError, StopIteration, AttributeError, OverflowError, OSError):
            self._disconnected("protocol")

    def _begin_reconcile(self):
        if not self._persist or self._reconcile_started:
            return
        self._reconcile_started = True
        scanner = ReconcileScan(self._reconcile_gen)
        self._reconcile_scan = scanner
        scanner.finished.connect(self._reconcile_ids_ready)
        QThreadPool.globalInstance().start(scanner.run)

    def _reconcile_ids_ready(self, generation: int, ids: list):
        if generation != self._reconcile_gen:
            return
        self._reconcile_scan = None
        if not ids:
            self._finish_reconcile()
            return
        self._reconcile_queue = [
            ids[i:i + RECONCILE_CHUNK] for i in range(0, len(ids), RECONCILE_CHUNK)
        ]
        self._pump_reconcile()

    def _pump_reconcile(self):
        if (self._pending or not self._reconcile_queue
                or self._reconcile_clean is not None or self._pages.currentIndex() != 1):
            return
        chunk = self._reconcile_queue.pop(0)
        self._send("reconcile", body={"assignments": chunk})

    def _reconcile_chunk_done(self, generation: int, removed: int):
        if generation != self._reconcile_gen:
            return
        self._reconcile_clean = None
        if removed > 0 and self.worker.load.advanced.isChecked():
            self.worker.load._scan_storage()
        if self._start_after_reconcile and results_size() < self.run.storage.results * GB:
            pending_campaign = self._start_after_reconcile
            self._start_after_reconcile = ""
            self._message()
            self._start_selected(pending_campaign, skip_reconcile=True)
        if self._reconcile_queue:
            self._reconcile_timer.start(100 if self._start_after_reconcile else 350)
        else:
            self._finish_reconcile()

    def _finish_reconcile(self):
        self._reconcile_timer.stop()
        self._reconcile_queue.clear()
        self._reconcile_scan = None
        self._reconcile_clean = None
        self._reconcile_done = True
        if self._start_after_reconcile:
            pending_campaign = self._start_after_reconcile
            self._start_after_reconcile = ""
            self._message()
            self._start_selected(pending_campaign, skip_reconcile=True)
        elif self._autostart and not self._pending:
            self._start_selected(self._autostart)

    def _defer_start_for_cleanup(self, campaign: str) -> bool:
        if not self._persist or not campaign or self._reconcile_done:
            return False
        if results_size() < self.run.storage.results * GB:
            return False
        self._start_after_reconcile = campaign
        self._message("Clearing confirmed old results…")
        if not self._reconcile_started:
            self._begin_reconcile()
        else:
            self._reconcile_timer.stop()
            self._pump_reconcile()
        return True

    def _prepare_start(self, campaign):
        if self.run.active and self.run.campaign == campaign:
            self.show_worker()
            return
        if self.run.active or (self._pending and self._pending != "reconcile") or not campaign:
            return
        if not ENGINE or not self.worker.engine_ready():
            self._message(WORKER_UNAVAILABLE if not ENGINE else "Refresh the campaign list and try again.", error=True)
            return
        self.show_worker()
        self.worker.campaign.setCurrentIndex(self.worker.campaign.findData(campaign))
        if not self.worker.device.currentData() and self.worker.device.count() < 8:
            self._autostart = campaign
            self._send("device", body={"label": self.worker.load.device_label})
        else:
            self._start_selected(campaign)

    def _start_selected(self, campaign, *, skip_reconcile=False):
        self._autostart = ""
        self.worker.campaign.setCurrentIndex(self.worker.campaign.findData(campaign))
        if self.worker.campaign.currentData() and self.worker.device.currentData() and self.worker.start.isEnabled():
            self.worker._start(skip_reconcile=skip_reconcile)
        else:
            self._message("Check the campaign and device in Worker before starting.", error=True)

    def _running(self):
        running = self.run.active
        self.attribution.setEnabled(not running)
        self.refresh.setEnabled(True)
        self.logout.setEnabled(not running)
        if running != self._was_running or self.run.checking_for_work != self._was_checking:
            self._was_running = running
            self._was_checking = self.run.checking_for_work
            self._render()
        self.dock.sync()
        self.detail_dock.sync()
        self.journal_dock.sync()
        self.tabs.setTabText(self.tabs.indexOf(self.worker_page), "Worker" if not running else "Worker Ⅱ" if self.run.held else "Worker •")
        self.tray.sync()
        if self.overview is not None:
            self.overview.sync_worker()
        self.activity_changed.emit()

    def _run_finished(self, message):
        if self._closing:
            self._closing = False
            self.reject()
            self._finish_app_close()
        else:
            self.worker.invalidate()
            self._send("catalog")

    def _register_device(self):
        label, accepted = QInputDialog.getText(self, "Register device", "Choose a private label for this PC")
        if not accepted or self.run.active or self._pages.currentIndex() != 1:
            return
        label = label.strip()
        if not label.isprintable() or not 1 <= len(label) <= 80:
            self._message("Use 1 to 80 printable characters for the device name.", error=True)
            return
        self._send("device", body={"label": label})

    def _return_lease(self):
        lease = self.worker.selected_lease()
        if lease and QMessageBox.question(
                self, "Return batch", "Release this assignment? Stop any other worker using it first.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes:
            if lease == self.worker.selected_lease() and not self.run.active:
                self._send("return", id=lease["id"])

    def _build_history(self):
        self._journal_pages = []
        self._requested_pages = None
        self._report_cards = {}
        self._pinned_key = None
        self.history_page = QWidget()
        layout = QVBoxLayout(self.history_page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        switch = QHBoxLayout()
        group = QButtonGroup(self.history_page)
        self.journal_button = _button("Journal", None, "segment")
        self.reports_button = _button("Reports", None, "segment")
        for i, button in enumerate((self.journal_button, self.reports_button)):
            button.setCheckable(True)
            group.addButton(button, i)
            switch.addWidget(button)
        self.journal_button.setChecked(True)
        switch.addStretch()
        layout.addLayout(switch)
        self.history_views = QStackedWidget()
        group.idClicked.connect(self.history_views.setCurrentIndex)
        self.journal = ObservingJournal()
        self.journal.open_report.connect(self._open_report)
        self.journal.page_requested.connect(self._turn_journal_page)
        journal_area = _scroll(self.journal)
        self.journal.entry_activated.connect(lambda: journal_area.ensureWidgetVisible(self.journal.reader, 0, 8))
        self.history_views.addWidget(journal_area)
        self.history = ResearchColumns()
        self.history_list = self.history.rows
        self.reports_area = _scroll(self.history)
        self.history_views.addWidget(self.reports_area)
        layout.addWidget(self.history_views, 1)
        self.journal_dock = SessionDock(self.worker, self.show_worker)
        layout.addWidget(self.journal_dock)

    def _turn_journal_page(self, older):
        if self._pending:
            self._message("Refresh in progress. Try again in a moment.")
            return
        pages = self._journal_pages
        if older:
            self._requested_pages = pages + [(self.journal.before, self.journal.selection)]
        else:
            self._requested_pages = pages[:-1]
        self._send("catalog")

    def _show_journal(self):
        self.journal_button.click()
        self.tabs.setCurrentWidget(self.history_page)

    def _show_highlight(self):
        self._reveal_report(self._highlight_card)

    def _open_report(self, row):
        key = report_key(row)
        card = self._report_cards.get(key)
        if card is None:
            # A journal entry can predate the most recent 100 submissions.
            self._pinned_key = key
            card = self._pin_report(row)
        self._reveal_report(card)

    def _pin_report(self, row):
        clear_rows(self.pinned)
        self.pinned.parentWidget().show()
        self.pinned.addWidget(_label("FROM YOUR JOURNAL", "eyebrow"))
        card = self._report_card(row)
        self.pinned.addWidget(card)
        return card

    def _reveal_report(self, card):
        self.reports_button.click()
        self.tabs.setCurrentWidget(self.history_page)
        if card is not None:
            self.history_list.activate()
            self.reports_area.ensureWidgetVisible(card)
            card.setFocus()

    def _research_highlight(self, entries):
        # Feature the latest lead. Each other finding stays with its own report.
        for row, entry in enumerate(entries):
            message = research_finding(entry)
            if message:
                break
        else:
            row = next((i for i, e in enumerate(entries)
                        if e.get("earned") and e.get("verdict") != "rejected"), None)
            if row is None:
                return None
            entry = entries[row]
            message = (f"Your computer earned {entry['earned']:,} RC for this search",
                       "Your work helps the team track which observations have been checked. "
                       "You earn the same credit even when a search finds nothing.")
        card = QFrame()
        card.setObjectName("highlight")
        box = QVBoxLayout(card)
        box.setContentsMargins(16, 14, 16, 14)
        box.setSpacing(6)
        line = QHBoxLayout()
        line.addWidget(_label("RESEARCH HIGHLIGHT", "eyebrow"), 1)
        view = _button("View report", None)
        line.addWidget(view)
        box.addLayout(line)
        box.addWidget(_label(message[0], "heading"))
        box.addWidget(_label(message[1], "bodyText"))
        box.addWidget(_label(entry["title"] + "   ·   " + observations(entry["batch_key"])))
        self.history.add_summary(card)
        return row, view

    def _history(self, entries, journal=None):
        journal = journal or {}
        self.journal.sync(entries, self._snapshot.get("totals", {}), journal, bool(self._journal_pages))
        self.history.clear()
        self._report_cards.clear()
        pinned = QWidget()
        pinned.hide()
        self.pinned = QVBoxLayout(pinned)
        self.pinned.setContentsMargins(0, 0, 0, 0)
        self.history_list.addWidget(pinned)
        if self._pinned_key:
            previous = next((r for r in journal.get("older", []) if report_key(r) == self._pinned_key), None)
            if previous:
                self._pin_report(previous)
            else:
                self._pinned_key = None
        spotlight = self._research_highlight(entries)
        self._highlight_card = None
        if self.overview is not None:
            self.overview.sync_highlight(entries[spotlight[0]] if spotlight else None)
        if self._snapshot:
            self.history.add_summary(personal_summary(self._snapshot))
        if entries:
            accepted = sum(e["verdict"] == "accepted" for e in entries)
            pending = sum(e["verdict"] == "pending" for e in entries)
            self.history.add_row(_label(
                f"{len(entries)} recent submission{'s' if len(entries) != 1 else ''}   ·   "
                f"{accepted} accepted   ·   {pending} awaiting review"))
            self.history.add_row(_label(
                "Your latest 100 reports across all devices. Research credits track your computing work. "
                "Scientific checks can continue after you earn credit."))
        elif not self._snapshot or not self._snapshot["totals"]["reports"]:
            self.history.add_row(_label("No submissions yet. Your reports will appear here after the server receives them."))
        for row, item in enumerate(entries):
            card = self._report_card(item)
            self._report_cards[report_key(item)] = card
            self.history.add_row(card)
            if spotlight and row == spotlight[0]:
                self._highlight_card = card
                spotlight[1].clicked.connect(self._show_highlight)

    @staticmethod
    def _report_card(item):
        card = QFrame()
        card.setObjectName("campaign")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        line = QHBoxLayout()
        line.addWidget(_label(item["title"], "campaignTitle"), 1)
        verdict = {"pending": "Under review", "accepted": "Accepted", "rejected": "Requeued"}[item["verdict"]]
        line.addWidget(_label(verdict, "joined" if verdict == "Accepted" else "subtle", wrap=False))
        layout.addLayout(line)
        if "run_rc" in item:
            points = item.get("earned",0)
            if points:
                rate = f"+{points:,} RC earned"
            elif item["verdict"]=="pending" and item["run_rc"]:
                rate = f"{item['run_rc']:,} RC pending"
            else:
                rate = "Unscored pilot" if not item["run_rc"] else "No credits"
            if item.get("team"):
                rate += "   ·   " + item["team"]
            layout.addWidget(_label(rate,"joined" if points else "subtle"))
        stamp = datetime.fromisoformat(item["received_at"].replace("Z", "+00:00")).astimezone()
        date = _label(observations(item["batch_key"]), "bodyText")
        date.setToolTip(item["batch_key"])
        layout.addWidget(date)
        finding = research_finding(item)
        if finding:
            layout.addWidget(_label(finding[0], "joined"))
            layout.addWidget(_label(finding[1], "bodyText"))
        layout.addWidget(_label(report_summary(item)))
        layout.addWidget(_label(f"Submitted {stamp:%d %b %Y · %H:%M}   ·   {item['label']}"))
        if item.get("analysis"):
            label = {"provisional": "Waiting for another volunteer to check the same images",
                     "reproduced": "Two volunteers found matching results",
                     "disputed": "The comparison needs further review",
                     "single": "One computer completed this search",
                     "held": "Some checks need a closer look", "queued": "Waiting for the server to check this report",
                     "failed": "The server could not finish checking this report"}.get(item["analysis"], "Waiting")
            stage = item.get("review_stage")
            label = {
                "third_check": "The first comparison was inconclusive. A third independent check was requested.",
                "three_returned": "Three reports are in. The comparison needs further investigation.",
                "outside_pair": "The other two reports matched. Your result differed.",
            }.get(stage, label)
            matched = item["analysis"] == "reproduced" and stage != "outside_pair"
            layout.addWidget(_label(label, "joined" if matched else "subtle"))
        card.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        return card

    @staticmethod
    def _campaign(row: dict) -> dict:
        if (row["state"] not in ("open", "paused") or type(row["joined"]) is not bool
                or type(row["units"]) is not int or row["units"] < 0 or not isinstance(row["title"], str)):
            raise ValueError()
        return dict(row, id=str(UUID(str(row["id"]))))

    def _card(self, campaign, *, detail=False):
        return campaign_card(campaign_for_display(campaign, self.run), self._membership, self._prepare_start,
                             self.run.campaign if self.run.active else "", self._show_details,
                             detail=detail, gpu=self._gpu.available,
                             gpu_note=self._gpu.summary if self._gpu.available else self._gpu.reason)

    def _render(self) -> None:
        if self.overview is not None:
            self.overview.sync_catalog(self._campaigns, self._snapshot.get("totals") or {})
        self._render_details()
        cards = []
        self.campaign_hint.setVisible(not self.run.active)
        self.policy_hint.setVisible(not self.run.active)
        count = sum(c["joined"] for c in self._campaigns)
        self.joined_only.setText(f"Joined ({count})")
        query = self.search.text().strip().casefold()
        matching = []
        for campaign in self._campaigns:
            family = campaign_family(campaign) or ""
            if (self.joined_only.isChecked() and not campaign["joined"]) or (
                    query not in campaign["title"].casefold() and query not in family.casefold()):
                continue
            if self.compatible_only.isChecked() and not compatible(campaign, gpu=self._gpu.available):
                continue
            matching.append(campaign)
        cards.extend(self._card(c) for c in matching)
        if not cards and self._loaded:
            if query or self.compatible_only.isChecked():
                empty = "No matching campaigns. Try a different name or filter."
            elif self.joined_only.isChecked():
                empty = "You haven’t joined a campaign yet. Turn off the Joined filter to browse."
            else:
                empty = "No campaigns are open for you yet. Refresh when the operator opens a campaign."
            cards.append(_label(empty))
        self.results.set_cards(cards)

    def _membership(self, campaign: dict) -> None:
        if self.run.active or (self._pending and self._pending != "reconcile"):
            return
        if campaign["joined"]:
            box = QMessageBox(self)
            box.setWindowTitle("Leave campaign")
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(f"Leave {campaign['title']}?")
            box.setInformativeText("This returns all unfinished work for this campaign, including assignments on other devices.")
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            if box.exec() != QMessageBox.StandardButton.Yes or campaign not in self._campaigns:
                return
        self._target = campaign["id"]
        self._send("leave" if campaign["joined"] else "join", id=self._target)

    def _disconnected(self, reason: str) -> None:
        working = self.run.active
        if self.tray.isVisible():
            self.restore_panel()
        self.shutdown()
        if self.isVisible() and not self._quit_after_stop:
            self._restore_saved_account()
        detail = " Worker stopped. Check Worker and My research after signing in again." if working else ""
        self._message(_MESSAGES.get(reason, _MESSAGES["service"]) + detail, error=True)
        self._finish_app_close()

    def _finish_app_close(self):
        if self._quit_after_stop:
            self._quit_after_stop = False
            QTimer.singleShot(0, self._owner.close)

    def request_app_close(self):
        self._quit_after_stop = True
        self.reject()
        if not self._closing:
            if self.run.active:
                self._quit_after_stop = False
            else:
                self._finish_app_close()

    def reject(self):
        if self.run.active:
            if not self._closing and QMessageBox.question(
                    self, "Stop worker and sign out?",
                    "Closing stops processing and returns unfinished work. A report already sent may still be recorded.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes:
                if self.run.active:
                    self._closing = True
                    self.run.stop()
                else:
                    super().reject()
            return
        super().reject()

    def shutdown(self) -> None:
        self.tray.hide()
        self._save_after_login = None
        self._used_saved = False
        self._queued_worker = None
        self._queued_action = None
        self._refresh_later = False
        self._autostart = ""
        self._reconcile_gen += 1
        self._reconcile_timer.stop()
        self._reconcile_queue.clear()
        self._reconcile_scan = None
        self._reconcile_clean = None
        self._reconcile_started = False
        self._reconcile_done = False
        self._start_after_reconcile = ""
        if self._name_dialog is not None:
            self._name_dialog.reject()
        self._set_attribution(None)
        self._session_timer.stop()
        self._refresh_timer.stop()
        self._close_details()
        self.banner.account.setChecked(False)
        self._snapshot = {}
        self.stamp.clear()
        self.community.update({})
        self.compatible_only.setChecked(False)
        self._closing = False
        self.run.reset()
        self._running()
        self.worker.clear()
        self._journal_pages.clear()
        self._requested_pages = self._pinned_key = None
        self.journal_button.click()
        self._history([])
        self.tabs.setCurrentIndex(0)
        self._connection.shutdown()
        self._pending = self._target = ""
        self._campaigns.clear()
        self._loaded = False
        self._pages.setEnabled(True)
        self._pages.setCurrentIndex(0)
        self.display_name.clear()
        self.address.clear()
        self.name.clear()
        self.email.clear()
        self.joined_only.setChecked(False)
        self.search.clear()
        self._render()
        self._set_mode(False)


class WorkerPage(QWidget):
    register_and_start = Signal(str)

    def __init__(self, run: WorkerRun, persist=False, *, gpu: GpuCapability | None = None, before_start=None):
        super().__init__()
        self.run = run
        self._gpu = gpu or GpuCapability(False)
        self._before_start = before_start
        self._campaigns_by_id: dict[str, dict] = {}
        self._heading_size = self._spacious = None
        self.run.changed.connect(self.show_progress)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.columns = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self.columns.setContentsMargins(0, 14, 0, 10)
        self.columns.setSpacing(16)
        self.main = QWidget()
        self.main.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self.main)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.columns.addWidget(self.main, 3)
        self.config = QWidget()
        grid = QGridLayout(self.config)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.campaign = QComboBox()
        self.device = QComboBox()
        self.add_device = _button("Add device", None)
        for name, combo in (("Campaign", self.campaign), ("Device", self.device)):
            combo.setAccessibleName(name)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
        grid.addWidget(_label("Campaign", "", wrap=False), 0, 0)
        grid.addWidget(self.campaign, 0, 1)
        self.details_button = _button("Details", None, "link")
        self.details_button.setAccessibleName("View campaign details")
        grid.addWidget(self.details_button, 0, 2)
        grid.setColumnStretch(1, 1)
        self.load = LoadControls(run, persist, gpu_summary=self._gpu.summary if self._gpu.available else "")
        self.batch_limit = self.load.batches
        self.minutes = self.load.minutes
        self.cores = self.load.cores
        self.device.activated.connect(lambda _: self.remember(self.device.currentData()))
        limits = QHBoxLayout()
        limits.setSpacing(9)
        for caption, control in (("Max batches", self.batch_limit), ("Max minutes", self.minutes)):
            limits.addWidget(_label(caption))
            limits.addWidget(control, 1)
        grid.addWidget(_label("Limits"), 1, 0)
        grid.addLayout(limits, 1, 1, 1, 2)
        layout.addWidget(self.config)
        self._build_session()
        layout.addWidget(self.sky, 3)
        self.summary = CampaignSummary()
        layout.addWidget(self.summary, 1)
        self._build_sidebar()
        self.columns.addWidget(self.sidebar, 2)
        self._was_active = False
        self.load.advanced.toggled.connect(self.show_progress)
        self.load.changed.connect(self.show_progress)
        self.campaign.currentIndexChanged.connect(self.show_progress)
        self.device.currentIndexChanged.connect(self.show_progress)
        self.batch_limit.valueChanged.connect(self.show_progress)
        self.minutes.valueChanged.connect(self.show_progress)
        self.clear()

    def _build_session(self):
        self.sky = CampaignArt(session=True)
        self.sky.setToolTip("Artist’s impression")
        hero = QVBoxLayout(self.sky)
        hero.setContentsMargins(24, 22, 24, 22)
        hero.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(13)
        self.running_badge = _label("", "joined", wrap=False)
        self.mode = _label("", "bodyText")
        top.addWidget(self.running_badge)
        top.addWidget(self.mode, 1)
        hero.addLayout(top)
        self.active_campaign = _label("", "heading")
        title = QHBoxLayout()
        title.addWidget(self.active_campaign, 3)
        title.addStretch(2)
        hero.addLayout(title)
        hero.addStretch(2)
        self.batch_number = _label("", "bodyText")
        hero.addWidget(self.batch_number)
        self.status = _label("", "title")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        hero.addWidget(self.status)
        line = QHBoxLayout()
        line.setSpacing(14)
        self.bar = QProgressBar()
        self.bar.setAccessibleName("Current batch progress")
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.percent = _label("", "number", wrap=False)
        line.addWidget(self.bar, 1)
        line.addWidget(self.percent)
        hero.addLayout(line)
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.session_eta = ("", "")
        self.session_title = _label("", "bodyText")
        stats.addWidget(self.session_title, 1)
        self.more = _button("Batch details", None, "link")
        self.more.setCheckable(True)
        self.more.toggled.connect(self.show_progress)
        stats.addWidget(self.more)
        hero.addLayout(stats)
        self.segments = SessionBar()
        hero.addWidget(self.segments)
        self.detail = _label("", "bodyText")
        self.timing = _label("")
        hero.addWidget(self.detail)
        hero.addWidget(self.timing)
        hero.addSpacing(16)
        controls = QHBoxLayout()
        controls.setSpacing(9)
        self.start = _button("Start", self._start, "primary")
        self.pause = _button("Pause", self.run.pause, "primary")
        self.auto_check = QCheckBox(f"Check for new work every {POLL_SECONDS} seconds")
        self.auto_check.clicked.connect(self.run.pause)
        self.stop = _button("Stop", lambda: self.run.stop("Session ended." if self.run.checking_for_work else "Stopped."), "stop")
        self.finish = _button("Finish after this batch", self.run.finish_current)
        self.finish.setCheckable(True)
        self.finish.setToolTip("Submit the current batch and stop. Existing time limits still apply.")
        self.give_back = _button("Return batch", None)
        for button in (self.start, self.pause, self.auto_check, self.finish, self.give_back):
            controls.addWidget(button)
        controls.addStretch()
        controls.addWidget(self.stop)
        hero.addLayout(controls)

    def _build_sidebar(self):
        # Only this stack changes when settings open. Its contents scroll independently
        # so even the longest Advanced form cannot set the session's minimum size.
        self.sidebar = QFrame()
        self.sidebar.setObjectName("campaign")
        self.sidebar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box = QVBoxLayout(self.sidebar)
        box.setContentsMargins(16, 16, 16, 16)
        box.setSpacing(14)
        switch = QFrame()
        switch.setObjectName("switch")
        tabs = QHBoxLayout(switch)
        tabs.setContentsMargins(4, 4, 4, 4)
        group = QButtonGroup(switch)
        self.activity_button = _button("Activity", None, "segment")
        self.settings = _button("Worker settings", None, "segment")
        for button in (self.activity_button, self.settings):
            button.setCheckable(True)
            group.addButton(button)
            tabs.addWidget(button, 1)
        box.addWidget(switch)
        self.views = QStackedWidget()
        self.views.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        box.addWidget(self.views, 1)
        self.activity = ActivityLog()
        self.activity.log.setObjectName("workerLog")
        self.views.addWidget(self.activity)

        form = QWidget()
        form.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fields = QVBoxLayout(form)
        fields.setContentsMargins(0, 0, 8, 0)
        fields.setSpacing(14)
        self.devices = QWidget()
        device = QHBoxLayout(self.devices)
        device.setContentsMargins(0, 0, 0, 0)
        device.addWidget(_label("Device", "", wrap=False))
        device.addWidget(self.device, 1)
        device.addWidget(self.add_device)
        fields.addWidget(self.devices)
        self.load.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fields.addWidget(self.load)
        self.privacy = _label("Images stay on this PC. CAst shares measurements, matches, image fingerprints and brief failure diagnostics.")
        fields.addWidget(self.privacy)
        fields.addStretch()
        self.settings_area = _scroll(form)
        self.settings_area.setObjectName("workerSettings")
        self.views.addWidget(self.settings_area)
        self.settings.toggled.connect(lambda checked: self.views.setCurrentIndex(int(checked)))
        self.settings.setChecked(True)
        self.minimize = _button("Minimize to tray", None, "link")
        self.minimize.setToolTip("Click the CAst tray icon to reopen. Right-click it for worker controls.")
        box.addWidget(self.minimize, 0, Qt.AlignmentFlag.AlignRight)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = event.size().width()
        wide = width >= 980
        direction = QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom
        self.columns.setDirection(direction)
        self.sidebar.setMinimumHeight(420 if wide else 380)
        self.main.setMinimumHeight(0 if wide else 370)
        # The activity and settings panes share the same space at every size.
        panel_width = width * 3 // 5 if wide else width
        pad = max(16, min(36, panel_width // 28))
        self.sky.layout().setContentsMargins(pad, pad, pad, pad)
        self.sidebar.layout().setContentsMargins(pad, pad, pad, pad)
        self.summary.box.setContentsMargins(pad, max(14, pad - 5), pad, max(14, pad - 5))
        self._fit_heading()
        spacious = width >= 1480
        if spacious != self._spacious:
            self._spacious = spacious
            self.setStyleSheet("""
                QLabel#heading {font-size:24px;}
                QLabel#number {font-size:24px;}
                QLabel#campaignTitle {font-size:20px;}
                QLabel#bodyText, QLabel#subtle, QLabel#positive, QLabel#joined {font-size:16px;}
                QPushButton {font-size:16px; padding:11px 19px;}
                QTextEdit {font-size:16px;}
            """ if spacious else "")

    def _fit_heading(self):
        width = self.width()
        available = width * 3 // 5 if width >= 980 else width
        size = min(44, max(24, available // 21))
        # Preserve the full diagnostic text and batch ID for long failure states.
        if len(self.status.text()) > 70:
            size = min(20, size)
        if size != self._heading_size:
            self._heading_size = size
            self.status.setStyleSheet(f"font-size:{size}px; font-weight:600; color:#f6faff;")

    def clear(self):
        self.engine = self.new_device = ""
        self.engines = []
        self._campaigns_by_id = {}
        self.leases = []
        self.campaign.clear()
        self.device.clear()
        self.batch_limit.setValue(0)
        self.minutes.setValue(0)
        self.show_progress()

    def engine_ready(self) -> bool:
        if not ENGINE:
            return False
        if self.engines:
            return bool(set(self.engines) & set(SUPPORTED_ENGINES))
        return self.engine == ENGINE

    def remember(self, device):
        if device:
            self.load.save("device/" + device, 1)

    def invalidate(self):
        self.engine = ""
        self.engines = []
        self.show_progress()

    def update_catalog(self, campaigns, data):
        self.engine = data.get("engine", "")
        self.engines = list(data.get("engines") or ([self.engine] if self.engine else []))
        self.leases = [lease for lease in data.get("leases", []) if seconds_left(lease["expires_at"]) > 0]
        previous = self.new_device or self.device.currentData()
        self.new_device = ""
        self.device.clear()
        for item in data.get("devices", []):
            self.device.addItem(item["label"], str(UUID(item["id"])))
        self.device.setPlaceholderText("Register this PC" if not self.device.count() else "Select this PC")
        index = self.device.findData(previous)
        if index < 0:
            for i in range(self.device.count()):
                if (self.device.itemText(i) == self.load.device_label
                        or self.load.integer("device/" + self.device.itemData(i), 0)):
                    index = i
                    break
        self.device.setCurrentIndex(index)
        self.update_memberships(campaigns)

    def refresh_progress(self, campaigns):
        # A catalog refresh must never change the campaign/device of a running job.
        self._campaigns_by_id = {c["id"]: c for c in campaigns}
        self.show_progress()

    def update_memberships(self, campaigns):
        previous = self.campaign.currentData()
        self.campaign.clear()
        joined = {c["id"] for c in campaigns if c["joined"]}
        self.followups = {c["id"] for c in campaigns if c.get("archive_mode") in ("ztf", "both")}
        self.leases = [lease for lease in self.leases if lease["campaign_id"] in joined]
        self._campaigns_by_id = {c["id"]: c for c in campaigns}
        for c in campaigns:
            if c["joined"] and c["state"] == "open" and compatible(c, gpu=self._gpu.available):
                self.campaign.addItem(c["title"], c["id"])
        self.campaign.setPlaceholderText("Join an open campaign")
        if self.campaign.count():
            self.campaign.setCurrentIndex(max(0, self.campaign.findData(previous)))
        self.show_progress()

    def selected_lease(self):
        return next((a for a in self.leases if a["device_id"] == self.device.currentData()), None)

    def _start(self, *, skip_reconcile=False):
        if not self.start.isEnabled() or self.run.active:
            return
        if not self.device.currentData():
            self.register_and_start.emit(self.campaign.currentData())
            return
        cid = self.campaign.currentData()
        if not skip_reconcile and self._before_start and self._before_start(cid):
            return
        self.remember(self.device.currentData())
        if self.load.store is not None:
            # A removable drive may have reappeared since startup.
            QThreadPool.globalInstance().start(cleanup_on_startup)
        campaign = self._campaigns_by_id.get(cid, {})
        self.run.start(cid, self.device.currentData(),
                       self.batch_limit.value(), self.run.policy[0], self.minutes.value(),
                       campaign_engine=campaign.get("engine_version") or ENGINE,
                       campaign_engines=campaign.get("engines", ()),
                       has_prior_reports=campaign.get("my_reports", 0) > 0)

    def check_summary(self):
        return "Checks paused" if self.run.held else f"Checks every {POLL_SECONDS} seconds"

    def run_plan(self):
        batches, minutes = self.batch_limit.value(), self.minutes.value()
        limits = []
        if batches:
            limits.append(f"{batches} batch" + ("es" if batches != 1 else ""))
        if minutes:
            limits.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
        if not limits:
            return f"Continuous work   ·   Checks every {POLL_SECONDS} seconds when the queue is empty."
        return "Stop after " + " or ".join(limits) + (", whichever comes first." if len(limits) == 2 else ".")

    def target(self):
        return self.run.completed + 1 if self.run.finish_after_batch else self.run.limit

    def session_count(self):
        total = self.target()
        count = f"{self.run.completed} of {total}" if total else str(self.run.completed)
        return f"{count} {'batch' if (total or self.run.completed) == 1 else 'batches'} submitted"

    def batch_label(self):
        run = self.run
        if not run.batch:
            return self.status.text()
        return f"{self.batch_number.text()}   ·   {self.status.text()}   ·   {run.percent}%"

    def show_progress(self):
        run = self.run
        lease = self.selected_lease()
        ready = self.engine_ready()
        self.campaign.setEnabled(not run.active)
        self.campaign.setToolTip("End this session to switch campaigns. You can still browse Details."
                                 if run.active else self.campaign.currentText())
        if run.active != self._was_active:
            self._was_active = run.active
            if run.active:
                self.activity_button.setChecked(True)
            self.more.setChecked(False)
        campaign = self._campaigns_by_id.get(run.campaign if run.active else self.campaign.currentData(), {})
        self.active_campaign.setText(campaign.get("title") or self.campaign.currentText() or "Research worker")
        checking = run.checking_for_work
        self.details_button.setVisible("members" in campaign)
        self.summary.sync(campaign, checking_for_work=checking)
        self.sky.set_campaign(campaign)
        state = run.state_label
        self.running_badge.setVisible(run.active)
        self.running_badge.setText("●  " + state)
        self.mode.setVisible(run.active)
        self.mode.setText("Finishing after this batch" if run.finish_after_batch else
                          "Limited session" if run.limit or math.isfinite(run.deadline) else "Continuous session")
        self.pause.setVisible(run.active and not checking)
        self.auto_check.setVisible(checking)
        self.auto_check.setChecked(checking and not run.held)
        self.auto_check.setEnabled(bool(run.next_claim))
        self.stop.setText("End session" if checking else "Stop")
        self.stop.setToolTip("Stop checking for new batches" if checking else "Stop now and return unfinished work")
        self.stop.setVisible(run.active)
        self.start.setVisible(not run.active)
        self.finish.setVisible(run.active and not run.waiting and bool(run.batch or not run.completed))
        self.finish.setEnabled(run.active and not run.reason and run.pending != "release")
        self.finish.setChecked(run.finish_after_batch)
        self.finish.setText("Undo finish" if run.finish_after_batch else "Finish after this batch")
        events = run.activity if run.active or run.campaign == self.campaign.currentData() else ()
        has_activity = run.active or bool(events)
        self.activity_button.setEnabled(has_activity)
        if not has_activity:
            self.settings.setChecked(True)
        self.activity.sync(events)
        self.activity.state.setText(state if run.active else "Session ended")
        if checking:
            self.activity.resources.setText("No analysis running   ·   " + self.check_summary())
        else:
            cpus = "CPU" if self.load.max_cpu == 1 else "CPUs"
            self.activity.resources.setText(
                f"{self.load.mode} load   ·   Up to {run.policy[0]} of {self.load.max_cpu} logical {cpus}")
        self.session_title.setVisible(run.active and not checking)
        has_batch = run.active and bool(run.batch)
        self.more.setVisible(has_batch)
        details_open = has_batch and self.more.isChecked()
        self.segments.sync(run.completed, self.target() if details_open else 0, has_batch)
        self.detail.setVisible(not run.active or details_open or run.waiting)
        in_batch = run.active and bool(run.job or run.pending == "submit")
        self.batch_number.setVisible(in_batch)
        self.percent.setVisible(in_batch)
        self.percent.setText(f"{run.percent}%")
        self.devices.setVisible(not run.active and (self.load.advanced.isChecked() or self.device.count() >= 8 or bool(lease)))
        self.give_back.setVisible(bool(lease and ready and not run.active))
        # Compact views share this action. On the Worker itself a checkbox controls polling.
        action = "Resume" if run.pausing else "Pause"
        self.pause.setText(action + " checks" if checking else action)
        self.pause.setToolTip(action + " automatic checks" if checking else
                              "Resume analysis" if run.pausing else "Pause after the current step")
        self.pause.setEnabled(bool(run.active and (run.job or run.next_claim) and not run.reason))
        self.stop.setEnabled(run.active and not run.reason)
        self.add_device.setEnabled(ready and self.device.count() < 8)
        last_stage = run.stage if run.active or run.campaign == self.campaign.currentData() else ""
        self.bar.setValue(run.percent)
        self.bar.setVisible(bool(run.job or run.pending == "submit" or
                                 (not run.active and last_stage and run.completed and run.percent)))
        self.timing.setVisible(details_open)
        if run.active:
            headline, basis = self.session_eta = session_estimate(run, monotonic())
            self.start.setEnabled(False)
            if checking:
                self.session_title.clear()
                self.status.setText(run.stage)
                self._fit_heading()
                submitted = f"{self.session_count()} this session. " if run.completed else ""
                message = ("Resume checks to look for new work." if run.held else
                           "CAst will start new batches automatically.")
                self.detail.setText(f"{submitted}No images being processed. {message}")
                self.detail.setToolTip("")
                return
            if headline == "No set end":
                time_left = basis.removeprefix("Continuous session · ")
            else:
                time_left = headline + (" in session" if headline.endswith(" left") else "")
            self.session_title.setText(time_left + "   ·   " + self.session_count())
            self.session_title.setToolTip(basis)
            prefix = "Paused  ·  " if run.held else "Pausing after this step · " if run.pausing else ""
            stage = stage_text(run.stage)
            batch = f"Batch {run.completed + 1}"
            target = re.fullmatch(r"Searching for eclipses \((\d+)/(\d+)\)", stage)
            if target:
                batch += f"   ·   Target {target[1]} of {target[2]}"
                stage = "Searching for eclipses"
            self.batch_number.setText(batch)
            self.status.setText(prefix + stage)
            self._fit_heading()
            count = f" of {self.target()}" if self.target() else ""
            step = f"Batch {run.completed + 1}{count}   ·   {run.percent}%   ·   {run.completed} submitted"
            if run.next_claim:
                step = f"{run.completed} submitted   ·   No images being processed"
            self.detail.setText(f"{step}\n{observations(run.batch)}" if run.batch else step)
            self.detail.setToolTip(run.batch)
            now = monotonic()
            def clock(end):
                minutes, seconds = divmod(max(0, int(end - now)), 60)
                return f"{minutes}:{seconds:02d}"
            if run.finish_after_batch:
                timing = "Finish after this batch"
                if math.isfinite(run.deadline):
                    timing += "    ·    Run remaining " + clock(run.deadline)
            elif math.isfinite(run.deadline):
                timing = "Run remaining " + clock(run.deadline)
            elif run.limit:
                timing = self.run_plan()
            else:
                timing = "Continuous"
            if run.due:
                timing += "    ·    Assignment expires in " + clock(run.due)
            if run.last_batch:
                timing += "    ·    Last batch " + run.last_batch
            self.timing.setText(timing)
            return

        if not ENGINE:
            detail = WORKER_UNAVAILABLE
        elif not ready:
            detail = "Refresh to load worker settings."
        elif not self.campaign.currentData():
            detail = "Join an open campaign in Campaigns to start."
        elif not self.device.count():
            detail = ""
        elif not self.device.currentData():
            detail = "Select a registered PC. The device limit is eight." if self.device.count() >= 8 else ""
        elif lease and lease["campaign_id"] != self.campaign.currentData():
            detail = "This device has a batch in another campaign. Select that campaign or return the batch."
        else:
            detail = ""
        finished = campaign_finished(campaign) and not lease
        self.start.setEnabled(not detail)
        self.start.setText(("Check for work" if self.batch_limit.value() else "Watch for new work")
                           if finished else "Start")
        self.status.setText(last_stage or (("Caught up" if campaign.get("permanent") else "Finished") if finished else
                            "Ready to start" if not detail else "Set up your worker"))
        self._fit_heading()
        if self.start.isEnabled() and not self.device.currentData():
            detail = "Starting a session registers this PC automatically. Choose an existing device under Advanced."
        if lease and ready:
            expires = datetime.fromisoformat(lease["expires_at"].replace("Z", "+00:00")).astimezone()
            detail = (detail or "Start to retry this assignment.") + f"   {observations(lease['batch_key'])} · due {expires:%H:%M}"
        if last_stage:
            count = f" of {run.limit}" if run.limit and run.limit > 1 else ""
            unit = "batch" if (run.limit or run.completed) == 1 else "batches"
            summary = f"{run.completed}{count} {unit} submitted."
            if run.last_batch:
                summary += f" Last batch took {run.last_batch}."
            detail = " ".join(filter(None, (summary, detail)))
        if finished:
            message = ("No batches left for you. New follow-ups may appear." if self.batch_limit.value() else
                       f"No batches left for you. Watch for new work to check every {POLL_SECONDS} seconds.")
            detail = " ".join(filter(None, (message, detail)))
        elif self.start.isEnabled():
            plan = self.run_plan()
            if last_stage:
                plan = "Next run   ·   " + plan
            detail = "\n".join(filter(None, (detail.strip(), plan)))
        self.detail.setToolTip(lease["batch_key"] if lease else "")
        self.detail.setText(detail)
