"""Persistent launcher navigation and Research Network status."""
from html import escape

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy,
)

from photometry_app.app_metadata import APP_DISPLAY_NAME, APP_VERSION, APP_WINDOW_TITLE_NAME, application_icon_path


_CONTENT_MAX_WIDTH = 2160
_CONTENT_WIDTH_RATIO = 0.914


def launcher_content_width(viewport_width: int) -> int:
    """Use most of the window, leaving balanced side margins."""

    host = max(0, int(viewport_width))
    if host <= 0:
        return 320
    target = int(round(host * _CONTENT_WIDTH_RATIO))
    # Keep the desktop grid stable, then let the previews grow on wide screens.
    wide_target = max(1400, round(host * 0.84))
    return max(320, min(_CONTENT_MAX_WIDTH, target, wide_target))


_PATHS = {
    "home": "M3 10L12 3L21 10V21H15V14H9V21H3Z",
    "assistant": "M5 3H19Q22 3 22 6V15Q22 18 19 18H10L4 22V18Q2 18 2 15V6Q2 3 5 3Z M7 9H17M7 13H14",
    "scope": "M20 12A8 8 0 1 1 4 12A8 8 0 1 1 20 12M2 12H7M17 12H22M12 2V7M12 17V22M11 12H13",
    "book": "M12 6Q7 3 2 5V19Q7 17 12 20Q17 17 22 19V5Q17 3 12 6V20",
    "settings": "M10 2H14L15 5L17 6L20 5L22 9L19.8 11V13L22 15L20 19L17 18L15 19L14 22H10L9 19L7 18L4 19L2 15L4.2 13V11L2 9L4 5L7 6L9 5Z M15.5 12A3.5 3.5 0 1 1 8.5 12A3.5 3.5 0 1 1 15.5 12",
    "compass": "M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M16.5 7.5L13.6 13.6L7.5 16.5L10.4 10.4Z",
    "orbit": "M20 12A8 8 0 1 1 4 12A8 8 0 1 1 20 12M5 12C-4 21 5 20 14 15S26 3 16 7",
    "network": "M10 6a2.5 2.5 0 1 1 5 0a2.5 2.5 0 1 1-5 0 M2 18a2.5 2.5 0 1 1 5 0a2.5 2.5 0 1 1-5 0 M17 18a2.5 2.5 0 1 1 5 0a2.5 2.5 0 1 1-5 0 M11 8L6 16M14 8L18 16M7 18H17",
}


def launcher_icon(name: str, color: str) -> QIcon:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{_PATHS[name]}" fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(svg.encode("ascii")).render(painter)
    painter.end()
    return QIcon(pixmap)


def _button(name, text, icon=None):
    button = QPushButton(text)
    button.setObjectName(name)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        button.setIcon(launcher_icon(icon, "#b2bed1"))
        button.setIconSize(QSize(19, 19))
    return button


class LauncherNavigation(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("launcherNavigation")
        self.setFixedHeight(68)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setSpacing(8)
        self.logo = QLabel()
        path = application_icon_path()
        if path:
            self.logo.setPixmap(QIcon(str(path)).pixmap(40, 40))
        self.logo.setToolTip(f"{APP_DISPLAY_NAME} {APP_VERSION}")
        row.addWidget(self.logo)
        self.title = QLabel(APP_WINDOW_TITLE_NAME)
        self.title.setObjectName("modeLauncherHeaderTitle")
        self.title.setToolTip(self.logo.toolTip())
        row.addWidget(self.title)
        self.home = _button("modeLauncherHome", "Home", "home")
        self.research = _button("modeLauncherResearch", "Research Network", "network")
        self.research.setToolTip("Browse campaigns and manage research. Ctrl+Shift+R opens a separate window.")
        self.assistant = _button("modeLauncherAssistant", "AI Assistant", "assistant")
        self.assistant.setCheckable(True)
        self.assistant.setToolTip("Ask how to use CAst (Ctrl+Shift+A)")
        self.tutorials = _button("modeLauncherTutorials", "Tutorials", "book")
        self.tutorials.setToolTip("Open the CAst tutorials and sample datasets in your browser")
        self.settings = _button("modeLauncherSettings", "Settings", "settings")
        for button in (self.home, self.research):
            button.setCheckable(True)
            button.setAutoExclusive(True)
            row.addWidget(button)
        self.home.setChecked(True)
        row.addWidget(self.assistant)
        row.addWidget(self.tutorials)
        row.addStretch()
        row.addWidget(self.settings)
        self.setStyleSheet("""
            #launcherNavigation {background:#0d1421; border:none; border-bottom:1px solid #233043;}
            QLabel {background:transparent; border:none; padding:0;}
            #modeLauncherHeaderTitle {font-size:23px; font-weight:600; color:#f1f5fc; padding-right:25px;}
            QPushButton {background:transparent; color:#b2bed1; font-size:15px; font-weight:600;
                border:0; border-radius:0; padding:0 12px; min-height:64px; border-bottom:3px solid transparent;}
            QPushButton:checked {color:white; border-bottom-color:#68e3ca;}
            QPushButton#modeLauncherAssistant:checked {background:#153039; color:#80ede0; border-bottom-color:transparent;}
            QPushButton:focus, QPushButton:hover {background:#1a293a; color:white; border-bottom-color:#68e3ca;}
        """)

    def fit(self, width, margin):
        self.layout().setContentsMargins(margin, 0, max(0, margin-12), 0)
        available = width - margin - max(0, margin - 12)
        self.title.setVisible(available >= 960)
        self.logo.setVisible(available >= 710)
        for button, label, minimum in (
            (self.settings, "Settings", 660),
            (self.tutorials, "Tutorials", 600),
            (self.home, "Home", 530),
            (self.research, "Research Network", 480),
            (self.assistant, "AI Assistant", 360),
        ):
            button.setText(label if available >= minimum else "")
            button.setAccessibleName(label)
            if not button.toolTip():
                button.setToolTip(label)


LAUNCHER_ASSISTANT_STYLE = """
    QDockWidget#assistantDock {background:#101b2a; color:#eef4ff; font-size:15px; font-weight:600;}
    QDockWidget#assistantDock::title {background:#101b2a; padding:12px; border-bottom:1px solid #29394c;}
    QWidget#assistantPanel, QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {
        background:#101b2a; color:#eef4ff;
    }
    QLabel, QPlainTextEdit {color:#e1e9f5; font-size:14px; background:transparent;}
    QToolButton {color:#b2c5db;}
    QPushButton {background:#1b2c40; border:1px solid #354b66; border-radius:7px;
        color:#e1e9f5; font-size:14px; padding:7px 12px;}
    QPushButton:hover, QPushButton:focus {border-color:#68e3ca; background:#20374d;}
    QPushButton#assistantOpenSettings {background:#81dcd5; color:#091d29; font-weight:600;}
    QPushButton#assistantOpenSettings:hover, QPushButton#assistantOpenSettings:focus {background:#a0f2e8;}
"""


class ResearchActivity(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("researchActivity")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._active = False
        self._signed_in = False
        self._waiting = False
        self.setFixedHeight(54)
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 0, 12, 0)
        row.setSpacing(16)
        self.icon = QLabel()
        self.icon.setPixmap(launcher_icon("network", "#68e3ca").pixmap(21, 21))
        self.heading = QLabel("Research Network")
        self.state = QLabel()
        self.state.setObjectName("activityState")
        self.state.setFixedHeight(26)
        self.heading.setObjectName("activityHeading")
        self.campaign = QLabel()
        self.campaign.setTextFormat(Qt.TextFormat.PlainText)
        self.campaign.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Current batch progress")
        self.bar.setFixedHeight(6)
        self.bar.setMaximumWidth(210)
        self.percent = QLabel()
        self.pause = _button("pauseRun", "Pause")
        self.view = _button("viewRun", "View run  →")
        self.open_network = _button("openNetwork", "Sign in  →")
        for control in (self.icon, self.heading, self.state, self.campaign, self.detail, self.bar,
                        self.percent, self.pause, self.view, self.open_network):
            row.addWidget(control, 2 if control is self.campaign else 1 if control is self.bar else 0)
        self.setStyleSheet("""
            #researchActivity {background:#102631; border:1px solid #244653; border-radius:9px;}
            QLabel {font-size:14px; color:#d9e5ef; background:transparent; border:0; padding:0;}
            #activityHeading {font-weight:600; font-size:15px;}
            #activityState {background:#103937; color:#68e3ca; border-radius:11px; padding:3px 10px; font-weight:600;}
            QProgressBar {background:#2b4152; border:none; border-radius:3px; min-height:6px;}
            QProgressBar::chunk {background:#68e3ca; border-radius:3px;}
            QPushButton {font-size:14px; font-weight:600; color:white; background:transparent; border:0; padding:7px;}
            #viewRun {color:#68e3ca;}
            #openNetwork {color:#99f1de; background:#173f43; border:1px solid #30615f;
                          border-radius:6px; padding:6px 12px;}
            #openNetwork:hover, #openNetwork:focus {background:#235459; border-color:#68e3ca;}
            QPushButton:hover, QPushButton:focus {background:#254352; border-radius:5px;}
            QPushButton:disabled {color:#8796aa;}
        """)
        self.sync()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit(event.size().width())

    def _fit(self, width):
        self.icon.setVisible(width >= (1180 if self._active else 430))
        self.heading.setVisible(not self._active or width >= 1180)
        self.state.setVisible(self._active or (self._signed_in and width >= 550))
        self.detail.setVisible(self._active and width >= 920)
        self.bar.setVisible(self._active and width >= 490 and not self._waiting)
        self.percent.setVisible(self._active and width >= 390 and not self._waiting)
        self.pause.setVisible(self._active)
        self.view.setVisible(self._active)
        self.open_network.setVisible(not self._active)
        self.campaign.setVisible(not self._active or width >= 590)
        spacing = 16 if width >= 700 else 5
        self.layout().setSpacing(spacing)
        if not self._active:
            # Keep the flexible label as a spacer when the full explanation won't fit.
            occupied = sum(w.sizeHint().width() + spacing for w in
                           (self.icon, self.heading, self.state, self.open_network) if not w.isHidden())
            text = ("Choose a campaign to start contributing." if self._signed_in else
                    "Help search telescope images for asteroids with your computer.")
            self.campaign.setText(text if width >= occupied + 32 + self.campaign.fontMetrics().horizontalAdvance(text) else "")

    def sync(self, worker=None, *, signed_in=False):
        self._signed_in = signed_in
        self._active = worker is not None and worker.run.active
        if not self._active:
            self.state.setText("Signed in" if signed_in else "")
            self.open_network.setText("Open network  →" if signed_in else "Sign in  →")
            self.campaign.setToolTip("")
            self.setToolTip("")
            self.detail.clear()
            self.percent.clear()
            self.bar.reset()
            self._fit(self.width())
            return
        run = worker.run
        self.state.setText("●  " + run.state_label)
        self.campaign.setText(worker.active_campaign.text())
        self.campaign.setToolTip(escape(self.campaign.text()))
        if run.checking_for_work:
            self.detail.setText(worker.check_summary())
        elif run.waiting:
            self.detail.setText(f"{run.completed} submitted")
        else:
            limit = f" of {run.limit}" if run.limit else ""
            stage = self.detail.fontMetrics().elidedText(run.stage, Qt.TextElideMode.ElideRight, 235)
            self.detail.setText(f"Batch {run.completed + 1}{limit}  ·  {stage}")
        tooltip = worker.status.text()
        if run.checking_for_work:
            tooltip += "\n" + worker.detail.text() + "\n" + worker.check_summary()
        self.setToolTip(tooltip)
        self._waiting = run.waiting
        self._fit(self.width())
        self.bar.setValue(run.percent)
        self.percent.setText(f"{run.percent}%")
        self.pause.setText(worker.pause.text())
        self.pause.setEnabled(worker.pause.isEnabled())
