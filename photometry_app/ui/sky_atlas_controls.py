"""Shared presentation for the Catalogs dialog and Appearance popup."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QColorDialog, QComboBox, QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from photometry_app.core.sky_atlas import SKY_ATLAS_MARKER_COLORS, SKY_ATLAS_NAMED_MARKER_GROUP


class AtlasPanelComboBox(QComboBox):
    def showPopup(self) -> None:
        # Qt's Windows roll animation puts a temporary window over the atlas
        # before showing the interactive list. Open the native list directly.
        effect = Qt.UIEffect.UI_AnimateCombo
        animated = QApplication.isEffectEnabled(effect)
        if animated:
            QApplication.setEffectEnabled(effect, False)
        try:
            super().showPopup()
        finally:
            if animated:
                QApplication.setEffectEnabled(effect, True)


ATLAS_SETTINGS_STYLE = """
    QDialog#atlasCatalogDialog, QWidget#skyViewPopupCard { background: #101925; color: #e5edf6; }
    QLabel, QCheckBox { color: #e1eaf4; }
    QLabel#atlasPanelTitle { font-size: 21px; font-weight: 600; color: #f2f7ff; }
    QLabel#atlasSectionTitle { color: #98d5e2; font-weight: 600; }
    QTabWidget::pane { border: 0; border-top: 1px solid #334554; background: #101925; }
    QTabBar::tab { color: #adc0d1; background: #101925; padding: 7px 12px; border-bottom: 2px solid transparent; }
    QTabBar::tab:selected { color: #e8faff; background: #203440; border-bottom: 2px solid #75cdd9; }
    QTabBar::tab:hover { color: white; background: #243441; }
    QScrollArea, QScrollArea > QWidget, QWidget#atlasPage { background: #101925; border: 0; }
    QFrame#skyAtlasCatalogEstimate { border: 1px solid #324554; border-radius: 7px; background: #192632; }
    QSlider::groove:horizontal { height: 4px; background: #354556; border-radius: 2px; }
    QSlider::sub-page:horizontal { background: #79c6d5; border-radius: 2px; }
    QSlider::handle:horizontal { width: 12px; margin: -4px 0; border-radius: 6px; background: #dbf3fa; }
    QSlider::handle:horizontal:focus { background: #8bdded; }
    QPushButton { color: #edf4fb; background: #203141; border: 1px solid #43596c; border-radius: 5px; padding: 5px 12px; }
    QPushButton:default, QPushButton:focus { border-color: #86cfdf; }
    QPushButton:hover { background: #2b4151; }
"""


def panel_heading(text: str, *, title: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName("atlasPanelTitle" if title else "atlasSectionTitle")
    return label


def control_grid(layout: QVBoxLayout, rows: tuple) -> None:
    """Line up labels, editors and optional numeric readouts within a section."""
    grid = QGridLayout()
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(6)
    grid.setColumnStretch(1, 1)
    for row, (text, editor, *readout) in enumerate(rows):
        label = QLabel(text)
        label.setBuddy(editor)
        editor.setAccessibleName(text)
        grid.addWidget(label, row, 0)
        grid.addWidget(editor, row, 1, 1, 1 if readout else 2)
        if readout:
            grid.addWidget(readout[0], row, 2, Qt.AlignmentFlag.AlignRight)
    layout.addLayout(grid)


def settings_page() -> tuple[QWidget, QVBoxLayout]:
    page = QWidget()
    page.setObjectName("atlasPage")
    layout = QVBoxLayout(page)
    layout.setContentsMargins(8, 12, 8, 6)
    layout.setSpacing(9)
    return page, layout


class AtlasMarkerColorsPage(QWidget):
    colorsChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("atlasPage")
        layout = QVBoxLayout(self)
        layout.addWidget(panel_heading("Named deep-sky objects"))
        self._buttons = {}
        grid = QGridLayout()
        for group in SKY_ATLAS_MARKER_COLORS:
            button = QPushButton(group)
            button.setAccessibleName(f"{group} marker color")
            button.clicked.connect(lambda checked=False, key=group: self._choose_color(key))
            self._buttons[group] = button
            if group == SKY_ATLAS_NAMED_MARKER_GROUP:
                layout.addWidget(button)
            else:
                row, column = divmod(grid.count(), 2)
                grid.addWidget(button, row, column)
        layout.addWidget(panel_heading("Catalog numbers"))
        layout.addLayout(grid)
        self._restore = QPushButton("Restore default colors")
        self._restore.clicked.connect(lambda: self._apply({}))
        layout.addWidget(self._restore)
        layout.addStretch(1)
        self._overrides = None
        self.set_overrides({})

    def set_overrides(self, overrides: dict[str, str]) -> None:
        if overrides == self._overrides:
            return
        self._overrides = dict(overrides)
        for group, button in self._buttons.items():
            color = QColor(overrides.get(group, SKY_ATLAS_MARKER_COLORS[group]))
            swatch = QPixmap(16, 16)
            swatch.fill(color)
            button.setIcon(QIcon(swatch))
            button.setToolTip(f"{group} · {color.name().upper()}")
        self._restore.setEnabled(bool(overrides))

    def _choose_color(self, group: str) -> None:
        default = SKY_ATLAS_MARKER_COLORS[group]
        selected = QColorDialog.getColor(QColor(self._overrides.get(group, default)), self, f"{group} marker color")
        if selected.isValid():
            overrides = dict(self._overrides)
            if selected.name() == default:
                overrides.pop(group, None)
            else:
                overrides[group] = selected.name()
            self._apply(overrides)

    def _apply(self, overrides: dict[str, str]) -> None:
        if overrides != self._overrides:
            self.set_overrides(overrides)
            self.colorsChanged.emit(overrides)
