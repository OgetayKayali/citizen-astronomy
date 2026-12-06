"""Per-field UTC controls for the Sky Atlas clock."""

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QToolButton, QWidget


class AtlasTimeSteps(QWidget):
    stepped = Signal(str, int)

    def __init__(self) -> None:
        super().__init__()
        self._values = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(3)
        self.setStyleSheet("""
            QLabel#fieldName { color: #a8bdcc; font-size: 12px; }
            QLabel#fieldValue { color: #f2f7ff; font-size: 19px; font-weight: 600; }
            QToolButton { background: #203141; color: #c6e9ef; border: 1px solid #354b5b;
                          border-radius: 4px; min-height: 22px; }
            QToolButton:hover { background: #304a5b; }
            QToolButton:focus { border-color: #86cfdf; }
            QToolButton:pressed { background: #34586a; }
        """)
        for index, unit in enumerate(("year", "month", "day", "hour", "minute", "second")):
            column = index if index < 3 else index + 1
            grid.setColumnStretch(column, 1)
            grid.setColumnMinimumWidth(column, 48)
            caption = QLabel(unit.title())
            caption.setObjectName("fieldName")
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(caption, 0, column)
            value = QLabel("0000" if unit == "year" else "00")
            value.setObjectName("fieldValue")
            value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(value, 2, column)
            self._values[unit] = value
            for row, direction, verb, arrow in (
                (1, 1, "Increase", Qt.ArrowType.UpArrow),
                (3, -1, "Decrease", Qt.ArrowType.DownArrow),
            ):
                button = QToolButton()
                button.setArrowType(arrow)
                button.setAccessibleName(f"{verb} {unit}")
                button.setToolTip(button.accessibleName())
                button.setAutoRepeat(True)
                button.setAutoRepeatInterval(150)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                button.clicked.connect(lambda checked=False, u=unit, d=direction: self.stepped.emit(u, d))
                grid.addWidget(button, row, column)
        grid.setColumnMinimumWidth(3, 12)

    def set_time(self, utc: datetime) -> None:
        for unit, label in self._values.items():
            value = getattr(utc, unit)
            text = f"{value:04d}" if unit == "year" else f"{value:02d}"
            if label.text() != text:
                label.setText(text)
                label.setAccessibleName(f"{unit.title()} {text}")
