"""The Observation Deck's colors, all worked out from the active CAst theme, and its shared stylesheet.

Widgets that paint themselves ask deck_theme() while painting, so a new theme only needs a repaint.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


SKY = "#03070e"  # The night sky and empty pictures stay dark in every theme.

# Hue and lightness of each filter on a dark theme. Searched so that every pair stays apart in every theme for
# color-blind readers too. Lightness does much of that work, so change both together and rerun the test.
_FILTER_HUES = {"R": (32.0, 0.59), "G": (128.0, 0.77), "B": (264.0, 0.76), "Ha": (329.0, 0.59), "OIII": (193.0, 0.74), "SII": (80.0, 0.68)}
_FILTER_CHROMA = 0.122


# Color arithmetic in OKLab, where equal steps look equal


def _to_lab(color: QColor) -> tuple[float, float, float]:
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (color.redF(), color.greenF(), color.blueF()))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def _from_lab(light: float, a: float, b: float) -> QColor:
    for _ in range(24):  # Give up a little saturation rather than leave the screen's range.
        l = (light + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m = (light - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s = (light - 0.0894841775 * a - 1.2914855480 * b) ** 3
        rgb = (
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        )
        if all(-0.001 <= v <= 1.001 for v in rgb):
            break
        a, b = a * 0.93, b * 0.93
    return QColor.fromRgbF(*(min(1.0, max(0.0, 12.92 * v if v <= 0.0031308 else 1.055 * max(v, 0.0) ** (1 / 2.4) - 0.055)) for v in rgb))


def mix(first: QColor, second: QColor, share: float) -> QColor:
    """The first color with this share of the second."""
    return _from_lab(*(x + (y - x) * share for x, y in zip(_to_lab(first), _to_lab(second))))


def _luminance(color: QColor) -> float:
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (color.redF(), color.greenF(), color.blueF()))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first: QColor, second: QColor) -> float:
    low, high = sorted((_luminance(first), _luminance(second)))
    return (high + 0.05) / (low + 0.05)


def readable(color: QColor, *grounds: QColor, ratio: float = 4.5) -> QColor:
    """The same hue, moved lighter or darker only as far as it needs to stand out from every ground."""
    light, a, b = _to_lab(color)
    step = 0.01 if _luminance(grounds[0]) < 0.18 else -0.01
    while min(contrast(color, ground) for ground in grounds) < ratio and 0.0 < light + step < 1.0:
        light += step
        color = _from_lab(light, a, b)
    return color


# The theme


@dataclass(frozen=True)
class DeckTheme:
    ground: QColor
    panel: QColor
    raised: QColor
    hover: QColor
    line: QColor
    track: QColor
    text: QColor
    muted: QColor
    accent: QColor  # Fills and outlines, exactly the theme's own accent.
    accent_text: QColor  # The accent, adjusted where needed to be read as text.
    on_accent: QColor
    tint: QColor  # Behind a chosen row.
    alert: QColor  # Something that needs a look.
    sky_accent: QColor  # The accent and alert as drawn over the dark sky.
    sky_alert: QColor
    filters: dict[str, QColor]
    other_filter: QColor

    def filter_color(self, name: str) -> QColor:
        return self.filters.get(name, self.other_filter)


@lru_cache(maxsize=16)
def _build(window: str, base: str, button: str, ink: str, highlight: str, highlight_ink: str) -> DeckTheme:
    ground, panel, raised, text, accent = (QColor(name) for name in (window, base, button, ink, highlight))
    dark = _luminance(panel) < 0.18
    if contrast(raised, panel) < 1.12:
        raised = mix(panel, text, 0.1)
    on_accent = QColor(highlight_ink)
    if contrast(on_accent, accent) < 4.5:
        on_accent = max((QColor("#ffffff"), QColor("#101010")), key=lambda color: contrast(color, accent))
    light, a, b = _to_lab(accent)
    hue = math.degrees(math.atan2(b, a))
    # Amber, unless the accent is itself close to amber.
    alert_hue = 25.0 if math.hypot(a, b) > 0.04 and abs(math.remainder(hue - 80.0, 360.0)) < 25.0 else 85.0
    alert = _from_lab(0.8 if dark else 0.55, 0.13 * math.cos(math.radians(alert_hue)), 0.13 * math.sin(math.radians(alert_hue)))
    sky = QColor(SKY)

    # Luminance is a neutral with the tint of the theme's text, always lighter than the colors around it.
    light, a, b = _to_lab(text)
    soft = min(1.0, 0.025 / max(math.hypot(a, b), 1e-6))
    filters = {"L": _from_lab(0.87 if dark else 0.3, a * soft, b * soft)}
    for name, (angle, light) in _FILTER_HUES.items():
        angle = math.radians(angle)
        color = _from_lab(light if dark else light - 0.13, _FILTER_CHROMA * math.cos(angle), _FILTER_CHROMA * math.sin(angle))
        # A touch of the theme's own ink makes the set look like it belongs, without changing which filter is which.
        filters[name] = readable(mix(color, mix(accent, text, 0.5), 0.08) if dark else color, panel, ratio=3.0)
    return DeckTheme(
        ground=ground, panel=panel, raised=raised, hover=mix(raised, text, 0.09), line=mix(panel, text, 0.17), track=mix(panel, text, 0.09),
        text=text, muted=readable(mix(text, panel, 0.33), panel, ground), accent=accent, accent_text=readable(accent, panel, ground),
        on_accent=on_accent, tint=mix(panel, accent, 0.2), alert=readable(alert, panel, ground),
        sky_accent=readable(accent, sky, ratio=5.5), sky_alert=readable(_from_lab(0.82, 0.13 * math.cos(math.radians(alert_hue)), 0.13 * math.sin(math.radians(alert_hue))), sky),
        filters=filters, other_filter=mix(text, panel, 0.55),
    )  # fmt: skip


def deck_theme() -> DeckTheme:
    palette = QApplication.palette()
    role = QPalette.ColorRole
    return _build(*(palette.color(QPalette.ColorGroup.Active, entry).name() for entry in (role.Window, role.Base, role.Button, role.WindowText, role.Highlight, role.HighlightedText)))


def filter_color(name: str) -> QColor:
    return deck_theme().filter_color(name)


def format_hours(seconds: float) -> str:
    hours = seconds / 3600.0
    return f"{hours:,.0f} h" if hours >= 1000 else f"{hours:,.1f} h" if hours >= 0.95 else f"{seconds / 60.0:.0f} min"


def deck_stylesheet() -> str:
    c = deck_theme()
    ground, panel, raised, hover, line, track = (color.name() for color in (c.ground, c.panel, c.raised, c.hover, c.line, c.track))
    text, muted, accent, accent_text, on_accent, tint, alert = (color.name() for color in (c.text, c.muted, c.accent, c.accent_text, c.on_accent, c.tint, c.alert))
    edge = mix(c.panel, c.text, 0.28).name()
    faint = mix(c.text, c.panel, 0.5).name()
    return f"""
QWidget#observationDeckPanel, QWidget#deckPage, QWidget#deckSheet {{background: {ground};}}
QWidget#observationDeckChrome {{background: {ground}; border-bottom: 1px solid {line};}}
QWidget#deckRail {{background: {ground}; border-right: 1px solid {line};}}
QFrame#deckPanel {{background: {panel}; border: none; border-radius: 10px;}}
QFrame#deckCard {{background: {panel}; border: 1px solid {line}; border-radius: 10px;}}
QFrame#deckFinding {{background: {mix(c.panel, c.alert, 0.13).name()}; border: 1px solid {mix(c.panel, c.alert, 0.5).name()}; border-radius: 8px;}}
QLabel {{color: {text}; background: transparent; border: none;}}
QLabel#muted {{color: {muted};}}
QLabel#amber {{color: {alert}; font-weight: 600;}}
QLabel#deckBadge {{color: {panel}; background: {alert}; border-radius: 6px; padding: 1px 7px; font-weight: 600;}}
QLabel#heading {{font-weight: 600; font-size: 15px;}}
QLabel#deckHeading {{color: {accent_text}; font-weight: 700; font-size: 14px;}}
QLabel#deckTitle {{font-weight: 600; font-size: 26px;}}
QLabel#deckStat {{font-weight: 600; font-size: 19px;}}
QPushButton, QToolButton {{color: {text}; background: {raised}; border: 1px solid {line}; border-radius: 6px; padding: 6px 13px;}}
QPushButton:hover, QToolButton:hover {{background: {hover}; border-color: {edge};}}
QPushButton:checked {{color: {accent_text}; border-color: {accent};}}
QPushButton:focus, QToolButton:focus {{border-color: {text};}}
QPushButton:disabled, QToolButton:disabled {{color: {faint}; background: {panel}; border-color: {line};}}
QPushButton#primary {{color: {on_accent}; background: {accent}; border-color: {accent}; font-weight: 600;}}
QPushButton#primary:hover {{background: {mix(c.accent, c.text, 0.18).name()};}}
QPushButton#primary:focus {{border-color: {text};}}
QPushButton#primary:disabled {{color: {faint}; background: {panel}; border-color: {line};}}
QFrame#deckSwitch {{background: transparent; border: 1px solid {line}; border-radius: 8px;}}
QFrame#deckSwitch QPushButton {{background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 13px; color: {muted};}}
QFrame#deckSwitch QPushButton:hover {{color: {text};}}
QFrame#deckSwitch QPushButton:checked {{color: {on_accent}; background: {accent}; font-weight: 600;}}
QFrame#deckSwitch QPushButton:focus {{border-color: {text};}}
QPushButton#deckLink {{background: transparent; border: 1px solid transparent; padding: 2px 6px; color: {accent_text};}}
QPushButton#deckLink:hover {{background: {tint};}}
QPushButton#deckLink:focus {{border-color: {text};}}
QPushButton#deckTab {{background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0; padding: 15px 12px; color: {muted};}}
QPushButton#deckTab:hover {{color: {text};}}
QPushButton#deckTab:checked {{color: {text}; border-bottom-color: {accent};}}
QPushButton#deckTab:focus {{border-bottom-color: {text};}}
QToolButton#mapZoom {{font-size: 18px; padding: 0;}}
QToolButton::menu-indicator {{image: none;}}
QLineEdit, QComboBox {{color: {text}; background: {panel}; border: 1px solid {line}; border-radius: 6px; padding: 7px 10px; selection-background-color: {accent}; selection-color: {on_accent};}}
QLineEdit:focus, QComboBox:focus {{border-color: {accent};}}
QComboBox QAbstractItemView, QMenu {{background: {panel}; color: {text}; border: 1px solid {line}; selection-background-color: {accent}; selection-color: {on_accent};}}
QMenu::item:disabled {{color: {faint};}}
QListView, QListWidget {{background: transparent; border: none; outline: none; color: {text};}}
QListWidget#deckBriefing::item {{padding: 9px 10px; border: 1px solid transparent; border-radius: 6px;}}
QListWidget#deckBriefing::item:selected {{background: {tint}; border-color: {accent}; color: {text};}}
QListWidget#deckBriefing::item:hover:!selected {{background: {panel};}}
QTableWidget, QTreeWidget {{background: transparent; alternate-background-color: {track}; color: {text}; border: none; gridline-color: {line}; selection-background-color: {tint}; selection-color: {text};}}
QHeaderView {{background: transparent;}}
QHeaderView::section {{background: {panel}; color: {muted}; border: none; border-bottom: 1px solid {line}; padding: 5px 6px;}}
QTableCornerButton::section {{background: {panel}; border: none;}}
QScrollArea, QScrollArea > QWidget > QWidget {{background: transparent; border: none;}}
QScrollBar:vertical {{background: transparent; width: 10px; margin: 0;}}
QScrollBar:horizontal {{background: transparent; height: 10px; margin: 0;}}
QScrollBar::handle, QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{background: {edge}; border-radius: 4px; min-height: 24px; min-width: 24px;}}
QScrollBar::add-line, QScrollBar::sub-line {{width: 0; height: 0;}}
QScrollBar::add-page, QScrollBar::sub-page {{background: transparent;}}
QSplitter::handle {{background: {line};}}
QSplitter#deckSplit::handle {{background: transparent;}}
QSplitter#deckSplit::handle:hover {{background: {accent};}}
QCheckBox {{color: {text}; spacing: 8px;}}
QCheckBox::indicator, QTableWidget::indicator {{width: 14px; height: 14px; border: 1px solid {muted}; border-radius: 3px; background: {panel};}}
QCheckBox::indicator:checked, QTableWidget::indicator:checked {{background: {accent}; border-color: {accent};}}
QCheckBox::indicator:focus {{border-color: {text};}}
QProgressBar {{border: none; background: {line}; border-radius: 3px; max-height: 6px;}}
QProgressBar::chunk {{background: {accent}; border-radius: 3px;}}
QToolTip {{color: {text}; background: {panel}; border: 1px solid {line}; padding: 4px;}}
"""
