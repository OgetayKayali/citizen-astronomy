"""The Observation Deck takes its colors from the active CAst theme."""

from __future__ import annotations

from itertools import combinations
import math
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from photometry_app.core.deck_objects import FILTER_ORDER
from photometry_app.core.settings import default_custom_theme_colors
from photometry_app.ui import deck_style
from photometry_app.ui.astro_tools_panel import AstroToolsPanel
from photometry_app.ui.deck_style import SKY, contrast, deck_stylesheet, deck_theme


# How red- and green-blind readers see linear RGB (Machado, Oliveira and Fernandes, 2009).
_VISION = {
    "full": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
}


def themes() -> dict[str, tuple[str, ...]]:
    from photometry_app.ui.main_window import _BUILTIN_THEME_STYLES

    found = {name: tuple(colors[key] for key in ("window", "base", "button", "window_text", "highlight", "highlight_text")) for name, colors in _BUILTIN_THEME_STYLES.items()}
    custom = default_custom_theme_colors()
    found["custom"] = (custom["window_bg"], custom["panel_bg"], custom["panel_bg"], custom["text"], custom["accent"], "#ffffff")
    found["normal"] = ("#f0f0f0", "#ffffff", "#f0f0f0", "#000000", "#0078d7", "#ffffff")
    return found


def seen_as(color: QColor, matrix) -> tuple[float, float, float]:
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (color.redF(), color.greenF(), color.blueF())]
    mixed = [min(1.0, max(0.0, sum(m * v for m, v in zip(row, linear)))) for row in matrix]
    return deck_style._to_lab(QColor.fromRgbF(*(12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055 for v in mixed)))


class DeckThemeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def use(self, colors: tuple[str, ...]) -> None:
        self.addCleanup(QApplication.setPalette, QPalette(QApplication.palette()))
        palette = QPalette()
        role = QPalette.ColorRole
        for entry, color in zip((role.Window, role.Base, role.Button, role.WindowText, role.Highlight, role.HighlightedText), colors):
            palette.setColor(entry, QColor(color))
        QApplication.setPalette(palette)

    def test_text_can_be_read_in_every_theme(self) -> None:
        for name, colors in themes().items():
            theme = deck_style._build(*colors)
            with self.subTest(theme=name):
                for text in (theme.text, theme.muted, theme.accent_text, theme.alert):
                    for ground in (theme.panel, theme.ground):
                        self.assertGreaterEqual(contrast(text, ground), 4.45)
                self.assertGreaterEqual(contrast(theme.on_accent, theme.accent), 4.3)
                self.assertGreaterEqual(contrast(theme.sky_accent, QColor(SKY)), 4.5)
                self.assertEqual(theme.accent.name(), colors[4])

    def test_filters_stay_apart_in_every_theme_and_for_color_blind_readers(self) -> None:
        for name, colors in themes().items():
            theme = deck_style._build(*colors)
            for vision, matrix in _VISION.items():
                seen = {entry: seen_as(theme.filter_color(entry), matrix) for entry in FILTER_ORDER}
                for first, second in combinations(FILTER_ORDER, 2):
                    with self.subTest(theme=name, vision=vision, pair=(first, second)):
                        self.assertGreater(100 * math.dist(seen[first], seen[second]), 6.0)
            for entry in FILTER_ORDER:
                self.assertGreaterEqual(contrast(theme.filter_color(entry), theme.panel), 2.95)

    def test_the_deck_follows_a_theme_change(self) -> None:
        known = themes()
        self.use(known["nord"])
        panel = AstroToolsPanel()
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.observation_map_tool.science.shutdown)
        self.addCleanup(panel.observation_map_tool.overview.shutdown)
        panel.show()
        self.assertIn("#88c0d0", panel.styleSheet())
        self.use(known["blood-moon"])
        panel.apply_theme()
        self.assertIn("#c45c26", panel.styleSheet())
        self.assertNotIn("#88c0d0", panel.styleSheet())
        self.assertEqual(panel.styleSheet(), deck_stylesheet())
        self.assertEqual(deck_theme().panel.name(), "#1a0c10")
        self.assertFalse(panel.grab().isNull())


if __name__ == "__main__":
    unittest.main()
