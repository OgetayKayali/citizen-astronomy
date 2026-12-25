from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.models import AppMode
from photometry_app.ui.flow_layout import WrappingToolbarLayout
from photometry_app.ui.light_curve_widget import _LightCurveAxisItem
from photometry_app.ui.main_window import MainWindow


def _widget_rect_in(container: QWidget, widget: QWidget) -> QRect:
    return QRect(widget.mapTo(container, widget.rect().topLeft()), widget.size())


def _assert_no_overlap_or_clipping(
    test: unittest.TestCase,
    container: QWidget,
    widgets: list[tuple[str, QWidget]],
    *,
    flexible_names: set[str] | None = None,
) -> None:
    flexible = flexible_names or set()
    bounds = QRect(0, 0, container.width(), container.height())
    rects: list[tuple[str, QRect]] = []
    for name, widget in widgets:
        if not widget.isVisible():
            continue
        rect = _widget_rect_in(container, widget)
        rects.append((name, rect))
        if name not in flexible:
            expected_w = min(widget.maximumWidth(), max(widget.minimumWidth(), widget.sizeHint().width()))
            test.assertGreaterEqual(
                rect.width(),
                expected_w - 2,
                f"{name} crushed to {rect.width()}px (expected={expected_w}px)",
            )
        test.assertGreaterEqual(rect.left(), bounds.left() - 1, f"{name} clipped on left: {rect}")
        test.assertGreaterEqual(rect.top(), bounds.top() - 1, f"{name} clipped on top: {rect}")
        test.assertLessEqual(rect.right(), bounds.right() + 1, f"{name} clipped on right: {rect} vs {bounds}")
        test.assertLessEqual(rect.bottom(), bounds.bottom() + 1, f"{name} clipped on bottom: {rect} vs {bounds}")

    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            name_a, rect_a = rects[i]
            name_b, rect_b = rects[j]
            inter = rect_a.intersected(rect_b)
            if not inter.isEmpty():
                test.assertTrue(
                    inter.width() <= 1 or inter.height() <= 1,
                    f"{name_a} {rect_a.getRect()} overlaps {name_b} {rect_b.getRect()}",
                )


class WrappingToolbarLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def _pump(self) -> None:
        for _ in range(4):
            self._app.processEvents()

    def test_single_row_expands_stretch_and_wraps_when_narrow(self) -> None:
        host = QWidget()
        layout = WrappingToolbarLayout(host, spacing=6, vertical_spacing=6)
        layout.setContentsMargins(8, 8, 8, 8)
        left_a = QPushButton("Alpha")
        left_a.setFixedSize(90, 32)
        left_b = QPushButton("Beta")
        left_b.setFixedSize(90, 32)
        right = QPushButton("Export")
        right.setFixedSize(100, 32)
        layout.addWidget(left_a)
        layout.addWidget(left_b)
        layout.addStretch(1)
        layout.addWidget(right)
        host.show()

        host.resize(400, 60)
        self._pump()
        self.assertEqual(left_a.y(), right.y())
        self.assertEqual(right.geometry().right(), host.width() - 8 - 1)

        host.resize(240, layout.heightForWidth(240))
        self._pump()
        self.assertEqual(left_a.y(), left_b.y())
        self.assertGreater(right.y(), left_a.geometry().bottom())
        self.assertEqual(right.x(), 8)
        _assert_no_overlap_or_clipping(self, host, [("a", left_a), ("b", left_b), ("right", right)])
        host.close()

    def test_keep_with_next_prevents_orphaned_label(self) -> None:
        host = QWidget()
        layout = WrappingToolbarLayout(host, spacing=6, vertical_spacing=6)
        layout.setContentsMargins(0, 0, 0, 0)
        first = QPushButton("Open")
        first.setFixedSize(110, 32)
        label = QLabel("Filter:")
        label.setFixedSize(50, 20)
        combo = QComboBox()
        combo.setFixedSize(90, 28)
        layout.addWidget(first)
        layout.addWidget(label)
        layout.setKeepWithNext(label, True)
        layout.addWidget(combo)
        host.show()

        # Wide enough for Open + Filter: (166px), but NOT Open + Filter: + combo (262px).
        host.resize(200, layout.heightForWidth(200))
        self._pump()
        self.assertGreater(label.y(), first.geometry().bottom())
        self.assertEqual(label.geometry().center().y(), combo.geometry().center().y())
        self.assertGreater(combo.x(), label.geometry().right())
        _assert_no_overlap_or_clipping(self, host, [("first", first), ("label", label), ("combo", combo)])

        # Narrower than label + combo combined (146px): splits cleanly instead of clipping.
        host.resize(120, layout.heightForWidth(120))
        self._pump()
        self.assertGreater(combo.y(), label.geometry().bottom())
        _assert_no_overlap_or_clipping(self, host, [("first", first), ("label", label), ("combo", combo)])
        host.close()

    def test_nested_cards_expand_when_wrapped_and_shrink_back_when_widened(self) -> None:
        host = QWidget()
        outer_vbox = QVBoxLayout(host)
        outer_vbox.setContentsMargins(0, 0, 0, 0)

        bar = QWidget()
        bar_layout = WrappingToolbarLayout(bar, spacing=10, vertical_spacing=8, expand_wrapped_rows=True)
        bar_layout.setContentsMargins(0, 0, 0, 0)

        card_a = QWidget()
        card_a_layout = WrappingToolbarLayout(card_a, spacing=6, vertical_spacing=6)
        card_a_layout.setContentsMargins(10, 8, 10, 8)
        a_buttons = []
        for idx in range(3):
            btn = QPushButton(f"A{idx}")
            btn.setFixedSize(80, 32)
            card_a_layout.addWidget(btn)
            a_buttons.append(btn)
        sp_a = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sp_a.setHeightForWidth(True)
        card_a.setSizePolicy(sp_a)

        card_b = QWidget()
        card_b_inner = QWidget()
        card_b_row = WrappingToolbarLayout(card_b_inner, spacing=6, vertical_spacing=6)
        card_b_row.setContentsMargins(0, 0, 0, 0)
        b_buttons = []
        for idx in range(3):
            btn = QPushButton(f"B{idx}")
            btn.setFixedSize(80, 32)
            card_b_row.addWidget(btn)
            b_buttons.append(btn)
        sp_b_inner = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sp_b_inner.setHeightForWidth(True)
        card_b_inner.setSizePolicy(sp_b_inner)
        card_b_outer = QHBoxLayout(card_b)
        card_b_outer.setContentsMargins(10, 8, 10, 8)
        card_b_outer.addWidget(card_b_inner)
        sp_b = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sp_b.setHeightForWidth(True)
        card_b.setSizePolicy(sp_b)

        bar_layout.addWidget(card_a)
        bar_layout.addStretch(1)
        bar_layout.addWidget(card_b)
        sp_bar = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sp_bar.setHeightForWidth(True)
        bar.setSizePolicy(sp_bar)

        filler = QWidget()
        outer_vbox.addWidget(bar)
        outer_vbox.addWidget(filler, stretch=1)
        host.show()

        # Wide: both cards sit side by side on one row.
        host.resize(650, 300)
        self._pump()
        self.assertEqual(card_a.y(), card_b.y())
        single_row_bar_height = bar.height()

        # Medium: cards stack onto two rows, each spanning full width.
        host.resize(350, 300)
        self._pump()
        self.assertGreater(card_b.y(), card_a.geometry().bottom())
        self.assertEqual(card_a.width(), 350)
        self.assertEqual(card_b.width(), 350)
        self.assertGreater(bar.height(), single_row_bar_height)

        # Narrow: cards wrap internally too with zero overlap.
        host.resize(210, 400)
        self._pump()
        _assert_no_overlap_or_clipping(self, card_a, [(f"a{i}", b) for i, b in enumerate(a_buttons)])
        _assert_no_overlap_or_clipping(self, card_b, [(f"b{i}", b) for i, b in enumerate(b_buttons)])
        self.assertGreater(card_b.y(), card_a.geometry().bottom())

        # Widening back restores single-row height.
        host.resize(650, 300)
        self._pump()
        self.assertEqual(card_a.y(), card_b.y())
        self.assertEqual(bar.height(), single_row_bar_height)
        host.close()


class DifferentialPhotometryResponsiveLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._handle_mode_launcher_selection(AppMode.DIFFERENTIAL_PHOTOMETRY)
        self.window.show()
        self._pump()

    def tearDown(self) -> None:
        self.window.close()
        self._pump()

    def _pump(self) -> None:
        for _ in range(6):
            self._app.processEvents()

    def test_differential_photometry_stays_unclipped_and_non_overlapping_when_shrunk(self) -> None:
        win = self.window
        self.assertLessEqual(win.minimumSizeHint().width(), 800)

        workspace_widgets = [
            ("process_btn", win._process_button),
            ("open_menu_btn", win._open_workspace_menu_button),
            ("filter_lbl", win._workspace_filter_label),
            ("filter_combo", win._measurement_filter_combo),
            ("plot_view_combo", win._plot_view_combo),
            ("show_refs", win._show_references_checkbox),
            ("show_check", win._show_checks_checkbox),
        ]
        analysis_widgets = [
            ("ephemeris", win._ephemeris_button),
            ("scan_comps", win._scan_comps_button),
            ("increase_snr", win._increase_snr_button),
            ("discover", win._discover_button),
            ("train_model", win._differential_train_model_button),
        ]
        light_curve_widgets = [
            ("fit_period", win._fit_guess_period_button),
            ("fold", win._fold_plot_button),
            ("oc", win._oc_button),
            ("filter", win._light_curve_filter_button),
            ("select", win._light_curve_select_button),
            ("export", win._export_light_curve_button),
            ("plot_widget", win._light_curve_widget),
        ]
        image_widgets = [
            ("display", win._display_section_label),
            ("frame_sel", win._image_frame_selector),
            ("blink", win._image_blink_button),
            ("center", win._image_center_object_button),
            ("aperture_ed", win._edit_apertures_checkbox),
            ("apply", win._apply_apertures_button),
            ("hide_info", win._image_info_panel_toggle_button),
            ("image_view", win._image_view),
        ]

        scenarios = [
            (1680, 980, False),
            (1280, 900, False),
            (1180, 960, True),
            (960, 720, True),
            (840, 680, False),
        ]
        for width, height, active_workspace in scenarios:
            if active_workspace:
                win._process_button.setText("Generate")
                win._open_workspace_menu_button.show()
                win._edit_apertures_checkbox.setText("Aperture Editor On")
            else:
                win._process_button.setText("Open")
                win._open_workspace_menu_button.hide()
                win._edit_apertures_checkbox.setText("Aperture Editor")
            win.resize(width, height)
            self._pump()

            _assert_no_overlap_or_clipping(
                self,
                win._differential_section_buttons_group,
                [
                    ("workspace_card", win._workspace_actions_group),
                    ("analysis_card", win._analysis_actions_group),
                ],
                flexible_names={"workspace_card", "analysis_card"},
            )
            _assert_no_overlap_or_clipping(self, win._workspace_actions_group, workspace_widgets)
            _assert_no_overlap_or_clipping(self, win._analysis_actions_group, analysis_widgets)
            _assert_no_overlap_or_clipping(
                self,
                win._differential_light_curve_group,
                light_curve_widgets,
                flexible_names={"plot_widget"},
            )
            _assert_no_overlap_or_clipping(
                self,
                win._differential_image_group,
                image_widgets,
                flexible_names={"image_view"},
            )

        # Corner filter gear button fits within the tab bar height without clipping.
        self.assertLessEqual(
            win._results_filter_button.height(),
            win._results_tabs.tabBar().sizeHint().height(),
        )

    def test_datetime_axis_reserves_height_for_two_line_tick_labels(self) -> None:
        axis = _LightCurveAxisItem(orientation="bottom")
        line_height = QFontMetrics(self._app.font()).lineSpacing()
        self.assertGreaterEqual(axis.textHeight, line_height * 2)
        axis.set_mode("jd")
        self.assertLess(axis.textHeight, line_height * 2)
        axis.set_mode("datetime")
        self.assertGreaterEqual(axis.textHeight, line_height * 2)


if __name__ == "__main__":
    unittest.main()
