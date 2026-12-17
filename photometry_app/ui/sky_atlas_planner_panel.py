"""Sky Atlas "Tonight's Best Targets" planner popup panel and custom target delegate."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, tzinfo
import math

from PySide6.QtCore import QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.sky_atlas_object_filters import (
    ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS,
    SKY_ATLAS_OBJECT_GROUP_BY_KEY,
    SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY,
    sky_atlas_object_filter_summary,
)
from photometry_app.core.sky_atlas_planner import (
    DEFAULT_PLANNER_DSO_SUBTYPES,
    PlannedTarget,
    PlannerNightWindow,
    SkyAtlasPlannerCriteria,
)
from photometry_app.core.variable_ephemeris import _resolve_timezone
from photometry_app.ui.sky_atlas_controls import (
    ATLAS_SETTINGS_STYLE,
    AtlasPanelComboBox,
    panel_heading,
)
from photometry_app.ui.sky_atlas_fov import SkyAtlasFovMetrics
from photometry_app.ui.sky_atlas_object_filter_panel import sky_atlas_object_type_pixmap


_MIN_ALT_OPTIONS: tuple[tuple[str, float], ...] = (
    ("20°", 20.0),
    ("30°", 30.0),
    ("40°", 40.0),
    ("50°", 50.0),
    ("60°", 60.0),
)

_MOON_SEP_OPTIONS: tuple[tuple[str, float], ...] = (
    ("Any", 0.0),
    ("> 30°", 30.0),
    ("> 60°", 60.0),
    ("> 90°", 90.0),
)

_SORT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Best score", "best"),
    ("Highest alt", "peak_alt"),
    ("Earliest transit", "transit"),
    ("Longest window", "longest_window"),
    ("Brightest", "brightest"),
    ("FOV fit", "fov_fit"),
)

_VALID_CATEGORY_MODES: frozenset[str] = frozenset({"all", "galaxies", "nebulae", "clusters", "custom"})
_GALAXY_SUBTYPES: frozenset[str] = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["galaxies"].subtype_keys)
_NEBULA_SUBTYPES: frozenset[str] = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["nebulae"].subtype_keys)
_CLUSTER_SUBTYPES: frozenset[str] = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["clusters"].subtype_keys)
_STAR_SUBTYPES: frozenset[str] = frozenset(SKY_ATLAS_OBJECT_GROUP_BY_KEY["stars"].subtype_keys)

_TARGET_ROW_HEIGHT_PX = 62
_SPARKLINE_WIDTH_PX = 64.0
_SPARKLINE_HEIGHT_PX = 26.0
_SCORE_BADGE_WIDTH_PX = 36.0
_SCORE_BADGE_HEIGHT_PX = 24.0


_PLANNER_PANEL_STYLE = """
QWidget#skyViewPopupCard {
    background-color: rgba(16, 25, 37, 246);
    border: 1px solid #42576a;
    border-radius: 11px;
    font-family: "Segoe UI", "Inter", sans-serif;
}
#skyViewPopupCard QLabel,
#skyViewPopupCard QPushButton,
#skyViewPopupCard QToolButton,
#skyViewPopupCard QComboBox,
#skyViewPopupCard QListWidget {
    font-family: "Segoe UI", "Inter", sans-serif;
}
#skyViewPopupCard QLabel#atlasPanelTitle {
    font-size: 18px;
    font-weight: 600;
    color: #f2f7ff;
    background: transparent;
}
QLabel#skyPlannerNightPill {
    background: #173747;
    border: 1px solid #4fa6b3;
    border-radius: 9px;
    color: #c8f3f9;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 9px;
}
QLabel#skyPlannerNightPill[mode="twilight"] {
    background: #2f281b;
    border: 1px solid #997d48;
    color: #f6dc9f;
}
QLabel#skyPlannerNightPill[mode="daylight"],
QLabel#skyPlannerNightPill[mode="none"] {
    background: #1b2837;
    border: 1px solid #3c5166;
    color: #9bb4ca;
}
QLabel#skyPlannerSubtitle {
    color: #9bb3c8;
    font-size: 11.5px;
    background: transparent;
}
QToolButton#skyPlannerChip {
    background: rgba(23, 36, 54, 215);
    border: 1px solid rgba(76, 102, 130, 145);
    border-radius: 11px;
    color: #b7cde1;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    min-height: 18px;
}
QToolButton#skyPlannerChip:hover {
    background: #21374d;
    border-color: #6ea3b8;
    color: #eef7ff;
}
QToolButton#skyPlannerChip:checked {
    background: #1b4252;
    border: 1px solid #5ebdb7;
    color: #dbfbf7;
}
QToolButton#skyPlannerChip[accent="photo"]:checked {
    background: #16444b;
    border: 1px solid #5ebdb7;
    color: #cffcf6;
}
QToolButton#skyPlannerChip[accent="fov"]:checked {
    background: #183d55;
    border: 1px solid #72c8e6;
    color: #dcf6ff;
}
QToolButton#skyPlannerChip[accent="custom"]:checked {
    background: #2b3254;
    border: 1px solid #9d99eb;
    color: #ebe9ff;
}
QFrame#skyPlannerChipDivider {
    background: rgba(88, 114, 140, 120);
    border: none;
}
QLabel#skyPlannerControlLabel {
    color: #8ea9c2;
    font-size: 11px;
    font-weight: 600;
    background: transparent;
}
#skyViewPopupCard QComboBox#skyPlannerCombo {
    background: #182738;
    border: 1px solid #3b536a;
    border-radius: 5px;
    color: #eaf3fc;
    font-size: 11.5px;
    padding: 3px 22px 3px 8px;
    min-height: 20px;
}
#skyViewPopupCard QComboBox#skyPlannerCombo:hover {
    background: #1e3145;
    border-color: #5e8ea6;
}
#skyViewPopupCard QComboBox#skyPlannerCombo:focus {
    border-color: #77cdd9;
}
#skyViewPopupCard QComboBox#skyPlannerCombo::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border-left: none;
    background: transparent;
}
#skyViewPopupCard QComboBox#skyPlannerCombo::down-arrow {
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #9ac0d6;
    margin-right: 4px;
}
#skyViewPopupCard QComboBox#skyPlannerCombo QAbstractItemView {
    background: #132030;
    border: 1px solid #48647d;
    color: #eaf3fc;
    outline: none;
    selection-background-color: #1f4b5e;
    selection-color: #f4fbff;
    padding: 2px;
}
QListWidget#skyPlannerTargetList {
    background: transparent;
    border: none;
    outline: none;
    padding: 0;
}
QListWidget#skyPlannerTargetList::item {
    border: none;
    background: transparent;
}
QListWidget#skyPlannerTargetList QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px 0;
}
QListWidget#skyPlannerTargetList QScrollBar::handle:vertical {
    background: rgba(126, 152, 180, 125);
    border-radius: 3px;
    min-height: 24px;
}
QListWidget#skyPlannerTargetList QScrollBar::handle:vertical:hover {
    background: rgba(154, 184, 214, 185);
}
QListWidget#skyPlannerTargetList QScrollBar::add-line:vertical,
QListWidget#skyPlannerTargetList QScrollBar::sub-line:vertical,
QListWidget#skyPlannerTargetList QScrollBar::add-page:vertical,
QListWidget#skyPlannerTargetList QScrollBar::sub-page:vertical {
    background: none;
    height: 0;
}
QFrame#skyPlannerEmptyFrame {
    background: rgba(20, 32, 48, 190);
    border: 1px dashed rgba(79, 108, 136, 140);
    border-radius: 8px;
}
QLabel#skyPlannerEmptyLabel {
    color: #9cb4ca;
    font-size: 12px;
    background: transparent;
}
QLabel#skyPlannerStatusLabel {
    color: #88a3bd;
    font-size: 11px;
    background: transparent;
}
QPushButton#skyPlannerGoBtn {
    background: #1f3346;
    border: 1px solid #456077;
    border-radius: 6px;
    color: #ebf4fc;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 12px;
}
QPushButton#skyPlannerGoBtn:hover:enabled {
    background: #284258;
    border-color: #6aa9be;
}
QPushButton#skyPlannerGoBtn:disabled {
    background: #162230;
    border-color: #2c3d4e;
    color: #5c7185;
}
QPushButton#skyPlannerFrameBtn {
    background: #1b4b59;
    border: 1px solid #5ebdb7;
    border-radius: 6px;
    color: #e7fcf9;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 12px;
}
QPushButton#skyPlannerFrameBtn:hover:enabled {
    background: #225e6f;
    border-color: #88dcd4;
    color: #ffffff;
}
QPushButton#skyPlannerFrameBtn:disabled {
    background: #152632;
    border-color: #2b424f;
    color: #5a7480;
}
"""


def _to_local_datetime(dt: datetime, zone: tzinfo) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(zone)


def _format_hhmm(dt: datetime | None, zone: tzinfo) -> str:
    if dt is None:
        return ""
    return _to_local_datetime(dt, zone).strftime("%H:%M")


def _compact_token(value: str) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _secondary_designation(sky_object: SkyAtlasObject) -> str:
    """Return a concise distinct catalog designation (e.g. 'NGC 4038') for secondary display."""
    primary = str(sky_object.display_name or sky_object.name or "").strip()
    primary_compact = _compact_token(primary)
    primary_words = {word.casefold() for word in primary.split() if word}

    candidates: list[str] = []
    if sky_object.designation_label:
        candidates.append(str(sky_object.designation_label).strip())
    for alias in sky_object.aliases:
        cleaned = str(alias or "").strip()
        if cleaned:
            candidates.append(cleaned)

    preferred: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    catalog_prefixes = ("M", "NGC", "IC", "SH2", "VDB", "LDN", "LBN", "RCW", "B", "C", "MEL", "CR", "TR")

    for cand in candidates:
        comp = _compact_token(cand)
        if not comp or comp == primary_compact or comp in seen:
            continue
        if cand.casefold() in primary_words or comp in primary_compact:
            continue
        seen.add(comp)
        if len(cand) <= 14:
            upper = cand.upper()
            if any(upper.startswith(prefix) and (len(upper) == len(prefix) or not upper[len(prefix)].isalpha()) for prefix in catalog_prefixes):
                preferred.append(cand)
            else:
                fallback.append(cand)

    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    return ""


def _fov_pill_colors(label: str) -> tuple[QColor, QColor, QColor]:
    """Return (fill, border, text) colors for a FOV fit badge label."""
    key = str(label or "").strip().casefold()
    if "ideal" in key:
        return QColor("#153e31"), QColor("#4ec894"), QColor("#bcf9de")
    if "good" in key:
        return QColor("#363119"), QColor("#caa956"), QColor("#f7e7aa")
    if "tight" in key or "mosaic" in key:
        return QColor("#3f291c"), QColor("#d58f58"), QColor("#fad4b4")
    return QColor("#1c2f44"), QColor("#5c8ab0"), QColor("#c5e0f7")


def _score_badge_colors(score: float) -> tuple[QColor, QColor, QColor]:
    """Return (fill, border, text) colors for a 0-100 planner score badge."""
    val = float(score)
    if val >= 75.0:
        return QColor("#153e36"), QColor("#4fd4a4"), QColor("#bffbe5")
    if val >= 50.0:
        return QColor("#16394a"), QColor("#5cc1d4"), QColor("#cbf5fd")
    return QColor("#3b2e1b"), QColor("#d3a054"), QColor("#fae0b2")


def _build_target_tooltip(target: PlannedTarget, zone: tzinfo) -> str:
    obj = target.sky_object
    lines: list[str] = [obj.display_name]
    sec = _secondary_designation(obj)
    if sec:
        lines[0] = f"{obj.display_name} ({sec})"

    meta: list[str] = [target.subtype_label or obj.object_type]
    if obj.magnitude is not None and math.isfinite(obj.magnitude):
        meta.append(f"mag {float(obj.magnitude):.1f}")
    if target.angular_size_arcmin is not None and math.isfinite(target.angular_size_arcmin):
        size_am = float(target.angular_size_arcmin)
        if size_am >= 60.0:
            meta.append(f"size {size_am / 60.0:.2f}°")
        else:
            meta.append(f"size {size_am:.1f}′")
    if obj.constellation:
        meta.append(obj.constellation)
    lines.append(" · ".join(meta))

    transit_str = _format_hhmm(target.transit_time_utc, zone)
    alt_line = f"Peak {target.peak_altitude_deg:.1f}°"
    if transit_str:
        alt_line += f" at {transit_str}"
    alt_line += f" · Now {target.current_altitude_deg:.0f}°"
    lines.append(alt_line)

    win_start = _format_hhmm(target.window_start_utc, zone)
    win_end = _format_hhmm(target.window_end_utc, zone)
    if win_start and win_end:
        lines.append(f"Observable {win_start}–{win_end} ({target.observable_hours:.1f}h)")
    else:
        lines.append(f"Observable {target.observable_hours:.1f}h")

    moon_line = f"Moon separation {target.moon_separation_deg:.0f}°"
    if target.moon_interference:
        moon_line += f" ({target.moon_interference})"
    lines.append(moon_line)

    if target.fov_fit_label:
        fov_line = f"FOV: {target.fov_fit_label}"
        if target.fov_fill_ratio is not None and math.isfinite(target.fov_fill_ratio):
            fov_line += f" ({target.fov_fill_ratio * 100.0:.0f}% frame)"
        lines.append(fov_line)

    score_line = f"Score {int(round(target.score))}/100"
    if target.has_photo:
        score_line += " · Real-sky photo available"
    lines.append(score_line)
    return "\n".join(lines)


class _PlannerTargetListWidget(QListWidget):
    """Target list emitting activation cleanly on Enter/Return without interfering with single clicks."""

    returnPressed = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.returnPressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _PlannerTargetDelegate(QStyledItemDelegate):
    """Custom dark-glass card renderer with subtype SVG icon, pills, altitude sparkline, and score badge."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._zone: tzinfo = UTC
        self._min_altitude_deg: float = 30.0

    def set_context(self, *, zone: tzinfo, min_altitude_deg: float) -> None:
        self._zone = zone
        self._min_altitude_deg = max(0.0, min(90.0, float(min_altitude_deg)))

    def set_min_altitude_deg(self, min_altitude_deg: float) -> None:
        self._min_altitude_deg = max(0.0, min(90.0, float(min_altitude_deg)))

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(1, _TARGET_ROW_HEIGHT_PX)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        target = index.data(Qt.ItemDataRole.UserRole)
        if not isinstance(target, PlannedTarget):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        card = QRectF(option.rect).adjusted(2.0, 2.0, -2.0, -2.0)
        if selected:
            card_fill = QColor("#1b3b49")
            card_border = QColor("#5ebdb7")
            border_width = 1.25
        elif hovered:
            card_fill = QColor(28, 46, 65, 228)
            card_border = QColor(85, 122, 152, 175)
            border_width = 1.0
        else:
            card_fill = QColor(20, 32, 48, 190)
            card_border = QColor(58, 80, 104, 120)
            border_width = 1.0

        painter.setBrush(QBrush(card_fill))
        painter.setPen(QPen(card_border, border_width))
        painter.drawRoundedRect(card, 7.0, 7.0)

        # 1. Left subtype astronomical SVG icon (18x18)
        sub = SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY.get(target.subtype_key)
        if sub is not None:
            icon_key, icon_color = sub.icon_key, sub.color
        else:
            group = SKY_ATLAS_OBJECT_GROUP_BY_KEY.get(target.group_key)
            icon_key = group.icon_key if group is not None else "other"
            icon_color = group.color if group is not None else "#b5cadc"
        pixmap = sky_atlas_object_type_pixmap(icon_key, icon_color, size=18)
        icon_x = card.left() + 10.0
        icon_y = card.center().y() - 9.0
        painter.drawPixmap(QPointF(icon_x, icon_y), pixmap)

        # 2. Right-side Score badge & mini overnight altitude sparkline
        score_rect = QRectF(
            card.right() - 9.0 - _SCORE_BADGE_WIDTH_PX,
            card.center().y() - _SCORE_BADGE_HEIGHT_PX * 0.5,
            _SCORE_BADGE_WIDTH_PX,
            _SCORE_BADGE_HEIGHT_PX,
        )
        spark_rect = QRectF(
            score_rect.left() - 7.0 - _SPARKLINE_WIDTH_PX,
            card.center().y() - _SPARKLINE_HEIGHT_PX * 0.5,
            _SPARKLINE_WIDTH_PX,
            _SPARKLINE_HEIGHT_PX,
        )

        self._draw_sparkline(painter, spark_rect, target.dark_altitude_curve, selected=selected)
        self._draw_score_badge(painter, score_rect, target.score, option.font)

        # 3. Middle text column
        text_left = card.left() + 36.0
        text_right = spark_rect.left() - 9.0
        text_width = max(40.0, text_right - text_left)

        top_y = card.top() + 8.0
        top_h = 20.0
        bottom_y = card.top() + 31.0
        bottom_h = 19.0

        # Prepare inline pills for top line
        pill_font = QFont(option.font)
        pill_font.setPointSizeF(7.6)
        pill_font.setWeight(QFont.Weight.DemiBold)
        pill_fm = QFontMetricsF(pill_font)

        pills: list[tuple[str, QColor, QColor, QColor, float]] = []
        if target.has_photo:
            w = pill_fm.horizontalAdvance("Photo") + 10.0
            pills.append(("Photo", QColor("#153d46"), QColor("#5ebdb7"), QColor("#c5faf4"), w))
        if target.fov_fit_label:
            fill_c, border_c, text_c = _fov_pill_colors(target.fov_fit_label)
            w = pill_fm.horizontalAdvance(target.fov_fit_label) + 10.0
            pills.append((target.fov_fit_label, fill_c, border_c, text_c, w))

        pills_total_w = 0.0
        if pills:
            pills_total_w = sum(p[4] for p in pills) + 4.0 * (len(pills) - 1) + 6.0

        # Top line: display name + optional secondary designation + pills
        title_font = QFont(option.font)
        title_font.setPointSizeF(9.4)
        title_font.setWeight(QFont.Weight.DemiBold)
        title_fm = QFontMetricsF(title_font)

        sec_font = QFont(option.font)
        sec_font.setPointSizeF(8.3)
        sec_font.setWeight(QFont.Weight.Normal)
        sec_fm = QFontMetricsF(sec_font)

        avail_title_w = max(36.0, text_width - pills_total_w)
        display_name = str(target.sky_object.display_name or target.sky_object.name or "").strip()
        secondary = _secondary_designation(target.sky_object)

        name_raw_w = title_fm.horizontalAdvance(display_name)
        sec_draw_text = ""
        sec_draw_w = 0.0
        if secondary and name_raw_w + 18.0 < avail_title_w:
            sec_max_w = avail_title_w - name_raw_w - 6.0
            if sec_max_w >= 26.0:
                sec_draw_text = sec_fm.elidedText(secondary, Qt.TextElideMode.ElideRight, sec_max_w)
                sec_draw_w = sec_fm.horizontalAdvance(sec_draw_text)
            name_draw_text = display_name
            name_draw_w = name_raw_w
        else:
            name_draw_text = title_fm.elidedText(display_name, Qt.TextElideMode.ElideRight, avail_title_w)
            name_draw_w = min(avail_title_w, title_fm.horizontalAdvance(name_draw_text))

        cursor_x = text_left
        painter.setFont(title_font)
        painter.setPen(QColor("#f0f7ff"))
        painter.drawText(
            QRectF(cursor_x, top_y, name_draw_w + 2.0, top_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            name_draw_text,
        )
        cursor_x += name_draw_w

        if sec_draw_text:
            cursor_x += 6.0
            painter.setFont(sec_font)
            painter.setPen(QColor("#8ea8c2"))
            painter.drawText(
                QRectF(cursor_x, top_y + 0.5, sec_draw_w + 2.0, top_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                sec_draw_text,
            )
            cursor_x += sec_draw_w

        # Draw pills inline after name/designation (clamped inside text_right)
        if pills:
            pill_h = 15.5
            pill_y = top_y + (top_h - pill_h) * 0.5
            pill_x = min(cursor_x + 6.0, text_right - (pills_total_w - 6.0))
            pill_x = max(cursor_x + 4.0, pill_x)
            painter.setFont(pill_font)
            for label_text, fill_c, border_c, text_c, pill_w in pills:
                if pill_x + pill_w > text_right + 0.5:
                    break
                pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
                painter.setBrush(QBrush(fill_c))
                painter.setPen(QPen(border_c, 0.9))
                painter.drawRoundedRect(pill_rect, 7.5, 7.5)
                painter.setPen(text_c)
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label_text)
                pill_x += pill_w + 4.0

        # Bottom line: subtype · mag · Peak alt at HH:MM · hours · Moon sep
        sub_font = QFont(option.font)
        sub_font.setPointSizeF(8.1)
        sub_font.setWeight(QFont.Weight.Normal)
        sub_fm = QFontMetricsF(sub_font)
        painter.setFont(sub_font)
        painter.setPen(QColor("#a5bcd2") if selected else QColor("#95adc4"))

        bottom_text = self._format_bottom_line(target)
        elided_bottom = sub_fm.elidedText(bottom_text, Qt.TextElideMode.ElideRight, text_width)
        painter.drawText(
            QRectF(text_left, bottom_y, text_width, bottom_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided_bottom,
        )

        painter.restore()

    def _format_bottom_line(self, target: PlannedTarget) -> str:
        parts: list[str] = []
        subtype_text = str(target.subtype_label or target.sky_object.object_type or "").strip()
        if subtype_text:
            parts.append(subtype_text)
        mag = target.sky_object.magnitude
        if mag is not None and math.isfinite(mag):
            parts.append(f"mag {float(mag):.1f}")
        transit_str = _format_hhmm(target.transit_time_utc, self._zone)
        if transit_str:
            parts.append(f"Peak {target.peak_altitude_deg:.0f}° at {transit_str}")
        else:
            parts.append(f"Peak {target.peak_altitude_deg:.0f}°")
        parts.append(f"{max(0.0, float(target.observable_hours)):.1f}h")
        parts.append(f"Moon {max(0.0, float(target.moon_separation_deg)):.0f}°")
        return " · ".join(parts)

    def _draw_sparkline(
        self,
        painter: QPainter,
        rect: QRectF,
        curve: tuple[float, ...],
        *,
        selected: bool,
    ) -> None:
        painter.save()
        painter.setBrush(QBrush(QColor("#0c1625")))
        painter.setPen(QPen(QColor("#436a7f") if selected else QColor("#2c4157"), 1.0))
        painter.drawRoundedRect(rect, 5.0, 5.0)

        plot = rect.adjusted(3.5, 3.0, -3.5, -3.0)
        if plot.width() <= 2.0 or plot.height() <= 2.0:
            painter.restore()
            return

        def y_for_alt(alt_deg: float) -> float:
            clamped = max(0.0, min(90.0, float(alt_deg)))
            return plot.bottom() - (clamped / 90.0) * plot.height()

        # Subtle dashed threshold line at min_altitude_deg
        min_alt = self._min_altitude_deg
        min_y = y_for_alt(min_alt)
        dash_pen = QPen(QColor(142, 180, 210, 100), 0.85, Qt.PenStyle.CustomDashLine)
        dash_pen.setDashPattern([2.5, 2.5])
        painter.setPen(dash_pen)
        painter.drawLine(QPointF(plot.left(), min_y), QPointF(plot.right(), min_y))

        valid_alts = [float(v) for v in curve if math.isfinite(v)]
        if len(valid_alts) >= 2:
            n = len(valid_alts)
            xs = [plot.left() + (plot.width() * i) / (n - 1) for i in range(n)]
            ys = [y_for_alt(a) for a in valid_alts]

            # Subtle translucent glow fill strictly under above-threshold portions
            fill_path = QPainterPath()
            in_fill = False
            for i in range(n - 1):
                a0, a1 = valid_alts[i], valid_alts[i + 1]
                x0, y0 = xs[i], ys[i]
                x1, y1 = xs[i + 1], ys[i + 1]
                above0 = a0 >= min_alt
                above1 = a1 >= min_alt
                if above0 and above1:
                    if not in_fill:
                        fill_path.moveTo(x0, min_y)
                        fill_path.lineTo(x0, y0)
                        in_fill = True
                    fill_path.lineTo(x1, y1)
                elif not above0 and above1:
                    span = a1 - a0
                    frac = 0.5 if abs(span) < 1.0e-9 else (min_alt - a0) / span
                    mid_x = x0 + (x1 - x0) * max(0.0, min(1.0, frac))
                    fill_path.moveTo(mid_x, min_y)
                    fill_path.lineTo(x1, y1)
                    in_fill = True
                elif above0 and not above1:
                    span = a1 - a0
                    frac = 0.5 if abs(span) < 1.0e-9 else (min_alt - a0) / span
                    mid_x = x0 + (x1 - x0) * max(0.0, min(1.0, frac))
                    if not in_fill:
                        fill_path.moveTo(x0, min_y)
                        fill_path.lineTo(x0, y0)
                    fill_path.lineTo(mid_x, min_y)
                    fill_path.closeSubpath()
                    in_fill = False
            if in_fill:
                fill_path.lineTo(xs[-1], min_y)
                fill_path.closeSubpath()

            if not fill_path.isEmpty():
                grad = QLinearGradient(plot.left(), plot.top(), plot.left(), min_y)
                grad.setColorAt(0.0, QColor(126, 219, 236, 58))
                grad.setColorAt(1.0, QColor(126, 219, 236, 8))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(grad))
                painter.drawPath(fill_path)

            above_pen = QPen(
                QColor("#7edbec"),
                1.5,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            below_pen = QPen(
                QColor("#566f8a"),
                1.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)

            for i in range(n - 1):
                a0, a1 = valid_alts[i], valid_alts[i + 1]
                p0 = QPointF(xs[i], ys[i])
                p1 = QPointF(xs[i + 1], ys[i + 1])
                above0 = a0 >= min_alt
                above1 = a1 >= min_alt
                if above0 == above1:
                    painter.setPen(above_pen if above0 else below_pen)
                    painter.drawLine(p0, p1)
                else:
                    span = a1 - a0
                    frac = 0.5 if abs(span) < 1.0e-9 else (min_alt - a0) / span
                    frac = max(0.0, min(1.0, frac))
                    mid = QPointF(p0.x() + (p1.x() - p0.x()) * frac, min_y)
                    painter.setPen(above_pen if above0 else below_pen)
                    painter.drawLine(p0, mid)
                    painter.setPen(above_pen if above1 else below_pen)
                    painter.drawLine(mid, p1)

            # Warm gold peak dot
            peak_idx = max(range(n), key=lambda idx: valid_alts[idx])
            if valid_alts[peak_idx] > 0.0:
                peak_pt = QPointF(xs[peak_idx], ys[peak_idx])
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#0c1625")))
                painter.drawEllipse(peak_pt, 2.9, 2.9)
                painter.setBrush(QBrush(QColor("#f3cc84")))
                painter.drawEllipse(peak_pt, 2.0, 2.0)
        elif len(valid_alts) == 1:
            pt = QPointF(plot.center().x(), y_for_alt(valid_alts[0]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#f3cc84")))
            painter.drawEllipse(pt, 2.0, 2.0)

        painter.restore()

    def _draw_score_badge(self, painter: QPainter, rect: QRectF, score: float, base_font: QFont) -> None:
        painter.save()
        score_val = max(0.0, min(100.0, float(score)))
        fill_c, border_c, text_c = _score_badge_colors(score_val)
        painter.setBrush(QBrush(fill_c))
        painter.setPen(QPen(border_c, 1.1))
        painter.drawRoundedRect(rect, 7.0, 7.0)

        badge_font = QFont(base_font)
        badge_font.setPointSizeF(9.0)
        badge_font.setWeight(QFont.Weight.Bold)
        painter.setFont(badge_font)
        painter.setPen(text_c)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(int(round(score_val))))
        painter.restore()


class SkyAtlasPlannerPanel(QWidget):
    """Dark-glass popup planner surfacing tonight's highest-scoring observable sky targets."""

    targetSelected = Signal(object)  # SkyAtlasObject
    targetFrameRequested = Signal(object)  # SkyAtlasObject
    criteriaChanged = Signal()
    layoutSizeChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("skyViewPopupCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(ATLAS_SETTINGS_STYLE + _PLANNER_PANEL_STYLE)
        self.setMinimumWidth(528)
        self.setMaximumWidth(548)

        self._syncing = False
        self._category_mode: str = "all"
        self._custom_subtypes: frozenset[str] | None = None
        self._fov_metrics: SkyAtlasFovMetrics | None = None
        self._fov_enabled: bool = False
        self._bortle_class: int = 3
        self._timezone_name: str = "UTC"
        self._window: PlannerNightWindow | None = None
        self._targets: tuple[PlannedTarget, ...] = ()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)

        # 1. Header + Night Summary Pill
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)
        header_row.addWidget(panel_heading("Tonight's Best Targets", title=True))
        header_row.addStretch(1)
        self.night_summary_pill = QLabel("Computing night…", self)
        self.night_summary_pill.setObjectName("skyPlannerNightPill")
        self.night_summary_pill.setProperty("mode", "none")
        header_row.addWidget(self.night_summary_pill)
        outer.addLayout(header_row)

        # Subtitle / Moon + site strip
        self.subtitle_label = QLabel("Loading observing conditions…", self)
        self.subtitle_label.setObjectName("skyPlannerSubtitle")
        self.subtitle_label.setWordWrap(True)
        outer.addWidget(self.subtitle_label)

        # 2. Filter Row 1: Category selector chips + Photo / Fits FOV toggles
        chip_row = QHBoxLayout()
        chip_row.setContentsMargins(0, 2, 0, 0)
        chip_row.setSpacing(5)

        self._category_group = QButtonGroup(self)
        self._category_group.setExclusive(True)
        self._category_chips: dict[str, QToolButton] = {}

        self.all_dso_chip = self._make_chip("All DSO", "All deep-sky objects (galaxies, nebulae, and clusters)")
        self.galaxies_chip = self._make_chip("Galaxies", "Galaxies only")
        self.nebulae_chip = self._make_chip("Nebulae", "Nebulae only")
        self.clusters_chip = self._make_chip("Clusters", "Star clusters and asterisms only")
        self.custom_filter_chip = self._make_chip(
            "Objects",
            "Use the active Sky Atlas Objects filter selection",
            accent="custom",
        )
        self.custom_filter_chip.setVisible(False)

        for mode_key, btn in (
            ("all", self.all_dso_chip),
            ("galaxies", self.galaxies_chip),
            ("nebulae", self.nebulae_chip),
            ("clusters", self.clusters_chip),
            ("custom", self.custom_filter_chip),
        ):
            self._category_chips[mode_key] = btn
            self._category_group.addButton(btn)
            btn.toggled.connect(lambda checked, m=mode_key: self._on_category_chip_toggled(m, checked))
            chip_row.addWidget(btn)

        self.all_dso_chip.setChecked(True)

        divider = QFrame(self)
        divider.setObjectName("skyPlannerChipDivider")
        divider.setFixedSize(1, 18)
        chip_row.addSpacing(2)
        chip_row.addWidget(divider)
        chip_row.addSpacing(2)

        self.imaged_chip = self._make_chip(
            "Photo",
            "Only show targets with an embedded real-sky photograph",
            accent="photo",
        )
        self.imaged_chip.toggled.connect(self._on_filter_control_changed)
        chip_row.addWidget(self.imaged_chip)

        self.fov_fit_chip = self._make_chip(
            "Fits FOV",
            "Only show targets that fit your camera FOV (configure optics in FOV calculator)",
            accent="fov",
        )
        self.fov_fit_chip.toggled.connect(self._on_filter_control_changed)
        chip_row.addWidget(self.fov_fit_chip)
        chip_row.addStretch(1)
        outer.addLayout(chip_row)

        # 3. Filter Row 2: Min alt, Moon separation, Sort dropdowns
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 2)
        controls_row.setSpacing(6)

        min_alt_label = QLabel("Min alt", self)
        min_alt_label.setObjectName("skyPlannerControlLabel")
        self.min_alt_combo = self._make_combo("Minimum altitude")
        for label_text, value in _MIN_ALT_OPTIONS:
            self.min_alt_combo.addItem(label_text, value)
        default_alt_idx = self.min_alt_combo.findData(30.0)
        if default_alt_idx >= 0:
            self.min_alt_combo.setCurrentIndex(default_alt_idx)
        self.min_alt_combo.setMinimumWidth(64)
        self.min_alt_combo.currentIndexChanged.connect(self._on_min_alt_changed)
        min_alt_label.setBuddy(self.min_alt_combo)

        moon_label = QLabel("Moon", self)
        moon_label.setObjectName("skyPlannerControlLabel")
        self.moon_sep_combo = self._make_combo("Minimum Moon separation")
        for label_text, value in _MOON_SEP_OPTIONS:
            self.moon_sep_combo.addItem(label_text, value)
        self.moon_sep_combo.setCurrentIndex(0)
        self.moon_sep_combo.setMinimumWidth(72)
        self.moon_sep_combo.currentIndexChanged.connect(self._on_filter_control_changed)
        moon_label.setBuddy(self.moon_sep_combo)

        sort_label = QLabel("Sort", self)
        sort_label.setObjectName("skyPlannerControlLabel")
        self.sort_combo = self._make_combo("Sort targets by")
        for label_text, value in _SORT_OPTIONS:
            self.sort_combo.addItem(label_text, value)
        self.sort_combo.setCurrentIndex(0)
        self.sort_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sort_combo.currentIndexChanged.connect(self._on_filter_control_changed)
        sort_label.setBuddy(self.sort_combo)

        controls_row.addWidget(min_alt_label)
        controls_row.addWidget(self.min_alt_combo)
        controls_row.addSpacing(4)
        controls_row.addWidget(moon_label)
        controls_row.addWidget(self.moon_sep_combo)
        controls_row.addSpacing(4)
        controls_row.addWidget(sort_label)
        controls_row.addWidget(self.sort_combo, 1)
        outer.addLayout(controls_row)

        # 4. Target List + Empty State
        self._delegate = _PlannerTargetDelegate(self)
        self.target_list = _PlannerTargetListWidget(self)
        self.target_list.setObjectName("skyPlannerTargetList")
        self.target_list.setAccessibleName("Tonight's recommended targets")
        self.target_list.setItemDelegate(self._delegate)
        self.target_list.setUniformItemSizes(True)
        self.target_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.target_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.target_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.target_list.setMouseTracking(True)
        self.target_list.setFrameShape(QFrame.Shape.NoFrame)
        self._apply_list_palette()
        self.target_list.currentItemChanged.connect(self._on_selection_changed)
        self.target_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.target_list.returnPressed.connect(self._emit_selected_target)
        outer.addWidget(self.target_list, 1)

        self._empty_frame = QFrame(self)
        self._empty_frame.setObjectName("skyPlannerEmptyFrame")
        empty_layout = QVBoxLayout(self._empty_frame)
        empty_layout.setContentsMargins(18, 26, 18, 26)
        self.empty_label = QLabel(
            "No targets match these filters — try lowering Min alt or turning off Fits FOV.",
            self._empty_frame,
        )
        self.empty_label.setObjectName("skyPlannerEmptyLabel")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        empty_layout.addWidget(self.empty_label)
        self._empty_frame.setVisible(False)
        outer.addWidget(self._empty_frame)

        # 5. Action Footer Row
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 2, 0, 0)
        footer_row.setSpacing(8)

        self.status_label = QLabel("0 targets · Click to select, double-click to slew", self)
        self.status_label.setObjectName("skyPlannerStatusLabel")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        footer_row.addWidget(self.status_label, 1)

        self.go_button = QPushButton("Go to", self)
        self.go_button.setObjectName("skyPlannerGoBtn")
        self.go_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.go_button.setToolTip("Center the selected target in Sky Atlas")
        self.go_button.clicked.connect(self._emit_selected_target)
        footer_row.addWidget(self.go_button)

        self.frame_button = QPushButton("Go && Frame FOV", self)
        self.frame_button.setObjectName("skyPlannerFrameBtn")
        self.frame_button.setAccessibleName("Go and Frame FOV")
        self.frame_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.frame_button.setToolTip("Center the selected target and frame it with your camera FOV")
        self.frame_button.clicked.connect(self._emit_selected_target_frame)
        footer_row.addWidget(self.frame_button)

        outer.addLayout(footer_row)

        self._update_action_buttons()
        self._update_list_height(0)

    def _make_chip(self, label: str, tooltip: str, *, accent: str = "") -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("skyPlannerChip")
        if accent:
            btn.setProperty("accent", accent)
        btn.setText(label)
        btn.setToolTip(tooltip)
        btn.setAccessibleName(label)
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return btn

    def _make_combo(self, accessible_name: str) -> AtlasPanelComboBox:
        combo = AtlasPanelComboBox(self)
        combo.setObjectName("skyPlannerCombo")
        combo.setAccessibleName(accessible_name)
        combo.setCursor(Qt.CursorShape.PointingHandCursor)
        return combo

    def _apply_list_palette(self) -> None:
        palette = self.target_list.palette()
        palette.setColor(QPalette.ColorRole.Base, Qt.GlobalColor.transparent)
        palette.setColor(QPalette.ColorRole.Highlight, Qt.GlobalColor.transparent)
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#f0f7ff"))
        self.target_list.setPalette(palette)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def criteria(self) -> SkyAtlasPlannerCriteria:
        enabled_subtypes, include_stars = self._effective_subtypes_and_stars()
        alt_data = self.min_alt_combo.currentData()
        moon_data = self.moon_sep_combo.currentData()
        sort_data = self.sort_combo.currentData()
        fov_w = None if self._fov_metrics is None else float(self._fov_metrics.width_arcmin)
        fov_h = None if self._fov_metrics is None else float(self._fov_metrics.height_arcmin)
        return SkyAtlasPlannerCriteria(
            min_altitude_deg=30.0 if alt_data is None else float(alt_data),
            min_dark_window_hours=0.5,
            min_moon_separation_deg=0.0 if moon_data is None else float(moon_data),
            enabled_subtypes=enabled_subtypes,
            imaged_only=bool(self.imaged_chip.isChecked()),
            fov_width_arcmin=fov_w,
            fov_height_arcmin=fov_h,
            fov_fit_only=bool(self.fov_fit_chip.isChecked()),
            bortle_class=int(self._bortle_class),
            sort_mode="best" if sort_data is None else str(sort_data),
            limit=60,
            include_stars=include_stars,
        )

    def set_fov_metrics(self, metrics: SkyAtlasFovMetrics | None, *, enabled: bool = False) -> None:
        self._fov_metrics = metrics
        self._fov_enabled = bool(enabled)
        if metrics is not None:
            dims = metrics.compact_dimensions()
            status_note = "active" if self._fov_enabled else "configured"
            self.fov_fit_chip.setToolTip(f"Only show targets that fit your {status_note} FOV ({dims})")
            self.frame_button.setToolTip(f"Center the selected target and frame it with your FOV ({dims})")
        else:
            self.fov_fit_chip.setToolTip(
                "Only show targets that fit your camera FOV (configure optics in FOV calculator)"
            )
            self.frame_button.setToolTip("Center the selected target and frame it with your camera FOV")

    def set_plan(
        self,
        window: PlannerNightWindow | None,
        targets: Sequence[PlannedTarget],
        *,
        timezone_name: str = "UTC",
        bortle_class: int = 3,
        empty_message: str = "",
    ) -> None:
        self._window = window
        self._timezone_name = str(timezone_name or "UTC").strip() or "UTC"
        self._bortle_class = max(1, min(9, int(bortle_class)))
        self._targets = tuple(targets)

        zone = _resolve_timezone(self._timezone_name)
        min_alt_data = self.min_alt_combo.currentData()
        min_alt = 30.0 if min_alt_data is None else float(min_alt_data)
        self._delegate.set_context(zone=zone, min_altitude_deg=min_alt)

        self._update_night_summary(window, zone)
        self._populate_target_list(self._targets, zone, empty_message=empty_message)
        self._update_action_buttons()

    def selected_target(self) -> PlannedTarget | None:
        item = self.target_list.currentItem()
        if item is None:
            return None
        payload = item.data(Qt.ItemDataRole.UserRole)
        return payload if isinstance(payload, PlannedTarget) else None

    def set_category_mode(self, mode: str, *, emit: bool = False) -> None:
        normalized = str(mode or "").strip().lower()
        if normalized not in _VALID_CATEGORY_MODES:
            normalized = "all"
        changed = normalized != self._category_mode
        self._syncing = True
        try:
            self._category_mode = normalized
            if normalized == "custom":
                self.custom_filter_chip.setVisible(True)
            chip = self._category_chips[normalized]
            chip.setChecked(True)
        finally:
            self._syncing = False
        if emit and changed:
            self.criteriaChanged.emit()

    def sync_from_object_filter(
        self,
        enabled_subtypes: Iterable[str] | None,
        *,
        imaged_only: bool = False,
        emit: bool = False,
    ) -> None:
        old_state = (self._category_mode, self._custom_subtypes, bool(self.imaged_chip.isChecked()))
        if enabled_subtypes is None:
            next_mode = "all"
            next_custom: frozenset[str] | None = None
        else:
            normalized = frozenset(k for k in enabled_subtypes if k in SKY_ATLAS_OBJECT_SUBTYPE_BY_KEY)
            if normalized == ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS or normalized == DEFAULT_PLANNER_DSO_SUBTYPES:
                next_mode = "all"
                next_custom = None
            elif normalized == _GALAXY_SUBTYPES:
                next_mode = "galaxies"
                next_custom = None
            elif normalized == _NEBULA_SUBTYPES:
                next_mode = "nebulae"
                next_custom = None
            elif normalized == _CLUSTER_SUBTYPES:
                next_mode = "clusters"
                next_custom = None
            else:
                next_mode = "custom"
                next_custom = normalized

        self._syncing = True
        try:
            self._category_mode = next_mode
            self._custom_subtypes = next_custom
            if next_custom is not None:
                summary = sky_atlas_object_filter_summary(next_custom)
                self.custom_filter_chip.setVisible(True)
                self.custom_filter_chip.setToolTip(f"Match Sky Atlas Objects filter ({summary})")
            else:
                self.custom_filter_chip.setVisible(False)
                self.custom_filter_chip.setToolTip("Use the active Sky Atlas Objects filter selection")
            self._category_chips[next_mode].setChecked(True)
            self.imaged_chip.setChecked(bool(imaged_only))
        finally:
            self._syncing = False

        new_state = (self._category_mode, self._custom_subtypes, bool(self.imaged_chip.isChecked()))
        if emit and new_state != old_state:
            self.criteriaChanged.emit()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _effective_subtypes_and_stars(self) -> tuple[frozenset[str], bool]:
        if self._category_mode == "galaxies":
            return _GALAXY_SUBTYPES, False
        if self._category_mode == "nebulae":
            return _NEBULA_SUBTYPES, False
        if self._category_mode == "clusters":
            return _CLUSTER_SUBTYPES, False
        if self._category_mode == "custom" and self._custom_subtypes is not None:
            return self._custom_subtypes, bool(self._custom_subtypes & _STAR_SUBTYPES)
        return DEFAULT_PLANNER_DSO_SUBTYPES, False

    def _update_night_summary(self, window: PlannerNightWindow | None, zone: tzinfo) -> None:
        if window is None:
            pill_text = "No site configured"
            pill_mode = "none"
            subtitle_text = f"Configure an observing site for tonight's plan · Bortle {self._bortle_class}"
        else:
            mode_key = str(window.twilight_mode or "").strip().lower()
            hours = max(0.0, float(window.dark_hours))
            start_str = _format_hhmm(window.dark_start_utc, zone)
            end_str = _format_hhmm(window.dark_end_utc, zone)
            span = f"{start_str}–{end_str}" if (start_str and end_str) else ""

            if mode_key == "astronomical":
                pill_text = f"Dark {span} ({hours:.1f}h)" if span else f"Dark ({hours:.1f}h)"
                pill_mode = "dark"
            elif mode_key == "nautical":
                pill_text = f"Nautical {span} ({hours:.1f}h)" if span else f"Nautical twilight ({hours:.1f}h)"
                pill_mode = "twilight"
            elif mode_key == "civil":
                pill_text = f"Civil {span} ({hours:.1f}h)" if span else f"Civil twilight ({hours:.1f}h)"
                pill_mode = "twilight"
            elif mode_key == "daylight" or hours <= 0.0:
                pill_text = "No darkness tonight"
                pill_mode = "daylight"
            else:
                label = mode_key.title() if mode_key else "Night"
                pill_text = f"{label} {span} ({hours:.1f}h)" if span else f"{label} ({hours:.1f}h)"
                pill_mode = "twilight"

            illum_pct = int(round(max(0.0, min(1.0, float(window.moon_illumination))) * 100.0))
            phase = str(window.moon_phase_name or "").strip()
            moon_head = f"Moon {illum_pct}% {phase}".strip()
            moon_max = float(window.moon_max_altitude_deg)
            if moon_max <= 0.0:
                moon_part = f"{moon_head} · below horizon"
            else:
                moon_part = f"{moon_head} · max {moon_max:.0f}°"
            subtitle_text = f"{moon_part}  ·  Bortle {self._bortle_class}"

        self.night_summary_pill.setText(pill_text)
        if self.night_summary_pill.property("mode") != pill_mode:
            self.night_summary_pill.setProperty("mode", pill_mode)
            self.night_summary_pill.style().unpolish(self.night_summary_pill)
            self.night_summary_pill.style().polish(self.night_summary_pill)
            self.night_summary_pill.update()
        self.subtitle_label.setText(subtitle_text)

    def _populate_target_list(
        self,
        targets: tuple[PlannedTarget, ...],
        zone: tzinfo,
        *,
        empty_message: str,
    ) -> None:
        self.target_list.blockSignals(True)
        try:
            self.target_list.clear()
            for target in targets:
                item = QListWidgetItem(target.sky_object.display_name)
                item.setData(Qt.ItemDataRole.UserRole, target)
                item.setToolTip(_build_target_tooltip(target, zone))
                self.target_list.addItem(item)
            if targets:
                self.target_list.setCurrentRow(0)
        finally:
            self.target_list.blockSignals(False)

        count = len(targets)
        if count == 0:
            self.target_list.setVisible(False)
            self._empty_frame.setVisible(True)
            self.empty_label.setText(empty_message.strip() or self._default_empty_hint())
            self.status_label.setText("0 targets matching filters")
        else:
            self._empty_frame.setVisible(False)
            self.target_list.setVisible(True)
            noun = "target" if count == 1 else "targets"
            self.status_label.setText(f"{count} {noun} · Click to select, double-click to slew")

        self._update_list_height(count)

    def _default_empty_hint(self) -> str:
        if self.fov_fit_chip.isChecked() and self.imaged_chip.isChecked():
            return "No targets match these filters — try turning off Photo or Fits FOV, or lowering Min alt."
        if self.fov_fit_chip.isChecked():
            return "No targets match these filters — try lowering Min alt or turning off Fits FOV."
        if self.imaged_chip.isChecked():
            return "No targets match these filters — try lowering Min alt or turning off Photo."
        return "No targets match these filters — try lowering Min alt or widening Moon separation."

    def _update_list_height(self, count: int) -> None:
        if count > 0:
            target_h = max(72, min(376, count * _TARGET_ROW_HEIGHT_PX + 6))
            self.target_list.setFixedHeight(target_h)
        self.setMinimumHeight(0)
        self.adjustSize()
        self.layoutSizeChanged.emit()

    def _update_action_buttons(self) -> None:
        has_selection = self.selected_target() is not None
        self.go_button.setEnabled(has_selection)
        self.frame_button.setEnabled(has_selection)

    def _on_category_chip_toggled(self, mode: str, checked: bool) -> None:
        if self._syncing or not checked:
            return
        if mode == self._category_mode:
            return
        self._category_mode = mode
        self.criteriaChanged.emit()

    def _on_min_alt_changed(self, _index: int = 0) -> None:
        alt_data = self.min_alt_combo.currentData()
        min_alt = 30.0 if alt_data is None else float(alt_data)
        self._delegate.set_min_altitude_deg(min_alt)
        self.target_list.viewport().update()
        self._on_filter_control_changed()

    def _on_filter_control_changed(self, *_args) -> None:
        if self._syncing:
            return
        self.criteriaChanged.emit()

    def _on_selection_changed(self, _current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        self._update_action_buttons()

    def _on_item_double_clicked(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        payload = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(payload, PlannedTarget):
            self.targetSelected.emit(payload.sky_object)

    def _emit_selected_target(self) -> None:
        target = self.selected_target()
        if target is not None:
            self.targetSelected.emit(target.sky_object)

    def _emit_selected_target_frame(self) -> None:
        target = self.selected_target()
        if target is not None:
            self.targetFrameRequested.emit(target.sky_object)
