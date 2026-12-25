"""Sky Atlas Objects filter panel and matching astronomical SVG icons."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from photometry_app.core.sky_atlas_object_filters import (
    ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS,
    SKY_ATLAS_OBJECT_GROUPS,
    SKY_ATLAS_OBJECT_GROUP_BY_KEY,
    SkyAtlasObjectGroup,
    SkyAtlasObjectSubtype,
    is_object_filter_active,
    normalize_enabled_object_subtypes,
    sky_atlas_object_filter_summary,
)
from photometry_app.ui.sky_atlas_controls import ATLAS_SETTINGS_STYLE, panel_heading


# 24x24 astronomical vector templates for every object group and subtype.
# Tokens: {c} = accent color, {bg} = dark sky interior for cutouts (e.g. dark nebulae / planetary rings).
_OBJECT_TYPE_SVGS: dict[str, str] = {
    # --- Galaxies ---
    "galaxies": (
        '<g transform="rotate(-14 12 12)">'
        '<ellipse cx="12" cy="12" rx="3.8" ry="2.2" fill="{c}" fill-opacity="0.26" stroke="none"/>'
        '<path d="M12 12c-2.6-2.8-1.4-6.4 3.4-6.2 2.2.1 4.2 1.1 5.4 2.6'
        ' M12 12c2.6 2.8 1.4 6.4-3.4 6.2-2.2-.1-4.2-1.1-5.4-2.6"/>'
        '<circle cx="12" cy="12" r="1.9" fill="{c}" stroke="none"/>'
        '</g>'
    ),
    "galaxy_spiral": (
        '<g transform="rotate(-14 12 12)">'
        '<ellipse cx="12" cy="12" rx="3.6" ry="2.1" fill="{c}" fill-opacity="0.26" stroke="none"/>'
        '<path d="M12 12c-2.6-2.8-1.4-6.4 3.4-6.2 2.2.1 4.2 1.1 5.4 2.6'
        ' M12 12c2.6 2.8 1.4 6.4-3.4 6.2-2.2-.1-4.2-1.1-5.4-2.6"/>'
        '<path d="M12 12c2.4-2.1 5.3-1.8 7.4-.2 M12 12c-2.4 2.1-5.3 1.8-7.4.2" stroke-opacity="0.52" stroke-width="1.15"/>'
        '<circle cx="12" cy="12" r="1.8" fill="{c}" stroke="none"/>'
        '</g>'
    ),
    "galaxy_elliptical": (
        '<g transform="rotate(-24 12 12)">'
        '<ellipse cx="12" cy="12" rx="8.6" ry="5.3" fill="{c}" fill-opacity="0.14"/>'
        '<ellipse cx="12" cy="12" rx="5.1" ry="3.1" fill="{c}" fill-opacity="0.24" stroke-opacity="0.65" stroke-width="1.15"/>'
        '<ellipse cx="12" cy="12" rx="2.1" ry="1.35" fill="{c}" stroke="none"/>'
        '</g>'
    ),
    "galaxy_lenticular": (
        '<g transform="rotate(-22 12 12)">'
        '<path d="M2.4 12 Q12 8.2 21.6 12 Q12 15.8 2.4 12 Z" fill="{c}" fill-opacity="0.16"/>'
        '<circle cx="12" cy="12" r="3.4" fill="{c}" fill-opacity="0.30" stroke-width="1.3"/>'
        '<path d="M4.2 12h15.6" stroke-opacity="0.55" stroke-width="1.05"/>'
        '<circle cx="12" cy="12" r="1.45" fill="{c}" stroke="none"/>'
        '</g>'
    ),
    "galaxy_irregular": (
        '<path d="M6.4 9.2c1.5-3.3 6.1-4.4 9.4-2.5 2.7 1.6 3.8 4.6 2.1 7.5'
        '-1.4 2.4-4.5 3.7-7.7 3-3.1-.7-5.9-2.4-5.4-5.3.2-1.1.8-1.9 1.6-2.7Z"'
        ' fill="{c}" fill-opacity="0.16"/>'
        '<g fill="{c}" stroke="none">'
        '<circle cx="9.6" cy="10.4" r="1.35"/>'
        '<circle cx="14.2" cy="9.6" r="1.1"/>'
        '<circle cx="14.6" cy="13.6" r="1.25"/>'
        '<circle cx="10.3" cy="14.2" r="0.95"/>'
        '</g>'
    ),
    "galaxy_other": (
        '<g transform="rotate(-22 12 12)">'
        '<ellipse cx="12" cy="12" rx="8.4" ry="4.6" stroke-dasharray="3.1 2.3" fill="{c}" fill-opacity="0.10"/>'
        '<circle cx="12" cy="12" r="1.7" fill="{c}" stroke="none"/>'
        '</g>'
    ),
    # --- Nebulae ---
    "nebulae": (
        '<path d="M7.2 17.6a3.7 3.7 0 0 1-.8-7.2 4.6 4.6 0 0 1 8.5-2.3'
        ' 4.1 4.1 0 0 1 4.8 4.4 3.6 3.6 0 0 1-2.4 5.1c-1.5.5-3.4.3-5 .3-1.8 0-3.7.2-5.1-.3Z"'
        ' fill="{c}" fill-opacity="0.16"/>'
    ),
    "nebula_emission": (
        '<path d="M7.0 17.7a3.7 3.7 0 0 1-.8-7.2 4.6 4.6 0 0 1 8.6-2.3'
        ' 4.1 4.1 0 0 1 4.8 4.4 3.6 3.6 0 0 1-2.4 5.1c-1.5.5-3.4.3-5.1.3-1.8 0-3.7.2-5.1-.3Z"'
        ' fill="{c}" fill-opacity="0.22"/>'
        '<path d="M12 9.4l.75 2.05 2.05.75-2.05.75-.75 2.05-.75-2.05-2.05-.75 2.05-.75Z"'
        ' fill="{c}" stroke="none"/>'
        '<circle cx="15.8" cy="14.0" r="0.9" fill="{c}" stroke="none"/>'
    ),
    "nebula_reflection": (
        '<path d="M12.2 6.8c4.1.3 7.4 3.1 7.4 7.0 0 3.3-2.7 5.7-6.5 5.7-3.1 0-5.8-1.4-7.4-3.7"'
        ' fill="{c}" fill-opacity="0.16"/>'
        '<path d="M11.6 10.1c2.6.4 4.7 2.1 4.7 4.3 0 1.9-1.6 3.2-3.8 3.2"'
        ' stroke-opacity="0.65" stroke-width="1.25"/>'
        '<path d="M7.3 4.2l.85 2.35 2.35.85-2.35.85-.85 2.35-.85-2.35-2.35-.85 2.35-.85Z"'
        ' fill="{c}" stroke="none"/>'
    ),
    "nebula_dark": (
        '<g fill="{c}" stroke="none">'
        '<circle cx="4.2" cy="5.8" r="1.15"/>'
        '<circle cx="19.6" cy="6.2" r="1.05"/>'
        '<circle cx="19.8" cy="18.2" r="1.1"/>'
        '<circle cx="4.8" cy="18.6" r="0.95"/>'
        '</g>'
        '<path d="M7.5 17.3a3.5 3.5 0 0 1-.7-6.8 4.3 4.3 0 0 1 8.1-2.1'
        ' 3.8 3.8 0 0 1 4.4 4.1 3.4 3.4 0 0 1-2.2 4.8c-1.4.4-3.2.2-4.8.2-1.7 0-3.5.2-4.8-.2Z"'
        ' fill="{bg}" stroke="{c}" stroke-width="1.55"/>'
        '<path d="M8.5 15.2l3.8-4.4 M12.0 15.5l4.0-4.6" stroke-opacity="0.48" stroke-width="1.15"/>'
    ),
    "nebula_planetary": (
        '<circle cx="12" cy="12" r="8.2" fill="{c}" fill-opacity="0.20"/>'
        '<circle cx="12" cy="12" r="4.9" fill="{bg}" stroke="{c}" stroke-opacity="0.72" stroke-width="1.25"/>'
        '<circle cx="12" cy="12" r="1.65" fill="{c}" stroke="none"/>'
    ),
    "nebula_snr": (
        '<path d="M5.2 9.4A7.6 7.6 0 0 1 13.8 4.5'
        ' M18.7 8.4A7.6 7.6 0 0 1 18.2 16.9'
        ' M14.8 19.2A7.6 7.6 0 0 1 6.0 16.8'
        ' M4.6 13.6A7.6 7.6 0 0 1 5.0 11.4"/>'
        '<path d="M8.2 9.5a4.6 4.6 0 0 1 5.6-1.8 M16.1 14.2a4.6 4.6 0 0 1-5.8 2.2"'
        ' stroke-opacity="0.6" stroke-width="1.2"/>'
        '<circle cx="12" cy="12" r="1.35" fill="{c}" stroke="none"/>'
    ),
    "nebula_other": (
        '<path d="M7.2 17.6a3.7 3.7 0 0 1-.8-7.2 4.6 4.6 0 0 1 8.5-2.3'
        ' 4.1 4.1 0 0 1 4.8 4.4 3.6 3.6 0 0 1-2.4 5.1c-1.5.5-3.4.3-5 .3-1.8 0-3.7.2-5.1-.3Z"'
        ' stroke-dasharray="3.2 2.2" fill="{c}" fill-opacity="0.12"/>'
    ),
    # --- Star Clusters ---
    "clusters": (
        '<g fill="{c}" stroke="none">'
        '<path d="M8.6 6.2l1.15 3.65 3.65 1.15-3.65 1.15-1.15 3.65-1.15-3.65-3.65-1.15 3.65-1.15Z"/>'
        '<path d="M16.9 4.1l.85 2.55 2.55.85-2.55.85-.85 2.55-.85-2.55-2.55-.85 2.55-.85Z"/>'
        '<path d="M15.6 12.8l.95 2.75 2.75.95-2.75.95-.95 2.75-.95-2.75-2.75-.95 2.75-.95Z"/>'
        '</g>'
    ),
    "cluster_open": (
        '<circle cx="12" cy="12" r="8.6" stroke-dasharray="2.5 2.4" stroke-opacity="0.55" stroke-width="1.3"/>'
        '<g fill="{c}" stroke="none">'
        '<circle cx="8.6" cy="9.2" r="1.65"/>'
        '<circle cx="14.8" cy="8.4" r="1.35"/>'
        '<circle cx="12.1" cy="12.5" r="1.5"/>'
        '<circle cx="16.2" cy="14.2" r="1.2"/>'
        '<circle cx="8.3" cy="15.0" r="1.25"/>'
        '<circle cx="12.6" cy="16.8" r="1.0"/>'
        '</g>'
    ),
    "cluster_globular": (
        '<circle cx="12" cy="12" r="8.2" fill="{c}" fill-opacity="0.13"/>'
        '<circle cx="12" cy="12" r="4.3" fill="{c}" fill-opacity="0.28" stroke="none"/>'
        '<circle cx="12" cy="12" r="2.1" fill="{c}" stroke="none"/>'
        '<g fill="{c}" stroke="none">'
        '<circle cx="12" cy="6.2" r="0.95"/>'
        '<circle cx="12" cy="17.8" r="0.95"/>'
        '<circle cx="6.2" cy="12" r="0.95"/>'
        '<circle cx="17.8" cy="12" r="0.95"/>'
        '<circle cx="7.9" cy="7.9" r="0.85"/>'
        '<circle cx="16.1" cy="7.9" r="0.85"/>'
        '<circle cx="7.9" cy="16.1" r="0.85"/>'
        '<circle cx="16.1" cy="16.1" r="0.85"/>'
        '</g>'
    ),
    "cluster_nebula": (
        '<path d="M7.2 17.6a3.7 3.7 0 0 1-.8-7.2 4.6 4.6 0 0 1 8.5-2.3'
        ' 4.1 4.1 0 0 1 4.8 4.4 3.6 3.6 0 0 1-2.4 5.1c-1.5.5-3.4.3-5 .3-1.8 0-3.7.2-5.1-.3Z"'
        ' fill="{c}" fill-opacity="0.14"/>'
        '<g fill="{c}" stroke="none">'
        '<circle cx="9.2" cy="12.6" r="1.45"/>'
        '<circle cx="13.5" cy="10.4" r="1.35"/>'
        '<circle cx="14.6" cy="14.4" r="1.25"/>'
        '</g>'
    ),
    "cluster_asterism": (
        '<path d="M4.6 14.8L9.6 8.8L15.1 10.3L19.6 6.8 M9.6 8.8L13.8 16.4" stroke-opacity="0.72" stroke-width="1.35"/>'
        '<g fill="{c}" stroke="none">'
        '<circle cx="4.6" cy="14.8" r="1.65"/>'
        '<circle cx="9.6" cy="8.8" r="1.8"/>'
        '<circle cx="15.1" cy="10.3" r="1.5"/>'
        '<circle cx="19.6" cy="6.8" r="1.6"/>'
        '<circle cx="13.8" cy="16.4" r="1.5"/>'
        '</g>'
    ),
    # --- Stars ---
    "stars": (
        '<path d="M12 3.2l2.1 6.7 6.7 2.1-6.7 2.1-2.1 6.7-2.1-6.7-6.7-2.1 6.7-2.1Z"'
        ' fill="{c}" fill-opacity="0.28"/>'
        '<circle cx="12" cy="12" r="1.8" fill="{c}" stroke="none"/>'
    ),
    "star_single": (
        '<path d="M12 3.4l2.0 6.6 6.6 2.0-6.6 2.0-2.0 6.6-2.0-6.6-6.6-2.0 6.6-2.0Z"'
        ' fill="{c}" fill-opacity="0.28"/>'
        '<circle cx="12" cy="12" r="1.7" fill="{c}" stroke="none"/>'
    ),
    "star_multiple": (
        '<path d="M9.0 13.8L15.8 8.4" stroke-dasharray="2.0 2.0" stroke-opacity="0.6" stroke-width="1.2"/>'
        '<path d="M8.8 8.4l1.35 4.05 4.05 1.35-4.05 1.35-1.35 4.05-1.35-4.05-4.05-1.35 4.05-1.35Z"'
        ' fill="{c}" fill-opacity="0.30"/>'
        '<path d="M16.2 4.6l.95 2.75 2.75.95-2.75.95-.95 2.75-.95-2.75-2.75-.95 2.75-.95Z"'
        ' fill="{c}" fill-opacity="0.30"/>'
    ),
    # --- Solar System ---
    "solar_system": (
        '<circle cx="12" cy="12" r="5.0" fill="{c}" fill-opacity="0.22"/>'
        '<ellipse cx="12" cy="12" rx="10.0" ry="3.0" transform="rotate(-24 12 12)"/>'
    ),
    "solar_sun": (
        '<circle cx="12" cy="12" r="4.6" fill="{c}" fill-opacity="0.30"/>'
        '<path d="M12 2.8v2.5 M12 18.7v2.5 M2.8 12h2.5 M18.7 12h2.5'
        ' M5.5 5.5l1.8 1.8 M16.7 16.7l1.8 1.8 M18.5 5.5l-1.8 1.8 M7.3 16.7l-1.8 1.8"/>'
    ),
    "solar_moon": (
        '<path d="M17.2 14.7A6.9 6.9 0 0 1 9.3 6.8a7.0 7.0 0 1 0 7.9 7.9Z"'
        ' fill="{c}" fill-opacity="0.28"/>'
    ),
    "solar_planet": (
        '<g transform="rotate(-18 12 12)">'
        '<ellipse cx="12" cy="12" rx="8.6" ry="7.9" fill="{c}" fill-opacity="0.22"/>'
        '<path d="M4.1 9.1 Q12 11.4 19.9 9.1 M3.6 13.1 Q12 15.5 20.4 13.1"/>'
        '</g>'
    ),
    "solar_satellite": (
        '<circle cx="11" cy="13" r="5.4" fill="{c}" fill-opacity="0.16"/>'
        '<path d="M4 6 Q10 1 16 4 M20 11 Q21 19 13 22" stroke-opacity="0.62" stroke-width="1.2"/>'
        '<circle cx="19" cy="6" r="2.6" fill="{c}" stroke="none"/>'
    ),
    "solar_other": (
        '<path d="M4 7 L12 3 L19 6 L21 14 L15 21 L6 19 L3 14 Z" fill="{c}" fill-opacity="0.16"/>'
        '<circle cx="9" cy="10" r="2.3"/><circle cx="15" cy="15" r="1.4"/>'
    ),
    "solar_comet": (
        '<circle cx="7.2" cy="16.8" r="3.6" fill="{c}" fill-opacity="0.24"/>'
        '<path d="M5 14 L12.5 3 M9 15 L20.5 3.5 M10 19 L21 11.5"/>'
    ),
    # --- Other / Unclassified ---
    "other": (
        '<path d="M12 4.0L20.0 12L12 20.0L4.0 12Z" fill="{c}" fill-opacity="0.14"/>'
        '<circle cx="12" cy="12" r="1.65" fill="{c}" stroke="none"/>'
    ),
    "other_unclassified": (
        '<path d="M12 4.0L20.0 12L12 20.0L4.0 12Z" fill="{c}" fill-opacity="0.14"/>'
        '<circle cx="12" cy="12" r="1.65" fill="{c}" stroke="none"/>'
    ),
}

_PANEL_EXTRA_STYLE = """
QWidget#skyViewPopupCard {
    background-color: rgba(16, 25, 37, 246);
    border: 1px solid #42576a;
    border-radius: 11px;
    font-family: "Segoe UI", "Inter", sans-serif;
}
#skyViewPopupCard QLabel,
#skyViewPopupCard QPushButton,
#skyViewPopupCard QToolButton,
#skyViewPopupCard QCheckBox {
    font-family: "Segoe UI", "Inter", sans-serif;
}
#skyObjectsFilterScroll {
    background: transparent;
    border: none;
}
#skyObjectsFilterScroll QWidget#skyObjectsFilterScrollContent {
    background: transparent;
}
#skyObjectsFilterScroll QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px 0;
}
#skyObjectsFilterScroll QScrollBar::handle:vertical {
    background: rgba(126, 152, 180, 125);
    border-radius: 3px;
    min-height: 24px;
}
#skyObjectsFilterScroll QScrollBar::handle:vertical:hover {
    background: rgba(154, 184, 214, 185);
}
#skyObjectsFilterScroll QScrollBar::add-line:vertical,
#skyObjectsFilterScroll QScrollBar::sub-line:vertical,
#skyObjectsFilterScroll QScrollBar::add-page:vertical,
#skyObjectsFilterScroll QScrollBar::sub-page:vertical {
    background: none;
    height: 0;
}
QLabel#skyObjectsSummaryPill {
    background: #1a2d40;
    border: 1px solid #355168;
    border-radius: 9px;
    color: #b7d7e8;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 9px;
}
QLabel#skyObjectsSummaryPill[filtered="true"] {
    background: #173d47;
    border: 1px solid #5ebdb7;
    color: #c8f9f3;
}
QFrame#skyObjectsGroupCard {
    background: rgba(21, 34, 52, 200);
    border: 1px solid rgba(72, 95, 122, 125);
    border-radius: 8px;
}
QToolButton#skyObjectsExpandBtn {
    background: transparent;
    border: none;
    border-radius: 4px;
    color: #93b0cb;
    font-size: 11px;
    padding: 0;
}
QToolButton#skyObjectsExpandBtn:hover {
    background: rgba(54, 78, 106, 150);
    color: #eaf4fc;
}
QToolButton#skyObjectsOnlyBtn {
    background: rgba(27, 45, 66, 190);
    border: 1px solid rgba(84, 115, 145, 120);
    border-radius: 5px;
    color: #a9c6df;
    font-size: 10px;
    font-weight: 600;
    padding: 1px 6px;
}
QToolButton#skyObjectsOnlyBtn:hover {
    background: #1e4254;
    border-color: #71c9c2;
    color: #eafaf9;
}
QLabel#skyObjectsGroupTitle {
    color: #e8f2fc;
    font-size: 12.5px;
    font-weight: 600;
    background: transparent;
}
QLabel#skyObjectsSubtypeTitle {
    color: #cfe0f0;
    font-size: 12px;
    font-weight: 500;
    background: transparent;
}
QLabel#skyObjectsCountLabel {
    color: #84a0bb;
    font-size: 11px;
    font-weight: 500;
    background: transparent;
}
QLabel#skyObjectsCountLabel[empty="true"] {
    color: #556a80;
}
QPushButton#skyObjectsQuickChip {
    background: rgba(21, 36, 54, 215);
    border: 1px solid #3c566e;
    border-radius: 12px;
    color: #b7d0e4;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 11px;
    min-height: 0;
}
QPushButton#skyObjectsQuickChip:hover {
    background: #1d394d;
    border-color: #6ab5c2;
    color: #e9f7fc;
}
QPushButton#skyObjectsQuickChip:checked {
    background: #1f3c52;
    border: 1px solid #75b9d6;
    color: #e6f7ff;
}
QPushButton#skyObjectsQuickChip[chipKind="imaged"]:checked {
    background: #17454f;
    border: 1px solid #63d0c7;
    color: #d6fffb;
}
QPushButton#skyObjectsQuickChip[chipKind="imaged"]:checked:hover {
    background: #1c535f;
    border-color: #82e3db;
    color: #effefd;
}
"""


@lru_cache(maxsize=128)
def sky_atlas_object_type_svg(icon_key: str, color: str, bg_color: str = "#0d1626") -> str:
    template = _OBJECT_TYPE_SVGS.get(icon_key, _OBJECT_TYPE_SVGS["other"])
    body = template.format(c=color, bg=bg_color)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<g fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</g></svg>"
    )


@lru_cache(maxsize=128)
def sky_atlas_object_type_icon(icon_key: str, color: str, size: int = 18) -> QIcon:
    renderer = QSvgRenderer(QByteArray(sky_atlas_object_type_svg(icon_key, color).encode("ascii")))
    icon = QIcon()
    for scale in (1, 2, 3):
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        pixmap.setDevicePixelRatio(scale)
        icon.addPixmap(pixmap)
    return icon


@lru_cache(maxsize=128)
def sky_atlas_object_type_pixmap(icon_key: str, color: str, size: int = 18, scale: int = 2) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(sky_atlas_object_type_svg(icon_key, color).encode("ascii")))
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


class _FilterCheckBox(QCheckBox):
    """Crisp dark-atlas checkbox with vector checkmark and indeterminate dash."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(18, 18)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        state = self.checkState()
        hovered = self.underMouse()

        box = QRectF(1.5, 1.5, 15.0, 15.0)
        if state == Qt.CheckState.Checked:
            fill = QColor("#256272") if hovered else QColor("#1f5463")
            border = QColor("#8fe0d8") if hovered else QColor("#6ec5bd")
        elif state == Qt.CheckState.PartiallyChecked:
            fill = QColor("#205262") if hovered else QColor("#1a4554")
            border = QColor("#8fe0d8") if hovered else QColor("#6ec5bd")
        else:
            fill = QColor("#18283c") if hovered else QColor("#111d2c")
            border = QColor("#7dc5d4") if hovered else QColor("#4d667e")

        painter.setPen(QPen(border, 1.25))
        painter.setBrush(fill)
        painter.drawRoundedRect(box, 3.5, 3.5)

        if state == Qt.CheckState.Checked:
            pen = QPen(QColor("#eefbfd"), 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            path = QPainterPath()
            path.moveTo(5.0, 9.3)
            path.lineTo(7.8, 12.1)
            path.lineTo(13.2, 6.2)
            painter.drawPath(path)
        elif state == Qt.CheckState.PartiallyChecked:
            pen = QPen(QColor("#dcf9f6"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(5.2, 9.0), QPointF(12.8, 9.0))
        painter.end()


class _GroupCheckBox(_FilterCheckBox):
    """Tri-state indicator that toggles cleanly between Checked and Unchecked on user clicks."""

    def nextCheckState(self) -> None:
        if self.checkState() == Qt.CheckState.Checked:
            self.setCheckState(Qt.CheckState.Unchecked)
        else:
            self.setCheckState(Qt.CheckState.Checked)


class _ClickableLabel(QLabel):
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _format_count(value: int) -> str:
    if value >= 10_000:
        return f"{value / 1000.0:.1f}k"
    return f"{value:,}"


class SkyAtlasObjectFilterPanel(QWidget):
    """Interactive categorized object filter panel hosted off the Sky Atlas right toolbar."""

    filterChanged = Signal(object)  # frozenset[str] of enabled subtype keys
    imagedOnlyChanged = Signal(bool)
    layoutSizeChanged = Signal()

    _DEFAULT_EXPANDED_GROUPS: frozenset[str] = frozenset({"galaxies", "nebulae"})

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("skyViewPopupCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(ATLAS_SETTINGS_STYLE + _PANEL_EXTRA_STYLE)
        self.setMinimumWidth(444)
        self.setMaximumWidth(468)

        self._enabled_subtypes: set[str] = set(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS)
        self._subtype_counts: dict[str, int] = {key: 0 for key in ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS}
        self._imaged_only: bool = False
        self._imaged_count: int | None = None
        self._syncing = False

        self._group_checkboxes: dict[str, _GroupCheckBox] = {}
        self._group_expand_buttons: dict[str, QToolButton] = {}
        self._group_subtype_containers: dict[str, QWidget] = {}
        self._group_count_labels: dict[str, QLabel] = {}
        self._group_only_buttons: dict[str, QToolButton] = {}
        self._subtype_checkboxes: dict[str, QCheckBox] = {}
        self._subtype_count_labels: dict[str, QLabel] = {}
        self._subtype_only_buttons: dict[str, QToolButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        header_row.addWidget(panel_heading("Objects", title=True))
        header_row.addStretch(1)
        self._summary_pill = QLabel("All objects", self)
        self._summary_pill.setObjectName("skyObjectsSummaryPill")
        header_row.addWidget(self._summary_pill)
        outer.addLayout(header_row)

        subtitle = QLabel("Filter object markers and labels shown on the sky.", self)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #9bb3c8; font-size: 11px;")
        outer.addWidget(subtitle)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.show_all_button = QPushButton("Show all", self)
        self.show_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.show_all_button.clicked.connect(self.enable_all)
        self.hide_all_button = QPushButton("Hide all", self)
        self.hide_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hide_all_button.clicked.connect(self.disable_all)
        self.expand_toggle_button = QPushButton("Expand all", self)
        self.expand_toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_toggle_button.clicked.connect(self._toggle_expand_all)
        action_row.addWidget(self.show_all_button)
        action_row.addWidget(self.hide_all_button)
        action_row.addStretch(1)
        action_row.addWidget(self.expand_toggle_button)
        outer.addLayout(action_row)

        quick_row = QHBoxLayout()
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(6)
        self.imaged_only_button = QPushButton("Imaged only", self)
        self.imaged_only_button.setObjectName("skyObjectsQuickChip")
        self.imaged_only_button.setProperty("chipKind", "imaged")
        self.imaged_only_button.setCheckable(True)
        self.imaged_only_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.imaged_only_button.setToolTip(
            "Show markers and labels only for deep-sky objects with bundled Sky Atlas photography"
        )
        self.imaged_only_button.setAccessibleName("Imaged only")
        self.imaged_only_button.toggled.connect(self._handle_imaged_only_toggled)

        self.hide_unverified_button = QPushButton("Hide unverified", self)
        self.hide_unverified_button.setObjectName("skyObjectsQuickChip")
        self.hide_unverified_button.setProperty("chipKind", "unverified")
        self.hide_unverified_button.setCheckable(True)
        self.hide_unverified_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hide_unverified_button.setToolTip(
            "Hide unverified or historical catalog entries (toggles Other / Unclassified)"
        )
        self.hide_unverified_button.setAccessibleName("Hide unverified")
        self.hide_unverified_button.toggled.connect(self._handle_hide_unverified_toggled)

        quick_row.addWidget(self.imaged_only_button)
        quick_row.addWidget(self.hide_unverified_button)
        quick_row.addStretch(1)
        outer.addLayout(quick_row)

        self._scroll = QScrollArea(self)
        self._scroll.setObjectName("skyObjectsFilterScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._scroll_content = QWidget(self._scroll)
        self._scroll_content.setObjectName("skyObjectsFilterScrollContent")
        self._groups_layout = QVBoxLayout(self._scroll_content)
        self._groups_layout.setContentsMargins(0, 0, 16, 0)
        self._groups_layout.setSpacing(6)

        for group in SKY_ATLAS_OBJECT_GROUPS:
            self._groups_layout.addWidget(self._build_group_card(group))
        self._groups_layout.addStretch(1)

        self._scroll.setWidget(self._scroll_content)
        outer.addWidget(self._scroll, 1)

        footer = QLabel(
            "Starfield dots, Milky Way, and photographic textures stay visible while filtering labels and markers.",
            self,
        )
        footer.setWordWrap(True)
        footer.setStyleSheet("color: #7d96b0; font-size: 10.5px;")
        outer.addWidget(footer)

        self._sync_ui_from_state()
        self._sync_expand_toggle_label()
        self._update_scroll_height()

    def _build_group_card(self, group: SkyAtlasObjectGroup) -> QFrame:
        card = QFrame(self._scroll_content)
        card.setObjectName("skyObjectsGroupCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        if group.has_expandable_subtypes:
            expand_btn = QToolButton(card)
            expand_btn.setObjectName("skyObjectsExpandBtn")
            expand_btn.setFixedSize(18, 18)
            expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            expanded = group.key in self._DEFAULT_EXPANDED_GROUPS
            expand_btn.setText("▾" if expanded else "▸")
            expand_btn.setToolTip(f"Show or hide {group.label.lower()} subtypes")
            expand_btn.clicked.connect(lambda _checked=False, k=group.key: self.toggle_group_expanded(k))
            self._group_expand_buttons[group.key] = expand_btn
            header.addWidget(expand_btn)
        else:
            spacer = QWidget(card)
            spacer.setFixedSize(18, 18)
            header.addWidget(spacer)

        checkbox = _GroupCheckBox(card)
        checkbox.setObjectName("skyObjectsCheckbox")
        checkbox.setTristate(True)
        checkbox.setCheckState(Qt.CheckState.Checked)
        checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        checkbox.setToolTip(group.description)
        checkbox.setAccessibleName(f"Show {group.label}")
        checkbox.clicked.connect(lambda _checked=False, k=group.key: self._handle_group_checkbox_clicked(k))
        self._group_checkboxes[group.key] = checkbox
        header.addWidget(checkbox)

        icon_label = QLabel(card)
        icon_label.setPixmap(sky_atlas_object_type_pixmap(group.icon_key, group.color, size=18))
        icon_label.setFixedSize(18, 18)
        icon_label.setToolTip(group.description)
        header.addWidget(icon_label)

        title = _ClickableLabel(group.label, card)
        title.setObjectName("skyObjectsGroupTitle")
        title.setToolTip(group.description)
        title.setCursor(Qt.CursorShape.PointingHandCursor)
        if group.has_expandable_subtypes:
            title.clicked.connect(lambda k=group.key: self.toggle_group_expanded(k))
        else:
            title.clicked.connect(lambda k=group.key: self._toggle_single_group(k))
        header.addWidget(title, 1)

        count_label = QLabel("", card)
        count_label.setObjectName("skyObjectsCountLabel")
        count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._group_count_labels[group.key] = count_label
        header.addWidget(count_label)

        only_btn = QToolButton(card)
        only_btn.setObjectName("skyObjectsOnlyBtn")
        only_btn.setText("Only")
        only_btn.setFixedWidth(40)
        only_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        only_btn.setToolTip(f"Show only {group.label}")
        only_btn.setAccessibleName(f"Show only {group.label}")
        only_btn.clicked.connect(lambda _checked=False, k=group.key: self.select_only_group(k))
        self._group_only_buttons[group.key] = only_btn
        header.addWidget(only_btn)

        card_layout.addLayout(header)

        if group.has_expandable_subtypes:
            sub_container = QWidget(card)
            sub_outer = QHBoxLayout(sub_container)
            sub_outer.setContentsMargins(12, 2, 0, 2)
            sub_outer.setSpacing(7)

            guide = QFrame(sub_container)
            guide.setFixedWidth(2)
            guide.setStyleSheet(f"background: {group.color}; border: none; border-radius: 1px;")
            guide.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            sub_outer.addWidget(guide)

            sub_col = QVBoxLayout()
            sub_col.setContentsMargins(0, 0, 0, 0)
            sub_col.setSpacing(3)
            for subtype in group.subtypes:
                sub_col.addLayout(self._build_subtype_row(sub_container, subtype))
            sub_outer.addLayout(sub_col, 1)

            sub_container.setVisible(group.key in self._DEFAULT_EXPANDED_GROUPS)
            self._group_subtype_containers[group.key] = sub_container
            card_layout.addWidget(sub_container)
        else:
            # Map the single leaf subtype directly to the group's checkbox for uniform API access
            only_subtype = group.subtypes[0]
            self._subtype_checkboxes[only_subtype.key] = checkbox
            self._subtype_count_labels[only_subtype.key] = count_label
            self._subtype_only_buttons[only_subtype.key] = only_btn

        return card

    def _build_subtype_row(self, parent: QWidget, subtype: SkyAtlasObjectSubtype) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 1, 0, 1)
        row.setSpacing(6)

        checkbox = _FilterCheckBox(parent)
        checkbox.setObjectName("skyObjectsCheckbox")
        checkbox.setChecked(True)
        checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        checkbox.setToolTip(subtype.description)
        checkbox.setAccessibleName(f"Show {subtype.label}")
        checkbox.toggled.connect(lambda checked, k=subtype.key: self._handle_subtype_toggled(k, checked))
        self._subtype_checkboxes[subtype.key] = checkbox
        row.addWidget(checkbox)

        icon_label = QLabel(parent)
        icon_label.setPixmap(sky_atlas_object_type_pixmap(subtype.icon_key, subtype.color, size=16))
        icon_label.setFixedSize(16, 16)
        icon_label.setToolTip(subtype.description)
        row.addWidget(icon_label)

        title = _ClickableLabel(subtype.label, parent)
        title.setObjectName("skyObjectsSubtypeTitle")
        title.setToolTip(subtype.description)
        title.setCursor(Qt.CursorShape.PointingHandCursor)
        title.clicked.connect(checkbox.toggle)
        row.addWidget(title, 1)

        count_label = QLabel("", parent)
        count_label.setObjectName("skyObjectsCountLabel")
        count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._subtype_count_labels[subtype.key] = count_label
        row.addWidget(count_label)

        only_btn = QToolButton(parent)
        only_btn.setObjectName("skyObjectsOnlyBtn")
        only_btn.setText("Only")
        only_btn.setFixedWidth(40)
        only_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        only_btn.setToolTip(f"Show only {subtype.label}")
        only_btn.setAccessibleName(f"Show only {subtype.label}")
        only_btn.clicked.connect(lambda _checked=False, k=subtype.key: self.select_only_subtype(k))
        self._subtype_only_buttons[subtype.key] = only_btn
        row.addWidget(only_btn)

        return row

    def enabled_subtypes(self) -> frozenset[str]:
        return frozenset(self._enabled_subtypes)

    def set_enabled_subtypes(self, enabled_subtypes: frozenset[str] | set[str] | tuple[str, ...] | None, *, emit: bool = False) -> None:
        normalized = set(normalize_enabled_object_subtypes(enabled_subtypes))
        if normalized == self._enabled_subtypes:
            self._sync_ui_from_state()
            return
        self._enabled_subtypes = normalized
        self._sync_ui_from_state()
        if emit:
            self.filterChanged.emit(frozenset(self._enabled_subtypes))

    def set_object_counts(self, counts: Mapping[str, int]) -> None:
        self._subtype_counts = {
            key: max(0, int(counts.get(key, 0)))
            for key in ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
        }
        self._refresh_count_labels()

    def imaged_only(self) -> bool:
        return self._imaged_only

    def set_imaged_only(self, enabled: bool, *, emit: bool = False) -> None:
        target = bool(enabled)
        if target == self._imaged_only:
            self._sync_ui_from_state()
            return
        self._imaged_only = target
        self._sync_ui_from_state()
        if emit:
            self.imagedOnlyChanged.emit(self._imaged_only)

    def set_imaged_count(self, count: int) -> None:
        self._imaged_count = max(0, int(count))
        self._refresh_quick_filter_labels()

    def enable_all(self) -> None:
        was_imaged_only = self._imaged_only
        if was_imaged_only:
            self._imaged_only = False
        subtypes_changed = self._enabled_subtypes != ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS
        if subtypes_changed:
            self._enabled_subtypes = set(ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS)
        self._sync_ui_from_state()
        if subtypes_changed:
            self.filterChanged.emit(frozenset(self._enabled_subtypes))
        if was_imaged_only:
            self.imagedOnlyChanged.emit(False)

    def disable_all(self) -> None:
        self._apply_enabled_subtypes(frozenset())

    def select_only_group(self, group_key: str) -> None:
        group = SKY_ATLAS_OBJECT_GROUP_BY_KEY.get(group_key)
        if group is None:
            return
        self._apply_enabled_subtypes(frozenset(group.subtype_keys))

    def select_only_subtype(self, subtype_key: str) -> None:
        if subtype_key not in ALL_SKY_ATLAS_OBJECT_SUBTYPE_KEYS:
            return
        self._apply_enabled_subtypes(frozenset((subtype_key,)))

    def is_group_expanded(self, group_key: str) -> bool:
        container = self._group_subtype_containers.get(group_key)
        return False if container is None else not container.isHidden()

    def set_group_expanded(self, group_key: str, expanded: bool) -> None:
        container = self._group_subtype_containers.get(group_key)
        btn = self._group_expand_buttons.get(group_key)
        if container is None or btn is None:
            return
        container.setVisible(bool(expanded))
        btn.setText("▾" if expanded else "▸")
        self._sync_expand_toggle_label()
        self._update_scroll_height()
        self.layoutSizeChanged.emit()

    def toggle_group_expanded(self, group_key: str) -> None:
        self.set_group_expanded(group_key, not self.is_group_expanded(group_key))

    def _toggle_expand_all(self) -> None:
        all_expanded = all(
            not container.isHidden() for container in self._group_subtype_containers.values()
        )
        target = not all_expanded
        for group_key, container in self._group_subtype_containers.items():
            container.setVisible(target)
            btn = self._group_expand_buttons.get(group_key)
            if btn is not None:
                btn.setText("▾" if target else "▸")
        self._sync_expand_toggle_label()
        self._update_scroll_height()
        self.layoutSizeChanged.emit()

    def _sync_expand_toggle_label(self) -> None:
        all_expanded = all(
            not container.isHidden() for container in self._group_subtype_containers.values()
        )
        self.expand_toggle_button.setText("Collapse all" if all_expanded else "Expand all")

    def _update_scroll_height(self) -> None:
        self._scroll_content.adjustSize()
        content_h = self._scroll_content.sizeHint().height()
        # Keep the panel comfortably within an 800px window height while avoiding unnecessary scrollbars.
        target_h = max(200, min(400, content_h + 6))
        self._scroll.setFixedHeight(target_h)
        self.setMinimumHeight(0)
        self.adjustSize()

    def _toggle_single_group(self, group_key: str) -> None:
        cb = self._group_checkboxes.get(group_key)
        if cb is not None:
            cb.click()

    def _handle_group_checkbox_clicked(self, group_key: str) -> None:
        if self._syncing:
            return
        group = SKY_ATLAS_OBJECT_GROUP_BY_KEY.get(group_key)
        cb = self._group_checkboxes.get(group_key)
        if group is None or cb is None:
            return
        next_enabled = set(self._enabled_subtypes)
        if cb.checkState() == Qt.CheckState.Checked:
            next_enabled.update(group.subtype_keys)
        else:
            next_enabled.difference_update(group.subtype_keys)
        self._apply_enabled_subtypes(frozenset(next_enabled))

    def _handle_subtype_toggled(self, subtype_key: str, checked: bool) -> None:
        if self._syncing:
            return
        next_enabled = set(self._enabled_subtypes)
        if checked:
            next_enabled.add(subtype_key)
        else:
            next_enabled.discard(subtype_key)
        self._apply_enabled_subtypes(frozenset(next_enabled))

    def _handle_imaged_only_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.set_imaged_only(bool(checked), emit=True)

    def _handle_hide_unverified_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        next_enabled = set(self._enabled_subtypes)
        if checked:
            next_enabled.discard("other_unclassified")
        else:
            next_enabled.add("other_unclassified")
        self._apply_enabled_subtypes(frozenset(next_enabled))

    def _apply_enabled_subtypes(self, enabled: frozenset[str]) -> None:
        if enabled == self._enabled_subtypes:
            self._sync_ui_from_state()
            return
        self._enabled_subtypes = set(enabled)
        self._sync_ui_from_state()
        self.filterChanged.emit(frozenset(self._enabled_subtypes))

    def _refresh_quick_filter_labels(self) -> None:
        if self._imaged_count is None:
            self.imaged_only_button.setText("Imaged only")
        else:
            self.imaged_only_button.setText(f"Imaged only ({_format_count(self._imaged_count)})")

    def _sync_ui_from_state(self) -> None:
        self._syncing = True
        try:
            for group in SKY_ATLAS_OBJECT_GROUPS:
                selected_count = sum(1 for key in group.subtype_keys if key in self._enabled_subtypes)
                total_count = len(group.subtype_keys)
                group_cb = self._group_checkboxes[group.key]
                group_cb.blockSignals(True)
                if selected_count == 0:
                    group_cb.setCheckState(Qt.CheckState.Unchecked)
                elif selected_count == total_count:
                    group_cb.setCheckState(Qt.CheckState.Checked)
                else:
                    group_cb.setCheckState(Qt.CheckState.PartiallyChecked)
                group_cb.blockSignals(False)

                if group.has_expandable_subtypes:
                    for sub in group.subtypes:
                        sub_cb = self._subtype_checkboxes[sub.key]
                        sub_cb.blockSignals(True)
                        sub_cb.setChecked(sub.key in self._enabled_subtypes)
                        sub_cb.blockSignals(False)

            self.imaged_only_button.blockSignals(True)
            self.imaged_only_button.setChecked(self._imaged_only)
            self.imaged_only_button.blockSignals(False)

            self.hide_unverified_button.blockSignals(True)
            self.hide_unverified_button.setChecked("other_unclassified" not in self._enabled_subtypes)
            self.hide_unverified_button.blockSignals(False)
        finally:
            self._syncing = False

        enabled_frozen = frozenset(self._enabled_subtypes)
        filtered = is_object_filter_active(enabled_frozen, imaged_only=self._imaged_only)
        self._summary_pill.setText(sky_atlas_object_filter_summary(enabled_frozen, imaged_only=self._imaged_only))
        self._summary_pill.setProperty("filtered", filtered)
        self._summary_pill.style().unpolish(self._summary_pill)
        self._summary_pill.style().polish(self._summary_pill)
        self._summary_pill.update()

        self.show_all_button.setEnabled(filtered)
        self.hide_all_button.setEnabled(bool(enabled_frozen))
        self._refresh_quick_filter_labels()
        self._refresh_count_labels()

    def _refresh_count_labels(self) -> None:
        for group in SKY_ATLAS_OBJECT_GROUPS:
            total_objects = sum(self._subtype_counts.get(k, 0) for k in group.subtype_keys)
            selected_subtypes = sum(1 for k in group.subtype_keys if k in self._enabled_subtypes)
            group_label = self._group_count_labels[group.key]
            if group.has_expandable_subtypes and 0 < selected_subtypes < len(group.subtype_keys):
                active_objects = sum(
                    self._subtype_counts.get(k, 0) for k in group.subtype_keys if k in self._enabled_subtypes
                )
                group_label.setText(f"{selected_subtypes}/{len(group.subtype_keys)} · {_format_count(active_objects)}")
            else:
                group_label.setText(_format_count(total_objects))
            is_empty = total_objects == 0
            if group_label.property("empty") != is_empty:
                group_label.setProperty("empty", is_empty)
                group_label.style().unpolish(group_label)
                group_label.style().polish(group_label)

            if group.has_expandable_subtypes:
                for sub in group.subtypes:
                    count = self._subtype_counts.get(sub.key, 0)
                    sub_label = self._subtype_count_labels[sub.key]
                    sub_label.setText(_format_count(count))
                    sub_empty = count == 0
                    if sub_label.property("empty") != sub_empty:
                        sub_label.setProperty("empty", sub_empty)
                        sub_label.style().unpolish(sub_label)
                        sub_label.style().polish(sub_label)
