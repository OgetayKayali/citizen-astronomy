from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPointF,
    QRunnable,
    QRectF,
    QEvent,
    QSize,
    QThreadPool,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QImageReader,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from photometry_app.app_metadata import application_root_path
from photometry_app.ui.launcher_navigation import (
    DeckActivity, LauncherNavigation, ResearchActivity, _CONTENT_MAX_WIDTH, launcher_content_width, launcher_icon,
)
from photometry_app.core.deck_summary import deck_has_library, load_deck_summary
from photometry_app.core.models import AppMode

ModeLauncherTier = Literal["science", "explore"]

SCIENCE_WORKFLOW_LABEL = "Detect & Measure"
VISUALIZATIONS_TOOLS_LABEL = "Explore & Process"
SIMULATIONS_LABEL = "Interactive Simulations"
EXPLORE_LEARN_LABEL = VISUALIZATIONS_TOOLS_LABEL

_PAGE_MARGIN_TOP = 20
_PAGE_MARGIN_BOTTOM = 20
_HEADER_SECTION_GAP = 16
_SECTION_HEADING_GAP = 10
_SECTION_VERTICAL_GAP = 20

_CARD_GAP = 16
_CARD_RADIUS = 10.0
_CARD_INSET = 1.0
_HOVER_ANIMATION_MS = 180
_INFO_PAD_X = 16
_INFO_PAD_TOP = 10
_INFO_PAD_BOTTOM = 10
_TITLE_GAP = 4
_CHEVRON_SLOT = 18

_SCIENCE_MIN_CARD = 240
_EXPLORE_MIN_CARD = 172
_SCIENCE_ASPECT = 16.0 / 9.0
_EXPLORE_ASPECT = 3.0 / 2.0
_SCIENCE_IMAGE_MAX = 420
_EXPLORE_IMAGE_MAX = 280
_SCIENCE_IMAGE_MIN = 98
_EXPLORE_IMAGE_MIN = 76

_PREVIEW_MAX_EDGE = 1280
_DEFAULT_THEME_ACCENT = "#3d8bfd"

_COLOR_BG_TOP = QColor("#0e1725")
_COLOR_BG_MID = QColor("#0b1220")
_COLOR_BG_BOTTOM = QColor("#090e18")
_COLOR_CARD = QColor("#0c1320")
_COLOR_TEXT = QColor("#f3f5f8")
_COLOR_TEXT_SECONDARY = QColor("#b2bed1")
_COLOR_TEXT_MUTED = QColor("#aeb8c4")
_COLOR_HEADING = QColor("#e6ebf2")
_SCIENCE_ACCENT = "#ffb565"
_EXPLORE_ACCENT = "#75c6ff"
_SIMULATION_ACCENT = "#c1a2ff"

# These compositions have data or annotations near the edges. Fit the whole
# poster and extend its background into any unused space around the artwork.
_POSTER_BACKGROUNDS = {
    AppMode.DIFFERENTIAL_PHOTOMETRY: "#101825",
    AppMode.HR_DIAGRAM: "#0a1523",
    AppMode.DISTANCE_MAP: "#081524",
    AppMode.ASTROSTACK: "#060e1a",
    AppMode.BINARY_LIGHT_LAB: "#0e0f1c",
}
# Include the upper-right object labels when cropping a wide or tall card.
_POSTER_FOCUS = {
    AppMode.ASTEROID_COMET_DETECTION: (0.56, 0.44),
    AppMode.SKY_EXPLORER: (0.5, 0.40),
}


def simulation_grid_column_count(width: int, card_count: int) -> int:
    """Use the Explore card size so one Simulations card does not span the page."""

    return launcher_grid_column_count(width, tier="explore", card_count=max(int(card_count), 5))


def launcher_grid_column_count(width: int, *, tier: ModeLauncherTier, card_count: int = 3) -> int:
    """Choose a column count that keeps cards readable instead of squeezing them."""

    if card_count <= 1 or width <= 0:
        return 1
    if tier == "science":
        if card_count >= 3 and width >= _SCIENCE_MIN_CARD * 3 + _CARD_GAP * 2:
            return 3
        if card_count >= 2 and width >= _SCIENCE_MIN_CARD * 2 + _CARD_GAP:
            return min(2, card_count)
        return 1
    for columns, minimum in ((5, _EXPLORE_MIN_CARD), (3, _EXPLORE_MIN_CARD), (2, 168)):
        if card_count >= columns and width >= minimum * columns + _CARD_GAP * (columns - 1):
            return columns
    return 1


def image_band_height(width: int, *, tier: ModeLauncherTier) -> int:
    aspect = _SCIENCE_ASPECT if tier == "science" else _EXPLORE_ASPECT
    natural = width / aspect if aspect else float(width)
    cap = _SCIENCE_IMAGE_MAX if tier == "science" else _EXPLORE_IMAGE_MAX
    floor = _SCIENCE_IMAGE_MIN if tier == "science" else _EXPLORE_IMAGE_MIN
    return int(max(floor, min(cap, round(natural))))


def launcher_accent(theme_accent: str, section: str = _SCIENCE_ACCENT) -> QColor:
    """Preserve the section hue when blending in a custom theme."""
    theme = QColor(str(theme_accent).strip())
    if not theme.isValid() or theme.name().lower() == _DEFAULT_THEME_ACCENT:
        return QColor(section)
    return _mix_color(QColor(section), theme, 0.28)


def _build_background_star_field(count: int = 112) -> tuple[tuple[float, float, float, int], ...]:
    rng = random.Random(90817)
    stars: list[tuple[float, float, float, int]] = []
    for _ in range(count):
        stars.append(
            (
                rng.uniform(0.01, 0.99),
                rng.uniform(0.01, 0.99),
                rng.uniform(0.7, 1.7),
                rng.randint(48, 128),
            )
        )
    return tuple(stars)


_BACKGROUND_STARS: tuple[tuple[float, float, float, int], ...] = _build_background_star_field()


@dataclass(frozen=True, slots=True)
class ModeLauncherEntry:
    mode: AppMode
    title: str
    subtitle: str
    tier: ModeLauncherTier
    image_names: tuple[str, ...]
    gradient_top: str
    gradient_bottom: str
    dim_image: bool = False
    badge: str | None = None
    detail: str = ""
    crop_focus: tuple[float, float] = (0.5, 0.5)


SCIENCE_WORKFLOW_ENTRIES: tuple[ModeLauncherEntry, ...] = (
    ModeLauncherEntry(
        AppMode.DIFFERENTIAL_PHOTOMETRY,
        "Differential Photometry",
        "Measure stellar brightness and build light curves.",
        "science",
        image_names=("differential_photometry.jpg", "differential_photometry.png", "differential_photometry.webp"),
        gradient_top="#1a2744",
        gradient_bottom="#0d1528",
        detail="Compare a target star with nearby reference stars and build a light curve from your images.",
    ),
    ModeLauncherEntry(
        AppMode.ASTEROID_COMET_DETECTION,
        "Asteroid / Comet Detection",
        "Track moving objects across exposures.",
        "science",
        image_names=("asteroid.gif", "asteroid_comet_detection.png", "asteroid_comet_detection.jpg"),
        gradient_top="#1f2430",
        gradient_bottom="#10141d",
        detail="Find objects that move between frames and inspect the measured track in 3D.",
    ),
    ModeLauncherEntry(
        AppMode.TRANSIENT_FINDER,
        "Transient Finder",
        "Spot sources that appear or fade.",
        "science",
        image_names=("Transient.gif", "transient.gif", "transient_finder.png", "transient_finder.jpg"),
        gradient_top="#241a2e",
        gradient_bottom="#100a14",
        detail="Compare a sequence for sources that appear or fade, including supernova candidates.",
    ),
)

EXPLORE_LEARN_ENTRIES: tuple[ModeLauncherEntry, ...] = (
    ModeLauncherEntry(
        AppMode.SKY_VIEW,
        "Sky Atlas",
        "Navigate the all-sky map.",
        "explore",
        image_names=("sky_atlas.jpg", "sky_atlas.png", "sky_atlas.webp", "sky_view.png", "sky_view.jpg", "sky_view.webp"),
        gradient_top="#121f35",
        gradient_bottom="#070c16",
        detail="Pan a full-sky chart of stars, nebulae, and deep-sky catalogs.",
    ),
    ModeLauncherEntry(
        AppMode.SKY_EXPLORER,
        "Sky Explorer",
        "Identify objects in your images.",
        "explore",
        image_names=("Sky_Explorer.png", "sky_explorer.png", "sky_explorer.jpg", "sky_explorer.webp"),
        gradient_top="#30182a",
        gradient_bottom="#140b12",
        detail="Identify objects on a plate-solved frame and draw annotations you can export.",
    ),
    ModeLauncherEntry(
        AppMode.HR_DIAGRAM,
        "HR Diagram",
        "Compare stellar colors and brightness.",
        "explore",
        image_names=("hr_diagram.png", "hr_diagram.jpg", "hr_diagram.webp"),
        gradient_top="#172238",
        gradient_bottom="#0b111c",
        detail="Compare stellar color and luminosity to see the main sequence, clusters, and giants.",
    ),
    ModeLauncherEntry(
        AppMode.DISTANCE_MAP,
        "Distance Map",
        "Explore stellar positions in 3D.",
        "explore",
        image_names=("distance_map.png", "distance_map.jpg", "distance_map.webp"),
        gradient_top="#142238",
        gradient_bottom="#08111f",
        detail="Place catalog stars in three dimensions using published distances.",
        crop_focus=(0.5, 0.36),
    ),
    ModeLauncherEntry(
        AppMode.ASTROSTACK,
        "Deep Stack",
        "Align and combine exposures.",
        "explore",
        image_names=("astrostack.gif", "deep_stack.png", "deep_stack.jpg", "astrostack.png", "astrostack.jpg", "astrostack.webp"),
        gradient_top="#1a2438",
        gradient_bottom="#0a1018",
        detail="Align solved frames, combine them into a stack, and export the cumulative result as an animation.",
        crop_focus=(0.5, 0.62),
    ),
)

SIMULATION_ENTRIES: tuple[ModeLauncherEntry, ...] = (
    ModeLauncherEntry(
        AppMode.BLACK_HOLE,
        "Black Hole",
        "Trace light around a black hole.",
        "explore",
        image_names=("black_hole.jpg", "black_hole.png", "black_hole.webp"),
        gradient_top="#2a160f",
        gradient_bottom="#100804",
        detail="Orbit a Kerr or Schwarzschild black hole, watch its gas disk evolve against CAst's lensed Milky Way, and export movies.",
    ),
    ModeLauncherEntry(
        AppMode.GALAXY_MERGER,
        "Galaxy Merger",
        "Simulate two colliding galaxies.",
        "explore",
        image_names=("galaxy_merger.jpg", "galaxy_merger.png", "galaxy_merger.webp"),
        gradient_top="#1c1830",
        gradient_bottom="#090812",
        detail="Run an N-body encounter of two galaxies, scrub through the recording, and view it as starlight and dust, a density volume, or particles.",
    ),
    ModeLauncherEntry(
        AppMode.CLUSTER_FLOW,
        "Cluster Flow",
        "Model the flow of gas in clusters.",
        "explore",
        image_names=("cluster_flow.jpg", "cluster_flow.png", "cluster_flow.webp"),
        gradient_top="#0d2230",
        gradient_bottom="#050c12",
        detail="Watch gas fall along filaments, heat in outbursts, or grow from cosmological fluctuations, then bake a recording and export an MP4.",
    ),
    ModeLauncherEntry(
        AppMode.BINARY_LIGHT_LAB,
        "Binary Light Lab",
        "Simulate eclipses and light curves.",
        "explore",
        image_names=("binary_light_lab.jpg", "binary_light_lab.png"),
        gradient_top="#162637",
        gradient_bottom="#080d16",
        detail="Explore six detached binaries and 16 variable-star Library models, adjust their physics, record light curves, and export observations.",
    ),
    ModeLauncherEntry(
        AppMode.AURORA_MAGNETOSPHERE,
        "Aurora & Magnetosphere Lab",
        "See how solar wind affects Earth.",
        "explore",
        image_names=("aurora_magnetosphere.jpg",),
        gradient_top="#15364a",
        gradient_bottom="#080e1b",
        detail="CME Impact Mode: compare northward and southward IMF, follow a deterministic event timeline, and inspect an empirical magnetopause with schematic disturbed field lines.",
    ),
)

MODE_LAUNCHER_ENTRIES: tuple[ModeLauncherEntry, ...] = SCIENCE_WORKFLOW_ENTRIES + EXPLORE_LEARN_ENTRIES + SIMULATION_ENTRIES


def _resolve_mode_launcher_image(image_names: tuple[str, ...]) -> Path | None:
    assets_dir = application_root_path() / "assets" / "mode_launcher"
    if not assets_dir.is_dir():
        return None
    available_by_name = {path.name.casefold(): path for path in assets_dir.iterdir() if path.is_file()}
    for image_name in image_names:
        candidate = assets_dir / image_name
        if candidate.is_file():
            return candidate
        matched = available_by_name.get(image_name.casefold())
        if matched is not None:
            return matched
    return None


def _bounded_image_size(size: QSize, max_edge: int) -> QSize:
    if not size.isValid() or max(size.width(), size.height()) <= max_edge:
        return size
    bounded = QSize(size)
    bounded.scale(max_edge, max_edge, Qt.AspectRatioMode.KeepAspectRatio)
    return bounded


class _PreviewSignals(QObject):
    ready = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.cancelled = False

    def publish(self, mode: AppMode, image: QImage) -> None:
        if not self.cancelled:
            try:
                self.ready.emit(mode, image)
            except RuntimeError:
                # QApplication can destroy the signal source during the final read.
                self.cancelled = True


class _PreviewLoader(QRunnable):
    """Read local images off the GUI thread. Never pass widgets or pixmaps to the pool."""

    def __init__(self, signals: _PreviewSignals, paths: dict[AppMode, Path]):
        super().__init__()
        self.signals = signals
        self.paths = paths

    def run(self) -> None:
        for mode, path in self.paths.items():
            if self.signals.cancelled:
                return
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            size = reader.size()
            scaled = _bounded_image_size(size, _PREVIEW_MAX_EDGE)
            if scaled.isValid() and scaled != size:
                reader.setScaledSize(scaled)
            image = reader.read()
            if not image.isNull():
                self.signals.publish(mode, image)


def _cover_source_rect(source: QPixmap, target_w: int, target_h: int, focus: tuple[float, float]) -> QRectF:
    sw = float(source.width())
    sh = float(source.height())
    if sw <= 0.0 or sh <= 0.0 or target_w <= 0 or target_h <= 0:
        return QRectF()
    target_aspect = target_w / float(target_h)
    source_aspect = sw / sh
    if source_aspect > target_aspect:
        crop_h = sh
        crop_w = sh * target_aspect
    else:
        crop_w = sw
        crop_h = sw / target_aspect
    focus_x = min(1.0, max(0.0, float(focus[0])))
    focus_y = min(1.0, max(0.0, float(focus[1])))
    left = min(max(0.0, focus_x * sw - crop_w / 2.0), max(0.0, sw - crop_w))
    top = min(max(0.0, focus_y * sh - crop_h / 2.0), max(0.0, sh - crop_h))
    return QRectF(left, top, crop_w, crop_h)


def _draw_cover_pixmap(painter: QPainter, pixmap: QPixmap, target_rect: QRectF) -> None:
    if pixmap.isNull():
        return
    scaled = pixmap.scaled(
        target_rect.size().toSize(),
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    offset_x = target_rect.left() + (target_rect.width() - scaled.width()) / 2.0
    offset_y = target_rect.top() + (target_rect.height() - scaled.height()) / 2.0
    painter.drawPixmap(int(offset_x), int(offset_y), scaled)


def _mix_color(start: QColor, end: QColor, amount: float) -> QColor:
    blend = max(0.0, min(1.0, amount))
    return QColor(
        int(start.red() + (end.red() - start.red()) * blend),
        int(start.green() + (end.green() - start.green()) * blend),
        int(start.blue() + (end.blue() - start.blue()) * blend),
        int(start.alpha() + (end.alpha() - start.alpha()) * blend),
    )


def _paint_corner_orbits(painter: QPainter, rect: QRectF) -> None:
    painter.save()
    painter.setBrush(Qt.BrushStyle.NoBrush)
    focus = QPointF(rect.left() + rect.width() * 0.04, rect.bottom() - rect.height() * 0.02)
    radii = (rect.width() * 0.16, rect.width() * 0.26, rect.width() * 0.37)
    for index, radius in enumerate(radii):
        pen = QPen(QColor(168, 186, 206, 64 - index * 12))
        pen.setWidthF(1.15)
        painter.setPen(pen)
        arc = QRectF(focus.x() - radius, focus.y() - radius * 0.38, radius * 2.0, radius * 0.76)
        painter.drawArc(arc, 18 * 16, 68 * 16)

    glow = QRadialGradient(focus, 86.0)
    glow.setColorAt(0.0, QColor(201, 149, 106, 34))
    glow.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(glow)
    painter.drawEllipse(focus, 72.0, 36.0)

    body_center = QPointF(focus.x() + radii[1] * 0.62, focus.y() - radii[1] * 0.16)
    painter.setBrush(QColor(196, 208, 222, 78))
    painter.drawEllipse(body_center, 6.5, 6.5)

    far = QPointF(rect.right() - rect.width() * 0.02, rect.top() + rect.height() * 0.08)
    far_radius = rect.width() * 0.22
    pen = QPen(QColor(168, 186, 206, 46))
    pen.setWidthF(1.0)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    far_arc = QRectF(far.x() - far_radius, far.y() - far_radius * 0.36, far_radius * 2.0, far_radius * 0.72)
    painter.drawArc(far_arc, 200 * 16, 62 * 16)
    painter.restore()


def _paint_launcher_background(painter: QPainter, rect: QRectF) -> None:
    base = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    base.setColorAt(0.0, _COLOR_BG_TOP)
    base.setColorAt(0.55, _COLOR_BG_MID)
    base.setColorAt(1.0, _COLOR_BG_BOTTOM)
    painter.fillRect(rect, base)

    _paint_corner_orbits(painter, rect)

    painter.setPen(Qt.PenStyle.NoPen)
    for x_frac, y_frac, size, alpha in _BACKGROUND_STARS:
        color = QColor(214, 224, 236, alpha)
        painter.setBrush(color)
        center = QPointF(rect.left() + rect.width() * x_frac, rect.top() + rect.height() * y_frac)
        painter.drawEllipse(center, size, size)

    vignette = QRadialGradient(rect.center(), max(rect.width(), rect.height()) * 0.72)
    vignette.setColorAt(0.0, QColor(0, 0, 0, 0))
    vignette.setColorAt(0.72, QColor(0, 0, 0, 18))
    vignette.setColorAt(1.0, QColor(0, 0, 0, 72))
    painter.fillRect(rect, vignette)


def _column_widths(total: int, columns: int) -> list[int]:
    if columns <= 0:
        return []
    inner = max(columns, total - _CARD_GAP * (columns - 1))
    base = inner // columns
    extra = inner - base * columns
    return [base + (1 if index < extra else 0) for index in range(columns)]


def _px_font(base: QFont, pixel_size: int, weight: QFont.Weight) -> QFont:
    font = QFont(base)
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.0)
    return font


class _SectionHeading(QWidget):
    def __init__(self, text: str, object_name: str, icon: str, color: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName(object_name + "Row")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        mark = QLabel()
        mark.setPixmap(launcher_icon(icon, color).pixmap(21, 21))
        self._label = QLabel(text, self)
        self._label.setObjectName(object_name)
        layout.addWidget(mark)
        layout.addWidget(self._label)
        rule = QWidget(self)
        rule.setFixedHeight(1)
        start = QColor(color)
        start.setAlphaF(0.38)
        rule.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            f"stop:0 {start.name(QColor.NameFormat.HexArgb)}, stop:1 transparent);"
        )
        layout.addSpacing(8)
        layout.addWidget(rule, 1)

    def set_font(self, font: QFont) -> None:  # noqa: A003
        self._label.setFont(font)
        super().setFont(font)


class ModeLauncherCard(QPushButton):
    def __init__(
        self,
        entry: ModeLauncherEntry,
        *,
        accent_color: str = _DEFAULT_THEME_ACCENT,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._entry = entry
        self._section_color = (
            _SCIENCE_ACCENT if entry.tier == "science"
            else _SIMULATION_ACCENT if entry in SIMULATION_ENTRIES
            else _EXPLORE_ACCENT
        )
        self._accent = launcher_accent(accent_color, self._section_color)
        self._hover_progress = 0.0
        self._hover_animation = QVariantAnimation(self)
        self._hover_animation.setDuration(_HOVER_ANIMATION_MS)
        self._hover_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_animation.valueChanged.connect(self._set_hover_progress)
        self._image_height = image_band_height(360 if entry.tier == "science" else 240, tier=entry.tier)
        self._footer_height = 76
        self._fast_cover = False
        self._cover = QPixmap()
        self._cover_key: tuple[int, int, bool] | None = None
        self._refine_timer = QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(110)
        self._refine_timer.timeout.connect(self._refine_cover)
        poster_name = Path(entry.image_names[0]).stem.lower() + ".png"
        poster = application_root_path() / "assets" / "mode_launcher" / "cards" / poster_name
        self._has_poster = poster.is_file()
        self._image_path = poster if self._has_poster else _resolve_mode_launcher_image(entry.image_names)
        self._master = QPixmap()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoDefault(False)
        self.setDefault(False)
        self.setFlat(True)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; margin: 0px; }")
        self.setAccessibleName(entry.title)
        self.setAccessibleDescription(entry.detail or entry.subtitle)

    @property
    def entry(self) -> ModeLauncherEntry:
        return self._entry

    def image_band_height(self) -> int:
        return self._image_height

    def footer_band_height(self) -> int:
        return self._footer_height

    def set_accent_color(self, accent_color: str) -> None:
        self._accent = launcher_accent(accent_color, self._section_color)
        self.update()

    def set_preview(self, image: QImage) -> None:
        self._master = QPixmap.fromImage(image)
        self._cover_key = None
        self.update(self._image_rect().toAlignedRect())

    def set_band_heights(self, *, image_height: int, footer_height: int) -> None:
        image_height = max(1, int(image_height))
        footer_height = max(1, int(footer_height))
        if image_height == self._image_height and footer_height == self._footer_height:
            return
        self._image_height = image_height
        self._footer_height = footer_height
        self._cover_key = None
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        if event.size() != event.oldSize():
            self._fast_cover = True
            self._cover_key = None
            self._refine_timer.start()
        super().resizeEvent(event)

    def footer_height_for(self, width: int) -> int:
        text_width = max(48, int(width) - 2 * int(math.ceil(_CARD_INSET)) - 2 * _INFO_PAD_X)
        title_width = max(40, text_width - _CHEVRON_SLOT)
        title_rect = QFontMetrics(self._title_font(title_width)).boundingRect(
            0,
            0,
            title_width,
            10_000,
            int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            self._entry.title,
        )
        body_rect = QFontMetrics(self._body_font()).boundingRect(
            0,
            0,
            text_width,
            10_000,
            int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            self._entry.subtitle,
        )
        required = _INFO_PAD_TOP + title_rect.height() + _TITLE_GAP + body_rect.height() + _INFO_PAD_BOTTOM + 2
        return max(required, 78 if self._entry.tier == "science" else 72)

    def _title_font(self, width: int) -> QFont:
        size = 20 if self._entry.tier == "science" else 17
        font = _px_font(self.font(), size, QFont.Weight.DemiBold)
        if QFontMetrics(font).horizontalAdvance(self._entry.title) > width:
            font.setPixelSize(size - 1)
        return font

    def _body_font(self) -> QFont:
        return _px_font(self.font(), 14, QFont.Weight.Normal)

    def _refine_cover(self) -> None:
        self._fast_cover = False
        self._cover_key = None
        self.update()

    def _image_pixel_size(self) -> tuple[int, int, float]:
        rect = self._image_rect()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return max(1, round(rect.width() * dpr)), max(1, round(rect.height() * dpr)), dpr

    def _ensure_cover(self) -> QPixmap:
        target_w, target_h, dpr = self._image_pixel_size()
        key = (target_w, target_h, self._fast_cover)
        if key == self._cover_key and not self._cover.isNull():
            return self._cover
        source = self._master
        if source.isNull():
            return QPixmap()
        cover = QPixmap(target_w, target_h)
        backdrop = _POSTER_BACKGROUNDS.get(self._entry.mode) if self._has_poster else None
        cover.fill(QColor(backdrop) if backdrop else _COLOR_CARD)
        painter = QPainter(cover)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._fast_cover)
        target = QRectF(0, 0, target_w, target_h)
        if backdrop:
            # Smooth downsampling preserves fine error bars and individual stars.
            source = source.scaled(
                target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation if self._fast_cover else Qt.TransformationMode.SmoothTransformation,
            )
            target.setSize(source.size().toSizeF())
            target.moveCenter(QPointF(target_w / 2, target_h / 2))
            source_rect = QRectF(source.rect())
        else:
            focus = _POSTER_FOCUS.get(self._entry.mode, (0.5, 0.5)) if self._has_poster else self._entry.crop_focus
            source_rect = _cover_source_rect(source, target_w, target_h, focus)
        painter.drawPixmap(target, source, source_rect)
        painter.end()
        cover.setDevicePixelRatio(dpr)
        self._cover = cover
        self._cover_key = key
        return cover

    def _set_hover_progress(self, progress: float) -> None:
        self._hover_progress = progress
        self.update()

    def _animate_hover(self, target: float) -> None:
        self._hover_animation.stop()
        self._hover_animation.setStartValue(self._hover_progress)
        self._hover_animation.setEndValue(target)
        self._hover_animation.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().focusOutEvent(event)

    def _content_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(_CARD_INSET, _CARD_INSET, -_CARD_INSET, -_CARD_INSET)

    def _image_rect(self) -> QRectF:
        content = self._content_rect()
        return QRectF(content.left(), content.top(), content.width(), min(self._image_height, content.height()))

    def _footer_rect(self) -> QRectF:
        content = self._content_rect()
        image = self._image_rect()
        top = image.bottom()
        return QRectF(content.left(), top, content.width(), max(0.0, content.bottom() - top))

    def _paint_chevron(self, painter: QPainter, origin: QPointF, color: QColor) -> None:
        x = origin.x()
        y = origin.y()
        path = QPainterPath()
        path.moveTo(x, y - 4.0)
        path.lineTo(x + 5.0, y)
        path.lineTo(x, y + 4.0)
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        hover = self._hover_progress
        focused = self.hasFocus()
        content_rect = self._content_rect()
        if content_rect.width() <= 2.0 or content_rect.height() <= 2.0:
            painter.end()
            return
        card_path = QPainterPath()
        card_path.addRoundedRect(content_rect, _CARD_RADIUS, _CARD_RADIUS)
        image_rect = self._image_rect()
        footer_rect = self._footer_rect()

        painter.setClipPath(card_path)
        cover = self._ensure_cover()
        if not cover.isNull():
            painter.drawPixmap(image_rect, cover, QRectF(0, 0, cover.width(), cover.height()))
        else:
            gradient = QLinearGradient(image_rect.topLeft(), image_rect.bottomRight())
            gradient.setColorAt(0.0, QColor(self._entry.gradient_top))
            gradient.setColorAt(1.0, QColor(self._entry.gradient_bottom))
            painter.fillRect(image_rect, gradient)

        footer_color = _mix_color(_COLOR_CARD, self._accent, 0.075 + 0.07 * hover)
        # The HR poster's color-index labels sit just above the bottom edge.
        fade_fraction = 0.10 if self._has_poster and self._entry.mode == AppMode.HR_DIAGRAM else 0.22
        fade_height = min(35.0, image_rect.height() * fade_fraction)
        fade_rect = QRectF(image_rect.left(), footer_rect.top() - fade_height, image_rect.width(), fade_height)
        fade = QLinearGradient(fade_rect.topLeft(), fade_rect.bottomLeft())
        transparent = QColor(footer_color)
        transparent.setAlpha(0)
        fade.setColorAt(0, transparent)
        fade.setColorAt(1, footer_color)
        painter.fillRect(fade_rect, fade)
        footer = QLinearGradient(footer_rect.topLeft(), footer_rect.bottomLeft())
        footer.setColorAt(0, footer_color)
        footer.setColorAt(1, _mix_color(_COLOR_CARD, self._accent, 0.045 + 0.045 * hover))
        painter.fillRect(footer_rect, footer)
        painter.fillRect(QRectF(footer_rect.left(), footer_rect.top() + 16, 3, footer_rect.height() - 32), self._accent)

        text_left = footer_rect.left() + _INFO_PAD_X
        text_width = max(40.0, footer_rect.width() - _INFO_PAD_X * 2)
        title_width = max(32.0, text_width - _CHEVRON_SLOT)
        title_font = self._title_font(int(title_width))
        body_font = self._body_font()
        title_metrics = QFontMetrics(title_font)
        title_bound = title_metrics.boundingRect(
            0,
            0,
            int(title_width),
            10_000,
            int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            self._entry.title,
        )
        title_rect = QRectF(text_left, footer_rect.top() + _INFO_PAD_TOP + 2, title_width, title_bound.height())
        body_top = title_rect.bottom() + _TITLE_GAP
        body_rect = QRectF(text_left, body_top, text_width, max(0.0, footer_rect.bottom() - _INFO_PAD_BOTTOM - body_top))
        painter.setPen(_COLOR_TEXT)
        painter.setFont(title_font)
        painter.drawText(
            title_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            self._entry.title,
        )
        painter.setPen(_COLOR_TEXT_SECONDARY)
        painter.setFont(body_font)
        painter.drawText(
            body_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            self._entry.subtitle,
        )
        self._paint_chevron(
            painter,
            QPointF(footer_rect.right() - _INFO_PAD_X - 6.0 + 3.0 * hover, title_rect.center().y()),
            _mix_color(self._accent, _COLOR_TEXT, 0.4 * hover),
        )

        if self.isDown():
            painter.fillPath(card_path, QColor(0, 0, 0, 28))
        painter.setClipping(False)

        if focused:
            border_color = self._accent
            border_width = 2.0
        else:
            border_color = _mix_color(_COLOR_CARD, self._accent, 0.22 + 0.78 * hover)
            border_width = 1.0 + 0.35 * hover
        border_pen = QPen(border_color, border_width)
        border_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(card_path)
        painter.end()


class _LauncherCardGrid(QWidget):
    def __init__(
        self,
        cards: list[ModeLauncherCard],
        *,
        tier: ModeLauncherTier,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._cards = cards
        self._tier = tier
        self._columns = 0
        self._applying_sizes = False
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(_CARD_GAP)
        self._grid.setVerticalSpacing(_CARD_GAP)
        self._orphan_host: QWidget | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def sync_to_width(self, width: int, *, image_height: int | None = None, column_count: int | None = None) -> None:
        width = max(1, int(width))
        columns = column_count if column_count is not None else launcher_grid_column_count(width, tier=self._tier, card_count=len(self._cards))
        if columns != self._columns:
            self._rebuild(columns)
        self._apply_sizes(width, columns, image_height=image_height)

    def _clear_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(self)
        self._orphan_host = None

    def _rebuild(self, columns: int) -> None:
        self._clear_grid()
        self._columns = columns
        count = len(self._cards)
        if count == 3 and columns == 2:
            self._grid.addWidget(self._cards[0], 0, 0)
            self._grid.addWidget(self._cards[1], 0, 1)
            self._orphan_host = QWidget(self)
            orphan_layout = QHBoxLayout(self._orphan_host)
            orphan_layout.setContentsMargins(0, 0, 0, 0)
            orphan_layout.addStretch(1)
            orphan_layout.addWidget(self._cards[2], 0, Qt.AlignmentFlag.AlignHCenter)
            orphan_layout.addStretch(1)
            self._grid.addWidget(self._orphan_host, 1, 0, 1, 2)
            return
        for index, card in enumerate(self._cards):
            self._grid.addWidget(card, index // columns, index % columns)
        for column in range(columns):
            self._grid.setColumnStretch(column, 1 if column == columns - 1 and len(self._cards) < columns else 0)
        for card in self._cards:
            self._grid.setAlignment(card, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

    def _apply_sizes(self, width: int, columns: int, *, image_height: int | None = None) -> None:
        widths = _column_widths(width, columns)
        if not widths:
            return
        card_width = widths[0]
        footer_height = max(card.footer_height_for(card_width) for card in self._cards)
        if image_height is None:
            image_height = image_band_height(card_width, tier=self._tier)
        card_height = image_height + footer_height + 2 * int(math.ceil(_CARD_INSET))
        self._applying_sizes = True
        try:
            for card in self._cards:
                card.set_band_heights(image_height=image_height, footer_height=footer_height)
                card.setFixedSize(card_width, card_height)
            rows = math.ceil(len(self._cards) / columns)
            if len(self._cards) == 3 and columns == 2:
                rows = 2
            total_height = rows * card_height + max(0, rows - 1) * _CARD_GAP
            self.setFixedHeight(total_height)
        finally:
            self._applying_sizes = False


class ModeLauncherWidget(QWidget):
    mode_selected = Signal(AppMode)
    research_requested = Signal()
    settings_requested = Signal()
    view_run_requested = Signal()
    pause_requested = Signal()
    deck_requested = Signal(str)  # "overview", "briefing", or "add"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modeLauncher")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._accent_color = _DEFAULT_THEME_ACCENT
        self._accent = launcher_accent(self._accent_color)
        self._cards_by_mode: dict[AppMode, ModeLauncherCard] = {}
        self._previews: _PreviewSignals | None = None
        self._scroll_area: QScrollArea | None = None
        self._align_root: QWidget | None = None
        self._align_layout: QVBoxLayout | None = None
        self._content_column: QWidget | None = None
        self._syncing_width = False
        self._background = QPixmap()
        self._background_key: tuple[int, int, int] | None = None

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.navigation = LauncherNavigation()
        self.navigation.home.clicked.connect(self.show_home)
        self.navigation.research.clicked.connect(self.research_requested)
        self.navigation.deck.clicked.connect(lambda: self.deck_requested.emit("overview"))
        self.navigation.settings.clicked.connect(self.settings_requested)
        outer_layout.addWidget(self.navigation)
        self.pages = QStackedWidget()
        self.pages.setObjectName("launcherPages")
        outer_layout.addWidget(self.pages, 1)

        self._home_page = QWidget()
        self.pages.addWidget(self._home_page)
        home_layout = QVBoxLayout(self._home_page)
        home_layout.setContentsMargins(0, _HEADER_SECTION_GAP, 0, 0)
        home_layout.setSpacing(0)
        self.activity = ResearchActivity()
        self.activity.open_network.clicked.connect(self.research_requested)
        self.activity.pause.clicked.connect(self.pause_requested)
        self.activity.view.clicked.connect(self.view_run_requested)
        activity_row = QHBoxLayout()
        activity_row.setSpacing(0)
        activity_row.addStretch()
        self.deck_activity = DeckActivity()
        self.deck_activity.open_requested.connect(self.deck_requested)
        self._status_row = QWidget()
        self._status_row.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._status_layout = QHBoxLayout(self._status_row)
        self._status_layout.setContentsMargins(0, 0, 0, 0)
        self._status_layout.setSpacing(_CARD_GAP)
        self._status_layout.addWidget(self.activity, 1)
        self._status_layout.addWidget(self.deck_activity, 1)
        activity_row.addWidget(self._status_row, 1)
        activity_row.addStretch()
        home_layout.addLayout(activity_row)

        scroll = QScrollArea()
        self._scroll_area = scroll
        scroll.setObjectName("modeLauncherScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.viewport().setAutoFillBackground(False)
        scroll.viewport().installEventFilter(self)
        home_layout.addWidget(scroll, 1)

        align_root = QWidget()
        self._align_root = align_root
        align_root.setObjectName("modeLauncherAlignRoot")
        align_root.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        scroll.setWidget(align_root)

        align_layout = QVBoxLayout(align_root)
        self._align_layout = align_layout
        align_layout.setContentsMargins(0, _PAGE_MARGIN_TOP, 0, _PAGE_MARGIN_BOTTOM)
        align_layout.setSpacing(0)
        align_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

        column = QWidget(align_root)
        column.setObjectName("modeLauncherColumn")
        self._content_column = column
        column.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(0)

        science_cards = self._build_cards(SCIENCE_WORKFLOW_ENTRIES)
        explore_cards = self._build_cards(EXPLORE_LEARN_ENTRIES)
        simulation_cards = self._build_cards(SIMULATION_ENTRIES)
        self._science_heading = _SectionHeading(SCIENCE_WORKFLOW_LABEL, "modeLauncherSectionScience", "scope", _SCIENCE_ACCENT, column)
        self._explore_heading = _SectionHeading(VISUALIZATIONS_TOOLS_LABEL, "modeLauncherSectionExplore", "compass", _EXPLORE_ACCENT, column)
        self._simulation_heading = _SectionHeading(SIMULATIONS_LABEL, "modeLauncherSectionSimulations", "orbit", _SIMULATION_ACCENT, column)
        self._science_row = _LauncherCardGrid(science_cards, tier="science", parent=column)
        self._explore_row = _LauncherCardGrid(explore_cards, tier="explore", parent=column)
        self._simulation_row = _LauncherCardGrid(simulation_cards, tier="explore", parent=column)
        self._headings = (self._science_heading, self._explore_heading, self._simulation_heading)

        column_layout.addWidget(self._science_heading)
        column_layout.addSpacing(_SECTION_HEADING_GAP)
        column_layout.addWidget(self._science_row)
        column_layout.addSpacing(_SECTION_VERTICAL_GAP)
        column_layout.addWidget(self._explore_heading)
        column_layout.addSpacing(_SECTION_HEADING_GAP)
        column_layout.addWidget(self._explore_row)
        column_layout.addSpacing(_SECTION_VERTICAL_GAP)
        column_layout.addWidget(self._simulation_heading)
        column_layout.addSpacing(_SECTION_HEADING_GAP)
        column_layout.addWidget(self._simulation_row)

        align_layout.addWidget(column, 0, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        align_layout.addStretch(1)

        self._apply_chrome()
        self._sync_layout()
        QTimer.singleShot(0, self._sync_layout)

    def _build_cards(self, entries: tuple[ModeLauncherEntry, ...]) -> list[ModeLauncherCard]:
        cards: list[ModeLauncherCard] = []
        for entry in entries:
            card = ModeLauncherCard(entry, accent_color=self._accent_color, parent=self)
            card.clicked.connect(lambda checked=False, mode=entry.mode: self._emit_mode(mode))
            self._cards_by_mode[entry.mode] = card
            cards.append(card)
        return cards

    def set_accent_color(self, accent_color: str) -> None:
        normalized = str(accent_color).strip().lower()
        if normalized == self._accent_color:
            return
        self._accent_color = normalized
        self._accent = launcher_accent(normalized)
        for card in self._cards_by_mode.values():
            card.set_accent_color(normalized)
        self._apply_chrome()

    def show_home(self) -> None:
        self.navigation.home.setChecked(True)
        self.pages.setCurrentWidget(self._home_page)
        if self.isVisible():
            self._load_previews()

    def show_research(self, panel: QWidget) -> None:
        self._release_previews()
        if self.pages.indexOf(panel) < 0:
            self.pages.addWidget(panel)
        self.pages.setCurrentWidget(panel)
        self.navigation.research.setChecked(True)

    def sync_activity(self, worker, *, signed_in: bool) -> None:
        self.activity.sync(worker, signed_in=signed_in)
        # A running search has more to say than a finished archive.
        running = worker is not None and worker.run.active
        self._status_layout.setStretch(0, 3 if running else 1)
        self._status_layout.setStretch(1, 2 if running else 1)

    def sync_deck(self) -> None:
        summary = load_deck_summary()
        self.deck_activity.sync(summary, has_library=deck_has_library())
        self.navigation.deck.set_count(summary.waiting if summary is not None else 0)

    def clear_card_focus(self) -> None:
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        for card in self._cards_by_mode.values():
            card.clearFocus()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if (
            self._scroll_area is not None
            and watched is self._scroll_area.viewport()
            and event.type() == QEvent.Type.Resize
        ):
            self._sync_layout()
        return super().eventFilter(watched, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.sync_deck()
        QTimer.singleShot(0, self._sync_layout)
        if self.pages.currentWidget() is self._home_page:
            self._load_previews()

    def _load_previews(self) -> None:
        if self._previews is None:
            self._previews = _PreviewSignals()
            self._previews.ready.connect(self._preview_ready, Qt.ConnectionType.QueuedConnection)
            paths = {
                mode: card._image_path for mode, card in self._cards_by_mode.items()
                if card._image_path and card._master.isNull()
            }
            if paths:
                QThreadPool.globalInstance().start(_PreviewLoader(self._previews, paths))

    @Slot(object, object)
    def _preview_ready(self, mode, image) -> None:
        if self._previews is not None and self.sender() is self._previews:
            self._cards_by_mode[mode].set_preview(image)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._release_previews()
        super().hideEvent(event)

    def _release_previews(self) -> None:
        if self._previews is not None:
            self._previews.cancelled = True
            self._previews = None

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_layout()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        background = self._ensure_background()
        if not background.isNull():
            painter.drawPixmap(0, 0, background)
        painter.end()

    def _host_size(self) -> tuple[int, int]:
        header_height = self.navigation.height() + _HEADER_SECTION_GAP + self.activity.height()
        return self.width(), max(0, self.height() - header_height)

    def _chrome_height(self) -> int:
        science_height = self._science_heading.sizeHint().height()
        explore_height = self._explore_heading.sizeHint().height()
        simulation_height = self._simulation_heading.sizeHint().height()
        return (
            science_height
            + explore_height
            + simulation_height
            + _SECTION_HEADING_GAP * 3
            + _SECTION_VERTICAL_GAP * 2
            + _PAGE_MARGIN_TOP
            + _PAGE_MARGIN_BOTTOM
        )

    def _fitted_image_heights(
        self,
        *,
        science_width: int,
        explore_width: int,
        science_footer: int,
        explore_footer: int,
        simulation_footer: int,
        viewport_height: int,
    ) -> tuple[int, int]:
        science = image_band_height(science_width, tier="science")
        explore = image_band_height(explore_width, tier="explore")
        if viewport_height <= 0:
            return science, explore
        inset = 2 * int(math.ceil(_CARD_INSET))

        def occupied(science_image: int, explore_image: int) -> int:
            return (
                self._chrome_height()
                + science_image
                + science_footer
                + inset
                + explore_image
                + explore_footer
                + inset
                + explore_image
                + simulation_footer
                + inset
            )

        overflow = occupied(science, explore) - viewport_height
        if overflow > 0:
            # Share the available height between all three rows, keeping the
            # science previews a little larger even when space is tight.
            space = science + 2 * explore - overflow
            explore = max(_EXPLORE_IMAGE_MIN, min(explore, (space - 34) // 3))
            science = max(_SCIENCE_IMAGE_MIN, min(science, space - 2 * explore))
            return science, explore
        extra = viewport_height - occupied(science, explore)
        if extra <= 12:
            return science, explore
        science_cap = max(science, int(science_width / 1.60))
        explore_cap = max(explore, int(explore_width / 1.35))
        science_room = max(0, science_cap - science)
        explore_room = max(0, explore_cap - explore)
        science_gain = min(science_room, int(round(extra * 0.58)))
        explore_gain = min(explore_room, max(0, extra - science_gain) // 2)
        return science + science_gain, explore + explore_gain

    def _sync_layout(self) -> None:
        if (
            self._syncing_width
            or self._content_column is None
            or self._scroll_area is None
            or self._align_root is None
            or self._align_layout is None
        ):
            return
        host_width, host_height = self._host_size()
        self._syncing_width = True
        try:
            column_width = launcher_content_width(host_width)
            self.navigation.fit(host_width, max(0, (host_width - column_width) // 2))
            self._status_row.setMaximumWidth(column_width)
            # The top bar still leads to the deck when there is room for only one strip.
            self.deck_activity.setVisible(column_width >= 640)
            if self._content_column.width() != column_width:
                self._content_column.setFixedWidth(column_width)
            science_columns = launcher_grid_column_count(
                column_width,
                tier="science",
                card_count=len(SCIENCE_WORKFLOW_ENTRIES),
            )
            explore_columns = launcher_grid_column_count(
                column_width,
                tier="explore",
                card_count=len(EXPLORE_LEARN_ENTRIES),
            )
            simulation_columns = simulation_grid_column_count(column_width, len(SIMULATION_ENTRIES))
            science_width = _column_widths(column_width, science_columns)[0]
            explore_width = _column_widths(column_width, explore_columns)[0]
            simulation_width = _column_widths(column_width, simulation_columns)[0]
            science_footer = max(card.footer_height_for(science_width) for card in self._science_row._cards)  # noqa: SLF001
            explore_footer = max(card.footer_height_for(explore_width) for card in self._explore_row._cards)  # noqa: SLF001
            simulation_footer = max(card.footer_height_for(simulation_width) for card in self._simulation_row._cards)  # noqa: SLF001
            science_image, explore_image = self._fitted_image_heights(
                science_width=science_width,
                explore_width=explore_width,
                science_footer=science_footer,
                explore_footer=explore_footer,
                simulation_footer=simulation_footer,
                viewport_height=host_height,
            )
            self._science_row.sync_to_width(column_width, image_height=science_image)
            self._explore_row.sync_to_width(column_width, image_height=explore_image)
            self._simulation_row.sync_to_width(
                column_width,
                image_height=explore_image,
                column_count=simulation_columns,
            )
            content_height = (
                self._chrome_height() - _PAGE_MARGIN_TOP - _PAGE_MARGIN_BOTTOM
                + self._science_row.height()
                + self._explore_row.height()
                + self._simulation_row.height()
            )
            slack = max(_PAGE_MARGIN_TOP + _PAGE_MARGIN_BOTTOM, host_height - content_height)
            top_margin = min(36, slack // 2)
            bottom_margin = slack - top_margin
            self._align_layout.setContentsMargins(0, top_margin, 0, bottom_margin)
            # Reserve every wrapped row so smaller windows scroll instead of overlapping cards.
            self._align_root.setMinimumHeight(content_height + top_margin + bottom_margin)
        finally:
            self._syncing_width = False

    def _ensure_background(self) -> QPixmap:
        width = max(1, self.width())
        height = max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (width, height, round(dpr * 100))
        if key == self._background_key and not self._background.isNull():
            return self._background
        pixmap = QPixmap(max(1, round(width * dpr)), max(1, round(height * dpr)))
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(_COLOR_BG_TOP)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        _paint_launcher_background(painter, QRectF(0, 0, width, height))
        painter.end()
        self._background = pixmap
        self._background_key = key
        return pixmap

    def _emit_mode(self, mode: AppMode) -> None:
        self.mode_selected.emit(mode)

    def _apply_chrome(self) -> None:
        heading_font = _px_font(self.font(), 19, QFont.Weight.DemiBold)
        for heading in getattr(self, "_headings", ()):
            heading.set_font(heading_font)
        self.setStyleSheet(
            "QWidget#modeLauncher { background: transparent; }"
            "QWidget#modeLauncherAlignRoot, QWidget#modeLauncherColumn, QStackedWidget#launcherPages { background: transparent; }"
            "QScrollArea#modeLauncherScroll, QScrollArea#modeLauncherScroll > QWidget > QWidget { background: transparent; border: none; }"
            "QLabel#modeLauncherSectionScience, QLabel#modeLauncherSectionExplore, QLabel#modeLauncherSectionSimulations { color: #e6ebf2; background: transparent; }"
        )
