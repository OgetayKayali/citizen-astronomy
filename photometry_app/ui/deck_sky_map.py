"""The Observation Deck's sky map: every frame the user has taken, from the whole sky down to a single picture.

The map is flat. North is always up, moving only slides it, and it stops at its edges. Heights ease from an even
whole-sky scale to Mercator while zooming in, which keeps shapes true up close.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import json
import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF, QTransform, QWheelEvent
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QToolButton, QToolTip, QWidget

from photometry_app.core.deck_objects import DeckFrame, DeckObject
from photometry_app.ui.deck_style import SKY, deck_theme


_SKY = QColor(SKY)
_TOP_DEC = 85.0
_LIMIT_DEC = 89.0
_MIN_VIEW_DEG = 0.5
_SMALLEST_FRAME_PX = 16.0
_GRID = 8  # Steps along each side of a frame when its outline and picture follow the map.


def _smooth(low: float, high: float, value: float) -> float:
    t = max(0.0, min(1.0, (value - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def _wrap(value):
    return (value + 180.0) % 360.0 - 180.0


def _mercator(dec):
    return np.degrees(np.log(np.tan(np.radians(45.0 + np.clip(dec, -_LIMIT_DEC, _LIMIT_DEC) / 2.0))))


@dataclass(frozen=True)
class SkyData:
    ra: np.ndarray
    dec: np.ndarray
    mercator: np.ndarray
    magnitude: np.ndarray
    lines: tuple[np.ndarray, ...]
    labels: tuple[tuple[str, float, float], ...]


@lru_cache(maxsize=1)
def sky_data() -> SkyData:
    data = resources.files("photometry_app").joinpath("data")
    stars = np.frombuffer(data.joinpath("deck_stars.bin").read_bytes(), dtype=np.dtype([("ra", "<u2"), ("dec", "<i2"), ("mag", "u1")]))
    dec = stars["dec"] / 32767.0 * 90.0
    lines = tuple(
        np.asarray(line, dtype=float)
        for feature in json.loads(data.joinpath("constellations.lines.json").read_text(encoding="utf-8"))["features"]
        for line in feature["geometry"]["coordinates"]
    )
    labels = tuple(
        (feature["properties"]["name"], float(feature["geometry"]["coordinates"][0]), float(feature["geometry"]["coordinates"][1]))
        for feature in json.loads(data.joinpath("constellations.json").read_text(encoding="utf-8"))["features"]
        if feature["geometry"]["type"] == "Point"
    )
    return SkyData(stars["ra"] / 65536.0 * 360.0, dec, _mercator(dec), stars["mag"] / 20.0 - 2.0, lines, labels)


def quiet_meridian(longitudes: Sequence[float]) -> float:
    """The map's central right ascension, chosen so that its edge falls in the widest gap between objects."""
    ordered = sorted(float(value) % 360.0 for value in longitudes)
    if not ordered:
        return 0.0
    gaps = [((ordered[(i + 1) % len(ordered)] - ordered[i]) % 360.0 or 360.0, ordered[i]) for i in range(len(ordered))]
    width, start = max(gaps)
    return (start + width / 2.0 + 180.0) % 360.0


@dataclass(frozen=True)
class MapView:
    """Center as (degrees left of the central meridian, declination), and pixels per degree of right ascension."""

    left: float
    dec: float
    scale: float


class Projection:
    def __init__(self, view: MapView, size: tuple[float, float], central_ra: float, whole_scale: float) -> None:
        self.view, (self.width, self.height), self.central_ra = view, size, central_ra
        self.scale = view.scale
        # How far the view has turned from the even whole-sky map into Mercator.
        self.blend = 1.0 - _smooth(140.0, 340.0, 360.0 * whole_scale / view.scale)
        self.center_y = self.map_height(view.dec)

    def map_height(self, dec):
        return dec + (_mercator(dec) - dec) * self.blend

    def declination(self, height: float) -> float:
        low, high = -_LIMIT_DEC, _LIMIT_DEC
        for _ in range(40):
            middle = (low + high) / 2.0
            if self.map_height(middle) < height:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    def local_scale(self, dec: float) -> float:
        """Pixels per true degree on the sky at this declination."""
        return self.scale * (1.0 + (1.0 / math.cos(math.radians(max(-_LIMIT_DEC, min(_LIMIT_DEC, dec)))) - 1.0) * self.blend)

    @property
    def zoom_deg(self) -> float:
        """Degrees of right ascension across the view. Unlike the true width, it never changes while moving."""
        return min(360.0, self.width / self.scale)

    @property
    def view_width_deg(self) -> float:
        return min(360.0, self.width / self.local_scale(self.view.dec))

    def x(self, ra):
        return self.width / 2.0 - (_wrap(ra - self.central_ra) - self.view.left) * self.scale

    def y(self, dec, mercator=None):
        height = self.map_height(dec) if mercator is None else dec + (mercator - dec) * self.blend
        return self.height / 2.0 - (height - self.center_y) * self.scale

    def point(self, ra: float, dec: float) -> QPointF:
        return QPointF(float(self.x(ra)), float(self.y(dec)))


class _Footprint:
    """A frame's true place on the sky, as a grid of positions across the image."""

    def __init__(self, frame: DeckFrame) -> None:
        corners = np.radians(np.array(frame.corner_offsets()))
        u, v = np.meshgrid(np.linspace(0.0, 1.0, _GRID + 1), np.linspace(0.0, 1.0, _GRID + 1))
        weights = np.stack(((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v), axis=-1)
        right, up = np.moveaxis(weights @ corners, -1, 0)
        # From the camera's flat field to the sky. East is to the left.
        sin0, cos0 = math.sin(math.radians(frame.dec_deg)), math.cos(math.radians(frame.dec_deg))
        depth = cos0 - up * sin0
        self.ra_offset = np.degrees(np.arctan2(-right, depth))
        self.dec = np.degrees(np.arctan2(sin0 + up * cos0, np.hypot(right, depth)))
        self.mercator = _mercator(self.dec)
        edge = [(0, i) for i in range(_GRID)] + [(i, _GRID) for i in range(_GRID)]
        edge += [(_GRID, i) for i in range(_GRID, 0, -1)] + [(i, 0) for i in range(_GRID, 0, -1)]
        self.edge = tuple(np.array(edge).T)
        # A pole lies inside the frame when its outline runs all the way around in right ascension.
        turns = np.diff(np.append(self.ra_offset[self.edge], self.ra_offset[self.edge][0]))
        self.has_pole = abs(float(np.sum(_wrap(turns)))) > 180.0

    def place(self, now: Projection, frame: DeckFrame) -> tuple[np.ndarray, bool]:
        """Map positions of the grid as [row, column, (x, y)], and whether the frame had to be enlarged.

        The outline is stretched exactly as the map stretches the sky there, so frames overlap only where the images
        do. A frame too small to see is enlarged to a fixed smallest size. Moving the map never changes the result.
        """
        center = float(_wrap(frame.ra_deg - now.central_ra))
        x = now.width / 2.0 - (center + self.ra_offset - now.view.left) * now.scale
        grid = np.stack((x, now.y(self.dec, self.mercator)), axis=-1)
        longest = float(np.ptp(grid[self.edge], axis=0).max())
        if self.has_pole or longest >= _SMALLEST_FRAME_PX:
            return grid, False
        middle = np.array([float(now.x(frame.ra_deg)), float(now.y(frame.dec_deg))])
        return middle + (grid - middle) * (_SMALLEST_FRAME_PX / max(longest, 1e-6)), True

    def outline(self, grid: np.ndarray, now: Projection) -> QPolygonF:
        points = grid[self.edge]
        if self.has_pole:
            # Around a pole the outline becomes a wavy line across the map, closed along the map's edge.
            points = points[np.argsort(points[:, 0])]
            y = float(now.y(math.copysign(90.0, float(self.dec.mean()))))
            points = np.vstack((points, [[points[-1, 0], y], [points[0, 0], y]]))
        return QPolygonF([QPointF(x, y) for x, y in points.tolist()])


@dataclass
class _Placed:
    item: DeckObject
    frame: DeckFrame
    polygon: QPolygonF
    main: bool
    enlarged: bool
    grid: np.ndarray

    @property
    def corners(self) -> tuple[QPointF, ...]:
        return tuple(QPointF(*self.grid[row, column]) for row, column in ((0, 0), (0, -1), (-1, -1), (-1, 0)))


class DeckSkyMap(QWidget):
    object_clicked = Signal(str)
    show_in_atlas_requested = Signal(str)
    view_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Sky map of your images")
        self._objects: tuple[DeckObject, ...] = ()
        self._tags: dict[str, str] = {}
        self._selected: str | None = None
        self._hovered: str | None = None
        self._pictures: dict[str, QImage] = {}
        self._central_ra = 0.0
        self._view = MapView(0.0, 0.0, 0.0)
        self._drag: tuple[QPointF, Projection] | None = None
        self._dragged = False
        self._placed: list[_Placed] = []
        self._footprints: dict[int, _Footprint] = {}
        self._milky_way: QImage | None = None
        self._flight: tuple[MapView, MapView, float, float] | None = None
        self._flight_time = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance_flight)

        self._zoom_in = self._zoom_button("+", "Zoom in", 1.8)
        self._zoom_out = self._zoom_button("−", "Zoom out", 1 / 1.8)
        self._actions = QWidget(self)
        row = QHBoxLayout(self._actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.frame_button = QPushButton("Zoom to Frame")
        self.frame_button.clicked.connect(self.toggle_close_up)
        self.atlas_button = QPushButton("Show in Atlas")
        self.atlas_button.setToolTip("Open Sky Atlas centered on this object.")
        self.atlas_button.clicked.connect(lambda: self._selected and self.show_in_atlas_requested.emit(self._selected))
        row.addWidget(self.frame_button)
        row.addWidget(self.atlas_button)
        self._actions.hide()

    def sizeHint(self) -> QSize:  # type: ignore[override]
        return QSize(1100, 520)

    def _zoom_button(self, text: str, tip: str, factor: float) -> QToolButton:
        button = QToolButton(self)
        button.setObjectName("mapZoom")
        button.setText(text)
        button.setToolTip(tip)
        button.setAccessibleName(tip)
        button.setFixedSize(38, 38)
        button.clicked.connect(lambda: self.zoom_by(factor))
        return button

    # Contents

    def set_objects(self, objects: Sequence[DeckObject], tags: dict[str, str] | None = None) -> None:
        """Show these objects. Tags are 'finding' or 'new' by object key."""
        first = not self._objects
        self._objects = tuple(item for item in objects if item.frames)
        self._tags = dict(tags or {})
        self._footprints = {id(frame): _Footprint(frame) for item in self._objects for frame in item.frames}
        kept = self._center_ra()
        self._central_ra = quiet_meridian([item.ra_deg for item in self._objects if item.ra_deg is not None])
        if first or self.is_whole_sky():
            self._view = self._whole_view()
        else:
            self._view = self._limited(_wrap(kept - self._central_ra), self._view.dec, self._view.scale)
        if self._selected not in {item.key for item in self._objects}:
            self._selected = None
        self._changed()

    def set_picture(self, key: str, picture: QImage) -> None:
        self._pictures[key] = picture
        self.update()

    def set_selected(self, key: str | None) -> None:
        self._selected = key if any(item.key == key for item in self._objects) else None
        self._changed()

    @property
    def selected(self) -> str | None:
        return self._selected

    # Moving

    def _whole_scale(self) -> float:
        # Fill the width when the shape allows it; trim at most a few degrees at the poles.
        return max(0.1, min(self.width() / 360.0, self.height() / 164.0))

    def _whole_view(self) -> MapView:
        return MapView(0.0, 0.0, self._whole_scale())

    def is_whole_sky(self) -> bool:
        return self._view.scale <= self._whole_scale() * 1.02

    def _projection(self, view: MapView | None = None) -> Projection:
        view = view or self._view
        whole = self._whole_scale()
        if view.scale <= 0:
            view = self._whole_view()
        return Projection(view, (float(self.width()), float(self.height())), self._central_ra, whole)

    def _limited(self, left: float, dec: float, scale: float) -> MapView:
        """Keep the view inside the map on every side."""
        whole = self._whole_scale()
        scale = max(whole, min(self.width() / _MIN_VIEW_DEG, scale))
        projection = self._projection(MapView(0.0, 0.0, scale))
        room = max(0.0, 180.0 - self.width() / 2.0 / scale)
        top = 90.0 + (float(_mercator(_TOP_DEC)) - 90.0) * projection.blend
        reach = max(0.0, top - self.height() / 2.0 / scale)
        height = max(-reach, min(reach, float(projection.map_height(dec))))
        return MapView(max(-room, min(room, left)), projection.declination(height), scale)

    def _center_ra(self) -> float:
        return (self._central_ra + self._view.left) % 360.0

    def _scale_for(self, dec: float, width_deg: float) -> float:
        """The map scale that makes the view this wide on the sky."""
        return self.width() / width_deg * math.cos(math.radians(max(-_TOP_DEC, min(_TOP_DEC, dec))))

    def show_whole_sky(self) -> None:
        self._fly(self._whole_view())

    def show_position(self, ra_deg: float, dec_deg: float, width_deg: float) -> None:
        self._fly(self._limited(float(_wrap(ra_deg - self._central_ra)), dec_deg, self._scale_for(dec_deg, width_deg)))

    def show_object(self, key: str) -> None:
        item = self._object(key)
        if item is not None and item.ra_deg is not None and item.dec_deg is not None:
            size = max(item.frames[0].width_deg, item.frames[0].height_deg)
            self.show_position(item.ra_deg, item.dec_deg, max(32.0, size * 3.0) if size > 1.0 else max(12.0, size * 24.0))

    def show_close_up(self, key: str) -> None:
        item = self._object(key)
        if item is not None and item.ra_deg is not None and item.dec_deg is not None:
            frame = item.frames[0]
            self.show_position(item.ra_deg, item.dec_deg, self._close_up_width(frame))

    def _close_up_width(self, frame: DeckFrame) -> float:
        corners = frame.corner_offsets()
        across = max(x for x, _y in corners) - min(x for x, _y in corners)
        tall = max(y for _x, y in corners) - min(y for _x, y in corners)
        return max(across * 1.8, tall * 1.6 * self.width() / max(1, self.height()))

    def is_close_up(self) -> bool:
        item = self._object(self._selected)
        return item is not None and self._projection().view_width_deg < self._close_up_width(item.frames[0]) * 1.4

    def toggle_close_up(self) -> None:
        if self._selected is None:
            return
        if self.is_close_up():
            self.show_object(self._selected)
        else:
            self.show_close_up(self._selected)

    def zoom_by(self, factor: float) -> None:
        self._fly(self._zoomed(QPointF(self.width() / 2.0, self.height() / 2.0), factor))

    def _zoomed(self, at: QPointF, factor: float) -> MapView:
        """Zoom while the sky under this point stays where it is."""
        before = self._projection()
        scale = max(self._whole_scale(), min(self.width() / _MIN_VIEW_DEG, before.scale * factor))
        dx, dy = at.x() - self.width() / 2.0, at.y() - self.height() / 2.0
        left = before.view.left - dx / before.scale
        dec = before.declination(before.center_y - dy / before.scale)
        after = self._projection(MapView(0.0, 0.0, scale))
        height = float(after.map_height(dec)) + dy / scale
        return self._limited(left + dx / scale, after.declination(height), scale)

    def _set_view(self, view: MapView) -> None:
        self._view = view
        self._changed()

    def _fly(self, target: MapView) -> None:
        start = self._view if self._view.scale > 0 else self._whole_view()
        if not self.isVisible():
            self._set_view(target)
            return
        distance = math.hypot((target.left - start.left) * math.cos(math.radians((target.dec + start.dec) / 2.0)), target.dec - start.dec)
        closest = min(start.scale, target.scale)
        # Rise over long distances so the eye can follow where it is going.
        rise = max(0.0, math.log(max(1e-6, closest * min(300.0, distance * 1.6) / max(1, self.width()))))
        length = 0.45 + min(0.65, distance * 0.007 + abs(math.log(target.scale / start.scale)) * 0.12)
        self._flight = (start, target, rise, length)
        self._flight_time = 0.0
        self._timer.start()

    def _advance_flight(self) -> None:
        if self._flight is None:
            self._timer.stop()
            return
        start, target, rise, length = self._flight
        self._flight_time += self._timer.interval() / 1000.0
        t = min(1.0, self._flight_time / length)
        if t >= 1.0:
            self._stop_flight()
            self._set_view(target)
            return
        eased = t * t * (3.0 - 2.0 * t)
        scale = math.exp(math.log(start.scale) + math.log(target.scale / start.scale) * eased - rise * math.sin(math.pi * t))
        self._set_view(self._limited(start.left + (target.left - start.left) * eased, start.dec + (target.dec - start.dec) * eased, scale))

    def _stop_flight(self) -> None:
        self._flight = None
        self._timer.stop()

    def _changed(self) -> None:
        self._actions.setVisible(self._selected is not None)
        self.frame_button.setText("Show Surroundings" if self.is_close_up() else "Zoom to Frame")
        self._place_controls()
        self.view_changed.emit()
        self.update()

    # Events

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        old = event.oldSize().width()
        if self._view.scale <= 0 or old <= 0:
            self._view = self._whole_view()
        else:
            grown = self._view.scale * self.width() / old
            whole = self._whole_scale()
            at_whole = self._view.scale <= max(0.1, min(old / 360.0, event.oldSize().height() / 164.0)) * 1.02
            self._view = self._whole_view() if at_whole else self._limited(self._view.left, self._view.dec, max(whole, grown))
        self._stop_flight()
        self._changed()

    def _place_controls(self) -> None:
        self._zoom_in.move(14, 14)
        self._zoom_out.move(14, 58)
        self._actions.adjustSize()
        self._actions.move(self.width() - self._actions.width() - 14, 14)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        steps = event.angleDelta().y() / 120.0 or event.pixelDelta().y() / 60.0
        if steps:
            self._stop_flight()
            self._set_view(self._zoomed(event.position(), 1.3 ** max(-4.0, min(4.0, steps))))
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            if self._overview_rect().contains(event.position()) and not self.is_whole_sky():
                self.show_whole_sky()
                return
            self._stop_flight()
            self._drag = (event.position(), self._projection())
            self._dragged = False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._drag is not None:
            origin, start = self._drag
            delta = event.position() - origin
            if not self._dragged and delta.manhattanLength() < 5:
                return
            self._dragged = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            height = start.center_y + delta.y() / start.scale
            self._set_view(self._limited(start.view.left + delta.x() / start.scale, start.declination(height), start.scale))
            return
        found = self._frame_at(event.position())
        key = found.item.key if found is not None else None
        if key != self._hovered:
            self._hovered = key
            self.setCursor(Qt.CursorShape.PointingHandCursor if key else Qt.CursorShape.ArrowCursor)
            if found is not None:
                name = f"{found.item.name}, {found.item.common_name}" if found.item.common_name else found.item.name
                angle = "" if found.frame.solved else "\nNot plate-solved, so its angle is unknown."
                QToolTip.showText(event.globalPosition().toPoint(), f"{name}\n{_size_text(found.frame)}, {found.frame.setup or 'unknown equipment'}{angle}", self)
            else:
                QToolTip.hideText()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._drag is None or event.button() != Qt.MouseButton.LeftButton:
            return
        dragged, self._drag, self._dragged = self._dragged, None, False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if not dragged:
            found = self._frame_at(event.position())
            if found is not None:
                self.object_clicked.emit(found.item.key)

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        self._hovered = None
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        moves = {Qt.Key.Key_Left: (1, 0), Qt.Key.Key_Right: (-1, 0), Qt.Key.Key_Up: (0, 1), Qt.Key.Key_Down: (0, -1)}
        if event.key() in moves:
            x, y = moves[Qt.Key(event.key())]
            now = self._projection()
            step = 0.15 * self.width() / now.scale
            self._stop_flight()
            self._set_view(self._limited(now.view.left + x * step, now.declination(now.center_y + y * step), now.scale))
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(1.8)
        elif event.key() == Qt.Key.Key_Minus:
            self.zoom_by(1 / 1.8)
        elif event.key() == Qt.Key.Key_Home:
            self.show_whole_sky()
        else:
            super().keyPressEvent(event)

    def _object(self, key: str | None) -> DeckObject | None:
        return next((item for item in self._objects if item.key == key), None)

    def _frame_at(self, point: QPointF) -> _Placed | None:
        hits = []
        for placed in self._placed:
            box = placed.polygon.boundingRect()
            inside = placed.polygon.containsPoint(point, Qt.FillRule.OddEvenFill)
            if inside or max(box.width(), box.height()) < 18 and box.adjusted(-6, -6, 6, 6).contains(point):
                hits.append((box.width() * box.height(), placed))
        return min(hits, key=lambda item: item[0])[1] if hits else None

    # Painting

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), _SKY)
        now = self._projection()
        self._paint_milky_way(painter, now)
        self._paint_constellations(painter, now)
        self._paint_stars(painter, now)
        self._paint_frames(painter, now)
        self._paint_overview(painter, now)
        self._paint_scale(painter, now)

    def _sky_picture(self) -> QImage:
        if self._milky_way is None:
            path = resources.files("photometry_app").joinpath("data/milky_way_diffuse.png")
            self._milky_way = QImage.fromData(path.read_bytes()).convertToFormat(QImage.Format.Format_RGB32)
        return self._milky_way

    def _paint_milky_way(self, painter: QPainter, now: Projection) -> None:
        picture = self._sky_picture()
        if picture.isNull():
            return
        full = 360.0 * now.scale
        start = now.width / 2.0 - (180.0 - now.view.left) * now.scale
        # The picture is centered on 0h, so the map's edge usually falls inside it.
        offset = (0.5 - (self._central_ra + 180.0) / 360.0) % 1.0
        first, last = max(0.0, start), min(now.width, start + full)
        cuts = [first, *([start + (1.0 - offset) * full] if first < start + (1.0 - offset) * full < last else []), last]
        top = min(_LIMIT_DEC, now.declination(now.center_y + now.height / 2.0 / now.scale))
        bottom = max(-_LIMIT_DEC, now.declination(now.center_y - now.height / 2.0 / now.scale))
        bands = 1 if now.blend == 0 else max(16, math.ceil((top - bottom) / 2.0))
        painter.save()
        # Softened edges would leave a faint line where the two ends of the picture meet.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for index in range(bands):
            high = top + (bottom - top) * index / bands
            low = top + (bottom - top) * (index + 1) / bands
            y1, y2 = float(now.y(high)), float(now.y(low))
            for a, b in zip(cuts, cuts[1:]):
                if b - a < 0.01:
                    continue
                middle = (offset + ((a + b) / 2.0 - start) / full) % 1.0
                span = (b - a) / full
                source = QRectF((middle - span / 2.0) * picture.width(), (90.0 - high) / 180.0 * picture.height(),
                                span * picture.width(), (high - low) / 180.0 * picture.height())
                painter.drawImage(QRectF(a, y1, b - a, y2 - y1 + (0.6 if bands > 1 else 0.0)), picture, source)
        # Dim it afterwards: strips drawn half transparent would show a line wherever two overlap.
        veil = QColor(_SKY)
        veil.setAlphaF(0.55 * (1.0 - _smooth(12.0, 130.0, now.zoom_deg)))
        painter.fillRect(self.rect(), veil)
        painter.restore()

    def _paint_constellations(self, painter: QPainter, now: Projection) -> None:
        wide = now.zoom_deg
        color = QColor("#5d86b3")
        color.setAlphaF(0.38 + 0.37 * (1.0 - _smooth(40.0, 200.0, wide)))
        painter.setPen(QPen(color, 1.0))
        path = QPainterPath()
        for line in sky_data().lines:
            x, y = now.x(line[:, 0]), now.y(line[:, 1])
            if x.max() < 0 or x.min() > now.width or y.max() < 0 or y.min() > now.height:
                continue
            for i in range(len(x) - 1):
                if abs(x[i + 1] - x[i]) < 180.0 * now.scale:  # Skip lines that cross the map's edge.
                    path.moveTo(x[i], y[i])
                    path.lineTo(x[i + 1], y[i + 1])
        painter.drawPath(path)
        fade = _smooth(12.0, 24.0, wide) * (1.0 - _smooth(105.0, 150.0, wide))
        if fade <= 0.02:
            return
        color = QColor("#86a6c9")
        color.setAlphaF(0.8 * fade)
        painter.setPen(color)
        for name, ra, dec in sky_data().labels:
            point = now.point(ra, dec)
            if 40 < point.x() < now.width - 40 and 16 < point.y() < now.height - 12:
                painter.drawText(QRectF(point.x() - 100, point.y() - 10, 200, 20), Qt.AlignmentFlag.AlignCenter, name)

    def _paint_stars(self, painter: QPainter, now: Projection) -> None:
        stars = sky_data()
        limit = 4.4 + math.log(360.0 / max(0.5, now.zoom_deg)) / math.log(30.0) * 3.1
        count = int(np.searchsorted(stars.magnitude, limit))
        x = now.x(stars.ra[:count])
        y = now.y(stars.dec[:count], stars.mercator[:count])
        seen = (x > -4) & (x < now.width + 4) & (y > -4) & (y < now.height + 4)
        x, y, magnitude = x[seen], y[seen], stars.magnitude[:count][seen]
        radius = np.minimum(4.4, 0.55 + 0.42 * (limit - magnitude))
        levels = np.clip(np.round(radius * 2.5), 1, 11).astype(int)
        for level in np.unique(levels):
            chosen = levels == level
            color = QColor("#eef4ff")
            color.setAlphaF(min(1.0, 0.5 + 0.13 * level))
            painter.setPen(QPen(color, level / 2.5 * 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPoints(QPolygonF([QPointF(a, b) for a, b in zip(x[chosen].tolist(), y[chosen].tolist())]))

    def _paint_frames(self, painter: QPainter, now: Projection) -> None:
        colors = deck_theme()
        wide = now.zoom_deg > 90.0
        self._placed = []
        # The selected object is drawn last, on top of its neighbors.
        for item in sorted(self._objects, key=lambda entry: entry.key == self._selected):
            for index, frame in reversed(list(enumerate(item.frames))):
                if index and (wide or item.key != self._selected and now.zoom_deg > 25.0):
                    continue
                footprint = self._footprints[id(frame)]
                grid, enlarged = footprint.place(now, frame)
                polygon = footprint.outline(grid, now)
                if polygon.boundingRect().intersects(QRectF(self.rect()).adjusted(-20, -20, 20, 20)):
                    self._placed.append(_Placed(item, frame, polygon, index == 0, enlarged, grid))
        for placed in self._placed:
            picture = self._pictures.get(placed.item.key) if placed.main and placed.frame.solved else None
            if picture is not None and not picture.isNull() and not self._footprints[id(placed.frame)].has_pole:
                self._paint_picture(painter, picture, placed.grid)
            selected = placed.item.key == self._selected
            tag = self._tags.get(placed.item.key)
            color = colors.sky_accent if selected or tag == "new" and wide else colors.sky_alert if tag == "finding" else QColor("#e4e8ee")
            width = 2.2 if selected or placed.item.key == self._hovered else 1.8 if wide else 1.3
            pen = QPen(color, width, Qt.PenStyle.SolidLine if placed.frame.solved else Qt.PenStyle.DashLine)
            pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(placed.polygon)
        self._paint_labels(painter, wide)

    def _paint_picture(self, painter: QPainter, picture: QImage, grid: np.ndarray) -> None:
        """Lay a picture over its frame, bent the same way as the map."""
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        half = _GRID // 2
        middles = grid[[0, half, -1, half, half], [half, -1, half, 0, half]]
        straight = np.vstack(((corners + np.roll(corners, -1, axis=0)) / 2.0, corners.mean(axis=0)))
        bend = float(np.hypot(*(middles - straight).T).max())
        pieces = 1 if bend < 0.6 else 2 if bend < 2.4 else 4 if bend < 9.6 else _GRID
        if pieces == 1:
            painter.save()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
            self._paint_piece(painter, picture, QRectF(picture.rect()), corners)
            painter.restore()
            return
        low, high = grid.reshape(-1, 2).min(axis=0), grid.reshape(-1, 2).max(axis=0)
        area = QRectF(QPointF(*low), QPointF(*high)).adjusted(-2, -2, 2, 2).intersected(QRectF(self.rect())).toAlignedRect()
        if area.isEmpty():
            return
        # Assemble the pieces first. Blending them one by one would show a line wherever two meet.
        ratio = self.devicePixelRatioF()
        sheet = QImage(area.size() * ratio, QImage.Format.Format_ARGB32_Premultiplied)
        sheet.setDevicePixelRatio(ratio)
        sheet.fill(Qt.GlobalColor.transparent)
        brush = QPainter(sheet)
        brush.translate(-area.topLeft())
        step = _GRID // pieces
        width, height = picture.width() / pieces, picture.height() / pieces
        for row in range(pieces):
            for column in range(pieces):
                a, b = row * step, column * step
                piece = grid[[a, a, a + step, a + step], [b, b + step, b + step, b]]
                if (piece.max(axis=0) >= (area.left(), area.top())).all() and (piece.min(axis=0) <= (area.right(), area.bottom())).all():
                    self._paint_piece(brush, picture, QRectF(column * width, row * height, width, height), piece)
        brush.end()
        painter.save()
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        painter.drawImage(area.topLeft(), sheet)
        painter.restore()

    @staticmethod
    def _paint_piece(painter: QPainter, picture: QImage, source: QRectF, corners: np.ndarray) -> None:
        start = QPolygonF([source.topLeft(), source.topRight(), source.bottomRight(), source.bottomLeft()])
        transform = QTransform()
        if QTransform.quadToQuad(start, QPolygonF([QPointF(x, y) for x, y in corners.tolist()]), transform):
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setTransform(transform, True)
            grown = source.adjusted(-0.7, -0.7, 0.7, 0.7).intersected(QRectF(picture.rect()))
            painter.drawImage(grown, picture, grown)
            painter.restore()

    def _paint_labels(self, painter: QPainter, wide: bool) -> None:
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        taken = [QRectF(self._zoom_in.geometry()), QRectF(self._zoom_out.geometry())]
        if self._actions.isVisible():
            taken.append(QRectF(self._actions.geometry()))
        if not self.is_whole_sky():
            taken.append(self._overview_rect())
        boxes = [placed.polygon.boundingRect() for placed in self._placed if placed.main]
        for placed in sorted((p for p in self._placed if p.main), key=lambda p: (p.item.key != self._selected, -p.item.total_seconds)):
            box = placed.polygon.boundingRect()
            text = placed.item.name if wide else f"{placed.item.name}  {_size_text(placed.frame)}"
            w, h = metrics.horizontalAdvance(text) + 10.0, metrics.height() + 2.0
            middle = box.center()
            sides = {
                "right": QRectF(box.right() + 4, middle.y() - h / 2, w, h),
                "left": QRectF(box.left() - 4 - w, middle.y() - h / 2, w, h),
                "below": QRectF(middle.x() - w / 2, box.bottom() + 3, w, h),
                "above": QRectF(middle.x() - w / 2, box.top() - 3 - h, w, h),
            }
            order = ("right", "left", "below", "above") if wide else ("below", "above", "right", "left")
            area = QRectF(self.rect()).adjusted(2, 2, -2, -2)
            others = [other for other in boxes if other != box]
            spot = next((sides[s] for s in order if area.contains(sides[s]) and not any(sides[s].intersects(o) for o in (*taken, *others))), None)
            if spot is None:
                if placed.item.key != self._selected:
                    continue
                spot = sides[order[0]]
            taken.append(spot)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(3, 7, 14, 160))
            painter.drawRoundedRect(spot, 4, 4)
            painter.setPen(QColor("#f4f5f7"))
            painter.drawText(spot, Qt.AlignmentFlag.AlignCenter, text)
        painter.setFont(self.font())

    def _overview_rect(self) -> QRectF:
        width = max(150.0, min(230.0, self.width() * 0.19))
        return QRectF(self.width() - width - 14, self.height() - width / 2 - 14, width, width / 2)

    def _paint_overview(self, painter: QPainter, now: Projection) -> None:
        """A small whole-sky map that shows where the view is."""
        if self.is_whole_sky():
            return
        box = self._overview_rect()
        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(box, 6, 6)
        painter.setClipPath(clip)
        painter.fillRect(box, _SKY)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        shift = (0.5 - (self._central_ra + 180.0) / 360.0) % 1.0
        for turn in (0, 1):
            painter.drawImage(QRectF(box.left() + (turn - shift) * box.width(), box.top(), box.width(), box.height()), self._sky_picture())
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
        painter.drawRoundedRect(box, 6, 6)
        top = now.declination(now.center_y + now.height / 2.0 / now.scale)
        bottom = now.declination(now.center_y - now.height / 2.0 / now.scale)
        width = max(8.0, min(1.0, now.width / now.scale / 360.0) * box.width())
        height = max(6.0, (top - bottom) / 180.0 * box.height())
        middle = QPointF(box.left() + (0.5 - now.view.left / 360.0) * box.width(), box.top() + (90.0 - (top + bottom) / 2.0) / 180.0 * box.height())
        painter.setPen(QPen(deck_theme().sky_accent, 2.0))
        painter.drawRect(QRectF(middle.x() - width / 2, middle.y() - height / 2, width, height).intersected(box.adjusted(1, 1, -1, -1)))
        painter.restore()

    def scale_text(self) -> str:
        now = self._projection()
        wide = now.view_width_deg
        view = "Whole sky" if self.is_whole_sky() else f"View {wide:.1f}° wide" if wide < 10 else f"View {wide:.0f}° wide"
        frames = "Smallest frames enlarged" if any(placed.enlarged for placed in self._placed) else "Frames at true size"
        return f"{view}. {frames}." if self._objects else f"{view}."

    def _paint_scale(self, painter: QPainter, _now: Projection) -> None:
        text = self.scale_text()
        metrics = painter.fontMetrics()
        box = QRectF(14, self.height() - metrics.height() - 22, metrics.horizontalAdvance(text) + 20, metrics.height() + 10)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(3, 7, 14, 190))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor("#e4e8ee"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


def _size_text(frame: DeckFrame) -> str:
    def side(value: float) -> str:
        return f"{value:.1f}°" if value >= 0.95 else f"{value * 60:.0f}′"

    return f"{side(frame.width_deg)} × {side(frame.height_deg)}"
