"""Viewport geometry and coordinate annotations for the Sky Atlas graticules."""

from dataclasses import dataclass
import math
from collections.abc import Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class GridAnnotation:
    text: str
    anchors: tuple[Point, ...]


def coordinate_text(axis: str, value: float) -> str:
    if axis == "RA":
        seconds = round((value % 360) * 240) % 86400
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        label = f"RA {hours}h"
        if minutes or seconds:
            label += f" {minutes:02d}m"
        return label + (f" {seconds:02d}s" if seconds else "")
    sign = "" if axis == "Az" or value == 0 else ("+" if value > 0 else "−")
    angle = value % 360 if axis == "Az" else abs(value)
    degrees, remainder = divmod(round(angle * 3600), 3600)
    minutes, seconds = divmod(remainder, 60)
    label = f"{axis} {sign}{degrees}°"
    if minutes or seconds:
        label += f" {minutes:02d}′"
    return label + (f" {seconds:02d}″" if seconds else "")


def clipped_segment(a: Point, b: Point, bounds: tuple[float, float, float, float]) -> tuple[Point, Point] | None:
    """Clip the segment itself, including crossings with both endpoints outside."""
    left, top, right, bottom = bounds
    x, y = a
    dx, dy = b[0] - x, b[1] - y
    first, last = 0.0, 1.0
    for p, q in ((-dx, x - left), (dx, right - x), (-dy, y - top), (dy, bottom - y)):
        if p == 0.0:
            if q < 0:
                return None
        elif p < 0:
            first = max(first, q / p)
        else:
            last = min(last, q / p)
        if first > last:
            return None
    return (a if first == 0 else (x + first * dx, y + first * dy),
            b if last == 1 else (x + last * dx, y + last * dy))


def build_grid_path(
    curves: Sequence[Sequence[Point | None]], coordinates: Sequence[tuple[str, float]],
    rect: QRectF, degrees_per_pixel: Point,
) -> tuple[QPainterPath, tuple[GridAnnotation, ...]]:
    path = QPainterPath()
    left, top, right, bottom = bounds = rect.left(), rect.top(), rect.right(), rect.bottom()
    check_antipode = math.hypot(rect.width() * degrees_per_pixel[0], rect.height() * degrees_per_pixel[1]) > 90
    annotations = []
    for samples, (axis, value) in zip(curves, coordinates, strict=True):
        previous = end = None
        previous_inside = False
        anchors = []
        highest = None
        for point in samples:
            inside = point is not None and left <= point[0] <= right and top <= point[1] <= bottom
            if previous is not None and point is not None:
                # The azimuthal projection is discontinuous at the camera antipode.
                # Do not connect its opposite rims with a chord across the sky.
                if not check_antipode or math.hypot((point[0] - previous[0]) * degrees_per_pixel[0],
                                                    (point[1] - previous[1]) * degrees_per_pixel[1]) < 120.0:
                    segment = (previous, point) if inside and previous_inside else clipped_segment(previous, point, bounds)
                    if segment is not None:
                        start, finish = segment
                        if start != end:
                            path.moveTo(*start)
                        path.lineTo(*finish)
                        end = finish
                        if highest is None or start[1] < highest[1]:
                            highest = start
                        if start != previous:
                            anchors.append(start)
                        if finish != point:
                            anchors.append(finish)
                        previous = point
                        previous_inside = inside
                        continue
            end = None
            previous = point
            previous_inside = inside
        if highest is None:
            continue
        # A polar parallel can form a complete ring inside the field.
        if not anchors:
            anchors.append(highest)
        if axis in ("RA", "Az"):
            anchors.sort(key=lambda p: min(abs(p[1] - bounds[1]), abs(p[1] - bounds[3])))
        else:
            anchors.sort(key=lambda p: min(abs(p[0] - bounds[0]), abs(p[0] - bounds[2])))
        annotations.append(GridAnnotation(coordinate_text(axis, value), tuple(anchors)))
    return path, tuple(annotations)


def draw_grid_annotations(
    painter: QPainter, rect: QRectF, annotations: Sequence[GridAnnotation], color: QColor, occupied: list[QRectF],
) -> int:
    safe = rect.adjusted(8, 7, -8, -25)  # Leave the atlas footer visible.
    metrics = QFontMetricsF(painter.font())
    drawn = 0
    for annotation in annotations:
        width = math.ceil(metrics.horizontalAdvance(annotation.text)) + 10
        height = math.ceil(metrics.height()) + 3
        if width > safe.width() or height > safe.height():
            continue
        for x, y in annotation.anchors:
            left = min(max(x - width / 2, safe.left()), safe.right() - width)
            top = min(max(y - height / 2, safe.top()), safe.bottom() - height)
            box = QRectF(left, top, width, height)
            if any(region.intersects(box) for region in occupied):
                continue
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(8, 17, 29, 220))
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(color)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, annotation.text)
            occupied.append(box.adjusted(-5, -3, 5, 3))
            drawn += 1
            break
    return drawn
