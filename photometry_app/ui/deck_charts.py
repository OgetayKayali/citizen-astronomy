"""The charts under the Observation Deck's map: labeled bars that can be chosen, and exposure month by month."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from html import escape

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from photometry_app.core.deck_objects import DeckNight, filter_rank
from photometry_app.ui.deck_style import SKY, deck_theme, filter_color, format_hours, mix


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_STEPS = tuple(60.0 * minutes for minutes in (1, 2, 5, 10, 15, 30)) + tuple(3600.0 * hours for hours in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000))


Parts = tuple[tuple[str, float], ...]  # Filter names with their seconds, in filter order.


def paint_parts(painter: QPainter, shape: QPainterPath, box: QRectF, parts: Parts, *, upward: bool = False, faded: QColor | None = None) -> None:
    """Fill one bar with its filters, from the left or from the bottom, with a hairline between them."""
    total = sum(seconds for _name, seconds in parts)
    if total <= 0:
        return
    length = box.height() if upward else box.width()
    painter.save()
    painter.setClipPath(shape, Qt.ClipOperation.IntersectClip)
    start = 0.0
    for index, (name, seconds) in enumerate(parts):
        size = length * seconds / total
        gap = 1.0 if index < len(parts) - 1 and size > 3 else 0.0
        color = filter_color(name) if faded is None else mix(filter_color(name), faded, 0.55)
        painter.fillRect(QRectF(box.left(), box.bottom() - start - size + gap, box.width(), size - gap) if upward else QRectF(box.left() + start, box.top(), size - gap, box.height()), color)
        start += size
    painter.restore()


def pill(box: QRectF) -> QPainterPath:
    path = QPainterPath()
    radius = min(box.width(), box.height()) / 2.0
    path.addRoundedRect(box, radius, radius)
    return path


def breakdown(title: str, parts: Parts) -> str:
    """A tooltip that lists a total and its filters."""
    rows = "".join(
        f"<tr><td style='color:{filter_color(name).name()}'>■</td><td style='padding-right:14px'>{escape(name)}</td><td align='right'>{format_hours(seconds)}</td></tr>" for name, seconds in parts
    )
    return f"<b>{escape(title)}</b>&nbsp;&nbsp;{format_hours(sum(seconds for _name, seconds in parts))}<table cellspacing='2'>{rows}</table>"


def _bar(painter: QPainter, box: QRectF, color: QColor) -> None:
    radius = min(box.width(), box.height()) / 2.0
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(box, radius, radius)


@dataclass(frozen=True)
class BarRow:
    key: str
    label: str
    value: float
    detail: str = ""  # Shown before the total, for example the exposures or a share.
    parts: Parts = ()  # The filters that make up the value.


class BarRows(QWidget):
    """Labeled bars. Click one, or use the arrow keys and Enter, to choose it."""

    chosen = Signal(str)

    _LEAST, _MOST = 22.0, 54.0

    def __init__(self, name: str, *, only_what_fits: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name = name
        self._only_what_fits = only_what_fits
        self._rows: tuple[BarRow, ...] = ()
        self._checked: str | None = None
        self._hover = -1
        self._current = 0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(int(self._LEAST * 2))

    def rows(self) -> tuple[BarRow, ...]:
        return self._rows

    def set_rows(self, rows: Sequence[BarRow], checked: str | None = None) -> None:
        self._rows = tuple(rows)
        self._checked = checked
        self._hover = -1
        self._current = min(self._current, max(0, len(self._rows) - 1))
        if not self._only_what_fits:
            self.setMinimumHeight(int(self._LEAST * max(1, len(self._rows))))
        self.setAccessibleName(f"{self._name}: " + ". ".join(self._text(row) for row in self._rows))
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(260, int(30 * max(3, min(8, len(self._rows)))))

    @staticmethod
    def _text(row: BarRow) -> str:
        return ", ".join(part for part in (row.label, row.detail, format_hours(row.value)) if part)

    def _shown(self) -> int:
        return min(len(self._rows), max(1, int(self.height() // 26))) if self._only_what_fits else len(self._rows)

    def _row_height(self) -> float:
        return min(self._MOST, max(self._LEAST, self.height() / max(1, self._shown())))

    def _row_at(self, y: float) -> int:
        index = int(y // self._row_height())
        return index if 0 <= index < self._shown() else -1

    def _choose(self, index: int) -> None:
        if 0 <= index < self._shown():
            self._current = index
            self.chosen.emit(self._rows[index].key)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        index = self._row_at(event.position().y())
        if index != self._hover:
            self._hover = index
            self.setCursor(Qt.CursorShape.PointingHandCursor if index >= 0 else Qt.CursorShape.ArrowCursor)
            row = self._rows[index] if index >= 0 else None
            self.setToolTip("" if row is None else breakdown(row.label, row.parts) if len(row.parts) > 1 else self._text(row))
            self.update()

    def leaveEvent(self, _event: QEvent) -> None:  # type: ignore[override]
        self._hover = -1
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self._choose(self._row_at(event.position().y()))

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._rows:
            self._current = max(0, min(self._shown() - 1, self._current + (1 if event.key() == Qt.Key.Key_Down else -1)))
            self.update()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._choose(self._current)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        shown = self._rows[: self._shown()]
        if not shown:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = deck_theme()
        metrics = self.fontMetrics()
        pad, gap, width = 8.0, 12.0, float(self.width())
        widest = lambda texts: max((metrics.horizontalAdvance(text) for text in texts), default=0)  # noqa: E731
        names = min(widest(row.label for row in shown), width * 0.36)
        totals = widest(format_hours(row.value) for row in shown)
        details = min(widest(row.detail for row in shown), width * 0.34)
        left = pad + names + gap
        right = width - pad - totals - gap - (details + gap if details else 0)
        longest = max(row.value for row in shown) or 1.0
        height = self._row_height()
        middle, start, end = Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        for index, row in enumerate(shown):
            box = QRectF(0.5, index * height + 1, width - 1, height - 2)
            checked = row.key == self._checked
            focused = self.hasFocus() and index == self._current
            if checked or focused or index == self._hover:
                painter.setPen(QPen(colors.text if focused else colors.accent, 1.0) if checked or focused else Qt.PenStyle.NoPen)
                painter.setBrush(colors.tint if checked else colors.track)
                painter.drawRoundedRect(box, 6, 6)
            faded = self._checked is not None and not checked
            painter.setPen(colors.muted if faded else colors.text)
            painter.drawText(QRectF(pad, box.top(), names + 2, box.height()), middle | start, metrics.elidedText(row.label, Qt.TextElideMode.ElideRight, int(names + 2)))
            painter.drawText(QRectF(width - pad - totals, box.top(), totals, box.height()), middle | end, format_hours(row.value))
            if row.detail:
                painter.setPen(colors.muted)
                painter.drawText(QRectF(right + gap, box.top(), details + 2, box.height()), middle | end, metrics.elidedText(row.detail, Qt.TextElideMode.ElideRight, int(details + 2)))
            if right - left > 12:
                track = QRectF(left, box.center().y() - 3.5, right - left, 7)
                _bar(painter, track, colors.line if checked or index == self._hover else colors.track)
                filled = QRectF(track.left(), track.top(), max(7.0, track.width() * row.value / longest), 7)
                paint_parts(painter, pill(filled), filled, row.parts, faded=colors.panel if faded else None)


class MonthChart(QWidget):
    """Exposure per month, stacked by filter, or for one filter alone."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._months: list[tuple[int, int]] = []
        self._values: dict[tuple[int, int], dict[str, float]] = {}
        self._filter: str | None = None
        self._hover = -1

    def set_nights(self, nights: Sequence[DeckNight], span: tuple[date, date] | None, filter_name: str | None = None) -> None:
        """Keep the same span for every object, so months line up when the selection changes."""
        self._filter = filter_name
        self._values = {}
        for night in nights:
            if night.night == date.min:
                continue
            month = self._values.setdefault((night.night.year, night.night.month), {})
            for group in night.exposures:
                month[group.filter_name] = month.get(group.filter_name, 0.0) + group.total_seconds
        self._months = []
        if span is not None:
            year, month = span[0].year, span[0].month
            while (year, month) <= (span[1].year, span[1].month):
                self._months.append((year, month))
                year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        self._hover = -1
        name = "Exposure by month" if filter_name is None else f"{filter_name} exposure by month"
        self.setAccessibleName(f"{name}. " + ". ".join(f"{_MONTHS[m - 1]} {y}: {format_hours(self.total((y, m)))}" for y, m in self._months if self.total((y, m))))
        self.update()

    def parts(self, month: tuple[int, int]) -> Parts:
        values = self._values.get(month, {})
        return tuple((name, values[name]) for name in sorted(values, key=filter_rank) if self._filter in (None, name))

    def total(self, month: tuple[int, int]) -> float:
        return sum(seconds for _name, seconds in self.parts(month))

    def _scale(self) -> tuple[float, float]:
        """The value at the top of the plot, and the distance between grid lines."""
        tallest = max((self.total(month) for month in self._months), default=0.0) or 3600.0
        lines = 4 if self.height() > 210 else 2
        step = next((step for step in _STEPS if tallest / step <= lines), _STEPS[-1])
        return tallest * 1.04, step

    def _plot(self) -> QRectF:
        line = self.fontMetrics().height()
        top, step = self._scale()
        gutter = max((self.fontMetrics().horizontalAdvance(self._tick(step * n)) for n in range(1, int(top / step) + 1)), default=0) + 10
        return QRectF(gutter, line / 2 + 1, self.width() - gutter, max(20.0, self.height() - line / 2 - 2 * line - 9))

    @staticmethod
    def _tick(seconds: float) -> str:
        return f"{seconds / 3600:,.0f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"

    def tooltip(self, month: tuple[int, int]) -> str:
        title = f"{_MONTHS[month[1] - 1]} {month[0]}"
        parts = self.parts(month)
        return breakdown(title, parts) if parts else f"<b>{title}</b><br>Nothing imaged"

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        plot = self._plot()
        index = int((event.position().x() - plot.left()) // (plot.width() / max(1, len(self._months))))
        if not (plot.left() <= event.position().x() and 0 <= index < len(self._months) and event.position().y() <= plot.bottom() + 4):
            index = -1
        if index != self._hover:
            self._hover = index
            if index >= 0:
                QToolTip.showText(event.globalPosition().toPoint(), self.tooltip(self._months[index]), self)
            else:
                QToolTip.hideText()
            self.update()

    def leaveEvent(self, _event: QEvent) -> None:  # type: ignore[override]
        self._hover = -1
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        if not self._months:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors, metrics, plot = deck_theme(), self.fontMetrics(), self._plot()
        line = metrics.height()
        top, step = self._scale()
        for number in range(int(top / step) + 1):
            y = round(plot.bottom() - number * step / top * plot.height()) + 0.5
            painter.setPen(QPen(colors.line if number == 0 else colors.track, 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            if number:
                painter.setPen(colors.muted)
                painter.drawText(QRectF(0, y - line / 2, plot.left() - 10, line), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._tick(number * step))

        slot = plot.width() / len(self._months)
        bar = min(30.0, max(1.5, slot * 0.66))
        initials = slot >= metrics.horizontalAdvance("M") + 2
        year_end = -100.0
        for index, (year, month) in enumerate(self._months):
            x = plot.left() + index * slot
            hovered = index == self._hover
            if hovered:
                painter.fillRect(QRectF(x, plot.top(), slot, plot.height()), colors.track)
            height = self.total((year, month)) / top * plot.height()
            if height > 0:
                height = max(2.0, height)
                radius = min(4.0, bar / 2, height)
                box = QRectF(x + (slot - bar) / 2, plot.bottom() - height, bar, height)
                shape = QPainterPath()
                shape.moveTo(box.bottomLeft())
                shape.lineTo(box.left(), box.top() + radius)
                shape.quadTo(box.topLeft(), QPointF(box.left() + radius, box.top()))
                shape.lineTo(box.right() - radius, box.top())
                shape.quadTo(box.topRight(), QPointF(box.right(), box.top() + radius))
                shape.lineTo(box.bottomRight())
                shape.closeSubpath()
                paint_parts(painter, shape, box, self.parts((year, month)), upward=True)
            painter.setPen(colors.text if hovered else colors.muted)
            if initials:
                painter.drawText(QRectF(x, plot.bottom() + 4, slot, line), Qt.AlignmentFlag.AlignCenter, _MONTHS[month - 1][0])
            if index == 0 or month == 1:
                label = str(year)
                # A short first year gives way to the next one.
                room = (13 - month) * slot if index == 0 and len(self._months) > 13 - month else plot.right() - x
                if x > year_end and room >= metrics.horizontalAdvance(label) + 8:
                    painter.setPen(colors.muted)
                    y = plot.bottom() + 4 + (line if initials else 0)
                    painter.drawText(QPointF(x + (slot - metrics.horizontalAdvance("J")) / 2 if initials else x, y + metrics.ascent() + 1), label)
                    year_end = x + metrics.horizontalAdvance(label) + 8


class PictureBox(QWidget):
    """An object's whole picture, in its own shape."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._picture: QImage | None = None
        self._message = ""

    def shape_ratio(self) -> float:
        """Width divided by height."""
        return self._picture.width() / self._picture.height() if self._picture is not None else 1.5

    def set_picture(self, picture: QImage | None, message: str = "") -> None:
        self._message = message
        self._picture = picture if picture is not None and not picture.isNull() else None
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        box = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(box, 8, 8)
        painter.setClipPath(clip)
        painter.fillRect(box, QColor(SKY))
        if self._picture is None:
            painter.setPen(QColor("#9aa0a8"))
            painter.setFont(QFont(self.font()))
            painter.drawText(box.adjusted(8, 8, -8, -8), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._message)
            return
        scale = min(box.width() / self._picture.width(), box.height() / self._picture.height())
        width, height = self._picture.width() * scale, self._picture.height() * scale
        painter.drawImage(QRectF(box.center().x() - width / 2, box.center().y() - height / 2, width, height), self._picture)
