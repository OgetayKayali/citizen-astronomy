"""Selected-object identity and a compact, site-specific altitude chart for Sky Atlas."""
from collections import OrderedDict
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, time, timedelta
from functools import lru_cache
from importlib import resources
import json
import math
import re

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from photometry_app.core.variable_ephemeris import _observer_location, _resolve_timezone, _sample_tonight_schedule

_GREEK = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split()
_SYMBOLS = "αβγδεζηθικλμνξοπρστυφχψω"
_BAYER = re.compile(r"^(" + "|".join(_GREEK + list(_SYMBOLS) + ["a"]) +
                    r")([0-9¹²³]*)\s+(.+)$", re.I)


@lru_cache(maxsize=1)
def _constellation_designations():
    path = resources.files("photometry_app").joinpath("data/constellations.json")
    with path.open(encoding="utf-8") as stream:
        features = json.load(stream)["features"]
    names = {}
    for feature in features:
        entry = feature["properties"]
        for spelling in (entry["gen"], entry["desig"]):
            names[spelling.casefold()] = entry["desig"]
    return names


def _bayer_key(name):
    match = _BAYER.fullmatch(name)
    if match:
        greek, component, constellation = match.groups()
        abbreviation = _constellation_designations().get(constellation.casefold())
        if abbreviation:
            greek = greek.casefold()
            symbol = _SYMBOLS[_GREEK.index(greek)] if greek in _GREEK else ("α" if greek == "a" else greek)
            return symbol, component.translate(str.maketrans("¹²³", "123")), abbreviation
    return None


def object_names(obj):
    seen = {obj.name.casefold()}
    aliases = []
    for alias in obj.aliases:
        alias = alias.strip()
        if alias and alias.casefold() not in seen:
            aliases.append(alias)
            seen.add(alias.casefold())
    if "star" not in obj.object_type.casefold():
        return obj.name, tuple(aliases)
    designation = next((name for name in (obj.name, *aliases) if _bayer_key(name)), None)
    if not designation:
        return obj.name, tuple(aliases)
    identity = _bayer_key(designation)
    title = obj.name if designation == obj.name else f"{obj.name} ({designation})"
    return title, tuple(alias for alias in aliases if _bayer_key(alias) != identity)


def category_color(kind):
    kind = kind.casefold()
    if "galax" in kind:
        return "#d7bcff"
    if "cluster" in kind or kind == "asterism":
        return "#f6d28f"
    if "nebula" in kind or "remnant" in kind:
        return "#8de4d2"
    if "star" in kind and "cloud" not in kind:
        return "#b7d9ff"
    if kind in ("natural satellite", "moon", "planet", "dwarf planet"):
        return "#f5c8a8"
    return "#b5cadc"


class ObjectCardScroll(QScrollArea):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("skyViewObjectPanel")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(265)
        self.content = QWidget()
        self.content.setObjectName("skyObjectContent")
        self.setWidget(self.content)

    def content_height(self, width):
        layout = self.content.layout()
        measured = layout.heightForWidth(width)
        return (measured if measured >= 0 else layout.sizeHint().height()) + 4


def _track(key):
    day, zone_name, lat, lon, elev, ra, dec, body = key
    zone = _zone(zone_name)
    start = datetime.combine(day, time(12), zone)
    end = datetime.combine(day + timedelta(days=1), time(12), zone)
    # Sample elapsed time in UTC so clock changes preserve both occurrences of a local hour.
    samples = _sample_tonight_schedule(start.astimezone(UTC), end.astimezone(UTC),
                                    _observer_location(lat, lon, elev), ra_deg=ra, dec_deg=dec,
                                    body=body, sample_count=289, include_moon=False)
    return samples if len(samples) > 1 and all(s.star_altitude_deg is not None for s in samples) else ()


def horizon_events(samples):
    rise, setting = [], []
    for a, b in zip(samples, samples[1:]):
        low, high = a.star_altitude_deg, b.star_altitude_deg
        if low is None or high is None:
            continue
        if (low < 0 <= high) or (low >= 0 > high):
            moment = a.local + (b.local - a.local) * (-low / (high - low))
            (rise if high > low else setting).append(moment)
    return rise, setting


def _highest_point(points):
    """Refine local maxima in sin(altitude), which stays smooth even at the zenith."""
    best_time, best_alt = max(points, key=lambda point: point[1])
    for i in range(1, len(points) - 1):
        left, middle, right = points[i - 1:i + 2]
        if i not in (1, len(points) - 2) and middle[1] < max(left[1], right[1]):
            continue
        before = (middle[0] - left[0]).total_seconds()
        after = (right[0] - middle[0]).total_seconds()
        a, b, c = (math.sin(math.radians(point[1])) for point in (left, middle, right))
        slope_left, slope_right = (b - a) / before, (c - b) / after
        quadratic = (slope_right - slope_left) / (before + after)
        if quadratic >= 0:
            continue
        slope = slope_left + quadratic * before
        offset = -slope / (2 * quadratic)
        if -before < offset < after:
            height = math.degrees(math.asin(min(1.0, max(-1.0, b + slope * offset / 2))))
            if height > best_alt:
                best_time, best_alt = middle[0] + timedelta(seconds=offset), height
    return best_time, best_alt


def _reading(point, zone):
    moment, altitude = point
    local = (moment + timedelta(seconds=30)).astimezone(zone)
    return f"{altitude:.1f}°  ·  {local:%a %H:%M %Z}"


class AltitudePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.samples = ()
        self.zone = UTC
        self.now = None
        self.peak = self.hovered = None
        self._points = []
        self._empty_message = ""
        self.setMouseTracking(True)
        self.setMinimumHeight(142)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Overnight altitude")

    def set_samples(self, samples, empty_message=""):
        self.samples = samples
        self.hovered = self.peak = None
        self._empty_message = empty_message
        self._points = [(s.local, s.star_altitude_deg) for s in samples]
        if self._points:
            self.peak = _highest_point(self._points)
            index = bisect_left(self._points, (self.peak[0],))
            if self._points[index][0] == self.peak[0]:
                self._points[index] = self.peak
            else:
                self._points.insert(index, self.peak)
            minimum = min(point[1] for point in self._points)
            self._floor = min(0, math.floor(minimum / 30) * 30)
            start, end = self._points[0][0], self._points[-1][0]
            self._curve = QPainterPath()
            self._shades = []
            for i, (moment, altitude) in enumerate(self._points):
                point = QPointF((moment - start) / (end - start), -altitude)
                if i == 0:
                    self._curve.moveTo(point)
                else:
                    self._curve.lineTo(point)
            for sample in samples[:-1]:
                sun = sample.sun_altitude_deg
                shade = "#352f29" if sun >= 0 else "#263144" if sun > -18 else "#101c30"
                if not self._shades or self._shades[-1][1] != shade:
                    self._shades.append((sample.local, shade))
        self.update()

    def _plot_rect(self):
        return QRectF(34, 9, self.width() - 45, self.height() - 33)

    def mouseMoveEvent(self, event):
        box = self._plot_rect()
        position = event.position()
        if not self._points or not box.contains(position):
            self._clear_hover()
            return
        first, last = self._points[0], self._points[-1]
        fraction = (position.x() - box.left()) / box.width()
        moment = first[0] + (last[0] - first[0]) * fraction
        index = min(max(1, bisect_left(self._points, (moment,))), len(self._points) - 1)
        (t0, a0), (t1, a1) = self._points[index - 1:index + 1]
        self.hovered = moment, a0 + (a1 - a0) * ((moment - t0) / (t1 - t0))
        self.update()

    def _clear_hover(self):
        if self.hovered is not None:
            self.hovered = None
            self.update()

    def leaveEvent(self, event):
        self._clear_hover()
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        if not self.samples:
            p.setPen(QColor("#becbda"))
            p.drawText(self.rect().adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._empty_message)
            p.end()
            return
        box = self._plot_rect()
        first, last = self.samples[0].local, self.samples[-1].local
        def x(when):
            return box.left() + (when-first)/(last-first)*box.width()
        def y(alt):
            return box.top() + (90 - alt) / (90 - self._floor) * box.height()
        for i, (start, shade) in enumerate(self._shades):
            end = self._shades[i + 1][0] if i + 1 < len(self._shades) else last
            p.fillRect(QRectF(x(start), box.top(), x(end) - x(start), box.height()), QColor(shade))
        ticks = (self._floor, 0, 45, 90) if self._floor < 0 else (0, 45, 90)
        for alt in ticks:
            p.setPen(QColor("#73849a" if alt == 0 else "#344355"))
            p.drawLine(QPointF(box.left(),y(alt)),QPointF(box.right(),y(alt)))
            p.setPen(QColor("#b9c9dc"))
            p.drawText(QRectF(0,y(alt)-8,30,16),Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,f"{alt}°")
        p.save()
        p.setClipRect(box.adjusted(-1,-1,1,0))
        transform = QTransform().translate(box.left(), y(0)).scale(box.width(), box.height() / (90 - self._floor))
        path = transform.map(self._curve)
        p.setPen(QPen(QColor("#82deed"),2.4))
        p.drawPath(path)
        if self._floor < 0:
            p.save()
            p.setClipRect(QRectF(box.left(), y(0), box.width(), box.bottom() - y(0)))
            p.setPen(QPen(QColor("#899daf"), 2.4))
            p.drawPath(path)
            p.restore()
        if self.now and first <= self.now <= last:
            p.setPen(QPen(QColor("#e0e9f4"),1,Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x(self.now),box.top()),QPointF(x(self.now),box.bottom()))
        p.restore()
        moment, altitude = self.peak
        p.setPen(QPen(QColor("#132031"), 1.5))
        p.setBrush(QColor("#f3cc84"))
        p.drawEllipse(QPointF(x(moment), y(altitude)), 4.5, 4.5)
        p.setPen(QColor("#becbda"))
        for offset in range(0, 25, 6):
            local = first.astimezone(self.zone) + timedelta(hours=offset)
            left = min(self.width()-42, x(local.astimezone(UTC))-21)
            p.drawText(QRectF(left,box.bottom()+3,42,17),Qt.AlignmentFlag.AlignCenter,local.strftime("%H:%M"))
        if self.hovered:
            moment, altitude = self.hovered
            point = QPointF(x(moment), y(altitude))
            p.setPen(QPen(QColor("#c1d5e2"), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(point.x(), box.top()), QPointF(point.x(), box.bottom()))
            p.setPen(QPen(QColor("#163049"), 1.5))
            p.setBrush(QColor("#eefbff"))
            p.drawEllipse(point, 4, 4)
            text = _reading(self.hovered, self.zone)
            width = p.fontMetrics().horizontalAdvance(text) + 16
            left = min(max(box.left(), point.x() - width / 2), box.right() - width)
            top = point.y() - 30 if point.y() - box.top() >= 32 else point.y() + 7
            bubble = QRectF(left, top, width, 23)
            p.setPen(QColor("#7695a9"))
            p.setBrush(QColor("#142231"))
            p.drawRoundedRect(bubble, 4, 4)
            p.setPen(QColor("#eefbff"))
            p.drawText(bubble, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


@lru_cache(maxsize=16)
def _zone(name):
    return _resolve_timezone(name)


class ObjectNightPanel(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self._key = self._future = self._running = None
        self._initialized = False
        self._cache = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sky-object-night")
        self.destroyed.connect(lambda *_, pool=self._pool: pool.shutdown(wait=False,cancel_futures=True))
        self._poll = QTimer(self)
        self._poll.setInterval(65)
        self._poll.timeout.connect(self._finish)
        layout = QVBoxLayout(self)
        layout.setSpacing(5)
        layout.setContentsMargins(0,6,0,0)
        row = QHBoxLayout()
        heading = QLabel("Overnight altitude")
        heading.setObjectName("nightHeading")
        row.addWidget(heading)
        row.addStretch()
        self.date = QLabel()
        self.date.setObjectName("nightDate")
        row.addWidget(self.date)
        layout.addLayout(row)
        self.peak_label = QLabel()
        self.peak_label.setObjectName("nightPeak")
        layout.addWidget(self.peak_label)
        self.chart = AltitudePlot()
        layout.addWidget(self.chart)
        self.events = QLabel()
        self.events.setObjectName("nightEvents")
        self.events.setWordWrap(True)
        layout.addWidget(self.events)
        self.peak_label.hide()
        self.events.hide()

    def set_target(self, obj, canvas, zone_name):
        key = None
        if obj is not None and canvas is not None and canvas._observer_site_configured:
            zone = _zone(zone_name)
            now = canvas._observation_time_utc
            local = now.astimezone(zone)
            day = local.date() - timedelta(days=int(local.hour < 12))
            body = obj.name.casefold() if obj.catalog.casefold() == "solar system" else None
            key = (day,zone_name,canvas._observer_latitude_deg,canvas._observer_longitude_deg,
                   canvas._observer_elevation_m,None if body else obj.ra_deg,None if body else obj.dec_deg,body)
            if self.chart.now is None or abs((now-self.chart.now).total_seconds()) >= 60 or key != self._key:
                self.chart.now = now
                self.chart.update()
            self.chart.zone = zone
        if self._initialized and key == self._key:
            return
        self._initialized = True
        self._key = key
        if key:
            tomorrow = day + timedelta(days=1)
            begin = day.strftime("%d" if day.month == tomorrow.month else "%d %b")
            start_zone = datetime.combine(day, time(12), zone).tzname()
            end_zone = datetime.combine(tomorrow, time(12), zone).tzname()
            zone_label = start_zone if start_zone == end_zone else f"{start_zone}/{end_zone}"
            self.date.setText(f"{begin}–{tomorrow:%d %b} · {zone_label}")
        else:
            self.date.clear()
        if key not in self._cache:
            message = "Calculating altitude…" if key else "Choose an observing site in Location to see the overnight chart."
            self._display((), message)
        if key:
            self._request()

    def _request(self):
        if self._key in self._cache:
            self._display(self._cache[self._key])
        elif self._future is None:
            self._running = self._key
            self._future = self._pool.submit(_track,self._key)
            self._poll.start()

    def _finish(self):
        if not self._future.done():
            return
        try:
            samples = self._future.result()
        except Exception:
            samples = ()
        self._future = None
        self._poll.stop()
        self._cache[self._running] = samples
        if len(self._cache) > 8:
            self._cache.popitem(last=False)
        if self._key == self._running:
            self._display(samples)
        elif self._key and self._key not in self._cache:
            self._request()

    def _display(self, samples, empty_message="Altitude unavailable for this object."):
        self.chart.set_samples(samples, empty_message)
        summary = ""
        peak = ""
        if samples:
            peak = f"Peak  {_reading(self.chart.peak, self.chart.zone)}"
            rise, setting = horizon_events(samples)
            if rise or setting:
                crossings = sorted([(t, "Rise") for t in rise] + [(t, "Set") for t in setting])
                summary = "     ·     ".join(f"{label}  {t.astimezone(self.chart.zone):%a %H:%M}" for t, label in crossings)
        self.peak_label.setText(peak)
        self.peak_label.setVisible(bool(peak))
        self.events.setText(summary)
        self.events.setVisible(bool(summary))
        self.chart.setAccessibleDescription(" ".join((peak, summary)).strip() or empty_message)
        self.updateGeometry()
        self._resize_card()

    def _resize_card(self):
        parent = self.parentWidget()
        while parent and not hasattr(parent, "reposition_overlays"):
            parent = parent.parentWidget()
        if parent:
            parent.reposition_overlays()
