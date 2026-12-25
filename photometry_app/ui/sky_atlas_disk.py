"""Magnified view of the selected body, with optional optical transforms."""
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from photometry_app.core.sky_atlas_ephemeris import BodyState
from .planet_surfaces import disk_image
from .planet_surfaces.archive import CENTERS, reference_image
from .planet_surfaces.maps import jupiter_cloud_offset
from .sky_atlas_planets import ProjectedBody, draw_bodies, surface_longitude


def _offset(origin: BodyState, other: BodyState):
    """Tangent-plane offset in arcseconds, west right and ICRF north up.

    Displayed moon offsets use the equator of date. Here we need the same
    reference as the pole and light angles, especially during a transit.
    """
    delta = math.radians(other.ra_deg - origin.ra_deg)
    dec, target = math.radians(origin.dec_deg), math.radians(other.dec_deg)
    east = math.cos(target) * math.sin(delta)
    north = (math.cos(dec) * math.sin(target)
             - math.sin(dec) * math.cos(target) * math.cos(delta))
    return -3600 * math.degrees(east), -3600 * math.degrees(north)


def close_up(state, states, diameter):
    """Place a target at the origin, retaining transit disks and partial occultations."""
    if state.occulted or state.body.comet:
        return ()
    scale = diameter / state.diameter_arcsec

    def project(current, clip=None):
        x, y = _offset(state, current)
        return ProjectedBody(current, current.as_object(), x*scale, y*scale,
                             current.diameter_arcsec*scale/2, -current.pole_pa,
                             current.pole_pa - current.sun_pa, 1., False, True, clip)

    parent = states.get(state.body.parent_id)
    clip = project(parent).limb() if state.partial and parent else None
    items = [project(state, clip)]
    if state.body.parent_id is None:
        for moon in states.values():
            if moon.body.parent_id == state.body.id and not moon.occulted:
                if moon.separation < 1.7*state.diameter_arcsec:
                    items.append(project(moon, items[0].limb() if moon.partial else None))
    return tuple(sorted(items, key=lambda item: -item.state.distance_km))


def paint_disk(painter, rect, state, states, *, horizon=True, inverted=False, mirrored=False):
    """Use exactly the atlas disk shader and phases at a larger angular scale."""
    if state.occulted:
        return
    diameter = .91 * min(rect.width(), rect.height())
    if state.body.id == 699:
        diameter /= 2.3
    painter.save()
    try:
        painter.setClipRect(rect)
        painter.translate(rect.center())
        if mirrored:
            painter.scale(-1., 1.)
        if inverted:
            painter.rotate(180.)
        if horizon:
            painter.rotate(math.degrees(state.zenith_pa))
        draw_bodies(painter, close_up(state, states, diameter), painter.device().devicePixelRatioF())
    finally:
        painter.restore()


def _center(lon, lat):
    lon = math.remainder(lon, 360.)
    return f"Center  {abs(lon):.1f}°{'W' if lon < 0 else 'E'}  ·  {abs(lat):.1f}°{'S' if lat < 0 else 'N'}"


def facing_map(state, pixels):
    """Full light, body north up, using the same meridian as the chart."""
    if not state or not state.oriented or state.body.id not in CENTERS:
        return QImage()
    body = state.body
    return disk_image(body.name, pixels, state.latitude, 0., 0., surface_longitude(state),
                      body.polar_ratio, body.color)


class _DiskCanvas(QWidget):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setFixedHeight(188)
        self.setAccessibleName("Enlarged disk")

    def paintEvent(self, event):
        panel = self.panel
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("black"))
            if not panel.body:
                return
            state = panel.states.get(panel.body.id)
            if panel.archive or panel.facing:
                size = min(self.width(), self.height()) - 8
                pixels = round(size * self.devicePixelRatioF() / (2.3 if panel.body.id == 699 else 1))
                image = reference_image(panel.body, pixels) if panel.archive else facing_map(state, pixels)
                if not image.isNull():
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                    painter.drawImage(QRectF((self.width()-size)/2, (self.height()-size)/2, size, size), image)
                    return
                message = "Image unavailable"
            else:
                if state and not state.occulted:
                    paint_disk(painter, QRectF(self.rect()), state, panel.states,
                               horizon=panel.mode.currentIndex() == 0,
                               inverted=panel.invert.isChecked(), mirrored=panel.mirror.isChecked())
                    return
                message = "Occulted" if state else "Position unavailable"
            painter.setPen(QColor("#acbfd4"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)


class DiskPanel(QWidget):
    """Share the published frame with the sky, never request a second ephemeris."""
    def __init__(self, parent):
        super().__init__(parent)
        self.body = None
        self.photo_only = False
        self.states = {}
        self.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.mode = QComboBox()
        self.mode.addItems(["Horizon up", "North up", "Facing map", "Archive"])
        self.mode.setAccessibleName("Disk view")
        self.mode.setToolTip("Horizon up follows local vertical. North up uses celestial north. "
                             "Facing map shows the Earth-facing side in full light. "
                             "Archive shows a fixed reference image.")
        controls.addWidget(self.mode, 1)
        self.invert = QPushButton("180°")
        self.mirror = QPushButton("Mirror")
        for button, name in ((self.invert, "Rotate by 180°"), (self.mirror, "Reverse left and right")):
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setAccessibleName(name)
            button.setToolTip(name)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.canvas = _DiskCanvas(self)
        layout.addWidget(self.canvas)
        self.center = QLabel()
        self.center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.center.setWordWrap(True)
        layout.addWidget(self.center)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.invert.toggled.connect(self.canvas.update)
        self.mirror.toggled.connect(self.canvas.update)

    @property
    def archive(self):
        return self.photo_only or self.mode.currentIndex() == 3

    @property
    def facing(self):
        return not self.photo_only and self.mode.currentIndex() == 2

    def set_target(self, body, states):
        if body != self.body:
            self.photo_only = bool(body and body.parent_id == 999 and body.id not in CENTERS)
            for control in (self.mode, self.invert, self.mirror):
                control.setVisible(not self.photo_only)
        self.body = body
        self.states = states
        if not self.isHidden():
            self.refresh()

    def refresh(self):
        optics = not (self.archive or self.facing)
        self.invert.setEnabled(optics)
        self.mirror.setEnabled(optics)
        self.canvas.update()
        if self.body is None:
            return
        state = self.states.get(self.body.id)
        if self.archive:
            if self.photo_only:
                caption = "New Horizons flyby · July 2015"
            elif self.body.id == 607:
                caption = "Cassini flyby · False color, 2005"
            elif self.body.id in CENTERS:
                caption = "Fixed map · Body north up\n" + _center(*CENTERS[self.body.id])
            else:
                caption = "No surface map available"
        elif not state:
            caption = "Select Archive for a fixed view"
        elif not state.oriented:
            caption = "Surface orientation unknown"
        else:
            caption = _center(math.degrees(state.rotation), math.degrees(state.latitude))
            if self.facing:
                caption += "\nFull light · Body north up"
            elif self.body.id in (299, 606):
                caption += "\nVisible haze · Try Facing map"
            if self.body.id == 599 and jupiter_cloud_offset(state.emission_time)[1]:
                caption += "\nEstimated Red Spot drift"
            elif self.body.id in (599, 699, 799, 899):
                caption += "\nArchived clouds"
        self.center.setText(caption)
