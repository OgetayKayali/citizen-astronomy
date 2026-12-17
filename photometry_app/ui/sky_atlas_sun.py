"""Timestamped white-light SDO/HMI browse observations and an offline photosphere."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from http.client import HTTPException
from io import BytesIO
import math
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QPointF, QRectF, QTimer, Signal, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRadialGradient

from photometry_app.core.sky_atlas_sun import daylight_rgb, night_luminance, solar_transmission
from photometry_app.ui.sky_atlas_landscape import terrain_covers

_ARCHIVE = "https://sdo.gsfc.nasa.gov/assets/img/browse/"
_FILE = re.compile(rb'href="(\d{8}_\d{6}_1024_HMII\.jpg)"', re.I)
_MAX_AGE = timedelta(hours=24)


def _read(url, limit):
    with urlopen(url, timeout=8) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized SDO response")
    return data


def extract_disk(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != (1024, 1024):
            raise ValueError("Unexpected HMI continuum image")
        gray = np.asarray(image.convert("L"))
    # Measure the two equatorial diameters. The UTC caption and observatory
    # branding are outside this crop. Keep the measured limb-darkening profile.
    def bounds(line):
        index = np.flatnonzero(line > 20)
        if not len(index) or not 850 <= index[-1]-index[0] <= 1010:
            raise ValueError("No complete solar limb")
        return int(index[0]), int(index[-1])
    left, right = bounds(gray[512])
    top, bottom = bounds(gray[:,512])
    if abs((right-left)-(bottom-top)) > 10:
        raise ValueError("Irregular solar limb")
    crop = gray[top:bottom+1,left:right+1].astype(np.float32)
    peak = np.percentile(crop, 98)
    if peak < 40:
        raise ValueError("Underexposed solar disk")
    return np.clip(crop/peak,0,1)**(1/2.2)


def fetch_observation(now):
    # The archive filename contains observation UTC. A latest-file HTTP date
    # can instead be a publication time, particularly during an outage.
    for date in (now.date(), (now-timedelta(days=1)).date()):
        base = _ARCHIVE + date.strftime("%Y/%m/%d/")
        try:
            listing = _read(base, 16*1024*1024)
        except HTTPError as error:
            if error.code == 404:
                continue
            raise
        for name in sorted(set(_FILE.findall(listing)), reverse=True):
            filename = name.decode("ascii")
            moment = datetime.strptime(filename[:15], "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
            if timedelta(0) <= now-moment <= _MAX_AGE:
                return moment, extract_disk(_read(base+filename, 2*1024*1024))
    raise ValueError("No recent SDO observation")


class SolarSurface(QObject):
    changed = Signal()
    def __init__(self, parent):
        super().__init__(parent)
        self.mode = "observed"
        self.observation = None
        self.failed = False
        self._retry = 0.
        self._future = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-sdo")
        pool = self._pool
        self.destroyed.connect(lambda: pool.shutdown(wait=False, cancel_futures=True))
        self._poll = QTimer(self, interval=200)
        self._poll.timeout.connect(self._finish)
        self._image_key = self._image = None
        self._levels = {}

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.changed.emit()

    def refresh(self, when):
        if (self.mode == "observed" and self._future is None and monotonic() >= self._retry
                and abs(datetime.now(UTC)-when) <= _MAX_AGE):
            self._future = self._pool.submit(fetch_observation, datetime.now(UTC))
            self._poll.start()
            self.changed.emit()

    def _finish(self):
        if not self._future.done():
            return
        try:
            self.observation = self._future.result()
            self.failed = False
        except (OSError, ValueError, EOFError, HTTPException):
            self.observation = None
            self.failed = True
        self._future = None
        self._poll.stop()
        self._image_key = None
        self._levels.clear()
        self._retry = monotonic() + (300 if self.failed else 1800)
        self.changed.emit()

    def usable(self, when):
        if self.mode != "observed" or self.observation is None:
            return False
        stamp = self.observation[0]
        return (abs(when-stamp) <= _MAX_AGE and
                abs(datetime.now(UTC)-when) <= _MAX_AGE and datetime.now(UTC)-stamp <= _MAX_AGE)

    def status(self, when):
        if self.mode == "spotless":
            return "Spotless photosphere · offline"
        if abs(datetime.now(UTC)-when) > _MAX_AGE:
            return "Spotless photosphere · outside the current observation window"
        if self.usable(when):
            return self.observation[0].strftime("SDO/HMI continuum · %d %b %Y %H:%M UTC")
        if self._future:
            return "Loading SDO/HMI · showing spotless Sun"
        if self.observation is not None:
            return "Spotless photosphere · no matching recent observation"
        return "SDO/HMI unavailable · showing spotless Sun" if self.failed else "Current white-light imagery from NASA SDO/HMI"

    def image(self, when, color, diameter=1024):
        if not self.usable(when):
            return None
        level = min(1024, 2**math.ceil(math.log2(max(8, diameter))))
        key = (self.observation[0], color, level)
        if key != self._image_key:
            if level not in self._levels:
                source = self.observation[1]
                gray = Image.fromarray(np.rint(source*255).astype(np.uint8))
                gray.thumbnail((level,level), Image.Resampling.LANCZOS)
                w,h = gray.size
                y,x = np.ogrid[:h,:w]
                r = np.hypot((x+.5-w/2)/(w/2),(y+.5-h/2)/(h/2))
                alpha = np.rint(255*np.clip((1-r)*min(h,w)/2+.5,0,1)).astype(np.uint8)
                self._levels[level] = np.asarray(gray), alpha
            gray, alpha = self._levels[level]
            h,w = gray.shape
            rgba = np.empty((h,w,4),dtype=np.uint8)
            palette = np.rint((np.arange(256)[:,None]/255)*color).astype(np.uint8)
            rgba[:,:,:3] = palette[gray]
            rgba[:,:,3] = alpha
            self._image = QImage(rgba.data,w,h,rgba.strides[0],QImage.Format.Format_RGBA8888).copy()
            self._image_key = key
        return self._image


def surface_exposure(field_width):
    # Adapt over logarithmic zoom, so equal wheel steps produce equal changes.
    t = min(1., max(0., math.log(6./field_width)/math.log(6./1.2)))
    return t*t*(3-2*t)


def lunar_surface_exposure(field_width):
    # The lunar disk starts resolving at 18 degrees and reaches its full
    # surface contrast at 3.6 degrees. Use the same curve for disk and glare.
    return surface_exposure(field_width / 3.)


@lru_cache(maxsize=64)
def _visible_disk_fraction_cached(dx, dy, dz, altitude, radius, terrain_fn_id):
    _ = terrain_fn_id
    if altitude - radius >= 12.:
        return 1.
    center = np.asarray((dx, dy, dz), dtype=np.float64)
    norm = float(np.linalg.norm(center))
    if norm > 1e-9:
        center = center / norm
    horizontal = np.cross(center, (0., 0., 1.))
    h_norm = float(np.linalg.norm(horizontal))
    if h_norm <= 1e-9:
        return 1. if center[2] >= 0.0 else 0.0
    horizontal /= h_norm
    vertical = np.cross(horizontal, center)
    visible = 0
    for i in range(24):
        angle = i*math.pi*(3-math.sqrt(5))
        offset = math.radians(radius)*math.sqrt((i+.5)/24)
        tangent = horizontal*math.cos(angle) + vertical*math.sin(angle)
        sample = center*math.cos(offset) + tangent*math.sin(offset)
        visible += not terrain_covers(sample)
    return visible/24


def _visible_disk_fraction(direction, altitude, radius):
    # Integrate the compact glare source over the apparent disk as it sets
    # behind the actual panorama. The sky's broad scattering persists.
    if altitude - radius >= 12.:
        return 1.
    return _visible_disk_fraction_cached(
        round(float(direction[0]), 3),
        round(float(direction[1]), 3),
        round(float(direction[2]), 3),
        round(float(altitude), 2),
        round(float(radius), 3),
        id(terrain_covers),
    )


def _sky_angles(scene, direction, w, h):
    x = (np.arange(w, dtype=np.float32) + np.float32(0.5 - w / 2.0)) * np.float32(math.radians(scene.field_width_deg) / w)
    y = (np.float32(h / 2.0 - 0.5) - np.arange(h, dtype=np.float32))[:, None] * np.float32(math.radians(scene.field_height_deg) / h)
    distance = np.hypot(x, y)
    a = np.cos(distance)
    b = np.where(distance > np.float32(1.0e-5), np.sin(distance) / np.where(distance > np.float32(1.0e-5), distance, np.float32(1.0)), np.float32(1.0))
    forward, right, up = scene.camera_forward, scene.camera_right, scene.camera_up
    z = a * np.float32(forward[2]) + b * (x * np.float32(right[2]) + y * np.float32(up[2]))
    fd = np.float32(forward[0] * direction[0] + forward[1] * direction[1] + forward[2] * direction[2])
    rd = np.float32(right[0] * direction[0] + right[1] * direction[1] + right[2] * direction[2])
    ud = np.float32(up[0] * direction[0] + up[1] * direction[1] + up[2] * direction[2])
    cosine = a * fd + b * (x * rd + y * ud)
    return z, np.clip(cosine, np.float32(-1.0), np.float32(1.0))


def _rgb_array_to_rgba_qimage(rgb: np.ndarray, w: int, h: int) -> QImage:
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()


class SolarRenderer:
    def __init__(self):
        self._sky_key = self._sky = None
        self._moon_key = self._moon_sky = None

    def moonlight(self, painter, scene, direction, project):
        light = scene.moonlight
        rect = scene.viewport_rect
        field = scene.field_width_deg
        landscape_exposure = 1. - lunar_surface_exposure(field)
        w = max(24,min(180,round(rect.width()/7)))
        h = max(20,min(125,round(rect.height()/7)))
        key = (
            w,
            h,
            round(scene.field_width_deg, 2),
            round(scene.field_height_deg, 2),
            tuple(round(v, 3) for v in scene.camera_forward),
            tuple(round(v, 3) for v in scene.camera_up),
            tuple(round(v, 3) for v in direction),
            round(light.sky * 255),
            round(landscape_exposure, 3),
            bool(scene.show_ground),
        )
        if key != self._moon_key:
            up, cosine = _sky_angles(scene, direction, w, h)
            # Broad molecular scattering and a narrower aerosol lobe. Evaluate
            # in sky coordinates so illumination persists when the Moon is offscreen.
            # When the horizon is hidden, omit the horizon-thickening band so the
            # lower hemisphere matches the upper hemisphere continuously.
            horizon = (
                np.exp(np.float32(-4.0) * np.maximum(np.float32(0.0), up))
                if scene.show_ground
                else np.float32(0.0)
            )
            scatter = (
                np.float32(0.42)
                + np.float32(0.18) * (cosine * cosine)
                + np.float32(0.50) * np.exp(np.float32(-5.0) * (np.float32(1.0) - cosine))
            ) * (np.float32(1.0) + np.float32(0.27) * horizon)
            sky = scatter[..., None] * np.array([34.0, 44.0, 62.0], dtype=np.float32)
            # A forward-scattering aureole anchored to the Moon. Use chord
            # distance so its angular width stays consistent while panning.
            if landscape_exposure > 1.0e-6:
                inv_half_width = np.float32(1.0 / max(1.0e-9, 1.0 - math.cos(math.radians(7.))))
                aureole_base = np.float32(1.0) + (np.float32(1.0) - cosine) * inv_half_width
                aureole = np.float32(1.0) / (aureole_base * np.sqrt(aureole_base))
                sky += (np.float32(landscape_exposure) * aureole[..., None]) * np.array([71.0, 83.0, 99.0], dtype=np.float32)
            rgb = np.rint(sky * np.float32(light.sky)).clip(0, 255).astype(np.uint8)
            self._moon_sky = _rgb_array_to_rgba_qimage(rgb, w, h)
            self._moon_key = key
        painter.save()
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect,self._moon_sky)
        # Compact glare fades when zooming in to inspect the existing lunar texture.
        state = scene.moon_state
        radius_deg = state.angular_diameter_deg/2
        radius = rect.width() * radius_deg / field
        extent = 2.8 * radius + .08 * rect.width()
        center = project(direction)
        strength = light.glare * landscape_exposure
        if center is not None and strength > .003:
            x,y = center
            box = QRectF(x-extent,y-extent,2*extent,2*extent)
            if rect.intersects(box):
                if scene.show_ground:
                    strength *= _visible_disk_fraction(direction, state.altitude_deg, radius_deg)
                gradient = QRadialGradient(x,y,extent)
                tint = solar_transmission(state.altitude_deg)
                rgb = [round(255*(c/tint[0])**.45) for c in tint]
                # Start the glare at the bright limb, as in the solar pass.
                # Its soft shoulder makes a small disk legible at landscape FOV.
                limb = radius / extent
                for t, alpha in ((0., 138), (.06, 121), (.18, 87), (.38, 40),
                                 (.65, 12), (.85, 3), (1., 0)):
                    gradient.setColorAt(limb + (1. - limb) * t, QColor(*rgb, round(alpha * strength)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(gradient)
                painter.drawEllipse(box)
        painter.restore()

    def sky(self, painter, scene, sun, light):
        if light.solar <= 0:
            return
        rect = scene.viewport_rect
        w = max(24,min(180,round(rect.width()/7)))
        h = max(20,min(125,round(rect.height()/7)))
        key = (w,h,scene.field_width_deg,scene.field_height_deg,scene.camera_forward,scene.camera_up,
               tuple(round(v,4) for v in sun.direction),round(light.night_fraction,4),bool(scene.show_ground))
        if key != self._sky_key:
            z,cosine = _sky_angles(scene, sun.direction, w, h)
            # Reduce the surrounding sky exposure when framing the resolved
            # photosphere. Zooming into an unrelated field keeps its daylight.
            separation = math.acos(np.clip(np.dot(scene.camera_forward, sun.direction), -1., 1.))
            framing = math.exp(-.5*(separation/math.radians(scene.field_width_deg))**2)
            gain = 2**(-8.*surface_exposure(scene.field_width_deg)*framing)
            effective_up = z if scene.show_ground else np.full_like(z, np.float32(0.5))
            rgb = daylight_rgb(effective_up,cosine,sun.altitude,light,gain)
            self._sky = _rgb_array_to_rgba_qimage(rgb, w, h)
            self._sky_key = key
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(light.solar / (light.solar + night_luminance(3)))
        painter.drawImage(rect,self._sky)
        painter.restore()

    def disk(self, painter, scene, sun, surface, project, atmosphere):
        if scene.show_ground and sun.altitude + sun.radius < 0:
            return
        rect = scene.viewport_rect
        field = scene.field_width_deg
        detail = surface_exposure(field)
        radius = rect.width()*sun.radius/field
        # The apparent limb is geometric. The eye/camera glare occupies a
        # larger fraction of the frame at landscape exposure and fades as
        # exposure adapts to the photosphere.
        glare = atmosphere and detail < 1.
        extent = radius*2.8 + rect.width()*.075 if glare else radius
        dot = np.dot(scene.camera_forward,sun.direction)
        margin_deg = extent*field/rect.width()
        if dot < math.cos(math.radians(min(180.,math.hypot(field,scene.field_height_deg)/2+margin_deg))):
            return
        center = project(sun.direction)
        if center is None:
            return
        x,y = center
        if not rect.intersects(QRectF(x-extent,y-extent,2*extent,2*extent)):
            return
        trans = solar_transmission(sun.altitude) if atmosphere else (1.,1.,1.)
        color = tuple(round(255*(v/trans[0])**.45) for v in trans)
        painter.save()
        painter.translate(x,y)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if glare:
            visible = _visible_disk_fraction(sun.direction, sun.altitude, sun.radius) if scene.show_ground else 1.
            strength = visible*(1-detail)
            if strength > 0:
                gradient = QRadialGradient(0., 0., extent)
                edge = radius/extent
                # Compact forward glare joins the clipped photosphere to the
                # broad aureole already present in the directional sky pass.
                for distance, alpha, white in ((0.,248,.84),(.08,222,.65),(.22,154,.34),
                                                (.42,79,.14),(.68,24,.04),(1.,0,0.)):
                    rgb = [round(c+(255-c)*white) for c in color]
                    gradient.setColorAt(edge+(1-edge)*distance, QColor(*rgb, round(.46*alpha*strength)))
                # Glare adds light. Alpha-over can paint a darker ring on an
                # already bright circumsolar sky.
                painter.save()
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                painter.setBrush(gradient)
                painter.drawEllipse(QPointF(0,0),extent,extent)
                painter.restore()
        body = QRectF(-radius,-radius,2*radius,2*radius)
        if detail < 1.:
            painter.setBrush(Qt.GlobalColor.white)
            # Let the antialiased surface image carry the limb at close zoom.
            inset = detail / scene.device_pixel_ratio
            painter.drawEllipse(body.adjusted(inset,inset,-inset,-inset))
        if field <= 9.:
            surface.refresh(scene.observation_time_utc)
        image = (surface.image(scene.observation_time_utc,color,2*radius*scene.device_pixel_ratio)
                 if detail > 0. else None)
        painter.setOpacity(painter.opacity()*detail)
        if image is not None:
            # HMI browse disks have solar north up. Project the IAU solar
            # rotation pole tangent to the disk into this camera's screen.
            ra,dec = map(math.radians,(286.13,63.87))
            pole = np.asarray(scene.equatorial_to_horizon_matrix) @ (math.cos(dec)*math.cos(ra),math.cos(dec)*math.sin(ra),math.sin(dec))
            direction = np.array(sun.direction)
            tangent = pole - np.dot(pole,direction)*direction
            tip = direction+.001*tangent
            projected_tip = project(tuple(tip/np.linalg.norm(tip)))
            if projected_tip is not None:
                tx,ty = projected_tip
                painter.rotate(math.degrees(math.atan2(tx-x,y-ty)))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(body,image)
        elif detail > 0.:
            gradient = QRadialGradient(0,0,radius)
            for r in (0.,.4,.7,.85,.94,.98,1.):
                intensity = (.4+.6*math.sqrt(1-r*r))**(1/2.2)
                gradient.setColorAt(r,QColor(*(round(c*intensity) for c in color)))
            painter.setBrush(gradient)
            painter.drawEllipse(body)
        painter.restore()
        if radius < 12 and not (scene.show_ground and terrain_covers(sun.direction)):
            painter.save()
            label = QPointF(x+radius+5, y-3)
            painter.setPen(QColor(24,32,45,210))
            painter.drawText(label+QPointF(1,1), "Sun")
            painter.setPen(QColor(252,246,225))
            painter.drawText(label, "Sun")
            painter.restore()
