"""Project, draw and pick moving bodies independently of the stellar catalog."""
from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient, QTransform

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.core.sky_atlas_bodies import BODIES, atlas_body
from photometry_app.core.sky_atlas_ephemeris import AU_KM, BodyState
from .planet_surfaces import disk_image
from .planet_surfaces.maps import jupiter_cloud_offset


@dataclass(frozen=True, slots=True)
class ProjectedBody:
    state: BodyState
    obj: SkyAtlasObject
    x: float
    y: float
    radius: float
    pole: float
    sun: float
    alpha: float
    label: bool
    enabled: bool
    obscured: QPainterPath | None = None
    gas_axis: float | None = None  # screen angle from positive x toward positive y
    dust_axis: float | None = None

    @property
    def extent(self):
        return self.radius * (2.27 if self.state.body.id == 699 else 1.)

    @property
    def minor_radius(self):
        latitude = self.state.latitude
        return self.radius * math.hypot(math.sin(latitude), self.state.body.polar_ratio * math.cos(latitude))

    def limb(self):
        path = QPainterPath()
        path.addEllipse(QPointF(), self.radius, self.minor_radius)
        return QTransform().translate(self.x, self.y).rotateRadians(self.pole).map(path)

    def contains(self, x, y):
        s, c = math.sin(self.pole), math.cos(self.pole)
        dx, dy = x - self.x, y - self.y
        a, b = dx*c + dy*s, dy*c - dx*s
        tilt = abs(math.sin(self.state.latitude))
        if math.hypot(a / self.radius, b / self.minor_radius) <= 1.:
            return True
        if self.state.body.id == 699 and tilt > .001:
            ring = math.hypot(a, b / tilt) / self.radius
            return 1.236 <= ring <= 1.951 or 2.025 <= ring <= 2.269
        return False


def minimum_field_width(body):
    """Allow a sub-arcsecond disk to resolve without changing other zoom limits."""
    primary = BODIES[body.parent_id] if body and body.parent_id else body
    return .0005 if primary and primary.mpc_number else .05


def system_width(states, selected, rect):
    """Field centered on the primary, fitting the full system at any camera roll."""
    primary = states.get(selected.parent_id or selected.id)
    if primary is None:
        return None
    if selected.comet:
        return primary, 5.
    extent = primary.diameter_arcsec * (1.135 if primary.body.id == 699 else .5)
    satellites = [s for s in states.values() if s.body.parent_id == primary.body.id]
    for moon in satellites:
        extent = max(extent, moon.separation + moon.diameter_arcsec * .5)
    padding = 1.15 if satellites else 1.65
    width = 2 * padding * extent / 3600 * max(1., rect.width() / max(1, rect.height()))
    return primary, max(minimum_field_width(primary.body), width)


def _project_axis(canvas, project, state, center, pa):
    """Carry a north-through-east ICRF bearing through the actual camera roll."""
    if pa is None:
        return None
    ra, dec = math.radians(state.ra_deg), math.radians(state.dec_deg)
    step = 1.e-5
    lat = math.asin(max(-1., min(1., math.sin(dec)*math.cos(step)
                                    + math.cos(dec)*math.sin(step)*math.cos(pa))))
    delta = math.atan2(math.sin(pa)*math.sin(step)*math.cos(dec),
                       math.cos(step) - math.sin(dec)*math.sin(lat))
    end = project(canvas._equatorial_to_horizon_vector(math.degrees(ra + delta), math.degrees(lat)))
    return math.atan2(end[1] - center[1], end[0] - center[0]) if end else None


def project_bodies(canvas, rect, moon_state):
    states = canvas._planet_states
    if not states:
        return ()
    selected = atlas_body(canvas.selected_object())
    hovered = atlas_body(canvas._hovered_object)
    project = canvas._make_horizon_unclipped_projector(rect)
    scale = rect.width() / max(canvas._field_width_deg, 1e-6)
    sun = canvas._sun
    zoom = canvas._field_width_deg
    projected = []
    # Compute the silhouette even with the primary's filter off. A moon
    # emerging from behind its planet has the same visible area for picking.
    partial_parents = {s.body.parent_id for s in states.values() if s.partial}
    limbs = {}
    foreground = [(sun.direction, sun.radius, AU_KM)]
    if moon_state is not None:
        lunar = canvas._horizon_vector_from_az_alt(moon_state.azimuth_deg, moon_state.altitude_deg)
        foreground.append((lunar, moon_state.angular_diameter_deg * .5, 0.))
    for state in states.values():
        body = state.body
        active = body == selected or body == hovered
        if state.occulted:
            continue
        obj = state.as_object()
        enabled = canvas._is_object_enabled_by_filter(obj)
        if not enabled and body != selected and body.id not in partial_parents:
            continue
        radius = 4. if body.comet else state.diameter_arcsec * scale / 7200
        direction = canvas._equatorial_to_horizon_vector(state.ra_deg, state.dec_deg)
        center = project(direction)
        margin = max(10, radius * 2.3)
        if center is None or not rect.adjusted(-margin, -margin, margin, margin).contains(*center):
            continue
        solar_overlap = canvas._vector_dot(direction, sun.direction) >= math.cos(math.radians(sun.radius))
        obscured = limbs.get(body.parent_id) if state.partial else None
        extent = 0. if body.comet else radius * (2.27 if body.id == 699 else 1.) / scale
        hidden = False
        for axis, angular_radius, distance in foreground:
            if state.distance_km <= distance:
                continue
            cosine = canvas._vector_dot(direction, axis)
            if cosine < math.cos(math.radians(angular_radius + extent)):
                continue
            if cosine >= math.cos(math.radians(max(0., angular_radius - extent))):
                hidden = True
                break
            disk_center = project(axis)
            if disk_center is not None:
                disk = QPainterPath()
                disk.addEllipse(QPointF(*disk_center), angular_radius * scale, angular_radius * scale)
                obscured = disk if obscured is None else obscured.united(disk)
        if hidden:
            continue
        x, y = center
        magnitude = state.magnitude
        if body.parent_id:
            parent = states[body.parent_id]
            spacing = state.separation * scale / 3600
            # A transit can be resolved even with no center-to-center separation.
            clarity = max(spacing, parent.diameter_arcsec * scale / 3600 if state.transiting else 0)
            alpha = min(1., max(0., (clarity - 3) / 4))
            label = zoom < 1.25 and clarity > 10
        else:
            alpha = 1.
            label = zoom < 20 or (magnitude is None or magnitude < 5.5) and zoom < 160
        atmosphere = canvas.atmosphere_enabled() and not solar_overlap
        if body.comet and magnitude is None:
            alpha = 0.
        if atmosphere or body.mpc_number or body.comet:
            loss = canvas._sunlight.magnitude_loss + canvas._moonlight.magnitude_loss if atmosphere else 0.
            # Wide-field glare recedes with increasing magnification.
            alpha *= min(1., max(0., (7.5 - (magnitude if magnitude is not None else 5.)
                                          - loss + 3 * max(0., math.log2(30. / zoom))) / 2))
        if active:
            alpha = 1.
            label = True
        if alpha < .015 and body.id not in partial_parents:
            continue
        pole, light = 0., 0.
        gas = dust = None
        if body.comet:
            # Bearing guides are schematic. Avoid implying activity for
            # distant, unselected comets or simulating a physical tail length.
            if active or (zoom < 35 and state.heliocentric_au < 4 and magnitude < 13):
                gas = _project_axis(canvas, project, state, center, state.gas_pa)
                dust = _project_axis(canvas, project, state, center, state.dust_pa)
        elif radius > .7:
            north = project(canvas._equatorial_to_horizon_vector(state.ra_deg, state.dec_deg + .001))
            east = project(canvas._equatorial_to_horizon_vector(state.ra_deg + .001, state.dec_deg))
            if north and east:
                angle = math.atan2(north[0]-x, y-north[1])
                sign = 1 if (east[0]-x)*(y-north[1]) + (east[1]-y)*(north[0]-x) > 0 else -1
                pole = angle + sign * state.pole_pa
                light = sign * (state.sun_pa - state.pole_pa)
        item = ProjectedBody(state, obj, x, y, radius, pole, light, alpha,
                             label and alpha >= .55, enabled, obscured, gas, dust)
        if body.id in partial_parents:
            limbs[body.id] = item.limb()
        if alpha >= .015 and (enabled or body == selected):
            projected.append(item)
    return tuple(sorted(projected, key=lambda p: -p.state.distance_km))


def pick_body(projected, x, y, *, exact=False):
    closest, separation = None, 8.
    for item in reversed(projected):
        if not item.enabled or (item.obscured is not None and item.obscured.contains(QPointF(x, y))):
            continue
        if item.contains(x, y):
            return item.obj
        d = math.hypot(item.x-x, item.y-y)
        if not exact and d < separation:
            closest, separation = item.obj, d
    return closest


def surface_longitude(state):
    if state.body.id == 599:
        offset, _ = jupiter_cloud_offset(state.emission_time)
        return state.rotation + offset
    return state.rotation


def _draw_comet(painter, item):
    """Distinct fading guides with axes at the computed position angles."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setOpacity(item.alpha)
    mag = item.state.magnitude
    strength = .25 if mag is None else max(.15, min(1., (16. - mag) / 12.))
    length = 44 + 80 * strength
    for angle, reach, width, rgb in (
        (item.dust_axis, length * .78, .14, (247, 216, 160)),
        (item.gas_axis, length, .035, (123, 193, 255)),
    ):
        if angle is None:
            continue
        painter.save()
        painter.rotate(math.degrees(angle))
        if item.state.heliocentric_au >= 4. or mag is None or mag >= 13:
            painter.setPen(QPen(QColor(*rgb, 165), 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(7., 0.), QPointF(reach, 0.))
            painter.restore()
            continue
        # Layer soft-edged fans, centered on each bearing.
        for fraction in (1., .72, .45, .23):
            ramp = QLinearGradient(0., 0., reach, 0.)
            ramp.setColorAt(0., QColor(*rgb, 90))
            ramp.setColorAt(.45, QColor(*rgb, 35))
            ramp.setColorAt(1., QColor(*rgb, 0))
            painter.setBrush(ramp)
            half = reach * width * fraction
            fan = QPainterPath()
            fan.moveTo(0., -1.5)
            fan.lineTo(reach, -half)
            fan.lineTo(reach, half)
            fan.lineTo(0., 1.5)
            fan.closeSubpath()
            painter.drawPath(fan)
        painter.restore()
    size = 5. + 10. * strength
    coma = QRadialGradient(QPointF(), size)
    coma.setColorAt(0., QColor("#f4fffa"))
    coma.setColorAt(.15, QColor(177, 252, 222, 210))
    coma.setColorAt(.4, QColor(117, 236, 202, 78))
    coma.setColorAt(1., QColor(87, 211, 169, 0))
    painter.setBrush(coma)
    painter.drawEllipse(QPointF(), size, size)


def draw_bodies(painter, projected, dpr):
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setPen(Qt.PenStyle.NoPen)
    for item in projected:
        if not item.enabled:
            continue
        state = item.state
        body = state.body
        r = item.radius
        diameter = 2 * r * dpr
        blend = 1. if state.transiting else min(1., max(0., (diameter - 3) / 5))
        painter.save()
        if item.obscured is not None:
            region = QPainterPath()
            margin = max(16., item.extent + 2)
            region.addRect(QRectF(item.x-margin, item.y-margin, 2*margin, 2*margin))
            painter.setClipPath(region.subtracted(item.obscured), Qt.ClipOperation.IntersectClip)
        painter.translate(item.x, item.y)
        if body.comet:
            _draw_comet(painter, item)
            painter.restore()
            continue
        if blend < 1:
            color = QColor(body.color)
            mag = state.magnitude if state.magnitude is not None else 5
            size = 1.55 if body.parent_id else max(1.35, min(4.6, 3.5 - .32 * mag))
            painter.setOpacity(item.alpha * (1-blend) * (.18 if state.eclipsed else 1.))
            glow = QRadialGradient(QPointF(), size * 3.2)
            glow.setColorAt(0., color.lighter(120))
            glow.setColorAt(.19, color)
            color.setAlpha(50)
            glow.setColorAt(.36, color)
            color.setAlpha(0)
            glow.setColorAt(1., color)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(), size*3.2, size*3.2)
        if blend > 0:
            pixels = min(512, max(16, 8 * math.ceil(diameter / 8)))
            # UV contrast on Venus and the near-IR terrain of Titan are
            # accessible in the archive. In visible light both are veiled.
            image = disk_image(body.name, pixels, state.latitude, state.phase, item.sun,
                               surface_longitude(state), body.polar_ratio, body.color,
                               use_map=state.oriented and body.id not in (299, 606),
                               shadows=state.shadows)
            half = r * image.width() / pixels
            painter.rotate(math.degrees(item.pole))
            painter.setOpacity(item.alpha * blend)
            painter.drawImage(QRectF(-half, -half, 2*half, 2*half), image)
            if state.eclipsed:
                painter.setBrush(QColor(8, 10, 15, 225))
                painter.drawEllipse(QPointF(), r, r)
        painter.restore()
    painter.restore()
