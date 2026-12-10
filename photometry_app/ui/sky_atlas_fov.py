"""Camera/telescope FOV framing calculator and sky-projected reticle overlay for Sky Atlas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen


Vector3 = tuple[float, float, float]
ProjectorFn = Callable[[Vector3], tuple[float, float] | None]


@dataclass(frozen=True, slots=True)
class SkyAtlasSensorPreset:
    key: str
    label: str
    width_mm: float
    height_mm: float


SKY_ATLAS_SENSOR_PRESETS: tuple[SkyAtlasSensorPreset, ...] = (
    SkyAtlasSensorPreset("full_frame", "Full Frame / IMX455 (36.0 × 24.0 mm)", 36.0, 24.0),
    SkyAtlasSensorPreset("apsc_imx571", "APS-C / IMX571 (23.5 × 15.7 mm)", 23.5, 15.7),
    SkyAtlasSensorPreset("apsc_canon", "APS-C Canon (22.3 × 14.9 mm)", 22.3, 14.9),
    SkyAtlasSensorPreset("mft_imx294", "Micro 4/3 / IMX294 (17.3 × 13.0 mm)", 17.3, 13.0),
    SkyAtlasSensorPreset("imx533", "IMX533 Square (11.3 × 11.3 mm)", 11.3, 11.3),
    SkyAtlasSensorPreset("one_inch_imx183", '1" / IMX183 (13.2 × 8.8 mm)', 13.2, 8.8),
    SkyAtlasSensorPreset("imx585", '1/1.2" / IMX585 (11.1 × 6.3 mm)', 11.1, 6.3),
    SkyAtlasSensorPreset("imx178", '1/1.8" / IMX178 (7.4 × 5.0 mm)', 7.4, 5.0),
    SkyAtlasSensorPreset("medium_format", "Medium Format (43.8 × 32.9 mm)", 43.8, 32.9),
)


@dataclass(frozen=True, slots=True)
class SkyAtlasFovConfig:
    enabled: bool = False
    focal_length_mm: float = 500.0
    sensor_width_mm: float = 23.5
    sensor_height_mm: float = 15.7
    rotation_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class SkyAtlasFovMetrics:
    width_deg: float
    height_deg: float
    diagonal_deg: float
    half_tan_x: float
    half_tan_y: float

    @property
    def width_arcmin(self) -> float:
        return self.width_deg * 60.0

    @property
    def height_arcmin(self) -> float:
        return self.height_deg * 60.0

    @staticmethod
    def format_angle(angle_deg: float) -> str:
        value = max(0.0, float(angle_deg))
        if value >= 1.0:
            return f"{value:.2f}°"
        arcmin = value * 60.0
        if arcmin >= 1.0:
            return f"{arcmin:.1f}′"
        return f"{arcmin * 60.0:.0f}″"

    def compact_dimensions(self) -> str:
        return f"{self.format_angle(self.width_deg)} × {self.format_angle(self.height_deg)}"

    def detailed_summary(self) -> str:
        return (
            f"{self.width_deg:.2f}° × {self.height_deg:.2f}°  "
            f"({self.width_arcmin:.1f}′ × {self.height_arcmin:.1f}′) · "
            f"Diag {self.diagonal_deg:.2f}°"
        )


@dataclass(frozen=True, slots=True)
class SkyAtlasFovFrameGeometry:
    edges: tuple[tuple[QPointF, ...], ...]
    corners: tuple[QPointF | None, QPointF | None, QPointF | None, QPointF | None]
    center_px: QPointF | None
    top_mid_px: QPointF | None
    handle_px: QPointF | None
    handle_radius_px: float
    screen_width_px: float
    screen_height_px: float
    north_axis_px: tuple[float, float] | None
    east_axis_px: tuple[float, float] | None


def normalize_rotation_deg(angle_deg: float) -> float:
    normalized = float(angle_deg) % 360.0
    if abs(normalized - 360.0) <= 1.0e-6 or abs(normalized) <= 1.0e-6:
        return 0.0
    return normalized


def shortest_angle_delta_deg(current_deg: float, target_deg: float) -> float:
    """Return signed shortest angular difference in [-180, 180) from current_deg to target_deg."""
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def interpolate_fov_config(
    current: SkyAtlasFovConfig,
    target: SkyAtlasFovConfig,
    alpha: float,
) -> tuple[SkyAtlasFovConfig, bool]:
    """Smoothly blend FOV focal length, sensor dimensions, and shortest-arc rotation toward target."""
    t = max(0.0, min(1.0, float(alpha)))
    if not target.enabled or not current.enabled or t >= 1.0 - 1.0e-6:
        return target, True

    # Blend focal length in log space so angular magnification changes at a visually uniform pace.
    cur_f = max(1.0, float(current.focal_length_mm))
    tgt_f = max(1.0, float(target.focal_length_mm))
    next_f = math.exp(math.log(cur_f) + (math.log(tgt_f) - math.log(cur_f)) * t)

    cur_w = max(0.1, float(current.sensor_width_mm))
    tgt_w = max(0.1, float(target.sensor_width_mm))
    next_w = cur_w + (tgt_w - cur_w) * t

    cur_h = max(0.1, float(current.sensor_height_mm))
    tgt_h = max(0.1, float(target.sensor_height_mm))
    next_h = cur_h + (tgt_h - cur_h) * t

    rot_delta = shortest_angle_delta_deg(current.rotation_deg, target.rotation_deg)
    next_rot = normalize_rotation_deg(current.rotation_deg + rot_delta * t)

    settled = (
        abs(next_f - tgt_f) <= max(0.02, tgt_f * 1.0e-4)
        and abs(next_w - tgt_w) <= 0.005
        and abs(next_h - tgt_h) <= 0.005
        and abs(shortest_angle_delta_deg(next_rot, target.rotation_deg)) <= 0.03
    )
    if settled:
        return target, True
    return (
        SkyAtlasFovConfig(
            enabled=target.enabled,
            focal_length_mm=next_f,
            sensor_width_mm=next_w,
            sensor_height_mm=next_h,
            rotation_deg=next_rot,
        ),
        False,
    )


def compute_sky_atlas_fov(
    focal_length_mm: float,
    sensor_width_mm: float,
    sensor_height_mm: float,
) -> SkyAtlasFovMetrics:
    """Compute exact rectilinear angular FOV for a focal length and sensor size in mm."""
    f = max(1.0, float(focal_length_mm))
    w = max(0.1, float(sensor_width_mm))
    h = max(0.1, float(sensor_height_mm))
    half_tan_x = w / (2.0 * f)
    half_tan_y = h / (2.0 * f)
    half_tan_diag = math.hypot(w, h) / (2.0 * f)
    return SkyAtlasFovMetrics(
        width_deg=math.degrees(2.0 * math.atan(half_tan_x)),
        height_deg=math.degrees(2.0 * math.atan(half_tan_y)),
        diagonal_deg=math.degrees(2.0 * math.atan(half_tan_diag)),
        half_tan_x=half_tan_x,
        half_tan_y=half_tan_y,
    )


def matching_sensor_preset_key(sensor_width_mm: float, sensor_height_mm: float, *, tolerance: float = 0.05) -> str:
    w = float(sensor_width_mm)
    h = float(sensor_height_mm)
    for preset in SKY_ATLAS_SENSOR_PRESETS:
        if abs(preset.width_mm - w) <= tolerance and abs(preset.height_mm - h) <= tolerance:
            return preset.key
    return "custom"


def _dot(a: Vector3, b: Vector3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector3, b: Vector3) -> Vector3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(v: Vector3) -> Vector3:
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm <= 1.0e-12:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / norm
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _sky_tangent_north_west(
    forward: Vector3,
    camera_up: Vector3,
    north_celestial_pole_horizon: Vector3,
) -> tuple[Vector3, Vector3]:
    """Return local (celestial_north, celestial_west) tangent unit vectors at camera forward.

    Matches Sky Atlas's right-handed camera basis where `forward x up` points screen right
    (celestial West when celestial North is up).
    """
    f = _normalize(forward)
    ncp_dot = _dot(north_celestial_pole_horizon, f)
    north = (
        north_celestial_pole_horizon[0] - ncp_dot * f[0],
        north_celestial_pole_horizon[1] - ncp_dot * f[1],
        north_celestial_pole_horizon[2] - ncp_dot * f[2],
    )
    if math.sqrt(_dot(north, north)) <= 1.0e-6:
        up_dot = _dot(camera_up, f)
        north = (
            camera_up[0] - up_dot * f[0],
            camera_up[1] - up_dot * f[1],
            camera_up[2] - up_dot * f[2],
        )
    north = _normalize(north)
    west = _normalize(_cross(f, north))
    return north, west


def build_sky_fov_frame_geometry(
    config: SkyAtlasFovConfig,
    *,
    camera_forward: Vector3,
    camera_up: Vector3,
    north_celestial_pole_horizon: Vector3,
    project: ProjectorFn,
    viewport_rect: QRectF,
    edge_subdivisions: int = 24,
) -> SkyAtlasFovFrameGeometry | None:
    """Project the rotated tangent-plane camera FOV rectangle onto screen coordinates."""
    if not config.enabled:
        return None
    metrics = compute_sky_atlas_fov(
        config.focal_length_mm,
        config.sensor_width_mm,
        config.sensor_height_mm,
    )
    f = _normalize(camera_forward)
    north, west = _sky_tangent_north_west(f, camera_up, north_celestial_pole_horizon)
    pa_rad = math.radians(normalize_rotation_deg(config.rotation_deg))
    cos_pa = math.cos(pa_rad)
    sin_pa = math.sin(pa_rad)

    # Astronomical Position Angle East of North:
    # PA = 0° puts sensor +Y toward celestial North, PA = 90° puts sensor +Y toward celestial East (-west).
    sensor_up: Vector3 = (
        cos_pa * north[0] - sin_pa * west[0],
        cos_pa * north[1] - sin_pa * west[1],
        cos_pa * north[2] - sin_pa * west[2],
    )
    sensor_right: Vector3 = (
        cos_pa * west[0] + sin_pa * north[0],
        cos_pa * west[1] + sin_pa * north[1],
        cos_pa * west[2] + sin_pa * north[2],
    )

    tx = metrics.half_tan_x
    ty = metrics.half_tan_y

    def project_uv(u: float, v: float) -> QPointF | None:
        vec = _normalize(
            (
                f[0] + (u * tx) * sensor_right[0] + (v * ty) * sensor_up[0],
                f[1] + (u * tx) * sensor_right[1] + (v * ty) * sensor_up[1],
                f[2] + (u * tx) * sensor_right[2] + (v * ty) * sensor_up[2],
            )
        )
        pt = project(vec)
        return None if pt is None else QPointF(pt[0], pt[1])

    center_pt = project(f)
    center_px = None if center_pt is None else QPointF(center_pt[0], center_pt[1])

    steps = max(4, int(edge_subdivisions))
    corner_uvs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    edges: list[tuple[QPointF, ...]] = []
    for idx in range(4):
        u0, v0 = corner_uvs[idx]
        u1, v1 = corner_uvs[(idx + 1) % 4]
        pts: list[QPointF] = []
        for s in range(steps + 1):
            t = s / float(steps)
            p = project_uv(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t)
            if p is not None:
                pts.append(p)
        if len(pts) >= 2:
            edges.append(tuple(pts))

    corners = tuple(project_uv(u, v) for u, v in corner_uvs)
    top_mid_px = project_uv(0.0, 1.0)
    right_mid_px = project_uv(1.0, 0.0)
    left_mid_px = project_uv(-1.0, 0.0)
    bottom_mid_px = project_uv(0.0, -1.0)

    screen_width_px = 0.0
    if left_mid_px is not None and right_mid_px is not None:
        screen_width_px = math.hypot(right_mid_px.x() - left_mid_px.x(), right_mid_px.y() - left_mid_px.y())
    screen_height_px = 0.0
    if top_mid_px is not None and bottom_mid_px is not None:
        screen_height_px = math.hypot(top_mid_px.x() - bottom_mid_px.x(), top_mid_px.y() - bottom_mid_px.y())

    # Screen-space North and East unit directions at the center for live drag-to-rotate math.
    eps = 0.005
    north_probe = project(_normalize((f[0] + eps * north[0], f[1] + eps * north[1], f[2] + eps * north[2])))
    east_probe = project(_normalize((f[0] - eps * west[0], f[1] - eps * west[1], f[2] - eps * west[2])))
    north_axis_px: tuple[float, float] | None = None
    east_axis_px: tuple[float, float] | None = None
    if center_px is not None and north_probe is not None and east_probe is not None:
        nx, ny = north_probe[0] - center_px.x(), north_probe[1] - center_px.y()
        n_len = math.hypot(nx, ny)
        ex, ey = east_probe[0] - center_px.x(), east_probe[1] - center_px.y()
        e_len = math.hypot(ex, ey)
        if n_len > 1.0e-6 and e_len > 1.0e-6:
            north_axis_px = (nx / n_len, ny / n_len)
            east_axis_px = (ex / e_len, ey / e_len)

    # Interactive rotation handle placed 24 px outside the top-center of the sensor frame.
    # If the top edge extends near/beyond the viewport margin, pull the handle gently inside
    # along the top-axis ray so the user can still grab and rotate while zoomed in.
    handle_px: QPointF | None = None
    if center_px is not None and top_mid_px is not None:
        dx = top_mid_px.x() - center_px.x()
        dy = top_mid_px.y() - center_px.y()
        dist = math.hypot(dx, dy)
        if dist >= 10.0:
            ux, uy = dx / dist, dy / dist
            safe_rect = viewport_rect.adjusted(18.0, 18.0, -18.0, -18.0)
            candidate_handle = QPointF(top_mid_px.x() + ux * 24.0, top_mid_px.y() + uy * 24.0)
            if safe_rect.contains(candidate_handle):
                handle_px = candidate_handle
            elif safe_rect.contains(center_px):
                max_t = dist + 24.0
                for bound_t in (
                    (safe_rect.left() - center_px.x()) / ux if ux < -1.0e-6 else max_t,
                    (safe_rect.right() - center_px.x()) / ux if ux > 1.0e-6 else max_t,
                    (safe_rect.top() - center_px.y()) / uy if uy < -1.0e-6 else max_t,
                    (safe_rect.bottom() - center_px.y()) / uy if uy > 1.0e-6 else max_t,
                ):
                    if bound_t > 0.0:
                        max_t = min(max_t, bound_t)
                if max_t >= 28.0:
                    handle_px = QPointF(center_px.x() + ux * max_t, center_px.y() + uy * max_t)

    return SkyAtlasFovFrameGeometry(
        edges=tuple(edges),
        corners=(corners[0], corners[1], corners[2], corners[3]),
        center_px=center_px,
        top_mid_px=top_mid_px,
        handle_px=handle_px,
        handle_radius_px=7.0,
        screen_width_px=screen_width_px,
        screen_height_px=screen_height_px,
        north_axis_px=north_axis_px,
        east_axis_px=east_axis_px,
    )


def rotation_deg_from_canvas_point(geometry: SkyAtlasFovFrameGeometry, pos: QPointF) -> float | None:
    """Compute Position Angle (deg East of North) from the sensor center to a cursor point."""
    if geometry.center_px is None or geometry.north_axis_px is None or geometry.east_axis_px is None:
        return None
    vx = pos.x() - geometry.center_px.x()
    vy = pos.y() - geometry.center_px.y()
    if math.hypot(vx, vy) < 4.0:
        return None
    comp_north = vx * geometry.north_axis_px[0] + vy * geometry.north_axis_px[1]
    comp_east = vx * geometry.east_axis_px[0] + vy * geometry.east_axis_px[1]
    return normalize_rotation_deg(math.degrees(math.atan2(comp_east, comp_north)))


def draw_sky_fov_overlay(
    painter: QPainter,
    geometry: SkyAtlasFovFrameGeometry,
    config: SkyAtlasFovConfig,
    metrics: SkyAtlasFovMetrics,
    *,
    interactive: bool = True,
    handle_hovered: bool = False,
    handle_dragging: bool = False,
) -> None:
    """Render the sky-projected camera sensor frame and optional interactive rotation handle."""
    if not geometry.edges:
        return

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    frame_path = QPainterPath()
    for edge in geometry.edges:
        frame_path.moveTo(edge[0])
        for pt in edge[1:]:
            frame_path.lineTo(pt)

    # Dark contrast backing so the rectangle stays legible across bright Milky Way or Moon glow.
    shadow_pen = QPen(QColor(6, 12, 24, 175), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(shadow_pen)
    painter.drawPath(frame_path)

    primary_color = QColor(140, 236, 248, 240) if handle_dragging else QColor(115, 214, 228, 224)
    frame_pen = QPen(primary_color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(frame_pen)
    painter.drawPath(frame_path)

    # Subtle center framing crosshair inside the sensor box.
    if geometry.center_px is not None and min(geometry.screen_width_px, geometry.screen_height_px) >= 18.0:
        cx, cy = geometry.center_px.x(), geometry.center_px.y()
        arm = min(9.0, max(4.0, min(geometry.screen_width_px, geometry.screen_height_px) * 0.08))
        gap = 2.5
        painter.setPen(QPen(QColor(6, 12, 24, 150), 2.4))
        for p0, p1 in (
            (QPointF(cx - arm, cy), QPointF(cx - gap, cy)),
            (QPointF(cx + gap, cy), QPointF(cx + arm, cy)),
            (QPointF(cx, cy - arm), QPointF(cx, cy - gap)),
            (QPointF(cx, cy + gap), QPointF(cx, cy + arm)),
        ):
            painter.drawLine(p0, p1)
        painter.setPen(QPen(QColor(115, 214, 228, 175), 1.15))
        for p0, p1 in (
            (QPointF(cx - arm, cy), QPointF(cx - gap, cy)),
            (QPointF(cx + gap, cy), QPointF(cx + arm, cy)),
            (QPointF(cx, cy - arm), QPointF(cx, cy - gap)),
            (QPointF(cx, cy + gap), QPointF(cx, cy + arm)),
        ):
            painter.drawLine(p0, p1)

    # Subtle top-edge orientation chevron so sensor "up" (PA direction) is always clear.
    if geometry.center_px is not None and geometry.top_mid_px is not None and geometry.screen_height_px >= 24.0:
        dx = geometry.top_mid_px.x() - geometry.center_px.x()
        dy = geometry.top_mid_px.y() - geometry.center_px.y()
        dist = math.hypot(dx, dy)
        if dist > 1.0e-3:
            ux, uy = dx / dist, dy / dist
            px, py = -uy, ux
            tip = QPointF(geometry.top_mid_px.x() + ux * 7.0, geometry.top_mid_px.y() + uy * 7.0)
            left = QPointF(geometry.top_mid_px.x() + px * 4.5, geometry.top_mid_px.y() + py * 4.5)
            right = QPointF(geometry.top_mid_px.x() - px * 4.5, geometry.top_mid_px.y() - py * 4.5)
            chevron = QPainterPath()
            chevron.moveTo(left)
            chevron.lineTo(tip)
            chevron.lineTo(right)
            painter.setPen(QPen(QColor(6, 12, 24, 170), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(chevron)
            painter.setPen(QPen(primary_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(chevron)

    # Interactive rotate knob + live framing caption (excluded from clean field-only screenshots).
    if interactive:
        if geometry.handle_px is not None and geometry.top_mid_px is not None:
            stem_pen = QPen(QColor(115, 214, 228, 175), 1.25, Qt.PenStyle.DashLine)
            painter.setPen(stem_pen)
            painter.drawLine(geometry.top_mid_px, geometry.handle_px)

            knob_r = geometry.handle_radius_px + (1.0 if (handle_hovered or handle_dragging) else 0.0)
            knob_fill = QColor(36, 108, 122, 240) if (handle_hovered or handle_dragging) else QColor(14, 28, 44, 232)
            knob_edge = QColor(196, 248, 255, 250) if (handle_hovered or handle_dragging) else QColor(122, 218, 232, 235)
            painter.setBrush(QBrush(knob_fill))
            painter.setPen(QPen(knob_edge, 1.5))
            painter.drawEllipse(geometry.handle_px, knob_r, knob_r)

            painter.setBrush(QBrush(knob_edge))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(geometry.handle_px, 2.0, 2.0)

        if geometry.center_px is not None and geometry.screen_width_px >= 64.0:
            # Anchor compact framing caption near the lowest corner/edge of the rectangle.
            valid_corners = [c for c in geometry.corners if c is not None]
            if valid_corners:
                anchor_y = max(c.y() for c in valid_corners) + 8.0
                anchor_x = geometry.center_px.x()
                pa = normalize_rotation_deg(config.rotation_deg)
                caption = f"{metrics.compact_dimensions()}  ·  PA {pa:.1f}°"
                font = QFont(painter.font())
                font.setPointSizeF(8.5)
                font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(font)
                fm = QFontMetricsF(font)
                tw = fm.horizontalAdvance(caption)
                th = fm.height()
                pill = QRectF(anchor_x - tw * 0.5 - 8.0, anchor_y, tw + 16.0, th + 6.0)
                painter.setBrush(QBrush(QColor(8, 15, 27, 198)))
                painter.setPen(QPen(QColor(96, 178, 194, 150), 1.0))
                painter.drawRoundedRect(pill, 6.0, 6.0)
                painter.setPen(QColor(218, 242, 248, 235))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, caption)

    painter.restore()
