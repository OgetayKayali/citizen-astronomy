"""Viewport geometry and coordinate annotations for the Sky Atlas graticules."""

from dataclasses import dataclass
from functools import lru_cache
import math
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class GridAnnotation:
    text: str
    anchors: tuple[Point, ...]


@lru_cache(maxsize=512)
def _coordinate_text_cached(axis: str, rounded_value: float) -> str:
    value = rounded_value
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


def coordinate_text(axis: str, value: float) -> str:
    return _coordinate_text_cached(axis, round(float(value), 6))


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


_GRID_LABEL_SIZE_CACHE: dict[tuple[str, str], tuple[int, int]] = {}


def draw_grid_annotations(
    painter: QPainter, rect: QRectF, annotations: Sequence[GridAnnotation], color: QColor, occupied: list[QRectF],
) -> int:
    safe = rect.adjusted(8, 7, -8, -25)  # Leave the atlas footer visible.
    font = painter.font()
    font_key = font.key()
    metrics: QFontMetricsF | None = None
    drawn = 0
    pill_brush = QColor(8, 17, 29, 220)
    for annotation in annotations:
        text = annotation.text
        size_key = (font_key, text)
        cached_size = _GRID_LABEL_SIZE_CACHE.get(size_key)
        if cached_size is None:
            if metrics is None:
                metrics = QFontMetricsF(font)
            width = math.ceil(metrics.horizontalAdvance(text)) + 10
            height = math.ceil(metrics.height()) + 3
            if len(_GRID_LABEL_SIZE_CACHE) >= 1024:
                _GRID_LABEL_SIZE_CACHE.clear()
            _GRID_LABEL_SIZE_CACHE[size_key] = (width, height)
        else:
            width, height = cached_size
        if width > safe.width() or height > safe.height():
            continue
        for x, y in annotation.anchors:
            left = min(max(x - width / 2, safe.left()), safe.right() - width)
            top = min(max(y - height / 2, safe.top()), safe.bottom() - height)
            box = QRectF(left, top, width, height)
            if any(region.intersects(box) for region in occupied):
                continue
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pill_brush)
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(color)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
            occupied.append(box.adjusted(-5, -3, 5, 3))
            drawn += 1
            break
    return drawn


def _dedupe_anchors(anchors: list[Point], min_sep_px: float = 1.5) -> list[Point]:
    if len(anchors) <= 1:
        return anchors
    min_sep_sq = min_sep_px * min_sep_px
    deduped: list[Point] = []
    for x, y in anchors:
        if any(((x - ox) * (x - ox) + (y - oy) * (y - oy)) < min_sep_sq for ox, oy in deduped):
            continue
        deduped.append((x, y))
    return deduped


def _project_points_to_rect(
    unit_vectors: np.ndarray,
    cam_forward: np.ndarray,
    cam_right: np.ndarray,
    cam_up: np.ndarray,
    rect: QRectF,
    half_width_rad: float,
    half_height_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cf = unit_vectors @ cam_forward
    cr = unit_vectors @ cam_right
    cu = unit_vectors @ cam_up
    sin_d = np.hypot(cr, cu)
    ang = np.arctan2(sin_d, cf)
    safe_sin = np.where(sin_d > 1.0e-6, sin_d, 1.0)
    scale = np.where(sin_d > 1.0e-6, ang / safe_sin, 1.0)
    x_norm = (scale * cr) / max(half_width_rad, 1.0e-9)
    y_norm = (scale * cu) / max(half_height_rad, 1.0e-9)
    cx = rect.center().x()
    cy = rect.center().y()
    half_w = rect.width() * 0.5
    half_h = rect.height() * 0.5
    x = cx + x_norm * half_w
    y = cy - y_norm * half_h
    valid = (ang < (math.pi - 1.0e-5)) & np.isfinite(x) & np.isfinite(y)
    return x, y, valid


def _infer_uniform_step(values: tuple[float, ...], *, wrap: float | None = None) -> float | None:
    if len(values) < 2:
        return None
    if wrap is not None:
        ordered = sorted(v % wrap for v in values)
        diffs = [ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1)]
        if len(ordered) >= 2:
            wrap_diff = (ordered[0] + wrap) - ordered[-1]
            if wrap_diff > 1.0e-7:
                diffs.append(wrap_diff)
        positive = [d for d in diffs if d > 1.0e-7]
        return min(positive) if positive else None
    ordered = sorted(values)
    positive = [ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1) if (ordered[i + 1] - ordered[i]) > 1.0e-7]
    return min(positive) if positive else None


def compute_viewport_grid_annotations(
    *,
    rect: QRectF,
    cam_forward: tuple[float, float, float],
    cam_right: tuple[float, float, float],
    cam_up: tuple[float, float, float],
    half_width_rad: float,
    half_height_rad: float,
    lon_axis: str,
    lat_axis: str,
    lon_values: Sequence[float],
    lat_values: Sequence[float],
    coordinate_system: str = "equatorial",
    horizontal_samples: int = 64,
    vertical_samples: int = 48,
) -> tuple[GridAnnotation, ...]:
    """Vectorized viewport-edge crossing finder for GPU coordinate grid labels.

    Inverse-projects samples along the four edges of ``rect`` in a single NumPy
    batch, detects exact grid-line crossings in O(N_edge) via 1D floor-bucket
    transitions, and handles closed polar rings inside the field.
    """
    width = float(rect.width())
    height = float(rect.height())
    if width <= 1.0 or height <= 1.0 or half_width_rad <= 1.0e-9 or half_height_rad <= 1.0e-9:
        return ()

    left = float(rect.left())
    top = float(rect.top())
    right = float(rect.right())
    bottom = float(rect.bottom())
    cx = float(rect.center().x())
    cy = float(rect.center().y())
    half_w = width * 0.5
    half_h = height * 0.5

    n_h = max(8, int(horizontal_samples))
    n_v = max(8, int(vertical_samples))
    total_pts = 2 * n_h + 2 * n_v

    xs_h = np.linspace(left, right, n_h, dtype=np.float64)
    ys_v = np.linspace(top, bottom, n_v, dtype=np.float64)

    edge_x = np.empty(total_pts, dtype=np.float64)
    edge_y = np.empty(total_pts, dtype=np.float64)
    i1 = n_h
    i2 = 2 * n_h
    i3 = 2 * n_h + n_v
    edge_x[0:i1] = xs_h
    edge_y[0:i1] = top
    edge_x[i1:i2] = xs_h
    edge_y[i1:i2] = bottom
    edge_x[i2:i3] = left
    edge_y[i2:i3] = ys_v
    edge_x[i3:total_pts] = right
    edge_y[i3:total_pts] = ys_v

    x_rad = ((edge_x - cx) * (float(half_width_rad) / half_w))
    y_rad = ((cy - edge_y) * (float(half_height_rad) / half_h))
    theta = np.hypot(x_rad, y_rad)
    valid = theta < (math.pi - 1.0e-4)
    safe_theta = np.where(theta > 1.0e-9, theta, 1.0)
    sinc = np.where(theta > 1.0e-9, np.sin(theta) / safe_theta, 1.0)
    cos_theta = np.cos(theta)
    s_x = sinc * x_rad
    s_y = sinc * y_rad

    fx, fy, fz = float(cam_forward[0]), float(cam_forward[1]), float(cam_forward[2])
    rx, ry, rz = float(cam_right[0]), float(cam_right[1]), float(cam_right[2])
    ux, uy, uz = float(cam_up[0]), float(cam_up[1]), float(cam_up[2])

    vx = cos_theta * fx + s_x * rx + s_y * ux
    vy = cos_theta * fy + s_x * ry + s_y * uy
    vz = cos_theta * fz + s_x * rz + s_y * uz

    if coordinate_system == "horizon":
        edge_lon = np.degrees(np.arctan2(vx, vy)) % 360.0
    else:
        edge_lon = np.degrees(np.arctan2(vy, vx)) % 360.0
    edge_lat = np.degrees(np.arcsin(np.clip(vz, -1.0, 1.0)))

    resolved_lons = tuple(float(v) % 360.0 for v in lon_values)
    resolved_lats = tuple(float(v) for v in lat_values if abs(abs(float(v)) - 90.0) > 1.0e-6)

    lon_anchors: list[list[Point]] = [[] for _ in resolved_lons]
    lat_anchors: list[list[Point]] = [[] for _ in resolved_lats]

    same_edge = np.ones(total_pts - 1, dtype=bool)
    same_edge[i1 - 1] = False
    same_edge[i2 - 1] = False
    same_edge[i3 - 1] = False
    seg_valid = valid[:-1] & valid[1:] & same_edge

    # --- Meridians (RA / Az) in O(N_edge) via 1D floor-bucket crossing detection ---
    if resolved_lons:
        lon_step = _infer_uniform_step(resolved_lons, wrap=360.0)
        lon_bucket_to_idx: dict[int, int] | None = None
        n_lon_buckets = 0
        if lon_step is not None and lon_step > 1.0e-6:
            cand_buckets = int(round(360.0 / lon_step))
            if cand_buckets > 0 and abs(cand_buckets * lon_step - 360.0) < 1.0e-3:
                mapping: dict[int, int] = {}
                uniform_ok = True
                for idx, val in enumerate(resolved_lons):
                    q = val / lon_step
                    k = int(round(q))
                    if abs(q - k) > 1.0e-3:
                        uniform_ok = False
                        break
                    mapping[k % cand_buckets] = idx
                if uniform_ok:
                    lon_bucket_to_idx = mapping
                    n_lon_buckets = cand_buckets

        dlon = ((edge_lon[1:] - edge_lon[:-1] + 180.0) % 360.0) - 180.0
        abs_dlon = np.abs(dlon)
        lon_seg_ok = seg_valid & (abs_dlon > 1.0e-12) & (abs_dlon < 175.0)

        if lon_bucket_to_idx is not None and lon_step is not None:
            inv_step = 1.0 / lon_step
            u0 = edge_lon[:-1] * inv_step
            u1 = (edge_lon[:-1] + dlon) * inv_step
            k0 = np.floor(u0).astype(np.int64)
            k1 = np.floor(u1).astype(np.int64)
            cross_indices = np.nonzero(lon_seg_ok & (k0 != k1))[0]
            for s in cross_indices.tolist():
                a = float(u0[s])
                b = float(u1[s])
                du = b - a
                if abs(du) <= 1.0e-12:
                    continue
                ka = int(k0[s])
                kb = int(k1[s])
                lo_k, hi_k = (ka + 1, kb) if b > a else (kb + 1, ka)
                x0s = float(edge_x[s])
                y0s = float(edge_y[s])
                dx = float(edge_x[s + 1]) - x0s
                dy = float(edge_y[s + 1]) - y0s
                for k in range(lo_k, hi_k + 1):
                    target_idx = lon_bucket_to_idx.get(k % n_lon_buckets)
                    if target_idx is not None:
                        t = (float(k) - a) / du
                        lon_anchors[target_idx].append((x0s + t * dx, y0s + t * dy))
        else:
            lon_targets = np.asarray(resolved_lons, dtype=np.float64)
            ok_idx = np.nonzero(lon_seg_ok)[0]
            if ok_idx.size > 0:
                l0 = edge_lon[ok_idx][:, np.newaxis]
                dl = dlon[ok_idx][:, np.newaxis]
                adl = abs_dlon[ok_idx][:, np.newaxis]
                offset = np.where(dl > 0.0, (lon_targets[np.newaxis, :] - l0) % 360.0, (l0 - lon_targets[np.newaxis, :]) % 360.0)
                seg_hits, target_hits = np.nonzero((offset >= 0.0) & (offset <= adl))
                for sh, th in zip(seg_hits.tolist(), target_hits.tolist()):
                    s = int(ok_idx[sh])
                    t = float(offset[sh, th] / adl[sh, 0])
                    lon_anchors[th].append((
                        float(edge_x[s]) + t * (float(edge_x[s + 1]) - float(edge_x[s])),
                        float(edge_y[s]) + t * (float(edge_y[s + 1]) - float(edge_y[s])),
                    ))

    # --- Parallels (Dec / Alt) in O(N_edge) via 1D floor-bucket crossing detection ---
    if resolved_lats:
        lat_step = _infer_uniform_step(resolved_lats, wrap=None)
        lat_origin = -90.0
        lat_bucket_to_idx: dict[int, int] | None = None
        if lat_step is not None and lat_step > 1.0e-6:
            mapping = {}
            uniform_ok = True
            for idx, val in enumerate(resolved_lats):
                q = (val - lat_origin) / lat_step
                k = int(round(q))
                if abs(q - k) > 1.0e-3:
                    uniform_ok = False
                    break
                mapping[k] = idx
            if uniform_ok:
                lat_bucket_to_idx = mapping

        dlat = edge_lat[1:] - edge_lat[:-1]
        lat_seg_ok = seg_valid & (np.abs(dlat) > 1.0e-12)

        if lat_bucket_to_idx is not None and lat_step is not None:
            inv_step = 1.0 / lat_step
            u0 = (edge_lat[:-1] - lat_origin) * inv_step
            u1 = (edge_lat[1:] - lat_origin) * inv_step
            k0 = np.floor(u0).astype(np.int64)
            k1 = np.floor(u1).astype(np.int64)
            cross_indices = np.nonzero(lat_seg_ok & (k0 != k1))[0]
            for s in cross_indices.tolist():
                a = float(u0[s])
                b = float(u1[s])
                du = b - a
                if abs(du) <= 1.0e-12:
                    continue
                ka = int(k0[s])
                kb = int(k1[s])
                lo_k, hi_k = (ka + 1, kb) if b > a else (kb + 1, ka)
                x0s = float(edge_x[s])
                y0s = float(edge_y[s])
                dx = float(edge_x[s + 1]) - x0s
                dy = float(edge_y[s + 1]) - y0s
                for k in range(lo_k, hi_k + 1):
                    target_idx = lat_bucket_to_idx.get(k)
                    if target_idx is not None:
                        t = (float(k) - a) / du
                        lat_anchors[target_idx].append((x0s + t * dx, y0s + t * dy))
        else:
            lat_targets = np.asarray(resolved_lats, dtype=np.float64)
            ok_idx = np.nonzero(lat_seg_ok)[0]
            if ok_idx.size > 0:
                la0 = edge_lat[ok_idx][:, np.newaxis]
                dla = dlat[ok_idx][:, np.newaxis]
                t_mat = (lat_targets[np.newaxis, :] - la0) / dla
                seg_hits, target_hits = np.nonzero((t_mat >= 0.0) & (t_mat <= 1.0))
                for sh, th in zip(seg_hits.tolist(), target_hits.tolist()):
                    s = int(ok_idx[sh])
                    t = float(t_mat[sh, th])
                    lat_anchors[th].append((
                        float(edge_x[s]) + t * (float(edge_x[s + 1]) - float(edge_x[s])),
                        float(edge_y[s]) + t * (float(edge_y[s + 1]) - float(edge_y[s])),
                    ))

    # Handle closed polar parallels completely inside the viewport (no edge crossings).
    center_lat_deg = math.degrees(math.asin(max(-1.0, min(1.0, fz))))
    view_radius_deg = math.degrees(math.hypot(float(half_width_rad), float(half_height_rad)))
    if resolved_lats and (abs(center_lat_deg) + view_radius_deg) >= 88.5:
        fwd = np.asarray((fx, fy, fz), dtype=np.float64)
        rgt = np.asarray((rx, ry, rz), dtype=np.float64)
        upv = np.asarray((ux, uy, uz), dtype=np.float64)
        ring_lons = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False, dtype=np.float64)
        cos_lons = np.cos(ring_lons)
        sin_lons = np.sin(ring_lons)
        for idx, lat_deg in enumerate(resolved_lats):
            if lat_anchors[idx]:
                continue
            if (90.0 - abs(lat_deg)) > (view_radius_deg + 1.5):
                continue
            lat_rad = math.radians(lat_deg)
            cos_lat = math.cos(lat_rad)
            sin_lat = math.sin(lat_rad)
            if coordinate_system == "horizon":
                ring_vecs = np.column_stack((cos_lat * sin_lons, cos_lat * cos_lons, np.full_like(ring_lons, sin_lat)))
            else:
                ring_vecs = np.column_stack((cos_lat * cos_lons, cos_lat * sin_lons, np.full_like(ring_lons, sin_lat)))
            px, py, ok = _project_points_to_rect(ring_vecs, fwd, rgt, upv, rect, half_width_rad, half_height_rad)
            inside = ok & (px >= left) & (px <= right) & (py >= top) & (py <= bottom)
            if np.any(inside):
                in_x = px[inside]
                in_y = py[inside]
                best = int(np.argmin(in_y))
                lat_anchors[idx].append((float(in_x[best]), float(in_y[best])))

    annotations: list[GridAnnotation] = []
    for lon_val, anchors in zip(resolved_lons, lon_anchors):
        if not anchors:
            continue
        unique = _dedupe_anchors(anchors)
        unique.sort(key=lambda p: min(abs(p[1] - top), abs(p[1] - bottom)))
        annotations.append(GridAnnotation(coordinate_text(lon_axis, lon_val), tuple(unique)))

    for lat_val, anchors in zip(resolved_lats, lat_anchors):
        if not anchors:
            continue
        unique = _dedupe_anchors(anchors)
        unique.sort(key=lambda p: min(abs(p[0] - left), abs(p[0] - right)))
        annotations.append(GridAnnotation(coordinate_text(lat_axis, lat_val), tuple(unique)))

    return tuple(annotations)
