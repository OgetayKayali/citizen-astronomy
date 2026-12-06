"""Paint archived OpenMapTiles geometry in the Location picker's night palette."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen

from photometry_app.ui.location_map_data import MapArchive, MAX_TILE_LEVEL, read_tile_bytes


# Paint order, color and logical-pixel stroke width (zero denotes an area).
STYLES = {
    "landcover": ("#233d39", 0), "park": ("#244039", 0), "landuse": ("#293842", 0),
    "water": ("#101e30", 0), "waterway": ("#335268", 1.1),
    "building": ("#435360", 0), "boundary": ("#586977", 0.8),
    "trail": ("#6b746b", 1.0), "minor": ("#70818a", 1.5),
    "major": ("#c1aa7f", 2.3), "motorway": ("#dfbd7b", 3.0),
}
LAND = QColor("#26333e")


@dataclass
class TileArt:
    extent: int
    paths: dict[str, QPainterPath]
    labels: list[tuple[int, str, str, float, float]]


def shape_role(layer: str, props: dict, z: int) -> str | None:
    kind = props.get("class")
    if layer == "transportation":
        if kind in ("motorway", "trunk"):
            return "motorway"
        if kind in ("primary", "secondary", "tertiary"):
            return "major"
        return "trail" if kind in ("path", "track", "rail", "transit") else "minor"
    if layer == "boundary" and (props.get("maritime") or props.get("admin_level", 99) > (2 if z < 5 else 4)):
        return None
    return layer if layer in STYLES else None


def label_role(layer: str, props: dict, z: int):
    kind = props.get("class")
    rank = props.get("rank", 10)
    if layer == "place":
        if kind == "continent":
            name = props.get("name:en") or props.get("name_en") or props.get("name")
            continents = {"Africa", "Asia", "Europe", "North America", "South America", "Oceania", "Australia", "Antarctica"}
            return (0, "continent") if z < 2 and name in continents else None
        if kind == "country":
            return (1 + rank, "country") if 2 <= z <= 7 else None
        if kind in ("city", "town", "state", "province", "village", "hamlet", "suburb", "neighbourhood"):
            return (12 + rank, "settlement") if z >= 3 else None
    if layer == "transportation_name":
        return (15 if kind in ("motorway", "trunk", "primary", "secondary", "tertiary") else 30, "road")
    if layer in ("mountain_peak", "poi", "aerodrome_label"):
        return (22 + min(rank, 20), "landmark")
    if layer == "water_name" and z < 5:
        return (24, "water")
    return None


def decode_art(raw: bytes, z: int) -> TileArt:
    from mapbox_vector_tile import decode

    layers = decode(read_tile_bytes(raw), default_options={"y_coord_down": True})
    art = TileArt(4096, {}, [])
    for layer_name, layer in layers.items():
        # OpenMapTiles uses one coordinate grid for all its layers.
        art.extent = layer["extent"]
        for feature in layer["features"]:
            props, geom = feature["properties"], feature["geometry"]
            kind, coords = geom["type"], geom["coordinates"]
            role = shape_role(layer_name, props, z)
            if kind == "Point":
                paths = []
                anchor = coords
            elif kind == "MultiPoint":
                paths = []
                anchor = coords[0] if coords else None
            elif kind in ("LineString", "MultiLineString", "Polygon", "MultiPolygon"):
                if kind == "LineString":
                    paths = [coords]
                elif kind == "MultiPolygon":
                    paths = [ring for poly in coords for ring in poly]
                else:
                    paths = coords
                longest = max(paths, key=len, default=[])
                anchor = longest[len(longest)//2] if longest else None
            else:
                continue
            if role and paths:
                if role not in art.paths:
                    art.paths[role] = QPainterPath()
                    art.paths[role].setFillRule(Qt.FillRule.WindingFill)
                path = art.paths[role]
                for points in paths:
                    if len(points) < 2:
                        continue
                    path.moveTo(*points[0])
                    for x, y in points[1:]:
                        path.lineTo(x, y)
                    if "Polygon" in kind:
                        path.closeSubpath()
            text = props.get("name:en") or props.get("name_en") or props.get("name") or props.get("ref")
            label = label_role(layer_name, props, z) if text and anchor else None
            if label:
                art.labels.append((*label, text, *anchor))
    return art


class LocationMapRenderer:
    def __init__(self, archive: MapArchive):
        self.archive = archive
        self.tile = lru_cache(maxsize=72)(self._load)

    def _load(self, z: int, x: int, y: int):
        data = self.archive.tile(z, x, y)
        return decode_art(data, z) if data is not None else None

    def paint(self, painter: QPainter, bounds: QRectF, cx: float, cy: float, scale: float, pin: QRectF):
        left = cx - bounds.width() / (2 * scale)
        top = cy - bounds.height() / (2 * scale)
        z = max(0, min(MAX_TILE_LEVEL, math.floor(math.log2(scale / 256))))
        n = 1 << z
        tile_size = scale / n
        labels = []
        for x in range(math.floor(left*n), math.ceil((left+bounds.width()/scale)*n)):
            for y in range(max(0, math.floor(top*n)), min(n, math.ceil((top+bounds.height()/scale)*n))):
                source, sx, sy = z, x, y
                while source >= 0:
                    art = self.tile(source, sx % (1 << source), sy)
                    if art is not None:
                        break
                    sx, sy, source = sx//2, sy//2, source-1
                if art is None:
                    continue
                clip = QRectF((x/n-left)*scale, (y/n-top)*scale, tile_size, tile_size)
                ox, oy = (sx/(1<<source)-left)*scale, (sy/(1<<source)-top)*scale
                factor = scale / ((1<<source)*art.extent)
                painter.save()
                painter.setClipRect(clip, Qt.ClipOperation.IntersectClip)
                painter.fillRect(clip, LAND)
                painter.translate(ox, oy)
                painter.scale(factor, factor)
                for role, (color, width) in STYLES.items():
                    path = art.paths.get(role)
                    if path is None:
                        continue
                    if width:
                        pen = QPen(QColor(color), width / factor)
                        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                        painter.strokePath(path, pen)
                    else:
                        painter.fillPath(path, QColor(color))
                painter.restore()
                for priority, kind, text, tx, ty in art.labels:
                    pos = QPointF(ox + tx*factor, oy + ty*factor)
                    if clip.contains(pos) and bounds.contains(pos):
                        labels.append((priority, kind, text, pos))
        self._paint_labels(painter, bounds, labels, pin)

    @staticmethod
    def _paint_labels(painter, bounds, labels, pin):
        occupied = [pin]
        seen = set()
        font = painter.font()
        for _, kind, text, pos in sorted(labels, key=lambda item: item[0]):
            if text in seen:
                continue
            major = kind in ("continent", "country")
            font.setPixelSize(14 if major else 11)
            font.setBold(major or kind == "settlement")
            painter.setFont(font)
            fm = QFontMetricsF(font)
            w = fm.horizontalAdvance(text)
            box = QRectF(pos.x()-w/2, pos.y()-fm.height()/2, w, fm.height())
            if kind == "landmark":
                offsets = [(6, -fm.height()/2), (-w-6, -fm.height()/2),
                           (-w/2, 5), (-w/2, -fm.height()-5)]
            else:
                offsets = [(-w/2, -fm.height()/2)]
            for dx, dy in offsets:
                box.moveTopLeft(pos + QPointF(dx, dy))
                if bounds.adjusted(2, 2, -2, -2).contains(box) and not any(r.intersects(box) for r in occupied):
                    break
            else:
                continue
            occupied.append(box.adjusted(-4,-2,4,2))
            seen.add(text)
            ink = {"water":"#94b8cd","road":"#ead6a8","landmark":"#a7ded4"}.get(kind, "#dae5e9")
            glyph = QPainterPath()
            glyph.addText(box.left(), box.top()+fm.ascent(), font, text)
            painter.strokePath(glyph, QPen(QColor("#182731"), 2.6))
            painter.fillPath(glyph, QColor(ink))
            if kind == "landmark":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(ink))
                painter.drawEllipse(pos, 2, 2)
