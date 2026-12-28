"""Local campaign illustrations shared by Overview and the campaign catalog."""
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


# The focal point matters most when cropping a panorama to a small square.
_SCENES = {
    "asteroid": ("Asteroid survey", .74),
    "near_earth": ("Near-Earth asteroid survey", .73),
    "exoplanet": ("Exoplanet survey", .78),
    "binary": ("Eclipsing binary survey", .77),
    "solar": ("Multi-observatory solar comet & asteroid survey", .76),
    "observatory": ("Observatory", .88),
}


def campaign_family(row):
    """A missing/unknown engine keeps its own entry and original join target."""
    return {"cast-ztf-deep-v1": "Asteroid", "cast-nea-track-v1": "Asteroid",
            "cast-solar-survey-v1": "Comet", "cast-tess-diff-v1": "Exoplanet",
            "cast-tess-eb-v1": "Variable Star", "cast-oc-survey-v1": "Variable Star"}.get(
                row.get("engine_version"))


def campaign_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault(campaign_family(row) or row["id"], []).append(row)
    return groups


def campaign_kind(campaign):
    """Prefer the actual search engine. Older catalog and history rows may lack one."""
    engine = campaign.get("engine_version") or ""
    for prefix, kind in (("cast-solar", "solar"), ("cast-tess-eb", "binary"), ("cast-tess", "exoplanet"),
                         ("cast-nea", "near_earth"), ("cast-ztf", "asteroid")):
        if engine.startswith(prefix):
            return kind
    title = campaign.get("title", "").lower().replace("-", " ")
    key = campaign.get("batch_key", "")
    if "solar" in title or "soho" in title or "comet" in title or key.startswith(("sol_", "solfup_")):
        return "solar"
    if "binary" in title or "eclipsing" in title:
        return "binary"
    if "near earth" in title or "nea" in title.split() or key.startswith(("neafup_", "decam_")):
        return "near_earth"
    if "exoplanet" in title or "tess" in title or key.startswith(("tess_", "tessfup_")):
        return "exoplanet"
    if "asteroid" in title or "ztf" in title or key.startswith(("ztf_", "recover_")):
        return "asteroid"
    return "observatory"


@lru_cache(maxsize=len(_SCENES))
def _picture(kind):
    return QImage(str(Path(__file__).resolve().parents[1] / "data" / f"research_{kind}.webp"))


class TransitExample(QWidget):
    """A labelled schematic, since network summaries contain no light curve samples."""

    def __init__(self, *, wide=False):
        super().__init__()
        self.setFixedHeight(76)
        if not wide:
            self.setFixedWidth(130)
        self.setAccessibleName("Example transit shape, not a measured light curve")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#354860"))
        for y in (10, 27, 44):
            painter.drawLine(0, y, self.width(), y)
        painter.save()
        painter.scale(self.width() / 130, 1)
        painter.fillRect(43, 1, 44, 54, QColor(128, 222, 216, 18))
        path = QPainterPath()
        path.moveTo(0, 10)
        path.lineTo(39, 10)
        path.cubicTo(51, 10, 43, 43, 58, 44)
        path.quadTo(65, 45, 72, 44)
        path.cubicTo(87, 43, 79, 10, 91, 10)
        path.lineTo(130, 10)
        pen = QPen(QColor("#80ded8"), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(path)
        painter.restore()
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(QColor("#b3c7dd"))
        painter.drawText(0, 70, "Example transit")
        painter.end()


class CampaignArt(QWidget):
    """A type-specific thumbnail or a responsive background for the spotlight."""
    def __init__(self, campaign=None, *, banner=False, session=False):
        super().__init__()
        self.banner = banner or session
        self.session = session
        self.kind = None
        self.set_campaign(campaign or {})
        if not self.banner:
            self.setFixedSize(46, 46)

    def set_campaign(self, campaign):
        kind = campaign_kind(campaign)
        if self.kind != kind:
            self.kind = kind
            self.setAccessibleName(_SCENES[kind][0] + " illustration")
            self.update()

    def source_rect(self, target):
        picture = _picture(self.kind)
        width, height = picture.width(), picture.height()
        if picture.isNull() or target.isEmpty():
            return QRectF()
        ratio = target.width() / target.height()
        w, h = min(width, height * ratio), min(height, width / ratio)
        focus = _SCENES[self.kind][1]
        # Keep the subject on the right of a banner, centered in a thumbnail.
        anchor = .72 if self.session else .77 if self.banner else .5
        x = min(width - w, max(0., width * focus - w * anchor))
        return QRectF(x, (height - h) * .4, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(self.rect())
        clip = QPainterPath()
        radius = 14 if self.banner else 8
        clip.addRoundedRect(bounds, radius, radius)
        painter.setClipPath(clip)
        painter.fillRect(bounds, QColor("#10243b" if self.session else "#09182b"))
        photo = QRectF(bounds)
        stacked = self.banner and not self.session and self.width() < 700 and self.height() > 250
        if self.session:
            # Limit the crop on tall windows so both binary stars stay in frame.
            photo.setHeight(min(self.height(), self.width() * .56))
        elif stacked:
            photo.setHeight(180)
        painter.drawImage(photo, _picture(self.kind), self.source_rect(photo))
        if self.session:
            # Keep the photographic subject visible at the top right. The controls
            # and progress bar span the width, so they need contrast underneath.
            shade = QLinearGradient(0, 0, self.width(), 0)
            shade.setColorAt(0, QColor(12, 32, 54, 248))
            shade.setColorAt(.48, QColor(12, 32, 54, 208))
            shade.setColorAt(.85, QColor(12, 32, 54, 24))
            painter.fillRect(photo, shade)
            shade = QLinearGradient(0, 0, 0, photo.height())
            shade.setColorAt(0, QColor(12, 32, 54, 32))
            shade.setColorAt(.4, QColor(12, 32, 54, 36))
            shade.setColorAt(.75, QColor(12, 32, 54, 222))
            shade.setColorAt(1, QColor("#10243b"))
            painter.fillRect(photo, shade)
        elif self.banner:
            if stacked:
                shade = QLinearGradient(0, 100, 0, 180)
                shade.setColorAt(0, QColor(9, 24, 43, 0))
                shade.setColorAt(1, QColor("#09182b"))
            else:
                shade = QLinearGradient(0, 0, self.width(), 0)
                shade.setColorAt(0, QColor(8, 23, 43, 220))
                shade.setColorAt(.43, QColor(8, 23, 43, 160))
                shade.setColorAt(.72, QColor(8, 23, 43, 0))
            painter.fillRect(photo, shade)
        painter.end()
