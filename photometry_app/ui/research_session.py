"""Compact campaign, session and activity views shared by the Research Network tabs."""
from collections import OrderedDict
from pathlib import Path
from time import monotonic

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap,
    QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument, QTextImageFormat,
)
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from photometry_app.ui.research_community import ResearchCard, _button, _label
from photometry_app.ui.research_progress import completed_batches, pace_hint, percent, session_estimate
from photometry_app.ui.research_visuals import BatchProgress, SessionBar

MAX_INLINE_IMAGES = 24
_THUMB_CACHE_MAX = 36


def _preview_image(path, images):
    return QImage.fromData(images[path], "PNG") if path in images else QImage(path)


def _rounded_thumbnail(path: str, *, highlight: bool = False, blink_count: int = 0, images=None) -> QImage | None:
    """Load a local preview PNG and frame it cleanly with rounded corners and an optional Blink badge."""
    if not path:
        return None
    src = _preview_image(path, images or {})
    if src.isNull():
        return None
    max_w = 244 if src.width() > src.height() * 1.3 else 156
    max_h = 120
    scaled = src.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    pad = 2
    out = QImage(scaled.width() + pad * 2, scaled.height() + pad * 2, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    rect = out.rect().adjusted(1, 1, -1, -1)
    clip = QPainterPath()
    clip.addRoundedRect(rect, 8, 8)
    painter.setClipPath(clip)
    painter.drawImage(pad, pad, scaled)
    painter.setClipping(False)
    border = QColor("#80e6d5" if highlight else "#354961")
    painter.setPen(QPen(border, 1.5 if highlight else 1.0))
    painter.drawRoundedRect(rect, 8, 8)
    if blink_count > 1:
        badge_text = f"▶ Blink {blink_count}"
        font = QFont()
        font.setPointSize(8)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        bw = int(fm.horizontalAdvance(badge_text)) + 12
        bh = int(fm.height()) + 4
        bx = 7
        by = 7
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(8, 18, 26, 215))
        painter.drawRoundedRect(bx, by, bw, bh, 5, 5)
        painter.setPen(QColor("#80e6d5"))
        painter.drawText(bx, by, bw, bh, Qt.AlignmentFlag.AlignCenter, badge_text)
    painter.end()
    return out


class SolarPreviewDialog(QDialog):
    """Interactive popup viewer for Solar Survey thumbnails and frame-by-frame blinking."""

    SPEEDS = ((420, "Slow"), (260, "Normal"), (130, "Fast"))

    def __init__(self, media: dict, parent=None):
        super().__init__(parent)
        self.media = dict(media)
        self._frames = [p for p in (media.get("frames") or [])
                        if p in media.get("images", {}) or Path(p).is_file()]
        self._labels = list(media.get("frame_labels") or [])
        self._mode = "blink" if len(self._frames) > 1 else "still"
        self._idx = 0
        self._playing = self._mode == "blink"
        self._invert = False
        self._speed_idx = 1
        self._img_cache: dict[str, QImage] = {}

        self.setWindowTitle(media.get("title") or "Solar Survey Preview")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setStyleSheet("""
            QDialog { background: #0b1620; color: #eaf3f9; }
            QLabel#pvTitle { font-size: 16px; font-weight: 600; color: #eaf3f9; }
            QLabel#pvSub { font-size: 12px; color: #9bb3c7; }
            QLabel#pvHud { font-size: 12px; color: #80e6d5; font-weight: 600; }
            QFrame#pvCanvas { background: #071018; border: 1px solid #2b4257; border-radius: 10px; }
            QPushButton { background: #132535; color: #eaf3f9; border: 1px solid #2e485f;
                          border-radius: 7px; padding: 6px 12px; }
            QPushButton:hover { border-color: #80e6d5; }
            QPushButton:checked { background: #183a47; border-color: #80e6d5; color: #80e6d5; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        title = QLabel(media.get("title") or "Solar Survey Preview")
        title.setObjectName("pvTitle")
        title.setWordWrap(True)
        root.addWidget(title)

        if media.get("caption"):
            cap = QLabel(media["caption"])
            cap.setObjectName("pvSub")
            cap.setWordWrap(True)
            root.addWidget(cap)

        frame_box = QFrame()
        frame_box.setObjectName("pvCanvas")
        fb = QVBoxLayout(frame_box)
        fb.setContentsMargins(10, 10, 10, 10)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(360, 260)
        fb.addWidget(self.image_label)
        root.addWidget(frame_box)

        self.hud = QLabel("")
        self.hud.setObjectName("pvHud")
        self.hud.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.hud)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.btn_prev = QPushButton("◀ Prev")
        self.btn_play = QPushButton("❚❚ Pause")
        self.btn_next = QPushButton("Next ▶")
        self.btn_speed = QPushButton("Speed: Normal")
        self.btn_mode = QPushButton("Stack + Sun Map")
        self.btn_invert = QPushButton("Invert")
        self.btn_invert.setCheckable(True)
        self.btn_close = QPushButton("Close")

        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.btn_speed.clicked.connect(self._cycle_speed)
        self.btn_mode.clicked.connect(self._toggle_mode)
        self.btn_invert.toggled.connect(self._set_invert)
        self.btn_close.clicked.connect(self.close)

        has_blink = len(self._frames) > 1
        for btn in (self.btn_prev, self.btn_play, self.btn_next, self.btn_speed, self.btn_mode):
            btn.setVisible(has_blink)
            controls.addWidget(btn)
        controls.addWidget(self.btn_invert)
        controls.addStretch(1)
        controls.addWidget(self.btn_close)
        root.addLayout(controls)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._render()
        if self._playing:
            self.timer.start(self.SPEEDS[self._speed_idx][0])

    def _load(self, path: str) -> QImage | None:
        img = self._img_cache.get(path)
        if img is None:
            img = _preview_image(path, self.media.get("images", {}))
            if img.isNull():
                return None
            self._img_cache[path] = img
        return img

    def _render(self):
        if self._mode == "blink" and self._frames:
            idx = self._idx % len(self._frames)
            path = self._frames[idx]
            hud_text = self._labels[idx] if idx < len(self._labels) else f"Frame {idx + 1} of {len(self._frames)}"
            target_w, target_h = 380, 380
        else:
            path = self.media.get("path") or ""
            hud_text = "Shift-and-stack cutout (left) · Position around Sun (right)" if len(self._frames) > 1 else (
                self.media.get("batch") or ""
            )
            target_w, target_h = (520, 260) if len(self._frames) > 1 else (420, 420)
        img = self._load(path)
        if img is None:
            self.image_label.setText("Preview image is no longer on disk.")
            return
        shown = img.copy()
        if self._invert:
            shown.invertPixels(QImage.InvertMode.InvertRgb)
        pix = QPixmap.fromImage(
            shown.scaled(target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )
        self.image_label.setPixmap(pix)
        self.hud.setText(hud_text)
        self.btn_play.setText("❚❚ Pause" if self._playing else "▶ Play")
        self.btn_mode.setText("Stack + Sun Map" if self._mode == "blink" else "▶ Blink Frames")

    def _tick(self):
        if self._mode == "blink" and self._frames:
            self._idx = (self._idx + 1) % len(self._frames)
            self._render()

    def _step(self, delta: int):
        if not self._frames:
            return
        self._mode = "blink"
        self._playing = False
        self.timer.stop()
        self._idx = (self._idx + delta) % len(self._frames)
        self._render()

    def _toggle_play(self):
        if not self._frames:
            return
        self._mode = "blink"
        self._playing = not self._playing
        if self._playing:
            self.timer.start(self.SPEEDS[self._speed_idx][0])
        else:
            self.timer.stop()
        self._render()

    def _cycle_speed(self):
        self._speed_idx = (self._speed_idx + 1) % len(self.SPEEDS)
        ms, label = self.SPEEDS[self._speed_idx]
        self.btn_speed.setText(f"Speed: {label}")
        if self._playing:
            self.timer.start(ms)

    def _toggle_mode(self):
        if self._mode == "blink":
            self._mode = "still"
            self._playing = False
            self.timer.stop()
        else:
            self._mode = "blink"
            self._playing = True
            self.timer.start(self.SPEEDS[self._speed_idx][0])
        self._render()

    def _set_invert(self, checked: bool):
        self._invert = bool(checked)
        self._render()


class CampaignSummary(ResearchCard):
    details = Signal(str)

    def __init__(self):
        super().__init__(lambda: self.details.emit(self.campaign))
        self.campaign = ""
        self.box.setContentsMargins(20, 17, 20, 17)
        self.box.setSpacing(13)
        self.setMaximumHeight(230)
        top = QHBoxLayout()
        self.heading = _label("Whole campaign", "campaignTitle")
        top.addWidget(self.heading)
        self.verified = _label("", "positive")
        self.verified.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.verified, 1)
        top.addWidget(_label("›", "positive"))
        self.box.addLayout(top)
        self.bar = BatchProgress(segmented=True)
        self.box.addWidget(self.bar)
        metrics = QHBoxLayout()
        self.values = []
        self.captions = []
        for caption, align in (("Verified", Qt.AlignmentFlag.AlignLeft),
                               ("Est. time left", Qt.AlignmentFlag.AlignHCenter),
                               ("Your reports", Qt.AlignmentFlag.AlignRight)):
            column = QVBoxLayout()
            column.setSpacing(3)
            value = _label("", "number")
            self.values.append(value)
            self.captions.append(_label(caption))
            for label in (value, self.captions[-1]):
                label.setAlignment(align)
                column.addWidget(label)
            metrics.addLayout(column, 1)
        self.box.addLayout(metrics)
        self.setToolTip("View campaign details")

    def sync(self, c, *, checking_for_work=False):
        self.setVisible("members" in c)
        if "members" not in c:
            return
        self.campaign = c["id"]
        done, total = completed_batches(c), c["units"]
        self.bar.sync(c)
        self.verified.setText(f"{done:,} of {total:,} completed   ·   {percent(done, total)}")
        self.setAccessibleName(f"View campaign details. {self.bar.accessibleDescription()}")
        self.values[0].setText(f"{c['verified']:,}")
        self.captions[1].setText("Volunteers" if checking_for_work else "Est. time left")
        self.values[1].setText(f"{c['members']:,}" if checking_for_work else c.get("estimate", "—"))
        self.setToolTip("View campaign details\n" + self.bar.accessibleDescription() +
                        ("" if checking_for_work else "\n" + pace_hint(c)))
        self.values[2].setText(f"{c['my_reports']:,}")


class _Timeline(QTextEdit):
    """Align wrapped messages, draw timeline markers, and handle clickable inline previews."""

    media_clicked = Signal(dict)
    _stamp_width = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_media: dict[str, dict] = {}
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

    def _media_at(self, pos) -> dict | None:
        if not self._image_media:
            return None
        cursor = self.cursorForPosition(pos)
        for probe in (cursor,):
            fmt = probe.charFormat()
            if fmt.isImageFormat():
                uri = fmt.toImageFormat().name()
                if uri in self._image_media:
                    return self._image_media[uri]
        # cursorForPosition may land immediately before the inline image object character
        right = QTextCursor(cursor)
        if right.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor, 1):
            fmt = right.charFormat()
            if fmt.isImageFormat():
                uri = fmt.toImageFormat().name()
                if uri in self._image_media:
                    return self._image_media[uri]
        return None

    def mouseMoveEvent(self, event):
        media = self._media_at(event.position().toPoint())
        if media is not None:
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
            tip = "Click to open blinking preview" if len(media.get("frames") or []) > 1 else "Click to enlarge preview"
            self.viewport().setToolTip(tip)
        else:
            self.viewport().setCursor(Qt.CursorShape.IBeamCursor)
            self.viewport().setToolTip("")
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            media = self._media_at(event.position().toPoint())
            if media is not None:
                self.media_clicked.emit(media)
                event.accept()
                return
        super().mousePressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._align_timestamps()

    def _align_timestamps(self):
        # A hanging indent aligns wrapped lines even when the wide layout uses a larger font.
        width = QFontMetricsF(self.font()).horizontalAdvance("00:00:00    ")
        if width == self._stamp_width:
            return
        self._stamp_width = width
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        block = QTextBlockFormat()
        block.setLeftMargin(24 + width)
        block.setTextIndent(-width)
        block.setBottomMargin(20)
        cursor.setBlockFormat(block)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.document().isEmpty():
            return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        block = self.cursorForPosition(self.viewport().rect().topLeft()).block()
        previous = -8 if block.blockNumber() else None
        while block.isValid():
            y = self.cursorRect(QTextCursor(block)).center().y()
            if previous is not None:
                painter.fillRect(9, previous + 6, 1, y - previous - 12, QColor("#354961"))
            previous = y
            if y > self.viewport().height() + 6:
                break
            if y >= -6:
                if block.blockNumber() == 0:
                    painter.setBrush(QColor("#23515b"))
                    painter.drawEllipse(2, y-7, 14, 14)
                painter.setBrush(QColor("#80e6d5" if block.blockNumber() == 0 else "#48617b"))
                painter.drawEllipse(5, y-4, 8, 8)
            block = block.next()
        painter.end()


class ActivityLog(QWidget):
    """Selectable, newest first. Supports compact clickable thumbnails for Solar batches."""
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(_label("This session", "campaignTitle", wrap=False), 1)
        self.previews_toggle = _button("Previews", None, "link")
        self.previews_toggle.setCheckable(True)
        self.previews_toggle.setChecked(True)
        self.previews_toggle.setToolTip("Show or hide solar preview images in the activity log")
        self.previews_toggle.toggled.connect(self._toggle_previews)
        self.previews_toggle.setVisible(False)
        top.addWidget(self.previews_toggle)
        self.state = _label("", "positive", wrap=False)
        top.addWidget(self.state)
        box.addLayout(top)
        self.log = _Timeline()
        self.log.setReadOnly(True)
        self.log.setUndoRedoEnabled(False)
        self.log.setAccessibleName("Session activity, latest event first")
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.log.setPlaceholderText("Session events will appear here.")
        self.log.media_clicked.connect(self._open_preview)
        box.addWidget(self.log, 1)
        self.resources = _label("", wrap=False)
        self.resources.setStyleSheet("border-top:1px solid #354961; padding-top:12px;")
        box.addWidget(self.resources)
        self.previous = ()
        self._show_previews = True
        self._thumb_cache: OrderedDict[tuple[str, bool, int], QImage] = OrderedDict()
        self._preview_dialog = None

    def _toggle_previews(self, checked: bool):
        self._show_previews = bool(checked)
        self.previews_toggle.setText("Previews" if self._show_previews else "Previews off")
        events = self.previous
        self.previous = ()
        self.sync(events)

    def _cached_thumb(self, media: dict) -> QImage | None:
        path = str(media.get("path") or "")
        highlight = media.get("kind") == "candidate"
        blink_n = len(media.get("frames") or [])
        key = (path, highlight, blink_n)
        if key in self._thumb_cache:
            self._thumb_cache.move_to_end(key)
            return self._thumb_cache[key]
        img = _rounded_thumbnail(path, highlight=highlight, blink_count=blink_n, images=media.get("images"))
        if img is None:
            return None
        self._thumb_cache[key] = img
        while len(self._thumb_cache) > _THUMB_CACHE_MAX:
            self._thumb_cache.popitem(last=False)
        return img

    def _open_preview(self, media: dict):
        if self._preview_dialog is not None:
            try:
                self._preview_dialog.close()
            except RuntimeError:
                pass
        dlg = SolarPreviewDialog(media, self.window())
        self._preview_dialog = dlg
        dlg.destroyed.connect(lambda: setattr(self, "_preview_dialog", None))
        dlg.show()

    def sync(self, events):
        current = tuple(events)
        if current == self.previous:
            return
        bar = self.log.verticalScrollBar()
        # Keep the reader's place if they scrolled down to an older event.
        index = None
        if bar.value() and self.previous:
            anchor = self.log.cursorForPosition(self.log.viewport().rect().topLeft()).block()
            offset = self.log.cursorRect(QTextCursor(anchor)).top()
            # One update can add several events, even when the history is full.
            added = next((i for i, event in enumerate(reversed(current))
                          if event == self.previous[-1]), len(current))
            index = anchor.blockNumber() + added
        self.previous = current
        doc = self.log.document()
        self.log._image_media.clear()
        cursor = QTextCursor(doc)
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.removeSelectedText()
        if not current:
            return
        self.log._align_timestamps()
        stamp_format = QTextCharFormat()
        stamp_format.setForeground(QColor("#a6bed6"))
        accent = QTextCharFormat()
        accent.setForeground(QColor("#80e6d5"))
        accent.setFontWeight(QFont.Weight.DemiBold)
        normal = QTextCharFormat()
        caption_fmt = QTextCharFormat()
        caption_fmt.setForeground(QColor("#8ca7be"))
        cap_font = QFont(self.log.font())
        if cap_font.pixelSize() > 0:
            cap_font.setPixelSize(max(11, cap_font.pixelSize() - 3))
        else:
            cap_font.setPointSize(max(8, cap_font.pointSize() - 2))
        caption_fmt.setFont(cap_font)

        has_media = any(len(e) > 2 and isinstance(e[2], dict) for e in current)
        self.previews_toggle.setVisible(has_media)

        images_shown = 0
        cursor.beginEditBlock()
        for i, entry in enumerate(reversed(current)):
            stamp, message = entry[0], entry[1]
            media = entry[2] if len(entry) > 2 else None
            if i:
                cursor.insertBlock()
            cursor.insertText(stamp + "    ", stamp_format)
            lead = message.startswith(("Possible asteroid candidate", "Possible exoplanet transit",
                                       "Possible eclipsing binary", "Another dip matches",
                                       "Possible comet or asteroid candidate", "Independent cross-observatory signal"))
            cursor.insertText(message, accent if not i or lead else normal)
            if self._show_previews and isinstance(media, dict) and images_shown < MAX_INLINE_IMAGES:
                thumb = self._cached_thumb(media)
                if thumb is not None:
                    uri = f"cast-activity://img/{i}"
                    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(uri), thumb)
                    self.log._image_media[uri] = media
                    cursor.insertText("\u2028", normal)
                    img_fmt = QTextImageFormat()
                    img_fmt.setName(uri)
                    img_fmt.setWidth(thumb.width())
                    img_fmt.setHeight(thumb.height())
                    cursor.insertImage(img_fmt)
                    if media.get("caption"):
                        cursor.insertText("\u2028" + str(media["caption"]), caption_fmt)
                    images_shown += 1
        cursor.endEditBlock()
        if index is None:
            bar.setValue(0)
        else:
            block = doc.findBlockByNumber(min(index, doc.blockCount() - 1))
            bar.setValue(bar.value() + self.log.cursorRect(QTextCursor(block)).top() - offset)


class SessionDock(QFrame):
    """The same live worker stays controllable while browsing campaigns and their details."""
    def __init__(self, worker, show_worker):
        super().__init__()
        self.setObjectName("campaign")
        self.worker = worker
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 10, 15, 12)
        top = QHBoxLayout()
        labels = QVBoxLayout()
        self.title = _label("", "campaignTitle")
        self.info = _label("")
        labels.addWidget(self.title)
        labels.addWidget(self.info)
        top.addLayout(labels, 1)
        self.view = _button("Worker  ›", show_worker, "link")
        self.pause = _button("Pause", worker.pause.click, "primary")
        self.stop = _button("Stop", worker.stop.click, "stop")
        for button in (self.view, self.pause, self.stop):
            top.addWidget(button)
        layout.addLayout(top)
        self.segments = SessionBar()
        layout.addWidget(self.segments)
        self.step = _label("")
        layout.addWidget(self.step)
        self.sync()

    def sync(self):
        worker = self.worker
        run = worker.run
        self.setVisible(run.active)
        if not run.active:
            return
        headline, basis = session_estimate(run, monotonic())
        self.title.setText("This session · " + headline)
        self.title.setToolTip(basis)
        summary = worker.check_summary() if run.checking_for_work else worker.session_count()
        self.info.setText(worker.campaign.currentText() + " · " + summary)
        self.segments.sync(run.completed, 0 if run.waiting else worker.target(), bool(run.batch))
        self.step.setText(worker.batch_label())
        self.pause.setText(worker.pause.text())
        self.pause.setEnabled(worker.pause.isEnabled())
        self.stop.setText(worker.stop.text())
        self.stop.setEnabled(worker.stop.isEnabled())
