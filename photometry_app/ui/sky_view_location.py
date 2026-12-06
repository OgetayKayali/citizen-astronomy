"""Observer-site selection for Sky Atlas, using offline vector maps."""
from __future__ import annotations

import json
from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThreadPool, QUrl, QUrlQuery, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from photometry_app.core.settings import AppSettings, ObservingSitePreset
from photometry_app.ui.location_map_data import AreaDownload, MapArchive, MERCATOR_LIMIT, coordinates, world_point
from photometry_app.ui.location_map_renderer import LocationMapRenderer
from photometry_app.ui.sky_atlas_controls import ATLAS_SETTINGS_STYLE, panel_heading


@dataclass(frozen=True)
class _SkyViewObservingSiteSelection:
    site_name: str
    latitude_deg: float
    longitude_deg: float
    elevation_m: float | None


def _coordinates(latitude: float, longitude: float) -> str:
    return f"{abs(latitude):.3f}°{'N' if latitude >= 0 else 'S'}  {abs(longitude):.3f}°{'E' if longitude >= 0 else 'W'}"


class _SkyViewLocationMapWidget(QWidget):
    selectionChanged = Signal(float, float)

    def __init__(self, latitude_deg: float = 0.0, longitude_deg: float = 0.0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._latitude = latitude_deg
        self._longitude = longitude_deg
        self._name = ""
        self._zoom = 1.0
        self._center = QPointF(*world_point(16, 0))
        self.archive = MapArchive()
        self.renderer = LocationMapRenderer(self.archive)
        self.destroyed.connect(self.archive.close)
        self._press: QPointF | None = None
        self._drag_center = QPointF()
        self._dragged = False
        self.setMinimumSize(220, 128)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Observing site on the world map")
        self.setAccessibleDescription("Click to choose a location, drag to pan, or use the coordinate fields below.")

    def sizeHint(self) -> QSize:
        return QSize(640, 280)

    def selected_location(self) -> tuple[float, float]:
        return self._latitude, self._longitude

    def set_site_name(self, text: str) -> None:
        self._name = text.strip()
        self.update()

    def set_selected_location(self, latitude_deg: float, longitude_deg: float, *, recenter: bool) -> None:
        latitude = max(-90.0, min(90.0, latitude_deg))
        longitude = max(-180.0, min(180.0, longitude_deg))
        changed = (latitude, longitude) != self.selected_location()
        self._latitude, self._longitude = latitude, longitude
        if recenter:
            self.reset_view()
        self.update()
        if changed:
            self.selectionChanged.emit(latitude, longitude)

    def _scale(self) -> float:
        return max(self.width(), self.height()) * self._zoom

    def _set_center(self, x: float, y: float) -> None:
        half = self.height() / (2 * self._scale())
        polar_edge = world_point(90, 0)[1]
        self._center = QPointF(x % 1, min(1 - polar_edge - half, max(polar_edge + half, y)))

    def _point(self, latitude: float, longitude: float) -> QPointF:
        x, y = world_point(latitude, longitude)
        dx = (x - self._center.x() + 0.5) % 1 - 0.5
        return QPointF(self.width()/2 + dx*self._scale(), self.height()/2 + (y-self._center.y())*self._scale())

    def _location(self, point: QPointF) -> tuple[float, float]:
        return coordinates(self._center.x() + (point.x()-self.width()/2)/self._scale(),
                           self._center.y() + (point.y()-self.height()/2)/self._scale())

    def reset_view(self) -> None:
        self._set_center(*world_point(self._latitude, self._longitude))
        self.update()

    def street_view(self, latitude: float, longitude: float) -> None:
        self._zoom = 256 * 2**16 / max(1, self.width(), self.height())
        self._set_center(*world_point(latitude, longitude))
        self.update()

    def _zoom_at(self, factor: float, point: QPointF) -> None:
        x, y = world_point(*self._location(point))
        maximum = 256 * 2**19 / max(1, self.width(), self.height())
        self._zoom = max(1.0, min(maximum, self._zoom * factor))
        self._set_center(x - (point.x()-self.width()/2)/self._scale(),
                         y - (point.y()-self.height()/2)/self._scale())
        self.update()

    def zoom_in(self) -> None:
        self._zoom_at(1.5, QPointF(self.rect().center()))

    def zoom_out(self) -> None:
        self._zoom_at(1 / 1.5, QPointF(self.rect().center()))

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            self._zoom_at(1.5 ** max(-6.0, min(6.0, delta / 120.0)), event.position())
            event.accept()
        else:
            super().wheelEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._set_center(self._center.x(), self._center.y())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
            self._drag_center = QPointF(self._center)
            self._dragged = False
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._press is None:
            super().mouseMoveEvent(event)
            return
        delta = event.position() - self._press
        if delta.manhattanLength() > 4 or self._dragged:
            self._dragged = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            scale = self._scale()
            self._set_center(self._drag_center.x() - delta.x() / scale, self._drag_center.y() - delta.y() / scale)
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
            if not self._dragged:
                self.set_selected_location(*self._location(event.position()), recenter=False)
            self._press = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(bounds, 7, 7)
        painter.setClipPath(clip)
        painter.fillRect(bounds, QColor("#101e30"))
        marker = self._point(self._latitude, self._longitude)
        font = painter.font()
        marker_name = self._name or _coordinates(self._latitude, self._longitude)
        font.setBold(True)
        font.setPixelSize(12)
        painter.setFont(font)
        fm = painter.fontMetrics()
        text = fm.elidedText(marker_name, Qt.TextElideMode.ElideRight, min(210, self.width()-32))
        w = fm.horizontalAdvance(text)+14
        x = max(4.0, min(marker.x()-w/2, self.width()-w-4))
        box = QRectF(x, marker.y()-33 if marker.y()>34 else marker.y()+11, w, 20)
        reserve = box.united(QRectF(marker.x()-9, marker.y()-9, 18, 18)) if bounds.contains(marker) else QRectF()
        painter.save()
        self.renderer.paint(painter, bounds, self._center.x(), self._center.y(), self._scale(), reserve)
        painter.restore()
        if bounds.adjusted(-5, -5, 5, 5).contains(marker):
            painter.setPen(QPen(QColor("#d1fbff"), 1.7))
            painter.setBrush(QColor(26, 155, 178, 130))
            painter.drawEllipse(marker, 8, 8)
            painter.setBrush(QColor("#f4ffff"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(marker, 2.8, 2.8)
            painter.setBrush(QColor(9, 27, 39, 235))
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(QColor("#e2fbff"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        latitude, _ = coordinates(self._center.x(), self._center.y())
        meters_per_px = max(1e-8, 40075016.69 * math.cos(math.radians(latitude)) / self._scale())
        nominal = 75 * meters_per_px
        power = 10 ** math.floor(math.log10(nominal))
        distance = max(value * power for value in (1, 2, 5) if value * power <= nominal)
        length = distance / meters_per_px
        font.setBold(False)
        font.setPixelSize(11)
        painter.setFont(font)
        scale_text = f"{distance/1000:g} km" if distance >= 1000 else f"{distance:g} m"
        panel = QRectF(7, self.height()-32, max(length+16, 52), 25)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 24, 34, 224))
        painter.drawRoundedRect(panel, 4, 4)
        painter.setPen(QColor("#e0e9eb"))
        painter.drawText(QPointF(14, self.height()-18), scale_text)
        painter.drawLine(QPointF(14,self.height()-13), QPointF(14+length,self.height()-13))
        if self._scale() >= 256 * 2**8 and not self.archive.has_streets(*coordinates(self._center.x(), self._center.y())):
            hint = "Overview only · Place a pin to save street detail"
            hint_width = painter.fontMetrics().horizontalAdvance(hint) + 16
            if hint_width + panel.width() + 24 <= self.width():
                hint_box = QRectF(self.width()-hint_width-7, panel.top(), hint_width, panel.height())
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(12, 24, 34, 224))
                painter.drawRoundedRect(hint_box, 4, 4)
                painter.setPen(QColor("#d3e0e6"))
                painter.drawText(hint_box, Qt.AlignmentFlag.AlignCenter, hint)
        painter.end()


class _SkyViewLocationDialog(QDialog):
    def __init__(self, settings: AppSettings | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setWindowTitle("Sky Atlas · Location")
        self.setObjectName("skyViewLocationDialog")
        self.resize(760, 635)
        self._site_presets = list(settings.observing_site_presets or ()) if settings else []
        self._network = QNetworkAccessManager(self)
        self._lookup: QNetworkReply | None = None
        latitude = (settings.observing_site_latitude_deg or 0.0) if settings else 0.0
        longitude = (settings.observing_site_longitude_deg or 0.0) if settings else 0.0
        elevation = (settings.observing_site_elevation_m or 0.0) if settings else 0.0
        name = (settings.site_name or "").strip() if settings else ""

        self.setStyleSheet(ATLAS_SETTINGS_STYLE + """
            QWidget#skyViewLocationDialog, QWidget#locationBody { background: #101925; }
            QLabel#mapNote { color: #a7bbca; font-size: 11px; }
            QLineEdit, QDoubleSpinBox, QComboBox { color: #e6eef8; background: #182736;
                border: 1px solid #3a4e5f; border-radius: 5px; padding: 5px 7px; }
            QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #7dcedc; }
            QPushButton#locationSave { background: #20505e; border-color: #6ebdc9; }
            QPushButton:disabled { color: #8295a5; background: #16232f; border-color: #30414d; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        root.addWidget(panel_heading("Location", title=True))

        body = QWidget()
        body.setObjectName("locationBody")
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 4, 0)
        content.setSpacing(8)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        controls = QHBoxLayout()
        controls.addWidget(panel_heading("Observing site"))
        controls.addStretch()
        self._location_map_widget = _SkyViewLocationMapWidget(latitude, longitude)
        self._location_map_widget.set_site_name(name)
        for caption, action, tip in (
            ("−", self._location_map_widget.zoom_out, "Zoom out"),
            ("+", self._location_map_widget.zoom_in, "Zoom in"),
            ("Center on site", self._location_map_widget.reset_view, "Center the map on this site"),
        ):
            button = QPushButton(caption)
            button.setAutoDefault(False)
            button.setAccessibleName(tip)
            button.setToolTip(tip)
            if len(caption) == 1:
                button.setFixedWidth(30)
            controls.addWidget(button)
            button.clicked.connect(action)
        content.addLayout(controls)
        content.addWidget(self._location_map_widget, 1)
        note = QHBoxLayout()
        instructions = QLabel("Click to place your site · Drag to pan · Scroll to zoom")
        instructions.setWordWrap(True)
        instructions.setObjectName("mapNote")
        note.addWidget(instructions, 1)
        credit = QLabel('<a href="https://openfreemap.org/">OpenFreeMap</a> · '
                        '<a href="https://openmaptiles.org/">© OpenMapTiles</a> · '
                        '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>')
        credit.setOpenExternalLinks(True)
        credit.setObjectName("mapNote")
        note.addWidget(credit)
        content.addLayout(note)

        offline_row = QHBoxLayout()
        self._map_areas = QComboBox()
        self._map_areas.setAccessibleName("Available offline map areas")
        self._map_areas.activated.connect(self._open_map_area)
        offline_row.addWidget(self._map_areas)
        self._map_status = QLabel()
        self._map_status.setObjectName("mapNote")
        self._map_status.setWordWrap(True)
        offline_row.addWidget(self._map_status, 1)
        self._area_action = QPushButton()
        self._area_action.setAutoDefault(False)
        self._area_action.clicked.connect(self._use_street_map)
        offline_row.addWidget(self._area_action)
        content.addLayout(offline_row)
        self._area_job = None
        self._refresh_map_areas()
        self._location_map_widget.selectionChanged.connect(self._sync_area_action)
        self.finished.connect(self._stop_area_job)

        line = QHBoxLayout()
        line.addWidget(panel_heading("Site details"))
        line.addStretch()
        self._saved_sites_combo = QComboBox()
        self._saved_sites_combo.setAccessibleName("Saved sites")
        self._saved_sites_combo.activated.connect(self._load_selected_saved_site)
        line.addWidget(self._saved_sites_combo)
        self._delete_saved_site_button = QPushButton("Remove")
        self._delete_saved_site_button.setAutoDefault(False)
        self._delete_saved_site_button.setToolTip("Remove this site from saved sites")
        self._delete_saved_site_button.clicked.connect(self._delete_selected_saved_site)
        line.addWidget(self._delete_saved_site_button)
        content.addSpacing(2)
        content.addLayout(line)

        fields = QGridLayout()
        fields.setVerticalSpacing(4)
        for col in range(3):
            fields.setColumnStretch(col, 1)
        self._site_name_input = QLineEdit(name)
        self._site_name_input.setPlaceholderText("Optional site name")
        self._site_name_input.setAccessibleName("Site name")
        self._site_name_input.textChanged.connect(self._location_map_widget.set_site_name)
        self._site_name_input.textChanged.connect(self._cancel_lookup)
        self._name_lookup_button = QPushButton("Look up name")
        self._name_lookup_button.setToolTip("Look up the coordinates with OpenStreetMap online")
        self._name_lookup_button.setAutoDefault(False)
        self._name_lookup_button.clicked.connect(self._request_name)
        fields.addWidget(self._site_name_input, 0, 0, 1, 2)
        fields.addWidget(self._name_lookup_button, 0, 2)
        self._latitude_spin = self._coordinate_field("Latitude", latitude, -90, 90, "°", 5)
        self._longitude_spin = self._coordinate_field("Longitude", longitude, -180, 180, "°", 5)
        self._elevation_spin = self._coordinate_field("Elevation", elevation, -500, 12000, " m", 1)
        for col, (label, editor) in enumerate((("Latitude", self._latitude_spin), ("Longitude", self._longitude_spin), ("Elevation", self._elevation_spin))):
            caption = QLabel(label)
            caption.setBuddy(editor)
            fields.addWidget(caption, 1, col)
            fields.addWidget(editor, 2, col)
        content.addLayout(fields)
        self._status = QLabel()
        self._status.setObjectName("mapNote")
        self._status.setWordWrap(True)
        self._status.hide()
        content.addWidget(self._status)
        self._location_map_widget.selectionChanged.connect(self._map_selected)
        self._latitude_spin.valueChanged.connect(self._coordinate_edited)
        self._longitude_spin.valueChanged.connect(self._coordinate_edited)

        footer = QHBoxLayout()
        self._save_to_presets_checkbox = QCheckBox("Keep in saved sites")
        self._save_to_presets_checkbox.setChecked(True)
        footer.addWidget(self._save_to_presets_checkbox)
        footer.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        save = buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setText("Use location")
        save.setObjectName("locationSave")
        save.setDefault(True)
        buttons.accepted.connect(self._handle_accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        root.addLayout(footer)
        self._refresh_saved_sites_combo()
        self.finished.connect(self._cancel_lookup)

    def _refresh_map_areas(self) -> None:
        self._map_areas.clear()
        self._map_areas.setPlaceholderText("Offline maps")
        for name, lat, lon in self._location_map_widget.archive.areas():
            self._map_areas.addItem(name, (lat, lon))
        self._map_areas.setCurrentIndex(-1)
        self._sync_area_action()

    def _open_map_area(self, index: int) -> None:
        coords = self._map_areas.itemData(index)
        if coords:
            self._location_map_widget.street_view(*coords)
        self._map_areas.setCurrentIndex(-1)

    def _sync_area_action(self) -> None:
        if self._area_job is not None:
            return
        world = self._location_map_widget
        lat, lon = world.selected_location()
        available = world.archive.has_streets(lat, lon)
        self._area_action.setEnabled(abs(lat) <= MERCATOR_LIMIT)
        self._map_status.setToolTip("")
        self._area_action.setText("Street view" if available else "Save offline area")
        self._area_action.setToolTip("Zoom to the selected site" if available else
                                     "Download roads and landmarks around the selected pin for offline use")
        if abs(lat) > MERCATOR_LIMIT:
            self._map_status.setText("Street maps end at 85.05° latitude.")
        else:
            self._map_status.setText("Street detail saved at pin" if available else "World overview · Street detail available to download")

    def _use_street_map(self) -> None:
        world = self._location_map_widget
        lat, lon = world.selected_location()
        if self._area_job is not None:
            self._stop_area_job()
            return
        if world.archive.has_streets(lat, lon):
            world.street_view(lat, lon)
            return
        job = AreaDownload(lat, lon, world.archive.cache_path, self._site_name_input.text().strip() or _coordinates(lat, lon))
        self._area_job = job
        self._area_action.setText("Cancel download")
        self._map_status.setText("Preparing offline area…")
        job.signals.progress.connect(self._area_progress)
        job.signals.finished.connect(self._area_finished)
        QThreadPool.globalInstance().start(job)

    def _area_progress(self, done: int, total: int) -> None:
        self._map_status.setText(f"Saving map · {done} / {total} tiles")

    def _stop_area_job(self) -> None:
        if self._area_job is not None:
            self._area_job.cancel.set()

    def _area_finished(self, success: bool, reason: str) -> None:
        job, self._area_job = self._area_job, None
        world = self._location_map_widget
        if success:
            world.archive.reopen()
            world.renderer.tile.cache_clear()
            self._refresh_map_areas()
            if world.selected_location() == (job.lat, job.lon):
                world.street_view(job.lat, job.lon)
            world.update()
        else:
            self._sync_area_action()
            if not job.cancel.is_set():
                self._map_status.setText("Area download failed. Check the connection and retry.")
                self._map_status.setToolTip(reason)

    @staticmethod
    def _coordinate_field(name: str, value: float, minimum: float, maximum: float, unit: str, decimals: int) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setAccessibleName(name)
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(0.1 if unit == "°" else 10)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setKeyboardTracking(False)
        spin.setSuffix(unit)
        spin.setValue(value)
        return spin

    def selection(self) -> _SkyViewObservingSiteSelection:
        return _SkyViewObservingSiteSelection(self._site_name_input.text().strip(), self._latitude_spin.value(),
                                              self._longitude_spin.value(), self._elevation_spin.value())

    def saved_site_presets(self) -> tuple[ObservingSitePreset, ...]:
        return tuple(self._site_presets)

    def _map_selected(self, latitude: float, longitude: float) -> None:
        self._cancel_lookup()
        for spin, value in ((self._latitude_spin, latitude), (self._longitude_spin, longitude)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _coordinate_edited(self) -> None:
        self._location_map_widget.set_selected_location(self._latitude_spin.value(), self._longitude_spin.value(), recenter=True)

    def _refresh_saved_sites_combo(self) -> None:
        self._saved_sites_combo.clear()
        self._saved_sites_combo.setPlaceholderText("Choose a saved site" if self._site_presets else "No saved sites")
        for site in self._site_presets:
            self._saved_sites_combo.addItem(site.name or _coordinates(site.latitude_deg, site.longitude_deg))
        self._saved_sites_combo.setCurrentIndex(-1)
        self._saved_sites_combo.setEnabled(bool(self._site_presets))
        self._delete_saved_site_button.setEnabled(False)

    def _load_selected_saved_site(self) -> None:
        index = self._saved_sites_combo.currentIndex()
        if index < 0:
            return
        self._cancel_lookup()
        preset = self._site_presets[index]
        self._site_name_input.setText(preset.name)
        self._location_map_widget.set_selected_location(preset.latitude_deg, preset.longitude_deg, recenter=True)
        self._elevation_spin.setValue(preset.elevation_m or 0.0)
        self._delete_saved_site_button.setEnabled(True)

    def _delete_selected_saved_site(self) -> None:
        index = self._saved_sites_combo.currentIndex()
        if index >= 0:
            del self._site_presets[index]
            self._refresh_saved_sites_combo()
            self._save_to_presets_checkbox.setChecked(False)

    def _handle_accept(self) -> None:
        if self._save_to_presets_checkbox.isChecked():
            selected = self.selection()
            preset = ObservingSitePreset(name=selected.site_name, latitude_deg=selected.latitude_deg,
                                        longitude_deg=selected.longitude_deg, elevation_m=selected.elevation_m)
            index_by_position = None
            for index, saved in enumerate(self._site_presets):
                if preset.name and saved.name.casefold() == preset.name.casefold():
                    self._site_presets[index] = preset
                    break
                if abs(saved.latitude_deg - preset.latitude_deg) < 1e-6 and abs(saved.longitude_deg - preset.longitude_deg) < 1e-6:
                    index_by_position = index
            else:
                if index_by_position is None:
                    self._site_presets.append(preset)
                else:
                    self._site_presets[index_by_position] = preset
        self.accept()

    def _cancel_lookup(self) -> None:
        reply, self._lookup = self._lookup, None
        if reply is not None:
            reply.abort()
        self._name_lookup_button.setEnabled(True)
        self._status.hide()

    def _request_name(self) -> None:
        self._cancel_lookup()
        site = self.selection()
        url = QUrl("https://nominatim.openstreetmap.org/reverse")
        query = QUrlQuery()
        for key, value in (("format", "jsonv2"), ("lat", str(site.latitude_deg)), ("lon", str(site.longitude_deg)), ("zoom", "10")):
            query.addQueryItem(key, value)
        url.setQuery(query)
        request = QNetworkRequest(url)
        request.setRawHeader(b"User-Agent", b"CitizenAstronomy/0.1 (Sky Atlas observer site)")
        request.setTransferTimeout(8000)
        reply = self._network.get(request)
        self._lookup = reply
        reply.finished.connect(lambda: self._finish_lookup(reply))
        self._name_lookup_button.setEnabled(False)
        self._status.setText("Looking up the place name…")
        self._status.show()

    def _finish_lookup(self, reply: QNetworkReply) -> None:
        reply.deleteLater()
        if reply is not self._lookup:
            return
        self._lookup = None
        self._name_lookup_button.setEnabled(True)
        name = ""
        if reply.error() == QNetworkReply.NetworkError.NoError:
            try:
                result = json.loads(bytes(reply.readAll()))
                address = result.get("address", {}) if isinstance(result, dict) else {}
                if isinstance(address, dict):
                    town = next((address[k] for k in ("city", "town", "village", "municipality", "county") if address.get(k)), "")
                    name = ", ".join(dict.fromkeys(x for x in (town, address.get("state"), address.get("country")) if x))
            except (ValueError, TypeError):
                pass
        if name:
            self._site_name_input.setText(name)
            self._status.setText("Place name from OpenStreetMap.")
        else:
            self._status.setText("Place name unavailable. Enter a name or use these coordinates.")
        self._status.show()
