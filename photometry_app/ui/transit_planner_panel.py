from datetime import datetime

from PySide6.QtCore import QDate, QRectF, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDateEdit, QDoubleSpinBox, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from photometry_app.core.transit_planner import SUN_LIMIT, plan_transits
from photometry_app.core.variable_ephemeris import _resolve_timezone


def _window_text(start, end):
    if start.utcoffset() != end.utcoffset():
        return f"{start:%d %b %H:%M %Z} – {end:%d %b %H:%M %Z}"
    if start.date() != end.date():
        return f"{start:%d %b %H:%M} – {end:%d %b %H:%M}"
    return f"{start:%d %b}  {start:%H:%M} – {end:%H:%M}"


class _WindowItem(QTableWidgetItem):
    def __init__(self, text, sort_key):
        super().__init__(text)
        self.sort_key = sort_key

    def __lt__(self, other):
        return bool(self.sort_key < other.sort_key)


class _TransitTimeline(QWidget):
    """The track spans first to last contact. The accent spans the observable interval."""
    def __init__(self):
        super().__init__()
        self.transit = None
        self.setFixedHeight(self.fontMetrics().height() * 2 + 30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Predicted transit and visible interval")

    def set_event(self, event):
        self.transit = event
        self.setAccessibleDescription(
            f"Transit {_window_text(event.start, event.end)}. Visible {_window_text(event.visible_start, event.visible_end)}.")
        self.update()

    def paintEvent(self, event):
        e = self.transit
        if e is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        ink = palette.color(QPalette.ColorRole.WindowText)
        accent = palette.color(QPalette.ColorRole.Highlight)
        track = palette.color(QPalette.ColorRole.WindowText)
        track.setAlpha(55)
        left, width = 4, self.width() - 8
        duration = e.end.timestamp() - e.start.timestamp()
        def position(when):
            return left + width * (when.timestamp() - e.start.timestamp()) / duration
        h = self.fontMetrics().height()
        y = h + 7
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(left, y, width, 6), 3, 3)
        a, b = position(e.visible_start), position(e.visible_end)
        p.setBrush(accent)
        p.drawRoundedRect(QRectF(a, y, max(1., b-a), 6), 3, 3)
        p.setPen(ink)
        for label, moment, alignment in (("Start", e.start, Qt.AlignmentFlag.AlignLeft),
                                         ("Midpoint", e.mid, Qt.AlignmentFlag.AlignHCenter),
                                         ("End", e.end, Qt.AlignmentFlag.AlignRight)):
            x = round(position(moment))
            p.drawLine(x, y-2, x, y+8)
            box = QRectF(left, 0, width, h+2)
            if alignment == Qt.AlignmentFlag.AlignHCenter:
                box.moveCenter(QRectF(x, 0, 0, h+2).center())
            p.drawText(box, alignment, label)
            box.moveTop(y + 10)
            p.drawText(box, alignment, moment.strftime("%H:%M"))


class _PlannerWorker(QThread):
    result = Signal(object, str)
    failed = Signal(str)

    def __init__(self, options, parent):
        super().__init__(parent)
        self.options = options

    def run(self):
        try:
            events, stamp = plan_transits(**self.options, cancelled=self.isInterruptionRequested)
            self.result.emit(events, stamp)
        except Exception as exc:
            self.failed.emit(str(exc))


class TransitPlannerPanel(QWidget):
    atlas_requested = Signal(object)

    def __init__(self, *, site, aperture_mm, parent=None):
        super().__init__(parent)
        self.site = site
        self.aperture_mm = aperture_mm
        self.events = []
        self.visible_events = []
        self.stamp = None
        self.worker = None
        self.date = QDateEdit()
        self.date.setCalendarPopup(True)
        self.date.setDisplayFormat("dd MMM yyyy")
        today = datetime.now(_resolve_timezone(site["timezone_name"])).date()
        self.date.setDate(QDate(today.year, today.month, today.day))
        self.nights = QComboBox()
        for count, label in ((1, "1 night"), (3, "3 nights"), (7, "7 nights")):
            self.nights.addItem(label, count)
        self.filter = QComboBox()
        self.filter.addItems(("All visible", "Full transits"))
        if aperture_mm:
            self.filter.addItem("Full transits for my telescope")
            self.filter.setItemData(2, "Full transits where your saved telescope meets ExoClock’s suggested minimum diameter.",
                                    Qt.ItemDataRole.ToolTipRole)
        self.scatter = QDoubleSpinBox()
        self.scatter.setRange(0, 100)
        self.scatter.setDecimals(3)
        self.scatter.setSingleStep(.1)
        self.scatter.setSpecialValueText("Unknown")
        self.scatter.setSuffix(" %")
        self.scatter.setToolTip("Optional. Use the scatter per exposure measured on a steady star of similar brightness with the same settings.")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 10, 0, 0)
        outer.setSpacing(8)
        toolbar = QWidget()
        toolbar.setObjectName("ephemerisSearch")
        controls = QHBoxLayout(toolbar)
        controls.setContentsMargins(14, 9, 14, 9)
        controls.setSpacing(14)
        for label, control in (("First night", self.date), ("Look ahead", self.nights), ("Show", self.filter)):
            caption = QLabel(label)
            caption.setBuddy(control)
            field = QVBoxLayout()
            field.setSpacing(3)
            field.addWidget(caption)
            field.addWidget(control)
            controls.addLayout(field)
        controls.addStretch()
        lat, lon = site["latitude_deg"], site["longitude_deg"]
        if lat is not None and lon is not None:
            location = QLabel(f"{site['timezone_name']}\n{lat:.3f}°, {lon:.3f}°")
            location.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            location.setProperty("muted", True)
            location.setToolTip(f"Observing site · target above {site['min_altitude_deg']:g}° · Sun below {SUN_LIMIT:g}°")
            controls.addWidget(location)
        outer.addWidget(toolbar)

        body = QWidget()
        body.setObjectName("transitPlannerBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(7)
        heading = QHBoxLayout()
        title = QLabel("Observing windows")
        title.setProperty("heading", True)
        heading.addWidget(title)
        heading.addStretch()
        self.catalog = QLabel()
        self.catalog.setProperty("muted", True)
        heading.addWidget(self.catalog)
        layout.addLayout(heading)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        diameter_tip = ("ExoClock’s suggested minimum diameter of the telescope’s main lens or mirror for measuring "
                        "this dip. Exposure time, filter and sky conditions also affect precision.")
        headers = ("Planet", "Visible window", "Coverage", "Light lost (R)", "Peak altitude",
                   "V mag", "RA / Dec (J2000)", "Suggested telescope diameter")
        tips = ("Planet and host star", f"Observable part of the transit in {site['timezone_name']}",
                "Full means both the start and end are visible from your site",
                "Predicted percentage drop in red light", "Highest altitude during the visible interval",
                "Smaller magnitudes indicate brighter stars", "Host coordinates in hours and signed degrees",
                diameter_tip)
        self.table = QTableWidget(0, len(headers))
        self.table.setObjectName("transitWindows")
        accent = self.palette().color(QPalette.ColorRole.Highlight)
        base = self.palette().color(QPalette.ColorRole.Base)
        selected = ", ".join(str(round(.28 * a + .72 * b)) for a, b in zip(accent.getRgb()[:3], base.getRgb()[:3]))
        self.table.setStyleSheet(
            f"QTableWidget#transitWindows::item:selected {{ background-color: rgb({selected}); color: palette(text); }}")
        self.table.setAccessibleName("Visible transit windows")
        self.table.setHorizontalHeaderLabels(headers)
        for column, tip in enumerate(tips):
            self.table.horizontalHeaderItem(column).setToolTip(tip.rstrip(".") + ". Click to sort.")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        header.setSortIndicator(1, Qt.SortOrder.AscendingOrder)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table, 1)
        outer.addWidget(body, 1)

        self.inspector = QWidget()
        self.inspector.setObjectName("transitInspector")
        inspector = QVBoxLayout(self.inspector)
        inspector.setContentsMargins(14, 10, 14, 12)
        inspector.setSpacing(8)
        top = QHBoxLayout()
        self.name = QLabel()
        self.name.setProperty("heading", True)
        self.coverage = QLabel()
        self.coverage.setProperty("muted", True)
        top.addWidget(self.name)
        top.addWidget(self.coverage)
        top.addStretch()
        self.coordinates = QLabel()
        self.coordinates.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top.addWidget(self.coordinates)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setAccessibleName("Copy coordinates")
        self.copy_button.setAutoDefault(False)
        self.copy_button.setToolTip("Copy the host star’s J2000 right ascension and declination")
        self.copy_button.clicked.connect(self._copy_coordinates)
        top.addWidget(self.copy_button)
        self.atlas_button = QPushButton("Open in Sky Atlas")
        self.atlas_button.setAutoDefault(False)
        self.atlas_button.setToolTip("Center Sky Atlas on this planet’s host star")
        self.atlas_button.clicked.connect(self._open_in_atlas)
        top.addWidget(self.atlas_button)
        self.copy_timer = QTimer(self)
        self.copy_timer.setSingleShot(True)
        self.copy_timer.timeout.connect(lambda: self.copy_button.setText("Copy"))
        inspector.addLayout(top)
        columns = QHBoxLayout()
        columns.setSpacing(24)
        timing = QVBoxLayout()
        timing.setSpacing(2)
        self.visible_label = QLabel()
        self.visible_label.setProperty("sectionHeading", True)
        self.visible_label.setWordWrap(True)
        timing.addWidget(self.visible_label)
        self.timeline = _TransitTimeline()
        timing.addWidget(self.timeline)
        self.timing_note = QLabel()
        self.timing_note.setProperty("muted", True)
        self.timing_note.setWordWrap(True)
        timing.addWidget(self.timing_note)
        timing.addStretch()
        columns.addLayout(timing, 3)
        equipment = QVBoxLayout()
        equipment.setSpacing(2)
        self.dip = QLabel()
        self.dip.setProperty("metric", True)
        equipment.addWidget(self.dip)
        self.star = QLabel()
        equipment.addWidget(self.star)
        self.gear = QLabel()
        self.gear.setWordWrap(True)
        self.gear.setToolTip(diameter_tip)
        equipment.addWidget(self.gear)
        precision = QHBoxLayout()
        precision.setSpacing(6)
        scatter_label = QLabel("Scatter per exposure")
        scatter_label.setBuddy(self.scatter)
        scatter_label.setToolTip(self.scatter.toolTip())
        precision.addWidget(scatter_label)
        precision.addWidget(self.scatter)
        precision.addStretch()
        equipment.addLayout(precision)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        equipment.addWidget(self.detail)
        equipment.addStretch()
        columns.addLayout(equipment, 2)
        inspector.addLayout(columns)
        outer.addWidget(self.inspector)
        self.inspector.hide()
        self.date.dateChanged.connect(self.refresh)
        self.nights.currentIndexChanged.connect(self.refresh)
        self.filter.currentIndexChanged.connect(self._display_events)
        self.scatter.valueChanged.connect(self.show_details)
        self.table.itemSelectionChanged.connect(self.show_details)

    def refresh(self):
        self.stop()
        self.events = []
        self.visible_events = []
        self.stamp = None
        self.table.setRowCount(0)
        self.inspector.hide()
        self.catalog.clear()
        if self.site["latitude_deg"] is None or self.site["longitude_deg"] is None:
            self.status.setText("Set Observing Latitude and Longitude in Settings, then reopen Ephemeris.")
            return
        self.status.setText("Finding transits above your horizon after dark…")
        worker = _PlannerWorker(dict(self.site, first_date=self.date.date().toPython(),
                                     nights=self.nights.currentData()), self)
        self.worker = worker
        worker.result.connect(self._loaded)
        worker.failed.connect(self._failed)
        worker.start()

    def stop(self):
        if self.worker is not None:
            from .variable_ephemeris_dialog import _retain_worker_until_finished
            worker, self.worker = self.worker, None
            worker.requestInterruption()
            _retain_worker_until_finished(worker)

    def _failed(self, message):
        if self.worker is not None and self.sender() is self.worker:
            self.status.setText(f"Could not build the transit list. {message}")

    def _loaded(self, events, stamp):
        if self.worker is None or self.sender() is not self.worker:
            return
        self.events = events
        self.stamp = stamp
        self._display_events()

    def _display_events(self):
        if self.stamp is None:
            return
        mode = self.filter.currentIndex()
        self.visible_events = [
            e for e in self.events if (mode == 0 or e.full)
            and (mode < 2 or (e.min_aperture_mm is not None and self.aperture_mm >= e.min_aperture_mm))]
        count = len(self.visible_events)
        previous = self._selected_event()
        if count:
            full = sum(bool(e.full) for e in self.visible_events)
            self.status.setText(f"{count} visible  ·  {full} full  ·  {count-full} partial")
        elif self.events:
            self.status.setText("No transits match this filter. Choose All visible to see other windows.")
        else:
            self.status.setText("No visible transits in this date range.")
        self.catalog.setText(f"ExoClock  ·  {self.stamp}")
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.clearContents()
        self.table.setRowCount(count)
        for index, event in enumerate(self.visible_events):
            aperture = event.min_aperture_mm
            dimming = event.dip_percent
            cells = (
                (event.name, event.name.casefold()),
                (_window_text(event.visible_start, event.visible_end), event.visible_start.timestamp()),
                ("Full transit" if event.full else "Partial", int(event.full)),
                ("—" if dimming is None else f"{dimming:.3f}%", dimming),
                (f"{event.max_altitude:.0f}°", event.max_altitude),
                ("—" if event.magnitude is None else f"{event.magnitude:.2f}", event.magnitude),
                (event.coordinates, (event.ra_deg, event.dec_deg)),
                ("—" if aperture is None else f"~{aperture:.0f} mm", aperture))
            for col, (value, key) in enumerate(cells):
                item = _WindowItem(value, key if key is not None else float("-inf"))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, event)
                if col in (2, 3, 4, 5, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(index, col, item)
        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)
        if count:
            row = next((i for i in range(count) if self.table.item(i, 0).data(Qt.ItemDataRole.UserRole) == previous), 0)
            self.table.setCurrentCell(row, 0)
            self.table.selectRow(row)
        self.show_details()

    def _selected_event(self):
        rows = self.table.selectionModel().selectedRows(0)
        return rows[0].data(Qt.ItemDataRole.UserRole) if rows else None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Preserve coordinates and observing times in the list at laptop widths.
        # The inspector also shows all three secondary measurements.
        compact = event.size().width() < 980
        for col in (4, 5, 7):
            self.table.setColumnHidden(col, compact)

    def _copy_coordinates(self):
        event = self._selected_event()
        if event:
            QApplication.clipboard().setText(event.coordinates)
            self.copy_button.setText("Copied")
            self.copy_timer.start(1500)

    def _open_in_atlas(self):
        event = self._selected_event()
        if event is not None:
            self.atlas_requested.emit(event)

    def show_details(self):
        event = self._selected_event()
        self.inspector.setVisible(event is not None)
        if event is None:
            return
        self.name.setText(event.name)
        self.coverage.setText("Full transit" if event.full else "Partial transit")
        self.copy_button.setText("Copy")
        self.coordinates.setText(f"RA / Dec (J2000)    {event.coordinates}")
        self.visible_label.setText(f"Visible   {_window_text(event.visible_start, event.visible_end)}")
        self.timeline.set_event(event)
        self.timeline.setToolTip(f"Accent color shows the visible interval. Predicted transit: "
                                 f"{event.start:%d %b %H:%M %Z} to {event.end:%d %b %H:%M %Z}.")
        duration = round((event.visible_end.timestamp() - event.visible_start.timestamp()) / 60)
        hours, minutes = divmod(duration, 60)
        uncertainty = ("Midpoint uncertainty unavailable" if event.timing_error_min is None
                       else f"Midpoint ±{event.timing_error_min:.1f} min")
        self.timing_note.setText(f"{hours} h {minutes:02d} min visible  ·  {uncertainty}")
        depth = event.dip_percent
        self.dip.setText("Red-light dip unavailable" if depth is None else f"{depth:.3f}% light lost in red")
        self.dip.setToolTip("" if depth is None else f"Expected depth {event.depth_mmag:g} mmag")
        magnitude = "V magnitude unavailable" if event.magnitude is None else f"Star {event.magnitude:.2f} V mag"
        self.star.setText(f"{magnitude}  ·  Peak altitude {event.max_altitude:.0f}°")
        guide = ("No telescope diameter estimate available." if event.min_aperture_mm is None else
                 f"ExoClock suggests a lens or mirror about {event.min_aperture_mm:.0f} mm across or larger.")
        if self.aperture_mm:
            guide += f" Your telescope is {self.aperture_mm:g} mm."
        self.gear.setText(guide)
        ratio = self.scatter.value()
        self.detail.setVisible(bool(ratio and depth is not None))
        if ratio and depth is not None:
            self.detail.setText(f"Dip is {depth / ratio:.2f}× your single-exposure scatter.")
