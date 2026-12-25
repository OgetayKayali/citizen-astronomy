"""Inline transit plots for the Differential Photometry workspace."""
from copy import deepcopy
import csv
from html import escape
import json
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QThread, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QTextBrowser, QVBoxLayout, QWidget)

from photometry_app.ui.flow_layout import WrappingToolbarLayout


def _catalog_transit_targets(planets, rows):
    # Older observations recorded the host ID without its catalog.
    missing_catalogs = {p.metadata["measured_source_id"]: set() for p in planets
                        if p.metadata.get("measured_source_id") and not p.metadata.get("measured_source_catalog")}
    if missing_catalogs:
        for row in rows:
            if row.source_id in missing_catalogs and not row.is_reference:
                missing_catalogs[row.source_id].add(row.catalog)
    for planet in planets:
        host = planet.metadata.get("measured_source_id")
        catalog = planet.metadata.get("measured_source_catalog")
        if not catalog and len(missing_catalogs.get(host, ())) == 1:
            catalog = next(iter(missing_catalogs[host]))
        yield planet.name, f"{planet.catalog}:{planet.source_id}", f"{catalog}:{host}" if catalog and host else None


def transit_source_roles(report):
    planets = report.field_catalog.exoplanets if report.field_catalog else ()
    targets = [(planet_key, host_key) for _, planet_key, host_key in _catalog_transit_targets(planets, report.measurements)]
    targets.extend((item.get("planet_key"), item.get("host_key")) for item in report.transit_reports)
    roles = {host: "Exoplanet host" for _, host in targets if host}
    roles.update({planet: "Exoplanet" for planet, _ in targets if planet})
    return roles


def _fit_path(item):
    if item.get("fit_path"):
        return Path(item["fit_path"])
    if item.get("image"):  # Older report indexes only stored the export path.
        return Path(item["image"]).with_name("Fit.json")
    return None


class TransitNavigationToolbar(NavigationToolbar2QT):
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems if item[0] in {"Home", "Pan", "Zoom"})


class TransitRefitWorker(QThread):
    def __init__(self, report, planets, rows, settings, output, signature, parent):
        super().__init__(parent)
        self.report = report
        self.signature = signature
        self.inputs = deepcopy((planets, rows, settings, output))
        self.results = None
        self.error = ""

    def run(self):
        from photometry_app.core.pipeline import PipelineCancelled
        from photometry_app.core.transit_report import make_transit_reports

        def check():
            if self.isInterruptionRequested():
                raise PipelineCancelled("Stopped.")

        try:
            self.results = make_transit_reports(*self.inputs, lambda message: None, check)
        except PipelineCancelled:
            pass
        except Exception as exc:
            self.error = str(exc)


class TransitPlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self.request = None
        self.details = []
        self._plot_key = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        actions = WrappingToolbarLayout(spacing=6, vertical_spacing=6)
        actions.setContentsMargins(0, 0, 0, 0)
        self.selector = QComboBox()
        self.selector.setAccessibleName("Planet and observing run")
        self.selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.selector.setMinimumContentsLength(14)
        self.selector.setMaximumWidth(280)
        self.selector.currentIndexChanged.connect(self._select)
        actions.addWidget(self.selector)
        self.axis_control = QWidget()
        axis_layout = QHBoxLayout(self.axis_control)
        axis_layout.setContentsMargins(0, 0, 0, 0)
        self.axis_selector = QComboBox()
        self.axis_selector.setAccessibleName("Transit plot x-axis")
        self.axis_selector.addItem("Time (UTC)", "utc")
        self.axis_selector.addItem("Orbital phase", "phase")
        axis_label = QLabel("X-axis")
        axis_label.setBuddy(self.axis_selector)
        axis_layout.addWidget(axis_label)
        axis_layout.addWidget(self.axis_selector)
        self.axis_selector.currentIndexChanged.connect(self._select)
        actions.addWidget(self.axis_control)
        self.axis_control.hide()
        self.canvas = FigureCanvasQTAgg(Figure())
        self.canvas.setAccessibleName("Transit light curve and residuals")
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.navigation = TransitNavigationToolbar(self.canvas, self, coordinates=False)
        actions.addWidget(self.navigation)
        self.navigation.hide()
        actions.addStretch()
        self.details_button = QPushButton("Report details")
        self.details_button.setToolTip("View transit timing, fit measurements and observing equipment")
        self.details_button.clicked.connect(self._show_details)
        self.details_button.hide()
        actions.addWidget(self.details_button)
        self.open_folder = QPushButton("Open report folder")
        self.open_folder.clicked.connect(self._open_folder)
        actions.addWidget(self.open_folder)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.canvas, 1)
        self.canvas.hide()

    def clear(self, message=""):
        self.request = None
        if self.worker:
            self.worker.requestInterruption()
        self._list([], message)

    def shutdown(self):
        self.clear()
        if self.worker:
            self.worker.wait()

    def display(self, report, rows, settings, output, band, source_keys):
        from photometry_app.core.transit_report import transit_input_signature
        planets = report.field_catalog.exoplanets if report.field_catalog else []
        host_ids = {p.metadata.get("measured_source_id") for p in planets} - {None}
        rows = [r for r in rows if r.source_id in host_ids and not r.is_reference]
        signature = transit_input_signature(planets, rows, settings) if host_ids and settings else None
        self.request = (report, planets, rows, settings, output, signature, band, source_keys)
        self._refresh()

    def _refresh(self):
        report, planets, rows, settings, output, signature, band, source_keys = self.request
        if self.worker:
            if self.worker.report is not report or self.worker.signature != signature:
                self.worker.requestInterruption()
            self._list([], "Updating the transit fit…")
            return
        if signature and any(item.get("input_signature") != signature or
                             ((path := _fit_path(item)) is not None and not path.is_file())
                             for item in report.transit_reports):
            self._list([], "Updating the transit fit…")
            self.worker = TransitRefitWorker(report, planets, rows, settings, output, signature, self)
            self.worker.finished.connect(self._finished)
            self.worker.start()
            return
        previous = self.selector.currentData()
        entries = []
        selected_planets = set()
        # A planet entry can double as the measured source for its siblings.
        # Selecting that planet should show only its own ephemeris.
        host_keys = set(source_keys or ())
        host_keys.difference_update(f"{p.catalog}:{p.source_id}" for p in planets)
        host_keys.difference_update(item.get("planet_key") for item in report.transit_reports)
        if source_keys and any("planet_key" not in item for item in report.transit_reports):
            # Older reports stored the planet name and band in the display title.
            for name, planet_key, host_key in _catalog_transit_targets(planets, rows):
                if planet_key in source_keys or host_key in host_keys:
                    selected_planets.add(name)
        has_target_report = False
        for item in report.transit_reports:
            parts = item["name"].split(" · ")
            if source_keys:
                if "planet_key" in item:
                    if item["planet_key"] not in source_keys and item.get("host_key") not in host_keys:
                        continue
                elif parts[0] not in selected_planets:
                    continue
            has_target_report = True
            item_band = item.get("filter", parts[1] if len(parts) > 1 else "")
            if band and item_band and item_band != ("Unknown" if band == "-" else band):
                continue
            entries.append(item)
        message = "No transit report is available for this filter."
        if not report.transit_reports:
            message = "No transit report is available for this observation."
        if source_keys and not has_target_report:
            message = "No transit report for the selected target. Choose Variable Star to see its brightness measurements."
        self._list(entries, message, previous)

    def _finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.request is None:
            return
        report, _, _, _, _, signature, _, _ = self.request
        if report is worker.report and signature == worker.signature and not worker.isInterruptionRequested():
            if worker.error:
                self._list([], worker.error)
                return
            if worker.results is not None:
                report.transit_reports = worker.results
        self._refresh()

    def _list(self, entries, empty_message, preferred=None):
        self.selector.blockSignals(True)
        self.selector.clear()
        for item in entries:
            self.selector.addItem(item["name"], item)
        if entries and preferred in entries:
            self.selector.setCurrentIndex(entries.index(preferred))
        self.selector.blockSignals(False)
        self.selector.setVisible(len(entries) > 1)
        self._select()
        if not entries:
            self.status.setText(empty_message)
            self.status.setVisible(bool(empty_message))

    def _select(self):
        from photometry_app.core.transit_plot import transit_detail_groups, transit_figure

        item = self.selector.currentData() or {}
        path = _fit_path(item)
        self.status.setText(item.get("message") or item.get("name", ""))
        self.canvas.setAccessibleDescription(self.status.text())
        self.open_folder.setVisible(path is not None and path.parent.is_dir())
        axis = self.axis_selector.currentData()
        settings = self.request[3] if self.request else None
        theme = settings.theme if settings else "gruvbox"
        custom = settings.custom_theme_colors if settings else {}
        try:
            key = (path, path.stat().st_mtime_ns, axis, theme, dict(custom or {})) if path else None
            if key is not None and key == self._plot_key:
                return  # Keep the current zoom when the selection and data are unchanged.
            if self.navigation.mode:
                if self.navigation.mode.name == "PAN":
                    self.navigation.pan()
                else:
                    self.navigation.zoom()
            if path is not None:
                record = json.loads(path.read_text(encoding="utf-8"))
                csv_path = path.with_name("Measurements.csv")
                if not record.get("midpoints_utc") and csv_path.is_file():
                    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                        timestamps = [row["midpoint_utc"] for row in csv.DictReader(stream)
                                      if not row.get("excluded_reason")]
                    if len(timestamps) == len(record["fit"]["phase"]) and all(timestamps):
                        record["midpoints_utc"] = timestamps
                planet = record["planet"]
                has_utc = bool(record.get("midpoints_utc") or record.get("target_radec_deg")
                               or (planet.get("ra_j2000") and planet.get("dec_j2000")))
                transit_figure(record, theme, custom, x_axis=axis if has_utc else "phase", figure=self.canvas.figure)
                self.details = transit_detail_groups(record)
                self._plot_key = key
                self.navigation.update()
                self.axis_control.setVisible(has_utc)
                self.navigation.show()
                self.details_button.show()
                self.status.hide()
                self.canvas.show()
                self.canvas.draw_idle()
                return
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            self.status.setText(f"Could not plot the saved transit measurements. Generate photometry again to rebuild the fit. ({exc})")
        self._plot_key = None
        self.details = []
        self.canvas.figure.clear()
        self.navigation.update()
        self.canvas.hide()
        self.navigation.hide()
        self.axis_control.hide()
        self.details_button.hide()
        self.status.setVisible(bool(self.status.text()))

    def _show_details(self):
        if not self.details:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Transit report details")
        dialog.resize(540, 600)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser(dialog)
        browser.setAccessibleName("Transit report details")
        sections = [f"<h2>{escape(self.selector.currentText())}</h2>"]
        for title, fields in self.details:
            sections.append(f"<h3>{escape(title)}</h3><table cellspacing='5'>")
            for label, value in fields:
                sections.append(f"<tr><td>{escape(label)}&nbsp;&nbsp;</td><td>{escape(str(value))}</td></tr>")
            sections.append("</table>")
        browser.setHtml("".join(sections))
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _open_folder(self):
        path = _fit_path(self.selector.currentData() or {})
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
