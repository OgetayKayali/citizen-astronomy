"""Live planet and moon details for the Sky Atlas object panel."""
from datetime import UTC, datetime
from html import escape
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from photometry_app.core.sky_atlas_bodies import BODIES, MOONS, Body
from photometry_app.core.sky_atlas_ephemeris import AU_KM, END, START, BodyState
from photometry_app.core.sky_atlas_frames import timescale
from .planet_surfaces.maps import catalog, flyby_photo
from .sky_atlas_disk import DiskPanel


_COVERAGE = f"{datetime.fromtimestamp(START, UTC):%Y}–{datetime.fromtimestamp(END - 1, UTC):%Y}"


def _moon_summary(state: BodyState) -> str:
    if state.occulted:
        return "Hidden"
    if state.eclipsed:
        return "Eclipse"
    if state.transiting:
        return "Transit"
    if state.partial:
        return "Partial"
    return f"{state.separation:.2f}″" if state.separation < 5 else f"{state.separation:.0f}″"


class PlanetCard(QWidget):
    """An extension of ObjectCardScroll that only consumes published states."""

    frameRequested = Signal()
    bodyRequested = Signal(int)
    geometryChanged = Signal()

    def __init__(self, parent: QWidget | None):
        super().__init__(parent)
        self.hide()
        self.setObjectName("planetCard")
        self.setStyleSheet("""
            #planetCard QLabel { color: #acbfd4; font-size: 12px; }
            #planetCard QLabel#value { color: #edf3fa; font-size: 14px; font-weight: 600; }
            #planetCard QLabel#notice { color: #f3cc84; font-size: 13px; }
            #planetCard QPushButton { color: #d6eaf0; background: #203341; border: 1px solid #455c6b;
                border-radius: 5px; padding: 3px 4px; font-size: 12px; }
            #planetCard QPushButton#framePlanet { color: #a8eff2; border-color: #43757d; }
            #planetCard QPushButton:checked { background: #205760; color: #ecffff; border-color: #67adb8; }
            #planetCard QComboBox { color: #d6eaf0; background: #203341; border: 1px solid #455c6b;
                border-radius: 5px; padding: 3px; font-size: 12px; }
            #planetCard QPushButton:hover, #planetCard QPushButton:focus {
                background: #264254; border-color: #9ed5e1; color: #eef8fc; }
            #planetCard QPushButton:disabled { color: #8795a4; border-color: #354557; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.metrics = QWidget(self)
        grid = QGridLayout(self.metrics)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self.distance, self.diameter, self.illumination = QLabel(), QLabel(), QLabel()
        self.metric_titles = []
        for column, (name, label) in enumerate((
            ("Distance", self.distance), ("Diameter", self.diameter), ("Illuminated", self.illumination),
        )):
            label.setObjectName("value")
            label.setAccessibleName(name)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            title = QLabel(name)
            self.metric_titles.append(title)
            grid.addWidget(title, 0, column)
            grid.addWidget(label, 1, column)
            grid.setColumnStretch(column, 1)
        layout.addWidget(self.metrics)
        self.bearings = QLabel()
        self.bearings.setWordWrap(True)
        self.bearings.setToolTip("Position angle from celestial north through east. Blue follows the "
                                 "anti-solar direction. Gold follows the projected negative orbital velocity.")
        layout.addWidget(self.bearings)
        self.map_credit = QLabel()
        self.map_credit.setWordWrap(True)
        self.map_credit.setOpenExternalLinks(True)
        self.map_credit.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        layout.addWidget(self.map_credit)
        self.offset = QLabel()
        self.notice = QLabel()
        self.notice.setObjectName("notice")
        for label in self.offset, self.notice:
            label.setWordWrap(True)
            layout.addWidget(label)

        actions = QHBoxLayout()
        self.inspect_button = self._button()
        self.inspect_button.setText("Inspect disk")
        self.inspect_button.setToolTip("Enlarge the disk at atlas time or view the archived map")
        self.inspect_button.setCheckable(True)
        actions.addWidget(self.inspect_button)
        self.frame_button = self._button()
        self.frame_button.setObjectName("framePlanet")
        self.frame_button.clicked.connect(self.frameRequested)
        actions.addWidget(self.frame_button)
        layout.addLayout(actions)
        self.disk = DiskPanel(self)
        self.inspect_button.toggled.connect(self._toggle_disk)
        layout.addWidget(self.disk)
        self.heading = QLabel("Moons")
        layout.addWidget(self.heading)
        self.parent_button = self._button()
        self.parent_button.clicked.connect(lambda: self.bodyRequested.emit(BODIES[self._target_id].parent_id))
        layout.addWidget(self.parent_button)
        self.moon_grid = QGridLayout()
        self.moon_grid.setSpacing(4)
        layout.addLayout(self.moon_grid)
        self.moon_buttons: dict[int, QPushButton] = {}
        self._target_id = None
        self._comet = None
        self._layout_key = None

    def _button(self):
        button = QPushButton(self)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setAutoDefault(False)
        return button

    def _toggle_disk(self, checked):
        self.disk.setVisible(checked)
        if checked:
            self.disk.refresh()
        self.geometryChanged.emit()

    def _navigation(self, body: Body):
        photo = flyby_photo(body.name)
        spec = photo or catalog().get(body.name)
        self.inspect_button.setVisible(not body.comet)
        labels = ("From site", "From Sun", "Est. mag") if body.comet else ("Distance", "Diameter", "Illuminated")
        for title, value, label in zip(self.metric_titles, (self.distance, self.diameter, self.illumination), labels):
            title.setText(label)
            value.setAccessibleName(label)
        self.inspect_button.setText("Flyby photo" if self.disk.photo_only else "Inspect disk")
        self.inspect_button.setToolTip("Show the fixed New Horizons photograph" if self.disk.photo_only
                                      else "Enlarge the disk at atlas time or view the archived map")
        self.inspect_button.setEnabled(bool(spec))
        self.disk.setVisible(bool(spec) and self.inspect_button.isChecked())
        if not self.disk.isHidden():
            self.disk.refresh()
        if body.comet:
            comet = body.comet
            self.map_credit.setText(
                f'<a style="color:#a8eff2" href="https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={comet.spkid}">'
                f'JPL orbit</a> · {escape(comet.solution)} · {escape(comet.fetched[:10])}'
            )
            self.map_credit.setToolTip("Orbit solution and UTC download date. Refresh in Search → Comets.")
        elif spec:
            source = spec["label"]
            kind = "Photo" if photo else "Map"
            if spec.get("partial") and "partial" not in source:
                source += " · partial"
            self.map_credit.setText(
                f'{kind} · <a style="color:#a8eff2" href="{spec["reference"]}">{source}</a>'
            )
            self.map_credit.setToolTip(spec["credit"])
        else:
            self.map_credit.setText("No surface map available")
            self.map_credit.setToolTip("")
        # Only rebuild on selection changes, preserving keyboard focus during playback.
        for button in self.moon_buttons.values():
            self.moon_grid.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.moon_buttons.clear()
        if body.parent_id:
            parent = BODIES[body.parent_id]
            self.parent_button.setText(f"← {parent.name}")
            self.parent_button.setAccessibleName(f"Go to {parent.name}")
        else:
            for moon in MOONS:
                if moon.parent_id == body.id:
                    button = self._button()
                    button.clicked.connect(lambda _checked=False, key=moon.id: self.bodyRequested.emit(key))
                    self.moon_grid.addWidget(button, *divmod(len(self.moon_buttons), 2))
                    self.moon_buttons[moon.id] = button
        self.parent_button.setVisible(body.parent_id is not None)
        self.heading.setVisible(bool(self.moon_buttons))
        self._target_id = body.id

    def _comet_details(self, state):
        def bearing(angle):
            return "—" if angle is None else f"{math.degrees(angle) % 360:.1f}°"

        self.diameter.setText(f"{state.heliocentric_au:.3f} AU")
        self.diameter.setToolTip("Distance from the Sun at emission")
        self.illumination.setText("—" if state.magnitude is None else f"{state.magnitude:.1f}")
        self.illumination.setToolTip("Modeled total magnitude before atmospheric extinction. "
                                     "Comet activity can change the observed brightness.")
        self.bearings.setText(
            f'<span style="color:#91caff">Gas {bearing(state.gas_pa)}</span> &nbsp;·&nbsp; '
            f'<span style="color:#f7d8a0">Dust {bearing(state.dust_pa)}</span><br>'
            'Estimated directions east of north. Tail lengths are illustrative.'
        )

    def set_target(self, body: Body | None, states: dict[int, BodyState], utc: datetime,
                   *, pending=False, failed=False):
        self.disk.set_target(body, states)
        if body is None:
            if not self.isHidden():
                self.hide()
                self.geometryChanged.emit()
            return
        if self._target_id != body.id or self._comet != body.comet:
            self._navigation(body)
            self._comet = body.comet
        state = states.get(body.id)
        covered = START <= utc.timestamp() < END
        messages = []
        self.metrics.setVisible(state is not None)
        self.bearings.setVisible(bool(state and body.comet))
        self.offset.setVisible(bool(body.parent_id and state))
        if state is None:
            if body.comet and not covered:
                messages.append(f"Comet positions cover {_COVERAGE} UTC.")
            elif body.parent_id and not covered:
                messages.append(f"Moon positions cover {_COVERAGE} UTC.")
            elif body.mpc_number and not covered:
                messages.append(f"Minor planet positions cover {_COVERAGE} UTC.")
            elif failed or (states and not pending):
                messages.append(f"Position unavailable for {body.name}.")
            else:
                messages.append("Calculating position…")
        else:
            self.distance.setText(f"{state.distance_km / AU_KM:.3f} AU")
            self.distance.setToolTip(f"{state.distance_km:,.0f} km from observer")
            if body.comet:
                self._comet_details(state)
                if state.magnitude is None:
                    messages.append("No JPL total brightness model")
            else:
                size = state.diameter_arcsec
                self.diameter.setText(f"{1000*size:.2f} mas" if size < .01 else f"{size:.2f}″")
                self.diameter.setToolTip("Estimated angular diameter in milliarcseconds" if size < .01
                                         else "Estimated angular diameter in arcseconds")
                self.illumination.setText(f"{state.illumination:.1%}")
                self.illumination.setToolTip(f"Phase angle {math.degrees(state.phase):.1f}°")
            if body.parent_id:
                self.offset.setText(f"{state.separation:.1f}″ from {BODIES[body.parent_id].name}  ·  "
                                    f"E {state.east_arcsec:+.1f}″  N {state.north_arcsec:+.1f}″")
            if state.status:
                messages.append(state.status)
            if not state.oriented and self.inspect_button.isEnabled() and not self.disk.photo_only:
                messages.append("Chaotic rotation · See Archive" if body.id == 607
                                else "Orientation unavailable")
            if state.approximate:
                messages.append("Approximate position")
            elif covered:
                ts = timescale()
                dates = ts.delta_t_table[0]
                if not dates[0] <= ts.from_datetime(utc).tt <= dates[-1]:
                    messages.append("Estimated Earth rotation")

        loading_system = pending and covered and bool(self.moon_buttons)
        self.frame_button.setEnabled(state is not None and not loading_system)
        frame_system = body.parent_id is not None or loading_system or any(key in states for key in self.moon_buttons)
        self.frame_button.setText("Frame comet" if body.comet else "Frame system" if frame_system else "Frame disk")
        if self.moon_buttons and not covered and not body.mpc_number:
            messages.append(f"Moon positions cover {_COVERAGE} UTC")
        for key, button in self.moon_buttons.items():
            moon = states.get(key)
            name = BODIES[key].name
            summary = _moon_summary(moon) if moon else "—"
            button.setText(f"{name}  {summary}")
            if moon:
                details = f"{name} · {moon.separation:.1f}″ from {body.name}"
                if moon.status:
                    details += " · " + moon.status
            else:
                unavailable = failed or not covered or (states and not pending)
                details = f"{name} · Position unavailable" if unavailable else f"Calculating {name}…"
            button.setToolTip(details)
            button.setAccessibleName(details)

        self.notice.setText(" · ".join(messages))
        self.notice.setVisible(bool(messages))
        layout_key = (body.id, bool(state), self.notice.text())
        if self.isHidden() or layout_key != self._layout_key:
            self._layout_key = layout_key
            self.show()
            self.updateGeometry()
            self.geometryChanged.emit()
