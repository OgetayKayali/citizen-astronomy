"""Explicit JPL downloads for the Atlas. Playback and normal search stay offline."""
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPushButton, QVBoxLayout,
)

from photometry_app.core import sky_atlas_comets as catalog


class CometDialog(QDialog):
    changed = Signal()

    def __init__(self, query="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sky Atlas · Comets")
        self.setObjectName("atlasComets")
        self.setMinimumWidth(min(510, self.screen().availableGeometry().width() - 24))
        self.setStyleSheet("""
            QDialog#atlasComets { background: #101925; }
            #atlasComets QLabel { color: #acbfd4; }
            #atlasComets QLabel#title { color: #f2f7fb; font-size: 19px; font-weight: 600; }
            #atlasComets QLineEdit, #atlasComets QListWidget {
                color: #ebf2fa; background: #0a1320; border: 1px solid #3e566d;
                border-radius: 5px; padding: 6px; }
            #atlasComets QListWidget::item { padding: 6px; }
            #atlasComets QListWidget::item:selected { background: #214959; color: white; }
            #atlasComets QPushButton { padding: 6px 10px; background: #203341;
                color: #dfedf8; border: 1px solid #455c6b; border-radius: 5px; }
            #atlasComets QPushButton:default { background: #175758; border-color: #63bcb1; }
            #atlasComets QPushButton:hover { border-color: #a3d6e7; }
            #atlasComets QPushButton:disabled { color: #7790a5; border-color: #2a3b4c; }
        """)
        self.chosen = None
        self._remote = None
        self._online = False
        self._saved = {c.spkid: c for c in catalog.installed_comets()}
        self._future = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-comets")
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._finish)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        title = QLabel("Comets")
        title.setObjectName("title")
        layout.addWidget(title)
        note = QLabel("Search the JPL catalog by name or designation. Added orbits work offline from 2020 through 2040.")
        note.setWordWrap(True)
        layout.addWidget(note)
        controls = QHBoxLayout()
        self.query = QLineEdit(query if query.casefold() not in ("comet", "comets") else "")
        self.query.setClearButtonEnabled(True)
        self.query.setPlaceholderText("Halley, 2P, C/2023 A3…")
        self.query.setAccessibleName("Comet name or designation")
        controls.addWidget(self.query, 1)
        self.lookup = QPushButton("Search JPL")
        self.lookup.clicked.connect(self._search_online)
        controls.addWidget(self.lookup)
        self.local = QPushButton("My comets")
        self.local.clicked.connect(self._show_saved)
        controls.addWidget(self.local)
        layout.addLayout(controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.results = QListWidget()
        self.results.setAccessibleName("Comet matches")
        self.results.setUniformItemSizes(True)
        self.results.setMinimumHeight(165)
        layout.addWidget(self.results, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(40)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.detail)
        actions = QHBoxLayout()
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(self._remove)
        self.refresh = QPushButton("Refresh orbit")
        self.refresh.clicked.connect(self._download)
        self.cancel = QPushButton("Close")
        self.cancel.clicked.connect(self.reject)
        self.choose = QPushButton("Track")
        self.choose.clicked.connect(self._choose)
        for button in (self.lookup, self.local, self.remove, self.refresh, self.cancel, self.choose):
            button.setAutoDefault(False)
        self.results.itemActivated.connect(self._choose)
        actions.addWidget(self.remove)
        actions.addWidget(self.refresh)
        actions.addStretch(1)
        actions.addWidget(self.cancel)
        actions.addWidget(self.choose)
        layout.addLayout(actions)
        self.results.currentItemChanged.connect(self._selection)
        self.query.textChanged.connect(self._populate)
        self.query.returnPressed.connect(self._search_online)
        self._populate()
        self.query.setFocus()
        self.query.selectAll()

    def _show_saved(self):
        self._online = False
        self.query.clear()
        self._populate()

    def _populate(self):
        if self._future:
            return
        source = self._remote if self._online else self._saved.values()
        entries = catalog.find_comets(source, self.query.text().strip())
        self.results.clear()
        for entry in entries[:150]:
            saved = self._saved.get(entry.spkid)
            label = entry.name
            if saved and self._online:
                label += "   ·   In Atlas"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, saved or entry)
            self.results.addItem(item)
        if entries:
            location = "JPL catalog" if self._online else "My comets"
            count = f"First 150 of {len(entries):,}" if len(entries) > 150 else str(len(entries))
            self.status.setText(f"{location}   ·   {count}")
            self.results.setCurrentRow(0)
        else:
            self.status.setText("No JPL matches. Try another designation." if self._online
                                else "No local match. Choose Search JPL to find more comets.")
        self._selection()

    def _selected(self):
        item = self.results.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _selection(self):
        entry = self._selected()
        saved = entry and entry.path
        self.choose.setEnabled(bool(entry))
        self.choose.setText("Track" if saved else "Add && track")
        self.refresh.setVisible(bool(saved))
        self.remove.setVisible(bool(saved and entry.path.parent == catalog.user_directory()))
        if saved:
            bundled = (catalog.DATA / entry.filename).exists()
            self.remove.setText("Use original" if bundled else "Remove")
            origin = "Included" if entry.path.parent == catalog.DATA else "Downloaded"
            self.detail.setText(f"{origin}   ·   {entry.solution}   ·   {entry.fetched[:10]} UTC\n"
                                "Refresh to retrieve the latest available orbit from JPL.")
        elif entry:
            self.detail.setText("Download this orbit to track the comet offline. "
                                "JPL receives the comet ID. Your observing site stays on this device.")
        else:
            self.detail.clear()

    def _search_online(self):
        if self._future:
            return
        if self._remote is None:
            self._start(catalog.query_catalog, "Contacting the JPL Small-Body Database…")
        else:
            self._online = True
            self._populate()

    def _choose(self):
        entry = self._selected()
        if not entry or self._future:
            return
        if entry.path:
            self.chosen = entry
            self.accept()
        else:
            self._download()

    def _download(self):
        entry = self._selected()
        if entry and not self._future:
            self._start(catalog.fetch_orbit, f"Downloading the orbit of {entry.name}…", entry)

    def _start(self, operation, text, *args):
        self.status.setText(text)
        for widget in (self.query, self.lookup, self.local, self.results, self.refresh, self.remove, self.choose):
            widget.setEnabled(False)
        self._requesting_catalog = operation is catalog.query_catalog
        self._future = self._pool.submit(operation, *args)
        self._timer.start()

    def _finish(self):
        if not self._future or not self._future.done():
            return
        self._timer.stop()
        future, self._future = self._future, None
        for widget in (self.query, self.lookup, self.local, self.results, self.refresh, self.remove, self.choose):
            widget.setEnabled(True)
        self._selection()
        try:
            result = future.result()
            if self._requesting_catalog:
                self._remote = result
                self._online = True
                self._populate()
                return
            entry, data = result
            added = entry.spkid not in self._saved
            saved = catalog.save_orbit(entry, data, catalog.user_directory())
        except Exception as exc:
            self.status.setText(f"Could not complete the JPL request. {str(exc)[:170]}")
            return
        self._saved[saved.spkid] = saved
        self.changed.emit()
        if added:
            self.chosen = saved
            self.accept()
        else:
            self._populate()
            self.status.setText(f"Updated {saved.name} from JPL Horizons.")

    def _remove(self):
        entry = self._selected()
        if entry and entry.path == catalog.user_directory() / entry.filename:
            try:
                entry.path.unlink(missing_ok=True)
            except OSError as exc:
                self.status.setText(f"Could not remove the local orbit. {exc}")
                return
            self._saved = {c.spkid: c for c in catalog.installed_comets()}
            self.changed.emit()
            self._populate()

    def done(self, result):
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().done(result)
