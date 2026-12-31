"""Local load preferences and the compact CAst worker controller."""
import os
from uuid import uuid4

from PySide6.QtCore import QDir, Qt, QSettings, QThreadPool, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout,
    QFileDialog, QLineEdit, QMenu, QSizePolicy, QSpinBox, QSystemTrayIcon, QVBoxLayout, QWidget,
)

from photometry_app.core.research_cpu import available_cpus, preset_limits
from photometry_app.core.research_storage import RESULTS, StorageLimits
from photometry_app.ui.research_community import _button, _label
from photometry_app.ui.research_job import download_folder_error
from photometry_app.ui.research_storage import StorageScan


def idle_seconds():
    """Read only elapsed session inactivity. Never record individual inputs."""
    if os.name != "nt":
        return 0
    import ctypes as ct

    class LastInput(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("tick", ct.c_uint32)]

    info = LastInput(ct.sizeof(LastInput), 0)
    if not ct.windll.user32.GetLastInputInfo(ct.byref(info)):
        return 0
    delta = (ct.windll.kernel32.GetTickCount() - info.tick) & 0xffffffff
    return delta // 1000 if delta < 0x80000000 else 0


def number(name, minimum, maximum, value, suffix=""):
    spin = QSpinBox()
    spin.setAccessibleName(name)
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setSuffix(suffix)
    if minimum == 0:
        spin.setSpecialValueText("Unlimited")
    return spin


class LoadControls(QWidget):
    changed = Signal()
    names = ("Light", "Medium", "Heavy")

    def __init__(self, run, persist, *, gpu_summary=""):
        super().__init__()
        self.run = run
        self._gpu_summary = gpu_summary
        self.store = QSettings("Citizen Astronomy", "ResearchWorker") if persist else None
        self.max_cpu = available_cpus()
        self.cap = preset_limits(self.max_cpu)
        self._last = None
        self._editing = True
        self.device_label = self.read("pc", "") or "CAst PC " + uuid4().hex[:8].upper()
        self.save("pc", self.device_label)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_label("Computer load", "campaignTitle"), 1)
        self.advanced = _button("Advanced", None, "segment")
        self.advanced.setCheckable(True)
        head.addWidget(self.advanced)
        box.addLayout(head)
        bar = QFrame()
        bar.setObjectName("switch")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.group = QButtonGroup(self)
        for i, name in enumerate(self.names):
            button = _button(name, None, "segment")
            button.setCheckable(True)
            button.setToolTip(f"Up to {self.cap[i]} of {self.max_cpu} logical CPUs · "
                              f"{('Low','Below normal','Normal')[i]} priority")
            layout.addWidget(button, 1)
            self.group.addButton(button, i)
        self.group.idClicked.connect(self.preset)
        box.addWidget(bar)
        self.summary = _label("")
        box.addWidget(self.summary)
        self.boost = QCheckBox("Use Heavy when this PC is idle")
        self.boost.setToolTip("Return to the selected load when you use this PC again.")
        self.boost.setChecked(self.read("boost", "0") == "1" and os.name == "nt")
        self.boost.setVisible(os.name == "nt")
        box.addWidget(self.boost)
        box.addWidget(_label("Download folder", "campaignTitle"))
        location = QHBoxLayout()
        location.setSpacing(6)
        self.folder_path = QLineEdit()
        self.folder_path.setReadOnly(True)
        self.folder_path.setAccessibleName("Download folder")
        self.browse_folder = _button("Browse…", self._browse_folder)
        self.browse_folder.setAccessibleName("Browse for a download folder")
        self.default_folder = _button("Use default", lambda: self._choose_folder(""), "segment")
        location.addWidget(self.folder_path, 1)
        location.addWidget(self.browse_folder)
        location.addWidget(self.default_folder)
        box.addLayout(location)
        self.folder_warning = _label("", "negative")
        self.folder_warning.hide()
        box.addWidget(self.folder_warning)
        self.storage_summary = _label("")
        box.addWidget(self.storage_summary)
        self.options = QFrame()
        self.options.setObjectName("campaign")
        # Measure wrapped help at the actual sidebar width, even below the grid's size hint.
        self.options.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.options.hide()
        self.advanced.toggled.connect(self.options.setVisible)
        grid = QGridLayout(self.options)
        grid.setContentsMargins(12, 10, 12, 12)
        grid.setHorizontalSpacing(12)
        self.cores = number("Logical CPUs", 1, self.max_cpu, self.integer("cores", 1))
        self.cpu = QComboBox()
        self.gpu = QComboBox()
        for key, combo in (("cpu", self.cpu), ("gpu", self.gpu)):
            combo.addItems(["Low", "Below normal", "Normal"])
            combo.setCurrentIndex(max(0, min(2, self.integer(key, 0))))
            combo.setEnabled(os.name == "nt")
            combo.currentIndexChanged.connect(self.update_load)
        self.idle = number("Idle after", 1, 120, self.integer("idle", 5), " min")
        self.idle.setEnabled(os.name == "nt")
        self.batches = number("Max batches", 0, 20, 0)
        self.minutes = number("Max minutes", 0, 240, 0)
        compute = QGridLayout()
        compute.setHorizontalSpacing(12)
        compute.setVerticalSpacing(6)
        grid.addLayout(compute, 0, 0, 1, 3)
        for i, (name, edit) in enumerate((
                ("Logical CPUs", self.cores), ("Idle after", self.idle),
                ("CPU priority", self.cpu), ("GPU priority", self.gpu))):
            edit.setAccessibleName(name)
            row, col = divmod(i, 2)
            compute.addWidget(_label(name), row * 2, col)
            compute.addWidget(edit, row * 2 + 1, col)
            compute.setColumnStretch(col, 1)
        grid.addWidget(_label("Windows priorities apply to the worker while you use this PC. "
                              "GPU priority applies only to GPU work. Idle boost uses normal priority."), 1, 0, 1, 3)
        grid.addWidget(_label("Storage limits", "campaignTitle"), 2, 0, 1, 3)
        defaults = StorageLimits()
        self.space_limits = {}
        for col, (key, title) in enumerate((("temporary", "Temporary space per batch"),
                                            ("reserve", "Keep free on each drive"),
                                            ("results", "Saved results limit"))):
            spin = number(title, 1, 1000, self.integer(key + "_gb", getattr(defaults, key)), " GB")
            self.space_limits[key] = spin
            grid.setColumnStretch(col, 1)
            grid.addWidget(_label(title), 3, col)
            grid.addWidget(spin, 4, col)
            spin.valueChanged.connect(self._save_storage)
        cache = number("Download cache", 0, 1000, self.integer("cache_gb", defaults.cache), " GB")
        cache.setSpecialValueText("Off")
        self.space_limits["cache"] = cache
        cache.valueChanged.connect(self._save_storage)
        self._save_storage()
        grid.addWidget(cache, 5, 0)
        grid.addWidget(_label("Download cache on the results drive. Reuse verified public data for up to "
                              "24 hours. Set to Off to disable reuse."), 5, 1, 1, 2)
        grid.addWidget(_label("Disk usage on this PC", "campaignTitle"), 6, 0, 1, 3)
        self._scan = None
        self.disk_usage = _label("Checking disk usage…")
        self.disk_usage.setToolTip(f"Saved results are in {RESULTS}")
        self.space_limits["results"].setToolTip(
            "After the server confirms receipt, CAst removes reproducible results across all four campaigns. "
            "This limit applies to results still on this PC.")
        grid.addWidget(self.disk_usage, 7, 0, 1, 3)
        actions = QHBoxLayout()
        self.refresh_disk = _button("Refresh usage", self._scan_storage, "segment")
        self.clear_temp = _button("Clear temporary files", lambda: self._scan_storage(True))
        actions.addWidget(self.refresh_disk)
        actions.addWidget(self.clear_temp)
        actions.addStretch()
        grid.addLayout(actions, 8, 0, 1, 3)
        grid.addWidget(_label("Clears cached data, interrupted downloads and unfinished analysis files. Active and paused "
                              "batches, saved results and other files are kept."), 9, 0, 1, 3)
        self.cleanup_status = _label("")
        self.cleanup_status.hide()
        grid.addWidget(self.cleanup_status, 10, 0, 1, 3)
        self.advanced.toggled.connect(lambda opened: opened and self._scan_storage())
        self.run.download_folder = self.read("download_folder", "")
        self._show_folder()
        box.addWidget(self.options)
        for spin in (self.cores, self.idle):
            spin.valueChanged.connect(self.update_load)
        self.boost.toggled.connect(self.update_load)
        # Earlier versions saved only the resolved settings. Recognize those
        # presets once, then remember the choice independently of CPU count.
        saved = self.read("load_mode", "")
        if not saved:
            old = min(8, self.max_cpu)
            for i, n in enumerate((1, min(3, max(1, old // 2)), old)):
                if (self.cores.value(), self.cpu.currentIndex(), self.gpu.currentIndex()) == (n, i, i):
                    saved = self.names[i]
        if saved in self.names:
            self.preset(self.names.index(saved))
        else:
            self._editing = False
            self.update_load()
        run.changed.connect(self.update_load)

    def read(self, key, fallback):
        return self.store.value(key, fallback) if self.store is not None else fallback

    def integer(self, key, fallback):
        try:
            return int(self.read(key, fallback))
        except (ValueError, TypeError):
            return fallback

    def save(self, key, value):
        if self.store is not None:
            self.store.setValue(key, str(value))

    def _show_folder(self):
        path = QDir.toNativeSeparators(self.run.download_folder or QDir.tempPath())
        self.folder_path.setText(path)
        self.folder_path.setToolTip(path)
        self.default_folder.setEnabled(bool(self.run.download_folder))
        if self.advanced.isChecked():
            self._scan_storage()

    def _save_storage(self):
        values = {key: spin.value() for key, spin in self.space_limits.items()}
        self.run.storage = StorageLimits(**values)
        limits = self.run.storage
        self.storage_summary.setText(
            f"Allow {limits.temporary + limits.reserve} GB free for {limits.temporary} GB of temporary "
            f"images and a {limits.reserve} GB reserve. Changes apply to the next batch. Compatible servers "
            "use rounded memory, GPU memory and temporary space estimates to match work to this PC."
        )
        for key, value in values.items():
            self.save(key + "_gb", value)

    def _scan_storage(self, clear=False):
        if self._scan is not None:
            return
        self.refresh_disk.setEnabled(False)
        self.clear_temp.setEnabled(False)
        self.cleanup_status.hide()
        self.disk_usage.setText("Clearing temporary files…" if clear else "Checking disk usage…")
        self._scan = StorageScan(self.run.download_folder or QDir.tempPath(), clear, self.run.storage)
        self._scan.finished.connect(self._storage_scanned)
        QThreadPool.globalInstance().start(self._scan.run)

    @Slot(str, str, str)
    def _storage_scanned(self, folder, details, notes):
        self._scan = None
        if folder != (self.run.download_folder or QDir.tempPath()):
            self._scan_storage()
            return
        self.disk_usage.setText(details)
        self.cleanup_status.setText(notes)
        self.cleanup_status.setVisible(bool(notes))
        self.refresh_disk.setEnabled(True)
        self.clear_temp.setEnabled(True)

    def _browse_folder(self):
        # A nonblocking picker lets an active worker continue while the user browses.
        picker = QFileDialog(self, "Choose a Research Network download folder",
                             self.run.download_folder or QDir.tempPath())
        picker.setFileMode(QFileDialog.FileMode.Directory)
        picker.setOption(QFileDialog.Option.ShowDirsOnly)
        picker.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        picker.fileSelected.connect(self._choose_folder)
        picker.open()

    def _choose_folder(self, folder):
        folder = QDir.fromNativeSeparators(folder)
        error = download_folder_error(folder, self.run.storage.reserve) if folder else ""
        self.folder_warning.setText(error)
        self.folder_warning.setVisible(bool(error))
        if error:
            return
        self.run.download_folder = folder
        self.save("download_folder", folder)
        self._show_folder()

    def preset(self, i):
        self._editing = True
        self.cores.setValue(self.cap[i])
        self.cpu.setCurrentIndex(i)
        self.gpu.setCurrentIndex(i)
        self._editing = False
        self.update_load()

    def update_load(self):
        if self._editing:
            return
        self.batches.setEnabled(not self.run.active)
        self.minutes.setEnabled(not self.run.active)
        values = (self.cores.value(), self.cpu.currentIndex(), self.gpu.currentIndex())
        boost = self.boost.isChecked()
        idle = self.idle.value()
        boosted = self.run.active and boost and idle_seconds() >= idle * 60
        key = (values, boost, idle, boosted)
        if key == self._last:
            return
        self._last = key
        for name, value in zip(("cores", "cpu", "gpu", "boost", "idle"), (*values, int(boost), idle)):
            self.save(name, value)
        self.group.setExclusive(False)
        mode = "Custom"
        for i, cap in enumerate(self.cap):
            match = values == (cap, i, i)
            self.group.button(i).setChecked(match)
            if match:
                mode = self.names[i]
        self.group.setExclusive(True)
        self.save("load_mode", mode)
        policy = (self.max_cpu, 2, 2) if boosted else values
        self.mode = "Idle boost" if boosted else mode
        n = policy[0]
        gpu_suffix = f"   ·   GPU: {self._gpu_summary}" if self._gpu_summary else ""
        self.summary.setText(f"{self.mode}   ·   Up to {n} of {self.max_cpu} logical CPU{'s' if self.max_cpu != 1 else ''}   ·   "
                             + (self.cpu.itemText(policy[1]) + " priority" if os.name == "nt" else "CPU worker")
                             + gpu_suffix)
        self.boost.setText(f"Use Heavy after {idle} min of inactivity")
        self.run.set_policy(policy)
        self.changed.emit()


class WorkerTray(QSystemTrayIcon):
    """A tray entry only while the signed-in panel is minimized."""

    def __init__(self, panel):
        super().__init__(panel)
        self.owner = panel
        self.worker = panel.worker
        self.menu = QMenu(panel)
        self.menu.setTitle("CAst Research Network")
        self.title = self.menu.addAction("CAst Research Network")
        self.stage = self.menu.addAction("")
        self.note = self.menu.addAction("")
        for action in (self.title, self.stage, self.note):
            action.setEnabled(False)
        self.menu.addSeparator()
        self.open_panel = self.menu.addAction("Open Research Network", panel.restore_panel)
        self.menu.setDefaultAction(self.open_panel)
        self.menu.addSeparator()
        self.start = self.menu.addAction("Start", self.worker.start.click)
        self.pause = self.menu.addAction("Pause", self.worker.pause.click)
        self.finish = self.menu.addAction("Finish after this batch", self.worker.finish.click)
        self.stop = self.menu.addAction("Stop", self.worker.stop.click)
        self.setContextMenu(self.menu)
        self.menu.aboutToShow.connect(self.sync)
        self.activated.connect(self._activated)
        self._state = None

    def _activated(self, reason):
        if reason in (self.ActivationReason.Trigger, self.ActivationReason.DoubleClick):
            self.owner.restore_panel()

    def _icon(self, state):
        if self._state == state:
            return
        self._state = state
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        app_icon = self.owner.windowIcon()
        if app_icon.isNull():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#80ded8"))
            painter.drawEllipse(6, 6, 49, 49)
            painter.setPen(QColor("#101b2a"))
            font = painter.font()
            font.setBold(True)
            font.setPixelSize(38)
            painter.setFont(font)
            painter.drawText(6, 6, 49, 49, Qt.AlignmentFlag.AlignCenter, "C")
        else:
            app_icon.paint(painter, 0, 0, 59, 59)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#101b2a"))
        painter.drawEllipse(36, 36, 28, 28)
        painter.setBrush(QColor({"working":"#65ecc0", "paused":"#ffce71",
                                 "waiting":"#81bdff", "ready":"#c0c7d1"}[state]))
        painter.drawEllipse(40, 40, 20, 20)
        painter.end()
        self.setIcon(QIcon(pixmap))

    def sync(self):
        worker = self.worker
        run = worker.run
        state = ("ready" if not run.active else "paused" if run.pausing else
                 "waiting" if run.waiting else "working")
        self._icon(state)
        title = worker.campaign.currentText() or "CAst Research Network"
        stage = worker.status.text()
        if run.active and run.job:
            stage = f"{stage} · {run.percent}%"
        note = worker.check_summary() if run.checking_for_work else f"{worker.load.mode} · {run.completed} submitted"
        if run.last_batch:
            note += f" · Last batch {run.last_batch}"
        for action, text in ((self.title, title), (self.stage, stage), (self.note, note)):
            action.setText(text.replace("&", "&&"))
        self.setToolTip(f"CAst · {title[:42]}\n{stage[:46]}\n{note}"[:126])
        self.pause.setText(worker.pause.text())
        self.stop.setText(worker.stop.text())
        self.finish.setVisible(not worker.finish.isHidden())
        self.finish.setEnabled(worker.finish.isEnabled())
        self.finish.setText(worker.finish.text())
        for source, target in ((worker.start, self.start), (worker.pause, self.pause), (worker.stop, self.stop)):
            target.setEnabled(source.isEnabled())

    def present(self):
        if not self.isSystemTrayAvailable():
            return False
        self.sync()
        self.show()
        return self.isVisible()

    def hide(self):
        self.menu.close()
        super().hide()
