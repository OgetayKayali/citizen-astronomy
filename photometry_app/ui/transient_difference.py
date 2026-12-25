"""Review a science image, its matched reference or host model, and their residual."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from photometry_app.core.transient import TransientCandidate


def _display_stamps(stamps: np.ndarray) -> list[QImage]:
    # Science and reference share a single stretch. The signed difference
    # uses a linear, symmetric stretch with zero at middle gray.
    images = []
    lo, hi = np.nanpercentile(stamps[:2], [5, 99.8])
    span = max(float(hi-lo), 1e-12)
    residual_limit = max(float(np.nanmax(abs(stamps[2]))), 1e-12)
    for i, stamp in enumerate(stamps):
        if i < 2:
            value = np.arcsinh(8*(stamp-lo)/span) / np.arcsinh(8)
        else:
            value = .5 + .5*stamp/residual_limit
        gray = np.nan_to_num(np.clip(value*255, 0, 255)).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        rgb[~np.isfinite(stamp)] = (44, 57, 72)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
        images.append(image.copy())
    return images


class _StampStrip(QWidget):
    def __init__(self):
        super().__init__()
        self.images = []
        self.setMinimumHeight(75)

    def show_stamps(self, peak):
        self.images = _display_stamps(peak.stamps) if peak else []
        self.comparison_title = "Host model" if peak and peak.joint_fit else "Reference"
        comparison = self.comparison_title.lower()
        self.setAccessibleName(f"Science image, {comparison} and signed difference")
        self.setToolTip(f"Science and {comparison} share a stretch. In the difference, white is brighter, "
                        "black is fainter and gray is unchanged. Blue-gray pixels have no valid comparison.")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        if not self.images:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       "Select a candidate with a PSF difference to compare the matched images.")
            return
        column = self.width() // 3
        text_height = p.fontMetrics().height() + 6
        size = max(1, min(column-6, self.height()-text_height))
        for i, title in enumerate(("Science", self.comparison_title, "Difference")):
            x = column*i + (column-size)//2
            y = (self.height()-text_height-size)//2
            p.setPen(self.palette().text().color())
            p.drawText(QRect(column*i, y, column, text_height), Qt.AlignmentFlag.AlignCenter, title)
            y += text_height
            p.drawImage(QRect(x, y, size, size), self.images[i])
            p.setPen(QPen(QColor("#ffbc4b"), 1.5))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cx, cy = x+size//2, y+size//2
                p.drawLine(cx+dx*(size//2-1), cy+dy*(size//2-1),
                           cx+dx*int(.37*size), cy+dy*int(.37*size))


class TransientDifferencePanel(QWidget):
    frame_selected = Signal(object)

    def __init__(self):
        super().__init__()
        self.peak = None
        self.strip = _StampStrip()
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setMinimumWidth(0)
        self.readout.setWordWrap(True)
        self.jump = QPushButton("Show frame")
        self.jump.clicked.connect(self._jump)
        controls = QHBoxLayout()
        controls.addWidget(self.readout, 1)
        controls.addWidget(self.jump)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 6)
        layout.addWidget(self.strip, 1)
        layout.addLayout(controls)
        self.show_candidate(None)

    def _jump(self):
        if self.peak is not None:
            self.frame_selected.emit(self.peak.source_path)

    def show_candidate(self, candidate: TransientCandidate | None):
        self.peak = peak = candidate.difference if candidate else None
        self.strip.show_stamps(peak)
        self.jump.setEnabled(peak is not None)
        if peak is None:
            self.readout.clear()
            self.readout.setToolTip("")
            return
        n = len(peak.references)
        epoch = next((i for i, m in enumerate(candidate.measurements, 1) if m.source_path == peak.source_path), None)
        science = f"Frame {epoch}" if epoch is not None else "Science"
        pooled = ""
        calibration = ""
        if peak.joint_fit:
            profile = "Joint fit with covariance" if peak.covariance_fit else "Joint fit"
            if peak.field_calibration:
                profile += "   ·   Field stars"
                calibration = ("Field stars constrain the host fit. See Inspector for star counts, "
                               "PSF and relative scale by exposure.\n\n")
            reference = "Host model"
            detail = reference
            if peak.joint_snr > 0:
                label = "Combined score" if peak.covariance_fit else "Combined S/N"
                detail = f"{label} {peak.joint_snr:.1f}"
                pooled = f"{label} uses multiple science visits. The signed S/N belongs to this frame.\n\n"
                if peak.joint_science:
                    pooled += "Contributing science images\n" + "\n".join(p.name for p in peak.joint_science) + "\n\n"
        else:
            profile = "Spatial PSF" if peak.spatial_psf else "Global PSF"
            reference = "Pre-event stack" if peak.pre_event else "Leave one out"
            detail = reference
        self.readout.setText(
            f"{science}   ·   S/N {peak.snr:+.1f}   ·   {profile}\n"
            f"{detail}   ·   {n} reference image{'s' if n != 1 else ''}"
        )
        self.readout.setToolTip(
            f"Displayed science image\n{peak.source_path.name}\n\n{calibration}{pooled}{reference} at this position\n"
            + "\n".join(path.name for path in peak.references)
        )
