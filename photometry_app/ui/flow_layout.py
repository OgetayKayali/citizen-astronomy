from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QLayoutItem, QSizePolicy, QSpacerItem, QWidget


@dataclass
class _FlowEntry:
    item: QLayoutItem
    kind: str  # "widget" | "stretch" | "spacing"
    width: int = 0
    height: int = 0
    keep_with_next: bool = False


class WrappingToolbarLayout(QLayout):
    """Horizontal toolbar layout that wraps cleanly onto additional rows when narrow.

    Behaviour:
    - When all visible items fit on one row, expands any stretch spacers just like
      ``QHBoxLayout`` so trailing controls stay right-aligned.
    - When items wrap onto multiple rows, collapses stretch spacers and flows rows
      left-to-right with consistent spacing, vertically centering shorter controls
      within each row.
    - Supports nested height-for-width containers (for example wrapped card groups),
      clamping them to the available width so they reflow internally instead of
      crushing or overlapping children.
    - Supports ``setKeepWithNext(widget)`` so labels stay attached to their input.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        spacing: int = 6,
        vertical_spacing: int | None = None,
        expand_wrapped_rows: bool = False,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._keep_with_next_widgets: set[QWidget] = set()
        self._h_spacing = max(0, int(spacing))
        self._v_spacing = max(0, int(spacing if vertical_spacing is None else vertical_spacing))
        self._expand_wrapped_rows = bool(expand_wrapped_rows)
        self._last_layout_height = 0

    def addItem(self, item: QLayoutItem) -> None:  # type: ignore[override]
        self._items.append(item)
        self.invalidate()

    def addSpacing(self, size: int) -> None:
        self.addItem(
            QSpacerItem(
                max(0, int(size)),
                0,
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Minimum,
            )
        )

    def addStretch(self, stretch: int = 0) -> None:
        _ = stretch
        self.addItem(
            QSpacerItem(
                0,
                0,
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Minimum,
            )
        )

    def setKeepWithNext(self, widget: QWidget, keep: bool = True) -> None:
        if keep:
            self._keep_with_next_widgets.add(widget)
        else:
            self._keep_with_next_widgets.discard(widget)
        self.invalidate()

    def setSpacing(self, spacing: int) -> None:  # type: ignore[override]
        resolved = max(0, int(spacing))
        self._h_spacing = resolved
        self._v_spacing = resolved
        super().setSpacing(resolved)
        self.invalidate()

    def spacing(self) -> int:  # type: ignore[override]
        return self._h_spacing

    def setHorizontalSpacing(self, spacing: int) -> None:
        self._h_spacing = max(0, int(spacing))
        self.invalidate()

    def horizontalSpacing(self) -> int:
        return self._h_spacing

    def setVerticalSpacing(self, spacing: int) -> None:
        self._v_spacing = max(0, int(spacing))
        self.invalidate()

    def verticalSpacing(self) -> int:
        return self._v_spacing

    def count(self) -> int:  # type: ignore[override]
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # type: ignore[override]
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # type: ignore[override]
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            widget = item.widget()
            if widget is not None:
                self._keep_with_next_widgets.discard(widget)
            self.invalidate()
            return item
        return None

    def expandingDirections(self) -> Qt.Orientation:  # type: ignore[override]
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return True

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        return self._do_layout(QRect(0, 0, max(0, int(width)), 0), test_only=True)

    def minimumHeightForWidth(self, width: int) -> int:  # type: ignore[override]
        return self.heightForWidth(width)

    def setGeometry(self, rect: QRect) -> None:  # type: ignore[override]
        super().setGeometry(rect)
        needed_height = self._do_layout(rect, test_only=False)
        if rect.width() > 0 and needed_height != self._last_layout_height:
            self._last_layout_height = needed_height
            self.invalidate()
            parent = self.parentWidget()
            if parent is not None:
                parent.updateGeometry()

    def sizeHint(self) -> QSize:  # type: ignore[override]
        margins = self.contentsMargins()
        entries = self._collect_entries(available_width=0)
        total_w = 0
        max_h = 0
        has_widget = False
        pending_extra_spacing = 0
        for entry in entries:
            if entry.kind == "stretch":
                continue
            if entry.kind == "spacing":
                if has_widget:
                    pending_extra_spacing += entry.width
                continue
            if has_widget:
                total_w += self._h_spacing + pending_extra_spacing
                pending_extra_spacing = 0
            total_w += entry.width
            max_h = max(max_h, entry.height)
            has_widget = True
        return QSize(
            total_w + margins.left() + margins.right(),
            max_h + margins.top() + margins.bottom(),
        )

    def minimumSize(self) -> QSize:  # type: ignore[override]
        margins = self.contentsMargins()
        min_w = 0
        min_h = 0
        for item in self._items:
            if item.spacerItem() is not None:
                continue
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            if widget is None and item.isEmpty():
                continue
            item_min = item.minimumSize()
            item_hint = item.sizeHint()
            if item.hasHeightForWidth():
                candidate_w = item_min.width()
                candidate_h = item_min.height()
            else:
                candidate_w = max(item_min.width(), item_hint.width())
                candidate_h = max(item_min.height(), item_hint.height())
            min_w = max(min_w, candidate_w)
            min_h = max(min_h, candidate_h)
        return QSize(
            min_w + margins.left() + margins.right(),
            max(min_h + margins.top() + margins.bottom(), self._last_layout_height),
        )

    def _collect_entries(self, *, available_width: int) -> list[_FlowEntry]:
        entries: list[_FlowEntry] = []
        for item in self._items:
            spacer = item.spacerItem()
            if spacer is not None:
                if spacer.expandingDirections() & Qt.Orientation.Horizontal:
                    entries.append(_FlowEntry(item=item, kind="stretch"))
                else:
                    entries.append(
                        _FlowEntry(
                            item=item,
                            kind="spacing",
                            width=max(0, spacer.sizeHint().width()),
                        )
                    )
                continue
            widget = item.widget()
            if widget is not None:
                if widget.isHidden():
                    continue
                keep_next = widget in self._keep_with_next_widgets
            else:
                if item.isEmpty():
                    continue
                keep_next = False
            sh = item.sizeHint()
            ms = item.minimumSize()
            if item.hasHeightForWidth():
                pref_w = max(sh.width(), ms.width(), 0)
                if available_width > 0:
                    eff_w = max(ms.width(), min(pref_w, available_width))
                else:
                    eff_w = pref_w
                eff_h = max(ms.height(), item.heightForWidth(eff_w))
            else:
                eff_w = max(sh.width(), ms.width(), 0)
                eff_h = max(sh.height(), ms.height(), 0)
            entries.append(
                _FlowEntry(
                    item=item,
                    kind="widget",
                    width=eff_w,
                    height=eff_h,
                    keep_with_next=keep_next,
                )
            )
        return entries

    def _build_rows(self, entries: list[_FlowEntry], available_width: int) -> list[list[_FlowEntry]]:
        if not entries:
            return []

        # Group widget runs that must stay together on the same row.
        tokens: list[list[_FlowEntry]] = []
        i = 0
        n = len(entries)
        while i < n:
            entry = entries[i]
            if entry.kind != "widget":
                tokens.append([entry])
                i += 1
                continue
            run = [entry]
            while run[-1].keep_with_next and (i + 1) < n and entries[i + 1].kind == "widget":
                i += 1
                run.append(entries[i])
            tokens.append(run)
            i += 1

        rows: list[list[_FlowEntry]] = []
        current_row: list[_FlowEntry] = []
        current_w = 0
        has_widget_in_row = False
        pending_spacers: list[_FlowEntry] = []

        def run_width(run: list[_FlowEntry]) -> int:
            if not run:
                return 0
            return sum(e.width for e in run) + self._h_spacing * max(0, len(run) - 1)

        def pending_extra_width() -> int:
            return sum(e.width for e in pending_spacers if e.kind == "spacing")

        resolved_tokens: list[list[_FlowEntry]] = []
        for token in tokens:
            if len(token) > 1 and available_width > 0 and run_width(token) > available_width:
                resolved_tokens.extend([entry] for entry in token)
            else:
                resolved_tokens.append(token)

        for token in resolved_tokens:
            if len(token) == 1 and token[0].kind != "widget":
                if has_widget_in_row:
                    pending_spacers.append(token[0])
                continue

            rw = run_width(token)
            if has_widget_in_row:
                gap = self._h_spacing + pending_extra_width()
                projected = current_w + gap + rw
            else:
                gap = 0
                projected = rw

            if has_widget_in_row and available_width > 0 and projected > available_width:
                rows.append(current_row)
                current_row = list(token)
                current_w = rw
                has_widget_in_row = True
                pending_spacers = []
            else:
                if has_widget_in_row and pending_spacers:
                    current_row.extend(pending_spacers)
                current_row.extend(token)
                current_w = projected
                has_widget_in_row = True
                pending_spacers = []

        if current_row:
            rows.append(current_row)

        return rows

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        available_width = max(0, effective.width())

        entries = self._collect_entries(available_width=available_width)
        rows = self._build_rows(entries, available_width=available_width)

        y = effective.y()
        single_row = len(rows) == 1

        for row_index, row in enumerate(rows):
            if row_index > 0:
                y += self._v_spacing

            widget_entries = [e for e in row if e.kind == "widget"]
            stretch_entries = [e for e in row if e.kind == "stretch"] if single_row else []

            # Optionally expand wrapped single-container rows to full available width.
            if (
                not single_row
                and self._expand_wrapped_rows
                and available_width > 0
                and len(widget_entries) == 1
                and widget_entries[0].item.hasHeightForWidth()
            ):
                only_entry = widget_entries[0]
                only_entry.width = max(only_entry.item.minimumSize().width(), available_width)
                only_entry.height = max(
                    only_entry.item.minimumSize().height(),
                    only_entry.item.heightForWidth(only_entry.width),
                )

            # Calculate base row width without stretches.
            base_w = 0
            seen_widget = False
            pending_extra = 0
            for e in row:
                if e.kind == "stretch":
                    continue
                if e.kind == "spacing":
                    if seen_widget:
                        pending_extra += e.width
                    continue
                if seen_widget:
                    base_w += self._h_spacing + pending_extra
                    pending_extra = 0
                base_w += e.width
                seen_widget = True

            extra_space = max(0, available_width - base_w) if (single_row and stretch_entries and available_width > 0) else 0
            per_stretch = extra_space // len(stretch_entries) if stretch_entries else 0
            stretch_rem = extra_space % len(stretch_entries) if stretch_entries else 0

            row_height = max((e.height for e in widget_entries), default=0)

            if not test_only:
                x = effective.x()
                seen_widget = False
                pending_extra = 0
                stretch_idx = 0
                for e in row:
                    if e.kind == "stretch":
                        if single_row and stretch_entries:
                            add_px = per_stretch + (1 if stretch_idx < stretch_rem else 0)
                            stretch_idx += 1
                            x += add_px
                        continue
                    if e.kind == "spacing":
                        if seen_widget:
                            pending_extra += e.width
                        continue
                    if seen_widget:
                        x += self._h_spacing + pending_extra
                        pending_extra = 0
                    item_y = y + (row_height - e.height) // 2
                    e.item.setGeometry(QRect(QPoint(x, item_y), QSize(e.width, e.height)))
                    x += e.width
                    seen_widget = True

            y += row_height

        return (y - effective.y()) + margins.top() + margins.bottom()
