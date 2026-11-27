"""Side panel: clip list, clip properties and the keyframe (view transition) table."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..project import EASINGS, PROJECTIONS, Clip
from .timeline import fmt_time

EASE_LABELS = {"smooth": "Smooth", "linear": "Linear", "ease-in": "Ease in", "ease-out": "Ease out", "hold": "Cut (hold)"}


class ClipPanel(QWidget):
    clipSelected = Signal(object)  # clip id or None
    clipChanged = Signal(str)  # something about the clip changed (times, name, projection, keyframes)
    keyframeActivated = Signal(int)  # jump to keyframe index of the current clip
    requestAddClip = Signal()
    requestDeleteClip = Signal()
    requestKeyframe = Signal()
    requestDeleteKeyframe = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.clips: list[Clip] = []
        self.clip: Clip | None = None
        self.fps = 30.0
        self._updating = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        box = QGroupBox("Clips")
        bl = QVBoxLayout(box)
        self.list = QListWidget()
        self.list.setMinimumHeight(110)
        self.list.currentRowChanged.connect(self._on_row)
        bl.addWidget(self.list)
        row = QHBoxLayout()
        self.btn_add = QPushButton("Add clip (C)")
        self.btn_add.setToolTip("Create a clip from the In/Out marks (I / O), or 10 s from the playhead")
        self.btn_add.clicked.connect(self.requestAddClip)
        self.btn_del = QPushButton("Delete")
        self.btn_del.clicked.connect(self.requestDeleteClip)
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_del)
        bl.addLayout(row)
        lay.addWidget(box)

        self.props = QGroupBox("Clip")
        form = QFormLayout(self.props)
        self.ed_name = QLineEdit()
        self.ed_name.editingFinished.connect(self._on_name)
        self.sp_start = self._time_spin()
        self.sp_end = self._time_spin()
        self.sp_start.valueChanged.connect(self._on_times)
        self.sp_end.valueChanged.connect(self._on_times)
        self.lbl_dur = QLabel("")
        self.cb_proj = QComboBox()
        for k, v in PROJECTIONS.items():
            self.cb_proj.addItem(v, k)
        self.cb_proj.currentIndexChanged.connect(self._on_proj)
        form.addRow("Name", self.ed_name)
        form.addRow("Start (s)", self.sp_start)
        form.addRow("End (s)", self.sp_end)
        form.addRow("Length", self.lbl_dur)
        form.addRow("Output", self.cb_proj)
        lay.addWidget(self.props)

        kbox = QGroupBox("View keyframes")
        kl = QVBoxLayout(kbox)
        hint = QLabel("Set the view in the viewer, then add a keyframe. The view moves between "
                      "keyframes using each keyframe's transition.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(placeholder-text);")
        kl.addWidget(hint)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Time", "Yaw", "Pitch", "Roll", "FOV", "Transition →"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hh = self.table.horizontalHeader()
        for i in range(5):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item)
        self.table.cellDoubleClicked.connect(lambda r, c: self.keyframeActivated.emit(r) if c == 0 else None)
        self.table.currentCellChanged.connect(lambda r, *_: self.keyframeActivated.emit(r) if r >= 0 and not self._updating else None)
        kl.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.btn_key = QPushButton("Set keyframe (K)")
        self.btn_key.setToolTip("Store the current view at the playhead (updates an existing keyframe there)")
        self.btn_key.clicked.connect(self.requestKeyframe)
        self.btn_kdel = QPushButton("Delete keyframe")
        self.btn_kdel.clicked.connect(self.requestDeleteKeyframe)
        row.addWidget(self.btn_key)
        row.addWidget(self.btn_kdel)
        kl.addLayout(row)
        lay.addWidget(kbox, 1)
        self._sync_enabled()

    def _time_spin(self) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setDecimals(3)
        sp.setSingleStep(0.1)
        sp.setRange(0, 1e7)
        sp.setKeyboardTracking(False)
        return sp

    # ------------------------------------------------------------------ public
    def set_fps(self, fps: float) -> None:
        self.fps = fps

    def set_clips(self, clips: list[Clip], selected: Clip | None) -> None:
        self._updating = True
        self.clips = clips
        self.list.clear()
        for c in clips:
            it = QListWidgetItem(self._clip_label(c))
            it.setData(Qt.ItemDataRole.UserRole, c.id)
            self.list.addItem(it)
        self.list.setCurrentRow(clips.index(selected) if selected in clips else -1)
        self._updating = False
        self.show_clip(selected)

    def show_clip(self, clip: Clip | None, selected_key: int | None = None) -> None:
        self._updating = True
        self.clip = clip
        if clip:
            if self.ed_name.text() != clip.name:
                self.ed_name.setText(clip.name)
            self.sp_start.setValue(clip.start)
            self.sp_end.setValue(clip.end)
            self.lbl_dur.setText(fmt_time(clip.duration))
            self.cb_proj.setCurrentIndex(list(PROJECTIONS).index(clip.projection))
            row = self.list.currentRow()
            if 0 <= row < self.list.count():
                self.list.item(row).setText(self._clip_label(clip))
        self._fill_table(selected_key)
        self._updating = False
        self._sync_enabled()

    def select_key_row(self, row: int | None) -> None:
        self._updating = True
        if row is None or row < 0:
            self.table.clearSelection()
        else:
            self.table.selectRow(row)
        self._updating = False

    def current_key_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    # ------------------------------------------------------------------ internals
    def _clip_label(self, c: Clip) -> str:
        tag = " · 360°" if c.projection == "equirect" else ""
        return f"{c.name}   {fmt_time(c.start)} – {fmt_time(c.end)}{tag}"

    def _sync_enabled(self) -> None:
        has = self.clip is not None
        self.props.setEnabled(has)
        self.table.setEnabled(has)
        self.btn_del.setEnabled(has)
        self.btn_key.setEnabled(has)
        self.btn_kdel.setEnabled(has and bool(self.clip.keyframes))

    def _fill_table(self, selected_key=None) -> None:
        self.table.blockSignals(True)
        keys = self.clip.keyframes if self.clip else []
        self.table.setRowCount(len(keys))
        for r, k in enumerate(keys):
            vals = [fmt_time(k.t - self.clip.start), f"{k.view.yaw:.1f}", f"{k.view.pitch:.1f}",
                    f"{k.view.roll:.1f}", f"{k.view.fov:.1f}"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 0:
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    it.setToolTip("Time from clip start. Drag the diamond on the timeline to move it.")
                self.table.setItem(r, c, it)
            cb = QComboBox()
            for e in EASINGS:
                cb.addItem(EASE_LABELS[e], e)
            cb.setCurrentIndex(EASINGS.index(k.ease))
            cb.setEnabled(r < len(keys) - 1)
            cb.currentIndexChanged.connect(lambda i, kk=k, cbb=cb: self._on_ease(kk, cbb.itemData(i)))
            self.table.setCellWidget(r, 5, cb)
        if selected_key is not None and 0 <= selected_key < len(keys):
            self.table.selectRow(selected_key)
        self.table.blockSignals(False)

    def _on_row(self, row: int) -> None:
        if self._updating:
            return
        cid = self.list.item(row).data(Qt.ItemDataRole.UserRole) if 0 <= row < self.list.count() else None
        self.clipSelected.emit(cid)

    def _on_name(self) -> None:
        if self.clip and not self._updating and self.ed_name.text().strip():
            self.clip.name = self.ed_name.text().strip()
            self.clipChanged.emit(self.clip.id)

    def _on_times(self) -> None:
        if not self.clip or self._updating:
            return
        s, e = self.sp_start.value(), self.sp_end.value()
        if e <= s:
            e = s + 1 / self.fps
        self.clip.start, self.clip.end = round(s * self.fps) / self.fps, round(e * self.fps) / self.fps
        self.clip.clamp_keyframes()
        self.clipChanged.emit(self.clip.id)

    def _on_proj(self, idx: int) -> None:
        if not self.clip or self._updating:
            return
        self.clip.projection = self.cb_proj.itemData(idx)
        self.clipChanged.emit(self.clip.id)

    def _on_ease(self, key, ease: str) -> None:
        if self.clip and not self._updating:
            key.ease = ease
            self.clipChanged.emit(self.clip.id)

    def _on_item(self, it: QTableWidgetItem) -> None:
        if not self.clip or self._updating:
            return
        r, c = it.row(), it.column()
        if not (0 <= r < len(self.clip.keyframes)) or c == 0:
            return
        try:
            v = float(it.text())
        except ValueError:
            self._fill_table(r)
            return
        k = self.clip.keyframes[r]
        attr = {1: "yaw", 2: "pitch", 3: "roll", 4: "fov"}[c]
        if attr == "pitch":
            v = max(-90.0, min(90.0, v))
        if attr == "fov":
            v = max(5.0, min(330.0, v))
        setattr(k.view, attr, v)
        self.clipChanged.emit(self.clip.id)
