"""Dialogs for exporting clips and for exporting the whole video."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QRadioButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

from .. import media
from ..project import ExportSettings, Project

SIZE_PRESETS = [
    ("1920 × 1080  (16:9 Full HD)", 1920, 1080),
    ("2560 × 1440  (16:9 QHD)", 2560, 1440),
    ("3840 × 2160  (16:9 4K UHD)", 3840, 2160),
    ("1080 × 1920  (9:16 vertical)", 1080, 1920),
    ("2160 × 3840  (9:16 vertical 4K)", 2160, 3840),
    ("1080 × 1080  (1:1 square)", 1080, 1080),
    ("2160 × 2160  (1:1 square 4K)", 2160, 2160),
    ("Custom", 0, 0),
]
EQUI_WIDTHS = [("7680 × 3840  (8K)", 7680), ("5760 × 2880  (6K)", 5760), ("3840 × 1920  (4K)", 3840)]


def _browse_row(edit: QLineEdit, pick) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(edit, 1)
    b = QPushButton("Browse…")
    b.clicked.connect(pick)
    lay.addWidget(b)
    return w


class _EncoderBox(QWidget):
    def __init__(self, settings: ExportSettings, hw: str | None = None, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.cb = QComboBox()
        encs = media.available_encoders()
        for e in encs:
            self.cb.addItem(media.ENCODERS[e], e)
        want = settings.encoder if settings.encoder in encs else media.default_encoder(hw)
        self.cb.setCurrentIndex(max(0, self.cb.findData(want)))
        self.q = QSlider(Qt.Orientation.Horizontal)
        self.q.setRange(12, 32)
        self.q.setValue(settings.quality)
        self.q.setInvertedAppearance(True)
        self.lq = QLabel()
        self.q.valueChanged.connect(self._ql)
        self._ql(self.q.value())
        self.qrow = QWidget()
        rl = QHBoxLayout(self.qrow)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.q, 1)
        rl.addWidget(self.lq)
        self.prores = QComboBox()
        for key, (label, _) in media.PRORES_PROFILES.items():
            self.prores.addItem(label, key)
        self.prores.setCurrentIndex(max(0, self.prores.findData(settings.prores_profile)))
        self.prores.setToolTip("422 HQ suits most editing. 4444 keeps full colour resolution. "
                               "Proxy and LT make small files for offline editing.")
        form.addRow("Video encoder", self.cb)
        form.addRow("Quality", self.qrow)
        form.addRow("ProRes profile", self.prores)
        self._form = form
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: palette(placeholder-text);")
        form.addRow("", self.note)
        self.cb.currentIndexChanged.connect(self._encoder_changed)
        self._encoder_changed()

    def _encoder_changed(self, *_):
        prores = media.is_prores(self.encoder())
        self._form.setRowVisible(self.qrow, not prores)
        self._form.setRowVisible(self.prores, prores)
        if prores:
            self.note.setText("ProRes is written as a 10-bit .mov (4:2:2, or 4:4:4 for the 4444 profiles); the "
                              "profile sets the bitrate. Files are large: 422 HQ is about 880 Mbit/s at 4K. "
                              "Audio is stream-copied from the source.")
        else:
            self.note.setText("Audio is always stream-copied from the source (not re-encoded).")

    def _ql(self, v):
        tag = "visually lossless" if v <= 18 else "very high" if v <= 21 else "high" if v <= 25 else "smaller files"
        self.lq.setText(f"{v} ({tag})")

    def encoder(self) -> str:
        return self.cb.currentData() or "libx264"

    def check_size(self, parent, w: int, h: int) -> bool:
        """Warn (and return False) if the chosen encoder can't make frames this big."""
        limit = media.max_frame_size(self.encoder())
        if limit and max(w, h) > limit:
            QMessageBox.warning(parent, "Frame too large for encoder",
                                f"{media.ENCODERS[self.encoder()]} is limited to {limit} px, but this export is "
                                f"{w} × {h}.\n\nPick an HEVC encoder or a smaller size.")
            return False
        return True

    def quality(self) -> int:
        return self.q.value()

    def prores_profile(self) -> str:
        return self.prores.currentData() or "hq"

    def extension(self) -> str:
        return media.container_ext(self.encoder())


class ExportClipsDialog(QDialog):
    def __init__(self, project: Project, selected_id: str | None, hw: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export clips")
        self.project = project
        s = project.export
        lay = QVBoxLayout(self)

        box = QGroupBox("Clips to export")
        bl = QVBoxLayout(box)
        self.list = QListWidget()
        for c in project.clips:
            it = QListWidgetItem(f"{c.name}  ({c.duration:.1f} s{', 360°' if c.projection == 'equirect' else ''})")
            it.setData(Qt.ItemDataRole.UserRole, c.id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self.list.addItem(it)
        bl.addWidget(self.list)
        lay.addWidget(box)

        out = QGroupBox("Output")
        form = QFormLayout(out)
        self.size = QComboBox()
        for label, w, h in SIZE_PRESETS:
            self.size.addItem(label, (w, h))
        idx = next((i for i, (_, w, h) in enumerate(SIZE_PRESETS) if (w, h) == (s.width, s.height)), len(SIZE_PRESETS) - 1)
        self.size.setCurrentIndex(idx)
        self.cw = QSpinBox()
        self.ch = QSpinBox()
        for sp, v in ((self.cw, s.width), (self.ch, s.height)):
            sp.setRange(64, 8192)
            sp.setSingleStep(2)
            sp.setValue(v)
        custom = QWidget()
        cl = QHBoxLayout(custom)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.cw)
        cl.addWidget(QLabel("×"))
        cl.addWidget(self.ch)
        cl.addStretch(1)
        self.size.currentIndexChanged.connect(lambda _: custom.setEnabled(self.size.currentData() == (0, 0)))
        custom.setEnabled(self.size.currentData() == (0, 0))
        self.equi = QComboBox()
        for label, w in EQUI_WIDTHS:
            self.equi.addItem(label, w)
        self.equi.setCurrentIndex(1)
        form.addRow("Frame size", self.size)
        form.addRow("Custom size", custom)
        form.addRow("360° clips", self.equi)
        self.enc = _EncoderBox(s, hw)
        form.addRow(self.enc)
        self.dir = QLineEdit(s.out_dir or self._default_dir())
        form.addRow("Folder", _browse_row(self.dir, self._pick_dir))
        self.join = QCheckBox("Also join the exported clips into one video (same order, no re-encode)")
        self.join.setChecked(s.join)
        form.addRow("", self.join)
        self.full = QCheckBox("Decode at full resolution (best quality; slower)")
        self.full.setChecked(s.full_res_decode)
        form.addRow("", self.full)
        lay.addWidget(out)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(560, 600)

    def _default_dir(self) -> str:
        src_dir = os.path.dirname(self.project.source) if self.project.source else os.path.expanduser("~")
        clips = os.path.join(src_dir, "clips")
        return clips if os.path.isdir(clips) else src_dir

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.dir.text())
        if d:
            self.dir.setText(d)

    def _accept(self):
        if not self.selected_ids():
            return
        s = self.project.export
        w, h = self.size.currentData()
        if (w, h) == (0, 0):
            w, h = self.cw.value() & ~1, self.ch.value() & ~1
        clips = [self.project.clip_by_id(i) for i in self.selected_ids()]
        if any(c.projection != "equirect" for c in clips) and not self.enc.check_size(self, w, h):
            return
        if any(c.projection == "equirect" for c in clips) and not self.enc.check_size(
                self, self.equirect_width(), self.equirect_width() // 2):
            return
        s.width, s.height = w, h
        s.encoder = self.enc.encoder()
        s.quality = self.enc.quality()
        s.prores_profile = self.enc.prores_profile()
        s.out_dir = self.dir.text()
        s.join = self.join.isChecked()
        s.full_res_decode = self.full.isChecked()
        os.makedirs(s.out_dir, exist_ok=True)
        self.accept()

    def selected_ids(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def equirect_width(self) -> int:
        return self.equi.currentData()


class ExportVideoDialog(QDialog):
    """Whole-file export: lossless remux, or a 360° equirectangular video."""

    def __init__(self, project: Project, has_marks: bool, hw: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export full video")
        lay = QVBoxLayout(self)
        stem = os.path.splitext(os.path.basename(project.source))[0]
        src_dir = os.path.dirname(project.source)

        self.rb_remux = QRadioButton("Lossless MP4 (stream copy — no re-encoding)")
        remux_note = QLabel(
            "Copies the original HEVC video and AAC audio bit-for-bit into a standard MP4 and drops Insta360's "
            "proprietary trailer. VLC plays it, but the picture is the raw fisheye from each lens (track 1 = front, "
            "track 2 = rear): it is not stitched, so it won't be navigable as 360°.")
        self.rb_360 = QRadioButton("360° video for VLC / YouTube (equirectangular)")
        equi_note = QLabel(
            "Stitches both lenses into one equirectangular picture and adds 360° metadata so VLC and YouTube let you "
            "look around. Stitching changes every pixel, so the video must be re-encoded (GPU HEVC at high quality "
            "by default); the audio is still stream-copied.")
        for n in (remux_note, equi_note):
            n.setWordWrap(True)
            n.setStyleSheet("color: palette(placeholder-text); margin-left: 22px;")
        grp = QButtonGroup(self)
        grp.addButton(self.rb_remux)
        grp.addButton(self.rb_360)
        self.rb_remux.setChecked(True)
        lay.addWidget(self.rb_remux)
        lay.addWidget(remux_note)
        lay.addWidget(self.rb_360)
        lay.addWidget(equi_note)

        self.opts = QGroupBox("360° options")
        form = QFormLayout(self.opts)
        self.equi = QComboBox()
        for label, w in EQUI_WIDTHS:
            self.equi.addItem(label, w)
        form.addRow("Frame size", self.equi)
        self.enc = _EncoderBox(project.export, hw)
        form.addRow(self.enc)
        self.use_view = QCheckBox("Centre the 360° picture on the current view's heading")
        self.use_view.setToolTip("The horizon comes from View ▸ Set level (H); set it first if the camera was tilted.")
        self.use_view.setChecked(True)
        form.addRow("", self.use_view)
        self.marks_only = QCheckBox("Only export between the In and Out marks")
        self.marks_only.setEnabled(has_marks)
        form.addRow("", self.marks_only)
        lay.addWidget(self.opts)

        self.path = QLineEdit(os.path.join(src_dir, f"{stem}.mp4"))
        lay.addWidget(QLabel("Save as"))
        lay.addWidget(_browse_row(self.path, self._pick))
        self.rb_remux.toggled.connect(self._mode)
        self.enc.cb.currentIndexChanged.connect(self._mode)
        self._mode()

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(600, 520)
        self._stem, self._dir = stem, src_dir

    def _mode(self, *_):
        self.opts.setEnabled(self.rb_360.isChecked())
        p = self.path.text()
        base, ext = os.path.splitext(p)
        base = base.removesuffix("_360")
        ext = self.enc.extension() if self.rb_360.isChecked() else ".mp4"
        self.path.setText(base + ("_360" if self.rb_360.isChecked() else "") + ext)

    def _pick(self):
        ext = self.enc.extension() if self.rb_360.isChecked() else ".mp4"
        kind = "QuickTime movie (*.mov)" if ext == ".mov" else "MP4 video (*.mp4)"
        p, _ = QFileDialog.getSaveFileName(self, "Save video", self.path.text(), kind)
        if p:
            self.path.setText(p if p.lower().endswith(ext) else os.path.splitext(p)[0] + ext)

    def _accept(self):
        if os.path.abspath(self.path.text()) == os.path.abspath(self.parent().project.source if self.parent() else ""):
            return
        w = self.equi.currentData()
        if self.rb_360.isChecked() and not self.enc.check_size(self, w, w // 2):
            return
        self.accept()

    def mode(self) -> str:
        return "equirect" if self.rb_360.isChecked() else "remux"
