"""Main window: playback, clip/keyframe editing and export orchestration."""

from __future__ import annotations

import os
import queue
import re
import time
import traceback

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QProgressDialog, QPushButton, QStyle, QToolButton, QVBoxLayout, QWidget)

from .. import media, render
from ..insv import InsvInfo, probe
import numpy as np

from ..project import Clip, Keyframe, Project, View, FOV_LIMITS, view_from_matrix
from .audio import AudioPlayer
from .clip_panel import ClipPanel
from .export_dialog import ExportClipsDialog, ExportVideoDialog
from .timeline import Timeline, fmt_time
from .viewer import Viewer

PREVIEW_SIZES = [(1024, "Low (1024 px per lens)"), (1536, "Medium (1536 px)"), (1920, "High (1920 px)"),
                 (2880, "Very high (2880 px)"), (0, "Full resolution")]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("ext360", "360 Extractor")
        self.info: InsvInfo | None = None
        self.hw = "none"
        self.project = Project()
        self.dirty = False
        self.index = 0
        self.playing = False
        self.reader: media.FrameReader | None = None
        self.next_frame = None
        self.play_t0: float | None = None
        self.play_idx0 = 0
        self.seek_reader: media.FrameReader | None = None
        self.seek_accurate = True
        self.pending_seek: tuple[int, bool] | None = None
        self.selected_id: str | None = None
        self.selected_key: int | None = None
        self.override: View | None = None
        self.free_view = View()
        self.mark_in: float | None = None
        self.mark_out: float | None = None
        self.preview_px = int(self.settings.value("preview_px", 1920))
        self.hw_pref = str(self.settings.value("hwaccel", "auto"))
        if self.hw_pref not in media.HWACCELS:
            self.hw_pref = "auto"
        self.audio = AudioPlayer(self)
        self.exporting = False

        self._build_ui()
        self._build_menus()
        self.play_timer = QTimer(self)
        self.play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.play_timer.setInterval(4)
        self.play_timer.timeout.connect(self._tick)
        self.seek_timer = QTimer(self)
        self.seek_timer.setInterval(15)
        self.seek_timer.timeout.connect(self._poll_seek)
        self.setAcceptDrops(True)
        self._update_title()
        self.resize(1500, 920)

    # ================================================================== UI
    def _build_ui(self):
        self.viewer = Viewer()
        self.viewer.viewEdited.connect(self._on_view_edited)
        self.viewer.errorOccurred.connect(lambda m: self._error("Rendering problem", m))
        self.timeline = Timeline()
        self.timeline.seekRequested.connect(lambda t, final: self.seek_time(t, accurate=final))
        self.timeline.clipSelected.connect(self.select_clip)
        self.timeline.clipEdited.connect(self._on_clip_changed)
        self.timeline.keyframeMoved.connect(self._on_key_moved)
        self.timeline.keyframeClicked.connect(self._on_key_clicked)

        st = self.style()
        self.btn_play = QToolButton()
        self.btn_play.setIcon(st.standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_play.setToolTip("Play / pause (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        b_prev = QToolButton()
        b_prev.setIcon(st.standardIcon(QStyle.StandardPixmap.SP_MediaSeekBackward))
        b_prev.setToolTip("Previous frame (←), 1 s back (Shift+←)")
        b_prev.clicked.connect(lambda: self.step(-1))
        b_next = QToolButton()
        b_next.setIcon(st.standardIcon(QStyle.StandardPixmap.SP_MediaSeekForward))
        b_next.setToolTip("Next frame (→), 1 s forward (Shift+→)")
        b_next.clicked.connect(lambda: self.step(1))
        self.lbl_time = QLabel("0:00.000 / 0:00.000")
        self.lbl_time.setStyleSheet("font-family: monospace; font-size: 11pt;")
        b_in = QPushButton("In (I)")
        b_in.clicked.connect(self.mark_in_here)
        b_out = QPushButton("Out (O)")
        b_out.clicked.connect(self.mark_out_here)
        b_clip = QPushButton("Add clip (C)")
        b_clip.clicked.connect(self.add_clip)
        b_key = QPushButton("Keyframe (K)")
        b_key.clicked.connect(self.set_keyframe)
        self.chk_loop = QCheckBox("Loop clip")
        self.chk_loop.setToolTip("While playing inside the selected clip, jump back to its start at the end")
        self.btn_overview = QPushButton("360° overview (Tab)")
        self.btn_overview.setCheckable(True)
        self.btn_overview.setToolTip("Show the whole sphere; click it to aim the view there")
        self.btn_overview.toggled.connect(self.viewer.set_overview)
        self.chk_mute = QCheckBox("Mute")
        self.chk_mute.setChecked(self.settings.value("muted", "false") == "true")
        self.audio.set_muted(self.chk_mute.isChecked())
        self.chk_mute.toggled.connect(self._on_mute)

        bar = QHBoxLayout()
        for w in (b_prev, self.btn_play, b_next):
            bar.addWidget(w)
        bar.addWidget(self.lbl_time)
        bar.addSpacing(16)
        for w in (b_in, b_out, b_clip, b_key):
            bar.addWidget(w)
        bar.addStretch(1)
        for w in (self.chk_loop, self.chk_mute, self.btn_overview):
            bar.addWidget(w)

        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(6, 6, 6, 6)
        v.addWidget(self.viewer, 1)
        v.addLayout(bar)
        v.addWidget(self.timeline)
        self.setCentralWidget(central)

        self.panel = ClipPanel()
        self.panel.clipSelected.connect(self.select_clip)
        self.panel.clipChanged.connect(self._on_clip_changed)
        self.panel.keyframeActivated.connect(self._goto_key)
        self.panel.requestAddClip.connect(self.add_clip)
        self.panel.requestDeleteClip.connect(self.delete_clip)
        self.panel.requestKeyframe.connect(self.set_keyframe)
        self.panel.requestDeleteKeyframe.connect(self.delete_keyframe)
        dock = QDockWidget("Clips && view", self)
        dock.setObjectName("clips")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dock.setMinimumWidth(400)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.lbl_info = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_info)

    def _act(self, menu, text, slot, shortcut=None, checkable=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        a.setCheckable(checkable)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._act(m, "&Open video…", self.open_video_dialog, "Ctrl+O")
        self._act(m, "Open &project…", self.open_project_dialog, "Ctrl+Shift+O")
        self._act(m, "&Save project", self.save_project, "Ctrl+S")
        self._act(m, "Save project &as…", lambda: self.save_project(ask=True), "Ctrl+Shift+S")
        m.addSeparator()
        self.act_export = self._act(m, "&Export clips…", self.export_clips, "Ctrl+E")
        self.act_export_full = self._act(m, "Export &full video (lossless MP4 / 360°)…", self.export_full, "Ctrl+Shift+E")
        m.addSeparator()
        self._act(m, "&Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Playback")
        self._act(m, "Play / pause", self.toggle_play, "Space")
        self._act(m, "Next frame", lambda: self.step(1), "Right")
        self._act(m, "Previous frame", lambda: self.step(-1), "Left")
        self._act(m, "Forward 1 s", lambda: self.step_seconds(1), "Shift+Right")
        self._act(m, "Back 1 s", lambda: self.step_seconds(-1), "Shift+Left")
        self._act(m, "Forward 10 s", lambda: self.step_seconds(10), "Ctrl+Right")
        self._act(m, "Back 10 s", lambda: self.step_seconds(-10), "Ctrl+Left")
        self._act(m, "Go to start", lambda: self.seek_index(0), "Home")
        self._act(m, "Go to end", lambda: self.seek_index(self.info.nb_frames - 1) if self.info else None, "End")

        m = mb.addMenu("&Clip")
        self._act(m, "Mark &in", self.mark_in_here, "I")
        self._act(m, "Mark &out", self.mark_out_here, "O")
        self._act(m, "Clear marks", self.clear_marks, "Shift+X")
        self._act(m, "&Add clip from marks", self.add_clip, "C")
        self._act(m, "Delete clip", self.delete_clip, "Shift+Delete")
        m.addSeparator()
        self._act(m, "Set &keyframe at playhead", self.set_keyframe, "K")
        self._act(m, "Delete keyframe", self.delete_keyframe, "Delete")
        self._act(m, "Previous keyframe", lambda: self._jump_key(-1), "[")
        self._act(m, "Next keyframe", lambda: self._jump_key(1), "]")
        self._act(m, "Discard unsaved view change", self.discard_override, "Escape")

        m = mb.addMenu("&View")
        self._act(m, "Toggle 360° overview", self.btn_overview.toggle, "Tab")
        self._act(m, "Reset view (straight ahead)", self.reset_view, "R")
        self._act(m, "Level horizon (roll 0)", self.level_view, "L")
        m.addSeparator()
        self._act(m, "Set level from current view…", self.set_level_from_view, "H")
        self._act(m, "Clear level (raw camera frame)", self.clear_level)
        m.addSeparator()
        self._act(m, "Zoom in", lambda: self._zoom(0.85), "=")
        self._act(m, "Zoom out", lambda: self._zoom(1 / 0.85), "-")
        self._act(m, "Timeline: fit whole video", self.timeline.zoom_fit, "Ctrl+0")
        dm = m.addMenu("Video decoding")
        dgrp = QActionGroup(self)
        for key, label in media.HWACCELS.items():
            a = QAction(label, self, checkable=True)
            a.setChecked(key == self.hw_pref)
            a.triggered.connect(lambda _=False, k=key: self._set_hwaccel(k))
            dgrp.addAction(a)
            dm.addAction(a)
        pm = m.addMenu("Preview quality")
        grp = QActionGroup(self)
        for px, label in PREVIEW_SIZES:
            a = QAction(label, self, checkable=True)
            a.setChecked(px == self.preview_px)
            a.triggered.connect(lambda _=False, p=px: self._set_preview(p))
            grp.addAction(a)
            pm.addAction(a)

        m = mb.addMenu("&Help")
        self._act(m, "Keyboard && mouse", self._help)

    # ================================================================== files
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith((".json", ".e360")):
                self.open_project(p)
            else:
                self.open_video(p)
            break

    def open_video_dialog(self):
        start = self.settings.value("last_dir", os.path.expanduser("~"))
        p, _ = QFileDialog.getOpenFileName(self, "Open Insta360 video", start,
                                           "Insta360 video (*.insv *.INSV *.mp4 *.MP4);;All files (*)")
        if p:
            self.open_video(p)

    def open_project_dialog(self):
        start = self.settings.value("last_dir", os.path.expanduser("~"))
        p, _ = QFileDialog.getOpenFileName(self, "Open project", start, "360 Extractor project (*.e360 *.json)")
        if p:
            self.open_project(p)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Save changes to the current project first?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return self.save_project()
        return r == QMessageBox.StandardButton.Discard

    def open_video(self, path: str, project: Project | None = None) -> bool:
        if project is None and not self._confirm_discard():
            return False
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            info = probe(path)
            hw = media.detect_hwaccel(info, self.hw_pref)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self._error("Could not open video", f"{path}\n\n{e}")
            return False
        QApplication.restoreOverrideCursor()
        self.stop_playback()
        self._close_seek()
        self.info, self.hw = info, hw
        self.project = project or Project(source=os.path.abspath(path))
        self.project.source = os.path.abspath(path)
        self.settings.setValue("last_dir", os.path.dirname(path))
        self.dirty = False
        self.selected_id = None
        self.selected_key = None
        self.override = None
        self.free_view = View()
        self.mark_in = self.mark_out = None
        self.index = 0
        self.viewer.set_source(info)
        self.viewer.set_level(self.project.level)
        self.viewer.set_aspect(self.project.export.width / self.project.export.height)
        self.timeline.set_source(info.duration, float(info.fps))
        self.timeline.set_marks(None, None)
        self.panel.set_fps(float(info.fps))
        self._refresh_clips()
        if not info.calibration:
            self.statusBar().showMessage("No Insta360 calibration found; using a generic fisheye model.", 8000)
        self._show_decoder()
        self._update_title()
        self.seek_index(0)
        return True

    def open_project(self, path: str):
        if not self._confirm_discard():
            return
        try:
            proj = Project.load(path)
        except Exception as e:
            self._error("Could not open project", str(e))
            return
        src = proj.source
        if not os.path.exists(src):
            alt = os.path.join(os.path.dirname(path), os.path.basename(src))
            if os.path.exists(alt):
                src = alt
            else:
                QMessageBox.information(self, "Find source video",
                                        f"The source video was not found:\n{src}\n\nPlease locate it.")
                src, _ = QFileDialog.getOpenFileName(self, "Locate source video", os.path.dirname(path),
                                                     "Insta360 video (*.insv *.mp4)")
                if not src:
                    return
        self.dirty = False
        if self.open_video(src, project=proj):
            self.project.path = path
            if proj.clips:
                self.select_clip(proj.clips[0].id)
            self._update_title()

    def save_project(self, ask: bool = False) -> bool:
        if not self.info:
            return False
        path = self.project.path
        if ask or not path:
            stem = os.path.splitext(self.project.source)[0]
            path, _ = QFileDialog.getSaveFileName(self, "Save project", path or stem + ".e360",
                                                  "360 Extractor project (*.e360)")
            if not path:
                return False
            if not path.endswith((".e360", ".json")):
                path += ".e360"
        try:
            self.project.save(path)
        except OSError as e:
            self._error("Could not save project", str(e))
            return False
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {path}", 4000)
        return True

    def closeEvent(self, e):
        if self.exporting or not self._confirm_discard():
            e.ignore()
            return
        self.stop_playback()
        self._close_seek()
        self.audio.stop()
        e.accept()

    def _update_title(self):
        name = os.path.basename(self.project.path or self.project.source) if self.info else ""
        self.setWindowTitle(f"{name}{' •' if self.dirty else ''} — 360 Extractor" if name else "360 Extractor")

    def _mark_dirty(self):
        if not self.dirty:
            self.dirty = True
            self._update_title()

    # ================================================================== playback
    def _lens_px(self) -> int:
        if not self.info:
            return 1024
        full = self.info.lens_size
        px = full if self.preview_px == 0 else min(full, self.preview_px)
        return px - px % 4

    def _show_decoder(self):
        render = "Vulkan" if self.viewer.renderer else "unavailable"
        self.lbl_info.setText(f"{self.info.describe()} · decode: {media.HW_SHORT[self.hw]} · render: {render}")
        if self.hw_pref not in ("auto", self.hw):
            self.statusBar().showMessage(
                f"{media.HWACCELS[self.hw_pref]} isn't available for this file here; using {media.HW_SHORT[self.hw]}.",
                10000)

    def _set_hwaccel(self, pref: str):
        self.hw_pref = pref
        self.settings.setValue("hwaccel", pref)
        if not self.info:
            return
        was = self.playing
        self.stop_playback()
        self._close_seek()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.hw = media.detect_hwaccel(self.info, pref)
        finally:
            QApplication.restoreOverrideCursor()
        self._show_decoder()
        self.seek_index(self.index)
        if was:
            self.play()

    def _set_preview(self, px: int):
        self.preview_px = px
        self.settings.setValue("preview_px", px)
        if self.info:
            was = self.playing
            self.stop_playback()
            self.seek_index(self.index)
            if was:
                self.play()

    def time(self) -> float:
        return self.info.frame_to_time(self.index) if self.info else 0.0

    def toggle_play(self):
        if self.playing:
            self.stop_playback()
            self.seek_index(self.index)  # make sure the exact frame is on screen
        else:
            self.play()

    def play(self):
        if not self.info or self.exporting:
            return
        if self.index >= self.info.nb_frames - 1:
            self.index = 0
        self._close_seek()
        self.override = None
        self.playing = True
        self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))
        self.reader = media.FrameReader(self.info, self.index, self._lens_px(), self.hw, queue_size=8)
        self.next_frame = None
        self.play_t0 = None
        self.play_idx0 = self.index
        self.play_timer.start()

    def stop_playback(self):
        self.play_timer.stop()
        self.audio.stop()
        if self.reader:
            self.reader.close()
            self.reader = None
        self.next_frame = None
        if self.playing:
            self.playing = False
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))

    def _poll(self, reader):
        try:
            f = reader.get(timeout=0)
        except queue.Empty:
            return "empty"
        return "eof" if f is None else f

    def _tick(self):
        if not self.reader:
            return
        if self.play_t0 is None:
            f = self._poll(self.reader)
            if f == "empty":
                return
            if f == "eof":
                self._playback_ended()
                return
            self.play_t0 = time.monotonic()
            self.play_idx0 = f.index
            self.audio.start(self.info.path, self.info.frame_to_time(f.index))
            self._display(f)
            return
        target = self.play_idx0 + int((time.monotonic() - self.play_t0) * float(self.info.fps))
        show = None
        while True:
            f = self.next_frame or self._poll(self.reader)
            self.next_frame = None
            if f == "empty":
                break
            if f == "eof":
                if show is None:
                    self._playback_ended()
                    return
                break
            if f.index > target:
                self.next_frame = f
                break
            show = f
            if f.index == target:
                break
        if show is not None:
            self._display(show)
            clip = self.project.clip_by_id(self.selected_id)
            started = self.info.frame_to_time(self.play_idx0)
            if (self.chk_loop.isChecked() and clip and clip.start - 1e-6 <= started < clip.end
                    and self.time() >= clip.end):
                self.stop_playback()
                self.index = self.info.time_to_frame(clip.start)
                self.play()

    def _playback_ended(self):
        self.stop_playback()
        self.seek_index(self.index)

    def _display(self, frame):
        self.index = frame.index
        self.viewer.show_frame(frame)
        self._sync_time_ui()

    def step(self, n: int):
        if self.info:
            if self.playing:
                self.stop_playback()
            self.seek_index(self.index + n)

    def step_seconds(self, s: float):
        if self.info:
            self.step(int(round(s * float(self.info.fps))))

    def seek_time(self, t: float, accurate: bool = True):
        if self.info:
            self.seek_index(self.info.time_to_frame(t), accurate)

    def seek_index(self, idx: int, accurate: bool = True):
        if not self.info:
            return
        idx = max(0, min(self.info.nb_frames - 1, idx))
        if idx != self.index:
            self.override = None
        self.index = idx
        self._sync_time_ui()
        if self.playing:
            self.stop_playback()
            self.play()
            return
        self._request_frame(idx, accurate)

    def _request_frame(self, idx: int, accurate: bool):
        self.pending_seek = (idx, accurate)
        if self.seek_reader is not None and self.seek_accurate:
            # Accurate seeks can take a while; abandon it for the newer request.
            self._close_seek(keep_pending=True)
        if self.seek_reader is None:
            self._start_seek()

    def _start_seek(self):
        idx, accurate = self.pending_seek
        self.pending_seek = None
        self.seek_accurate = accurate
        self.seek_reader = media.FrameReader(self.info, idx, self._lens_px(), self.hw, frames=1, queue_size=2,
                                             accurate=accurate)
        self.seek_timer.start()

    def _poll_seek(self):
        if not self.seek_reader:
            self.seek_timer.stop()
            return
        f = self._poll(self.seek_reader)
        if f == "empty":
            return
        err = self.seek_reader.error
        self.seek_reader.close()
        self.seek_reader = None
        if f != "eof":
            self.viewer.show_frame(f)
        elif err:
            self.statusBar().showMessage(f"Decode error: {err}", 8000)
        if self.pending_seek:
            self._start_seek()
        else:
            self.seek_timer.stop()

    def _close_seek(self, keep_pending: bool = False):
        if self.seek_reader:
            self.seek_reader.close()
            self.seek_reader = None
        if not keep_pending:
            self.pending_seek = None
            self.seek_timer.stop()

    def _on_mute(self, on: bool):
        self.settings.setValue("muted", "true" if on else "false")
        self.audio.set_muted(on)
        if not on and self.playing:
            self.audio.start(self.info.path, self.time())

    # ================================================================== view state
    def _active_clip(self) -> Clip | None:
        t = self.time()
        clip = self.project.clip_by_id(self.selected_id)
        if clip and clip.contains(t):
            return clip
        hits = self.project.clips_at(t)
        return hits[0] if hits else None

    def current_view(self) -> tuple[View, str, str]:
        """(view, projection, source description) shown at the playhead."""
        clip = self._active_clip()
        proj = clip.projection if clip else "rectilinear"
        if self.override is not None:
            return self.override, proj, "unsaved"
        if clip and clip.keyframes:
            return clip.view_at(self.time()), proj, "clip"
        return self.free_view, proj, "free"

    def _sync_time_ui(self):
        if not self.info:
            return
        t = self.time()
        self.lbl_time.setText(f"{fmt_time(t)} / {fmt_time(self.info.duration)}   #{self.index}")
        self.timeline.set_playhead(t)
        self._sync_view()

    def _sync_view(self):
        view, proj, src = self.current_view()
        clip = self._active_clip()
        lo, hi = FOV_LIMITS.get(proj, (10, 160))
        if proj != "equirect":
            view = view.copy()
            view.fov = max(lo, min(hi, view.fov))
        self.viewer.set_view(view, proj)
        lines = [f"Yaw {view.yaw:7.1f}°   Pitch {view.pitch:6.1f}°   Roll {view.roll:6.1f}°   FOV {view.fov:5.1f}°"]
        if clip:
            k = clip.keyframe_near(self.time(), 0.5 / float(self.info.fps))
            lines.append(f"{clip.name} · {'360°' if proj == 'equirect' else proj}"
                         + (" · on keyframe" if k else " · keyframed" if clip.keyframes else " · no keyframes yet"))
        else:
            lines.append("Free look (not in a clip)")
        self.viewer.hud_lines = lines
        self.viewer.badge = "Unsaved view – press K to keyframe, Esc to discard" if src == "unsaved" else ""
        self.viewer.update()

    def _on_view_edited(self, v: View):
        clip = self._active_clip()
        if clip and clip.keyframes:
            self.override = v
        else:
            self.free_view = v
            self.override = None
        self._sync_view()

    def discard_override(self):
        self.override = None
        self._sync_view()

    def _apply_view_change(self, fn):
        view, _, _ = self.current_view()
        v = view.copy()
        fn(v)
        self._on_view_edited(v)

    def reset_view(self):
        self._apply_view_change(lambda v: (setattr(v, "yaw", 0.0), setattr(v, "pitch", 0.0),
                                           setattr(v, "roll", 0.0), setattr(v, "fov", 90.0)))

    def level_view(self):
        self._apply_view_change(lambda v: setattr(v, "roll", 0.0))

    def _reexpress_keyframes(self, old: np.ndarray) -> None:
        """Keep every keyframe's picture identical after the level rotation changed."""
        conv = self.project.level.T @ old
        for clip in self.project.clips:
            prev = None
            for k in clip.keyframes:
                v = view_from_matrix(conv @ k.view.matrix(), k.view.fov)
                if prev is not None:
                    v.yaw = prev + ((v.yaw - prev + 180.0) % 360.0 - 180.0)
                k.view, prev = v, v.yaw

    def set_level_from_view(self):
        if not self.info:
            return
        QMessageBox.information(
            self, "Set level",
            "The current view becomes the reference for “level”: its horizon is treated as horizontal and "
            "yaw then pans around true vertical.\n\nTip: first aim at the horizon and roll (Shift-drag) until it "
            "is straight. Existing keyframes keep their framing.")
        view, _, _ = self.current_view()
        old = self.project.level.copy()
        new_view = self.project.set_level_from_view(view)
        self._reexpress_keyframes(old)
        self.free_view = new_view
        self.override = None
        self.viewer.set_level(self.project.level)
        self._mark_dirty()
        self._refresh_clips()

    def clear_level(self):
        if not self.info:
            return
        view, _, _ = self.current_view()
        old = self.project.level.copy()
        self.free_view = self.project.clear_level(view)
        self._reexpress_keyframes(old)
        self.override = None
        self.viewer.set_level(self.project.level)
        self._mark_dirty()
        self._refresh_clips()

    def _zoom(self, f: float):
        _, proj, _ = self.current_view()
        lo, hi = FOV_LIMITS.get(proj, (10, 160))
        self._apply_view_change(lambda v: setattr(v, "fov", max(lo, min(hi, v.fov * f))))

    # ================================================================== clips & keyframes
    def _refresh_clips(self):
        clip = self.project.clip_by_id(self.selected_id)
        self.timeline.set_clips(self.project.clips, self.selected_id)
        self.timeline.selected_key = self.selected_key
        self.panel.set_clips(self.project.clips, clip)
        self.panel.select_key_row(self.selected_key)
        self._sync_view()

    def select_clip(self, cid):
        if cid == self.selected_id:
            return
        self.selected_id = cid
        self.selected_key = None
        self.override = None
        self._refresh_clips()
        clip = self.project.clip_by_id(cid)
        if clip and not clip.contains(self.time()):
            self.seek_time(clip.start)

    def mark_in_here(self):
        if self.info:
            self.mark_in = self.time()
            if self.mark_out is not None and self.mark_out <= self.mark_in:
                self.mark_out = None
            self.timeline.set_marks(self.mark_in, self.mark_out)

    def mark_out_here(self):
        if self.info:
            self.mark_out = self.time()
            if self.mark_in is not None and self.mark_in >= self.mark_out:
                self.mark_in = None
            self.timeline.set_marks(self.mark_in, self.mark_out)

    def clear_marks(self):
        self.mark_in = self.mark_out = None
        self.timeline.set_marks(None, None)

    def add_clip(self):
        if not self.info:
            return
        t = self.time()
        start = self.mark_in if self.mark_in is not None else t
        end = self.mark_out if self.mark_out is not None else min(self.info.duration, start + 10.0)
        if end - start < 2 / float(self.info.fps):
            self.statusBar().showMessage("Clip would be empty — set In (I) and Out (O) marks first.", 5000)
            return
        view, _, _ = self.current_view()
        clip = Clip(name=self.project.new_clip_name(), start=self.info.snap(start), end=self.info.snap(end))
        clip.keyframes.append(Keyframe(clip.start, view.copy()))
        self.project.clips.append(clip)
        self.project.clips.sort(key=lambda c: c.start)
        self.clear_marks()
        self.selected_id = clip.id
        self.selected_key = 0
        self.override = None
        self._mark_dirty()
        self._refresh_clips()
        self.seek_time(clip.start)
        self.statusBar().showMessage(f"Added {clip.name}. Move the playhead, set a new view and press K to add a "
                                     "transition.", 6000)

    def delete_clip(self):
        clip = self.project.clip_by_id(self.selected_id)
        if not clip:
            return
        if clip.keyframes and len(clip.keyframes) > 1:
            if QMessageBox.question(self, "Delete clip", f"Delete “{clip.name}” and its {len(clip.keyframes)} "
                                    "keyframes?") != QMessageBox.StandardButton.Yes:
                return
        self.project.clips.remove(clip)
        self.selected_id = None
        self.selected_key = None
        self._mark_dirty()
        self._refresh_clips()

    def set_keyframe(self):
        if not self.info:
            return
        clip = self._active_clip()
        if not clip:
            self.statusBar().showMessage("The playhead isn't inside a clip — add a clip first (I, O, then C).", 5000)
            return
        view, _, _ = self.current_view()
        k = clip.set_keyframe(self.time(), view, tol=0.5 / float(self.info.fps))
        self.selected_id = clip.id
        self.selected_key = clip.keyframes.index(k)
        self.override = None
        self._mark_dirty()
        self._refresh_clips()

    def delete_keyframe(self):
        clip = self.project.clip_by_id(self.selected_id)
        if not clip or not clip.keyframes:
            return
        row = self.panel.current_key_row()
        if row < 0:
            k = clip.keyframe_near(self.time(), 0.5 / float(self.info.fps))
            row = clip.keyframes.index(k) if k else -1
        if row < 0:
            self.statusBar().showMessage("Select a keyframe (or put the playhead on one) to delete it.", 4000)
            return
        del clip.keyframes[row]
        self.selected_key = None
        self._mark_dirty()
        self._refresh_clips()

    def _on_clip_changed(self, cid: str):
        self._mark_dirty()
        clip = self.project.clip_by_id(cid)
        if clip:
            self.project.clips.sort(key=lambda c: c.start)
        self.timeline.set_clips(self.project.clips, self.selected_id)
        self.panel.show_clip(self.project.clip_by_id(self.selected_id), self.selected_key)
        self.viewer.set_aspect(self.project.export.width / self.project.export.height)
        self._sync_view()

    def _on_key_moved(self, cid: str, idx: int, t: float):
        clip = self.project.clip_by_id(cid)
        if not clip or not (0 <= idx < len(clip.keyframes)):
            return
        k = clip.keyframes[idx]
        k.t = t
        clip.sort()
        self.selected_key = clip.keyframes.index(k)
        self._mark_dirty()
        self.panel.show_clip(clip, self.selected_key)
        self.seek_time(t, accurate=False)

    def _on_key_clicked(self, cid: str, idx: int):
        self.selected_key = idx
        self.panel.select_key_row(idx)
        self._goto_key(idx)

    def _goto_key(self, idx: int):
        clip = self.project.clip_by_id(self.selected_id)
        if clip and 0 <= idx < len(clip.keyframes):
            self.selected_key = idx
            self.timeline.selected_key = idx
            self.override = None
            self.seek_time(clip.keyframes[idx].t)

    def _jump_key(self, direction: int):
        clip = self._active_clip() or self.project.clip_by_id(self.selected_id)
        if not clip or not clip.keyframes:
            return
        t = self.time()
        eps = 0.5 / float(self.info.fps)
        keys = [k for k in clip.keyframes if (k.t > t + eps if direction > 0 else k.t < t - eps)]
        if keys:
            k = keys[0] if direction > 0 else keys[-1]
            if clip.id != self.selected_id:
                self.select_clip(clip.id)
            self._goto_key(clip.keyframes.index(k))

    # ================================================================== export
    def _progress(self, title: str) -> tuple[QProgressDialog, callable]:
        dlg = QProgressDialog(title, "Cancel", 0, 1000, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(480)
        # Enter/Space must not hit Cancel by accident during a long export.
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.setDefault(False)
        dlg.setCancelButton(cancel)
        dlg.show()
        last = [0.0]

        def cb(done: int, total: int, msg: str) -> bool:
            now = time.monotonic()
            if now - last[0] > 0.05 or done >= total:
                last[0] = now
                dlg.setValue(int(1000 * done / max(total, 1)))
                dlg.setLabelText(f"{title}\n{msg}")
                QApplication.processEvents()
            if dlg.wasCanceled():
                if QMessageBox.question(self, "Stop export?", "Stop this export? The unfinished file is deleted.",
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                    return False
                dlg.reset()  # clears the cancelled state
                dlg.setValue(int(1000 * done / max(total, 1)))
                dlg.show()
            return True

        return dlg, cb

    def _begin_export(self):
        self.stop_playback()
        self._close_seek()
        self.exporting = True

    def _end_export(self):
        self.exporting = False
        self.seek_index(self.index)

    def export_clips(self):
        if not self.info or not self.project.clips:
            self.statusBar().showMessage("Nothing to export — add a clip first.", 4000)
            return
        dlg = ExportClipsDialog(self.project, self.selected_id, self.hw, self)
        if dlg.exec() != ExportClipsDialog.DialogCode.Accepted:
            return
        self._mark_dirty()
        s = self.project.export
        clips = [self.project.clip_by_id(i) for i in dlg.selected_ids()]
        stem = os.path.splitext(os.path.basename(self.project.source))[0]
        ext = media.container_ext(s.encoder)
        targets, used = [], set()
        for clip in clips:
            safe = re.sub(r"[^\w\-. ]+", "_", clip.name).strip() or clip.id
            out, n = os.path.join(s.out_dir, f"{stem}_{safe}{ext}"), 2
            while out in used:
                out, n = os.path.join(s.out_dir, f"{stem}_{safe}_{n}{ext}"), n + 1
            used.add(out)
            targets.append(out)
        existing = [t for t in targets if os.path.exists(t)]
        if existing and QMessageBox.question(
                self, "Overwrite?", f"{len(existing)} file(s) already exist, e.g.\n{existing[0]}\n\nOverwrite them?"
        ) != QMessageBox.StandardButton.Yes:
            return
        outputs = []
        self._begin_export()
        rdr = None
        try:
            rdr = render.new_renderer()
            for n, (clip, out) in enumerate(zip(clips, targets), 1):
                w, h = (dlg.equirect_width(), dlg.equirect_width() // 2) if clip.projection == "equirect" else (s.width, s.height)
                job = render.ClipJob(clip, out, w, h, s.encoder, s.quality, s.full_res_decode, level=self.project.level,
                                     hwaccel=self.hw, prores_profile=s.prores_profile)
                pd, cb = self._progress(f"Exporting {clip.name} ({n}/{len(clips)})")
                try:
                    render.render_clip(self.info, job, cb, rdr)
                finally:
                    pd.close()
                outputs.append(out)
            if s.join and len(outputs) > 1:
                sizes = {(c.projection == "equirect") for c in clips}
                if len(sizes) == 1:
                    joined = os.path.join(s.out_dir, f"{stem}_edit{ext}")
                    media.concat_files(outputs, joined)
                    outputs.append(joined)
                else:
                    self.statusBar().showMessage("Skipped joining: 360° and flat clips can't be joined.", 8000)
        except render.Cancelled:
            self.statusBar().showMessage("Export cancelled.", 5000)
            return
        except Exception as e:
            traceback.print_exc()
            self._error("Export failed", str(e))
            return
        finally:
            if rdr:
                rdr.close()
            self._end_export()
        QMessageBox.information(self, "Export finished", "Wrote:\n" + "\n".join(outputs))

    def export_full(self):
        if not self.info:
            return
        has_marks = self.mark_in is not None and self.mark_out is not None
        dlg = ExportVideoDialog(self.project, has_marks, self.hw, self)
        if dlg.exec() != ExportVideoDialog.DialogCode.Accepted:
            return
        out = dlg.path.text()
        if os.path.exists(out) and QMessageBox.question(self, "Overwrite?", f"{out} exists. Overwrite it?") != \
                QMessageBox.StandardButton.Yes:
            return
        self._begin_export()
        rdr = None
        try:
            if dlg.mode() == "remux":
                pd, cb = self._progress("Lossless remux (stream copy)")
                try:
                    render.run_remux(self.info, out, cb)
                finally:
                    pd.close()
            else:
                # Only the heading comes from the view; the horizon comes from the
                # project's level setting (View ▸ Set level).
                yaw = self.current_view()[0].yaw if dlg.use_view.isChecked() else 0.0
                view = View(yaw, 0.0, 0.0, 360.0)
                start, end = (self.mark_in, self.mark_out) if (has_marks and dlg.marks_only.isChecked()) else (0.0, None)
                clip = render.full_equirect_clip(self.info, view, start, end)
                w = dlg.equi.currentData()
                rdr = render.new_renderer()
                pd, cb = self._progress("Rendering 360° video")
                try:
                    job = render.ClipJob(clip, out, w, w // 2, dlg.enc.encoder(), dlg.enc.quality(), True,
                                         level=self.project.level, hwaccel=self.hw,
                                         prores_profile=dlg.enc.prores_profile())
                    render.render_clip(self.info, job, cb, rdr)
                finally:
                    pd.close()
        except render.Cancelled:
            self.statusBar().showMessage("Export cancelled.", 5000)
            return
        except Exception as e:
            traceback.print_exc()
            self._error("Export failed", str(e))
            return
        finally:
            if rdr:
                rdr.close()
            self._end_export()
        QMessageBox.information(self, "Export finished", f"Wrote:\n{out}")

    # ================================================================== misc
    def _error(self, title: str, msg: str):
        QMessageBox.critical(self, title, msg)

    def _help(self):
        QMessageBox.information(self, "Keyboard & mouse", """<b>Viewer</b><br>
Drag: look around · Wheel: zoom · Shift+drag or right-drag: roll · Double-click: centre on that point<br>
Tab: 360° overview (click to aim) · R: reset view · L: roll 0 · = / −: zoom<br>
H: set level from the current view (pans then turn around true vertical, even with a tilted mount)<br><br>
<b>Playback</b><br>
Space: play/pause · ←/→: frame · Shift+←/→: 1 s · Ctrl+←/→: 10 s · Home/End<br><br>
<b>Editing</b><br>
I / O: mark in/out · C: add clip from marks · Shift+Del: delete clip<br>
K: set keyframe from the current view · Del: delete keyframe · [ / ]: previous/next keyframe · Esc: discard view change<br><br>
<b>Timeline</b><br>
Click/drag: scrub · Drag clip edges: trim · Drag diamonds: move keyframes · Wheel: scroll · Ctrl+wheel: zoom ·
Double-click ruler: fit""")
