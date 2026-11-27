"""Interactive 360° viewer: drag to look around, wheel to zoom, shift-drag to roll."""

from __future__ import annotations

import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..glrender import SphereRenderer, lens_setup
from ..project import FOV_LIMITS, View
from ..render import merge_uniforms


class Viewer(QOpenGLWidget):
    viewEdited = Signal(object)  # View, emitted while the user drags/zooms
    errorOccurred = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.renderer: SphereRenderer | None = None
        self.info = None
        self._pending_config = False
        self._pending_frame = None
        self.view = View()
        self.projection = "rectilinear"
        self.aspect = 16 / 9
        self.overview = False
        self.level = np.eye(3)  # world (levelled) -> camera body rotation
        self.hud_lines: list[str] = []
        self.badge = ""
        self._drag = None

    # ------------------------------------------------------------------ API
    def set_source(self, info) -> None:
        self.info = info
        self._pending_config = True
        self._pending_frame = None
        self.update()

    def show_frame(self, frame) -> None:
        self._pending_frame = frame
        self.update()

    def set_view(self, view: View, projection: str | None = None) -> None:
        self.view = view.copy()
        if projection:
            self.projection = projection
        self.update()

    def set_aspect(self, aspect: float) -> None:
        self.aspect = aspect
        self.update()

    def set_level(self, level) -> None:
        self.level = np.asarray(level, dtype=float)
        self.update()

    def set_overview(self, on: bool) -> None:
        self.overview = on
        self.update()

    # ------------------------------------------------------------------ GL
    def initializeGL(self) -> None:
        self.renderer = SphereRenderer()

    def _frame_rect(self) -> tuple[int, int, int, int]:
        """Letterboxed viewport (x, y, w, h) in device pixels matching the output aspect."""
        dpr = self.devicePixelRatioF()
        W, H = int(self.width() * dpr), int(self.height() * dpr)
        aspect = 2.0 if (self.overview or self.projection == "equirect") else self.aspect
        if W / max(H, 1) > aspect:
            h = H
            w = int(h * aspect)
        else:
            w = W
            h = int(w / aspect)
        return (W - w) // 2, (H - h) // 2, max(w, 1), max(h, 1)

    def paintGL(self) -> None:
        # GL drawing happens inside QPainter's native-painting bracket so the HUD
        # can be painted on top with QPainter afterwards.
        p = QPainter(self)
        p.beginNativePainting()
        try:
            self._paint_gl()
        finally:
            p.endNativePainting()
        self._paint_hud(p)
        p.end()

    def _paint_gl(self) -> None:
        while GL.glGetError() != GL.GL_NO_ERROR:  # ignore errors left by Qt's own GL use
            pass
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        GL.glClearColor(0.07, 0.07, 0.08, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        r = self.renderer
        if r is None:
            return
        try:
            if self._pending_config and self.info is not None:
                glsl, lenses = lens_setup(self.info)
                r.configure(self.info, glsl, merge_uniforms(lenses))
                self._pending_config = False
            if self._pending_frame is not None and r.prog:
                f = self._pending_frame
                self._pending_frame = None
                r.upload(f.lens_px, f.data)
        except Exception as e:  # shader/lens problems should not kill the UI
            self._pending_config = False
            self.errorOccurred.emit(str(e))
            return
        if r.has_frame and r.prog:
            x, y, w, h = self._frame_rect()
            GL.glViewport(x, y, w, h)
            if self.overview:
                r.draw(self.level, 360.0, "equirect", w, h)
            else:
                r.draw(self.level @ self.view.matrix(), self.view.fov, self.projection, w, h)
            GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))

    def _paint_hud(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dpr = self.devicePixelRatioF()
        x, y, w, h = (v / dpr for v in self._frame_rect())
        if self.overview and self.renderer and self.renderer.has_frame:
            # Mark where the current view is pointing.
            d = self.view.matrix() @ np.array([0.0, 0.0, 1.0])
            lon = math.atan2(d[0], d[2])
            lat = math.asin(max(-1.0, min(1.0, d[1])))
            cx = x + (lon / math.pi * 0.5 + 0.5) * w
            cy = y + (0.5 - lat / math.pi) * h
            p.setPen(QPen(QColor(255, 80, 60), 2))
            p.drawEllipse(QPointF(cx, cy), 9, 9)
            p.drawLine(QPointF(cx - 15, cy), QPointF(cx + 15, cy))
            p.drawLine(QPointF(cx, cy - 15), QPointF(cx, cy + 15))
        font = QFont()
        font.setPointSizeF(9.5)
        p.setFont(font)
        lines = list(self.hud_lines)
        if lines:
            fm = p.fontMetrics()
            bw = max(fm.horizontalAdvance(s) for s in lines) + 16
            bh = fm.height() * len(lines) + 10
            p.fillRect(QRectF(x + 8, y + 8, bw, bh), QColor(0, 0, 0, 140))
            p.setPen(QColor(235, 235, 235))
            for i, s in enumerate(lines):
                p.drawText(QPointF(x + 16, y + 8 + 5 + fm.ascent() + i * fm.height()), s)
        if self.badge:
            fm = p.fontMetrics()
            bw = fm.horizontalAdvance(self.badge) + 16
            p.fillRect(QRectF(x + w - bw - 8, y + 8, bw, fm.height() + 8), QColor(200, 120, 0, 200))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QPointF(x + w - bw, y + 12 + fm.ascent()), self.badge)
        if not (self.renderer and self.renderer.has_frame):
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Open an Insta360 .insv file (File ▸ Open, or drag it here)" if self.info is None else "Loading…")

    # ------------------------------------------------------------------ interaction
    def _limits(self):
        return FOV_LIMITS.get(self.projection, (10.0, 160.0))

    def direction_at(self, pos: QPointF) -> np.ndarray | None:
        """Body-frame direction under a widget position (None outside the picture)."""
        dpr = self.devicePixelRatioF()
        x, y, w, h = (v / dpr for v in self._frame_rect())
        u = (pos.x() - x) / w * 2 - 1
        v = 1 - (pos.y() - y) / h * 2
        if abs(u) > 1 or abs(v) > 1:
            return None
        if self.overview or self.projection == "equirect":
            lon, lat = u * math.pi, v * math.pi / 2
            d = np.array([math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)])
            return d if self.overview else self.view.matrix() @ d
        aspect = w / h
        fov = math.radians(self.view.fov)
        if self.projection == "stereographic":
            k = 2 * math.tan(fov / 4)
            q = np.array([u * k, v * k / aspect])
            r = float(np.linalg.norm(q))
            th = 2 * math.atan(r / 2)
            d = np.array([*(math.sin(th) * q / r), math.cos(th)]) if r > 1e-9 else np.array([0, 0, 1.0])
        else:
            t = math.tan(fov / 2)
            d = np.array([u * t, v * t / aspect, 1.0])
            d /= np.linalg.norm(d)
        return self.view.matrix() @ d

    def _aim_at(self, d: np.ndarray) -> None:
        self.view.yaw = math.degrees(math.atan2(d[0], d[2]))
        self.view.pitch = math.degrees(math.asin(max(-1.0, min(1.0, d[1]))))
        self.update()
        self.viewEdited.emit(self.view.copy())

    def mousePressEvent(self, e):
        if e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if self.overview and e.button() == Qt.MouseButton.LeftButton:
                d = self.direction_at(e.position())
                if d is not None:
                    self._aim_at(d)
                return
            roll = e.button() == Qt.MouseButton.RightButton or bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._drag = (e.position(), self.view.copy(), roll)

    def mouseMoveEvent(self, e):
        if not self._drag or self.overview:
            return
        start, v0, roll = self._drag
        dx = e.position().x() - start.x()
        dy = e.position().y() - start.y()
        _, _, w, _ = self._frame_rect()
        w /= self.devicePixelRatioF()
        if roll:
            self.view.roll = v0.roll + dx * 0.25
        else:
            deg_per_px = (v0.fov if self.projection != "equirect" else 180.0) / max(w, 1)
            deg_per_px = min(deg_per_px, 0.5)
            self.view.yaw = v0.yaw - dx * deg_per_px
            self.view.pitch = max(-90.0, min(90.0, v0.pitch + dy * deg_per_px))
        self.update()
        self.viewEdited.emit(self.view.copy())

    def mouseReleaseEvent(self, e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and not self.overview:
            d = self.direction_at(e.position())
            if d is not None:
                self._aim_at(d)

    def wheelEvent(self, e):
        if self.overview or self.projection == "equirect":
            return
        steps = e.angleDelta().y() / 120.0
        lo, hi = self._limits()
        self.view.fov = max(lo, min(hi, self.view.fov * (0.92 ** steps)))
        self.update()
        self.viewEdited.emit(self.view.copy())
