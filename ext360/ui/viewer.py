"""Interactive 360° viewer: drag to look around, wheel to zoom, shift-drag to roll.

Frames are reprojected by the Vulkan renderer (vkrender) and drawn as an image,
so the widget itself needs no OpenGL.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .. import vkrender
from ..project import FOV_LIMITS, View


class Viewer(QWidget):
    viewEdited = Signal(object)  # View, emitted while the user drags/zooms
    errorOccurred = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.renderer: vkrender.Renderer | None = None
        self.render_error = ""
        self.info = None
        self.view = View()
        self.projection = "rectilinear"
        self.aspect = 16 / 9
        self.overview = False
        self.level = np.eye(3)  # world (levelled) -> camera body rotation
        self.hud_lines: list[str] = []
        self.badge = ""
        self._drag = None
        self._frame_serial = 0
        self._image_key = None
        self._image: QImage | None = None
        self._image_bytes = b""

    # ------------------------------------------------------------------ API
    def _ensure_renderer(self) -> bool:
        if self.renderer is None and not self.render_error:
            try:
                self.renderer = vkrender.Renderer()
            except Exception as e:  # no Vulkan driver/device: say so instead of crashing
                self.render_error = (f"Vulkan is needed for the preview but isn't usable here ({e}). "
                                     "Install your GPU's Vulkan driver.")
                self.errorOccurred.emit(self.render_error)
        return self.renderer is not None

    def set_source(self, info) -> None:
        self.info = info
        if self._ensure_renderer():
            try:
                self.renderer.configure(info)
            except Exception as e:
                self.errorOccurred.emit(str(e))
        self._image = None
        self.update()

    def show_frame(self, frame) -> None:
        if self.renderer is None:
            return
        self.renderer.upload(frame.lens_px, frame.data)
        self._frame_serial += 1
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

    def grab_view(self) -> QImage:
        """The widget as it would appear on screen (for tests and screenshots)."""
        return self.grab().toImage()

    # ------------------------------------------------------------------ painting
    def _frame_rect(self) -> tuple[int, int, int, int]:
        """Letterboxed picture (x, y, w, h) in device pixels matching the output aspect."""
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

    def _current_image(self, w: int, h: int) -> QImage | None:
        r = self.renderer
        if r is None or not r.has_frame:
            return None
        if self.overview:
            key = ("overview", self.level.tobytes(), w, h, self._frame_serial)
        else:
            v = self.view
            key = (v.yaw, v.pitch, v.roll, v.fov, self.projection, self.level.tobytes(), w, h, self._frame_serial)
        if key != self._image_key:
            try:
                if self.overview:
                    buf = r.render(self.level, 360.0, "equirect", w, h, "rgba", supersample=1)
                else:
                    n = min(2, vkrender.supersampling(self.projection, self.view.fov, w, r.lens_px))
                    buf = r.render(self.level @ self.view.matrix(), self.view.fov, self.projection, w, h, "rgba",
                                   supersample=n)
            except Exception as e:
                self.render_error = str(e)
                self.errorOccurred.emit(str(e))
                return None
            self._image_bytes = bytes(buf)
            self._image = QImage(self._image_bytes, w, h, w * 4, QImage.Format.Format_RGBA8888)
            self._image.setDevicePixelRatio(self.devicePixelRatioF())
            self._image_key = key
        return self._image

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 18, 20))
        dpr = self.devicePixelRatioF()
        x, y, w, h = self._frame_rect()
        img = self._current_image(w, h)
        if img is not None:
            p.drawImage(QPointF(x / dpr, y / dpr), img)
        self._paint_hud(p)
        p.end()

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
            msg = ("Open an Insta360 .insv file (File ▸ Open, or drag it here)" if self.info is None else
                   self.render_error or "Loading…")
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, msg)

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
