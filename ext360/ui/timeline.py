"""Timeline: ruler, playhead, in/out marks, clips and the selected clip's keyframes."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

RULER_H = 24
CLIP_Y = RULER_H + 6
CLIP_H = 34
KEY_Y = CLIP_Y + CLIP_H + 6
KEY_H = 16
EDGE_PX = 6

CLIP_COLORS = [QColor(70, 130, 220), QColor(70, 170, 120), QColor(200, 140, 60), QColor(170, 90, 190),
               QColor(60, 160, 170), QColor(200, 90, 90)]


def fmt_time(t: float, frac: bool = True) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if frac:
        return f"{int(h)}:{int(m):02d}:{s:06.3f}" if h else f"{int(m)}:{s:06.3f}"
    return f"{int(h)}:{int(m):02d}:{int(s):02d}" if h else f"{int(m)}:{int(s):02d}"


class Timeline(QWidget):
    seekRequested = Signal(float, bool)  # time, final (False while scrubbing)
    clipSelected = Signal(object)  # clip id or None
    clipEdited = Signal(str)  # clip id after a trim drag
    keyframeMoved = Signal(str, int, float)  # clip id, keyframe index, new time
    keyframeClicked = Signal(str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(KEY_Y + KEY_H + 10)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.duration = 0.0
        self.fps = 30.0
        self.clips = []
        self.selected_id: str | None = None
        self.selected_key: int | None = None
        self.playhead = 0.0
        self.mark_in: float | None = None
        self.mark_out: float | None = None
        self.v0 = 0.0
        self.v1 = 1.0
        self._drag = None

    # ------------------------------------------------------------------ model
    def set_source(self, duration: float, fps: float) -> None:
        self.duration = max(duration, 1e-3)
        self.fps = fps
        self.v0, self.v1 = 0.0, self.duration
        self.update()

    def set_clips(self, clips, selected_id=None) -> None:
        self.clips = clips
        self.selected_id = selected_id
        self.update()

    def set_playhead(self, t: float) -> None:
        self.playhead = t
        # Keep the playhead visible when zoomed in.
        span = self.v1 - self.v0
        if t < self.v0 or t > self.v1:
            self.v0 = max(0.0, min(t - span * 0.1, self.duration - span))
            self.v1 = self.v0 + span
        self.update()

    def set_marks(self, mark_in, mark_out) -> None:
        self.mark_in, self.mark_out = mark_in, mark_out
        self.update()

    def zoom_fit(self) -> None:
        self.v0, self.v1 = 0.0, self.duration
        self.update()

    # ------------------------------------------------------------------ geometry
    def x_of(self, t: float) -> float:
        return (t - self.v0) / max(self.v1 - self.v0, 1e-9) * self.width()

    def t_of(self, x: float) -> float:
        t = self.v0 + x / max(self.width(), 1) * (self.v1 - self.v0)
        return min(max(t, 0.0), self.duration)

    def _selected(self):
        return next((c for c in self.clips if c.id == self.selected_id), None)

    def _hit(self, pos: QPointF):
        x, y = pos.x(), pos.y()
        sel = self._selected()
        if sel and KEY_Y - 2 <= y <= KEY_Y + KEY_H + 2:
            for i, k in enumerate(sel.keyframes):
                if abs(self.x_of(k.t) - x) <= 7:
                    return ("key", sel, i)
        if CLIP_Y <= y <= CLIP_Y + CLIP_H:
            # Prefer the selected clip's edges, then any clip.
            ordered = ([sel] if sel else []) + [c for c in self.clips if c is not sel]
            for c in ordered:
                xs, xe = self.x_of(c.start), self.x_of(c.end)
                if abs(x - xs) <= EDGE_PX:
                    return ("start", c, None)
                if abs(x - xe) <= EDGE_PX:
                    return ("end", c, None)
            for c in reversed(self.clips):
                if self.x_of(c.start) <= x <= self.x_of(c.end):
                    return ("clip", c, None)
        return ("seek", None, None)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        p.fillRect(QRectF(0, 0, W, RULER_H), pal.alternateBase())
        if self.duration <= 0:
            return
        text_col = pal.text().color()
        # Ruler ticks: pick a step giving ~90 px between labels.
        span = self.v1 - self.v0
        steps = [1 / self.fps, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600]
        step = next((s for s in steps if s / span * W >= 90), steps[-1])
        font = QFont()
        font.setPointSizeF(8)
        p.setFont(font)
        t = math.floor(self.v0 / step) * step
        p.setPen(QPen(text_col, 1))
        while t <= self.v1 + step:
            x = self.x_of(t)
            p.drawLine(QPointF(x, RULER_H - 8), QPointF(x, RULER_H))
            p.drawText(QPointF(x + 3, RULER_H - 10), fmt_time(t, frac=step < 1))
            for j in range(1, 5):
                xm = self.x_of(t + step * j / 5)
                p.drawLine(QPointF(xm, RULER_H - 3), QPointF(xm, RULER_H))
            t += step
        # In/out marks.
        if self.mark_in is not None or self.mark_out is not None:
            a = self.mark_in if self.mark_in is not None else 0.0
            b = self.mark_out if self.mark_out is not None else self.duration
            if b > a:
                p.fillRect(QRectF(self.x_of(a), RULER_H, self.x_of(b) - self.x_of(a), H - RULER_H), QColor(255, 210, 0, 40))
            p.setPen(QPen(QColor(240, 190, 0), 2))
            for m in (self.mark_in, self.mark_out):
                if m is not None:
                    p.drawLine(QPointF(self.x_of(m), RULER_H), QPointF(self.x_of(m), H))
        # Clips.
        for i, c in enumerate(self.clips):
            xs, xe = self.x_of(c.start), self.x_of(c.end)
            if xe < 0 or xs > W:
                continue
            col = CLIP_COLORS[i % len(CLIP_COLORS)]
            r = QRectF(xs, CLIP_Y, max(2.0, xe - xs), CLIP_H)
            path = QPainterPath()
            path.addRoundedRect(r, 4, 4)
            p.fillPath(path, col.darker(130) if c.id != self.selected_id else col)
            if c.id == self.selected_id:
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.drawPath(path)
            p.setPen(QColor(255, 255, 255))
            p.save()
            p.setClipRect(r.adjusted(4, 0, -4, 0))
            label = c.name + ("  · 360°" if c.projection == "equirect" else "")
            p.drawText(r.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)
            p.restore()
            # Small ticks for keyframes of every clip.
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            for k in c.keyframes:
                xk = self.x_of(k.t)
                p.drawLine(QPointF(xk, CLIP_Y + CLIP_H - 6), QPointF(xk, CLIP_Y + CLIP_H))
        # Keyframes of the selected clip, with transition segments between them.
        sel = self._selected()
        if sel:
            cy = KEY_Y + KEY_H / 2
            for a, b in zip(sel.keyframes, sel.keyframes[1:]):
                pen = QPen(QColor(255, 170, 60), 2, Qt.PenStyle.DashLine if a.ease == "hold" else Qt.PenStyle.SolidLine)
                p.setPen(pen)
                p.drawLine(QPointF(self.x_of(a.t), cy), QPointF(self.x_of(b.t), cy))
            for i, k in enumerate(sel.keyframes):
                xk = self.x_of(k.t)
                poly = QPolygonF([QPointF(xk, cy - 7), QPointF(xk + 7, cy), QPointF(xk, cy + 7), QPointF(xk - 7, cy)])
                p.setPen(QPen(QColor(40, 20, 0), 1))
                p.setBrush(QColor(255, 230, 120) if i == self.selected_key else QColor(255, 170, 60))
                p.drawPolygon(poly)
            p.setBrush(Qt.BrushStyle.NoBrush)
        # Playhead.
        xp = self.x_of(self.playhead)
        p.setPen(QPen(QColor(230, 50, 50), 2))
        p.drawLine(QPointF(xp, 0), QPointF(xp, H))
        p.setBrush(QColor(230, 50, 50))
        p.drawPolygon(QPolygonF([QPointF(xp - 6, 0), QPointF(xp + 6, 0), QPointF(xp, 8)]))
        p.end()

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton or self.duration <= 0:
            return
        kind, clip, idx = self._hit(e.position())
        t = self.t_of(e.position().x())
        if kind == "key":
            self.selected_key = idx
            self._drag = ("key", clip, idx)
            self.keyframeClicked.emit(clip.id, idx)
        elif kind in ("start", "end"):
            if clip.id != self.selected_id:
                self.selected_id = clip.id
                self.clipSelected.emit(clip.id)
            self._drag = (kind, clip, None)
        elif kind == "clip":
            if clip.id != self.selected_id:
                self.selected_id = clip.id
                self.selected_key = None
                self.clipSelected.emit(clip.id)
            self._drag = ("seek", None, None)
            self.seekRequested.emit(t, False)
        else:
            self._drag = ("seek", None, None)
            self.seekRequested.emit(t, False)
        self.update()

    def mouseMoveEvent(self, e):
        t = self.t_of(e.position().x())
        if not self._drag:
            kind, _, _ = self._hit(e.position())
            self.setCursor(Qt.CursorShape.SizeHorCursor if kind in ("start", "end") else
                           Qt.CursorShape.PointingHandCursor if kind == "key" else Qt.CursorShape.ArrowCursor)
            return
        kind, clip, idx = self._drag
        snap = lambda v: round(v * self.fps) / self.fps
        if kind == "seek":
            self.seekRequested.emit(t, False)
        elif kind == "start":
            clip.start = snap(min(t, clip.end - 1 / self.fps))
            clip.clamp_keyframes()
            self.clipEdited.emit(clip.id)
        elif kind == "end":
            clip.end = snap(max(t, clip.start + 1 / self.fps))
            clip.clamp_keyframes()
            self.clipEdited.emit(clip.id)
        elif kind == "key":
            nt = snap(min(max(t, clip.start), clip.end))
            self.keyframeMoved.emit(clip.id, idx, nt)
            # Index may change when keyframes reorder.
            k = min(clip.keyframes, key=lambda k: abs(k.t - nt))
            idx = clip.keyframes.index(k)
            self.selected_key = idx
            self._drag = ("key", clip, idx)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag and self._drag[0] == "seek":
            self.seekRequested.emit(self.t_of(e.position().x()), True)
        self._drag = None

    def wheelEvent(self, e):
        if self.duration <= 0:
            return
        delta = e.angleDelta().y() / 120.0
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            # Zoom around the cursor.
            tc = self.t_of(e.position().x())
            span = (self.v1 - self.v0) * (0.8 ** delta)
            span = min(max(span, 20 / self.fps), self.duration)
            frac = e.position().x() / max(self.width(), 1)
            self.v0 = min(max(0.0, tc - frac * span), self.duration - span)
            self.v1 = self.v0 + span
        else:
            span = self.v1 - self.v0
            shift = -delta * span * 0.1 + e.angleDelta().x() / 120.0 * span * 0.1
            self.v0 = min(max(0.0, self.v0 + shift), self.duration - span)
            self.v1 = self.v0 + span
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.position().y() < RULER_H:
            self.zoom_fit()
