"""Offline rendering: clips and full-length 360° exports, plus lossless remux.

Frames are decoded by ffmpeg, reprojected on the GPU (same shader as the
preview, so what you see is what you get), read back as NV12 and piped into a
second ffmpeg that encodes the video and stream-copies the source audio.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import media
from .insv import InsvInfo
from .project import Clip, Keyframe, View

# progress(done, total, message) -> False to cancel
ProgressFn = Callable[[int, int, str], bool]


class Cancelled(Exception):
    pass


class OffscreenGL:
    """A GL 3.3 core context on an offscreen surface (needs a Q(Gui)Application)."""

    def __init__(self):
        from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat

        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise RuntimeError("could not create an OpenGL 3.3 context")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(self.ctx.format())
        self.surface.create()
        self.make_current()

    def make_current(self):
        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("could not make the OpenGL context current")
        from OpenGL import GL

        while GL.glGetError() != GL.GL_NO_ERROR:  # drop errors left over by other GL users
            pass

    def done(self):
        self.ctx.doneCurrent()

    def close(self):
        """Release the context and surface (call before the application exits)."""
        if self.ctx is not None:
            self.ctx.doneCurrent()
            self.ctx.deleteLater()
            self.surface.destroy()
            self.surface.deleteLater()
            self.ctx = None


@dataclass
class ClipJob:
    clip: Clip
    out_path: str
    width: int
    height: int
    encoder: str
    quality: int
    full_res: bool = True
    level: object = None  # 3x3 world->body rotation (Project.level); None = camera frame
    hwaccel: str = "auto"  # decode backend preference (see media.HWACCELS)
    prores_profile: str = "hq"  # only used by the ProRes encoders (see media.PRORES_PROFILES)


def output_size(clip: Clip, width: int, height: int) -> tuple[int, int]:
    if clip.projection == "equirect":
        return width - width % 2, (width // 2) - (width // 2) % 2
    return width - width % 2, height - height % 2


def render_clip(info: InsvInfo, job: ClipJob, progress: ProgressFn, gl: OffscreenGL | None = None) -> None:
    from . import glrender
    from .spherical import inject_spherical

    own_gl = gl is None
    gl = gl or OffscreenGL()
    gl.make_current()
    clip = job.clip
    w, h = output_size(clip, job.width, job.height)
    fps = info.fps
    start_idx = info.time_to_frame(clip.start)
    n = max(1, min(info.nb_frames - start_idx, int(round(clip.duration * fps))))
    lens_px = info.lens_size if job.full_res else max(512, info.lens_size // 2)
    hw = media.detect_hwaccel(info, job.hwaccel)
    limit = media.max_frame_size(job.encoder)
    if limit and max(w, h) > limit:
        raise ValueError(f"{media.ENCODERS.get(job.encoder, job.encoder)} can't encode {w}×{h} "
                         f"(max {limit} px); choose an HEVC encoder or a smaller size.")

    renderer = glrender.SphereRenderer()
    glsl, lenses = glrender.lens_setup(info)
    renderer.configure(info, glsl, merge_uniforms(lenses))
    renderer.set_mipmaps(True)
    out = glrender.FrameOutput(w, h, media.output_pix_fmt(job.encoder, job.prores_profile))

    tmp_path = _tmp_name(job.out_path, ".part" + (os.path.splitext(job.out_path)[1] or ".mp4"))
    audio_path = None
    if info.has_audio:
        audio_path = _tmp_name(job.out_path, ".audio.m4a")
        try:
            media.extract_audio(info.path, info.frame_to_time(start_idx), float(n / fps), audio_path)
        except subprocess.CalledProcessError:
            audio_path = None  # e.g. no audio in this range; export silently without
    enc_cmd = media.encode_command(tmp_path, w, h, fps, job.encoder, job.quality, audio=audio_path, faststart=True,
                                   prores_profile=job.prores_profile)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    writer = _PipeWriter(enc)
    reader = media.FrameReader(info, start_idx, lens_px, hw, frames=n)
    done = 0
    try:
        t0 = time.monotonic()
        while done < n:
            try:
                frame = reader.get(timeout=60)
            except queue.Empty:
                raise RuntimeError("decoder stalled")
            if frame is None:
                break
            # The progress callback may run the GUI event loop, and the preview
            # widget makes its own context current when it repaints.
            gl.make_current()
            renderer.upload(frame.lens_px, frame.data)
            t = info.frame_to_time(frame.index)
            view = clip.view_at(t)
            fov = 360.0 if clip.projection == "equirect" else view.fov
            m = view.matrix() if job.level is None else job.level @ view.matrix()
            writer.put(bytes(out.render(renderer, m, fov, clip.projection)))
            done += 1
            el = time.monotonic() - t0
            if not progress(done, n, f"{done}/{n} frames · {done / max(el, 1e-6):.1f} fps"):
                raise Cancelled()
        if done == 0:
            raise RuntimeError("decoder produced no frames" + (f": {reader.error}" if reader.error else ""))
        writer.close()
        err = enc.stderr.read().decode(errors="replace").strip()
        if enc.wait() != 0 or writer.error:
            detail = writer.error or (err.splitlines()[-1] if err else f"exit code {enc.returncode}")
            raise RuntimeError(f"encoder failed: {detail}")
        if clip.projection == "equirect":
            progress(done, n, "Writing 360° metadata…")
            inject_spherical(tmp_path)
        os.replace(tmp_path, job.out_path)
    except BaseException:
        writer.abort()
        enc.kill()
        enc.wait()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    finally:
        reader.close()
        if audio_path and os.path.exists(audio_path):
            os.unlink(audio_path)
        gl.make_current()
        out.delete()
        renderer.delete()
        if own_gl:
            gl.close()


def full_equirect_clip(info: InsvInfo, view: View, start: float = 0.0, end: float | None = None) -> Clip:
    """A clip spanning the file (or a range) rendered as a 360° video.

    `view` sets which way is "forward" and levels the horizon (yaw/pitch/roll).
    """
    end = info.duration if end is None else end
    v = view.copy()
    v.fov = 360.0
    return Clip(name="360", start=start, end=end, keyframes=[Keyframe(start, v, "hold")], projection="equirect")


def merge_uniforms(lenses) -> dict:
    """Combine per-lens uniform dicts into one name->value mapping."""
    if isinstance(lenses, dict):
        return lenses
    merged: dict = {}
    for i, lens in enumerate(lenses):
        for k, v in lens.uniforms().items():
            merged[k.replace("{i}", str(i))] = v
    return merged


def _tmp_name(path: str, suffix: str = ".part.mp4") -> str:
    d, b = os.path.split(path)
    return os.path.join(d, f".{b}{suffix}")


class _PipeWriter:
    """Feeds the encoder's stdin from a thread so GL rendering never waits on it."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        self.error = ""
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while True:
                b = self.q.get()
                if b is None:
                    break
                self.proc.stdin.write(b)
        except (BrokenPipeError, OSError) as e:
            self.error = f"encoder pipe closed ({e})"
        finally:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def put(self, b: bytes):
        while True:
            if self.error:
                raise RuntimeError(self.error)
            try:
                self.q.put(b, timeout=0.5)
                return
            except queue.Full:
                if not self.t.is_alive():
                    raise RuntimeError(self.error or "encoder stopped")

    def close(self):
        self.q.put(None)
        self.t.join()

    def abort(self):
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass


def run_remux(info: InsvInfo, out_path: str, progress: ProgressFn) -> None:
    """Lossless stream-copy of the .insv into a standard MP4."""
    tmp = _tmp_name(out_path)
    cmd = media.remux_command(info, tmp)
    cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    total_ms = int(info.duration * 1000)
    try:
        for line in proc.stdout:
            m = re.match(r"out_time_us=(\d+)", line)
            if m:
                done_ms = int(m.group(1)) // 1000
                if not progress(min(done_ms, total_ms), total_ms, "Copying streams…"):
                    raise Cancelled()
        err = proc.stderr.read().strip()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.splitlines()[-1] if err else proc.returncode}")
        os.replace(tmp, out_path)
    except BaseException:
        proc.kill()
        proc.wait()
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
