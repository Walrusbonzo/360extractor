"""Entry point.

  python -m ext360 [video.insv | project.e360]          open the editor
  python -m ext360 info video.insv                       show camera/stream info
  python -m ext360 remux video.insv out.mp4              lossless MP4 (stream copy)
  python -m ext360 equirect video.insv out.mp4 [...]     360° equirectangular MP4 for VLC/YouTube
  python -m ext360 export project.e360 [--out DIR]       render a project's clips
"""

from __future__ import annotations

import argparse
import os
import sys


def _gl_format():
    from PySide6.QtGui import QSurfaceFormat

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


def _console_progress(label: str):
    import time

    t0 = time.monotonic()

    def cb(done, total, msg):
        pct = 100.0 * done / max(total, 1)
        el = time.monotonic() - t0
        eta = el / max(done, 1) * (total - done)
        sys.stderr.write(f"\r{label}: {pct:5.1f}%  {msg}  ETA {int(eta // 60)}:{int(eta % 60):02d}   ")
        sys.stderr.flush()
        if done >= total:
            sys.stderr.write("\n")
        return True

    return cb


def cmd_info(a):
    from . import media
    from .insv import probe

    i = probe(a.video)
    print(i.describe())
    print(f"layout: {i.layout}, frames: {i.nb_frames}, audio: {i.has_audio}, serial: {i.serial or '?'}")
    works = [hw for hw in media.AUTO_ORDER if media.hwaccel_works(i, hw)]
    print(f"GPU decoding: {', '.join(works) or 'none'} (auto picks {media.detect_hwaccel(i, a.hwaccel)})")
    print(f"encoders: {', '.join(media.available_encoders())}")
    for f, s in sorted(i.calibration.items()):
        print(f"calibration[{f}]: {s[:100]}{'…' if len(s) > 100 else ''}")


def cmd_remux(a):
    from .insv import probe
    from .render import run_remux

    run_remux(probe(a.video), a.out, _console_progress("remux"))
    print(a.out)


def cmd_equirect(a):
    from PySide6.QtGui import QGuiApplication

    from . import media
    from .insv import probe
    from .project import View
    from .render import ClipJob, full_equirect_clip, render_clip

    _gl_format()
    app = QGuiApplication(sys.argv[:1])  # noqa: F841 (needed for the GL context)
    info = probe(a.video)
    clip = full_equirect_clip(info, View(a.yaw, a.pitch, a.roll, 360.0), a.start, a.end)
    hw = media.detect_hwaccel(info, a.hwaccel)
    enc = a.encoder or media.default_encoder(hw)
    out = media.with_container_ext(a.out, enc)
    if out != a.out:
        print(f"note: {enc} output goes in a {media.container_ext(enc)} file; saving as {out}", file=sys.stderr)
    print(f"decode: {media.HW_SHORT[hw]}, encode: {media.ENCODERS[enc]}", file=sys.stderr)
    job = ClipJob(clip, out, a.width, a.width // 2, enc, a.quality, hwaccel=hw, prores_profile=a.prores_profile)
    render_clip(info, job, _console_progress("360°"))
    print(out)


def cmd_export(a):
    import re

    from PySide6.QtGui import QGuiApplication

    from . import media
    from .insv import probe
    from .project import Project
    from .render import ClipJob, OffscreenGL, render_clip

    _gl_format()
    app = QGuiApplication(sys.argv[:1])  # noqa: F841
    proj = Project.load(a.project)
    info = probe(proj.source)
    s = proj.export
    out_dir = a.out or s.out_dir or os.path.dirname(proj.source)
    os.makedirs(out_dir, exist_ok=True)
    hw = media.detect_hwaccel(info, a.hwaccel)
    enc = a.encoder or s.encoder
    if enc not in media.ENCODERS or not media.encoder_works(enc):
        enc = media.default_encoder(hw)
    print(f"decode: {media.HW_SHORT[hw]}, encode: {media.ENCODERS[enc]}", file=sys.stderr)
    stem = os.path.splitext(os.path.basename(proj.source))[0]
    gl = OffscreenGL()
    for clip in proj.clips:
        if a.clip and clip.name not in a.clip:
            continue
        safe = re.sub(r"[^\w\-. ]+", "_", clip.name).strip() or clip.id
        out = os.path.join(out_dir, f"{stem}_{safe}{media.container_ext(enc)}")
        w, h = (a.equirect_width, a.equirect_width // 2) if clip.projection == "equirect" else (s.width, s.height)
        job = ClipJob(clip, out, w, h, enc, s.quality, s.full_res_decode, level=proj.level, hwaccel=hw,
                      prores_profile=a.prores_profile or s.prores_profile)
        render_clip(info, job, _console_progress(clip.name), gl)
        print(out)
    gl.close()


def cmd_gui(path: str | None):
    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    _gl_format()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("360 Extractor")
    app.setOrganizationName("ext360")
    app.setDesktopFileName("ext360")
    win = MainWindow()
    win.show()
    if path:
        if path.lower().endswith((".e360", ".json")):
            win.open_project(path)
        else:
            win.open_video(path)
    return app.exec()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("info", "remux", "equirect", "export", "-h", "--help"):
        return cmd_gui(argv[0] if argv else None)
    p = argparse.ArgumentParser(prog="ext360", description="Insta360 .insv clip extractor / reframer")
    sub = p.add_subparsers(dest="cmd", required=True)
    hw_choices = ["auto", "cuda", "vaapi", "vulkan", "none"]
    from . import media as _media

    enc_choices = list(_media.ENCODERS)
    prores_choices = list(_media.PRORES_PROFILES)
    s = sub.add_parser("info", help="show camera, stream and GPU acceleration information")
    s.add_argument("video")
    s.add_argument("--hwaccel", choices=hw_choices, default="auto")
    s.set_defaults(fn=cmd_info)
    s = sub.add_parser("remux", help="lossless MP4: stream-copy both lens tracks and audio, no re-encode")
    s.add_argument("video")
    s.add_argument("out")
    s.set_defaults(fn=cmd_remux)
    s = sub.add_parser("equirect", help="stitched 360° MP4 with spherical metadata (video re-encoded, audio copied)")
    s.add_argument("video")
    s.add_argument("out")
    s.add_argument("--width", type=int, default=5760, help="output width (height = width/2), default 5760")
    s.add_argument("--yaw", type=float, default=0.0)
    s.add_argument("--pitch", type=float, default=0.0)
    s.add_argument("--roll", type=float, default=0.0)
    s.add_argument("--start", type=float, default=0.0)
    s.add_argument("--end", type=float, default=None)
    s.add_argument("--encoder", choices=enc_choices, help="default: best GPU HEVC encoder matching --hwaccel")
    s.add_argument("--hwaccel", choices=hw_choices, default="auto", help="GPU decode backend (default auto)")
    s.add_argument("--quality", type=int, default=18, help="QP/CRF, lower = better (default 18; not used by ProRes)")
    s.add_argument("--prores-profile", choices=prores_choices, default="hq",
                   help="ProRes flavour when --encoder is prores_ks or prores_ks_vulkan (default hq); output is .mov")
    s.set_defaults(fn=cmd_equirect)
    s = sub.add_parser("export", help="render the clips of a saved project")
    s.add_argument("project")
    s.add_argument("--out", help="output folder (default: the project's export folder)")
    s.add_argument("--clip", action="append", help="only export clips with this name (repeatable)")
    s.add_argument("--equirect-width", type=int, default=5760)
    s.add_argument("--encoder", choices=enc_choices, help="override the project's encoder")
    s.add_argument("--hwaccel", choices=hw_choices, default="auto", help="GPU decode backend (default auto)")
    s.add_argument("--prores-profile", choices=prores_choices, help="override the project's ProRes profile")
    s.set_defaults(fn=cmd_export)
    a = p.parse_args(argv)
    try:
        return a.fn(a) or 0
    except (ValueError, RuntimeError, OSError) as e:
        print(f"\next360: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
