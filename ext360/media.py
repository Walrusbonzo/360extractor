"""ffmpeg plumbing: hardware detection, frame decoding to pipes, encoding, audio.

Video is always decoded into one *side-by-side* NV12 frame of size (2*S) x S,
lens 0 on the left and lens 1 on the right, where S is the per-lens size the
caller asks for (full resolution for export, smaller for interactive preview).
"""

from __future__ import annotations

import fcntl
import glob
import os
import queue
import shutil
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction

from .insv import InsvInfo

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
_F_SETPIPE_SZ = 1031

_hw_cache: dict[tuple, bool] = {}
_enc_cache: dict[str, bool] = {}


def render_node() -> str | None:
    nodes = sorted(glob.glob("/dev/dri/renderD*"))
    return nodes[0] if nodes else None


def _run_ok(args: list[str], timeout: float = 30) -> bool:
    try:
        r = subprocess.run(args, capture_output=True, timeout=timeout)
        return r.returncode == 0 and b"rror" not in r.stderr
    except (subprocess.TimeoutExpired, OSError):
        return False


# Hardware decode backends, in the order "auto" tries them.
HWACCELS = {
    "auto": "Auto (best available)",
    "cuda": "NVIDIA CUDA (NVDEC)",
    "vaapi": "VA-API (AMD / Intel)",
    "vulkan": "Vulkan Video",
    "none": "CPU (software)",
}
AUTO_ORDER = ("cuda", "vaapi", "vulkan")
HW_SHORT = {"cuda": "GPU (CUDA)", "vaapi": "GPU (VA-API)", "vulkan": "GPU (Vulkan)", "none": "CPU"}


def _cuda_device() -> str:
    return os.environ.get("EXT360_CUDA_DEVICE", "0")


def _vulkan_device() -> str:
    return os.environ.get("EXT360_VULKAN_DEVICE", "0")


def hwaccel_present(hw: str) -> bool:
    """Cheap check that a backend could exist on this machine (before trying ffmpeg)."""
    if hw == "cuda":
        return os.path.exists("/dev/nvidiactl")
    if hw == "vaapi":
        return render_node() is not None
    if hw == "vulkan":
        return bool(glob.glob("/usr/share/vulkan/icd.d/*.json") or glob.glob("/etc/vulkan/icd.d/*.json")
                    or os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"))
    return hw == "none"


def hwaccel_works(info: InsvInfo, hw: str) -> bool:
    """Whether this backend decodes this file's streams (tested once per codec/size)."""
    if hw == "none":
        return True
    v = info.video_streams[0]
    key = (hw, v.codec, v.width, v.height, info.layout)
    if key not in _hw_cache:
        ok = False
        if hwaccel_present(hw):
            args = [FFMPEG, "-hide_banner", "-v", "error", *_hw_input_args(hw), "-i", info.path]
            args += _filter_args(info, info.lens_size // 4, hw)
            args += ["-frames:v", "2", "-f", "null", "-"]
            ok = _run_ok(args)
        _hw_cache[key] = ok
    return _hw_cache[key]


def detect_hwaccel(info: InsvInfo, prefer: str = "auto") -> str:
    """Pick the decode backend: the preferred one if it works here, else the first that does.

    The EXT360_HWACCEL environment variable overrides `prefer`.
    """
    prefer = os.environ.get("EXT360_HWACCEL", prefer)
    if prefer == "none":
        return "none"
    order = ([prefer] if prefer in AUTO_ORDER else []) + [h for h in AUTO_ORDER if h != prefer]
    for hw in order:
        if hwaccel_works(info, hw):
            return hw
    return "none"


def _hw_input_args(hw: str) -> list[str]:
    # One named device shared by both lens decoders (the GPU filters need a common device).
    if hw == "vaapi":
        dev = f"vaapi=hw:{render_node()}"
    elif hw == "cuda":
        dev = f"cuda=hw:{_cuda_device()}"
    elif hw == "vulkan":
        dev = f"vulkan=hw:{_vulkan_device()}"
    else:
        return []
    return ["-init_hw_device", dev, "-hwaccel", hw, "-hwaccel_device", "hw", "-hwaccel_output_format", hw]


def _gpu_scale(hw: str, w: int, h: int) -> str:
    # Always run the scaler, even at full size: it also converts 10-bit or
    # full-range variants to plain 8-bit NV12 on the GPU.
    if hw == "vaapi":
        return f"scale_vaapi=w={w}:h={h}:format=nv12"
    if hw == "cuda":
        return f"scale_cuda=w={w}:h={h}:format=nv12:interp_algo=bilinear"
    return f"scale_vulkan=w={w}:h={h}:format=nv12"


def _filter_args(info: InsvInfo, lens_px: int, hw: str) -> list[str]:
    """-filter_complex producing one NV12 side-by-side frame on [out]."""
    s = lens_px
    full = s == info.lens_size
    dl = "hwdownload,format=nv12"
    if hw in AUTO_ORDER:
        if info.layout != "dual_stream":
            fc = f"[0:v:0]{_gpu_scale(hw, 2 * s, s)},{dl}[out]"
        elif hw == "vaapi":
            # VA-API can place both lenses side by side on the GPU: one download per frame.
            sc = f"{_gpu_scale(hw, s, s)}"
            fc = f"[0:v:0]{sc}[a];[0:v:1]{sc}[b];[a][b]hstack_vaapi=inputs=2,{dl}[out]"
        else:
            # No GPU stacking filter for CUDA/Vulkan: download each lens and stack on the CPU.
            sc = f"{_gpu_scale(hw, s, s)},{dl}"
            fc = f"[0:v:0]{sc}[a];[0:v:1]{sc}[b];[a][b]hstack=inputs=2[out]"
    else:
        if info.layout == "dual_stream":
            sc = "" if full else f"scale={s}:{s}:flags=bilinear,"
            fc = f"[0:v:0]{sc}format=nv12[a];[0:v:1]{sc}format=nv12[b];[a][b]hstack=inputs=2[out]"
        else:
            sc = "" if full else f"scale={2 * s}:{s}:flags=bilinear,"
            fc = f"[0:v:0]{sc}format=nv12[out]"
    return ["-filter_complex", fc, "-map", "[out]"]


def decode_command(info: InsvInfo, start: float, lens_px: int, hw: str, frames: int | None = None,
                   accurate: bool = True) -> list[str]:
    """ffmpeg command writing NV12 side-by-side frames to stdout.

    With accurate=False the seek lands on the preceding keyframe (fast, for scrubbing).
    """
    args = [FFMPEG, "-hide_banner", "-nostdin", "-v", "error"]
    if hw in AUTO_ORDER:
        args += _hw_input_args(hw)
    else:
        args += ["-threads", str(max(2, (os.cpu_count() or 4) // 2))]
    if start > 0:
        args += ["-ss", f"{start:.6f}"]
        if not accurate:
            args += ["-noaccurate_seek"]
    args += ["-i", info.path]
    args += _filter_args(info, lens_px, hw)
    if frames is not None:
        args += ["-frames:v", str(frames)]
    args += ["-an", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]
    return args


@dataclass
class Frame:
    index: int  # source frame number
    lens_px: int
    data: bytearray  # NV12, (2*lens_px) x lens_px


class FrameReader:
    """Decodes frames from `start_index` on a background thread into a small queue."""

    def __init__(self, info: InsvInfo, start_index: int, lens_px: int, hw: str,
                 frames: int | None = None, queue_size: int = 6, accurate: bool = True):
        self.info = info
        self.lens_px = lens_px
        self.start_index = start_index
        self.frame_bytes = 2 * lens_px * lens_px * 3 // 2
        self.queue: queue.Queue[Frame | None] = queue.Queue(maxsize=queue_size)
        self.error: str = ""
        self._stop = threading.Event()
        start = info.frame_to_time(start_index)
        # Seek half a frame early so rounding never skips the requested frame.
        seek = max(0.0, start - 0.5 * info.frame_duration) if start_index > 0 else 0.0
        self._cmd = decode_command(info, seek, lens_px, hw, frames, accurate)
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        try:
            fcntl.fcntl(self._proc.stdout.fileno(), _F_SETPIPE_SZ, 1 << 20)
        except OSError:
            pass
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        idx = self.start_index
        out = self._proc.stdout
        try:
            while not self._stop.is_set():
                buf = bytearray(self.frame_bytes)
                mv = memoryview(buf)
                got = 0
                while got < self.frame_bytes:
                    n = out.readinto(mv[got:])
                    if not n:
                        break
                    got += n
                if got < self.frame_bytes:
                    break
                frame = Frame(idx, self.lens_px, buf)
                while not self._stop.is_set():
                    try:
                        self.queue.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                idx += 1
        finally:
            if not self._stop.is_set():
                self._proc.wait()
                err = self._proc.stderr.read().decode(errors="replace").strip()
                if self._proc.returncode not in (0, None) and err:
                    self.error = err.splitlines()[-1]
            try:
                self.queue.put(None, timeout=1)  # end-of-stream marker
            except queue.Full:
                pass

    def get(self, timeout: float | None = None) -> Frame | None:
        """Next frame, or None at end of stream. Raises queue.Empty on timeout."""
        return self.queue.get(timeout=timeout)

    def close(self) -> None:
        self._stop.set()
        try:
            self._proc.kill()
        except OSError:
            pass
        self._proc.wait()
        for f in (self._proc.stdout, self._proc.stderr):
            try:
                f.close()
            except OSError:
                pass


# --------------------------------------------------------------------------- encoding

ENCODERS = {
    "hevc_nvenc": "HEVC / H.265 – NVIDIA GPU (NVENC)",
    "hevc_vaapi": "HEVC / H.265 – GPU (VA-API)",
    "hevc_vulkan": "HEVC / H.265 – GPU (Vulkan)",
    "h264_nvenc": "H.264 – NVIDIA GPU (NVENC)",
    "h264_vaapi": "H.264 – GPU (VA-API)",
    "h264_vulkan": "H.264 – GPU (Vulkan)",
    "prores_ks_vulkan": "Apple ProRes – GPU (Vulkan), .mov",
    "prores_ks": "Apple ProRes – CPU, .mov",
    "libx265": "HEVC / H.265 – CPU (x265)",
    "libx264": "H.264 – CPU (x264)",
}

# ProRes flavours: key -> (label, ffmpeg -profile:v value). Bitrates are Apple's
# targets at 1080p29.97; they scale with pixel count and frame rate.
PRORES_PROFILES = {
    "proxy": ("ProRes 422 Proxy (~45 Mbit/s at 1080p)", 0),
    "lt": ("ProRes 422 LT (~102 Mbit/s)", 1),
    "standard": ("ProRes 422 (~147 Mbit/s)", 2),
    "hq": ("ProRes 422 HQ (~220 Mbit/s)", 3),
    "4444": ("ProRes 4444 (~330 Mbit/s)", 4),
    "4444xq": ("ProRes 4444 XQ (~500 Mbit/s)", 5),
}


def is_prores(name: str) -> bool:
    return name.startswith("prores")


def container_ext(name: str) -> str:
    """File extension the encoder's output goes in."""
    return ".mov" if is_prores(name) else ".mp4"


def with_container_ext(path: str, name: str) -> str:
    base, ext = os.path.splitext(path)
    want = container_ext(name)
    return path if ext.lower() == want else base + want


def output_pix_fmt(name: str, prores_profile: str = "hq") -> str:
    """Raw frame format the renderer must produce for this encoder."""
    if not is_prores(name):
        return "nv12"
    return "yuv444p10le" if prores_profile.startswith("4444") else "yuv422p10le"


def encoder_backend(name: str) -> str:
    """"cuda", "vaapi", "vulkan" or "none" (software) for an encoder name."""
    if name.endswith("_nvenc"):
        return "cuda"
    if name.endswith("_vaapi"):
        return "vaapi"
    if name.endswith("_vulkan"):
        return "vulkan"
    return "none"


def max_frame_size(name: str) -> int | None:
    """Largest width/height the GPU encoder accepts (H.264 hardware stops at 4096)."""
    if encoder_backend(name) == "none" or is_prores(name):
        return None
    return 4096 if name.startswith("h264") else 8192


def _encoder_hw_args(name: str, pix_fmt: str = "nv12") -> tuple[list[str], list[str]]:
    """(global args, filter args) needed to feed system-memory frames to `name`."""
    backend = encoder_backend(name)
    if backend == "vaapi":
        return ["-vaapi_device", render_node() or "/dev/dri/renderD128"], ["-vf", f"format={pix_fmt},hwupload"]
    if backend == "vulkan":
        return (["-init_hw_device", f"vulkan=enc:{_vulkan_device()}", "-filter_hw_device", "enc"],
                ["-vf", f"format={pix_fmt},hwupload"])
    return [], []  # NVENC and the CPU encoders take system-memory frames directly


def encoder_works(name: str) -> bool:
    if name in _enc_cache:
        return _enc_cache[name]
    ok = False
    if hwaccel_present(encoder_backend(name)):
        pre, vf = _encoder_hw_args(name, output_pix_fmt(name))
        args = [FFMPEG, "-hide_banner", "-v", "error", *pre, "-f", "lavfi", "-i", "testsrc2=s=640x320:d=0.2", *vf,
                "-c:v", name, "-f", "null", "-"]
        ok = _run_ok(args)
    _enc_cache[name] = ok
    return ok


def available_encoders() -> list[str]:
    return [e for e in ENCODERS if encoder_works(e)]


def default_encoder(hw: str | None = None) -> str:
    """Best working encoder, preferring the same GPU API as the decoder."""
    order = ["hevc_nvenc", "hevc_vaapi", "hevc_vulkan"]
    match = {"cuda": "hevc_nvenc", "vaapi": "hevc_vaapi", "vulkan": "hevc_vulkan"}.get(hw or "")
    if match:
        order.remove(match)
        order.insert(0, match)
    for e in order + ["libx264"]:
        if encoder_works(e):
            return e
    return "libx264"


def extract_audio(src: str, start: float, duration: float, out_path: str) -> None:
    """Cut [start, start+duration) of the first audio track by stream copy (no re-encode).

    Input seeking alone would keep audio back to the previous *video* keyframe
    (hidden only by an edit list, which concatenation ignores), so seek roughly
    on the input and trim exactly on the output; AAC frames are ~21 ms each.
    """
    pre = min(start, 3.0)
    subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-y", "-ss", f"{start - pre:.6f}", "-i", src,
                    "-map", "0:a:0", "-vn", "-ss", f"{pre:.6f}", "-t", f"{duration:.6f}", "-c:a", "copy",
                    "-f", "mp4", out_path], check=True, capture_output=True)


def encode_command(out_path: str, width: int, height: int, fps: Fraction, encoder: str, quality: int,
                   audio: str | None = None, faststart: bool = True, prores_profile: str = "hq") -> list[str]:
    """ffmpeg reading raw BT.709 limited-range frames on stdin and writing MP4 (or MOV for ProRes).

    The raw format is output_pix_fmt(encoder, prores_profile): NV12 normally,
    10-bit 4:2:2 / 4:4:4 planar for ProRes. `quality` (CRF/QP) is ignored for
    ProRes, whose profile sets the bitrate. `audio` is a file (see
    extract_audio) whose first audio track is stream-copied (no re-encode).
    """
    pix_fmt = output_pix_fmt(encoder, prores_profile)
    pre, vf = _encoder_hw_args(encoder, pix_fmt)
    args = [FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-y", *pre]
    args += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}", "-framerate", f"{fps.numerator}/{fps.denominator}",
             "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-i", "pipe:0"]
    if audio:
        args += ["-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    q = str(int(quality))
    backend = encoder_backend(encoder)
    if is_prores(encoder):
        profile = PRORES_PROFILES.get(prores_profile, PRORES_PROFILES["hq"])[1]
        args += [*vf, "-c:v", encoder, "-profile:v", str(profile), "-vendor", "apl0"]
    elif backend == "vaapi":
        args += [*vf, "-c:v", encoder, "-rc_mode", "CQP", "-qp", q]
    elif backend == "vulkan":
        args += [*vf, "-c:v", encoder, "-rc_mode", "cqp", "-qp", q]
    elif backend == "cuda":
        # Constant-quality VBR: -cq plays the role of CRF, bitrate uncapped.
        args += ["-c:v", encoder, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", q, "-b:v", "0"]
    elif encoder == "libx265":
        args += ["-c:v", "libx265", "-preset", "medium", "-crf", q, "-x265-params", "log-level=error"]
    else:
        args += ["-c:v", "libx264", "-preset", "medium", "-crf", q]
    if encoder == "libx265":
        # hvc1 for Apple players. Not for the GPU encoders: hevc_vaapi's in-band
        # parameter sets don't match the hvcC box and hvc1 then decodes as garbage.
        args += ["-tag:v", "hvc1"]
    # Colour tags come from the rawvideo input options above; repeating them as
    # output options breaks the GPU encoders.
    if faststart:
        args += ["-movflags", "+faststart"]
    args += ["-f", "mov" if is_prores(encoder) else "mp4", out_path]
    return args


def concat_files(parts: list[str], out_path: str) -> None:
    """Join clips that share codec settings without re-encoding."""
    lst = out_path + ".txt"
    with open(lst, "w") as fh:
        for p in parts:
            fh.write("file '" + p.replace("'", "'\\''") + "'\n")
    try:
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", "-movflags", "+faststart", out_path], check=True, capture_output=True)
    finally:
        os.unlink(lst)


def remux_command(info: InsvInfo, out_path: str) -> list[str]:
    """Lossless remux of an .insv into a standard MP4 (stream copy, no re-encode).

    Keeps both lens tracks and the audio; drops Insta360's proprietary trailer.
    """
    args = [FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-stats", "-y", "-i", info.path, "-map_metadata", "0"]
    names = ["Front lens (lens 0)", "Rear lens (lens 1)"]
    for i, s in enumerate(info.video_streams):
        args += ["-map", f"0:{s.index}"]
    args += ["-map", "0:a?", "-c", "copy", "-tag:v", "hvc1" if info.video_streams[0].codec == "hevc" else "avc1"]
    for i, _ in enumerate(info.video_streams):
        args += [f"-metadata:s:v:{i}", f"handler_name={names[i] if info.layout == 'dual_stream' else 'Dual fisheye'}",
                 f"-disposition:v:{i}", "default" if i == 0 else "0"]
    if info.has_audio:
        args += ["-metadata:s:a:0", "handler_name=Audio"]
    args += [out_path]
    return args
