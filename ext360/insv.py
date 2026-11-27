"""Reading Insta360 .insv files.

An .insv file is an ordinary ISO-BMFF/MP4 container. Recent dual-lens cameras
(X4, X5) store each fisheye lens as its own HEVC video track; older ones (X3,
ONE X2, ONE RS) store both fisheyes side by side in a single track. After the
`moov` box Insta360 appends a proprietary trailer (an `inst` box ending in a
32-byte magic string) holding lens calibration, gyro samples, exposure data and
a thumbnail. Only the parts this app needs are decoded here.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction

TRAILER_MAGIC = b"8db42d694ccc418790edff439fe026bf"
_TRAILER_TAIL = 32 + 4 + 4 + 32  # padding, trailer size, version, magic
_METADATA_RECORD = (0x01, 0x01)  # (format, id) of the protobuf "extra info" record

# Protobuf field numbers of the metadata record we care about.
F_SERIAL = 1
F_CAMERA = 2
F_FIRMWARE = 3
CALIBRATION_FIELDS = (5, 17, 53, 54, 55, 56, 111, 112)


@dataclass
class StreamInfo:
    index: int
    codec: str
    width: int
    height: int
    fps: Fraction
    nb_frames: int
    duration: float
    color_range: str


@dataclass
class InsvInfo:
    path: str
    duration: float
    fps: Fraction
    nb_frames: int
    layout: str  # "dual_stream" (one track per lens) or "sbs" (both lenses in one track)
    lens_size: int  # pixel size of one (square) lens image at full resolution
    video_streams: list[StreamInfo]
    has_audio: bool
    full_range: bool
    camera: str = ""
    serial: str = ""
    firmware: str = ""
    calibration: dict[int, str] = field(default_factory=dict)
    metadata: dict[int, object] = field(default_factory=dict)  # whole decoded protobuf record
    creation_time: str = ""

    @property
    def frame_duration(self) -> float:
        return float(1 / self.fps)

    def frame_to_time(self, index: int) -> float:
        return float(index / self.fps)

    def time_to_frame(self, t: float) -> int:
        return max(0, min(self.nb_frames - 1, int(round(t * self.fps))))

    def snap(self, t: float) -> float:
        return self.frame_to_time(self.time_to_frame(t))

    def describe(self) -> str:
        parts = [self.camera or "Unknown camera"]
        if self.firmware:
            parts.append(f"fw {self.firmware}")
        parts.append(f"{self.lens_size}px/lens")
        parts.append(f"{float(self.fps):.3f} fps")
        parts.append(_fmt_duration(self.duration))
        return " · ".join(parts)


def _fmt_duration(sec: float) -> str:
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:06.3f}" if h else f"{m}:{s:06.3f}"


def _parse_rate(rate: str) -> Fraction:
    try:
        num, den = rate.split("/")
        if int(den) == 0:
            return Fraction(0)
        return Fraction(int(num), int(den))
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def ffprobe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)


def probe(path: str) -> InsvInfo:
    """Inspect a file: stream layout via ffprobe, camera metadata via the trailer."""
    data = ffprobe(path)
    vstreams: list[StreamInfo] = []
    has_audio = False
    full_range = True
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0:
            fps = _parse_rate(s.get("avg_frame_rate", "0/0")) or _parse_rate(s.get("r_frame_rate", "0/0"))
            dur = float(s.get("duration", data["format"].get("duration", 0)) or 0)
            nb = int(s.get("nb_frames", 0) or 0) or int(round(dur * float(fps)))
            vstreams.append(
                StreamInfo(
                    index=int(s["index"]),
                    codec=s.get("codec_name", ""),
                    width=int(s["width"]),
                    height=int(s["height"]),
                    fps=fps,
                    nb_frames=nb,
                    duration=dur,
                    color_range=s.get("color_range", "tv"),
                )
            )
        elif s.get("codec_type") == "audio":
            has_audio = True
    if not vstreams:
        raise ValueError(f"{os.path.basename(path)}: no video streams")

    v0 = vstreams[0]
    if len(vstreams) >= 2 and vstreams[0].width == vstreams[0].height == vstreams[1].width:
        layout, lens_size = "dual_stream", v0.width
    elif v0.width == 2 * v0.height:
        layout, lens_size = "sbs", v0.height
    else:
        raise ValueError(
            f"{os.path.basename(path)}: unsupported layout ({len(vstreams)} video streams, "
            f"{v0.width}x{v0.height}); expected two square lens tracks or one 2:1 dual-fisheye track"
        )
    full_range = v0.color_range in ("pc", "jpeg")

    info = InsvInfo(
        path=path,
        duration=v0.duration or float(data["format"].get("duration", 0)),
        fps=v0.fps,
        nb_frames=min(s.nb_frames for s in vstreams[:2]) if layout == "dual_stream" else v0.nb_frames,
        layout=layout,
        lens_size=lens_size,
        video_streams=vstreams[:2] if layout == "dual_stream" else vstreams[:1],
        has_audio=has_audio,
        full_range=full_range,
        creation_time=data["format"].get("tags", {}).get("creation_time", ""),
    )
    try:
        meta = read_metadata(path)
    except (OSError, ValueError, struct.error):
        meta = {}
    info.camera = _as_str(meta.get(F_CAMERA))
    info.serial = _as_str(meta.get(F_SERIAL))
    info.firmware = _as_str(meta.get(F_FIRMWARE))
    info.calibration = {f: meta[f] for f in CALIBRATION_FIELDS if isinstance(meta.get(f), str) and meta[f]}
    info.metadata = meta
    return info


def _as_str(v) -> str:
    return v if isinstance(v, str) else ""


# --------------------------------------------------------------------------- trailer


def read_trailer_records(path: str, max_records: int = 64) -> list[tuple[int, int, int, int]]:
    """Return (format, id, offset, size) for the records of the Insta360 trailer.

    The trailer is read backwards from the end of the file: after the fixed
    72-byte tail, each record is followed (not preceded) by a 6-byte header
    `format:u8 id:u8 size:u32le`.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        if size < _TRAILER_TAIL:
            return []
        fh.seek(size - _TRAILER_TAIL)
        tail = fh.read(_TRAILER_TAIL)
        if tail[-32:] != TRAILER_MAGIC:
            return []
        extra_size = struct.unpack("<I", tail[32:36])[0]
        records = []
        off = _TRAILER_TAIL
        while off < extra_size and len(records) < max_records:
            fh.seek(size - off - 6)
            fmt, rid, rsize = struct.unpack("<BBI", fh.read(6))
            start = size - off - 6 - rsize
            if rsize == 0 or start < size - extra_size:
                break
            records.append((fmt, rid, start, rsize))
            off += rsize + 6
        return records


def read_metadata(path: str) -> dict[int, object]:
    """Decode the protobuf metadata record into {field_number: value}.

    Strings are decoded when they are valid UTF-8, varints become ints and other
    length-delimited fields stay as bytes. Repeated fields keep the first value.
    """
    for fmt, rid, start, rsize in read_trailer_records(path):
        if (fmt, rid) == _METADATA_RECORD and rsize < 1 << 20:
            with open(path, "rb") as fh:
                fh.seek(start)
                return _decode_protobuf(fh.read(rsize))
    return {}


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return result, i


def _decode_protobuf(buf: bytes) -> dict[int, object]:
    out: dict[int, object] = {}
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        fnum, wtype = key >> 3, key & 7
        if wtype == 0:
            val, i = _varint(buf, i)
        elif wtype == 1:
            val = struct.unpack("<d", buf[i : i + 8])[0]
            i += 8
        elif wtype == 5:
            val = struct.unpack("<f", buf[i : i + 4])[0]
            i += 4
        elif wtype == 2:
            n, i = _varint(buf, i)
            raw = buf[i : i + n]
            i += n
            try:
                txt = raw.decode("utf-8")
                val = txt if txt.isprintable() else raw
            except UnicodeDecodeError:
                val = raw
        else:
            raise ValueError(f"unsupported protobuf wire type {wtype}")
        out.setdefault(fnum, val)
    return out
