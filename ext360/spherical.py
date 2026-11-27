"""Inject / read 360 degree spherical video metadata in MP4 files (stdlib only).

Writes both Spherical Video V1 (a Google ``uuid`` box with GSpherical RDF/XML
inside the video ``trak``) and Spherical Video V2 (``st3d`` + ``sv3d`` inside
the video sample entry).  Only ``moov`` is parsed/rebuilt in memory; every
other top-level box (notably ``mdat``) is streamed in chunks.

Caveat: fragmented MP4 (``moof``/``traf`` with absolute base_data_offset) is
not adjusted; only ``stco``/``co64`` chunk offsets are shifted.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import tempfile

__all__ = ["inject_spherical", "read_spherical"]

SPHERICAL_V1_UUID = bytes.fromhex("ffcc8263f8554a938814587a02521fdd")
STEREO_MODES = {"mono": 0, "top-bottom": 1, "left-right": 2}
STITCHING_SOFTWARE = "ext360"
V2_SOURCE = "ext360"
_VISUAL_ENTRY_FIXED = 78  # VisualSampleEntry bytes before child boxes
_CHUNK = 8 * 1024 * 1024


# --------------------------------------------------------------------------
# Box helpers
# --------------------------------------------------------------------------

def _iter_boxes(buf, start, end):
    """Yield (type, payload_start, box_end, box_start) for boxes in buf[start:end]."""
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack_from(">I4s", buf, pos)
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                raise ValueError("truncated largesize box")
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            raise ValueError(f"corrupt box {typ!r} at {pos}")
        yield typ, pos + hdr, pos + size, pos
        pos += size


def _mk(typ: bytes, payload: bytes) -> bytes:
    size = 8 + len(payload)
    if size > 0xFFFFFFFF:
        return struct.pack(">I4sQ", 1, typ, 16 + len(payload)) + payload
    return struct.pack(">I4s", size, typ) + payload


def _fullbox(typ: bytes, body: bytes, version=0, flags=0) -> bytes:
    return _mk(typ, struct.pack(">B3s", version, flags.to_bytes(3, "big")) + body)


def _scan_top(f, filesize):
    """Return list of (type, box_start, box_end) of top-level boxes."""
    out = []
    pos = 0
    while pos + 8 <= filesize:
        f.seek(pos)
        head = f.read(16)
        size, typ = struct.unpack_from(">I4s", head, 0)
        if size == 1:
            if len(head) < 16:
                break
            size = struct.unpack_from(">Q", head, 8)[0]
            hdr = 16
        else:
            hdr = 8
            if size == 0:
                size = filesize - pos
        if size < hdr or pos + size > filesize:
            if not out:
                raise ValueError("not a valid MP4 file")
            break  # trailing garbage
        out.append((typ, pos, pos + size))
        pos += size
    return out


# --------------------------------------------------------------------------
# Metadata box builders
# --------------------------------------------------------------------------

def _v1_xml(stereo: str) -> bytes:
    xml = (
        '<?xml version="1.0"?>'
        "<rdf:SphericalVideo\n"
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        'xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">'
        "<GSpherical:Spherical>true</GSpherical:Spherical>"
        "<GSpherical:Stitched>true</GSpherical:Stitched>"
        f"<GSpherical:StitchingSoftware>{STITCHING_SOFTWARE}</GSpherical:StitchingSoftware>"
        "<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>"
    )
    if stereo != "mono":
        xml += f"<GSpherical:StereoMode>{stereo}</GSpherical:StereoMode>"
    xml += "</rdf:SphericalVideo>"
    return xml.encode("utf-8")


def _v1_box(stereo: str) -> bytes:
    return _mk(b"uuid", SPHERICAL_V1_UUID + _v1_xml(stereo))


def _v2_boxes(stereo: str) -> bytes:
    st3d = _fullbox(b"st3d", struct.pack(">B", STEREO_MODES[stereo]))
    svhd = _fullbox(b"svhd", V2_SOURCE.encode("utf-8") + b"\x00")
    prhd = _fullbox(b"prhd", struct.pack(">iii", 0, 0, 0))  # 16.16 yaw/pitch/roll
    equi = _fullbox(b"equi", struct.pack(">IIII", 0, 0, 0, 0))  # bounds t/b/l/r
    proj = _mk(b"proj", prhd + equi)
    sv3d = _mk(b"sv3d", svhd + proj)
    return st3d + sv3d


# --------------------------------------------------------------------------
# moov rewriting
# --------------------------------------------------------------------------

class _Ctx:
    def __init__(self, stereo, shift, moov_off):
        self.stereo = stereo
        self.shift = shift
        self.moov_off = moov_off
        self.v1 = _v1_box(stereo)
        self.v2 = _v2_boxes(stereo)
        self.done = False       # first video trak already handled
        self.inject = False     # current trak is the injection target
        self.upgraded = set()   # indexes of chunk-offset boxes upgraded to co64
        self.prev_upgraded = set()
        self.idx = 0


def _is_video_trak(buf, start, end):
    for typ, ps, be, _ in _iter_boxes(buf, start, end):
        if typ != b"mdia":
            continue
        for t2, ps2, be2, _ in _iter_boxes(buf, ps, be):
            if t2 == b"hdlr" and be2 - ps2 >= 12:
                return buf[ps2 + 8:ps2 + 12] == b"vide"
    return False


def _rewrite_chunk_offsets(typ, payload, shift, moov_off, force64=False):
    """Shift stco/co64 entries >= moov_off by shift. Returns (type, payload)."""
    ver_flags, count = struct.unpack_from(">II", payload, 0)
    if typ == b"stco":
        vals = list(struct.unpack_from(f">{count}I", payload, 8))
    else:
        vals = list(struct.unpack_from(f">{count}Q", payload, 8))
    if shift:
        vals = [v + shift if v >= moov_off else v for v in vals]
    head = struct.pack(">II", ver_flags, count)
    if typ == b"co64" or force64 or (vals and max(vals) > 0xFFFFFFFF):
        return b"co64", head + struct.pack(f">{count}Q", *vals)
    return b"stco", head + struct.pack(f">{count}I", *vals)


def _rewrite_stsd(buf, ps, be, ctx):
    out = [buf[ps:ps + 8]]  # version/flags + entry_count
    for typ, eps, ebe, _ in _iter_boxes(buf, ps + 8, be):
        fixed = buf[eps:eps + _VISUAL_ENTRY_FIXED]
        kids = []
        for t2, _p2, be2, bs2 in _iter_boxes(buf, eps + _VISUAL_ENTRY_FIXED, ebe):
            if t2 in (b"st3d", b"sv3d"):
                continue
            kids.append(buf[bs2:be2])
        out.append(_mk(typ, fixed + b"".join(kids) + ctx.v2))
    return b"".join(out)


def _rewrite_container(buf, ps, be, ctx, parent):
    out = []
    for typ, cps, cbe, cbs in _iter_boxes(buf, ps, be):
        if parent == b"trak" and typ == b"uuid" and ctx.inject \
                and buf[cps:cps + 16] == SPHERICAL_V1_UUID:
            continue
        if typ == b"trak":
            is_video = _is_video_trak(buf, cps, cbe)
            ctx.inject = is_video and not ctx.done
            if ctx.inject:
                ctx.done = True
            body = _rewrite_container(buf, cps, cbe, ctx, b"trak")
            ctx.inject = False
            out.append(_mk(typ, body))
        elif typ in (b"mdia", b"minf", b"stbl"):
            out.append(_mk(typ, _rewrite_container(buf, cps, cbe, ctx, typ)))
        elif typ == b"stsd" and ctx.inject:
            out.append(_mk(typ, _rewrite_stsd(buf, cps, cbe, ctx)))
        elif typ in (b"stco", b"co64"):
            i = ctx.idx
            ctx.idx += 1
            force = i in ctx.prev_upgraded
            nt, body = _rewrite_chunk_offsets(typ, buf[cps:cbe], ctx.shift,
                                              ctx.moov_off, force)
            if nt == b"co64":
                ctx.upgraded.add(i)
            out.append(_mk(nt, body))
        else:
            out.append(buf[cbs:cbe])
            if parent == b"trak" and typ == b"tkhd" and ctx.inject:
                out.append(ctx.v1)
    return b"".join(out)


def _build_moov(moov_payload, moov_off, old_size, stereo):
    shift = 0
    prev_upgraded = set()
    for _ in range(8):
        ctx = _Ctx(stereo, shift, moov_off)
        ctx.prev_upgraded = prev_upgraded
        body = _rewrite_container(moov_payload, 0, len(moov_payload), ctx, b"moov")
        if not ctx.done:
            raise ValueError("no video track found")
        new = _mk(b"moov", body)
        delta = len(new) - old_size
        if delta == shift:
            return new
        shift = delta
        prev_upgraded = ctx.upgraded | prev_upgraded
    raise RuntimeError("moov size did not converge")


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def _copy_range(src, dst, start, end):
    src.seek(start)
    left = end - start
    while left > 0:
        chunk = src.read(min(_CHUNK, left))
        if not chunk:
            raise IOError("unexpected end of file")
        dst.write(chunk)
        left -= len(chunk)


def _find_moov(f, filesize):
    for typ, s, e in _scan_top(f, filesize):
        if typ == b"moov":
            hdr = 16 if (e - s) > 0xFFFFFFFF else 8
            f.seek(s)
            head = f.read(8)
            if struct.unpack(">I", head[:4])[0] == 1:
                hdr = 16
            f.seek(s + hdr)
            return s, e, f.read(e - s - hdr)
    raise ValueError("no moov box found")


def inject_spherical(path: str, out_path: str | None = None, *,
                     stereo: str = "mono",
                     projection: str = "equirectangular") -> None:
    """Add V1 + V2 spherical metadata to the first video track of an MP4."""
    if projection != "equirectangular":
        raise ValueError(f"unsupported projection: {projection!r}")
    if stereo not in STEREO_MODES:
        raise ValueError(f"unsupported stereo mode: {stereo!r}")

    in_place = out_path is None or os.path.abspath(out_path) == os.path.abspath(path)
    target = path if in_place else out_path
    filesize = os.path.getsize(path)

    with open(path, "rb") as src:
        moov_off, moov_end, payload = _find_moov(src, filesize)
        new_moov = _build_moov(payload, moov_off, moov_end - moov_off, stereo)

        d = os.path.dirname(os.path.abspath(target))
        fd, tmp = tempfile.mkstemp(prefix=".spherical-", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "wb") as dst:
                _copy_range(src, dst, 0, moov_off)
                dst.write(new_moov)
                _copy_range(src, dst, moov_end, filesize)
            try:
                shutil.copymode(path, tmp)
            except OSError:
                pass
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def read_spherical(path: str) -> dict | None:
    """Report spherical metadata found on the first video track.

    Returns None if none present, else a dict with keys ``v1`` (dict or None),
    ``v2`` (dict or None) and ``counts`` (number of uuid/st3d/sv3d boxes).
    """
    with open(path, "rb") as f:
        _, _, buf = _find_moov(f, os.path.getsize(path))

    trak = None
    for typ, ps, be, _ in _iter_boxes(buf, 0, len(buf)):
        if typ == b"trak" and _is_video_trak(buf, ps, be):
            trak = (ps, be)
            break
    if trak is None:
        return None

    v1 = v2 = None
    counts = {"uuid": 0, "st3d": 0, "sv3d": 0}
    for typ, ps, be, _ in _iter_boxes(buf, *trak):
        if typ == b"uuid" and buf[ps:ps + 16] == SPHERICAL_V1_UUID:
            counts["uuid"] += 1
            xml = buf[ps + 16:be].decode("utf-8", "replace")
            fields = dict(re.findall(r"<GSpherical:(\w+)>(.*?)</GSpherical:\1>", xml, re.S))
            v1 = {"xml": xml, **fields}
        elif typ == b"mdia":
            for t2, p2, b2, _ in _iter_boxes(buf, ps, be):
                if t2 != b"minf":
                    continue
                for t3, p3, b3, _ in _iter_boxes(buf, p2, b2):
                    if t3 != b"stbl":
                        continue
                    for t4, p4, b4, _ in _iter_boxes(buf, p3, b3):
                        if t4 != b"stsd":
                            continue
                        for _t5, p5, b5, _ in _iter_boxes(buf, p4 + 8, b4):
                            v2 = _read_v2_entry(buf, p5 + _VISUAL_ENTRY_FIXED, b5,
                                                counts) or v2
    if v1 is None and v2 is None:
        return None
    return {"v1": v1, "v2": v2, "counts": counts}


def _read_v2_entry(buf, ps, be, counts):
    info = None
    stereo = "mono"
    for typ, p, b, _ in _iter_boxes(buf, ps, be):
        if typ == b"st3d":
            counts["st3d"] += 1
            mode = buf[p + 4]
            stereo = {v: k for k, v in STEREO_MODES.items()}.get(mode, f"unknown({mode})")
            info = info or {}
        elif typ == b"sv3d":
            counts["sv3d"] += 1
            info = info or {}
            for t2, p2, b2, _ in _iter_boxes(buf, p, b):
                if t2 == b"svhd":
                    info["source"] = buf[p2 + 4:b2].split(b"\x00")[0].decode("utf-8", "replace")
                elif t2 == b"proj":
                    for t3, p3, b3, _ in _iter_boxes(buf, p2, b2):
                        if t3 == b"prhd":
                            y, pi, r = struct.unpack_from(">iii", buf, p3 + 4)
                            info["yaw"], info["pitch"], info["roll"] = (
                                y / 65536, pi / 65536, r / 65536)
                        elif t3 == b"equi":
                            info["projection"] = "equirectangular"
                            info["bounds"] = struct.unpack_from(">IIII", buf, p3 + 4)
    if info is not None:
        info["stereo"] = stereo
    return info
