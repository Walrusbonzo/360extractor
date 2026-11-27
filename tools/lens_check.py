#!/usr/bin/env python3
"""Check / compare Insta360 lens calibration interpretations on real footage.

Extracts a side-by-side frame from an .insv (ffmpeg hstack of the two lens tracks),
stitches it with ext360.lens, writes an equirect (and optional rectilinear views)
and prints a seam-quality metric computed on a thin ring around the seam.

Examples::

    python3 tools/lens_check.py FILE.insv --time 1 --out out/            # default model
    python3 tools/lens_check.py FILE.insv --compare                       # try candidates
    python3 tools/lens_check.py FILE.insv --dist inf 10 3 2 1             # stitch distances
    python3 tools/lens_check.py FILE.insv --rect --out out/               # +z / -z views

Seam metric (lower = better except ncc): both lenses are sampled independently on
a ring of directions within +-band of the seam (where both are valid):
  MAD    mean |rgb0 - rgb1| (0..255) over the whole ring / upper half (+y, usually
         distant scenery) / lower half; includes exposure differences and parallax
  NCC0   normalised cross-correlation of band-passed luminance at zero shift,
         averaged over 8 azimuth sectors (1 = perfect, ~0 = misaligned by > ~2 px)
  sectors  per 45-deg sector: NCC at zero shift -> best NCC at the best integer
         (seam-normal, tangential) shift in lens pixels, i.e. residual misalignment
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ext360 import lens as L  # noqa: E402

MAGIC = b"8db42d694ccc418790edff439fe026bf"


# ------------------------------------------------------------------------------ metadata
def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return r, i


def read_metadata(path: str) -> dict[int, object]:
    """Decode the trailer's protobuf metadata record (id 0x01) -> {field: value}."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(size - 72)
        tail = fh.read(72)
        if tail[-32:] != MAGIC:
            raise ValueError("no Insta360 trailer")
        extra = struct.unpack("<I", tail[32:36])[0]
        off = 72
        while off < extra:
            fh.seek(size - off - 6)
            fmt, rid, rsz = struct.unpack("<BBI", fh.read(6))
            start = size - off - 6 - rsz
            if rsz == 0:
                break
            if rid == 1 and rsz < 1 << 20:
                fh.seek(start)
                buf = fh.read(rsz)
                break
            off += rsz + 6
        else:
            raise ValueError("metadata record not found")
    out: dict[int, object] = {}
    i = 0
    while i < len(buf):
        k, i = _varint(buf, i)
        fn, wt = k >> 3, k & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v = struct.unpack("<d", buf[i:i + 8])[0]
            i += 8
        elif wt == 5:
            v = struct.unpack("<f", buf[i:i + 4])[0]
            i += 4
        elif wt == 2:
            n, i = _varint(buf, i)
            raw = buf[i:i + n]
            i += n
            try:
                t = raw.decode("utf-8")
                v = t if t.isprintable() else raw
            except UnicodeDecodeError:
                v = raw
        else:
            break
        out.setdefault(fn, v)
    return out


# ------------------------------------------------------------------------------ frames
def n_video_streams(path: str) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=index", "-of", "csv=p=0", path], capture_output=True, text=True)
    return len([x for x in r.stdout.split() if x.strip()])


def extract_sbs(path: str, t: float, lens_size: int | None = None) -> np.ndarray:
    """Side-by-side RGB frame (S, 2S, 3) uint8 at time t (stream 0:v:0 left)."""
    nv = n_video_streams(path)
    graph = "[0:v:0][0:v:1]hstack" if nv >= 2 else "[0:v:0]null"
    if lens_size:
        graph += f",scale={2 * lens_size}:{lens_size}:flags=area"
    graph += ",scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", path, "-filter_complex", graph,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    if not raw:
        raise RuntimeError(f"no frame decoded at t={t}s (past the end?)")
    S = int(round(math.sqrt(len(raw) / 6)))
    if 6 * S * S != len(raw):
        raise RuntimeError(f"unexpected frame size {len(raw)} bytes")
    return np.frombuffer(raw, np.uint8).reshape(S, 2 * S, 3)


def write_image(path: str, rgb: np.ndarray, quality: int = 3) -> None:
    """Write uint8 RGB via ffmpeg (format from extension: .png / .jpg)."""
    h, w = rgb.shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-i", "-"]
    if path.lower().endswith((".jpg", ".jpeg")):
        cmd += ["-q:v", str(quality), "-pix_fmt", "yuvj444p"]
    cmd += ["-frames:v", "1", "-update", "1", path]
    subprocess.run(cmd, input=np.ascontiguousarray(rgb).tobytes(), check=True)


# ------------------------------------------------------------------------------ views
def rect_dirs(w: int, h: int, fov_deg: float, forward, right, up) -> np.ndarray:
    """Pinhole view: screen-right -> ``right``, screen-up -> ``up`` (body vectors)."""
    t = math.tan(math.radians(fov_deg) / 2)
    sx = ((np.arange(w) + 0.5) / w * 2 - 1) * t
    sy = (1 - (np.arange(h) + 0.5) / h * 2) * t * h / w
    sx, sy = np.meshgrid(sx, sy)
    d = (np.asarray(forward, float) + sx[..., None] * np.asarray(right, float)
         + sy[..., None] * np.asarray(up, float))
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def render_dirs(sbs, lenses, dirs, inv_dist=None, blend_deg=None) -> np.ndarray:
    h, w = dirs.shape[:2]
    out = L.sample_sphere(sbs, lenses, dirs.reshape(-1, 3), inv_dist=inv_dist, blend_deg=blend_deg)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(h, w, 3)


# ------------------------------------------------------------------------------ metric
def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Separable box blur, edge-replicated (axis 0) and wrapped (axis 1 = azimuth)."""
    r = k // 2
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(p, ((1, 0), (0, 0))), axis=0)
    a = (c[k:] - c[:-k]) / k
    p = np.concatenate([a[:, -r:], a, a[:, :r]], axis=1)
    c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def _bandpass(a: np.ndarray) -> np.ndarray:
    return _box(_box(a, 3), 3) - _box(_box(a, 15), 15)


def seam_metric(sbs: np.ndarray, lenses, inv_dist: float = 0.0, band_deg: float = 4.0,
                max_shift: int = 8, n_sectors: int = 8) -> dict:
    """Compare the two lenses on a ring of directions around the seam.

    The ring is sampled at ~1 lens pixel spacing: azimuth phi around the body z axis
    (0 = +x/right, 90 = +y/up) and seam-normal offset delta in [-band, band]
    (delta > 0 towards lens 0).  Only samples valid in both lenses are used.
    """
    S = sbs.shape[0]
    n_az = int(round(2 * math.pi * 0.45 * S / n_sectors)) * n_sectors  # 90-deg circle r ~ 0.45 S
    step = 1.0 / (0.29 * S)                                             # dr/dtheta ~ 0.29 S /rad
    n_rad = int(math.radians(band_deg) * 2 / step) | 1
    delta = (np.arange(n_rad) - n_rad // 2) * step
    az = (np.arange(n_az) + 0.5) / n_az * 2 * math.pi
    dl, ph = np.meshgrid(delta, az, indexing="ij")
    dirs = np.stack([np.cos(dl) * np.cos(ph), np.cos(dl) * np.sin(ph), np.sin(dl)], -1)
    _, dbg = L.sample_sphere(sbs, lenses, dirs.reshape(-1, 3), inv_dist=inv_dist, debug=True)
    c0 = dbg["c0"].reshape(n_rad, n_az, 3)
    c1 = dbg["c1"].reshape(n_rad, n_az, 3)
    both = ((dbg["valid"][0] > 0.999) & (dbg["valid"][1] > 0.999)).reshape(n_rad, n_az)
    w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    b0, b1 = _bandpass(c0 @ w), _bandpass(c1 @ w)
    m = max_shift + 8
    core = slice(m, n_rad - m)
    upper = np.sin(ph) > 0
    res: dict = {"step_deg": math.degrees(step)}
    for name, sel in (("all", both), ("upper", both & upper), ("lower", both & ~upper)):
        sel = sel.copy()
        sel[:m] = sel[-m:] = False
        res[name] = float(np.abs(c0[sel] - c1[sel]).mean()) if sel.any() else float("nan")
    # per-sector normalised cross-correlation of band-passed luminance, at zero
    # shift and at the best integer shift (= residual misalignment in lens px)
    sec = []
    sw = n_az // n_sectors
    for k in range(n_sectors):
        cols = np.arange(k * sw, (k + 1) * sw)
        a = b0[core][:, cols]
        if both[core][:, cols].mean() < 0.95:
            sec.append(None)
            continue
        ea = float((a * a).sum())
        best = (-2.0, 0, 0)
        z = 0.0
        for dy in range(-max_shift, max_shift + 1):
            bb = b1[core.start + dy: core.stop + dy]
            for dx in range(-max_shift, max_shift + 1):
                b = bb[:, (cols + dx) % n_az]
                c = float((a * b).sum()) / math.sqrt(ea * float((b * b).sum()) + 1e-9)
                if dy == 0 and dx == 0:
                    z = c
                if c > best[0]:
                    best = (c, dy, dx)
        sec.append(dict(az=(k + 0.5) * 360 / n_sectors, ncc0=z, ncc=best[0], dn=best[1], dt=best[2],
                        energy=ea / a.size))
    res["sectors"] = sec
    ok = [s for s in sec if s]
    up = [s for s in ok if 0 < s["az"] < 180]
    res["ncc0_all"] = float(np.mean([s["ncc0"] for s in ok])) if ok else float("nan")
    res["ncc0_upper"] = float(np.mean([s["ncc0"] for s in up])) if up else float("nan")
    return res


def fmt_metric(r: dict, sectors: bool = False) -> str:
    out = (f"MAD all={r['all']:5.2f} upper={r['upper']:5.2f} lower={r['lower']:5.2f} | "
           f"NCC0 all={r['ncc0_all']:.3f} upper={r['ncc0_upper']:.3f}")
    if sectors:
        out += "\n      sectors (az: ncc@0 -> best ncc @ shift normal,tangential px):  " + "  ".join(
            f"{s['az']:.0f}:{s['ncc0']:.2f}->{s['ncc']:.2f}@{s['dn']:+d},{s['dt']:+d}" for s in r["sectors"] if s)
    return out


# ------------------------------------------------------------------------------ main
def candidates(meta: dict, S: int) -> list[tuple[str, list]]:
    """Alternative interpretations to compare."""
    out = []

    def add(name, **kw):
        try:
            out.append((name, L.lenses_from_calibration(meta, S, **kw)))
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: failed: {e}")

    add("v6 (111) reversed+crop [default]")
    add("v6 track order NOT reversed", track_reversed=False)
    add("v6 no window crop", window_crop=False)
    add("v3 (54)", prefer=(54,))
    add("v2 (53)", prefer=(53,))
    add("v1 (5) equidistant", prefer=(5,))
    # sign / convention perturbations of the extrinsics (should all be worse)
    base = L.lenses_from_calibration(meta, S)
    for label, flip in (("negated yaw", (-1, 1, 1)), ("negated pitch", (1, -1, 1)),
                        ("roll mirrored about 90", (1, 1, -1))):
        alt = []
        for lens in base:
            ypr = lens.info["ypr"]
            y, p, r = ypr[0] * flip[0], ypr[1] * flip[1], (90 + (ypr[2] - 90) * flip[2])
            n = 2
            Rv = L._vendor_rotation((y, p, r), lens.calib_index, n)
            front = base[0].calib_index
            B = np.diag([1.0, -1.0, 1.0]) @ L._vendor_rotation((0, 0, 90), front, n)
            nl = lens.scaled(lens.size)
            nl.R = Rv @ B.T
            alt.append(nl)
        out.append((label, alt))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--time", "-t", type=float, nargs="+", default=[1.0])
    ap.add_argument("--lens-size", type=int, default=None, help="downscale lenses to S px")
    ap.add_argument("--out", default=None, help="output directory for images")
    ap.add_argument("--width", type=int, default=4096, help="equirect width")
    ap.add_argument("--blend", type=float, default=L.DEFAULT_BLEND_DEG, help="seam feather (deg)")
    ap.add_argument("--dist", nargs="+", default=[str(L.DEFAULT_STITCH_DISTANCE)],
                    help="stitch distance(s) in m ('inf' allowed); the first is used for images")
    ap.add_argument("--compare", action="store_true", help="compare candidate interpretations")
    ap.add_argument("--rect", action="store_true", help="also render 90deg views at +z / -z")
    ap.add_argument("--no-equirect", action="store_true")
    ap.add_argument("--sectors", action="store_true", help="print per-sector residual shifts")
    args = ap.parse_args(argv)

    meta = read_metadata(args.file)
    print(f"{os.path.basename(args.file)}: {meta.get(2)} fw {meta.get(3)}  "
          f"multi_track_order(80)={meta.get(80)} stream_type(131)={meta.get(131)} "
          f"window_crop(27)={L.parse_window_crop(meta[27]) if isinstance(meta.get(27), bytes) else None}")
    tag = os.path.splitext(os.path.basename(args.file))[0]
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    for t in args.time:
        t0 = time.time()
        sbs = extract_sbs(args.file, t, args.lens_size)
        S = sbs.shape[0]
        print(f"\n== t={t}s  S={S}  (decode {time.time() - t0:.1f}s)")
        lenses = L.lenses_from_calibration(meta, S)
        for lens in lenses:
            print("  " + lens.describe())

        dists = [float(d) for d in args.dist]
        if args.compare:
            inv0 = 0.0 if math.isinf(dists[0]) else 1.0 / dists[0]
            print(f"  candidates at stitch distance {dists[0]:g} m:")
            for name, ls in candidates(meta, S):
                r = seam_metric(sbs, ls, inv_dist=inv0)
                print(f"  {name:34s} {fmt_metric(r, sectors=True)}")

        for d in dists:
            inv = 0.0 if math.isinf(d) else 1.0 / d
            r = seam_metric(sbs, lenses, inv_dist=inv)
            print(f"  dist={d:>5g} m  {fmt_metric(r, sectors=args.sectors)}")

        if args.out:
            inv = 0.0 if math.isinf(dists[0]) else 1.0 / dists[0]
            if not args.no_equirect:
                t1 = time.time()
                eq = L.stitch_equirect(sbs, lenses, args.width, inv_dist=inv, blend_deg=args.blend)
                p = os.path.join(args.out, f"{tag}_t{t:g}_equirect.jpg")
                write_image(p, eq)
                print(f"  wrote {p} ({time.time() - t1:.1f}s)")
            if args.rect:
                for name, fwd, right in (("front_+z", (0, 0, 1), (1, 0, 0)), ("back_-z", (0, 0, -1), (-1, 0, 0))):
                    img = render_dirs(sbs, lenses, rect_dirs(1600, 1200, 90, fwd, right, (0, 1, 0)), inv,
                                      args.blend)
                    p = os.path.join(args.out, f"{tag}_t{t:g}_rect_{name}.jpg")
                    write_image(p, img)
                    print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
