"""Insta360 dual-fisheye lens model (calibration parsing, projection, stitching).

Pure numpy; no Qt / GL imports.  The GLSL in :data:`GLSL_LENS` is an exact port of
:func:`project` / :func:`sample_sphere` so the preview shader and offline tools agree.

Calibration source
------------------
Insta360 cameras store per-lens calibration ("offset") strings in the protobuf
metadata record (id 0x101) of the ``.insv`` trailer.  Field numbers / meaning follow
AdrianEddy/telemetry-parser (``src/insta360/extra_info.rs``, ``rig.rs``) and
video-types ``geometry.rs`` (``LensModel::Mei``), and were confirmed on X5 footage
with ``tools/lens_check.py`` (seam alignment):

  ====== ============ ==========================================================
  field  name          per-lens tokens (string = ``N_<lens0>_<lens1>_..._flags``)
  ====== ============ ==========================================================
  111    offset_v6     xi fx fy cx cy yaw pitch roll tx ty tz d0..d12 W H type
  112    orig. v6      (same; factory value, used if 111 is absent)
  54/56  offset_v3     xi fx fy cx cy yaw pitch roll tx ty tz k1 k2 k3 p1 p2 W H type
  53/55  offset_v2     radius cx cy yaw pitch roll tx ty tz c0..c3 W H type
  5/17   offset (v1)   radius cx cy yaw pitch roll   (then W H flags once at the end)
  ====== ============ ==========================================================

* The last token is a packed ``flags`` int: version = flags >> 16 (0=v1, 2, 3, 6),
  byte 1 = "x" (5 => lens 0 is mirrored), low byte = lens type for v1 strings.
* Pixel values are in a side-by-side *calibration* frame W x H (e.g. 10752 x 5376,
  two 5376^2 lenses); lens k's cx is offset by k*W/N.  Calibration pixel centres are
  at integer coordinates (OpenCV convention).
* ``window_crop_info`` (field 27: src_w, src_h, dst_w, dst_h, off_x, off_y) says the
  recorded picture is a crop of the calibrated window (X5: 5376^2 -> 5312^2, then
  scaled to 3840^2).  Ignoring it mis-scales the focal length by 1.2 %.
* Track order: on X4/X5/X6 files whose ``pano_record_multi_track_order`` (field 80)
  is TRACK0_STREAM10 (=1), calibration lens 0 is stored in video track **1** (the
  rider-facing lens on the sample) and calibration lens 1 in track 0.

Projection models (camera frame: x right, y down, z = optical axis, image as
recorded i.e. a non-mirrored photo):

* ``MODEL_MEI`` (v3 / v6, "unified sphere" + "RadtanPro" distortion)::

      m  = (X, Y) / (xi*|P| + Z)
      r2 = |m|^2
      R  = 1 + d0 r2 + d1 r2^2 + d2 r2^3 + d3 r2^4 + d4 r2^5
      xd = mx R + (r2 + 2mx^2)(d5 + d7 r2) + 2 mx my (d6 + d8 r2) + d9 r2 + d11 r2^2
      yd = my R + (r2 + 2my^2)(d6 + d8 r2) + 2 mx my (d5 + d7 r2) + d10 r2 + d12 r2^2
      u  = cx + fx xd,  v = cy + fy yd

  v3's OpenCV order (k1 k2 k3 p1 p2) maps to d0=k1 d1=k2 d2=k3 d5=p2 d6=p1.
* ``MODEL_POLY`` (v2 / v1 fallback): equidistant-style
  ``r = f * theta * (c0 + c1 theta + c2 theta^2 + c3 theta^3 + c4 theta^4)``.  v1
  strings carry no distortion, so they use plain equidistant (c0=1) with f chosen so
  the stored image-circle radius corresponds to the lens's half field (~100 deg);
  this is approximate (older X2/X3-era footage; a few px of seam error).

Extrinsics: the vendor matrix ``V = Ry(pitch+90) Rz(yaw) Rx(roll) [Rz(180) for
calibration lens 0 of a 2-lens body]`` maps a vendor-world vector into the camera
(angles in degrees; standard right-hand active rotations).  The ideal pose is
yaw=pitch=0, roll=90.  ``t`` = camera origin in metres in the rig frame (the
camera frame of the ideal calibration lens 0); |t| ~ 32 mm on the X5.

Coordinate contract used by the app
-----------------------------------
* **Body frame**: +z = optical axis of the lens in the *left* half of the
  side-by-side frame (stream 0:v:0, "lens 0"), +x = right and +y = up as seen in
  that lens's (non-mirrored) image.  NB: with "right/up" taken from a normal
  photograph and +z looking *into* the scene this frame is, physically, a
  left-handed (DirectX/Unity-like) one; that is exactly what makes a renderer that
  maps screen-right -> +x, screen-up -> +y, view -> +z produce a non-mirrored image.
  The lens-1 (right half) optical axis is ~ -z.  The origin is the midpoint between
  the two optical centres.
* **Side-by-side frame**: (2S) x S, lens 0 in x in [0, S), lens 1 in [S, 2S).
  Pixel coordinates used here (``uv_px``, GLSL ``px``) are *continuous* with the
  origin at the top-left **corner** of the frame: pixel (i, j) covers
  [i, i+1) x [j, j+1) and its centre is at (i+0.5, j+0.5).  So for a GL texture,
  ``texture(tex, px / vec2(2S, S))`` samples exactly the right place.
* ``Lens.R`` is body -> camera (camera = x right, y down, z optical axis).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "MODEL_MEI", "MODEL_POLY", "Lens", "OffsetLens", "Offset", "WindowCrop",
    "parse_offset", "parse_window_crop", "lenses_from_calibration", "project",
    "sample_sphere", "stitch_equirect", "equirect_dirs", "rig_uniforms",
    "GLSL_LENS", "DEFAULT_BLEND_DEG", "DEFAULT_STITCH_DISTANCE", "OFFSET_FIELD_PREFERENCE",
]

MODEL_MEI = 0   # unified sphere (xi) + RadtanPro / Brown distortion  (offset v3, v6)
MODEL_POLY = 1  # theta polynomial / equidistant                   (offset v2, v1)

#: Protobuf fields holding offset strings, in order of preference (newest model
#: first, the possibly-refined value before the factory "original_" copy).
OFFSET_FIELD_PREFERENCE = (111, 112, 54, 56, 53, 55, 5, 17)

#: Default full width of the feathered seam (degrees of arc across the seam).
DEFAULT_BLEND_DEG = 6.0
#: Default distance (m) at which the two lenses are made to agree.  The X5 lenses
#: are ~32 mm apart along the axis, so objects at distance D are off by
#: ~0.032 * |1/D - 1/D_stitch| rad (~1 px per 0.01 m^-1 at S=3840; ~10 px for
#: objects at 1 m).  30 m was the best compromise over three outdoor clips
#: (15 m best for roadside trees, inf best for open landscape).
DEFAULT_STITCH_DISTANCE = 30.0
#: Validity fades to 0 over this many degrees below a lens's field limit ...
THETA_FEATHER_DEG = 1.0
#: ... and over this fraction of S inside the image border / image circle.
EDGE_FEATHER = 0.003
#: Pixels kept clear of the lens image border so bilinear filtering never mixes
#: in the neighbouring lens of the side-by-side frame.
EDGE_GUARD_PX = 1.0

# Bodies whose two-track files may store the lenses in reversed track order
# (telemetry-parser StreamLayout::of, TRACK_ORDER_BODIES).
_TRACK_ORDER_BODIES = ("Insta360 X4", "Insta360 X5", "Insta360 X4 Air", "Insta360 X6",
                       "Antigravity A1", "Insta360 DM")
_MIRRORED_LENS_0 = 5


# --------------------------------------------------------------------------------------
# Rotation helpers (standard right-handed active rotations, angles in radians)
# --------------------------------------------------------------------------------------
def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def _vendor_rotation(ypr_deg: Sequence[float], calib_index: int, num_lenses: int) -> np.ndarray:
    """Insta360 world -> camera matrix for one lens (see module doc)."""
    yaw, pitch, roll = (math.radians(a) for a in ypr_deg)
    r = _ry(pitch + math.pi / 2) @ _rz(yaw) @ _rx(roll)
    if calib_index == 0 and num_lenses == 2:
        # The 180 deg between the two lenses is not in the string; lens 0 gets it.
        r = r @ _rz(math.pi)
    return r


# Built-in r(theta) polynomials for v1-only lens types, theta in DEGREES:
# r ~ c1 th + c2 th^2 + c3 th^3 + c4 th^4, scaled so r(half field) = stored radius.
# Source: telemetry-parser src/insta360/rig_v1_coefficients.rs (MIT OR Apache-2.0,
# transcribed there from Insta360 Studio).  Other types fall back to equidistant.
_V1_POLY_DEG = {
    19: (0.024134, -7.4557e-05, 2.0846e-06, -1.4576e-08),
    33: (0.024134, -7.4557e-05, 2.0846e-06, -1.4576e-08),
    27: (0.023693, -5.9584e-05, 1.8402e-06, -1.4809e-08),
    38: (0.024336, -7.55532e-05, 2.13171e-06, -1.5040305e-08),
    39: (0.0236785, -5.894477e-05, 1.810191e-06, -1.4521993e-08),
    40: (0.0259398, -7.3377467e-05, 2.2925e-06, -1.7776969e-08),
    41: (0.02413266, -7.451592e-05, 2.0839511e-06, -1.4573211e-08),
    43: (0.02586, -8.1e-05, 2.41e-06, -1.819e-08),
    51: (0.024446313655691, -7.9118706055e-05, 2.24180908e-06, -1.5675326e-08),
    70: (0.02235, -5.382e-05, 2.001e-06, -1.392e-08),
    71: (0.02249, -5.79e-05, 1.932e-06, -1.295e-08),
    83: (0.024, -6.316e-05, 2.013e-06, -1.456e-08),
}


def _v1_poly_rad(lens_type: int) -> tuple[float, ...]:
    """MODEL_POLY coefficients c0..c4 (r = theta * sum c_k theta^k, theta in rad)."""
    c = _V1_POLY_DEG.get(lens_type)
    if c is None:
        return (1.0, 0.0, 0.0, 0.0, 0.0)                 # equidistant
    k = 180.0 / math.pi
    return tuple(c[i] * k ** (i + 1) for i in range(4)) + (0.0,)


def _half_field_deg(lens_type: int) -> float:
    """Usable half field of view by lens type (telemetry-parser class_half_field_deg)."""
    if lens_type in (19, 33, 38, 40, 41, 44, 70, 71, 85, 113, 131, 142, 149, 150, 193):
        return 100.0
    if lens_type in (140, 141, 156):
        return 97.5
    return 95.0


# --------------------------------------------------------------------------------------
# Offset string parsing (calibration-frame values, no scaling)
# --------------------------------------------------------------------------------------
@dataclass
class OffsetLens:
    """One lens of an offset string, in calibration-frame pixels (lens-local cx)."""
    model: int
    fx: float
    fy: float
    cx: float                 # lens-local: already minus index * frame_w
    cy: float
    ypr: tuple[float, float, float]
    t: tuple[float, float, float]
    xi: float = 0.0
    coeffs: tuple[float, ...] = ()   # MEI: d0..d12 ; POLY: c0..c4
    radius: float = 0.0       # v1/v2 image-circle radius (0 = unknown)
    lens_type: int = 0


@dataclass
class Offset:
    version: int              # 1, 2, 3 or 6
    x: int                    # flags byte 1 (5 => mirrored lens 0)
    width: int                # calibration frame (all lenses side by side)
    height: int
    lenses: list[OffsetLens]
    source: str = ""

    @property
    def frame_w(self) -> float:
        return self.width / len(self.lenses)


@dataclass
class WindowCrop:
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    off_x: int = 0
    off_y: int = 0


def _poly_theta(c: Sequence[float], theta: float) -> float:
    return theta * sum(ci * theta ** i for i, ci in enumerate(c))


def parse_offset(s: str) -> Offset:
    """Parse an Insta360 offset string (v1, v2, v3 or v6).  Raises ValueError."""
    tok = s.strip().split("_")
    vals = [float(t) for t in tok]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("non-finite token in offset string")
    flags = int(vals[-1])
    gen = flags >> 16
    x = (flags >> 8) & 0xFF
    num = int(vals[0])
    if not 1 <= num <= 8:
        raise ValueError(f"bad lens count {num}")
    per = {0: 6, 2: 16, 3: 19, 6: 27}.get(gen)
    if per is None:
        raise ValueError(f"unsupported offset version {gen}")
    expected = num * per + (4 if gen == 0 else 2)
    if len(vals) != expected:
        raise ValueError(f"offset v{gen or 1}: {len(vals)} tokens, expected {expected}")

    lenses: list[OffsetLens] = []
    if gen == 0:                                       # ---- v1
        width, height = vals[1 + num * per], vals[2 + num * per]
        lens_type = flags & 0xFF
        frame_w = width / num
        th = math.radians(_half_field_deg(lens_type))
        c = _v1_poly_rad(lens_type)
        for i in range(num):
            r, cx, cy, ya, pi, ro = vals[1 + i * per: 1 + (i + 1) * per]
            f = r / _poly_theta(c, th)                 # r(theta_max) = stored radius
            lenses.append(OffsetLens(MODEL_POLY, f, f, cx - i * frame_w, cy, (ya, pi, ro),
                                     (0.0, 0.0, 0.0), coeffs=c, radius=r, lens_type=lens_type))
        return Offset(1, x, int(width), int(height), lenses, s)

    width = height = 0.0
    for i in range(num):
        b = vals[1 + i * per: 1 + (i + 1) * per]
        width, height, lens_type = b[-3], b[-2], int(b[-1])
        frame_w = width / num
        if gen == 2:
            r, cx, cy = b[0:3]
            ypr, t, c = tuple(b[3:6]), tuple(b[6:9]), tuple(b[9:13])
            th = math.radians(_half_field_deg(lens_type))
            f = r / _poly_theta(c, th)
            lenses.append(OffsetLens(MODEL_POLY, f, f, cx - i * frame_w, cy, ypr, t,
                                     coeffs=c + (0.0,), radius=r, lens_type=lens_type))
        else:
            xi, fx, fy, cx, cy = b[0:5]
            ypr, t = tuple(b[5:8]), tuple(b[8:11])
            if gen == 3:   # OpenCV order k1 k2 k3 p1 p2 -> RadtanPro d0..d12
                k1, k2, k3, p1, p2 = b[11:16]
                d = (k1, k2, k3, 0.0, 0.0, p2, p1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                d = tuple(b[11:24])
            lenses.append(OffsetLens(MODEL_MEI, fx, fy, cx - i * frame_w, cy, ypr, t,
                                     xi=xi, coeffs=d, lens_type=lens_type))
    return Offset({2: 2, 3: 3, 6: 6}[gen], x, int(width), int(height), lenses, s)


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return r, i


def parse_window_crop(b: bytes) -> WindowCrop | None:
    """Decode ``window_crop_info`` (metadata field 27, a small protobuf message)."""
    vals = {}
    i = 0
    try:
        while i < len(b):
            k, i = _varint(b, i)
            if k & 7 != 0:
                return None
            v, i = _varint(b, i)
            if v >= 1 << 63:
                v -= 1 << 64                          # int32 fields are sign-extended
            vals[k >> 3] = v
    except IndexError:
        return None
    wc = WindowCrop(vals.get(1, 0), vals.get(2, 0), vals.get(3, 0), vals.get(4, 0),
                    vals.get(5, 0), vals.get(6, 0))
    if min(wc.src_w, wc.src_h, wc.dst_w, wc.dst_h) <= 0:
        return None
    return wc


# --------------------------------------------------------------------------------------
# Lens objects in app units
# --------------------------------------------------------------------------------------
@dataclass
class Lens:
    """One lens, scaled to a per-lens image of ``size`` x ``size`` pixels.

    Pixel values (fx, fy, cx, cy, circle) are in that lens image, corner origin
    (pixel centres at +0.5).  ``fx`` is negative for a mirrored lens.
    """
    slot: int                 # position in the side-by-side frame (0 = left half)
    calib_index: int          # lens index inside the offset string
    size: int                 # S the pixel values refer to
    model: int                # MODEL_MEI or MODEL_POLY
    fx: float
    fy: float
    cx: float
    cy: float
    xi: float
    coeffs: np.ndarray        # MEI: d0..d12 ; POLY: c0..c4 (padded to 13)
    R: np.ndarray             # 3x3 body -> camera
    center: np.ndarray        # optical centre, body frame, metres
    max_theta: float          # usable half field (rad)
    circle: tuple[float, float, float] = (0.0, 0.0, 0.0)  # valid image circle (cx, cy, r) px, r=0: none
    version: int = 0
    lens_type: int = 0
    mirror: bool = False
    stitch_distance: float = DEFAULT_STITCH_DISTANCE   # m; inf = pure rotation
    blend_deg: float = DEFAULT_BLEND_DEG
    info: dict = field(default_factory=dict)

    @property
    def axis(self) -> np.ndarray:
        """Optical axis in the body frame."""
        return self.R[2].copy()

    def scaled(self, size: int) -> "Lens":
        s = size / self.size
        c = self.circle
        return Lens(self.slot, self.calib_index, size, self.model, self.fx * s, self.fy * s,
                    self.cx * s, self.cy * s, self.xi, self.coeffs.copy(), self.R.copy(),
                    self.center.copy(), self.max_theta, (c[0] * s, c[1] * s, c[2] * s),
                    self.version, self.lens_type, self.mirror, self.stitch_distance,
                    self.blend_deg, dict(self.info))

    @property
    def inv_dist(self) -> float:
        d = self.stitch_distance
        return 0.0 if not d or math.isinf(d) else 1.0 / d

    def uniforms(self) -> dict[str, Any]:
        """Values for :data:`GLSL_LENS`, keyed by full GLSL name (``u_lens_xx[slot]``).

        All pixel quantities are normalised by S, so they are valid for any decoded
        frame size; the host sets ``u_lens_size`` to the current S in pixels.
        Vectors are tuples of python floats (set with glUniform{3,4}fv /
        QOpenGLShaderProgram.setUniformValue(name, QVector4D(*v)) etc.); u_lens_type
        is an int.  The rig-wide ``u_lens_inv_dist`` / ``u_lens_blend`` are included
        too (from ``stitch_distance`` / ``blend_deg``) so merging the dicts of both
        lenses yields a complete set.
        """
        S = float(self.size)
        d = [float(v) for v in self.coeffs] + [0.0] * (13 - len(self.coeffs))
        i = self.slot
        R = self.R
        cr = self.circle
        return {
            f"u_lens_rx[{i}]": tuple(float(v) for v in R[0]),
            f"u_lens_ry[{i}]": tuple(float(v) for v in R[1]),
            f"u_lens_rz[{i}]": tuple(float(v) for v in R[2]),
            f"u_lens_center[{i}]": tuple(float(v) for v in self.center),
            f"u_lens_fc[{i}]": (self.fx / S, self.fy / S, self.cx / S, self.cy / S),
            f"u_lens_type[{i}]": int(self.model),
            f"u_lens_param[{i}]": (float(self.xi), d[4], float(self.max_theta)),
            f"u_lens_radial[{i}]": (d[0], d[1], d[2], d[3]),
            f"u_lens_decenter[{i}]": (d[5], d[6], d[7], d[8]),
            f"u_lens_prism[{i}]": (d[9], d[10], d[11], d[12]),
            f"u_lens_circle[{i}]": (cr[0] / S, cr[1] / S, cr[2] / S),
            "u_lens_inv_dist": float(self.inv_dist),
            "u_lens_blend": float(math.radians(self.blend_deg)),
        }

    def describe(self) -> str:
        ypr = self.info.get("ypr")
        return (f"slot {self.slot} <- calib lens {self.calib_index} (v{self.version}, "
                f"{'Mei' if self.model == MODEL_MEI else 'poly'}): S={self.size} "
                f"fx={self.fx:.2f} fy={self.fy:.2f} cx={self.cx:.2f} cy={self.cy:.2f} "
                f"xi={self.xi:g} maxθ={math.degrees(self.max_theta):.1f}° ypr={ypr} "
                f"axis={np.round(self.axis, 5).tolist()} centre_mm={np.round(self.center * 1e3, 2).tolist()}")


def _select_offset(meta: Mapping[int, Any] | str, prefer: Sequence[int] | None) -> Offset:
    if isinstance(meta, str):
        return parse_offset(meta)
    errors = []
    for fnum in (prefer or OFFSET_FIELD_PREFERENCE):
        s = meta.get(fnum)
        if isinstance(s, bytes):
            s = s.decode("ascii", "replace")
        if not isinstance(s, str) or not s.strip():
            continue
        try:
            off = parse_offset(s)
        except (ValueError, IndexError) as e:
            errors.append(f"field {fnum}: {e}")
            continue
        off.source = f"field {fnum}"
        return off
    raise ValueError("no usable offset string" + (": " + "; ".join(errors) if errors else ""))


def _auto_track_reversed(meta: Mapping[int, Any] | str) -> bool:
    if isinstance(meta, str):
        return False
    order = meta.get(80)                        # pano_record_multi_track_order
    if order != 1:                              # 1 = TRACK0_STREAM10
        return False
    model = meta.get(2)
    if isinstance(model, bytes):
        model = model.decode("ascii", "replace")
    return model is None or model in _TRACK_ORDER_BODIES


def lenses_from_calibration(meta: Mapping[int, Any] | str, lens_size: int, *,
                            track_reversed: bool | None = None,
                            window_crop: WindowCrop | bytes | None | bool = None,
                            prefer: Sequence[int] | None = None,
                            stitch_distance: float = DEFAULT_STITCH_DISTANCE,
                            blend_deg: float = DEFAULT_BLEND_DEG) -> list[Lens]:
    """Build the two :class:`Lens` objects (index = side-by-side slot) for a clip.

    ``meta``: either one offset string, or the decoded metadata record as
    ``{field_number: value}`` (strings for offset fields; optionally 2 = camera model
    name, 27 = window_crop_info bytes, 80 = pano_record_multi_track_order int).
    ``lens_size``: per-lens size S (pixels) the returned pixel params refer to.
    ``track_reversed``: True if calibration lens 0 is stored in video track 1
    (None = auto from fields 80/2; X5 files are reversed).
    ``window_crop``: crop of the calibrated window recorded in the video (None =
    take field 27 from ``meta`` if present, False = ignore).
    ``stitch_distance`` (m, inf = infinity) / ``blend_deg``: rig defaults carried on
    the lenses and emitted by :meth:`Lens.uniforms`.

    IMPORTANT: for X4/X5-era files pass the metadata with fields 2, 27 and 80
    (not just the offset strings): without them the lens<->track assignment and
    the 5376->5312 window crop are unknown and the stitch is badly misaligned.
    """
    off = _select_offset(meta, prefer)
    n = len(off.lenses)
    if n != 2:
        raise ValueError(f"expected a 2-lens body, got {n} lenses")
    if (not isinstance(meta, str) and off.version in (3, 6)
            and (track_reversed is None and 80 not in meta or window_crop is None and 27 not in meta)):
        warnings.warn("lens calibration: metadata fields 80 (track order) / 27 (window crop) "
                      "missing; X4/X5 footage will be misaligned. Pass the full metadata dict.",
                      stacklevel=2)
    if track_reversed is None:
        track_reversed = _auto_track_reversed(meta)
    if window_crop is None and not isinstance(meta, str):
        window_crop = meta.get(27)
    if isinstance(window_crop, (bytes, bytearray)):
        window_crop = parse_window_crop(bytes(window_crop))
    if window_crop is False:
        window_crop = None

    # ---- calibration pixels -> picture pixels -------------------------------------
    frame_w, frame_h = off.frame_w, float(off.height)
    shift_x = shift_y = 0.0
    k_cal = 1.0                                    # calibration px -> window px
    pic_w = frame_w                                # window size that maps onto S
    if (window_crop is not None and frame_w * window_crop.src_h == frame_h * window_crop.src_w):
        wc = window_crop
        k_cal = wc.src_w / frame_w
        # telemetry-parser Offset::windowed: c' = k (c + .5) - .5 - (src - dst)/2 - off
        shift_x = 0.5 * (wc.src_w - wc.dst_w) + wc.off_x
        shift_y = 0.5 * (wc.src_h - wc.dst_h) + wc.off_y
        pic_w = wc.dst_w
    s = lens_size / pic_w                          # window px -> picture px

    def to_pic_x(c: float) -> float:              # pixel-centre coords -> corner-origin picture coords
        return ((k_cal * (c + 0.5) - 0.5 - shift_x) + 0.5) * s

    def to_pic_y(c: float) -> float:
        return ((k_cal * (c + 0.5) - 0.5 - shift_y) + 0.5) * s

    # Optional valid image circle from the v1 string (same calibration frame only).
    circles: list[tuple[float, float, float] | None] = [None, None]
    if not isinstance(meta, str):
        for fnum in (5, 17):
            v1s = meta.get(fnum)
            if not isinstance(v1s, str):
                continue
            try:
                v1 = parse_offset(v1s)
            except (ValueError, IndexError):
                continue
            if len(v1.lenses) == n and (v1.width, v1.height) == (off.width, off.height):
                circles = [(to_pic_x(l.cx), to_pic_y(l.cy), l.radius * k_cal * s) for l in v1.lenses]
                break
    if off.version in (1, 2):
        circles = [(to_pic_x(l.cx), to_pic_y(l.cy), l.radius * k_cal * s) for l in off.lenses]

    # ---- frames -----------------------------------------------------------------
    # slot 0 (left half of the side-by-side frame) is the body-front lens.
    calib_of_slot = [1, 0] if track_reversed else [0, 1]
    F = np.diag([1.0, -1.0, 1.0])                  # camera (y down) -> body (y up)
    # body <- vendor world: the ideal pose (yaw=pitch=0, roll=90) of the front lens.
    B = F @ _vendor_rotation((0.0, 0.0, 90.0), calib_of_slot[0], n)
    # rig frame of the translations = camera frame of ideal calibration lens 0.
    rig = _vendor_rotation((0.0, 0.0, 90.0), 0, n)
    body_from_rig = B @ rig.T
    centers = [body_from_rig @ np.asarray(l.t, float) for l in off.lenses]
    mid = 0.5 * (centers[0] + centers[1])

    out: list[Lens] = []
    for slot, ci in enumerate(calib_of_slot):
        L = off.lenses[ci]
        Rv = _vendor_rotation(L.ypr, ci, n)
        R = Rv @ B.T                               # body -> camera
        mirror = ci == 0 and off.x == _MIRRORED_LENS_0
        fx = L.fx * k_cal * s * (-1.0 if mirror else 1.0)
        circ = circles[ci] or (0.0, 0.0, 0.0)
        coeffs = np.zeros(13)
        coeffs[:len(L.coeffs)] = L.coeffs
        out.append(Lens(
            slot=slot, calib_index=ci, size=int(lens_size), model=L.model,
            fx=fx, fy=L.fy * k_cal * s, cx=to_pic_x(L.cx), cy=to_pic_y(L.cy), xi=L.xi,
            coeffs=coeffs, R=R, center=centers[ci] - mid,
            max_theta=math.radians(_half_field_deg(L.lens_type)), circle=circ,
            version=off.version, lens_type=L.lens_type, mirror=mirror,
            stitch_distance=stitch_distance, blend_deg=blend_deg,
            info={"source": off.source, "ypr": L.ypr, "t": L.t, "track_reversed": track_reversed,
                  "window_crop": window_crop},
        ))
    return out


# --------------------------------------------------------------------------------------
# Projection (numpy) -- keep in sync with GLSL_LENS
# --------------------------------------------------------------------------------------
def project(lens: Lens, dirs: np.ndarray, inv_dist: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project body-frame directions into ``lens``'s image.

    ``dirs``: (N, 3) unit vectors (body frame).  ``inv_dist``: 1 / stitching
    distance in 1/m (0 = infinity: pure rotation, ignores the lens offset).
    Returns ``uv_px`` (N, 2) in the lens image of size ``lens.size`` (corner origin,
    not offset into the side-by-side frame) and ``theta`` (N,) = angle from that
    lens's optical axis, radians.  Points beyond ``lens.max_theta`` are still
    projected (caller decides validity).
    """
    d = np.asarray(dirs, float)
    if inv_dist:
        d = d - lens.center * inv_dist
    p = d @ lens.R.T
    X, Y, Z = p[..., 0], p[..., 1], p[..., 2]
    rho = np.hypot(X, Y)
    theta = np.arctan2(rho, Z)
    k = lens.coeffs
    if lens.model == MODEL_MEI:
        denom = lens.xi * np.sqrt(rho * rho + Z * Z) + Z
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        mx, my = X / denom, Y / denom
        r2 = mx * mx + my * my
        radial = 1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))))
        a = k[5] + k[7] * r2
        b = k[6] + k[8] * r2
        xy2 = 2 * mx * my
        xd = mx * radial + (r2 + 2 * mx * mx) * a + xy2 * b + k[9] * r2 + k[11] * r2 * r2
        yd = my * radial + (r2 + 2 * my * my) * b + xy2 * a + k[10] * r2 + k[12] * r2 * r2
    else:
        poly = theta * (k[0] + theta * (k[1] + theta * (k[2] + theta * (k[3] + theta * k[4]))))
        safe = np.where(rho > 1e-12, rho, 1.0)
        xd = np.where(rho > 1e-12, X / safe * poly, 0.0)
        yd = np.where(rho > 1e-12, Y / safe * poly, 0.0)
    uv = np.stack([lens.cx + lens.fx * xd, lens.cy + lens.fy * yd], axis=-1)
    return uv, theta


def _validity(lens: Lens, uv: np.ndarray, theta: np.ndarray, S: float) -> np.ndarray:
    """Soft validity in [0, 1]; 0 = never sample.  ``uv`` in pixels of an S image."""
    v = np.clip((lens.max_theta - theta) / math.radians(THETA_FEATHER_DEG), 0.0, 1.0)
    e = np.minimum(np.minimum(uv[..., 0], S - uv[..., 0]), np.minimum(uv[..., 1], S - uv[..., 1]))
    v = v * np.clip((e - EDGE_GUARD_PX) / (EDGE_FEATHER * S), 0.0, 1.0)
    cxn, cyn, rn = (c / lens.size for c in lens.circle)
    if rn > 0:
        dc = rn * S - np.hypot(uv[..., 0] - cxn * S, uv[..., 1] - cyn * S) - EDGE_GUARD_PX
        v = v * np.clip(dc / (EDGE_FEATHER * S), 0.0, 1.0)
    return v


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def bilinear(img: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Bilinear sample ``img`` (H, W, C) at corner-origin pixel coords px (N, 2) -> (N, C) float32."""
    H, W = img.shape[:2]
    x = px[..., 0] - 0.5
    y = px[..., 1] - 0.5
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = (x - x0).astype(np.float32)[..., None]
    fy = (y - y0).astype(np.float32)[..., None]
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x1].astype(np.float32)
    c = img[y1, x0].astype(np.float32)
    d = img[y1, x1].astype(np.float32)
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return top + (bot - top) * fy


def sample_sphere(sbs: np.ndarray, lenses: Sequence[Lens], dirs: np.ndarray, *,
                  inv_dist: float | None = None, blend_deg: float | None = None,
                  debug: bool = False):
    """numpy twin of GLSL ``sample_sphere``: colour seen along body ``dirs`` (N, 3).

    ``sbs``: side-by-side frame (S, 2S, C), any S.  ``inv_dist`` (1/m) and
    ``blend_deg`` default to the lenses' ``stitch_distance`` / ``blend_deg``.
    Returns (N, C) float32 (same value range as ``sbs``); with ``debug`` also a
    dict of per-lens samples/weights.
    """
    if inv_dist is None:
        inv_dist = lenses[0].inv_dist
    if blend_deg is None:
        blend_deg = lenses[0].blend_deg
    S = sbs.shape[0]
    assert sbs.shape[1] == 2 * S, "side-by-side frame must be (S, 2S, C)"
    d = np.asarray(dirs, float)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    uv, th, val = [], [], []
    for L in lenses:
        p, t = project(L, d, inv_dist)
        p = p * (S / L.size)
        uv.append(p)
        th.append(t)
        val.append(_validity(L, p, t, S))
    hw = 0.5 * math.radians(blend_deg if blend_deg > 0 else DEFAULT_BLEND_DEG)
    s0 = _smoothstep(-hw, hw, 0.5 * (th[1] - th[0]))
    w0 = val[0] * (s0 + 1e-6)
    w1 = val[1] * (1.0 - s0 + 1e-6)
    ws = w0 + w1
    ok = ws > 0
    w0 = np.where(ok, w0 / np.where(ok, ws, 1), 0.0).astype(np.float32)
    w1 = np.where(ok, w1 / np.where(ok, ws, 1), 0.0).astype(np.float32)
    c0 = bilinear(sbs, uv[0])
    c1 = bilinear(sbs, uv[1] + np.array([S, 0.0]))
    out = c0 * w0[..., None] + c1 * w1[..., None]
    if debug:
        return out, {"uv": uv, "theta": th, "valid": val, "w0": w0, "w1": w1, "c0": c0, "c1": c1,
                     "seam_x": 0.5 * (th[1] - th[0])}
    return out


def equirect_dirs(out_w: int, out_h: int | None = None) -> np.ndarray:
    """Body directions (H, W, 3) for an equirectangular image: centre = +z,
    right edge -> +x at lon=+90 deg, top = +y (pixel centres)."""
    out_h = out_h or out_w // 2
    return _rows(out_w, out_h, 0, out_h)


def stitch_equirect(sbs_rgb: np.ndarray, lenses: Sequence[Lens], out_w: int, *,
                    inv_dist: float | None = None, blend_deg: float | None = None,
                    rows_per_chunk: int = 128) -> np.ndarray:
    """Stitch a side-by-side frame (S, 2S, 3) into an equirect (out_w/2, out_w, 3).

    Output dtype matches the input (uint8 rounded/clipped).  Centre of the output =
    body +z (front lens), right = +x, top = +y.
    """
    out_h = out_w // 2
    out = np.empty((out_h, out_w, sbs_rgb.shape[2]), np.float32)
    for r0 in range(0, out_h, rows_per_chunk):
        r1 = min(out_h, r0 + rows_per_chunk)
        d = _rows(out_w, out_h, r0, r1)
        out[r0:r1] = sample_sphere(sbs_rgb, lenses, d.reshape(-1, 3), inv_dist=inv_dist,
                                   blend_deg=blend_deg).reshape(r1 - r0, out_w, -1)
    if sbs_rgb.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(sbs_rgb.dtype, copy=False)


def _rows(out_w: int, out_h: int, r0: int, r1: int) -> np.ndarray:
    lon = (np.arange(out_w) + 0.5) / out_w * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(r0, r1) + 0.5) / out_h * np.pi
    lon, lat = np.meshgrid(lon, lat)
    cl = np.cos(lat)
    return np.stack([cl * np.sin(lon), np.sin(lat), cl * np.cos(lon)], axis=-1)


def rig_uniforms(lenses: Sequence[Lens], *, stitch_distance: float | None = None,
                 blend_deg: float | None = None, lens_size_px: float | None = None) -> dict[str, Any]:
    """All uniforms for :data:`GLSL_LENS` except ``u_lens_size`` (unless given).

    ``stitch_distance``: metres at which the two lenses are made to agree (inf =
    infinity; None = the lenses' default).  ``blend_deg``: full width of the seam
    feather (None = the lenses' default).
    """
    u: dict[str, Any] = {}
    for L in lenses:
        u.update(L.uniforms())
    if stitch_distance is not None:
        u["u_lens_inv_dist"] = 0.0 if math.isinf(stitch_distance) or stitch_distance <= 0 else 1.0 / stitch_distance
    if blend_deg is not None:
        u["u_lens_blend"] = float(math.radians(blend_deg))
    if lens_size_px is not None:
        u["u_lens_size"] = float(lens_size_px)
    return u


# --------------------------------------------------------------------------------------
# GLSL 3.30 core port.  The host must define  vec3 fetch_rgb(vec2 px)  (px = side-by-
# side frame pixels, corner origin, pixel centres at +0.5; returns linear RGB 0..1).
# --------------------------------------------------------------------------------------
GLSL_LENS = r"""
// ---- ext360 lens model (generated from ext360/lens.py; keep in sync) -----------------
// Body frame: +z = optical axis of the lens in the LEFT half of the side-by-side frame,
// +x = right, +y = up in that lens's image.  Camera frame per lens: x right, y down,
// z optical axis.  All pixel quantities except u_lens_size are normalised by S.
uniform float u_lens_size;        // S: per-lens image size in pixels of the frame being sampled
uniform float u_lens_inv_dist;    // 1 / stitching distance [1/m]; 0 = infinity
uniform float u_lens_blend;       // full width of the feathered seam [rad]; <= 0 -> 6 deg
uniform vec3  u_lens_rx[2];       // rows of the body -> camera rotation
uniform vec3  u_lens_ry[2];
uniform vec3  u_lens_rz[2];       // = optical axis in body frame
uniform vec3  u_lens_center[2];   // optical centre in body frame [m]
uniform vec4  u_lens_fc[2];       // (fx, fy, cx, cy) / S ; cx, cy in the lens's own image
uniform int   u_lens_type[2];     // 0 = Mei unified sphere + RadtanPro, 1 = theta polynomial
uniform vec3  u_lens_param[2];    // (xi, d4, max_theta [rad])
uniform vec4  u_lens_radial[2];   // d0..d3  (Mei: r^2..r^8 ; poly: c0..c3, d4 = c4)
uniform vec4  u_lens_decenter[2]; // d5..d8
uniform vec4  u_lens_prism[2];    // d9..d12
uniform vec3  u_lens_circle[2];   // valid image circle (cx, cy, r) / S ; r = 0 -> unused

const float LENS_THETA_FEATHER = 0.017453293;   // 1 deg
const float LENS_EDGE_FEATHER  = 0.003;         // fraction of S
const float LENS_EDGE_GUARD_PX = 1.0;

vec3 fetch_rgb(vec2 px);   // provided by the host shader

// Returns (u, v, theta): pixel coords inside lens i's own image (current frame pixels,
// corner origin) and the angle from lens i's optical axis.
vec3 lens_project(int i, vec3 d) {
    vec3 p = d - u_lens_center[i] * u_lens_inv_dist;
    vec3 c = vec3(dot(u_lens_rx[i], p), dot(u_lens_ry[i], p), dot(u_lens_rz[i], p));
    float rho = length(c.xy);
    float theta = atan(rho, c.z);
    vec2 xd;
    if (u_lens_type[i] == 0) {
        float denom = u_lens_param[i].x * length(c) + c.z;
        vec2 m = c.xy / (abs(denom) < 1e-12 ? 1e-12 : denom);
        float r2 = dot(m, m);
        vec4 k = u_lens_radial[i];
        float radial = 1.0 + r2 * (k.x + r2 * (k.y + r2 * (k.z + r2 * (k.w + r2 * u_lens_param[i].y))));
        vec4 dc = u_lens_decenter[i];
        vec4 pr = u_lens_prism[i];
        float a = dc.x + dc.z * r2;
        float b = dc.y + dc.w * r2;
        float xy2 = 2.0 * m.x * m.y;
        xd.x = m.x * radial + (r2 + 2.0 * m.x * m.x) * a + xy2 * b + pr.x * r2 + pr.z * r2 * r2;
        xd.y = m.y * radial + (r2 + 2.0 * m.y * m.y) * b + xy2 * a + pr.y * r2 + pr.w * r2 * r2;
    } else {
        vec4 k = u_lens_radial[i];
        float poly = theta * (k.x + theta * (k.y + theta * (k.z + theta * (k.w + theta * u_lens_param[i].y))));
        xd = rho > 1e-12 ? c.xy * (poly / rho) : vec2(0.0);
    }
    vec2 uv = u_lens_fc[i].zw + u_lens_fc[i].xy * xd;
    return vec3(uv * u_lens_size, theta);
}

// Soft validity in [0,1]; 0 means the sample must not be used.
float lens_validity(int i, vec3 p) {
    float S = u_lens_size;
    float v = clamp((u_lens_param[i].z - p.z) / LENS_THETA_FEATHER, 0.0, 1.0);
    vec2 e2 = min(p.xy, vec2(S) - p.xy);
    v *= clamp((min(e2.x, e2.y) - LENS_EDGE_GUARD_PX) / (LENS_EDGE_FEATHER * S), 0.0, 1.0);
    vec3 cr = u_lens_circle[i];
    if (cr.z > 0.0) {
        float dc = cr.z * S - distance(p.xy, cr.xy * S) - LENS_EDGE_GUARD_PX;
        v *= clamp(dc / (LENS_EDGE_FEATHER * S), 0.0, 1.0);
    }
    return v;
}

// Colour seen along a body-frame direction, blending both lenses across the seam.
vec3 sample_sphere(vec3 dir_body) {
    vec3 d = normalize(dir_body);
    vec3 p0 = lens_project(0, d);
    vec3 p1 = lens_project(1, d);
    float v0 = lens_validity(0, p0);
    float v1 = lens_validity(1, p1);
    float hw = 0.5 * (u_lens_blend > 0.0 ? u_lens_blend : 0.10471976);
    float s0 = smoothstep(-hw, hw, 0.5 * (p1.z - p0.z));  // 1 deep in lens 0, 0 deep in lens 1
    float w0 = v0 * (s0 + 1e-6);
    float w1 = v1 * (1.0 - s0 + 1e-6);
    float ws = w0 + w1;
    if (ws <= 0.0) return vec3(0.0);
    w0 /= ws;
    w1 /= ws;
    vec3 col = vec3(0.0);
    if (w0 > 1e-4) col += w0 * fetch_rgb(p0.xy);
    if (w1 > 1e-4) col += w1 * fetch_rgb(vec2(p1.x + u_lens_size, p1.y));
    return col;
}
// ---- end ext360 lens model ---------------------------------------------------------
"""
