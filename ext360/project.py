"""Editing model: clips cut from a source .insv, each with keyframed view angles.

Times are absolute seconds in the source file. A clip's camera is described by
keyframes (yaw, pitch, roll, field of view); between two keyframes the view
eases from one to the other, which is how angle/zoom transitions are made.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np

EASINGS = ("smooth", "linear", "ease-in", "ease-out", "hold")
# Output projections for a clip.
PROJECTIONS = {
    "rectilinear": "Normal (rectilinear)",
    "stereographic": "Wide / tiny planet (stereographic)",
    "equirect": "360° equirectangular",
}
FOV_LIMITS = {"rectilinear": (10.0, 160.0), "stereographic": (10.0, 330.0), "equirect": (360.0, 360.0)}


@dataclass
class View:
    yaw: float = 0.0  # degrees, + turns right; not wrapped so keyframes can spin
    pitch: float = 0.0  # degrees, + looks up
    roll: float = 0.0  # degrees, + rolls the camera clockwise (scene turns anticlockwise)
    fov: float = 90.0  # horizontal field of view, degrees

    def copy(self) -> "View":
        return View(self.yaw, self.pitch, self.roll, self.fov)

    def matrix(self) -> np.ndarray:
        """3x3 rotation taking view-space directions (+z forward, +y up) to body space."""
        return view_matrix(self.yaw, self.pitch, self.roll)


def view_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])  # +pitch tilts +z towards +y
    rz = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]])  # +roll turns the camera clockwise
    return ry @ rx @ rz


def view_from_matrix(m: np.ndarray, fov: float = 90.0) -> View:
    """Inverse of view_matrix (yaw, pitch, roll in degrees)."""
    fwd = m[:, 2]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
    if abs(fwd[1]) > 0.999999:  # straight up/down: yaw and roll coincide, use roll only
        rest = view_matrix(0.0, pitch, 0.0).T @ m
        return View(0.0, pitch, math.degrees(math.atan2(-rest[1, 0], rest[0, 0])), fov)
    yaw = math.degrees(math.atan2(fwd[0], fwd[2]))
    rest = view_matrix(yaw, pitch, 0.0).T @ m  # pure roll about z
    roll = math.degrees(math.atan2(-rest[1, 0], rest[0, 0]))
    return View(yaw, pitch, roll, fov)


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class Keyframe:
    t: float
    view: View
    ease: str = "smooth"  # easing used from this keyframe to the next one

    def to_json(self) -> dict:
        return {"t": round(self.t, 6), "ease": self.ease, **{k: round(v, 4) for k, v in asdict(self.view).items()}}

    @staticmethod
    def from_json(d: dict) -> "Keyframe":
        return Keyframe(
            t=float(d["t"]),
            view=View(float(d["yaw"]), float(d["pitch"]), float(d["roll"]), float(d["fov"])),
            ease=d.get("ease", "smooth") if d.get("ease") in EASINGS else "smooth",
        )


def ease(kind: str, x: float) -> float:
    x = min(1.0, max(0.0, x))
    if kind == "linear":
        return x
    if kind == "ease-in":
        return x * x * x
    if kind == "ease-out":
        return 1 - (1 - x) ** 3
    if kind == "hold":
        return 0.0
    return x * x * (3 - 2 * x) if x < 1 else 1.0  # smooth (smoothstep)


@dataclass
class Clip:
    name: str
    start: float
    end: float
    keyframes: list[Keyframe] = field(default_factory=list)
    projection: str = "rectilinear"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end

    def sort(self) -> None:
        self.keyframes.sort(key=lambda k: k.t)

    def view_at(self, t: float) -> View:
        """Interpolated view at source time t."""
        keys = self.keyframes
        if not keys:
            return View(fov=360.0) if self.projection == "equirect" else View()
        if t <= keys[0].t:
            return keys[0].view.copy()
        if t >= keys[-1].t:
            return keys[-1].view.copy()
        for a, b in zip(keys, keys[1:]):
            if a.t <= t <= b.t:
                span = b.t - a.t
                w = ease(a.ease, (t - a.t) / span) if span > 1e-9 else 1.0
                va, vb = a.view, b.view
                return View(
                    yaw=va.yaw + (vb.yaw - va.yaw) * w,
                    pitch=va.pitch + (vb.pitch - va.pitch) * w,
                    roll=va.roll + (vb.roll - va.roll) * w,
                    fov=_lerp_fov(va.fov, vb.fov, w),
                )
        return keys[-1].view.copy()

    def keyframe_near(self, t: float, tol: float) -> Keyframe | None:
        best = None
        for k in self.keyframes:
            if abs(k.t - t) <= tol and (best is None or abs(k.t - t) < abs(best.t - t)):
                best = k
        return best

    def set_keyframe(self, t: float, view: View, tol: float = 1e-3) -> Keyframe:
        """Insert or update a keyframe. Yaw is unwrapped next to its neighbour so the
        transition takes the short way round (type a larger value to spin)."""
        t = min(max(t, self.start), self.end)
        existing = self.keyframe_near(t, tol)
        view = view.copy()
        prev = [k for k in self.keyframes if k.t < t - tol and k is not existing]
        ref = prev[-1].view.yaw if prev else (existing.view.yaw if existing else None)
        if ref is not None:
            view.yaw = ref + wrap180(view.yaw - ref)
        if existing:
            existing.view = view
            return existing
        k = Keyframe(t=t, view=view)
        self.keyframes.append(k)
        self.sort()
        return k

    def clamp_keyframes(self) -> None:
        for k in self.keyframes:
            k.t = min(max(k.t, self.start), self.end)
        self.sort()

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "projection": self.projection,
            "keyframes": [k.to_json() for k in self.keyframes],
        }

    @staticmethod
    def from_json(d: dict) -> "Clip":
        c = Clip(
            name=d.get("name", "Clip"),
            start=float(d["start"]),
            end=float(d["end"]),
            keyframes=[Keyframe.from_json(k) for k in d.get("keyframes", [])],
            projection=d.get("projection", "rectilinear") if d.get("projection") in PROJECTIONS else "rectilinear",
            id=d.get("id") or uuid.uuid4().hex[:8],
        )
        c.sort()
        return c


def _lerp_fov(a: float, b: float, w: float) -> float:
    # Interpolate zoom in log space so zooming feels uniform.
    if a > 0 and b > 0:
        return math.exp(math.log(a) + (math.log(b) - math.log(a)) * w)
    return a + (b - a) * w


@dataclass
class ExportSettings:
    width: int = 1920
    height: int = 1080
    encoder: str = "auto"
    quality: int = 23  # CRF / QP, lower is better
    out_dir: str = ""
    join: bool = False
    full_res_decode: bool = True
    prores_profile: str = "hq"


@dataclass
class Project:
    source: str = ""
    clips: list[Clip] = field(default_factory=list)
    export: ExportSettings = field(default_factory=ExportSettings)
    # Rotation from the levelled "world" frame to the camera body frame. All
    # views/keyframes are expressed in the world frame, so yaw pans around true
    # vertical even when the camera was mounted tilted.
    level: np.ndarray = field(default_factory=lambda: np.eye(3))
    path: str = ""  # where the project file lives (not serialised)

    def set_level_from_view(self, view: View) -> View:
        """Make `view` the level reference (its horizon becomes horizontal).

        Returns the same viewing direction expressed in the new world frame
        (keeps the yaw, pitch and roll become 0).
        """
        body = self.level @ view.matrix()
        self.level = body @ view_matrix(view.yaw, 0.0, 0.0).T
        return View(view.yaw, 0.0, 0.0, view.fov)

    def clear_level(self, view: View) -> View:
        """Back to the raw camera frame; returns `view` re-expressed so the picture doesn't jump."""
        m = self.level @ view.matrix()
        self.level = np.eye(3)
        return view_from_matrix(m, view.fov)

    def clip_by_id(self, cid: str | None) -> Clip | None:
        return next((c for c in self.clips if c.id == cid), None)

    def clips_at(self, t: float) -> list[Clip]:
        return [c for c in self.clips if c.contains(t)]

    def new_clip_name(self) -> str:
        n = len(self.clips) + 1
        names = {c.name for c in self.clips}
        while f"Clip {n}" in names:
            n += 1
        return f"Clip {n}"

    def to_json(self) -> dict:
        return {
            "format": "ext360-project",
            "version": 1,
            "source": self.source,
            "export": asdict(self.export),
            "level": [round(float(v), 9) for v in np.asarray(self.level).ravel()],
            "clips": [c.to_json() for c in self.clips],
        }

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_json(), fh, indent=2)
        self.path = path

    @staticmethod
    def load(path: str) -> "Project":
        with open(path) as fh:
            d = json.load(fh)
        if d.get("format") != "ext360-project":
            raise ValueError("not a 360 Extractor project file")
        exp = ExportSettings(**{k: v for k, v in d.get("export", {}).items() if k in ExportSettings.__annotations__})
        p = Project(source=d.get("source", ""), clips=[Clip.from_json(c) for c in d.get("clips", [])], export=exp)
        if isinstance(d.get("level"), list) and len(d["level"]) == 9:
            p.level = np.array(d["level"], dtype=float).reshape(3, 3)
        p.path = path
        return p
