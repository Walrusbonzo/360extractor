"""Vulkan reprojection of dual-fisheye frames (shared by the viewer and exporter).

A decoded side-by-side NV12 frame is copied to the GPU; one compute dispatch
turns every output pixel into a viewing direction for the chosen projection,
rotates it by the view, samples the calibrated lens model (lens.py) to stitch
both fisheyes, and writes the result directly in the requested format: RGBA
for the preview, NV12 for H.264/HEVC, or 10-bit 4:2:2 / 4:4:4 planar for ProRes.
"""

from __future__ import annotations

import math

import numpy as np

from . import vk, vkshader
from .insv import InsvInfo

OUTPUT_FORMATS = ("rgba", "nv12", "yuv422p10le", "yuv444p10le")


def frame_bytes(width: int, height: int, pix_fmt: str) -> int:
    if pix_fmt == "rgba":
        return width * height * 4
    if pix_fmt == "nv12":
        return width * height * 3 // 2
    if pix_fmt == "yuv422p10le":
        return width * height * 2 * 2
    if pix_fmt == "yuv444p10le":
        return width * height * 2 * 3
    raise ValueError(pix_fmt)


def lens_setup(info: InsvInfo) -> dict:
    """Shader parameters for this file's lens calibration (generic fisheyes if there is none)."""
    from . import lens as lensmod

    try:
        lenses = lensmod.lenses_from_calibration(info.metadata or info.calibration, info.lens_size)
    except Exception as e:  # not an Insta360 file, or calibration we can't read
        print(f"ext360: no usable lens calibration ({e}); using a generic fisheye model")
        return generic_lens_values()
    values: dict = {}
    for L in lenses:
        values.update(L.uniforms())
    return values


def generic_lens_values() -> dict:
    """Two ideal equidistant 200° fisheyes back to back, centred in their halves of the frame."""
    max_theta = math.radians(100.0)
    f = 0.49 / max_theta  # image circle radius 0.49 S at 100°
    values = {"u_lens_inv_dist": 0.0, "u_lens_blend": math.radians(6.0)}
    for i, sign in ((0, 1.0), (1, -1.0)):
        values.update({
            f"u_lens_rx[{i}]": (sign, 0.0, 0.0), f"u_lens_ry[{i}]": (0.0, -1.0, 0.0), f"u_lens_rz[{i}]": (0.0, 0.0, sign),
            f"u_lens_center[{i}]": (0.0, 0.0, 0.0), f"u_lens_fc[{i}]": (f, f, 0.5, 0.5),
            f"u_lens_type[{i}]": 1,  # theta polynomial; poly(theta) = theta -> equidistant
            f"u_lens_param[{i}]": (0.0, 0.0, max_theta), f"u_lens_radial[{i}]": (1.0, 0.0, 0.0, 0.0),
            f"u_lens_decenter[{i}]": (0.0, 0.0, 0.0, 0.0), f"u_lens_prism[{i}]": (0.0, 0.0, 0.0, 0.0),
            f"u_lens_circle[{i}]": (0.5, 0.5, 0.49),
        })
    return values


def supersampling(proj: str, fov_deg: float, out_w: int, lens_px: int) -> int:
    """Sub-samples per axis so wide, small outputs of big frames don't alias."""
    src_px_per_rad = lens_px / math.radians(200.0)
    if proj == "equirect":
        out_px_per_rad = out_w / (2 * math.pi)
    elif proj == "stereographic":
        out_px_per_rad = (out_w / 2) / (2 * math.tan(math.radians(min(fov_deg, 350.0)) / 4))
    else:
        out_px_per_rad = (out_w / 2) / math.tan(math.radians(min(fov_deg, 179.0)) / 2)
    ratio = src_px_per_rad / max(out_px_per_rad, 1e-3)
    return 1 if ratio < 1.5 else 2 if ratio < 2.5 else 3


class Renderer:
    """Owns the GPU buffers for one stream of frames; all methods run synchronously."""

    def __init__(self, ctx: vk.Context | None = None):
        self.ctx = ctx or vk.Context.get()
        self.kernel = vk.ComputeKernel(self.ctx, vkshader.load_spirv(),
                                       [vk.DESCRIPTOR_STORAGE_BUFFER, vk.DESCRIPTOR_STORAGE_BUFFER,
                                        vk.DESCRIPTOR_UNIFORM_BUFFER])
        self.params = self.ctx.buffer(vkshader.std140_layout()[1], vk.BUFFER_USAGE_UNIFORM, host=True)
        self.staging = self.src = self.dst = self.readback = None
        self.lens_px = 0
        self.frame_size = 0
        self.has_frame = False
        self._dirty = False
        self._bound = None
        self.lens_values: dict = {}
        self.full_range = True

    @property
    def device_name(self) -> str:
        return self.ctx.device_name

    def configure(self, info: InsvInfo, lens_values: dict | None = None) -> None:
        self.lens_values = lens_values if lens_values is not None else lens_setup(info)
        self.full_range = info.full_range
        self.has_frame = False

    def upload(self, lens_px: int, nv12) -> None:
        size = 2 * lens_px * lens_px * 3 // 2
        if size != self.frame_size:
            for b in (self.staging, self.src):
                if b:
                    b.destroy()
            self.staging = self.ctx.buffer(size, vk.BUFFER_USAGE_TRANSFER_SRC, host=True)
            self.src = self.ctx.buffer(size, vk.BUFFER_USAGE_STORAGE | vk.BUFFER_USAGE_TRANSFER_DST, host=False)
            self.frame_size = size
            self._bound = None
        self.staging.write(nv12)
        self.lens_px = lens_px
        self._dirty = True
        self.has_frame = True

    def render(self, view_matrix, fov_deg: float, proj: str, width: int, height: int,
               pix_fmt: str = "rgba", supersample: int | None = None) -> memoryview:
        """Render the current frame; returns a view of the result (valid until the next render)."""
        if not self.has_frame:
            raise RuntimeError("no frame uploaded")
        if pix_fmt != "rgba" and (width % 4 or height % 2):
            raise ValueError("YUV output needs a width divisible by 4 and an even height")
        n_out = frame_bytes(width, height, pix_fmt)
        if self.dst is None or self.dst.size < n_out:
            for b in (self.dst, self.readback):
                if b:
                    b.destroy()
            self.dst = self.ctx.buffer(n_out, vk.BUFFER_USAGE_STORAGE | vk.BUFFER_USAGE_TRANSFER_SRC, host=False)
            self.readback = self.ctx.buffer(n_out, vk.BUFFER_USAGE_TRANSFER_DST, host=True)
            self._bound = None
        if self._bound != (self.src.buffer.value, self.dst.buffer.value):
            self.kernel.bind([self.src, self.dst, self.params])
            self._bound = (self.src.buffer.value, self.dst.buffer.value)
        m = np.asarray(view_matrix, dtype=float)
        n = supersample if supersample is not None else supersampling(proj, fov_deg, width, self.lens_px)
        values = dict(self.lens_values)
        values.update({
            "u_view0": (*m[0], 0.0), "u_view1": (*m[1], 0.0), "u_view2": (*m[2], 0.0),
            "u_dims": (2 * self.lens_px, self.lens_px, width, height),
            "u_mode": (vkshader.PROJECTIONS.get(proj, 0), vkshader.OUT_FORMATS[pix_fmt], 1 if self.full_range else 0, n),
            "u_fov": math.radians(fov_deg),
            "u_aspect": width / max(1, height),
            "u_lens_size": float(self.lens_px),
        })
        self.params.write(vkshader.pack_params(values))
        groups = (math.ceil(width / vkshader.BLOCK_W / vkshader.LOCAL_X),
                  math.ceil(height / vkshader.BLOCK_H / vkshader.LOCAL_Y), 1)
        before = [(self.staging, self.src, self.frame_size)] if self._dirty else []
        self.kernel.run(groups, before=before, after=[(self.dst, self.readback, n_out)])
        self._dirty = False
        return self.readback.view(n_out)

    def close(self) -> None:
        self.kernel.destroy()
        for b in (self.params, self.staging, self.src, self.dst, self.readback):
            if b:
                b.destroy()
        self.staging = self.src = self.dst = self.readback = None
        self.has_frame = False
