"""OpenGL reprojection of dual-fisheye frames (shared by the viewer and exporter).

The decoded side-by-side NV12 frame is uploaded as two textures (Y and
interleaved UV). A fragment shader turns each output pixel into a viewing
direction for the chosen output projection, rotates it into the camera body
frame and samples the calibrated lens model (see lens.py) to stitch the two
fisheyes on the fly.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
from OpenGL import GL

from .insv import InsvInfo

PROJ_IDS = {"rectilinear": 0, "stereographic": 1, "equirect": 2}

VERTEX_SRC = """#version 330 core
out vec2 v_ndc;
void main() {
    // Single triangle covering the viewport.
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_ndc = p;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

FRAGMENT_HEAD = """#version 330 core
in vec2 v_ndc;
out vec4 frag;
uniform sampler2D u_texY;
uniform sampler2D u_texUV;
uniform vec2 u_frame_px;     // side-by-side frame size in pixels (2S, S)
uniform int u_full_range;
uniform float u_lod;
uniform mat3 u_view;         // view space -> body space
uniform int u_proj;          // 0 rectilinear, 1 stereographic, 2 equirectangular
uniform float u_fov;         // horizontal field of view (radians)
uniform float u_aspect;      // output width / height

vec3 fetch_rgb(vec2 px) {
    vec2 uv = px / u_frame_px;
    float y = textureLod(u_texY, uv, u_lod).r;
    vec2 c = textureLod(u_texUV, uv, u_lod).rg - vec2(0.5);
    if (u_full_range == 0) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        c *= 255.0 / 224.0;
    }
    // BT.709 YCbCr -> RGB
    vec3 rgb = vec3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
    return clamp(rgb, 0.0, 1.0);
}
"""

FRAGMENT_MAIN = """
const float PI = 3.14159265358979;

void main() {
    vec3 d;
    vec2 p = v_ndc;
    if (u_proj == 2) {
        float lon = p.x * PI;
        float lat = p.y * 0.5 * PI;
        d = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    } else if (u_proj == 1) {
        float k = 2.0 * tan(u_fov * 0.25);
        vec2 q = p * vec2(k, k / u_aspect);
        float r = length(q);
        float th = 2.0 * atan(0.5 * r);
        d = r > 1e-6 ? vec3(sin(th) * q / r, cos(th)) : vec3(0.0, 0.0, 1.0);
    } else {
        float t = tan(u_fov * 0.5);
        d = normalize(vec3(p * vec2(t, t / u_aspect), 1.0));
    }
    frag = vec4(sample_sphere(normalize(u_view * d)), 1.0);
}
"""

# Planar YUV conversion passes for export (BT.709, limited range). They flip
# vertically so that glReadPixels returns rows top-first.
CONVERT_Y_SRC = """#version 330 core
out vec4 frag;
uniform sampler2D u_rgb;
uniform vec2 u_size;
void main() {
    vec2 uv = vec2(gl_FragCoord.x, u_size.y - gl_FragCoord.y) / u_size;
    vec3 c = texture(u_rgb, uv).rgb;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    frag = vec4((16.0 + 219.0 * y) / 255.0, 0.0, 0.0, 1.0);
}
"""

CONVERT_UV_SRC = """#version 330 core
out vec4 frag;
uniform sampler2D u_rgb;
uniform vec2 u_size;   // full-resolution size
void main() {
    // Sample the centre of the 2x2 block: bilinear filtering averages it.
    vec2 full = vec2(gl_FragCoord.x * 2.0, u_size.y - gl_FragCoord.y * 2.0);
    vec3 c = texture(u_rgb, full / u_size).rgb;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float cb = (c.b - y) / 1.8556;
    float cr = (c.r - y) / 1.5748;
    frag = vec4((128.0 + 224.0 * cb) / 255.0, (128.0 + 224.0 * cr) / 255.0, 0.0, 1.0);
}
"""


# Last-resort model if calibration can't be used: two ideal equidistant fisheyes
# back to back, 200° each, centred in their halves of the frame.
GENERIC_LENS_GLSL = """
uniform float u_lens_size;
vec3 sample_sphere(vec3 d) {
    float tmax = radians(100.0);
    float th0 = acos(clamp(d.z, -1.0, 1.0));
    float th1 = acos(clamp(-d.z, -1.0, 1.0));
    vec2 p0 = normalize(d.xy + 1e-9) * vec2(1.0, -1.0) * (th0 / tmax) * 0.49 + vec2(0.5);
    vec2 p1 = normalize(vec2(-d.x, d.y) + 1e-9) * vec2(1.0, -1.0) * (th1 / tmax) * 0.49 + vec2(0.5);
    float w = smoothstep(-0.05, 0.05, d.z);
    return mix(fetch_rgb((p1 + vec2(1.0, 0.0)) * u_lens_size), fetch_rgb(p0 * u_lens_size), w);
}
"""


# One plane of 10-bit planar YCbCr (BT.709, limited range) stored in 16-bit
# words, as ffmpeg's yuv422p10le / yuv444p10le expect. Used for ProRes.
CONVERT_PLANE10_SRC = """#version 330 core
out vec4 frag;
uniform sampler2D u_rgb;
uniform vec2 u_size;   // full-resolution size
uniform vec2 u_sub;    // this plane's subsampling: (1,1) or (2,1)
uniform int u_plane;   // 0 = Y, 1 = Cb, 2 = Cr
void main() {
    // Centre of the block of full-res pixels this sample covers; for (2,1)
    // that is the edge between two pixels, so bilinear filtering averages them.
    vec2 full = vec2(gl_FragCoord.x * u_sub.x, u_size.y - gl_FragCoord.y * u_sub.y);
    vec3 c = texture(u_rgb, full / u_size).rgb;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float v;
    if (u_plane == 0) {
        v = 64.0 + 876.0 * y;
    } else if (u_plane == 1) {
        v = 512.0 + 896.0 * (c.b - y) / 1.8556;
    } else {
        v = 512.0 + 896.0 * (c.r - y) / 1.5748;
    }
    frag = vec4(clamp(round(v), 0.0, 1023.0) / 65535.0, 0.0, 0.0, 1.0);
}
"""

# Raw frame formats the exporter can hand to ffmpeg.
OUTPUT_FORMATS = ("nv12", "yuv422p10le", "yuv444p10le")


def frame_bytes(width: int, height: int, pix_fmt: str) -> int:
    if pix_fmt == "nv12":
        return width * height * 3 // 2
    if pix_fmt == "yuv422p10le":
        return width * height * 2 * 2
    if pix_fmt == "yuv444p10le":
        return width * height * 2 * 3
    raise ValueError(pix_fmt)


def lens_setup(info: InsvInfo):
    """Return (glsl, lens objects or uniform dict) for this file's calibration."""
    try:
        from . import lens as lensmod

        lenses = lensmod.lenses_from_calibration(info.metadata or info.calibration, info.lens_size)
        return lensmod.GLSL_LENS, lenses
    except Exception as e:  # missing/unknown calibration: fall back to a generic model
        print(f"ext360: using generic lens model ({e})")
        return GENERIC_LENS_GLSL, {}


def compile_program(vs: str, fs: str) -> int:
    def comp(src, kind):
        sh = GL.glCreateShader(kind)
        GL.glShaderSource(sh, src)
        GL.glCompileShader(sh)
        if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(sh)
            raise RuntimeError("shader compile failed:\n" + (log.decode() if isinstance(log, bytes) else str(log)))
        return sh

    prog = GL.glCreateProgram()
    shaders = [comp(vs, GL.GL_VERTEX_SHADER), comp(fs, GL.GL_FRAGMENT_SHADER)]
    for s in shaders:
        GL.glAttachShader(prog, s)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog)
        raise RuntimeError("program link failed:\n" + (log.decode() if isinstance(log, bytes) else str(log)))
    for s in shaders:
        GL.glDeleteShader(s)
    return prog


def set_uniform(prog: int, name: str, value) -> None:
    loc = GL.glGetUniformLocation(prog, name)
    if loc < 0:
        return
    if isinstance(value, (bool, int, np.integer)):
        GL.glUniform1i(loc, int(value))
        return
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        GL.glUniform1f(loc, float(arr))
    elif arr.shape == (3, 3):
        GL.glUniformMatrix3fv(loc, 1, GL.GL_TRUE, arr)
    elif arr.shape == (4, 4):
        GL.glUniformMatrix4fv(loc, 1, GL.GL_TRUE, arr)
    elif arr.ndim == 1 and arr.size in (1, 2, 3, 4):
        (GL.glUniform1fv, GL.glUniform2fv, GL.glUniform3fv, GL.glUniform4fv)[arr.size - 1](loc, 1, arr)
    elif arr.ndim == 2 and arr.shape[1] in (1, 2, 3, 4):  # array of vecN
        (GL.glUniform1fv, GL.glUniform2fv, GL.glUniform3fv, GL.glUniform4fv)[arr.shape[1] - 1](loc, arr.shape[0], arr)
    elif arr.ndim == 3 and arr.shape[1:] == (3, 3):  # array of mat3
        GL.glUniformMatrix3fv(loc, arr.shape[0], GL.GL_TRUE, arr)
    elif arr.ndim == 1:
        GL.glUniform1fv(loc, arr.size, arr)
    else:
        raise ValueError(f"unsupported uniform {name} shape {arr.shape}")


class SphereRenderer:
    """Owns the textures and shader; requires a current GL 3.3 core context."""

    def __init__(self):
        self.prog = 0
        self.vao = GL.glGenVertexArrays(1)
        self.tex_y, self.tex_uv = GL.glGenTextures(2)
        self.lens_px = 0
        self.has_frame = False
        self.mipmaps = False
        self.full_range = True
        self._lens_uniforms: dict = {}

    def configure(self, info: InsvInfo, lens_glsl: str, lens_uniforms: dict) -> None:
        if self.prog:
            GL.glDeleteProgram(self.prog)
        self.prog = compile_program(VERTEX_SRC, FRAGMENT_HEAD + lens_glsl + FRAGMENT_MAIN)
        self.full_range = info.full_range
        self._lens_uniforms = lens_uniforms
        self.has_frame = False

    def _alloc(self, lens_px: int) -> None:
        self.lens_px = lens_px
        for tex, fmt, ifmt, w, h in ((self.tex_y, GL.GL_RED, GL.GL_R8, 2 * lens_px, lens_px),
                                     (self.tex_uv, GL.GL_RG, GL.GL_RG8, lens_px, lens_px // 2)):
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, GL.GL_UNSIGNED_BYTE, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER,
                               GL.GL_LINEAR_MIPMAP_LINEAR if self.mipmaps else GL.GL_LINEAR)

    def upload(self, lens_px: int, nv12: bytes | bytearray | memoryview) -> None:
        if lens_px != self.lens_px:
            self._alloc(lens_px)
        w, h = 2 * lens_px, lens_px
        mv = memoryview(nv12)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_y)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RED, GL.GL_UNSIGNED_BYTE, mv[: w * h])
        if self.mipmaps:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_uv)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, lens_px, lens_px // 2, GL.GL_RG, GL.GL_UNSIGNED_BYTE,
                           mv[w * h: w * h * 3 // 2])
        if self.mipmaps:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)  # Qt's glyph cache assumes the default
        self.has_frame = True

    def delete(self) -> None:
        if self.prog:
            GL.glDeleteProgram(self.prog)
            self.prog = 0
        GL.glDeleteTextures([self.tex_y, self.tex_uv])
        GL.glDeleteVertexArrays(1, [self.vao])

    def set_mipmaps(self, on: bool) -> None:
        if on != self.mipmaps:
            self.mipmaps = on
            if self.lens_px:
                self._alloc(self.lens_px)
                self.has_frame = False

    def lod_for(self, proj: str, fov_deg: float, out_w: int) -> float:
        """Approximate mip level so wide, small outputs don't alias."""
        if not self.mipmaps or not self.lens_px:
            return 0.0
        src_px_per_rad = self.lens_px / math.radians(200.0)
        if proj == "equirect":
            out_px_per_rad = out_w / (2 * math.pi)
        elif proj == "stereographic":
            out_px_per_rad = (out_w / 2) / (2 * math.tan(math.radians(fov_deg) / 4)) * 0.5
        else:
            out_px_per_rad = (out_w / 2) / math.tan(math.radians(fov_deg) / 2)
        return max(0.0, math.log2(src_px_per_rad / max(out_px_per_rad, 1e-3)))

    def draw(self, view_matrix: np.ndarray, fov_deg: float, proj: str, out_w: int, out_h: int) -> None:
        GL.glUseProgram(self.prog)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_y)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_uv)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        p = self.prog
        set_uniform(p, "u_texY", 0)
        set_uniform(p, "u_texUV", 1)
        set_uniform(p, "u_frame_px", (2.0 * self.lens_px, float(self.lens_px)))
        set_uniform(p, "u_full_range", 1 if self.full_range else 0)
        set_uniform(p, "u_lod", self.lod_for(proj, fov_deg, out_w))
        set_uniform(p, "u_view", view_matrix)
        set_uniform(p, "u_proj", PROJ_IDS.get(proj, 0))
        set_uniform(p, "u_fov", math.radians(fov_deg))
        set_uniform(p, "u_aspect", out_w / max(1, out_h))
        set_uniform(p, "u_lens_size", float(self.lens_px))
        for name, value in self._lens_uniforms.items():
            set_uniform(p, name, value)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindVertexArray(0)
        # Leave texture/program state as Qt's painter expects it.
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(0)


class _Target:
    def __init__(self, w: int, h: int, ifmt, fmt, filt=GL.GL_NEAREST):
        self.w, self.h = w, h
        self.tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, GL.GL_UNSIGNED_BYTE, None)
        for k, v in ((GL.GL_TEXTURE_MIN_FILTER, filt), (GL.GL_TEXTURE_MAG_FILTER, filt),
                     (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, k, v)
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.tex, 0)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"framebuffer {w}x{h} incomplete")

    def delete(self):
        GL.glDeleteFramebuffers(1, [self.fbo])
        GL.glDeleteTextures([self.tex])


class FrameOutput:
    """Renders a view at a fixed output size and reads it back as raw frame bytes.

    nv12: 8-bit 4:2:0 for the H.264/HEVC encoders. yuv422p10le / yuv444p10le:
    10-bit planar for ProRes, converted from a half-float RGB render so the
    extra precision and chroma resolution are real, not upsampled from 4:2:0.
    """

    def __init__(self, width: int, height: int, pix_fmt: str = "nv12"):
        if width % 2 or height % 2:
            raise ValueError("output size must be even")
        if pix_fmt not in OUTPUT_FORMATS:
            raise ValueError(f"unsupported output format {pix_fmt}")
        self.w, self.h, self.pix_fmt = width, height, pix_fmt
        self.vao = GL.glGenVertexArrays(1)
        self.out = bytearray(frame_bytes(width, height, pix_fmt))
        self.programs: list[int] = []
        if pix_fmt == "nv12":
            self.rgb = _Target(width, height, GL.GL_RGBA8, GL.GL_RGBA, GL.GL_LINEAR)
            prog_y = compile_program(VERTEX_SRC, CONVERT_Y_SRC)
            prog_uv = compile_program(VERTEX_SRC, CONVERT_UV_SRC)
            self.programs = [prog_y, prog_uv]
            # (target, program, uniforms, readback format, readback type, bytes)
            self.planes = [
                (_Target(width, height, GL.GL_R8, GL.GL_RED), prog_y, {}, GL.GL_RED, GL.GL_UNSIGNED_BYTE),
                (_Target(width // 2, height // 2, GL.GL_RG8, GL.GL_RG), prog_uv, {}, GL.GL_RG, GL.GL_UNSIGNED_BYTE),
            ]
        else:
            self.rgb = _Target(width, height, GL.GL_RGBA16F, GL.GL_RGBA, GL.GL_LINEAR)
            prog = compile_program(VERTEX_SRC, CONVERT_PLANE10_SRC)
            self.programs = [prog]
            sx = 2 if pix_fmt == "yuv422p10le" else 1
            self.planes = []
            for plane in range(3):
                pw = width if plane == 0 else width // sx
                sub = (1.0, 1.0) if plane == 0 else (float(sx), 1.0)
                self.planes.append((_Target(pw, height, GL.GL_R16, GL.GL_RED), prog,
                                    {"u_plane": plane, "u_sub": sub}, GL.GL_RED, GL.GL_UNSIGNED_SHORT))

    def render(self, renderer: SphereRenderer, view_matrix, fov_deg: float, proj: str) -> bytearray:
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.rgb.fbo)
        GL.glViewport(0, 0, self.w, self.h)
        renderer.draw(view_matrix, fov_deg, proj, self.w, self.h)
        GL.glBindVertexArray(self.vao)
        for target, prog, uniforms, _fmt, _typ in self.planes:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target.fbo)
            GL.glViewport(0, 0, target.w, target.h)
            GL.glUseProgram(prog)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.rgb.tex)
            set_uniform(prog, "u_rgb", 0)
            set_uniform(prog, "u_size", (float(self.w), float(self.h)))
            set_uniform(prog, "u_sub", (1.0, 1.0))
            for k, v in uniforms.items():
                set_uniform(prog, k, v)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindVertexArray(0)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        off = 0
        for target, _prog, _u, fmt, typ in self.planes:
            comps = 2 if fmt == GL.GL_RG else 1
            size = target.w * target.h * comps * (2 if typ == GL.GL_UNSIGNED_SHORT else 1)
            view = (ctypes.c_char * size).from_buffer(self.out, off)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target.fbo)
            GL.glReadPixels(0, 0, target.w, target.h, fmt, typ, view)
            del view
            off += size
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(0)
        return self.out

    def delete(self):
        self.rgb.delete()
        for target, *_ in self.planes:
            target.delete()
        for prog in self.programs:
            GL.glDeleteProgram(prog)
        GL.glDeleteVertexArrays(1, [self.vao])


def Nv12Output(width: int, height: int) -> FrameOutput:  # noqa: N802 (kept for older callers)
    return FrameOutput(width, height, "nv12")
