"""Source and parameter layout of the Vulkan reprojection compute shader.

The shader is generated from the lens model's GLSL (lens.GLSL_LENS) so there is
a single source of truth. tools/build_shaders.py compiles it to SPIR-V and
stores the result in ext360/shaders/ with the SHA-256 of the source; at run
time the precompiled file is used when the hashes match, otherwise it is
recompiled with glslc (if installed) into the user cache.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
import subprocess

from .lens import GLSL_LENS

SHADER_DIR = os.path.join(os.path.dirname(__file__), "shaders")
LOCAL_X, LOCAL_Y = 16, 8
BLOCK_W, BLOCK_H = 4, 2  # output pixels per invocation

OUT_FORMATS = {"rgba": 0, "nv12": 1, "yuv422p10le": 2, "yuv444p10le": 3}
PROJECTIONS = {"rectilinear": 0, "stereographic": 1, "equirect": 2}

# Uniform block (std140). Names must match the shader code; the lens names match
# lens.GLSL_LENS so its functions compile unchanged against the block.
PARAMS = [
    ("vec4", "u_view0", 1), ("vec4", "u_view1", 1), ("vec4", "u_view2", 1),  # rows of view->body rotation
    ("ivec4", "u_dims", 1),   # side-by-side frame w, h; output w, h
    ("ivec4", "u_mode", 1),   # projection, output format, full-range input, supersampling n
    ("float", "u_fov", 1), ("float", "u_aspect", 1),
    ("float", "u_lens_size", 1), ("float", "u_lens_inv_dist", 1), ("float", "u_lens_blend", 1),
    ("vec3", "u_lens_rx", 2), ("vec3", "u_lens_ry", 2), ("vec3", "u_lens_rz", 2), ("vec3", "u_lens_center", 2),
    ("vec4", "u_lens_fc", 2), ("int", "u_lens_type", 2), ("vec3", "u_lens_param", 2),
    ("vec4", "u_lens_radial", 2), ("vec4", "u_lens_decenter", 2), ("vec4", "u_lens_prism", 2),
    ("vec3", "u_lens_circle", 2),
]
_SIZE = {"float": 4, "int": 4, "vec2": 8, "vec3": 12, "vec4": 16, "ivec4": 16}
_ALIGN = {"float": 4, "int": 4, "vec2": 8, "vec3": 16, "vec4": 16, "ivec4": 16}


def std140_layout(spec=PARAMS) -> tuple[dict[str, tuple[str, int, int, int]], int]:
    """{name: (type, count, offset, array stride)} and the total block size."""
    out, off = {}, 0
    for typ, name, count in spec:
        if count > 1:
            stride = (_SIZE[typ] + 15) & ~15  # std140 arrays: every element padded to 16 bytes
            off = (off + 15) & ~15
            out[name] = (typ, count, off, stride)
            off += stride * count
        else:
            align = _ALIGN[typ]
            off = (off + align - 1) & ~(align - 1)
            out[name] = (typ, 1, off, 0)
            off += _SIZE[typ]
    return out, (off + 15) & ~15


def pack_params(values: dict) -> bytes:
    """Pack {name or 'name[i]': value} into the std140 block."""
    layout, size = std140_layout()
    buf = bytearray(size)
    for key, val in values.items():
        m = re.fullmatch(r"(\w+)(?:\[(\d+)\])?", key)
        name, idx = m.group(1), int(m.group(2) or 0)
        if name not in layout:
            continue
        typ, count, off, stride = layout[name]
        pos = off + idx * stride
        if typ in ("int", "ivec4"):
            vals = [int(v) for v in (val if isinstance(val, (list, tuple)) else [val])]
            struct.pack_into(f"<{len(vals)}i", buf, pos, *vals)
        else:
            vals = [float(v) for v in (val if isinstance(val, (list, tuple)) else [val])]
            struct.pack_into(f"<{len(vals)}f", buf, pos, *vals)
    return bytes(buf)


def _block_decl() -> str:
    lines = []
    for typ, name, count in PARAMS:
        lines.append(f"    {typ} {name}{f'[{count}]' if count > 1 else ''};")
    return "layout(std140, set = 0, binding = 2) uniform Params {\n" + "\n".join(lines) + "\n};\n"


def _lens_code() -> str:
    # The lens GLSL declares its parameters as plain uniforms; in Vulkan they live in the block.
    return "\n".join(l for l in GLSL_LENS.splitlines() if not l.lstrip().startswith("uniform "))


_MAIN = r"""
layout(std430, set = 0, binding = 0) readonly buffer SrcBuf { uint src[]; };   // NV12 side-by-side frame
layout(std430, set = 0, binding = 1) writeonly buffer DstBuf { uint dst[]; };  // packed output frame

const float PI = 3.14159265358979;

// ---- input: bilinear sampling of the NV12 frame, matching GL texture filtering
float y_at(int x, int y) {
    x = clamp(x, 0, u_dims.x - 1);
    y = clamp(y, 0, u_dims.y - 1);
    uint i = uint(y * u_dims.x + x);
    return float((src[i >> 2] >> ((i & 3u) << 3)) & 0xFFu);
}

vec2 uv_at(int x, int y) {
    x = clamp(x, 0, u_dims.x / 2 - 1);
    y = clamp(y, 0, u_dims.y / 2 - 1);
    uint i = uint(u_dims.x * u_dims.y + y * u_dims.x + 2 * x);
    uint w = src[i >> 2] >> ((i & 3u) << 3);
    return vec2(float(w & 0xFFu), float((w >> 8) & 0xFFu));
}

vec3 fetch_rgb(vec2 px) {
    vec2 p = px - 0.5;
    ivec2 a = ivec2(floor(p));
    vec2 f = p - vec2(a);
    float y = mix(mix(y_at(a.x, a.y), y_at(a.x + 1, a.y), f.x),
                  mix(y_at(a.x, a.y + 1), y_at(a.x + 1, a.y + 1), f.x), f.y) / 255.0;
    vec2 q = px * 0.5 - 0.5;
    ivec2 b = ivec2(floor(q));
    vec2 g = q - vec2(b);
    // Chroma is centred on code 128 (not 127.5): (code - 128) / 255, or / 224 for limited range.
    vec2 c = (mix(mix(uv_at(b.x, b.y), uv_at(b.x + 1, b.y), g.x),
                  mix(uv_at(b.x, b.y + 1), uv_at(b.x + 1, b.y + 1), g.x), g.y) - 128.0) / 255.0;
    if (u_mode.z == 0) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        c *= 255.0 / 224.0;
    }
    return clamp(vec3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x), 0.0, 1.0);
}

// ---- output projection: viewing direction for a point in [-1,1]^2 (y up)
vec3 view_dir(vec2 p) {
    vec3 d;
    if (u_mode.x == 2) {
        float lon = p.x * PI;
        float lat = p.y * 0.5 * PI;
        d = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    } else if (u_mode.x == 1) {
        float k = 2.0 * tan(u_fov * 0.25);
        vec2 q = p * vec2(k, k / u_aspect);
        float r = length(q);
        float th = 2.0 * atan(0.5 * r);
        d = r > 1e-6 ? vec3(sin(th) * q / r, cos(th)) : vec3(0.0, 0.0, 1.0);
    } else {
        float t = tan(u_fov * 0.5);
        d = normalize(vec3(p * vec2(t, t / u_aspect), 1.0));
    }
    return normalize(vec3(dot(u_view0.xyz, d), dot(u_view1.xyz, d), dot(u_view2.xyz, d)));
}

// Average colour over n x n sub-samples of output pixel (x, y) (top-left origin).
vec3 shade(int x, int y) {
    int n = max(u_mode.w, 1);
    vec2 size = vec2(u_dims.zw);
    vec3 acc = vec3(0.0);
    for (int sy = 0; sy < n; ++sy) {
        for (int sx = 0; sx < n; ++sx) {
            vec2 c = vec2(x, y) + (vec2(sx, sy) + 0.5) / float(n);
            acc += sample_sphere(view_dir(vec2(c.x / size.x * 2.0 - 1.0, 1.0 - c.y / size.y * 2.0)));
        }
    }
    return acc / float(n * n);
}

// ---- BT.709 limited-range conversion
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec2 chroma(vec3 c) { float y = luma(c); return vec2((c.b - y) / 1.8556, (c.r - y) / 1.5748); }
uint q8(float v) { return uint(clamp(round(v), 0.0, 255.0)); }
uint q10(float v) { return uint(clamp(round(v), 0.0, 1023.0)); }
uint y8(vec3 c) { return q8(16.0 + 219.0 * luma(c)); }
uint y10(vec3 c) { return q10(64.0 + 876.0 * luma(c)); }
uvec2 c8(vec3 c) { vec2 k = chroma(c); return uvec2(q8(128.0 + 224.0 * k.x), q8(128.0 + 224.0 * k.y)); }
uvec2 c10(vec3 c) { vec2 k = chroma(c); return uvec2(q10(512.0 + 896.0 * k.x), q10(512.0 + 896.0 * k.y)); }

void main() {
    int W = u_dims.z, H = u_dims.w;
    int x0 = int(gl_GlobalInvocationID.x) * 4;
    int y0 = int(gl_GlobalInvocationID.y) * 2;
    if (x0 >= W || y0 >= H) return;
    int fmt = u_mode.y;
    vec3 rgb[2][4];
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 4; ++i)
            rgb[j][i] = (x0 + i < W && y0 + j < H) ? shade(x0 + i, y0 + j) : vec3(0.0);

    if (fmt == 0) {  // RGBA8, one uint per pixel, rows top-down
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 4; ++i)
                if (x0 + i < W && y0 + j < H) dst[(y0 + j) * W + x0 + i] = packUnorm4x8(vec4(rgb[j][i], 1.0));
    } else if (fmt == 1) {  // NV12: needs W % 4 == 0 and even H
        for (int j = 0; j < 2; ++j) {
            uint w = y8(rgb[j][0]) | (y8(rgb[j][1]) << 8) | (y8(rgb[j][2]) << 16) | (y8(rgb[j][3]) << 24);
            dst[((y0 + j) * W + x0) >> 2] = w;
        }
        uvec2 a = c8(0.25 * (rgb[0][0] + rgb[0][1] + rgb[1][0] + rgb[1][1]));
        uvec2 b = c8(0.25 * (rgb[0][2] + rgb[0][3] + rgb[1][2] + rgb[1][3]));
        dst[(W * H + (y0 / 2) * W + x0) >> 2] = a.x | (a.y << 8) | (b.x << 16) | (b.y << 24);
    } else if (fmt == 2) {  // yuv422p10le: 16-bit words, W % 4 == 0
        int cw = W / 2;
        for (int j = 0; j < 2; ++j) {
            int row = y0 + j;
            int yi = (row * W + x0) >> 1;
            dst[yi] = y10(rgb[j][0]) | (y10(rgb[j][1]) << 16);
            dst[yi + 1] = y10(rgb[j][2]) | (y10(rgb[j][3]) << 16);
            uvec2 a = c10(0.5 * (rgb[j][0] + rgb[j][1]));
            uvec2 b = c10(0.5 * (rgb[j][2] + rgb[j][3]));
            int ci = (W * H + row * cw + x0 / 2) >> 1;
            dst[ci] = a.x | (b.x << 16);
            dst[ci + ((H * cw) >> 1)] = a.y | (b.y << 16);
        }
    } else {  // yuv444p10le
        for (int j = 0; j < 2; ++j) {
            int row = y0 + j;
            int yi = (row * W + x0) >> 1;
            int plane = (W * H) >> 1;
            uvec2 k0 = c10(rgb[j][0]), k1 = c10(rgb[j][1]), k2 = c10(rgb[j][2]), k3 = c10(rgb[j][3]);
            dst[yi] = y10(rgb[j][0]) | (y10(rgb[j][1]) << 16);
            dst[yi + 1] = y10(rgb[j][2]) | (y10(rgb[j][3]) << 16);
            dst[plane + yi] = k0.x | (k1.x << 16);
            dst[plane + yi + 1] = k2.x | (k3.x << 16);
            dst[2 * plane + yi] = k0.y | (k1.y << 16);
            dst[2 * plane + yi + 1] = k2.y | (k3.y << 16);
        }
    }
}
"""


def shader_source() -> str:
    return ("#version 450\n"
            "// Generated by ext360/vkshader.py from lens.GLSL_LENS - do not edit; run tools/build_shaders.py\n"
            f"layout(local_size_x = {LOCAL_X}, local_size_y = {LOCAL_Y}) in;\n"
            + _block_decl() + _lens_code() + _MAIN)


def source_hash() -> str:
    return hashlib.sha256(shader_source().encode()).hexdigest()


def compile_spirv(out_path: str) -> None:
    glslc = shutil.which("glslc")
    if not glslc:
        raise RuntimeError("glslc (shaderc) is needed to compile the Vulkan shader")
    src = out_path + ".comp"
    with open(src, "w") as fh:
        fh.write(shader_source())
    try:
        subprocess.run([glslc, "-fshader-stage=compute", "--target-env=vulkan1.1", "-O", src, "-o", out_path],
                       check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"shader compile failed:\n{e.stderr}") from e
    finally:
        if not out_path.startswith(SHADER_DIR):
            os.unlink(src)


def load_spirv() -> bytes:
    """The compiled shader matching the current source (packaged, cached, or freshly built)."""
    want = source_hash()
    packaged = os.path.join(SHADER_DIR, "reproject.spv")
    try:
        with open(packaged + ".sha256") as fh:
            if fh.read().strip() == want:
                with open(packaged, "rb") as f2:
                    return f2.read()
    except OSError:
        pass
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "ext360")
    os.makedirs(cache, exist_ok=True)
    cached = os.path.join(cache, f"reproject-{want[:16]}.spv")
    if not os.path.exists(cached):
        compile_spirv(cached)
    with open(cached, "rb") as fh:
        return fh.read()
