#!/usr/bin/env python3
"""Regenerate and compile the Vulkan compute shader shipped in ext360/shaders/.

Run after changing ext360/vkshader.py or the lens model's GLSL. Needs glslc
(Arch: `pacman -S shaderc`). Users of the app don't need it: the compiled
SPIR-V is committed, and its SHA-256 lets the app detect a stale build.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ext360 import vkshader  # noqa: E402

os.makedirs(vkshader.SHADER_DIR, exist_ok=True)
out = os.path.join(vkshader.SHADER_DIR, "reproject.spv")
vkshader.compile_spirv(out)
with open(out + ".sha256", "w") as fh:
    fh.write(vkshader.source_hash() + "\n")
os.replace(out + ".comp", os.path.join(vkshader.SHADER_DIR, "reproject.comp"))
print(f"wrote {out} ({os.path.getsize(out)} bytes) and reproject.comp")
