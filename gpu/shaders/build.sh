#!/bin/sh
# Compile reproject.comp to the SPIR-V that is built into the app. Run it after
# editing the shader; needs glslc (Arch: pacman -S shaderc). Building the app doesn't.
set -e
cd "$(dirname "$0")"
exec glslc -fshader-stage=compute --target-env=vulkan1.1 -O reproject.comp -o reproject.spv
