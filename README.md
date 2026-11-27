# 360 Extractor

A Linux desktop editor for Insta360 `.insv` footage (built and tested on the X5). You can:

- **Cut clips** from the timeline (mark in/out, trim by dragging).
- **Reframe** each clip: choose the viewing angle (yaw, pitch, roll) and zoom (field of view).
- **Animate the view**: add keyframes and the camera moves smoothly from one angle/zoom to the next. Each
  transition can be smooth, linear, ease-in, ease-out or a hard cut.
- **Export** clips as normal flat videos (16:9, 9:16 vertical, square, custom), as wide or "tiny planet"
  shots, or as 360° videos.
- **Export the whole recording**, either as a lossless MP4 or as a 360° video for VLC and YouTube (see
  [below](#exporting-the-whole-video)).

## Requirements

- Linux with a Vulkan 1.1 driver: Mesa RADV/ANV, or NVIDIA's driver. All rendering is done with Vulkan compute;
  OpenGL isn't used.
- Python ≥ 3.11 with PySide6 and numpy. Vulkan is reached through the system loader (`libvulkan.so.1`) with
  `ctypes`, so there's no Python Vulkan package to install.
- `ffmpeg`/`ffprobe` on `PATH`. Version 6.1 or newer is needed for `hstack_vaapi`; 7.1 or newer for the Vulkan
  encoders.
- Optional GPU acceleration for decoding and encoding (see [GPU acceleration](#gpu-acceleration)). Without a GPU
  everything still works, just more slowly on the CPU.

On Arch / CachyOS:

```bash
sudo pacman -S pyside6 python-numpy ffmpeg vulkan-icd-loader vulkan-radeon   # or vulkan-intel / nvidia-utils
```

## Running

```bash
./ext360.sh                                   # open the editor
./ext360.sh "/path/VID_20260707_135751_00_020.insv"
./ext360.sh project.e360                      # reopen a saved project
```

`pyproject.toml` also defines an `ext360` command for installing into a Python virtual environment. Arch-based
distributions block `pip install --user` outside one. `ext360.desktop` is a launcher you can copy to
`~/.local/share/applications/`; edit its `Exec=` line to point at `ext360.sh` if `ext360` isn't on your `PATH`.

## Editing workflow

1. **Open** an `.insv` file (*File ▸ Open* or drag and drop). The camera model, firmware, lens calibration
   and GPU decoding are detected automatically.
2. **Level the horizon** (recommended when the camera was mounted tilted, as on handlebars):
   - Aim at the horizon and roll (Shift-drag) until it is straight, then press **H** (*View ▸ Set level*).
   - From then on yaw pans around true vertical, and the 360° overview and 360° exports are level.
   - Existing keyframes keep their framing. The level is saved in the project.
3. **Look around**:
   - Drag in the viewer to look around and use the mouse wheel to zoom.
   - Shift-drag or right-drag to roll. Double-click a point to centre on it.
   - Press **Tab** for the whole-sphere overview and click it to aim the view.
4. **Make a clip**: move to the start and press **I**, move to the end and press **O**, then press **C**. The clip
   starts with a keyframe holding the current view.
5. **Add transitions**:
   - Move the playhead, set a new view and press **K**. The view now moves from the first keyframe to the new
     one.
   - Choose how it moves in the *Transition →* column of the keyframe table.
   - Edit yaw, pitch, roll and FOV numerically in the table, or drag the diamonds on the timeline to retime them.
   - If you change the view between keyframes without pressing K, an orange badge appears. **Esc** discards the
     change.
   - To hold a view and then move quickly, press **K** at the moment the move should start; this stores the
     current view again. Then set the new view a second later and press **K**.
6. **Choose the output** per clip:
   - *Normal (rectilinear)* is a regular camera.
   - *Wide / tiny planet (stereographic)* handles big FOVs. Use pitch −90° and FOV 250°+ for a tiny planet.
   - *360° equirectangular* makes the clip a 360 video, with the keyframes rotating the sphere.
7. **Export** with *File ▸ Export clips* (Ctrl+E):
   - Pick the frame size, encoder and quality, or a ProRes profile (see [ProRes](#apple-prores)).
   - You can also join all clips into one video, without another re-encode.
   - Audio is copied from the source, not re-encoded.
8. **Save** the project with Ctrl+S. It is a small JSON `.e360` file next to the video.

The preview resolution can be changed under *View ▸ Preview quality*. Exports always decode at full
resolution unless you untick that option.

## GPU acceleration

Decoding and encoding can run on any of three GPU APIs. The stitching and reframing itself always runs on the
GPU through Vulkan compute.

| Backend | Decoding | Encoders | Hardware |
| --- | --- | --- | --- |
| **CUDA** | NVDEC (`-hwaccel cuda`, `scale_cuda`) | `hevc_nvenc`, `h264_nvenc` | NVIDIA, with the proprietary driver |
| **VA-API** | `-hwaccel vaapi`, `scale_vaapi`, `hstack_vaapi` | `hevc_vaapi`, `h264_vaapi` | AMD and Intel (Mesa) |
| **Vulkan** | Vulkan Video (`-hwaccel vulkan`, `scale_vulkan`) | `hevc_vulkan`, `h264_vulkan`, `prores_ks_vulkan` | AMD (RADV), Intel (ANV), NVIDIA |

- **Choosing a backend.** Pick one under *View ▸ Video decoding*; the choice is remembered. *Auto* tries CUDA,
  then VA-API, then Vulkan, and uses the first that decodes the file. If your choice doesn't work for a file, the
  app falls back automatically and says so in the status bar.
- **Encoders.** The export dialogs list every encoder that works on this machine. They default to the GPU HEVC
  encoder of the same API as the decoder.
- **Frame-size limit.** Hardware H.264 encoders stop at 4096 px. Use HEVC for 6K/8K 360° exports; the dialogs
  check this before starting.
- **Command line.** Use `--hwaccel {auto,cuda,vaapi,vulkan,none}` and `--encoder …`. `python3 -m ext360 info VID.insv`
  lists which backends and encoders work.
- **Environment.** `EXT360_HWACCEL` overrides the choice (e.g. `none` to force the CPU).
  `EXT360_CUDA_DEVICE` and `EXT360_VULKAN_DEVICE` pick the GPU index. `EXT360_VULKAN_DEVICE` also chooses the
  GPU that renders; without it the first discrete GPU is used.

Measured on a Radeon RX 9070 XT, exporting a 60 s 1080p clip from 8K X5 footage:

- Vulkan decode and encode ran at 64.6 fps.
- VA-API decode and encode ran at 57.9 fps.
- An all-Vulkan 8K (7680×3840) 360° export ran at 32 fps.
- CUDA/NVENC hasn't been run on NVIDIA hardware yet; its ffmpeg options were only syntax-checked.

### Keys

| Key | Action |
| --- | --- |
| Space | play / pause |
| ← / → | step one frame |
| Shift+← / → | jump 1 s |
| Ctrl+← / → | jump 10 s |
| I / O / C | mark in, mark out, add clip |
| K | set or update a keyframe from the current view |
| Del | delete the keyframe |
| [ / ] | previous / next keyframe |
| Tab | 360° overview |
| R | reset the view |
| L | roll 0 |
| H | set level from the current view |
| = / − | zoom |
| Esc | discard an unsaved view change |
| Ctrl+wheel (timeline) | zoom the timeline |

## Apple ProRes

For editing in DaVinci Resolve, Final Cut Pro or Premiere, choose an **Apple ProRes** encoder in either export
dialog, or use `--encoder prores_ks_vulkan` / `prores_ks` on the command line.

- **Encoders.** *ProRes – GPU (Vulkan)* uses ffmpeg's `prores_ks_vulkan`. *ProRes – CPU* uses `prores_ks`.
- **Profiles.** Proxy, LT, 422, **422 HQ** (default), 4444 and 4444 XQ (`--prores-profile`). The profile sets the
  bitrate, so the quality slider is hidden.
- **Output.** ProRes is written as a `.mov` file, with Apple's vendor tag and BT.709 colour tags. Audio is still
  stream-copied, and clips can still be joined without re-encoding.
- **True 10-bit.** Frames are rendered in floating point and converted to 10-bit on the GPU: 4:2:2, or 4:4:4 for
  the 4444 profiles. The extra colour resolution is real, not stretched from the 8-bit 4:2:0 used for H.264/HEVC.
  ProRes can't add detail beyond the 8-bit HEVC source, but it avoids another generation of lossy compression and
  keeps gradients smooth through grading.
- **360° in .mov.** 360° clips in ProRes `.mov` get the same 360° metadata as MP4.
- **File sizes are large.** 422 HQ is about 220 Mbit/s at 1080p30 and about 880 Mbit/s at 4K, roughly 6.6 GB
  per minute of 4K. A 6K 360° export is about 2 Gbit/s.

Measured on the RX 9070 XT:

- GPU encoder: 4K 422 HQ at 30 fps; 1080p at about 40 fps.
- CPU encoder: about 19 fps at 4K.

## Exporting the whole video

*File ▸ Export full video* offers two modes.

**Lossless MP4 (stream copy).** The original HEVC video and AAC audio are copied bit-for-bit into a standard
MP4, and Insta360's proprietary trailer (calibration, gyro, thumbnail) is dropped. VLC plays it, and it can
be uploaded anywhere. However, the picture is still the raw fisheye from each lens:

- Track 1 is the front lens and track 2 is the rear lens.
- The X4 and X5 record each lens as its own video track. Joining them into one 360° picture means moving
  pixels (*stitching*), and that requires a re-encode.
- So a lossless file cannot be a "look-around" 360 video.

**360° video (equirectangular).** Both lenses are stitched into one 2:1 equirectangular picture, and the
360° metadata that VLC and YouTube read is added (Spherical Video V1 and V2). The video is re-encoded on the
GPU (HEVC, quality 18 by default, which is visually very close to the source). The audio is still
stream-copied. The picture is centred on the current view's heading, and the horizon comes from the level you
set with **H**. Set the level first if the camera was mounted tilted.

## Command line

```bash
python3 -m ext360 info  VID.insv                    # camera, streams, calibration, working GPU backends
python3 -m ext360 remux VID.insv out.mp4            # lossless MP4 (stream copy)
python3 -m ext360 equirect VID.insv out_360.mp4 --width 5760 --yaw 0 --pitch 0 --roll 0 --hwaccel vulkan
python3 -m ext360 export project.e360 --out clips/ --hwaccel cuda --encoder hevc_nvenc
python3 -m ext360 export project.e360 --encoder prores_ks_vulkan --prores-profile hq   # ProRes .mov
```

## How it works

- `ext360/insv.py` reads the stream layout with ffprobe. It also decodes Insta360's trailer, a protobuf record
  ending in the magic `8db42d69…`, which holds the camera model, serial, firmware and per-lens calibration.
- `ext360/lens.py` holds the calibrated lens model, in numpy and in matching GLSL. It maps a 3-D direction to a
  pixel in each lens and feathers the two lenses across the overlap.
  - The model is the unified-sphere (Mei) projection with Insta360's own distortion terms. Its parameters come
    from the camera's `offset_v6`/`v3` calibration strings, plus the sensor window crop (field 27) and the lens
    track order (field 80).
  - The seam is stitched at an assumed 30 m. Distant scenery lines up to about 1–2 px; very near objects such
    as hands can show some parallax ghosting.
  - `tools/lens_check.py` measures seam alignment on any file.
- `ext360/media.py` decodes with ffmpeg on CUDA, VA-API, Vulkan or the CPU. Both lens tracks are decoded and
  scaled on the GPU and placed side by side; VA-API does that on the GPU too, the others on the CPU. The result is
  piped out as NV12 frames.
- `ext360/vkrender.py` runs one Vulkan compute shader per frame (`ext360/vk.py` is a small `ctypes` layer
  over the Vulkan API).
  - For each output pixel the shader computes a view ray (rectilinear, stereographic or equirectangular),
    rotates it by the keyframed view and samples the lens model.
  - It writes the result straight in the format needed: RGBA for the preview, NV12 for H.264/HEVC, or 10-bit
    4:2:2 / 4:4:4 for ProRes. Wide, small outputs are supersampled to avoid aliasing.
  - The preview and the export use the same shader, so what you see is what you get.
  - Exports need no display at all, so the command line also works over SSH or on a headless machine.
  - It runs on the GPU's compute-only queue, so it doesn't stall behind ffmpeg's Vulkan decode/encode work.
- `ext360/vkshader.py` generates the shader source from the lens model's GLSL.
  - `ext360/shaders/reproject.spv` is the compiled SPIR-V, committed so users don't need a shader compiler.
  - After changing the shader or the lens model, run `python3 tools/build_shaders.py`; it needs `glslc` from
    `shaderc`. If the committed build is stale and `glslc` is installed, the app recompiles into
    `~/.cache/ext360/`.
- `ext360/spherical.py` injects the 360° metadata boxes into the MP4 without loading the media data.

Tests: `python3 -m unittest discover -s tests -v`. Set `EXT360_SAMPLE=/path/to/file.insv` to include a check
against real footage.
