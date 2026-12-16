# 360 Extractor

A Linux desktop editor for Insta360 `.insv` footage and `.insp` photos, written in Rust and tested with the X5. You can:

- **Cut clips** from the timeline (mark in/out, trim by dragging).
- **Reframe** each clip: choose the viewing angle (yaw, pitch, roll) and zoom (field of view).
- **Animate the view** with keyframes. Each transition can be smooth, linear, ease-in, ease-out or a hard cut.
- **Stabilise** shaky footage, **lock the horizon** and correct **rolling shutter** using the camera's motion
  sensors.
- **Export** clips as flat videos (16:9, 9:16, square, custom), as wide or "tiny planet" shots, or as 360° videos.
- **Animate photos**: an `.insp` photo can be cut, keyframed and exported like a video.
- **Save still images** from a video or photo on the command line.
- **Export the whole recording** as a lossless MP4 or as a 360° video for VLC and YouTube.

## Requirements

- Linux with a Vulkan 1.1 driver (Mesa RADV/ANV or NVIDIA). All rendering uses Vulkan compute.
- `ffmpeg`/`ffprobe` on `PATH`: 6.1 or newer for `hstack_vaapi`, 7.1 or newer for the Vulkan encoders.
- To build: Rust 1.88 or newer, FFmpeg's development headers and `clang`.

On Arch / CachyOS:

```bash
sudo pacman -S rust clang ffmpeg vulkan-icd-loader vulkan-radeon   # or vulkan-intel / nvidia-utils
```

## Building and running

```bash
cargo build --release
./target/release/ext360                         # open the editor
./target/release/ext360 VID.insv                # open a video
./target/release/ext360 IMG.insp                # open a photo
./target/release/ext360 project.e360            # open a saved project
```

Settings, including the export panel's last choices, are stored in `~/.config/ext360/settings.json`.

To add *360 Extractor* to the application menu:

```bash
sed "s|^Exec=ext360|Exec=$PWD/target/release/ext360|" ext360.desktop > ~/.local/share/applications/ext360.desktop
install -Dm644 app/assets/ext360.svg ~/.local/share/icons/hicolor/scalable/apps/ext360.svg
```

## Editing workflow

1. **Open** an `.insv` or `.insp` file (*File ▸ Open* or drag and drop). The camera model, lens calibration and GPU decoding
   are detected automatically.
2. **Level the horizon.** With *Horizon lock* on this is automatic. Otherwise, if the camera was mounted tilted,
   roll the view (Shift-drag) until the horizon is straight and press **H** (*View ▸ Set level*). Yaw then pans
   around true vertical, and the level is saved in the project.
3. **Look around.** Drag to look, scroll to zoom, Shift-drag or right-drag to roll, double-click to centre on a
   point. **Tab** shows the whole-sphere overview; click it to aim the view.
4. **Make a clip.** Press **I** at the start, **O** at the end, then **C**. The clip starts with a keyframe holding
   the current view.
5. **Add keyframes.** Move the playhead, set a new view and press **K**.
   - The keyframe table sets each transition's easing and turn direction (*Auto*, *Clockwise* or
     *Anticlockwise*; with both keyframes facing the same way, a direction makes a full 360° turn). Yaw, pitch,
     roll and FOV can be edited there too.
   - Drag the diamonds on the timeline to retime keyframes.
   - An orange badge marks a view change that hasn't been stored with **K**; **Esc** discards it.
6. **Choose the output** per clip:
   - *Normal (rectilinear)*: a regular camera.
   - *Wide / tiny planet (stereographic)*: for large FOVs. Pitch −90° and FOV 250°+ gives a tiny planet.
   - *360° equirectangular*: a 360° video, with the keyframes rotating the sphere.
7. **Export** from the panel at the bottom right: choose all clips or the selected one, the frame size, encoder
   and quality (or a ProRes profile), then press *Export* (Ctrl+E). The clips can also be joined into one file
   without re-encoding. Audio is copied from the source or written as 16/24-bit PCM in a `.mov`. The panel keeps
   your last choices, folder included, for every video. Until a folder is chosen it defaults to the video's
   folder (or a `clips` folder inside it, if there is one).
8. **Save** the project with Ctrl+S, as a small JSON `.e360` file next to the video.

### Photos

A photo behaves like a 30-second video in which nothing moves (longer if a project's clips need it), at 30 fps. For
another frame rate, add `"photo_fps": 59.94` at the top level of the `.e360` file or use `ext360 export --fps 59.94`.
Horizon lock works for photos. *Smooth* and *Lock direction* have no effect, and exports have no audio.

*View ▸ Preview quality* sets the preview resolution. Exports decode at full resolution.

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

## Stabilisation, horizon lock and rolling shutter

These use the gyro and accelerometer data stored in the `.insv` file. They are set at the top of the side panel,
apply to the whole project (preview and exports), and the last choice is used for newly opened videos.

- **Off / Smooth / Lock direction.** *Smooth* removes shake and follows the camera as it turns; higher
  *Smoothness* follows more slowly. *Lock direction* keeps facing one way however the camera turns, and can
  drift slowly over long recordings because the camera has no compass.
- **Horizon lock** keeps the horizon level. Shift-drag still rolls on purpose.
- **Rolling shutter correction** places each row of the picture using the camera's rotation at the moment that
  row was read, which reduces skew and wobble in fast pans.
- Changing these keeps existing keyframes pointed at the same thing. Turning on horizon lock removes their roll.
- The 360° picture is only rotated, so nothing is cropped. Motion blur in the footage remains.

## GPU acceleration

Stitching and reframing always run on the GPU through Vulkan compute. Decoding and encoding can use any of:

| Backend | Decoding | Encoders | Hardware |
| --- | --- | --- | --- |
| **CUDA** | NVDEC | `hevc_nvenc`, `h264_nvenc` | NVIDIA, proprietary driver |
| **VA-API** | `-hwaccel vaapi` | `hevc_vaapi`, `h264_vaapi` | AMD and Intel (Mesa) |
| **Vulkan** | Vulkan Video | `hevc_vulkan`, `h264_vulkan`, `prores_ks_vulkan` | AMD (RADV), Intel (ANV), NVIDIA |

- Choose a backend under *View ▸ Video decoding*. *Auto* tries CUDA, then VA-API, then Vulkan. If a backend can't
  decode a file, the app falls back to the next one and says so in the status bar.
- The export panel and dialog list the encoders that work on this machine, defaulting to the GPU HEVC encoder of the
  decoding API.
- Hardware H.264 encoders are limited to 4096 px wide; use HEVC for 6K/8K 360° exports.
- With *Auto* or *Vulkan* decoding, and a GPU that can decode the file's codec with Vulkan Video, frames are
  decoded in-process and stay on the GPU. Otherwise decoding runs through an `ffmpeg` subprocess.
  `ext360 info VID.insv` shows which backends, encoders and decoding path a file uses.

Environment variables:

| Variable | Effect |
| --- | --- |
| `EXT360_HWACCEL` | Override the decoding backend (`auto`, `cuda`, `vaapi`, `vulkan`, `none`) |
| `EXT360_CUDA_DEVICE` | CUDA GPU index |
| `EXT360_VULKAN_DEVICE` | Vulkan GPU index for decoding, encoding and rendering (default: first discrete GPU) |
| `EXT360_NATIVE_DECODE=0` | Always decode through `ffmpeg` |

## Apple ProRes

Choose an **Apple ProRes** encoder in the export panel or the full-video export dialog, or `--encoder prores_ks_vulkan` (GPU) /
`prores_ks` (CPU) on the command line.

- Profiles: Proxy, LT, 422, **422 HQ** (default), 4444 and 4444 XQ (`--prores-profile`). The profile sets the
  bitrate, so there is no quality setting.
- Output is a `.mov` with BT.709 colour tags. Frames are converted to 10-bit 4:2:2 (4:4:4 for the 4444 profiles)
  from floating-point renders. 360° clips get the same 360° metadata as MP4.
- Files are large: 422 HQ is about 880 Mbit/s at 4K.

## Exporting the whole video

*File ▸ Export full video* (Ctrl+Shift+E) offers two modes. It reopens with the choices of the last export, including
the folder:

- **Lossless MP4.** The original video and audio are copied bit-for-bit, without Insta360's proprietary trailer.
  The picture is still the raw fisheye from each lens (track 1 front, track 2 rear), because combining them
  requires a re-encode.
- **360° video.** Both lenses are stitched into a 2:1 equirectangular picture with Spherical Video V1 and V2
  metadata, re-encoded on the GPU (quality 22 by default) with the audio copied. The picture is centred on the
  current view's heading and levelled by the horizon lock or the level set with **H**.

## Command line

The `ext360` binary also works without a window:

```bash
ext360 info  VID.insv                    # camera, streams, calibration, GPU backends, stabilisation
ext360 remux VID.insv out.mp4            # lossless MP4
ext360 equirect VID.insv out_360.mp4 --width 5760 --yaw 0 --pitch 0 --roll 0 --hwaccel vulkan
ext360 equirect VID.insv out_360.mp4 --stabilize smooth --horizon-lock --rolling-shutter
ext360 export project.e360 --out clips/ --hwaccel cuda --encoder hevc_nvenc
ext360 export project.e360 --encoder prores_ks_vulkan --prores-profile hq
ext360 export project.e360 --audio pcm24
ext360 export photo.e360 --fps 59.94     # a project whose source is an .insp photo
```

`still` saves reframed images from a video or photo, as `.jpg` or `.png`:

```bash
ext360 still IMG.insp out.jpg --yaw 30 --pitch -10 --fov 100 --size 3840x2160 --horizon-lock
ext360 still IMG.insp planet.png --projection stereographic --pitch -90 --fov 280 --size 2160x2160
ext360 still VID.insv out.jpg --time 12.5
ext360 still VID.insv out.jpg --time 3 --time 12.5           # out_00003.000.jpg, out_00012.500.jpg
ext360 still VID.insv out.jpg --every 10 --start 5 --end 60  # one image every 10 s
```

`equirect` and `still` have stabilisation off by default; `export` uses the project's settings. `ext360 <command> --help`
lists every option.

## How it works

| Crate | Contents |
| --- | --- |
| `core` | `.insv` probing and trailer parsing, gyro stabilisation, project model, lens model, 360° metadata |
| `media` | ffmpeg command building, the frame reader, encoders |
| `av` | in-process Vulkan Video decoding with FFmpeg's libraries |
| `gpu` | the Vulkan compute renderer and its shader |
| `app` | the `ext360` binary: export pipeline, CLI and editor |

- `core/src/insv.rs` reads the stream layout with ffprobe and decodes Insta360's trailer, which holds the camera
  model, firmware and per-lens calibration. `core/src/gyro.rs` reads its 1 kHz gyro and accelerometer samples.
- An `.insp` photo is a JPEG of both fisheyes side by side plus the same kind of trailer. Its lenses are in the
  opposite order to the X5's video tracks.
- `core/src/lens.rs` builds the lens model from the calibration: a unified-sphere (Mei) projection with
  Insta360's distortion terms. The seam is stitched at an assumed 30 m, so very near objects can show parallax.
- `gpu/shaders/reproject.comp` computes a view ray for each output pixel (rectilinear, stereographic or
  equirectangular), rotates it by the view, samples both lenses and feathers the seam. It writes RGBA for the
  preview, NV12 for H.264/HEVC or 10-bit YUV for ProRes. The preview and export use the same shader.
- The compiled SPIR-V is committed. After editing the shader, run `gpu/shaders/build.sh` (needs `glslc`).
- `core/src/spherical.rs` injects 360° metadata into the MP4 without rewriting the media data.
- The editor uses [egui](https://github.com/emilk/egui) on wgpu (Vulkan); preview audio plays through `cpal`.

## Tests

```bash
cargo test --workspace
```

To also run the real-footage tests, including a headless GUI test:

```bash
EXT360_SAMPLE=/path/to/file.insv cargo test --workspace -- --include-ignored --test-threads=1
```
