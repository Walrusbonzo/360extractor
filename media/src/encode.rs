//! Encoders, audio extraction, concatenation and remuxing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use anyhow::Result;
use ext360_core::insv::{InsvInfo, Layout, Rational};
use ext360_core::{AudioCodec, PixFmt};

use crate::decode::vulkan_device;
use crate::{hwaccel_present, path_str, render_node, run_checked, run_ok, HwAccel};

/// Encoders the app offers, in menu order: (ffmpeg encoder name, label).
pub const ENCODERS: [(&str, &str); 10] = [
    ("hevc_nvenc", "HEVC / H.265 – NVIDIA GPU (NVENC)"),
    ("hevc_vaapi", "HEVC / H.265 – GPU (VA-API)"),
    ("hevc_vulkan", "HEVC / H.265 – GPU (Vulkan)"),
    ("h264_nvenc", "H.264 – NVIDIA GPU (NVENC)"),
    ("h264_vaapi", "H.264 – GPU (VA-API)"),
    ("h264_vulkan", "H.264 – GPU (Vulkan)"),
    ("prores_ks_vulkan", "Apple ProRes – GPU (Vulkan), .mov"),
    ("prores_ks", "Apple ProRes – CPU, .mov"),
    ("libx265", "HEVC / H.265 – CPU (x265)"),
    ("libx264", "H.264 – CPU (x264)"),
];

/// ProRes flavours: (key, label, ffmpeg `-profile:v` value). Bitrates are Apple's
/// targets at 1080p29.97; they scale with pixel count and frame rate.
pub const PRORES_PROFILES: [(&str, &str, u32); 6] = [
    ("proxy", "ProRes 422 Proxy (~45 Mbit/s at 1080p)", 0),
    ("lt", "ProRes 422 LT (~102 Mbit/s)", 1),
    ("standard", "ProRes 422 (~147 Mbit/s)", 2),
    ("hq", "ProRes 422 HQ (~220 Mbit/s)", 3),
    ("4444", "ProRes 4444 (~330 Mbit/s)", 4),
    ("4444xq", "ProRes 4444 XQ (~500 Mbit/s)", 5),
];

/// Label of an encoder in [`ENCODERS`].
pub fn encoder_label(name: &str) -> Option<&'static str> {
    ENCODERS.iter().find(|(n, _)| *n == name).map(|(_, l)| *l)
}

/// `-profile:v` value of a ProRes profile key; unknown keys fall back to "hq".
pub fn prores_profile_value(key: &str) -> u32 {
    let find = |k: &str| PRORES_PROFILES.iter().find(|p| p.0 == k).map(|p| p.2);
    find(key).or_else(|| find("hq")).unwrap()
}

pub fn is_prores(name: &str) -> bool {
    name.starts_with("prores")
}

/// File extension for this video encoder and audio: ProRes and PCM audio go in a .mov.
pub fn container_ext(name: &str, audio: AudioCodec) -> &'static str {
    if is_prores(name) || audio.is_pcm() {
        ".mov"
    } else {
        ".mp4"
    }
}

/// `path` with the container extension (kept if it already matches, any case).
pub fn with_container_ext(path: impl AsRef<Path>, name: &str, audio: AudioCodec) -> PathBuf {
    let path = path.as_ref();
    let want = &container_ext(name, audio)[1..];
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case(want)) {
        return path.to_path_buf();
    }
    path.with_extension(want)
}

/// Raw frame format the renderer must produce for this encoder (the default profile is "hq").
pub fn output_pix_fmt(name: &str, prores_profile: &str) -> PixFmt {
    if !is_prores(name) {
        PixFmt::Nv12
    } else if prores_profile.starts_with("4444") {
        PixFmt::Yuv444p10le
    } else {
        PixFmt::Yuv422p10le
    }
}

/// Cuda, Vaapi, Vulkan or None (software) for an encoder name.
pub fn encoder_backend(name: &str) -> HwAccel {
    if name.ends_with("_nvenc") {
        HwAccel::Cuda
    } else if name.ends_with("_vaapi") {
        HwAccel::Vaapi
    } else if name.ends_with("_vulkan") {
        HwAccel::Vulkan
    } else {
        HwAccel::None
    }
}

/// Largest width/height the GPU encoder accepts (H.264 hardware stops at 4096).
pub fn max_frame_size(name: &str) -> Option<u32> {
    if encoder_backend(name) == HwAccel::None || is_prores(name) {
        None
    } else if name.starts_with("h264") {
        Some(4096)
    } else {
        Some(8192)
    }
}

/// (global args, filter args) needed to feed system-memory frames to `name`.
pub fn encoder_hw_args(name: &str, pix_fmt: PixFmt) -> (Vec<String>, Vec<String>) {
    let vf = || vec!["-vf".to_string(), format!("format={},hwupload", pix_fmt.name())];
    match encoder_backend(name) {
        HwAccel::Vaapi => {
            (vec!["-vaapi_device".into(), render_node().unwrap_or_else(|| "/dev/dri/renderD128".into())], vf())
        }
        HwAccel::Vulkan => (
            vec![
                "-init_hw_device".into(),
                format!("vulkan=enc:{}", vulkan_device()),
                "-filter_hw_device".into(),
                "enc".into(),
            ],
            vf(),
        ),
        // NVENC and the CPU encoders take system-memory frames directly.
        _ => (vec![], vec![]),
    }
}

/// The probe command [`encoder_works`] runs.
pub fn encoder_test_command(name: &str) -> Vec<String> {
    let (pre, vf) = encoder_hw_args(name, output_pix_fmt(name, "hq"));
    let mut args: Vec<String> = ["ffmpeg", "-hide_banner", "-v", "error"].map(String::from).to_vec();
    args.extend(pre);
    args.extend(["-f", "lavfi", "-i", "testsrc2=s=640x320:d=0.2"].map(String::from));
    args.extend(vf);
    args.extend(["-c:v".into(), name.into(), "-f".into(), "null".into(), "-".into()]);
    args
}

fn enc_cache() -> &'static Mutex<HashMap<String, bool>> {
    static CACHE: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Whether ffmpeg can encode with `name` on this machine (probed once, then cached).
pub fn encoder_works(name: &str) -> bool {
    if let Some(&ok) = enc_cache().lock().unwrap().get(name) {
        return ok;
    }
    let ok = hwaccel_present(encoder_backend(name)) && run_ok(&encoder_test_command(name), Duration::from_secs(30));
    enc_cache().lock().unwrap().insert(name.to_string(), ok);
    ok
}

/// Encoders from [`ENCODERS`] that work here, in menu order.
pub fn available_encoders() -> Vec<&'static str> {
    ENCODERS.iter().map(|(n, _)| *n).filter(|n| encoder_works(n)).collect()
}

/// Best working encoder, preferring the same GPU API as the decoder.
pub fn default_encoder(hw: Option<HwAccel>) -> &'static str {
    default_encoder_with(hw, encoder_works)
}

pub(crate) fn default_encoder_with(hw: Option<HwAccel>, mut works: impl FnMut(&str) -> bool) -> &'static str {
    let mut order = vec!["hevc_nvenc", "hevc_vaapi", "hevc_vulkan"];
    let matching = match hw {
        Some(HwAccel::Cuda) => Some("hevc_nvenc"),
        Some(HwAccel::Vaapi) => Some("hevc_vaapi"),
        Some(HwAccel::Vulkan) => Some("hevc_vulkan"),
        _ => None,
    };
    if let Some(m) = matching {
        order.retain(|e| *e != m);
        order.insert(0, m);
    }
    order.push("libx264");
    order.into_iter().find(|e| works(e)).unwrap_or("libx264")
}

/// The command [`extract_audio`] runs.
pub fn extract_audio_command(src: &Path, start: f64, duration: f64, out_path: &Path) -> Vec<String> {
    let pre = start.min(3.0);
    let mut args: Vec<String> = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", "-ss"].map(String::from).to_vec();
    args.push(format!("{:.6}", start - pre));
    args.extend(["-i".into(), path_str(src)]);
    args.extend(["-map", "0:a:0", "-vn", "-ss"].map(String::from));
    args.push(format!("{pre:.6}"));
    args.extend(["-t".into(), format!("{duration:.6}")]);
    args.extend(["-c:a", "copy", "-f", "mp4"].map(String::from));
    args.push(path_str(out_path));
    args
}

/// Cut [start, start+duration) of the first audio track by stream copy (no re-encode).
///
/// Input seeking alone would keep audio back to the previous *video* keyframe
/// (hidden only by an edit list, which concatenation ignores), so seek roughly
/// on the input and trim exactly on the output; AAC frames are ~21 ms each.
pub fn extract_audio(src: &Path, start: f64, duration: f64, out_path: &Path) -> Result<()> {
    run_checked(&extract_audio_command(src, start, duration, out_path))
}

/// ffmpeg reading raw BT.709 limited-range frames on stdin and writing MP4 (or MOV for
/// ProRes or PCM audio)
///
/// The raw format is `output_pix_fmt(encoder, prores_profile)`: NV12 normally,
/// 10-bit 4:2:2 / 4:4:4 planar for ProRes. `quality` (CRF/QP) is ignored for
/// ProRes, whose profile sets the bitrate. `audio` is a file (see
/// [`extract_audio`]) whose first audio track is stream-copied, or decoded to PCM.
#[allow(clippy::too_many_arguments)]
pub fn encode_command(
    out_path: &Path,
    width: u32,
    height: u32,
    fps: Rational,
    encoder: &str,
    quality: i32,
    audio: Option<&Path>,
    audio_codec: AudioCodec,
    prores_profile: &str,
) -> Vec<String> {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let pix_fmt = output_pix_fmt(encoder, prores_profile);
    let (pre, vf) = encoder_hw_args(encoder, pix_fmt);
    let mut args = s(&["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y"]);
    args.extend(pre);
    args.extend(s(&["-f", "rawvideo", "-pix_fmt", pix_fmt.name(), "-s"]));
    args.push(format!("{width}x{height}"));
    args.push("-framerate".into());
    args.push(format!("{}/{}", fps.num, fps.den));
    args.extend(s(&[
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-i", "pipe:0",
    ]));
    if let Some(a) = audio.filter(|a| !a.as_os_str().is_empty()) {
        args.extend(["-i".into(), path_str(a)]);
        args.extend(s(&["-map", "0:v:0", "-map", "1:a:0", "-c:a", audio_codec.ffmpeg_codec().unwrap_or("copy")]));
    }
    let q = quality.to_string();
    let backend = encoder_backend(encoder);
    if is_prores(encoder) {
        args.extend(vf);
        args.extend(s(&["-c:v", encoder, "-profile:v"]));
        args.push(prores_profile_value(prores_profile).to_string());
        args.extend(s(&["-vendor", "apl0"]));
    } else if backend == HwAccel::Vaapi {
        args.extend(vf);
        args.extend(s(&["-c:v", encoder, "-rc_mode", "CQP", "-qp", &q]));
    } else if backend == HwAccel::Vulkan {
        args.extend(vf);
        args.extend(s(&["-c:v", encoder, "-rc_mode", "cqp", "-qp", &q]));
    } else if backend == HwAccel::Cuda {
        // Constant-quality VBR: -cq plays the role of CRF, bitrate uncapped.
        args.extend(s(&["-c:v", encoder, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", &q, "-b:v", "0"]));
    } else if encoder == "libx265" {
        args.extend(s(&["-c:v", "libx265", "-preset", "medium", "-crf", &q, "-x265-params", "log-level=error"]));
    } else {
        args.extend(s(&["-c:v", "libx264", "-preset", "medium", "-crf", &q]));
    }
    if encoder == "libx265" {
        // hvc1 for Apple players. Not for the GPU encoders: hevc_vaapi's in-band
        // parameter sets don't match the hvcC box and hvc1 then decodes as garbage.
        args.extend(s(&["-tag:v", "hvc1"]));
    }
    // Colour tags come from the rawvideo input options above; repeating them as
    // output options breaks the GPU encoders.
    args.extend(s(&["-movflags", "+faststart"]));
    args.extend(s(&["-f", if container_ext(encoder, audio_codec) == ".mov" { "mov" } else { "mp4" }]));
    args.push(path_str(out_path));
    args
}

/// Contents of the concat-demuxer list file for `parts`.
pub fn concat_list(parts: &[impl AsRef<Path>]) -> String {
    parts.iter().map(|p| format!("file '{}'\n", path_str(p.as_ref()).replace('\'', "'\\''"))).collect()
}

/// The ffmpeg command [`concat_files`] runs with list file `list`.
pub fn concat_command(list: &Path, out_path: &Path) -> Vec<String> {
    let mut args: Vec<String> =
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"].map(String::from).to_vec();
    args.push(path_str(list));
    args.extend(["-c", "copy", "-movflags", "+faststart"].map(String::from));
    args.push(path_str(out_path));
    args
}

/// Join clips that share codec settings without re-encoding.
pub fn concat_files(parts: &[impl AsRef<Path>], out_path: &Path) -> Result<()> {
    let mut lst = out_path.as_os_str().to_os_string();
    lst.push(".txt");
    let lst = PathBuf::from(lst);
    std::fs::write(&lst, concat_list(parts))?;
    let r = run_checked(&concat_command(&lst, out_path));
    let _ = std::fs::remove_file(&lst);
    r
}

/// Lossless remux of an .insv into a standard MP4 (stream copy, no re-encode).
///
/// Keeps both lens tracks and the audio; drops Insta360's proprietary trailer.
pub fn remux_command(info: &InsvInfo, out_path: &Path) -> Vec<String> {
    let mut args: Vec<String> =
        ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-stats", "-y", "-i"].map(String::from).to_vec();
    args.push(path_str(&info.path));
    args.extend(["-map_metadata".into(), "0".into()]);
    const NAMES: [&str; 2] = ["Front lens (lens 0)", "Rear lens (lens 1)"];
    for s in &info.video_streams {
        args.extend(["-map".into(), format!("0:{}", s.index)]);
    }
    let tag = if info.video_streams[0].codec == "hevc" { "hvc1" } else { "avc1" };
    args.extend(["-map", "0:a?", "-c", "copy", "-tag:v", tag].map(String::from));
    for (i, _) in info.video_streams.iter().enumerate() {
        let handler = if info.layout == Layout::DualStream { NAMES[i] } else { "Dual fisheye" };
        args.push(format!("-metadata:s:v:{i}"));
        args.push(format!("handler_name={handler}"));
        args.push(format!("-disposition:v:{i}"));
        args.push(if i == 0 { "default" } else { "0" }.into());
    }
    if info.has_audio {
        args.extend(["-metadata:s:a:0", "handler_name=Audio"].map(String::from));
    }
    args.push(path_str(out_path));
    args
}
