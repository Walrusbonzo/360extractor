//! Command-line and backend selection tests.

use std::collections::BTreeMap;
use std::path::Path;

use ext360_core::insv::{InsvInfo, Layout, Rational, StreamInfo};
use ext360_core::{AudioCodec, PixFmt};

use crate::*;

fn stream(index: u32, w: u32, h: u32, fps: Rational, range: &str) -> StreamInfo {
    StreamInfo {
        index,
        codec: "hevc".into(),
        width: w,
        height: h,
        fps,
        nb_frames: 100,
        duration: 3.3,
        color_range: range.into(),
    }
}

pub(crate) fn info(layout: Layout) -> InsvInfo {
    let ntsc = Rational::new(30000, 1001);
    let streams = match layout {
        Layout::DualStream => vec![stream(0, 3840, 3840, ntsc, "pc"), stream(1, 3840, 3840, ntsc, "pc")],
        Layout::Sbs => vec![stream(0, 5760, 2880, Rational::new(30, 1), "tv")],
    };
    InsvInfo {
        path: "/x/v.insv".into(),
        duration: 3.3,
        fps: ntsc,
        nb_frames: 100,
        layout,
        lens_size: if layout == Layout::DualStream { 3840 } else { 2880 },
        video_streams: streams,
        has_audio: true,
        full_range: true,
        photo: false,
        camera: String::new(),
        serial: String::new(),
        firmware: String::new(),
        calibration: BTreeMap::new(),
        metadata: BTreeMap::new(),
    }
}

fn dual() -> InsvInfo {
    info(Layout::DualStream)
}

fn has(cmd: &[String], s: &str) -> bool {
    cmd.iter().any(|a| a == s)
}

fn after<'a>(cmd: &'a [String], flag: &str) -> &'a str {
    let i = cmd.iter().position(|a| a == flag).unwrap_or_else(|| panic!("{flag} not in {cmd:?}"));
    &cmd[i + 1]
}

fn pos(cmd: &[String], s: &str) -> usize {
    cmd.iter().position(|a| a == s).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn enc(out: &str, w: u32, h: u32, fps: Rational, e: &str, q: i32, audio: Option<&str>, profile: &str) -> Vec<String> {
    encode_command(Path::new(out), w, h, fps, e, q, audio.map(Path::new), AudioCodec::Copy, profile)
}

const R30: Rational = Rational { num: 30, den: 1 };
const NTSC: Rational = Rational { num: 30000, den: 1001 };

// ---- command building

#[test]
fn vaapi_decode_shares_one_device_and_stacks_on_gpu() {
    let cmd = decode_command(&dual(), 1.0, 1920, HwAccel::Vaapi, None, true);
    assert!(has(&cmd, "-init_hw_device"));
    let fc = after(&cmd, "-filter_complex");
    assert!(fc.contains("scale_vaapi=w=1920:h=1920"));
    assert!(fc.contains("hstack_vaapi"));
    assert_eq!(after(&cmd, "-pix_fmt"), "nv12");
    assert!(has(&cmd, "pipe:1"));
}

#[test]
fn fast_seek_flag() {
    assert!(has(&decode_command(&dual(), 5.0, 1024, HwAccel::None, None, false), "-noaccurate_seek"));
    assert!(!has(&decode_command(&dual(), 5.0, 1024, HwAccel::None, None, true), "-noaccurate_seek"));
}

#[test]
fn software_sbs_layout() {
    let cmd = decode_command(&info(Layout::Sbs), 0.0, 1440, HwAccel::None, None, true);
    assert!(after(&cmd, "-filter_complex").contains("scale=2880:1440"));
    assert!(!has(&cmd, "-ss"));
}

#[test]
fn vaapi_encode_avoids_flags_that_corrupt_output() {
    let cmd = enc("/o.mp4", 1920, 1080, NTSC, "hevc_vaapi", 20, Some("/a.m4a"), "hq");
    let p = pos(&cmd, "pipe:0");
    assert!(!has(&cmd, "hvc1"));
    assert!(!has(&cmd[p..], "-colorspace"));
    assert!(has(&cmd[..p], "-colorspace"));
    assert_eq!(after(&cmd, "-c:a"), "copy");
}

#[test]
fn pcm_audio_is_decoded_into_a_mov() {
    for (codec, name) in [(AudioCodec::Pcm16, "pcm_s16le"), (AudioCodec::Pcm24, "pcm_s24le")] {
        let cmd = encode_command(Path::new("/o.mov"), 640, 320, R30, "hevc_vaapi", 20, Some(Path::new("/a.m4a")), codec, "hq");
        assert_eq!(after(&cmd, "-c:a"), name);
        assert_eq!(cmd[cmd.len() - 2], "mov", "output format");
    }
}

#[test]
fn x265_tagged_hvc1() {
    let cmd = enc("/o.mp4", 640, 320, R30, "libx265", 20, None, "hq");
    assert_eq!(after(&cmd, "-tag:v"), "hvc1");
}

#[test]
fn remux_is_stream_copy_of_both_lenses() {
    let cmd = remux_command(&dual(), Path::new("/o.mp4"));
    assert_eq!(after(&cmd, "-c"), "copy");
    assert!(has(&cmd, "0:0"));
    assert!(has(&cmd, "0:1"));
    assert!(has(&cmd, "0:a?"));
}

// ---- backends

#[test]
fn cuda_and_vulkan_decode_scale_on_gpu_and_stack_on_cpu() {
    for (hw, scaler) in
        [(HwAccel::Cuda, "scale_cuda=w=1920:h=1920:format=nv12"), (HwAccel::Vulkan, "scale_vulkan=w=1920:h=1920")]
    {
        let cmd = decode_command(&dual(), 0.0, 1920, hw, None, true);
        assert_eq!(after(&cmd, "-init_hw_device").split('=').next().unwrap(), hw.name());
        assert_eq!(after(&cmd, "-hwaccel"), hw.name());
        let fc = after(&cmd, "-filter_complex");
        assert!(fc.contains(scaler));
        assert_eq!(fc.matches("hwdownload,format=nv12").count(), 2);
        assert!(fc.contains("[a][b]hstack=inputs=2[out]"));
    }
}

#[test]
fn full_resolution_still_converts_to_nv12_on_gpu() {
    for hw in AUTO_ORDER {
        let cmd = decode_command(&dual(), 0.0, 3840, hw, None, true);
        assert!(after(&cmd, "-filter_complex").contains("w=3840:h=3840"));
    }
}

#[test]
fn nvenc_encode_uses_constant_quality() {
    let cmd = enc("/o.mp4", 1920, 1080, R30, "hevc_nvenc", 21, None, "hq");
    assert_eq!(after(&cmd, "-cq"), "21");
    assert_eq!(after(&cmd, "-rc"), "vbr");
    assert!(!cmd.join(" ").contains("hwupload"));
    assert!(!has(&cmd, "hvc1"));
}

#[test]
fn vulkan_encode_uploads_to_its_own_device() {
    let cmd = enc("/o.mp4", 1920, 1080, R30, "hevc_vulkan", 21, None, "hq");
    assert_eq!(after(&cmd, "-filter_hw_device"), "enc");
    assert!(after(&cmd, "-init_hw_device").contains("vulkan=enc:"));
    assert_eq!(after(&cmd, "-rc_mode"), "cqp");
    assert!(has(&cmd, "format=nv12,hwupload"));
    assert!(!has(&cmd, "hvc1"));
}

#[test]
fn frame_size_limits() {
    assert_eq!(max_frame_size("h264_vulkan"), Some(4096));
    assert_eq!(max_frame_size("h264_nvenc"), Some(4096));
    assert_eq!(max_frame_size("hevc_vaapi"), Some(8192));
    assert_eq!(max_frame_size("libx264"), None);
}

#[test]
fn detect_prefers_choice_then_falls_back_in_auto_order() {
    use std::collections::HashMap;
    use HwAccel::{Cuda, Vaapi, Vulkan};
    let none = HwAccel::None;
    let mut works = HashMap::from([(Cuda, false), (Vaapi, true), (Vulkan, true)]);
    let detect = |w: &HashMap<HwAccel, bool>, prefer: Option<HwAccel>, env: Option<&str>| {
        detect_hwaccel_with(prefer, env, |hw| *w.get(&hw).unwrap_or(&true))
    };
    assert_eq!(detect(&works, Some(Vulkan), None), Vulkan);
    assert_eq!(detect(&works, Some(Cuda), None), Vaapi);
    assert_eq!(detect(&works, None, None), Vaapi); // auto
    assert_eq!(detect(&works, Some(none), None), none);
    works.insert(Vaapi, false);
    works.insert(Vulkan, false);
    assert_eq!(detect(&works, None, None), none);
    works.insert(Vaapi, true);
    assert_eq!(detect(&works, Some(Vaapi), Some("none")), none);
    // "auto" (or anything unknown) in the environment means auto order.
    assert_eq!(detect(&works, Some(Vulkan), Some("auto")), Vaapi);
}

#[test]
fn default_encoder_matches_decoder_api() {
    let ok = |e: &str| matches!(e, "hevc_vaapi" | "hevc_vulkan" | "libx264");
    assert_eq!(default_encoder_with(Some(HwAccel::Vulkan), ok), "hevc_vulkan");
    assert_eq!(default_encoder_with(Some(HwAccel::Vaapi), ok), "hevc_vaapi");
    assert_eq!(default_encoder_with(Some(HwAccel::Cuda), ok), "hevc_vaapi"); // NVENC missing
    assert_eq!(default_encoder_with(None, ok), "hevc_vaapi");
    assert_eq!(default_encoder_with(None, |_| false), "libx264");
}

#[test]
fn hwaccel_names_round_trip() {
    for hw in HwAccel::ALL {
        assert_eq!(HwAccel::from_name(hw.name()), Some(hw));
        assert!(!hw.label().is_empty());
    }
    assert_eq!(HwAccel::from_name("auto"), None);
    assert_eq!(HwAccel::None.short_label(), "CPU");
}

// ---- ProRes

#[test]
fn prores_cpu_command() {
    let cmd = enc("/o.mov", 1920, 1080, R30, "prores_ks", 20, Some("/a.m4a"), "hq");
    assert_eq!(after(&cmd, "-pix_fmt"), "yuv422p10le");
    assert_eq!(after(&cmd, "-profile:v"), "3");
    assert_eq!(after(&cmd, "-vendor"), "apl0");
    assert_eq!(&cmd[cmd.len() - 3..], ["-f", "mov", "/o.mov"]);
    assert!(!has(&cmd, "-crf"));
    assert!(!has(&cmd, "-qp"));
    assert_eq!(after(&cmd, "-c:a"), "copy");
}

#[test]
fn prores_4444_uses_full_chroma() {
    let cmd = enc("/o.mov", 1920, 1080, R30, "prores_ks", 20, None, "4444xq");
    assert_eq!(after(&cmd, "-pix_fmt"), "yuv444p10le");
    assert_eq!(after(&cmd, "-profile:v"), "5");
}

#[test]
fn prores_vulkan_uploads_10bit_frames() {
    let cmd = enc("/o.mov", 1920, 1080, R30, "prores_ks_vulkan", 20, None, "lt");
    assert!(has(&cmd, "format=yuv422p10le,hwupload"));
    assert_eq!(after(&cmd, "-filter_hw_device"), "enc");
    assert_eq!(after(&cmd, "-profile:v"), "1");
}

#[test]
fn containers_and_formats() {
    assert_eq!(container_ext("prores_ks", AudioCodec::Copy), ".mov");
    assert_eq!(container_ext("hevc_vaapi", AudioCodec::Copy), ".mp4");
    assert_eq!(container_ext("hevc_vaapi", AudioCodec::Pcm24), ".mov");
    assert_eq!(with_container_ext("/x/clip.mp4", "libx264", AudioCodec::Pcm16), Path::new("/x/clip.mov"));
    assert_eq!(with_container_ext("/x/clip.mp4", "prores_ks_vulkan", AudioCodec::Copy), Path::new("/x/clip.mov"));
    assert_eq!(with_container_ext("/x/clip.mov", "prores_ks", AudioCodec::Copy), Path::new("/x/clip.mov"));
    assert_eq!(with_container_ext("/x/clip.MOV", "prores_ks", AudioCodec::Copy), Path::new("/x/clip.MOV"));
    assert_eq!(with_container_ext("/x.d/clip", "libx264", AudioCodec::Copy), Path::new("/x.d/clip.mp4"));
    assert_eq!(with_container_ext("/x/.hidden", "libx264", AudioCodec::Copy), Path::new("/x/.hidden.mp4"));
    assert_eq!(output_pix_fmt("hevc_vulkan", "4444"), PixFmt::Nv12);
    assert_eq!(max_frame_size("prores_ks_vulkan"), None);
    let cmd = enc("/o.mp4", 64, 64, R30, "libx264", 20, None, "hq");
    assert_eq!(&cmd[cmd.len() - 3..cmd.len() - 1], ["-f", "mp4"]);
}

#[test]
fn frame_sizes() {
    assert_eq!(PixFmt::Nv12.frame_bytes(1920, 1080), 1920 * 1080 * 3 / 2);
    assert_eq!(PixFmt::Yuv422p10le.frame_bytes(1920, 1080), 1920 * 1080 * 4);
    assert_eq!(PixFmt::Yuv444p10le.frame_bytes(1920, 1080), 1920 * 1080 * 6);
    assert_eq!(PixFmt::Rgba.frame_bytes(1920, 1080), 1920 * 1080 * 4);
}

#[test]
fn concat_list_escapes_quotes() {
    assert_eq!(concat_list(&["/a/b.mp4", "/c/it's.mp4"]), "file '/a/b.mp4'\nfile '/c/it'\\''s.mp4'\n");
}
