//! End-to-end runs against real ffmpeg and hardware. Ignored by default:
//!
//!   EXT360_SAMPLE=/path/to/file.insv cargo test -p ext360-media --test real_run -- --ignored --nocapture
//!
//! Outputs go to EXT360_SCRATCH (default: the system temp dir). The sample is only read.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use ext360_core::insv::{probe, InsvInfo, Rational};
use ext360_media::*;

fn sample() -> InsvInfo {
    let p = std::env::var("EXT360_SAMPLE").expect("set EXT360_SAMPLE to an Insta360 .insv file");
    probe(&p).expect("probe sample")
}

/// Whether VA-API is expected to work here: the GPU the app would use isn't NVIDIA's,
/// whose VA-API driver only decodes (no scaling or encoding). Deliberately doesn't ask
/// the code under test, so that broken VA-API support on AMD/Intel still fails.
fn expect_vaapi() -> bool {
    let vendor = render_node().and_then(|node| {
        let name = Path::new(&node).file_name()?.to_owned();
        std::fs::read_to_string(Path::new("/sys/class/drm").join(name).join("device/vendor")).ok()
    });
    let expected = vendor.is_some_and(|v| v.trim() != "0x10de");
    if !expected {
        eprintln!("no AMD/Intel GPU; skipping VA-API checks");
    }
    expected
}

fn scratch() -> PathBuf {
    let d = std::env::var_os("EXT360_SCRATCH").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Decode `count` frames with Rust's FrameReader; returns them all.
fn read_frames(info: &InsvInfo, start: u64, lens: u32, hw: HwAccel, count: u64) -> Vec<Frame> {
    let mut r = FrameReader::new(info, start, lens, hw, Some(count), 6, true).expect("spawn ffmpeg");
    let mut frames = vec![];
    while let Some(f) = r.get(Some(Duration::from_secs(60))).expect("decode timed out") {
        frames.push(f);
    }
    assert_eq!(r.error(), "", "ffmpeg error ({hw})");
    r.close();
    frames
}

fn check_decode(hw: HwAccel) {
    let info = sample();
    let lens = 960u32;
    let want = 2 * lens as usize * lens as usize * 3 / 2;
    for start in [0u64, 17] {
        let t = std::time::Instant::now();
        let frames = read_frames(&info, start, lens, hw, 30);
        eprintln!("{hw}: start {start}: {} frames in {:.2?}", frames.len(), t.elapsed());
        assert_eq!(frames.len(), 30);
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(f.data.len(), want);
            assert_eq!(f.lens_px, lens);
            assert_eq!(f.index, start + i as u64);
        }
        // Not a blank image: luma varies.
        let y = &frames[5].data[..2 * (lens * lens) as usize];
        assert!(y.iter().max().unwrap() - y.iter().min().unwrap() > 50);
        // Seeking straight to a frame gives the same picture as decoding up to it.
        let nth = 12;
        let direct = read_frames(&info, start + nth as u64, lens, hw, 1).remove(0);
        assert_eq!(direct.index, start + nth as u64);
        let diff = direct.data.iter().zip(&frames[nth].data).filter(|(a, b)| a != b).count();
        eprintln!("{hw}: frame {}: seek vs decode: {diff} differing bytes of {want}", start + nth as u64);
        assert_eq!(diff, 0, "{hw}: seeking to frame {} gives a different picture", start + nth as u64);
    }
}

#[test]
#[ignore]
fn decode_vaapi() {
    if !expect_vaapi() {
        return;
    }
    assert_eq!(detect_hwaccel(&sample(), Some(HwAccel::Vaapi)), HwAccel::Vaapi);
    check_decode(HwAccel::Vaapi);
}

#[test]
#[ignore]
fn decode_vulkan() {
    assert!(hwaccel_works(&sample(), HwAccel::Vulkan));
    check_decode(HwAccel::Vulkan);
}

#[test]
#[ignore]
fn decode_software() {
    check_decode(HwAccel::None);
}

#[test]
#[ignore]
fn close_early_kills_ffmpeg() {
    let info = sample();
    let hw = detect_hwaccel(&info, None);
    eprintln!("decoding with {hw}");
    let mut r = FrameReader::new(&info, 0, 960, hw, None, 2, true).unwrap();
    assert!(r.get(Some(Duration::from_secs(30))).unwrap().is_some());
    // The queue fills and the reader thread blocks; close must still return promptly.
    std::thread::sleep(Duration::from_millis(500));
    let t = std::time::Instant::now();
    r.close();
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(matches!(r.get(Some(Duration::from_millis(10))), Ok(None)));
}

fn ffprobe(path: &Path, entries: &str) -> String {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-show_entries", entries, "-of", "default=nw=1"])
        .arg(path)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn encode_grey(encoder: &str, profile: &str) -> PathBuf {
    let (w, h, n) = (640u32, 320u32, 10);
    let out = with_container_ext(scratch().join(format!("grey_{encoder}")), encoder, ext360_core::AudioCodec::Copy);
    let pix = output_pix_fmt(encoder, profile);
    let frame: Vec<u8> = match pix {
        ext360_core::PixFmt::Nv12 => vec![128u8; pix.frame_bytes(w as usize, h as usize)],
        // 10-bit mid grey, little-endian 16-bit samples
        _ => [0u8, 2].repeat(pix.frame_bytes(w as usize, h as usize) / 2),
    };
    let argv = encode_command(&out, w, h, Rational::new(30000, 1001), encoder, 20, None, ext360_core::AudioCodec::Copy, profile);
    eprintln!("{}", argv.join(" "));
    let mut child = command(&argv).stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for _ in 0..n {
        stdin.write_all(&frame).unwrap();
    }
    drop(stdin);
    let res = child.wait_with_output().unwrap();
    assert!(res.status.success(), "{encoder}: {}", String::from_utf8_lossy(&res.stderr));
    out
}

#[test]
#[ignore]
fn encode_hevc_vaapi() {
    if !expect_vaapi() {
        return;
    }
    assert!(encoder_works("hevc_vaapi"));
    let out = encode_grey("hevc_vaapi", "hq");
    let p = ffprobe(&out, "stream=codec_name,codec_tag_string,width,height,nb_read_frames,color_space,color_range");
    eprintln!("{}:\n{p}", out.display());
    for want in ["codec_name=hevc", "codec_tag_string=hev1", "width=640", "height=320", "nb_read_frames=10"] {
        assert!(p.contains(want), "{want} missing");
    }
}

#[test]
#[ignore]
fn encode_prores_ks() {
    let out = encode_grey("prores_ks", "hq");
    let p = ffprobe(&out, "stream=codec_name,profile,pix_fmt,width,height,nb_read_frames,codec_tag_string");
    eprintln!("{}:\n{p}", out.display());
    for want in ["codec_name=prores", "profile=HQ", "pix_fmt=yuv422p10le", "width=640", "nb_read_frames=10"] {
        assert!(p.contains(want), "{want} missing");
    }
    let out = encode_grey("prores_ks", "4444xq");
    let p = ffprobe(&out, "stream=profile,pix_fmt");
    eprintln!("{}:\n{p}", out.display());
    // ffmpeg's ProRes decoder reports 4444 as 12-bit regardless of the 10-bit input.
    assert!(p.contains("profile=XQ") && p.contains("pix_fmt=yuv444p"));
}

#[test]
#[ignore]
fn audio_cut_and_concat() {
    let info = sample();
    let d = scratch();
    let (a1, a2) = (d.join("a1.m4a"), d.join("a2.m4a"));
    extract_audio(&info.path, 0.5, 1.0, &a1).unwrap();
    extract_audio(&info.path, 1.5, 1.0, &a2).unwrap();
    let joined = d.join("joined.m4a");
    concat_files(&[&a1, &a2], &joined).unwrap();
    for (p, want) in [(&a1, 1.0), (&a2, 1.0), (&joined, 2.0)] {
        let s = ffprobe(p, "format=duration");
        let dur: f64 = s.trim().trim_start_matches("duration=").parse().unwrap();
        eprintln!("{}: {dur:.3}s", p.display());
        assert!((dur - want).abs() < 0.05, "{} duration {dur}", p.display());
    }
    assert!(!d.join("joined.m4a.txt").exists());
}

#[test]
#[ignore]
fn available_encoders_here() {
    let encs = available_encoders();
    eprintln!("available: {encs:?}; default for vaapi: {}", default_encoder(Some(HwAccel::Vaapi)));
    if expect_vaapi() {
        assert!(encs.contains(&"hevc_vaapi"));
    }
    assert!(encs.contains(&"prores_ks"));
}
