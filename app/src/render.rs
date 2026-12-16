//! Offline rendering: clips, still images and full-length 360° exports, plus lossless remux.
//!
//! Frames are decoded (in-process with Vulkan Video, or by ffmpeg), reprojected
//! on the GPU with the same shader as the preview, read back in the encoder's
//! pixel format and piped into ffmpeg, which encodes the video and copies the
//! source audio or converts it to PCM.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use ext360_core::gyro::{MotionTrack, StabSettings, Stabilizer};
use ext360_core::insv::InsvInfo;
use ext360_core::lens::lenses_for_info;
use ext360_core::project::{Clip, Easing, Keyframe, View};
use ext360_core::{AudioCodec, Mat3, PixFmt, Projection, Uniforms};
use ext360_gpu::{fine_supersampling, Renderer};
use ext360_media as media;

use crate::decode::{Decode, Reader};

use ext360_core::mat::mul;

/// Default QP/CRF for 360° exports: 22 keeps PSNR within ~0.7 dB of 18 at about 70% of the size.
pub const EQUIRECT_QUALITY: i32 = 22;

/// The user stopped the export (returned by a progress callback).
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// progress(done, total, message) -> false to cancel
pub trait Progress: FnMut(u64, u64, &str) -> bool {}
impl<F: FnMut(u64, u64, &str) -> bool> Progress for F {}

#[derive(Clone)]
pub struct ClipJob {
    pub clip: Clip,
    pub out_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub encoder: String,
    pub quality: i32,
    pub full_res: bool,
    /// World -> body rotation (Project.level); None = camera frame.
    pub level: Option<Mat3>,
    /// Gyro stabilisation; replaces `level` (which it already includes).
    pub stab: Option<Arc<Stabilizer>>,
    /// How frames are decoded (see [`Decode::choose`]).
    pub decode: Decode,
    pub prores_profile: String,
    pub audio: AudioCodec,
}

/// Shader parameters for this file's lens calibration (generic fisheyes if there is none).
pub fn lens_setup(info: &InsvInfo) -> Uniforms {
    match lenses_for_info(info) {
        Ok(lenses) => {
            let mut u = Uniforms::new();
            for l in &lenses {
                u.extend(l.uniforms());
            }
            u
        }
        Err(e) => {
            eprintln!("ext360: no usable lens calibration ({e:#}); using a generic fisheye model");
            ext360_gpu::generic_lens_values()
        }
    }
}

/// The stabiliser for these settings (None when everything is off).
pub fn stabilizer(info: &InsvInfo, s: &StabSettings, level: &Mat3) -> Result<Option<Arc<Stabilizer>>> {
    if s.is_off() {
        return Ok(None);
    }
    let track = MotionTrack::load(info).context("stabilisation isn't possible")?;
    Ok(Some(Arc::new(Stabilizer::new(&track, s, level))))
}

/// Frame size actually rendered: width a multiple of 4 and height even (YUV packing).
pub fn output_size(clip: &Clip, width: u32, height: u32) -> (u32, u32) {
    if clip.projection == Projection::Equirect {
        let w = width - width % 4;
        return (w, w / 2 - (w / 2) % 2);
    }
    (width - width % 4, height - height % 2)
}

/// A Vulkan renderer for exports (reuse it across clips).
pub fn new_renderer() -> Result<Renderer> {
    Renderer::new().map_err(|e| {
        anyhow!(
            "Vulkan is needed for rendering but isn't usable here ({e:#}). Install your GPU's Vulkan driver \
             (e.g. vulkan-radeon, vulkan-intel or nvidia-utils)."
        )
    })
}

/// Clip name made safe for a file name (None if nothing is left).
pub fn safe_name(name: &str) -> Option<String> {
    // Keep letters, digits, _ - . and spaces; each run of other characters becomes one underscore.
    let mut out = String::new();
    let mut in_run = false;
    for c in name.chars() {
        if c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ' ') {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    let t = out.trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// `dir/.name<suffix>`: hidden temporary file next to the output.
fn tmp_name(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    path.with_file_name(format!(".{name}{suffix}"))
}

/// Removes a file when dropped unless disarmed.
struct TempFile(Option<PathBuf>);

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Feeds the encoder's stdin from a thread so rendering never waits on it.
struct PipeWriter {
    tx: Option<mpsc::SyncSender<Vec<u8>>>,
    handle: Option<thread::JoinHandle<std::result::Result<(), String>>>,
}

impl PipeWriter {
    fn new(mut stdin: std::process::ChildStdin) -> Self {
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(4);
        let handle = thread::spawn(move || {
            for b in rx {
                stdin.write_all(&b).map_err(|e| format!("encoder pipe closed ({e})"))?;
            }
            Ok(())
        });
        PipeWriter { tx: Some(tx), handle: Some(handle) }
    }

    fn put(&mut self, b: Vec<u8>) -> Result<()> {
        if self.tx.as_ref().unwrap().send(b).is_err() {
            // The writer thread ended: report why.
            return Err(anyhow!(self.finish().err().unwrap_or_else(|| "encoder stopped".into())));
        }
        Ok(())
    }

    /// Close stdin and wait for everything queued to be written.
    fn finish(&mut self) -> std::result::Result<(), String> {
        self.tx = None;
        match self.handle.take() {
            Some(h) => h.join().unwrap_or_else(|_| Err("encoder writer panicked".into())),
            None => Ok(()),
        }
    }
}

pub fn render_clip(info: &InsvInfo, job: &ClipJob, progress: &mut dyn Progress, renderer: Option<&mut Renderer>) -> Result<()> {
    let clip = &job.clip;
    let (w, h) = output_size(clip, job.width, job.height);
    let fps = info.fps;
    let start_idx = info.time_to_frame(clip.start);
    let n = ((clip.duration() * fps.as_f64()).round() as u64).min(info.nb_frames - start_idx).max(1);
    let lens_px = if job.full_res { info.lens_size } else { (info.lens_size / 2).max(512) };
    if let Some(limit) = media::max_frame_size(&job.encoder) {
        if w.max(h) > limit {
            bail!(
                "{} can't encode {w}×{h} (max {limit} px); choose an HEVC encoder or a smaller size.",
                media::encoder_label(&job.encoder).unwrap_or(&job.encoder)
            );
        }
    }
    let mut own;
    let renderer = match renderer {
        Some(r) => r,
        None => {
            own = new_renderer()?;
            &mut own
        }
    };
    renderer.configure(info.full_range, lens_setup(info));
    let pix_fmt = media::output_pix_fmt(&job.encoder, &job.prores_profile);

    let ext = job.out_path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_else(|| ".mp4".into());
    let mut tmp = TempFile(Some(tmp_name(&job.out_path, &format!(".part{ext}"))));
    let tmp_path = tmp.0.clone().unwrap();
    let mut audio = TempFile(None);
    if info.has_audio {
        let a = tmp_name(&job.out_path, ".audio.m4a");
        // No audio in this range is fine: export silently without.
        if media::extract_audio(&info.path, info.frame_to_time(start_idx), n as f64 / fps.as_f64(), &a).is_ok() {
            audio.0 = Some(a);
        } else {
            let _ = std::fs::remove_file(&a);
        }
    }
    let cmd = media::encode_command(&tmp_path, w, h, fps, &job.encoder, job.quality, audio.0.as_deref(), job.audio, &job.prores_profile);
    let mut enc = media::command(&cmd)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting the encoder (ffmpeg)")?;
    // Collect the encoder's stderr on a thread so it can never block on a full pipe.
    let mut stderr = enc.stderr.take().unwrap();
    let err_thread = thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    let mut writer = PipeWriter::new(enc.stdin.take().unwrap());
    let mut reader = Reader::open(info, start_idx, lens_px, job.decode, Some(n), 4, true).context("starting the decoder")?;

    let result = (|| -> Result<()> {
        let t0 = Instant::now();
        let mut done = 0u64;
        while done < n {
            let frame = match reader.get(Some(Duration::from_secs(60))) {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(_) => bail!("decoder stalled"),
            };
            let frame_index = frame.index();
            // A photo is the same picture every time: upload it once.
            if done == 0 || !info.photo {
                frame.upload(renderer)?;
            }
            let view = clip.view_at(info.frame_to_time(frame_index));
            let fov = if clip.projection == Projection::Equirect { 360.0 } else { view.fov };
            let base = job.stab.as_ref().map(|s| s.base(frame_index)).or(job.level);
            renderer.set_rolling_shutter(job.stab.as_ref().map_or([0.0; 3], |s| s.rolling(frame_index)));
            let m = match &base {
                Some(l) => mul(l, &view.matrix()),
                None => view.matrix(),
            };
            let samples = info.photo.then(|| fine_supersampling(clip.projection, fov, w, lens_px));
            let buf = renderer.render(&m, fov, clip.projection, w, h, pix_fmt, samples)?.to_vec();
            writer.put(buf)?;
            done += 1;
            let el = t0.elapsed().as_secs_f64().max(1e-6);
            if !progress(done, n, &format!("{done}/{n} frames · {:.1} fps", done as f64 / el)) {
                return Err(Cancelled.into());
            }
        }
        if done == 0 {
            let e = reader.error();
            bail!("decoder produced no frames{}", if e.is_empty() { String::new() } else { format!(": {e}") });
        }
        let wres = writer.finish();
        let status = enc.wait()?;
        let err = err_thread.join().unwrap_or_default();
        if !status.success() || wres.is_err() {
            let detail = wres.err().unwrap_or_else(|| {
                err.trim().lines().last().map(str::to_string).unwrap_or_else(|| format!("exit status {status}"))
            });
            bail!("encoder failed: {detail}");
        }
        if clip.projection == Projection::Equirect {
            progress(done, n, "Writing 360° metadata…");
            ext360_core::spherical::inject_spherical(&tmp_path)?;
        }
        std::fs::rename(&tmp_path, &job.out_path).with_context(|| format!("writing {}", job.out_path.display()))?;
        tmp.0 = None;
        Ok(())
    })();
    reader.close();
    if result.is_err() {
        drop(writer);
        let _ = enc.kill();
        let _ = enc.wait();
    }
    result
}

/// A clip spanning the file (or a range) rendered as a 360° video.
///
/// `view` sets which way is "forward" and levels the horizon (yaw/pitch/roll).
pub fn full_equirect_clip(info: &InsvInfo, view: View, start: f64, end: Option<f64>) -> Clip {
    let end = end.unwrap_or(info.duration);
    let v = View { fov: 360.0, ..view };
    let mut c = Clip::new("360", start, end).with_projection(Projection::Equirect);
    c.keyframes = vec![Keyframe::new(start, v, Easing::Hold)];
    c
}

/// How [`render_still`] frames a picture.
pub struct StillView {
    pub view: View,
    pub projection: Projection,
    pub width: u32,
    pub height: u32,
    pub stab: Option<Arc<Stabilizer>>,
    pub decode: Decode,
}

/// Whether `path` has an extension that [`render_still`] can write.
pub fn is_still_path(path: &Path) -> bool {
    still_args(path).is_some()
}

/// ffmpeg output options for a still, by file extension.
fn still_args(path: &Path) -> Option<&'static [&'static str]> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => Some(&["-vf", "scale=out_color_matrix=bt601:out_range=pc,format=yuvj420p", "-c:v", "mjpeg", "-q:v", "2"]),
        "png" => Some(&["-c:v", "png", "-pix_fmt", "rgb24"]),
        _ => None,
    }
}

/// Render frame `index` as a JPEG or PNG.
pub fn render_still(info: &InsvInfo, s: &StillView, index: u64, out: &Path, renderer: &mut Renderer) -> Result<()> {
    let codec = still_args(out).ok_or_else(|| anyhow!("{}: the output must be a .jpg or .png file", out.display()))?;
    let mut reader = Reader::open(info, index, info.lens_size, s.decode, Some(1), 1, true).context("starting the decoder")?;
    let frame = match reader.get(Some(Duration::from_secs(60))) {
        Ok(Some(f)) => f,
        Ok(None) => bail!("could not decode frame {index}: {}", reader.error()),
        Err(_) => bail!("decoder stalled"),
    };
    frame.upload(renderer)?;
    let m = match &s.stab {
        Some(st) => mul(&st.base(index), &s.view.matrix()),
        None => s.view.matrix(),
    };
    renderer.set_rolling_shutter(s.stab.as_ref().map_or([0.0; 3], |st| st.rolling(index)));
    let samples = fine_supersampling(s.projection, s.view.fov, s.width, info.lens_size);
    let rgba = renderer.render(&m, s.view.fov, s.projection, s.width, s.height, PixFmt::Rgba, Some(samples))?;
    reader.close();

    let ext = out.extension().unwrap_or_default().to_string_lossy();
    let mut tmp = TempFile(Some(tmp_name(out, &format!(".part.{ext}"))));
    let tmp_path = tmp.0.clone().unwrap();
    let size = format!("{}x{}", s.width, s.height);
    let mut enc = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &size, "-i", "pipe:0"])
        .args(codec)
        .args(["-frames:v", "1", "-f", "image2", "-update", "1"])
        .arg(&tmp_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting ffmpeg")?;
    // At "-v error" ffmpeg writes far less than a pipe holds, so this can't block on stderr.
    let written = enc.stdin.take().unwrap().write_all(rgba);
    let res = enc.wait_with_output()?;
    if !res.status.success() {
        let err = String::from_utf8_lossy(&res.stderr);
        bail!("writing {}: {}", out.display(), err.trim().lines().last().unwrap_or("ffmpeg failed"));
    }
    written.context("sending the picture to ffmpeg")?;
    std::fs::rename(&tmp_path, out).with_context(|| format!("writing {}", out.display()))?;
    tmp.0 = None;
    Ok(())
}

/// Lossless stream-copy of the .insv into a standard MP4.
pub fn run_remux(info: &InsvInfo, out_path: &Path, progress: &mut dyn Progress) -> Result<()> {
    if info.photo {
        bail!("this is a photo; only videos can be remuxed");
    }
    let mut tmp = TempFile(Some(tmp_name(out_path, ".part.mp4")));
    let tmp_path = tmp.0.clone().unwrap();
    let mut cmd = media::remux_command(info, &tmp_path);
    let last = cmd.pop().unwrap();
    cmd.extend(["-progress".into(), "pipe:1".into(), "-nostats".into(), last]);
    let mut proc = media::command(&cmd).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("starting ffmpeg")?;
    let mut stderr = proc.stderr.take().unwrap();
    let err_thread = thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    let total_ms = (info.duration * 1000.0) as u64;
    let result = (|| -> Result<()> {
        for line in BufReader::new(proc.stdout.take().unwrap()).lines() {
            let line = line?;
            if let Some(us) = line.strip_prefix("out_time_us=").and_then(|v| v.trim().parse::<u64>().ok()) {
                if !progress((us / 1000).min(total_ms), total_ms, "Copying streams…") {
                    return Err(Cancelled.into());
                }
            }
        }
        let status = proc.wait()?;
        let err = err_thread.join().unwrap_or_default();
        if !status.success() {
            bail!("ffmpeg failed: {}", err.trim().lines().last().unwrap_or("unknown error"));
        }
        std::fs::rename(&tmp_path, out_path).with_context(|| format!("writing {}", out_path.display()))?;
        tmp.0 = None;
        Ok(())
    })();
    if result.is_err() {
        let _ = proc.kill();
        let _ = proc.wait();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_names() {
        assert_eq!(safe_name("Clip 1").as_deref(), Some("Clip 1"));
        assert_eq!(safe_name("a/b:c").as_deref(), Some("a_b_c"));
        assert_eq!(safe_name("a//b").as_deref(), Some("a_b"));
        assert_eq!(safe_name("  ").as_deref(), None);
        assert_eq!(safe_name("x__y").as_deref(), Some("x__y"));
    }

    #[test]
    fn sizes() {
        let c = Clip::new("a", 0.0, 1.0);
        assert_eq!(output_size(&c, 1922, 1081), (1920, 1080));
        let e = Clip::new("a", 0.0, 1.0).with_projection(Projection::Equirect);
        assert_eq!(output_size(&e, 5760, 0), (5760, 2880));
        assert_eq!(output_size(&e, 7682, 0), (7680, 3840));
    }

    #[test]
    fn tmp_names() {
        assert_eq!(tmp_name(Path::new("/a/b.mp4"), ".part.mp4"), PathBuf::from("/a/.b.mp4.part.mp4"));
    }
}
