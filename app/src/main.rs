//! 360 Extractor: Insta360 .insv/.insp editor and command-line exporter.
//!
//!   ext360 [video.insv | photo.insp | project.e360]   open the editor
//!   ext360 info video.insv                       show camera/stream info
//!   ext360 remux video.insv out.mp4              lossless MP4 (stream copy)
//!   ext360 equirect video.insv out.mp4 [...]     360° equirectangular MP4 for VLC/YouTube
//!   ext360 still video.insv out.jpg [...]        one or more reframed still images
//!   ext360 export project.e360 [--out DIR]       render a project's clips

mod decode;
mod render;
mod settings;
mod ui;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use ext360_core::gyro::{MotionTrack, StabMode, StabSettings};
use ext360_core::insv::probe;
use ext360_core::project::{Project, View};
use ext360_core::{AudioCodec, Projection};
use ext360_media::{self as media, HwAccel};

#[derive(Parser)]
#[command(name = "ext360", about = "Insta360 .insv/.insp clip extractor / reframer")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show camera, stream and GPU acceleration information
    Info {
        video: PathBuf,
        #[arg(long, default_value = "auto", value_parser = hw_names())]
        hwaccel: String,
    },
    /// Lossless MP4: stream-copy both lens tracks and audio, no re-encode
    Remux { video: PathBuf, out: PathBuf },
    /// Stitched 360° MP4 with spherical metadata (video re-encoded)
    Equirect {
        video: PathBuf,
        out: PathBuf,
        /// Output width (height = width/2)
        #[arg(long, default_value_t = 5760)]
        width: u32,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        yaw: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        pitch: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        roll: f64,
        /// Gyro stabilisation: smooth follows the camera's turns, lock keeps one heading
        #[arg(long, default_value = "off", value_parser = stab_names())]
        stabilize: String,
        /// Smoothing time in seconds for --stabilize smooth (0.1 to 5)
        #[arg(long, default_value_t = 1.0)]
        smoothness: f64,
        /// Keep the horizon level using the camera's motion sensors
        #[arg(long)]
        horizon_lock: bool,
        /// Correct rolling-shutter skew and wobble using the camera's motion sensors
        #[arg(long)]
        rolling_shutter: bool,
        #[arg(long, default_value_t = 0.0)]
        start: f64,
        #[arg(long)]
        end: Option<f64>,
        /// Default: best GPU HEVC encoder matching --hwaccel
        #[arg(long, value_parser = encoder_names())]
        encoder: Option<String>,
        /// GPU decode backend
        #[arg(long, default_value = "auto", value_parser = hw_names())]
        hwaccel: String,
        /// QP/CRF, lower = better (not used by ProRes)
        #[arg(long, default_value_t = render::EQUIRECT_QUALITY)]
        quality: i32,
        /// ProRes flavour when --encoder is prores_ks or prores_ks_vulkan; output is .mov
        #[arg(long, default_value = "hq", value_parser = prores_names())]
        prores_profile: String,
        /// Audio: copy the camera's AAC, or 16/24-bit PCM (output is then .mov)
        #[arg(long, default_value = "copy", value_parser = audio_names())]
        audio: String,
    },
    /// Reframed still image(s) from a video or an .insp photo
    ///
    /// With several times (--time repeated, or --every) the time in seconds is added to each
    /// file name: out.jpg becomes out_00012.500.jpg. Every file written is printed.
    Still {
        /// .insv video or .insp photo
        input: PathBuf,
        /// Output file, .jpg or .png
        out: PathBuf,
        /// Time in the video in seconds; repeat for several images (default: 0)
        #[arg(long, conflicts_with = "every")]
        time: Vec<f64>,
        /// One image every this many seconds, from --start to --end
        #[arg(long)]
        every: Option<f64>,
        /// First time for --every
        #[arg(long, default_value_t = 0.0, requires = "every")]
        start: f64,
        /// Last time for --every (default: the end of the video)
        #[arg(long, requires = "every")]
        end: Option<f64>,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        yaw: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        pitch: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        roll: f64,
        /// Horizontal field of view in degrees: 10 to 160, or to 330 for stereographic (equirect is always 360)
        #[arg(long, default_value_t = 90.0)]
        fov: f64,
        #[arg(long, default_value = "rectilinear", value_parser = projection_names())]
        projection: String,
        /// Image size (default: 1920x1080, or 5760x2880 for equirect)
        #[arg(long, value_name = "WxH", value_parser = parse_size)]
        size: Option<(u32, u32)>,
        /// Gyro stabilisation, as in `equirect` (no effect on photos)
        #[arg(long, default_value = "off", value_parser = stab_names())]
        stabilize: String,
        /// Smoothing time in seconds for --stabilize smooth (0.1 to 5)
        #[arg(long, default_value_t = 1.0)]
        smoothness: f64,
        /// Keep the horizon level using the camera's motion sensors
        #[arg(long)]
        horizon_lock: bool,
        /// Correct rolling-shutter skew using the camera's motion sensors
        #[arg(long)]
        rolling_shutter: bool,
        /// GPU decode backend (videos)
        #[arg(long, default_value = "auto", value_parser = hw_names())]
        hwaccel: String,
    },
    /// Render the clips of a saved project
    Export {
        project: PathBuf,
        /// Output folder (default: the project's export folder)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Only export clips with this name (repeatable)
        #[arg(long)]
        clip: Vec<String>,
        #[arg(long, default_value_t = 5760)]
        equirect_width: u32,
        /// Override the project's encoder
        #[arg(long, value_parser = encoder_names())]
        encoder: Option<String>,
        #[arg(long, default_value = "auto", value_parser = hw_names())]
        hwaccel: String,
        /// Override the project's ProRes profile
        #[arg(long, value_parser = prores_names())]
        prores_profile: Option<String>,
        /// Override the project's audio: copy, pcm16 or pcm24
        #[arg(long, value_parser = audio_names())]
        audio: Option<String>,
        /// Frame rate when the project's source is a photo, e.g. 59.94 (default: the project's photo_fps, or 30)
        #[arg(long)]
        fps: Option<f64>,
    },
}

/// "1920x1080"
fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let parse = |v: &str| v.trim().parse::<u32>().ok().filter(|n| (16..=16384).contains(n));
    s.split_once(['x', 'X'])
        .and_then(|(w, h)| Some((parse(w)?, parse(h)?)))
        .ok_or_else(|| "expected WIDTHxHEIGHT, each 16 to 16384".into())
}

/// `out` with the time in it, zero-padded so that names sort by time.
fn timed_name(out: &Path, t: f64) -> PathBuf {
    let stem = out.file_stem().unwrap_or_default().to_string_lossy();
    let ext = out.extension().unwrap_or_default().to_string_lossy();
    out.with_file_name(format!("{stem}_{t:09.3}.{ext}"))
}

/// Times from `start` to `end` inclusive, `step` apart.
fn times_every(start: f64, end: f64, step: f64) -> Vec<f64> {
    let n = ((end - start) / step + 1e-6).floor().max(0.0) as u64;
    (0..=n).map(|i| start + i as f64 * step).collect()
}

fn projection_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(Projection::ALL.map(Projection::name))
}

fn hw_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(["auto", "cuda", "vaapi", "vulkan", "none"])
}

fn stab_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(StabMode::ALL.map(StabMode::name))
}

fn audio_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(AudioCodec::ALL.map(AudioCodec::name))
}

fn encoder_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(media::ENCODERS.iter().map(|e| e.0))
}

fn prores_names() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(media::PRORES_PROFILES.iter().map(|p| p.0))
}

fn console_progress(label: &str) -> impl FnMut(u64, u64, &str) -> bool + '_ {
    let t0 = Instant::now();
    move |done, total, msg| {
        let pct = 100.0 * done as f64 / total.max(1) as f64;
        let el = t0.elapsed().as_secs_f64();
        let eta = el / done.max(1) as f64 * total.saturating_sub(done) as f64;
        let mut e = std::io::stderr();
        let _ = write!(e, "\r{label}: {pct:5.1}%  {msg}  ETA {}:{:02}   ", (eta / 60.0) as u64, (eta % 60.0) as u64);
        if done >= total {
            let _ = writeln!(e);
        }
        true
    }
}

fn run(cmd: Cmd) -> Result<()> {
    match cmd {
        Cmd::Info { video, hwaccel } => {
            let i = probe(&video)?;
            println!("{}", i.describe());
            let serial = if i.serial.is_empty() { "?" } else { &i.serial };
            if i.photo {
                println!("layout: {}, serial: {serial}", i.layout.name());
            } else {
                println!("layout: {}, frames: {}, audio: {}, serial: {serial}", i.layout.name(), i.nb_frames, i.has_audio);
            }
            let works: Vec<_> = media::AUTO_ORDER.iter().filter(|h| !i.photo && media::hwaccel_works(&i, **h)).map(|h| h.name()).collect();
            let (dec, note) = decode::Decode::choose(&i, HwAccel::from_name(&hwaccel));
            match MotionTrack::load(&i) {
                Ok(_) if i.photo => println!("horizon lock: available"),
                Ok(_) => println!("stabilisation: available"),
                Err(e) => println!("stabilisation: unavailable ({e:#})"),
            }
            if !i.photo {
                println!("GPU decoding (ffmpeg): {}", if works.is_empty() { "none".into() } else { works.join(", ") });
            }
            println!("decoding with: {}{}", dec.label(), note.map(|n| format!(" ({n})")).unwrap_or_default());
            println!("encoders: {}", media::available_encoders().join(", "));
            for (f, s) in &i.calibration {
                let short: String = s.chars().take(100).collect();
                println!("calibration[{f}]: {short}{}", if s.chars().count() > 100 { "…" } else { "" });
            }
        }
        Cmd::Remux { video, out } => {
            render::run_remux(&probe(&video)?, &out, &mut console_progress("remux"))?;
            println!("{}", out.display());
        }
        Cmd::Equirect { video, out, width, yaw, pitch, roll, stabilize, smoothness, horizon_lock, rolling_shutter, start, end, encoder, hwaccel, quality, prores_profile, audio } => {
            let info = probe(&video)?;
            if info.photo && end.is_none() {
                bail!("this is a photo: use `ext360 still --projection equirect`, or give --end for a video of it");
            }
            let clip = render::full_equirect_clip(&info, View::new(yaw, pitch, roll, 360.0), start, end);
            let stab = StabSettings { mode: StabMode::from_name(&stabilize).unwrap_or_default(), horizon: horizon_lock, smoothness, rolling_shutter };
            let stab = render::stabilizer(&info, &stab, &ext360_core::mat::IDENTITY)?;
            let (dec, note) = decode::Decode::choose(&info, HwAccel::from_name(&hwaccel));
            if let Some(n) = note {
                eprintln!("note: {n}");
            }
            let hw = dec.pipe_hw();
            let enc = encoder.unwrap_or_else(|| media::default_encoder(Some(hw)).to_string());
            let audio = AudioCodec::from_name(&audio).unwrap_or_default();
            let out2 = media::with_container_ext(&out, &enc, audio);
            if out2 != out {
                eprintln!("note: this output goes in a {} file; saving as {}", media::container_ext(&enc, audio), out2.display());
            }
            eprintln!("decode: {}, encode: {}", dec.label(), media::encoder_label(&enc).unwrap_or(&enc));
            let job = render::ClipJob {
                clip,
                out_path: out2.clone(),
                width,
                height: width / 2,
                encoder: enc,
                quality,
                full_res: true,
                level: None,
                stab,
                decode: dec,
                prores_profile,
                audio,
            };
            render::render_clip(&info, &job, &mut console_progress("360°"), None)?;
            println!("{}", out2.display());
        }
        Cmd::Still {
            input, out, time, every, start, end, yaw, pitch, roll, fov, projection, size, stabilize, smoothness, horizon_lock, rolling_shutter, hwaccel,
        } => {
            if !render::is_still_path(&out) {
                bail!("{}: the output must be a .jpg or .png file", out.display());
            }
            let projection = Projection::from_name(&projection).unwrap_or_default();
            let (lo, hi) = projection.fov_limits();
            let fov = if projection == Projection::Equirect { 360.0 } else { fov };
            if !(lo..=hi).contains(&fov) {
                bail!("--fov must be {lo} to {hi} for {}", projection.name());
            }
            let equirect = projection == Projection::Equirect;
            let (width, height) = size.unwrap_or(if equirect { (5760, 2880) } else { (1920, 1080) });
            if equirect && width != 2 * height {
                bail!("an equirect image must be twice as wide as it is high, e.g. --size 5760x2880");
            }
            let info = probe(&input)?;
            if info.photo && (!time.is_empty() || every.is_some()) {
                bail!("--time and --every are for videos; this is a photo");
            }
            let times = match every {
                Some(step) => {
                    if !(step.is_finite() && step > 0.0) {
                        bail!("--every must be more than 0");
                    }
                    // The last frame starts one frame before the end.
                    let last = info.frame_to_time(info.nb_frames.saturating_sub(1));
                    if !(0.0..=last).contains(&start) || end.is_some_and(|e| !(start..).contains(&e)) {
                        bail!("--start and --end must be inside the video (0 to {:.3} s)", info.duration);
                    }
                    times_every(start, end.unwrap_or(last).min(last), step)
                }
                None if time.is_empty() => vec![0.0],
                None => time,
            };
            if let Some(t) = times.iter().find(|t| !(0.0..=info.duration).contains(*t)) {
                bail!("time {t} is outside the video (0 to {:.3} s)", info.duration);
            }
            let stab = StabSettings { mode: StabMode::from_name(&stabilize).unwrap_or_default(), horizon: horizon_lock, smoothness, rolling_shutter };
            let stab = render::stabilizer(&info, &stab, &ext360_core::mat::IDENTITY)?;
            let (decode, note) = decode::Decode::choose(&info, HwAccel::from_name(&hwaccel));
            if let Some(n) = note {
                eprintln!("note: {n}");
            }
            let mut renderer = render::new_renderer()?;
            renderer.configure(info.full_range, render::lens_setup(&info));
            let still = render::StillView { view: View::new(yaw, pitch, roll, fov), projection, width, height, stab, decode };
            let many = times.len() > 1 || every.is_some();
            for t in times {
                let path = if many { timed_name(&out, t) } else { out.clone() };
                render::render_still(&info, &still, info.time_to_frame(t), &path, &mut renderer)?;
                println!("{}", path.display());
            }
        }
        Cmd::Export { project, out, clip, equirect_width, encoder, hwaccel, prores_profile, audio, fps } => {
            let mut proj = Project::load(&project)?;
            let mut info = probe(&proj.source)?;
            if fps.is_some() {
                if !info.photo {
                    bail!("--fps is only for photos; a video keeps its own frame rate");
                }
                proj.photo_fps = fps;
            }
            proj.apply_photo_timing(&mut info)?;
            let s = &proj.export;
            let stab = render::stabilizer(&info, &proj.stab, &proj.level)?;
            let out_dir = out
                .or_else(|| (!s.out_dir.is_empty()).then(|| PathBuf::from(&s.out_dir)))
                .unwrap_or_else(|| Path::new(&proj.source).parent().unwrap_or(Path::new(".")).to_path_buf());
            std::fs::create_dir_all(&out_dir)?;
            let (dec, note) = decode::Decode::choose(&info, HwAccel::from_name(&hwaccel));
            if let Some(n) = note {
                eprintln!("note: {n}");
            }
            let hw = dec.pipe_hw();
            let mut enc = encoder.unwrap_or_else(|| s.encoder.clone());
            if !media::ENCODERS.iter().any(|e| e.0 == enc) || !media::encoder_works(&enc) {
                enc = media::default_encoder(Some(hw)).to_string();
            }
            eprintln!("decode: {}, encode: {}", dec.label(), media::encoder_label(&enc).unwrap_or(&enc));
            let audio = audio.as_deref().and_then(AudioCodec::from_name).unwrap_or(s.audio);
            let stem = Path::new(&proj.source).file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let mut renderer = render::new_renderer()?;
            let mut any = false;
            for c in &proj.clips {
                if !clip.is_empty() && !clip.contains(&c.name) {
                    continue;
                }
                any = true;
                let safe = render::safe_name(&c.name).unwrap_or_else(|| c.id.clone());
                let out = out_dir.join(format!("{stem}_{safe}{}", media::container_ext(&enc, audio)));
                let (w, h) = if c.projection == Projection::Equirect { (equirect_width, equirect_width / 2) } else { (s.width, s.height) };
                let job = render::ClipJob {
                    clip: c.clone(),
                    out_path: out.clone(),
                    width: w,
                    height: h,
                    encoder: enc.clone(),
                    quality: s.quality,
                    full_res: s.full_res_decode,
                    level: Some(proj.level),
                    stab: stab.clone(),
                    decode: dec,
                    prores_profile: prores_profile.clone().unwrap_or_else(|| s.prores_profile.clone()),
                    audio,
                };
                render::render_clip(&info, &job, &mut console_progress(&c.name), Some(&mut renderer))?;
                println!("{}", out.display());
            }
            if !any {
                bail!("no clips to export");
            }
        }
    }
    Ok(())
}

/// Set up in-process decoding before any renderer exists: the renderer must run
/// on FFmpeg's Vulkan device to read decoded frames without copies. Without it,
/// decoding falls back to ffmpeg subprocesses.
fn init_native_decode() {
    if let Err(e) = ext360_av::init() {
        if std::env::var_os("EXT360_NATIVE_DECODE").is_none() {
            eprintln!("ext360: in-process decoding unavailable ({e:#}); using ffmpeg subprocesses");
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(String::as_str);
    if !matches!(sub, Some("info" | "remux" | "equirect" | "still" | "export" | "-h" | "--help" | "help")) {
        init_native_decode();
        return match ui::run(args.get(1).map(PathBuf::from)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ext360: error: {e:#}");
                ExitCode::FAILURE
            }
        };
    }
    let cli = Cli::parse();
    init_native_decode();
    match run(cli.cmd) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if e.is::<render::Cancelled>() {
                eprintln!("\next360: cancelled");
            } else {
                eprintln!("\next360: error: {e:#}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_names_and_times() {
        assert_eq!(timed_name(Path::new("/a/b.c.jpg"), 12.5), PathBuf::from("/a/b.c_00012.500.jpg"));
        assert_eq!(times_every(1.0, 2.0, 0.5), [1.0, 1.5, 2.0]);
        assert_eq!(times_every(0.0, 0.3, 0.1).len(), 4); // despite rounding
        assert_eq!(times_every(0.0, 1.0, 5.0), [0.0]);
        assert_eq!(parse_size("1920x1080"), Ok((1920, 1080)));
        assert!(parse_size("1920").is_err() && parse_size("0x100").is_err() && parse_size("99999x100").is_err());
    }
}
