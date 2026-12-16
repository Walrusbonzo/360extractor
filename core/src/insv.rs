//! Reading Insta360 .insv videos and .insp photos.
//!
//! An .insv file is an ordinary ISO-BMFF/MP4 container. Recent dual-lens cameras
//! (X4, X5) store each fisheye lens as its own HEVC video track; older ones store
//! both fisheyes side by side in a single track. After `moov` Insta360 appends a
//! proprietary trailer holding lens calibration and other metadata.
//!
//! An .insp photo is a JPEG of both fisheyes side by side, followed by the same
//! kind of trailer (without the index record that videos have).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

pub const TRAILER_MAGIC: &[u8; 32] = b"8db42d694ccc418790edff439fe026bf";
const TRAILER_TAIL: u64 = 32 + 4 + 4 + 32; // padding, trailer size, version, magic
const METADATA_RECORD: (u8, u8) = (0x01, 0x01);

pub const F_SERIAL: u32 = 1;
pub const F_CAMERA: u32 = 2;
pub const F_FIRMWARE: u32 = 3;
pub const CALIBRATION_FIELDS: [u32; 8] = [5, 17, 53, 54, 55, 56, 111, 112];

/// A rational frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

impl Rational {
    pub const ZERO: Rational = Rational { num: 0, den: 1 };

    pub fn new(num: i64, den: i64) -> Self {
        if den == 0 {
            return Self::ZERO;
        }
        let g = gcd(num.abs(), den.abs()).max(1);
        let s = if den < 0 { -1 } else { 1 };
        Rational { num: s * num / g, den: s * den / g }
    }

    pub fn parse(rate: &str) -> Self {
        let mut it = rate.split('/');
        match (it.next().and_then(|s| s.parse().ok()), it.next().and_then(|s| s.parse().ok())) {
            (Some(n), Some(d)) => Self::new(n, d),
            (Some(n), None) => Self::new(n, 1),
            _ => Self::ZERO,
        }
    }

    /// A frame rate from a decimal: 59.94, 29.97, 23.976 etc. become the exact NTSC rates.
    pub fn from_fps(fps: f64) -> Self {
        for base in [24, 30, 48, 60, 120, 240] {
            if (fps - base as f64 * 1000.0 / 1001.0).abs() < 0.005 {
                return Self::new(base * 1000, 1001);
            }
        }
        Self::new((fps * 1000.0).round() as i64, 1000)
    }

    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    pub fn as_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl std::fmt::Display for Rational {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// A decoded protobuf field value from the trailer metadata record.
#[derive(Debug, Clone, PartialEq)]
pub enum PbValue {
    Int(u64),
    F64(f64),
    F32(f32),
    Str(String),
    Bytes(Vec<u8>),
}

impl PbValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            PbValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Raw bytes of a length-delimited field (strings included).
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            PbValue::Str(s) => Some(s.as_bytes()),
            PbValue::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<u64> {
        match self {
            PbValue::Int(v) => Some(*v),
            _ => None,
        }
    }
}

/// The whole decoded metadata record: field number -> first value.
pub type Metadata = BTreeMap<u32, PbValue>;

#[derive(Debug, Clone, PartialEq, Eq, Copy)]
pub enum Layout {
    /// One HEVC track per lens (X4, X5).
    DualStream,
    /// Both lenses side by side in one 2:1 track.
    Sbs,
}

impl Layout {
    pub fn name(&self) -> &'static str {
        match self {
            Layout::DualStream => "dual_stream",
            Layout::Sbs => "sbs",
        }
    }
}

#[derive(Debug, Clone)]
pub struct StreamInfo {
    pub index: u32,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub fps: Rational,
    pub nb_frames: u64,
    pub duration: f64,
    pub color_range: String,
}

#[derive(Debug, Clone)]
pub struct InsvInfo {
    pub path: PathBuf,
    pub duration: f64,
    pub fps: Rational,
    pub nb_frames: u64,
    pub layout: Layout,
    /// Pixel size of one (square) lens image at full resolution.
    pub lens_size: u32,
    pub video_streams: Vec<StreamInfo>,
    pub has_audio: bool,
    pub full_range: bool,
    /// A still photo: every frame is the same picture, and `duration`, `fps` and
    /// `nb_frames` are nominal (see [`InsvInfo::set_photo_timing`]).
    pub photo: bool,
    pub camera: String,
    pub serial: String,
    pub firmware: String,
    pub calibration: BTreeMap<u32, String>,
    pub metadata: Metadata,
}

/// Nominal frame rate of a photo, for clips made from it.
pub const PHOTO_FPS: Rational = Rational { num: 30, den: 1 };
/// Nominal length of a photo in seconds (longer if a project's clips need it).
pub const PHOTO_DURATION: f64 = 30.0;

impl InsvInfo {
    /// Give a photo a frame rate and make it last at least `min_duration` seconds.
    pub fn set_photo_timing(&mut self, fps: Rational, min_duration: f64) {
        debug_assert!(self.photo);
        self.fps = fps;
        self.duration = min_duration.max(PHOTO_DURATION);
        self.nb_frames = (self.duration * fps.as_f64()).ceil() as u64;
    }

    pub fn frame_duration(&self) -> f64 {
        self.fps.den as f64 / self.fps.num as f64
    }

    pub fn frame_to_time(&self, index: u64) -> f64 {
        index as f64 * self.fps.den as f64 / self.fps.num as f64
    }

    pub fn time_to_frame(&self, t: f64) -> u64 {
        let f = (t * self.fps.as_f64()).round();
        (f.max(0.0) as u64).min(self.nb_frames.saturating_sub(1))
    }

    pub fn snap(&self, t: f64) -> f64 {
        self.frame_to_time(self.time_to_frame(t))
    }

    pub fn describe(&self) -> String {
        let mut parts = vec![if self.camera.is_empty() { "Unknown camera".to_string() } else { self.camera.clone() }];
        if !self.firmware.is_empty() {
            parts.push(format!("fw {}", self.firmware));
        }
        parts.push(format!("{}px/lens", self.lens_size));
        if self.photo {
            parts.push("photo".into());
            return parts.join(" · ");
        }
        parts.push(format!("{:.3} fps", self.fps.as_f64()));
        parts.push(fmt_duration(self.duration));
        parts.join(" · ")
    }
}

pub fn fmt_duration(sec: f64) -> String {
    let m = (sec / 60.0).floor();
    let s = sec - m * 60.0;
    let (h, m) = ((m as u64) / 60, (m as u64) % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:06.3}")
    } else {
        format!("{m}:{s:06.3}")
    }
}

/// Whether the file starts like a JPEG (an .insp photo).
fn is_jpeg(path: &Path) -> Result<bool> {
    let mut fh = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut magic = Vec::new();
    fh.by_ref().take(3).read_to_end(&mut magic)?;
    Ok(magic == [0xff, 0xd8, 0xff])
}

pub fn ffprobe(path: &Path) -> Result<Value> {
    ffprobe_as(path, &[])
}

fn ffprobe_as(path: &Path, input_args: &[&str]) -> Result<Value> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_format", "-show_streams", "-of", "json"])
        .args(input_args)
        .arg(path)
        .output()
        .context("running ffprobe (is ffmpeg installed?)")?;
    if !out.status.success() {
        bail!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn jstr<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn jf64(v: &Value, key: &str) -> Option<f64> {
    match v.get(key)? {
        Value::String(s) => s.parse().ok(),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Inspect a file: stream layout via ffprobe, camera metadata via the trailer.
pub fn probe(path: impl AsRef<Path>) -> Result<InsvInfo> {
    let path = path.as_ref();
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let photo = is_jpeg(path)?;
    // ffmpeg doesn't know the .insp extension, so name the format.
    let data = ffprobe_as(path, if photo { &["-f", "jpeg_pipe"] } else { &[] })?;
    let format = data.get("format").cloned().unwrap_or(Value::Null);
    let fmt_dur = jf64(&format, "duration").unwrap_or(0.0);
    let mut vstreams = Vec::new();
    let mut has_audio = false;
    for s in data.get("streams").and_then(Value::as_array).into_iter().flatten() {
        match jstr(s, "codec_type") {
            Some("video") => {
                let attached = s.pointer("/disposition/attached_pic").and_then(Value::as_i64).unwrap_or(0);
                if attached != 0 {
                    continue;
                }
                let mut fps = Rational::parse(jstr(s, "avg_frame_rate").unwrap_or("0/0"));
                if fps.is_zero() {
                    fps = Rational::parse(jstr(s, "r_frame_rate").unwrap_or("0/0"));
                }
                let dur = jf64(s, "duration").unwrap_or(fmt_dur);
                let mut nb = jf64(s, "nb_frames").unwrap_or(0.0) as u64;
                if nb == 0 {
                    nb = (dur * fps.as_f64()).round() as u64;
                }
                vstreams.push(StreamInfo {
                    index: s.get("index").and_then(Value::as_u64).unwrap_or(0) as u32,
                    codec: jstr(s, "codec_name").unwrap_or("").to_string(),
                    width: s.get("width").and_then(Value::as_u64).unwrap_or(0) as u32,
                    height: s.get("height").and_then(Value::as_u64).unwrap_or(0) as u32,
                    fps,
                    nb_frames: nb,
                    duration: dur,
                    color_range: jstr(s, "color_range").unwrap_or("tv").to_string(),
                });
            }
            Some("audio") => has_audio = true,
            _ => {}
        }
    }
    if vstreams.is_empty() {
        bail!("{name}: no video streams");
    }
    let v0 = vstreams[0].clone();
    let (layout, lens_size) = if vstreams.len() >= 2 && v0.width == v0.height && v0.width == vstreams[1].width {
        (Layout::DualStream, v0.width)
    } else if v0.width == 2 * v0.height {
        (Layout::Sbs, v0.height)
    } else {
        bail!(
            "{name}: unsupported layout ({} video streams, {}x{}); expected two square lens tracks or one 2:1 dual-fisheye track",
            vstreams.len(),
            v0.width,
            v0.height
        );
    };
    let full_range = matches!(v0.color_range.as_str(), "pc" | "jpeg");
    let (nb_frames, video_streams) = match layout {
        Layout::DualStream => (vstreams[0].nb_frames.min(vstreams[1].nb_frames), vstreams[..2].to_vec()),
        Layout::Sbs => (v0.nb_frames, vstreams[..1].to_vec()),
    };
    let meta = read_metadata(path).unwrap_or_default();
    let s = |f: u32| meta.get(&f).and_then(PbValue::as_str).unwrap_or("").to_string();
    let calibration = CALIBRATION_FIELDS
        .iter()
        .filter_map(|f| meta.get(f).and_then(PbValue::as_str).filter(|v| !v.is_empty()).map(|v| (*f, v.to_string())))
        .collect();
    let mut info = InsvInfo {
        path: path.to_path_buf(),
        duration: if v0.duration > 0.0 { v0.duration } else { fmt_dur },
        fps: v0.fps,
        nb_frames,
        layout,
        lens_size,
        video_streams,
        has_audio,
        full_range,
        photo,
        camera: s(F_CAMERA),
        serial: s(F_SERIAL),
        firmware: s(F_FIRMWARE),
        calibration,
        metadata: meta,
    };
    if photo {
        info.set_photo_timing(PHOTO_FPS, 0.0);
    }
    Ok(info)
}

const MAX_TRAILER_RECORDS: usize = 64;

/// (format, id, offset, size) of each record in the Insta360 trailer.
///
/// The trailer is read backwards from the end of the file: after the fixed
/// 72-byte tail, each record is followed (not preceded) by a 6-byte header
/// `format:u8 id:u8 size:u32le`.
pub fn read_trailer_records(path: &Path) -> Result<Vec<(u8, u8, u64, u64)>> {
    let mut fh = File::open(path)?;
    let size = fh.metadata()?.len();
    if size < TRAILER_TAIL {
        return Ok(vec![]);
    }
    let mut tail = [0u8; TRAILER_TAIL as usize];
    fh.seek(SeekFrom::Start(size - TRAILER_TAIL))?;
    fh.read_exact(&mut tail)?;
    if &tail[40..] != TRAILER_MAGIC {
        return Ok(vec![]);
    }
    let extra_size = u32::from_le_bytes(tail[32..36].try_into().unwrap()) as u64;
    let mut records = Vec::new();
    let mut off = TRAILER_TAIL;
    while off < extra_size && records.len() < MAX_TRAILER_RECORDS {
        if size < off + 6 {
            break;
        }
        let mut hdr = [0u8; 6];
        fh.seek(SeekFrom::Start(size - off - 6))?;
        fh.read_exact(&mut hdr)?;
        let rsize = u32::from_le_bytes(hdr[2..6].try_into().unwrap()) as u64;
        if rsize == 0 || size < off + 6 + rsize || size - off - 6 - rsize < size.saturating_sub(extra_size) {
            break;
        }
        records.push((hdr[0], hdr[1], size - off - 6 - rsize, rsize));
        off += rsize + 6;
    }
    Ok(records)
}

/// Decode the protobuf metadata record into {field_number: value}.
pub fn read_metadata(path: &Path) -> Result<Metadata> {
    for (fmt, rid, start, rsize) in read_trailer_records(path)? {
        if (fmt, rid) == METADATA_RECORD && rsize < 1 << 20 {
            let mut fh = File::open(path)?;
            fh.seek(SeekFrom::Start(start))?;
            let mut buf = vec![0u8; rsize as usize];
            fh.read_exact(&mut buf)?;
            return decode_protobuf(&buf);
        }
    }
    Ok(Metadata::new())
}

pub fn varint(buf: &[u8], mut i: usize) -> Result<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        let b = *buf.get(i).ok_or_else(|| anyhow!("truncated varint"))?;
        i += 1;
        if shift < 64 {
            result |= ((b & 0x7f) as u64) << shift;
        }
        shift += 7;
        if b & 0x80 == 0 {
            return Ok((result, i));
        }
    }
}

fn is_printable(s: &str) -> bool {
    s.chars().all(|c| !c.is_control())
}

/// Strings are decoded when they are valid printable UTF-8, varints become ints
/// and other length-delimited fields stay as bytes. Repeated fields keep the first value.
pub fn decode_protobuf(buf: &[u8]) -> Result<Metadata> {
    let mut out = Metadata::new();
    let mut i = 0;
    let take = |i: usize, n: usize| -> Result<&[u8]> { buf.get(i..i + n).ok_or_else(|| anyhow!("truncated field")) };
    while i < buf.len() {
        let (key, j) = varint(buf, i)?;
        i = j;
        let (fnum, wtype) = ((key >> 3) as u32, key & 7);
        let val = match wtype {
            0 => {
                let (v, j) = varint(buf, i)?;
                i = j;
                PbValue::Int(v)
            }
            1 => {
                let v = f64::from_le_bytes(take(i, 8)?.try_into().unwrap());
                i += 8;
                PbValue::F64(v)
            }
            5 => {
                let v = f32::from_le_bytes(take(i, 4)?.try_into().unwrap());
                i += 4;
                PbValue::F32(v)
            }
            2 => {
                let (n, j) = varint(buf, i)?;
                let raw = take(j, n as usize)?;
                i = j + n as usize;
                match std::str::from_utf8(raw) {
                    Ok(t) if is_printable(t) => PbValue::Str(t.to_string()),
                    _ => PbValue::Bytes(raw.to_vec()),
                }
            }
            w => bail!("unsupported protobuf wire type {w}"),
        };
        out.entry(fnum).or_insert(val);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational() {
        assert_eq!(Rational::parse("30000/1001"), Rational { num: 30000, den: 1001 });
        assert_eq!(Rational::parse("60/2"), Rational { num: 30, den: 1 });
        assert!(Rational::parse("0/0").is_zero());
        assert!(Rational::parse("junk").is_zero());
    }

    #[test]
    fn protobuf() {
        // field 1 varint 150, field 2 string "X5", field 3 bytes 0x00 0xff
        let buf = [0x08, 0x96, 0x01, 0x12, 0x02, b'X', b'5', 0x1a, 0x02, 0x00, 0xff];
        let m = decode_protobuf(&buf).unwrap();
        assert_eq!(m[&1], PbValue::Int(150));
        assert_eq!(m[&2], PbValue::Str("X5".into()));
        assert_eq!(m[&3], PbValue::Bytes(vec![0, 0xff]));
    }

    #[test]
    fn durations() {
        assert_eq!(fmt_duration(65.5), "1:05.500");
        assert_eq!(fmt_duration(3725.0), "1:02:05.000");
    }
}
