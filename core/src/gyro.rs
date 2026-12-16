//! Gyro stabilisation and horizon lock from the motion data in the .insv/.insp trailer.
//!
//! The camera stores accelerometer and gyro samples at 1 kHz. Integrating the gyro
//! gives the camera's orientation for every frame; the accelerometer, averaged over
//! several seconds, says which way is up. Because the picture covers the whole
//! sphere, stabilising only means rotating it: nothing is cropped.
//!
//! Orientations are body -> world rotations, with +y up in both frames.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Result};
use serde::{Deserialize, Serialize};

use crate::insv::{read_trailer_records, varint, InsvInfo, PbValue, TRAILER_MAGIC};
use crate::lens::track_reversed;
use crate::mat::{self, Vec3};
use crate::project::view_matrix;
use crate::Mat3;

const F_FIRST_FRAME_US: u32 = 24;
const F_IMU_RANGES: u32 = 65;
/// Sensor readout time in ms (rolling shutter).
const F_READOUT_MS: u32 = 25;
const R_IMU: u8 = 3;
const R_EXPOSURE: u8 = 4;
/// Averaging time (Gaussian sigma) for "up": long enough to ignore steps and bumps.
const GRAVITY_SIGMA: f64 = 4.0;
/// Rate at which the gravity direction is tracked.
const GRAVITY_HZ: f64 = 20.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StabMode {
    #[default]
    Off,
    /// Remove shake, follow the camera's slower turns.
    Smooth,
    /// Keep facing the same way however the camera turns.
    Lock,
}

impl StabMode {
    pub const ALL: [StabMode; 3] = [StabMode::Off, StabMode::Smooth, StabMode::Lock];

    pub fn name(self) -> &'static str {
        match self {
            StabMode::Off => "off",
            StabMode::Smooth => "smooth",
            StabMode::Lock => "lock",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == s)
    }
}

/// Stabilisation options; the project's `"stabilization"` object.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StabSettings {
    pub mode: StabMode,
    /// Keep the horizon level; yaw then always pans around true vertical.
    pub horizon: bool,
    /// Smoothing time in seconds for [`StabMode::Smooth`].
    pub smoothness: f64,
    /// Correct the wobble and skew of fast turns caused by the sensors reading
    /// their rows one after another.
    pub rolling_shutter: bool,
}

impl Default for StabSettings {
    fn default() -> Self {
        StabSettings { mode: StabMode::Off, horizon: false, smoothness: 1.0, rolling_shutter: false }
    }
}

impl StabSettings {
    pub const SMOOTHNESS: std::ops::RangeInclusive<f64> = 0.1..=5.0;

    pub fn is_off(&self) -> bool {
        self.mode == StabMode::Off && !self.horizon && !self.rolling_shutter
    }
}

// ---- quaternions (w, x, y, z) -------------------------------------------------------

type Quat = [f64; 4];

fn qmul(a: &Quat, b: &Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn qnorm(q: Quat) -> Quat {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n > 1e-12 {
        q.map(|v| v / n)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn qexp(r: Vec3) -> Quat {
    let a = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let s = if a > 1e-9 { (a / 2.0).sin() / a } else { 0.5 };
    [(a / 2.0).cos(), r[0] * s, r[1] * s, r[2] * s]
}

fn qmat(q: &Quat) -> Mat3 {
    let [w, x, y, z] = *q;
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn dot4(a: &Quat, b: &Quat) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Normalised blend of two nearby rotations.
fn nlerp(a: &Quat, b: &Quat, f: f64) -> Quat {
    let s = if dot4(a, b) < 0.0 { -f } else { f };
    qnorm([0, 1, 2, 3].map(|i| a[i] * (1.0 - f) + b[i] * s))
}

/// Smallest rotation taking direction `a` to direction `b`.
fn between(a: Vec3, b: Vec3) -> Quat {
    let (a, b) = (unit(a), unit(b));
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if d < -0.999999 {
        // Opposite: any half turn about a perpendicular axis (z, for upside-down cameras).
        let axis = if a[2].abs() < 0.9 { [-a[0] * a[2], -a[1] * a[2], 1.0 - a[2] * a[2]] } else { [1.0 - a[0] * a[0], -a[0] * a[1], -a[0] * a[2]] };
        let u = unit(axis);
        return [0.0, u[0], u[1], u[2]];
    }
    qnorm([1.0 + d, a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
}

fn unit(v: Vec3) -> Vec3 {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 {
        v.map(|x| x / n)
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Zero-phase Gaussian smoothing (`sigma` in samples). Past the ends the signal is
/// continued by point reflection, so shake is removed there too and steady turns
/// keep their speed.
fn gaussian<const N: usize>(v: &[[f64; N]], sigma: f64) -> Vec<[f64; N]> {
    if sigma < 1e-3 {
        return v.to_vec();
    }
    let r = (3.0 * sigma).ceil() as usize;
    let k: Vec<f64> = (0..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    (0..v.len())
        .map(|i| {
            let (mut sum, mut tot) = ([0.0; N], 0.0);
            let last = v.len() as isize - 1;
            for d in -(r as isize)..=r as isize {
                let w = k[d.unsigned_abs()];
                tot += w;
                let j = i as isize + d;
                let end = j.clamp(0, last);
                if end == j {
                    for (s, x) in sum.iter_mut().zip(&v[j as usize]) {
                        *s += w * x;
                    }
                } else {
                    let (e, m) = (&v[end as usize], &v[(2 * end - j).clamp(0, last) as usize]);
                    for n in 0..N {
                        sum[n] += w * (2.0 * e[n] - m[n]);
                    }
                }
            }
            sum.map(|s| s / tot)
        })
        .collect()
}

// ---- reading ------------------------------------------------------------------------

/// Records of the trailer's index: (id, bytes) for the wanted ids.
fn read_indexed(path: &Path, want: &[u8]) -> Result<Vec<(u8, Vec<u8>)>> {
    const TAIL: u64 = 72;
    let mut fh = File::open(path)?;
    let len = fh.metadata()?.len();
    let mut read = |off: u64, n: u64| -> Result<Vec<u8>> {
        ensure!(off.checked_add(n).is_some_and(|e| e <= len), "damaged trailer");
        fh.seek(SeekFrom::Start(off))?;
        let mut b = vec![0u8; n as usize];
        fh.read_exact(&mut b)?;
        Ok(b)
    };
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64;
    ensure!(len > TAIL + 6, "no Insta360 trailer");
    let tail = read(len - TAIL, TAIL)?;
    ensure!(&tail[40..] == TRAILER_MAGIC, "no Insta360 trailer");
    let start = len.checked_sub(u32_at(&tail, 32)).ok_or_else(|| anyhow!("damaged trailer"))?;
    // The last record (id 0) lists the others: id u8, format u8, size u32, offset u32.
    let hdr = read(len - TAIL - 6, 6)?;
    let size = u32_at(&hdr, 2);
    if hdr[..2] != [0, 0] {
        // Photos have no index: walk the records instead.
        let recs = read_trailer_records(path)?;
        return recs.into_iter().filter(|r| want.contains(&r.1)).map(|(_, id, off, n)| Ok((id, read(off, n)?))).collect();
    }
    ensure!(hdr[..2] == [0, 0] && size + TAIL + 6 <= len - start, "the trailer has no index");
    let index = read(len - TAIL - 6 - size, size)?;
    let mut out = Vec::new();
    for e in index.as_chunks::<10>().0 {
        let (n, off) = (u32_at(e, 2), u32_at(e, 6));
        if n > 0 && want.contains(&e[0]) {
            ensure!(off + n <= len - start, "damaged trailer");
            out.push((e[0], read(start + off, n)?));
        }
    }
    Ok(out)
}

/// One IMU sample in the lens ("body") frame.
#[derive(Debug, Clone, Copy)]
struct Sample {
    /// Seconds on the camera's clock.
    t: f64,
    /// Points up when the camera is still, in g.
    acc: Vec3,
    /// rad/s
    gyro: Vec3,
}

/// (accelerometer range in g, gyro range in °/s)
fn imu_ranges(info: &InsvInfo) -> (f64, f64) {
    let (mut acc, mut gyro) = (32.0, 2000.0);
    if let Some(b) = info.metadata.get(&F_IMU_RANGES).and_then(PbValue::as_bytes) {
        let mut i = 0;
        while let Ok((key, j)) = varint(b, i) {
            let Ok((v, j)) = varint(b, j) else { break };
            match (key, v) {
                (0x08, 1..) => acc = v as f64,
                (0x10, 1..) => gyro = v as f64,
                _ => {}
            }
            i = j;
        }
    }
    (acc, gyro)
}

/// 20-byte samples: time (µs, u64), then accelerometer and gyro xyz as u16 around 32768.
///
/// The axes were measured on X5 footage by matching the gyro to the rotation seen
/// in the picture (both lens resolutions, 30-60 fps). The body frame is left-handed
/// (x right, y up, z forward), hence the opposite signs for the two sensors.
///
/// "Forward" is the lens in the left half of the frame. In those videos that is
/// calibration lens 1; `lens0_left` says it is the other one (photos), which turns
/// the body frame half way round its y axis.
fn parse_imu(b: &[u8], (acc_g, gyro_dps): (f64, f64), lens0_left: bool) -> Vec<Sample> {
    let (ka, kg) = (acc_g / 32768.0, (gyro_dps / 32768.0).to_radians());
    let f = if lens0_left { -1.0 } else { 1.0 };
    b.as_chunks::<20>().0.iter()
        .map(|c| {
            let v = |i: usize| u16::from_le_bytes([c[8 + 2 * i], c[9 + 2 * i]]) as f64 - 32768.0;
            Sample {
                t: u64::from_le_bytes(c[..8].try_into().unwrap()) as f64 * 1e-6,
                acc: [f * v(2) * ka, -v(0) * ka, f * v(1) * ka],
                gyro: [-f * v(5) * kg, v(3) * kg, -f * v(4) * kg],
            }
        })
        .collect()
}

/// Camera orientation for every video frame.
#[derive(Debug, Clone)]
pub struct MotionTrack {
    fps: f64,
    /// Body -> world, sign-continuous.
    q: Vec<Quat>,
    /// Unwrapped heading of each frame (radians).
    heading: Vec<f64>,
    /// Body rotation while the sensors read out each frame (radians).
    readout: Vec<Vec3>,
}

impl MotionTrack {
    pub fn load(info: &InsvInfo) -> Result<Self> {
        if info.camera != "Insta360 X5" {
            bail!("gyro data is only supported for the Insta360 X5 so far");
        }
        let first = info.metadata.get(&F_FIRST_FRAME_US).and_then(PbValue::as_int).ok_or_else(|| anyhow!("no frame timing in this file"))?;
        let recs = read_indexed(&info.path, &[R_IMU, R_EXPOSURE])?;
        let rec = |id: u8| recs.iter().find(|r| r.0 == id).map(|r| r.1.as_slice());
        let samples = parse_imu(rec(R_IMU).ok_or_else(|| anyhow!("no gyro data in this file"))?, imu_ranges(info), !track_reversed(&info.metadata));
        // Per-frame (time, exposure time), used to find the middle of each exposure.
        let exposure: Vec<(f64, f64)> = rec(R_EXPOSURE)
            .unwrap_or_default()
            .as_chunks::<16>().0.iter()
            .map(|c| {
                let t = u64::from_le_bytes(c[..8].try_into().unwrap()) as f64 * 1e-6;
                (t, f64::from_le_bytes(c[8..].try_into().unwrap()))
            })
            .filter(|e| (0.0..0.2).contains(&e.1))
            .collect();
        // A photo is one moment, however many frames are made from it.
        let times: Vec<f64> = (0..if info.photo { 1 } else { info.nb_frames })
            .map(|i| {
                let t = first as f64 * 1e-6 + info.frame_to_time(i);
                let j = exposure.partition_point(|e| e.0 < t - 0.5 * info.frame_duration()).min(exposure.len().saturating_sub(1));
                t - exposure.get(j).map_or(0.0, |e| e.1 / 2.0)
            })
            .collect();
        let readout = info.metadata.get(&F_READOUT_MS).and_then(|v| match v {
            PbValue::F32(f) => Some(*f as f64),
            PbValue::F64(f) => Some(*f),
            _ => None,
        });
        let readout = readout.filter(|r| (0.0..100.0).contains(r)).unwrap_or(0.0) * 1e-3;
        Self::from_samples(&samples, &times, info.fps.as_f64(), readout)
    }

    /// `readout`: seconds the sensors take to read one frame (0 = global shutter).
    fn from_samples(s: &[Sample], times: &[f64], fps: f64, readout: f64) -> Result<Self> {
        ensure!(s.len() >= 2 && !times.is_empty(), "no gyro data in this file");
        ensure!(s.windows(2).all(|w| w[1].t > w[0].t && w[1].t - w[0].t < 0.1), "the gyro data has gaps");
        ensure!(
            s[0].t <= times[0] + 0.1 && s[s.len() - 1].t >= times[times.len() - 1] - 0.5,
            "the gyro data doesn't cover the video"
        );
        // Integrate the gyro from an arbitrary start orientation.
        let mut raw = Vec::with_capacity(s.len());
        let mut q: Quat = [1.0, 0.0, 0.0, 0.0];
        raw.push(q);
        for w in s.windows(2) {
            let dt = w[1].t - w[0].t;
            q = qnorm(qmul(&q, &qexp([0, 1, 2].map(|i| (w[0].gyro[i] + w[1].gyro[i]) * 0.5 * dt))));
            raw.push(q);
        }
        // "Up" in that frame: the averaged accelerometer. It wanders slowly with gyro drift.
        let t0 = s[0].t;
        let bins = ((s[s.len() - 1].t - t0) * GRAVITY_HZ) as usize + 1;
        let mut up = vec![[0.0; 3]; bins];
        for (x, q) in s.iter().zip(&raw) {
            let a = mat::mul_vec(&qmat(q), &x.acc);
            let b = &mut up[(((x.t - t0) * GRAVITY_HZ) as usize).min(bins - 1)];
            for i in 0..3 {
                b[i] += a[i];
            }
        }
        let up = smooth_up(&up);
        // Tilt each orientation so that "up" is +y. A fixed first alignment keeps the
        // remaining, drifting correction small (and so free of spurious yaw).
        let base = between(up[0], [0.0, 1.0, 0.0]);
        let base_m = qmat(&base);
        let mut out: Vec<Quat> = Vec::with_capacity(times.len());
        for &t in times {
            let i = s.partition_point(|x| x.t <= t).clamp(1, s.len() - 1);
            let f = ((t - s[i - 1].t) / (s[i].t - s[i - 1].t)).clamp(0.0, 1.0);
            let q = nlerp(&raw[i - 1], &raw[i], f);
            let x = ((t - t0) * GRAVITY_HZ - 0.5).clamp(0.0, (bins - 1) as f64);
            let (a, b) = (up[x as usize], up[(x as usize + 1).min(bins - 1)]);
            let u = [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * x.fract());
            let fix = between(mat::mul_vec(&base_m, &u), [0.0, 1.0, 0.0]);
            let mut q = qnorm(qmul(&fix, &qmul(&base, &q)));
            if out.last().is_some_and(|p| dot4(p, &q) < 0.0) {
                q = q.map(|v| -v);
            }
            out.push(q);
        }
        let heading = headings(&out);
        // Mean angular velocity over each frame's readout, times the readout time.
        let readout = times
            .iter()
            .map(|&t| {
                let (a, b) = (s.partition_point(|x| x.t < t - readout / 2.0), s.partition_point(|x| x.t <= t + readout / 2.0));
                let (a, b) = if b > a { (a, b) } else { (a.min(s.len() - 1), (a + 1).min(s.len())) };
                let n = (b - a).max(1) as f64;
                [0, 1, 2].map(|i| s[a..b].iter().map(|x| x.gyro[i]).sum::<f64>() / n * readout)
            })
            .collect();
        Ok(MotionTrack { fps, q: out, heading, readout })
    }
}

/// Gaussian average whose window keeps its length at the ends: gravity must never
/// come from just a few samples.
fn smooth_up(v: &[Vec3]) -> Vec<Vec3> {
    let sigma = GRAVITY_SIGMA * GRAVITY_HZ;
    let r = (3.0 * sigma) as usize;
    (0..v.len())
        .map(|i| {
            let mut sum = [0.0; 3];
            for (j, x) in v.iter().enumerate().take(i + r + 1).skip(i.saturating_sub(r)) {
                let w = (-0.5 * (i.abs_diff(j) as f64 / sigma).powi(2)).exp();
                for k in 0..3 {
                    sum[k] += w * x[k];
                }
            }
            unit(sum)
        })
        .collect()
}

/// Rotation about the vertical of each orientation, measured from the way the camera
/// was held on average, so that tilted and upside-down mounts work too.
fn headings(q: &[Quat]) -> Vec<f64> {
    let mut mean = [0.0; 3];
    for q in q {
        let up = qmat(q)[1]; // world +y in the body frame
        for i in 0..3 {
            mean[i] += up[i];
        }
    }
    let mount = between([0.0, 1.0, 0.0], mean);
    let mut out: Vec<f64> = Vec::with_capacity(q.len());
    for q in q {
        let l = qmul(q, &mount);
        let mut h = 2.0 * l[2].atan2(l[0]);
        if let Some(p) = out.last() {
            h = p + (h - p + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        }
        out.push(h);
    }
    out
}

/// What views are relative to, for every frame: the rotation from the frame that
/// yaw/pitch/roll are expressed in to the camera body (like `Project::level`).
#[derive(Debug, Clone)]
pub struct Stabilizer {
    base: Vec<Mat3>,
    /// Per-frame rolling shutter rotation (empty when that correction is off).
    readout: Vec<Vec3>,
}

impl Stabilizer {
    /// `level` only applies without horizon lock, which finds the horizon itself.
    pub fn new(track: &MotionTrack, s: &StabSettings, level: &Mat3) -> Self {
        let readout = if s.rolling_shutter { track.readout.clone() } else { Vec::new() };
        Stabilizer { base: Self::bases(track, s, level), readout }
    }

    fn bases(track: &MotionTrack, s: &StabSettings, level: &Mat3) -> Vec<Mat3> {
        let sigma = s.smoothness.clamp(*StabSettings::SMOOTHNESS.start(), *StabSettings::SMOOTHNESS.end()) * track.fps;
        let target: Vec<Mat3> = if s.horizon {
            let h: Vec<f64> = match s.mode {
                StabMode::Off => track.heading.clone(),
                StabMode::Smooth => {
                    let v: Vec<[f64; 1]> = track.heading.iter().map(|h| [*h]).collect();
                    gaussian(&v, sigma).into_iter().map(|v| v[0]).collect()
                }
                StabMode::Lock => vec![track.heading[0]; track.heading.len()],
            };
            h.into_iter().map(|h| view_matrix(h.to_degrees(), 0.0, 0.0)).collect()
        } else {
            match s.mode {
                StabMode::Off => return vec![*level; track.q.len()],
                StabMode::Smooth => gaussian(&track.q, sigma).into_iter().map(|q| mat::mul(&qmat(&qnorm(q)), level)).collect(),
                StabMode::Lock => vec![mat::mul(&qmat(&track.q[0]), level); track.q.len()],
            }
        };
        track.q.iter().zip(&target).map(|(q, t)| mat::mul(&mat::transpose(&qmat(q)), t)).collect()
    }

    /// Body rotation during the sensor readout of `frame`, for
    /// `Renderer::set_rolling_shutter` (zero when the correction is off).
    pub fn rolling(&self, frame: u64) -> Vec3 {
        if self.readout.is_empty() {
            return [0.0; 3];
        }
        self.readout[(frame as usize).min(self.readout.len() - 1)]
    }

    pub fn base(&self, frame: u64) -> Mat3 {
        self.base[(frame as usize).min(self.base.len() - 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{view_from_matrix, View};

    const FPS: f64 = 30.0;

    /// Samples and true body -> world orientations for a camera following `pose(t)`.
    fn simulate(secs: f64, pose: impl Fn(f64) -> Mat3) -> (Vec<Sample>, Vec<f64>) {
        let n = (secs * 1000.0) as usize;
        let h = 5e-4;
        let s = (0..=n)
            .map(|i| {
                let t = i as f64 / 1000.0;
                let d = mat::mul(&mat::transpose(&pose(t - h)), &pose(t + h));
                let gyro = [d[2][1] - d[1][2], d[0][2] - d[2][0], d[1][0] - d[0][1]].map(|v| v / 2.0 / (2.0 * h));
                Sample { t, acc: pose(t)[1], gyro }
            })
            .collect();
        (s, (0..(secs * FPS) as usize).map(|i| i as f64 / FPS).collect())
    }

    fn views(pose: impl Fn(f64) -> Mat3, s: StabSettings) -> Vec<View> {
        let (samples, times) = simulate(20.0, &pose);
        let track = MotionTrack::from_samples(&samples, &times, FPS, 0.01).unwrap();
        let st = Stabilizer::new(&track, &s, &mat::IDENTITY);
        // The world-frame view you get with yaw = pitch = roll = 0.
        times.iter().enumerate().map(|(i, t)| view_from_matrix(&mat::mul(&pose(*t), &st.base(i as u64)), 90.0)).collect()
    }

    fn shaky(t: f64) -> Mat3 {
        view_matrix(3.0 * t + 4.0 * (9.0 * t).sin(), -25.0 + 5.0 * (7.0 * t).sin(), 15.0 + 6.0 * (11.0 * t).cos())
    }

    fn settings(mode: StabMode, horizon: bool) -> StabSettings {
        StabSettings { mode, horizon, smoothness: 1.0, rolling_shutter: false }
    }

    #[test]
    fn horizon_lock_levels_every_mode() {
        for mode in StabMode::ALL {
            for v in views(shaky, settings(mode, true)) {
                assert!(v.pitch.abs() < 1.0 && v.roll.abs() < 1.0, "{mode:?}: {v:?}");
            }
        }
    }

    #[test]
    fn smooth_removes_shake_and_follows_turns() {
        let v = views(shaky, settings(StabMode::Smooth, true));
        for w in v[60..540].windows(2) {
            let step = w[1].yaw - w[0].yaw;
            assert!((step - 3.0 / FPS).abs() < 0.03, "step {step}");
        }
        // No shake at the very start and end either (the raw shake is up to 1.2° per frame).
        for w in v.windows(3) {
            let jerk = (w[2].yaw - 2.0 * w[1].yaw + w[0].yaw).abs();
            assert!(jerk < 0.03, "jerk {jerk}");
        }
    }

    #[test]
    fn smooth_without_horizon_lock_keeps_the_tilt() {
        let v = views(shaky, settings(StabMode::Smooth, false));
        for v in &v[90..510] {
            assert!((v.pitch + 25.0).abs() < 1.5 && (v.roll - 15.0).abs() < 1.5, "{v:?}");
        }
    }

    #[test]
    fn lock_keeps_facing_the_same_way() {
        for horizon in [true, false] {
            let v = views(shaky, settings(StabMode::Lock, horizon));
            for x in &v {
                assert!((x.yaw - v[0].yaw).abs() < 0.5 && (x.pitch - v[0].pitch).abs() < 1.0, "{x:?}");
            }
        }
    }

    #[test]
    fn upside_down_camera_is_levelled() {
        for v in views(|t| view_matrix(2.0 * t, 3.0 * (5.0 * t).sin(), 180.0 + 4.0 * (8.0 * t).sin()), settings(StabMode::Smooth, true)) {
            assert!(v.pitch.abs() < 1.0 && v.roll.abs() < 1.0, "{v:?}");
        }
    }

    #[test]
    fn gyro_bias_does_not_tilt_the_horizon() {
        let (mut s, times) = simulate(60.0, shaky);
        for x in &mut s {
            x.gyro[0] += 0.5f64.to_radians();
        }
        let track = MotionTrack::from_samples(&s, &times, FPS, 0.01).unwrap();
        let st = Stabilizer::new(&track, &settings(StabMode::Smooth, true), &mat::IDENTITY);
        for (i, t) in times.iter().enumerate() {
            let up = mat::mul(&shaky(*t), &st.base(i as u64))[1][1];
            assert!(up.acos().to_degrees() < 2.5, "frame {i}");
        }
    }

    #[test]
    fn off_is_the_plain_level() {
        let (s, times) = simulate(2.0, shaky);
        let track = MotionTrack::from_samples(&s, &times, FPS, 0.01).unwrap();
        let level = view_matrix(0.0, 10.0, 5.0);
        assert_eq!(Stabilizer::new(&track, &StabSettings::default(), &level).base(7), level);
    }

    #[test]
    fn rolling_shutter_rotation() {
        // Turning at 90°/s about the vertical; 10 ms readout.
        let (s, times) = simulate(3.0, |t| view_matrix(90.0 * t, 0.0, 0.0));
        let track = MotionTrack::from_samples(&s, &times, FPS, 0.01).unwrap();
        let on = StabSettings { rolling_shutter: true, ..StabSettings::default() };
        assert!(!on.is_off());
        let st = Stabilizer::new(&track, &on, &mat::IDENTITY);
        let r = st.rolling(40);
        assert!((r[1].to_degrees() - 0.9).abs() < 0.01 && r[0].abs() + r[2].abs() < 1e-6, "{r:?}");
        assert_eq!(Stabilizer::new(&track, &settings(StabMode::Smooth, true), &mat::IDENTITY).rolling(40), [0.0; 3]);
    }

    #[test]
    fn bad_data_is_rejected() {
        let (s, times) = simulate(3.0, shaky);
        assert!(MotionTrack::from_samples(&[], &times, FPS, 0.0).is_err());
        assert!(MotionTrack::from_samples(&s[..1500], &times, FPS, 0.0).is_err());
        let gap = [&s[..1000], &s[1500..]].concat();
        assert!(MotionTrack::from_samples(&gap, &times, FPS, 0.0).is_err());
    }

    #[test]
    fn imu_axes() {
        // A real X5 sample pattern: upright camera, gravity on the sensor's -x axis.
        let mut b = 1_000_000u64.to_le_bytes().to_vec();
        for v in [32768u16 - 1024, 32768, 32768, 32768 + 16384, 32768, 32768] {
            b.extend(v.to_le_bytes());
        }
        let s = parse_imu(&b, (32.0, 2000.0), false)[0];
        assert_eq!((s.t, s.acc), (1.0, [0.0, 1.0, 0.0]));
        assert!((s.gyro[1].to_degrees() - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn imu_axes_turn_with_the_left_lens() {
        let mut b = 0u64.to_le_bytes().to_vec();
        for v in [32000u16, 33000, 34000, 35000, 36000, 37000] {
            b.extend(v.to_le_bytes());
        }
        let (a, p) = (parse_imu(&b, (32.0, 2000.0), false)[0], parse_imu(&b, (32.0, 2000.0), true)[0]);
        assert_eq!(p.acc, [-a.acc[0], a.acc[1], -a.acc[2]]);
        assert_eq!(p.gyro, [-a.gyro[0], a.gyro[1], -a.gyro[2]]);
    }
}
