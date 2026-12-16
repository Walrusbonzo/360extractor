//! Editing model: clips cut from a source .insv, each with keyframed view angles
//!
//! Times are absolute seconds in the source file. A clip's camera is described by
//! keyframes (yaw, pitch, roll, field of view); between two keyframes the view
//! eases from one to the other, which is how angle/zoom transitions are made.
//!
//! Project files (`.e360`) are JSON.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gyro::StabSettings;
use crate::insv::{InsvInfo, Rational, PHOTO_FPS};
use crate::mat::{self, IDENTITY};
use crate::{AudioCodec, Mat3, Projection};

/// Value of the `"format"` key of a project file.
pub const FORMAT: &str = "ext360-project";
pub const VERSION: u32 = 1;
const PHOTO_FPS_RANGE: std::ops::RangeInclusive<f64> = 1.0..=240.0;

/// View direction and zoom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Degrees, + turns right; not wrapped so keyframes can spin.
    pub yaw: f64,
    /// Degrees, + looks up.
    pub pitch: f64,
    /// Degrees, + rolls the camera clockwise (scene turns anticlockwise).
    pub roll: f64,
    /// Horizontal field of view, degrees.
    pub fov: f64,
}

impl Default for View {
    fn default() -> Self {
        View { yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 90.0 }
    }
}

impl View {
    pub fn new(yaw: f64, pitch: f64, roll: f64, fov: f64) -> Self {
        View { yaw, pitch, roll, fov }
    }

    /// 3x3 rotation taking view-space directions (+z forward, +y up) to body space.
    pub fn matrix(&self) -> Mat3 {
        view_matrix(self.yaw, self.pitch, self.roll)
    }
}

/// Rotation for yaw/pitch/roll in degrees: `Ry(yaw) @ Rx(pitch) @ Rz(roll)`.
pub fn view_matrix(yaw: f64, pitch: f64, roll: f64) -> Mat3 {
    let (y, p, r) = (yaw.to_radians(), pitch.to_radians(), roll.to_radians());
    let (cy, sy) = (y.cos(), y.sin());
    let (cp, sp) = (p.cos(), p.sin());
    let (cr, sr) = (r.cos(), r.sin());
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]]; // +pitch tilts +z towards +y
    let rz = [[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]]; // +roll turns the camera clockwise
    mat::mul(&mat::mul(&ry, &rx), &rz)
}

/// Inverse of [`view_matrix`] (yaw, pitch, roll in degrees).
pub fn view_from_matrix(m: &Mat3, fov: f64) -> View {
    let fwd = mat::col(m, 2);
    let pitch = fwd[1].clamp(-1.0, 1.0).asin().to_degrees();
    if fwd[1].abs() > 0.999999 {
        // straight up/down: yaw and roll coincide, use roll only
        let rest = mat::mul(&mat::transpose(&view_matrix(0.0, pitch, 0.0)), m);
        return View::new(0.0, pitch, (-rest[1][0]).atan2(rest[0][0]).to_degrees(), fov);
    }
    let yaw = fwd[0].atan2(fwd[2]).to_degrees();
    let rest = mat::mul(&mat::transpose(&view_matrix(yaw, pitch, 0.0)), m); // pure roll about z
    let roll = (-rest[1][0]).atan2(rest[0][0]).to_degrees();
    View::new(yaw, pitch, roll, fov)
}

/// Wrap an angle in degrees to [-180, 180) (floored modulo).
pub fn wrap180(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// Easing used from a keyframe to the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Easing {
    #[default]
    #[serde(rename = "smooth")]
    Smooth,
    #[serde(rename = "linear")]
    Linear,
    #[serde(rename = "ease-in")]
    EaseIn,
    #[serde(rename = "ease-out")]
    EaseOut,
    #[serde(rename = "hold")]
    Hold,
}

impl Easing {
    pub const ALL: [Easing; 5] = [Easing::Smooth, Easing::Linear, Easing::EaseIn, Easing::EaseOut, Easing::Hold];

    pub fn name(self) -> &'static str {
        match self {
            Easing::Smooth => "smooth",
            Easing::Linear => "linear",
            Easing::EaseIn => "ease-in",
            Easing::EaseOut => "ease-out",
            Easing::Hold => "hold",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|e| e.name() == s)
    }
}

pub fn ease(kind: Easing, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    match kind {
        Easing::Linear => x,
        Easing::EaseIn => x * x * x,
        Easing::EaseOut => 1.0 - (1.0 - x).powi(3),
        Easing::Hold => 0.0,
        Easing::Smooth => {
            if x < 1.0 {
                x * x * (3.0 - 2.0 * x)
            } else {
                1.0
            }
        }
    }
}

/// Which way the view turns (yaw) from a keyframe to the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Turn {
    /// As the yaw values say: normally the shorter way (type a bigger yaw to spin).
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Turning right, seen from above.
    #[serde(rename = "cw")]
    Clockwise,
    /// Turning left, seen from above.
    #[serde(rename = "ccw")]
    Anticlockwise,
}

impl Turn {
    pub const ALL: [Turn; 3] = [Turn::Auto, Turn::Clockwise, Turn::Anticlockwise];

    pub fn name(self) -> &'static str {
        match self {
            Turn::Auto => "auto",
            Turn::Clockwise => "cw",
            Turn::Anticlockwise => "ccw",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == s)
    }

    fn is_auto(&self) -> bool {
        *self == Turn::Auto
    }

    /// Yaw change in degrees to turn from `from` to `to`. Clockwise and anticlockwise
    /// keep a change that already goes their way (so typed multi-turn spins stay) and
    /// otherwise go round the other side; equal yaws then make a full turn.
    pub fn yaw_change(self, from: f64, to: f64) -> f64 {
        let d = to - from;
        match self {
            Turn::Auto => d,
            Turn::Clockwise if d > 1e-9 => d,
            Turn::Clockwise => {
                let r = d.rem_euclid(360.0);
                if r > 1e-9 { r } else { 360.0 }
            }
            Turn::Anticlockwise if d < -1e-9 => d,
            Turn::Anticlockwise => {
                let r = d.rem_euclid(360.0);
                if r > 1e-9 { r - 360.0 } else { -360.0 }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyframe {
    pub t: f64,
    pub view: View,
    /// Easing used from this keyframe to the next one.
    pub ease: Easing,
    /// Direction of the turn from this keyframe to the next one.
    pub turn: Turn,
}

impl Keyframe {
    pub fn new(t: f64, view: View, ease: Easing) -> Self {
        Keyframe { t, view, ease, turn: Turn::Auto }
    }

    fn to_json(self) -> KeyframeJson {
        KeyframeJson {
            t: round_to(self.t, 6),
            ease: self.ease,
            turn: self.turn,
            yaw: round_to(self.view.yaw, 4),
            pitch: round_to(self.view.pitch, 4),
            roll: round_to(self.view.roll, 4),
            fov: round_to(self.view.fov, 4),
        }
    }

    fn from_json(k: KeyframeJson) -> Self {
        Keyframe { t: k.t, view: View::new(k.yaw, k.pitch, k.roll, k.fov), ease: k.ease, turn: k.turn }
    }
}

/// Interpolate zoom in log space so zooming feels uniform.
pub fn lerp_fov(a: f64, b: f64, w: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        (a.ln() + (b.ln() - a.ln()) * w).exp()
    } else {
        a + (b - a) * w
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    /// Short random hex id.
    pub id: String,
    pub name: String,
    pub start: f64,
    pub end: f64,
    /// Sorted by time (call [`Clip::sort`] after editing `t` directly).
    pub keyframes: Vec<Keyframe>,
    pub projection: Projection,
}

impl Clip {
    pub fn new(name: impl Into<String>, start: f64, end: f64) -> Self {
        Clip { id: new_id(), name: name.into(), start, end, keyframes: Vec::new(), projection: Projection::default() }
    }

    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.projection = projection;
        self
    }

    pub fn duration(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }

    pub fn contains(&self, t: f64) -> bool {
        self.start <= t && t <= self.end
    }

    pub fn sort(&mut self) {
        self.keyframes.sort_by(|a, b| a.t.total_cmp(&b.t));
    }

    /// Interpolated view at source time `t`.
    pub fn view_at(&self, t: f64) -> View {
        let keys = &self.keyframes;
        let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
            return if self.projection == Projection::Equirect {
                View { fov: 360.0, ..View::default() }
            } else {
                View::default()
            };
        };
        if t <= first.t {
            return first.view;
        }
        if t >= last.t {
            return last.view;
        }
        for w2 in keys.windows(2) {
            let (a, b) = (&w2[0], &w2[1]);
            if a.t <= t && t <= b.t {
                let span = b.t - a.t;
                let w = if span > 1e-9 { ease(a.ease, (t - a.t) / span) } else { 1.0 };
                let (va, vb) = (&a.view, &b.view);
                return View {
                    yaw: va.yaw + a.turn.yaw_change(va.yaw, vb.yaw) * w,
                    pitch: va.pitch + (vb.pitch - va.pitch) * w,
                    roll: va.roll + (vb.roll - va.roll) * w,
                    fov: lerp_fov(va.fov, vb.fov, w),
                };
            }
        }
        last.view
    }

    /// Index of the keyframe closest to `t` within `tol` (first one wins ties).
    pub fn keyframe_index_near(&self, t: f64, tol: f64) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, k) in self.keyframes.iter().enumerate() {
            let d = (k.t - t).abs();
            if d <= tol && best.is_none_or(|b| d < (self.keyframes[b].t - t).abs()) {
                best = Some(i);
            }
        }
        best
    }

    pub fn keyframe_near(&self, t: f64, tol: f64) -> Option<&Keyframe> {
        self.keyframe_index_near(t, tol).map(|i| &self.keyframes[i])
    }

    /// Insert or update a keyframe (the usual `tol` is 1e-3). Yaw is
    /// unwrapped next to its neighbour so the transition takes the short way
    /// round (type a larger value to spin).
    pub fn set_keyframe(&mut self, t: f64, view: View, tol: f64) -> &mut Keyframe {
        let t = t.max(self.start).min(self.end);
        let existing = self.keyframe_index_near(t, tol);
        let mut view = view;
        let prev = self
            .keyframes
            .iter()
            .enumerate()
            .filter(|&(i, k)| k.t < t - tol && Some(i) != existing)
            .map(|(_, k)| k)
            .next_back();
        let reference = prev.map(|k| k.view.yaw).or(existing.map(|i| self.keyframes[i].view.yaw));
        if let Some(r) = reference {
            view.yaw = r + wrap180(view.yaw - r);
        }
        if let Some(i) = existing {
            self.keyframes[i].view = view;
            return &mut self.keyframes[i];
        }
        self.sort();
        let i = self.keyframes.partition_point(|k| k.t.total_cmp(&t).is_le());
        self.keyframes.insert(i, Keyframe::new(t, view, Easing::Smooth));
        &mut self.keyframes[i]
    }

    pub fn clamp_keyframes(&mut self) {
        let (s, e) = (self.start, self.end);
        for k in &mut self.keyframes {
            k.t = k.t.max(s).min(e);
        }
        self.sort();
    }

    fn to_json(&self) -> ClipJson {
        ClipJson {
            id: self.id.clone(),
            name: self.name.clone(),
            start: round_to(self.start, 6),
            end: round_to(self.end, 6),
            projection: self.projection,
            keyframes: self.keyframes.iter().map(|k| k.to_json()).collect(),
        }
    }

    fn from_json(c: ClipJson) -> Self {
        let mut clip = Clip {
            id: if c.id.is_empty() { new_id() } else { c.id },
            name: c.name,
            start: c.start,
            end: c.end,
            keyframes: c.keyframes.into_iter().map(Keyframe::from_json).collect(),
            projection: c.projection,
        };
        clip.sort();
        clip
    }
}

/// Export options; serialised as the project's `"export"` object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    pub width: u32,
    pub height: u32,
    pub encoder: String,
    /// CRF / QP, lower is better.
    pub quality: i32,
    pub out_dir: String,
    pub join: bool,
    pub full_res_decode: bool,
    pub prores_profile: String,
    pub audio: AudioCodec,
}

impl Default for ExportSettings {
    fn default() -> Self {
        ExportSettings {
            width: 1920,
            height: 1080,
            encoder: "auto".into(),
            quality: 26,
            out_dir: String::new(),
            join: false,
            full_res_decode: true,
            prores_profile: "hq".into(),
            audio: AudioCodec::Copy,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    pub source: String,
    pub clips: Vec<Clip>,
    pub export: ExportSettings,
    /// Rotation from the levelled "world" frame to the camera body frame. All
    /// views/keyframes are expressed in the world frame, so yaw pans around true
    /// vertical even when the camera was mounted tilted.
    pub level: Mat3,
    /// Gyro stabilisation. When on, views are relative to the stabilised frame
    /// (see [`crate::gyro::Stabilizer`]) instead of `level`.
    pub stab: StabSettings,
    /// Frame rate of clips made from a photo (None = 30). Not used for videos.
    pub photo_fps: Option<f64>,
    /// Where the project file lives (not serialised).
    pub path: Option<PathBuf>,
}

impl Default for Project {
    fn default() -> Self {
        Project { source: String::new(), clips: Vec::new(), export: ExportSettings::default(), level: IDENTITY, stab: StabSettings::default(), photo_fps: None, path: None }
    }
}

impl Project {
    pub fn new(source: impl Into<String>) -> Self {
        Project { source: source.into(), ..Default::default() }
    }

    /// Make `view` the level reference (its horizon becomes horizontal).
    ///
    /// Returns the same viewing direction expressed in the new world frame
    /// (keeps the yaw, pitch and roll become 0).
    pub fn set_level_from_view(&mut self, view: &View) -> View {
        let body = mat::mul(&self.level, &view.matrix());
        self.level = mat::mul(&body, &mat::transpose(&view_matrix(view.yaw, 0.0, 0.0)));
        View::new(view.yaw, 0.0, 0.0, view.fov)
    }

    /// Back to the raw camera frame; returns `view` re-expressed so the picture doesn't jump.
    pub fn clear_level(&mut self, view: &View) -> View {
        let m = mat::mul(&self.level, &view.matrix());
        self.level = IDENTITY;
        view_from_matrix(&m, view.fov)
    }

    /// Give a photo this project's frame rate and room for all its clips.
    /// Does nothing for videos.
    pub fn apply_photo_timing(&self, info: &mut InsvInfo) -> Result<()> {
        if !info.photo {
            return Ok(());
        }
        let fps = self.photo_fps.map_or(PHOTO_FPS, Rational::from_fps);
        if !PHOTO_FPS_RANGE.contains(&fps.as_f64()) {
            bail!("a photo's frame rate must be {} to {} fps", PHOTO_FPS_RANGE.start(), PHOTO_FPS_RANGE.end());
        }
        let end = self.clips.iter().map(|c| c.end).fold(0.0, f64::max);
        info.set_photo_timing(fps, end);
        Ok(())
    }

    pub fn clip_by_id(&self, id: &str) -> Option<&Clip> {
        self.clips.iter().find(|c| c.id == id)
    }

    pub fn clips_at(&self, t: f64) -> Vec<&Clip> {
        self.clips.iter().filter(|c| c.contains(t)).collect()
    }

    pub fn new_clip_name(&self) -> String {
        let mut n = self.clips.len() + 1;
        while self.clips.iter().any(|c| c.name == format!("Clip {n}")) {
            n += 1;
        }
        format!("Clip {n}")
    }

    /// Pretty-printed JSON text, as written by [`Project::save`].
    pub fn to_json_string(&self) -> String {
        let wire = ProjectJson {
            format: FORMAT.into(),
            version: VERSION,
            source: self.source.clone(),
            export: self.export.clone(),
            level: self.level.iter().flatten().map(|&v| round_to(v, 9)).collect(),
            stabilization: (!self.stab.is_off()).then_some(self.stab),
            photo_fps: self.photo_fps,
            clips: self.clips.iter().map(Clip::to_json).collect(),
        };
        serde_json::to_string_pretty(&wire).expect("project serialises")
    }

    /// Parse a project from JSON (`path` is left unset).
    pub fn from_json(d: &Value) -> Result<Self> {
        if d.get("format").and_then(Value::as_str) != Some(FORMAT) {
            bail!("not a 360 Extractor project file");
        }
        let w = ProjectJson::deserialize(d).context("bad project file")?;
        let mut level = IDENTITY;
        if w.level.len() == 9 {
            for (i, v) in w.level.into_iter().enumerate() {
                level[i / 3][i % 3] = v;
            }
        }
        Ok(Project {
            source: w.source,
            clips: w.clips.into_iter().map(Clip::from_json).collect(),
            export: w.export,
            level,
            stab: w.stabilization.unwrap_or_default(),
            photo_fps: w.photo_fps,
            path: None,
        })
    }

    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        fs::write(path, self.to_json_string()).with_context(|| format!("writing {}", path.display()))?;
        self.path = Some(path.to_path_buf());
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let d: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let mut p = Project::from_json(&d)?;
        p.path = Some(path.to_path_buf());
        Ok(p)
    }
}

// ---- JSON wire format ---------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct KeyframeJson {
    t: f64,
    #[serde(default)]
    ease: Easing,
    #[serde(default, skip_serializing_if = "Turn::is_auto")]
    turn: Turn,
    yaw: f64,
    pitch: f64,
    roll: f64,
    fov: f64,
}

#[derive(Serialize, Deserialize)]
struct ClipJson {
    #[serde(default)]
    id: String,
    #[serde(default = "default_clip_name")]
    name: String,
    start: f64,
    end: f64,
    #[serde(default)]
    projection: Projection,
    #[serde(default)]
    keyframes: Vec<KeyframeJson>,
}

fn default_clip_name() -> String {
    "Clip".into()
}

#[derive(Serialize, Deserialize)]
struct ProjectJson {
    format: String,
    #[serde(default)]
    version: u32,
    #[serde(default)]
    source: String,
    #[serde(default)]
    export: ExportSettings,
    #[serde(default)]
    level: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stabilization: Option<StabSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    photo_fps: Option<f64>,
    #[serde(default)]
    clips: Vec<ClipJson>,
}

/// `x` correctly rounded to `n` decimals, to keep project files tidy.
fn round_to(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.n$}").parse().unwrap_or(x)
}

/// Random 8-character lowercase hex id.
pub fn new_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    format!("{:08x}", h.finish() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec_close(a: [f64; 3], b: [f64; 3], tol: f64) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() <= tol, "{a:?} != {b:?}");
        }
    }

    fn fwd(yaw: f64, pitch: f64) -> [f64; 3] {
        mat::mul_vec(&view_matrix(yaw, pitch, 0.0), &[0.0, 0.0, 1.0])
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-7
    }

    #[test]
    fn identity_looks_forward() {
        assert_vec_close(fwd(0.0, 0.0), [0.0, 0.0, 1.0], 1e-12);
    }

    #[test]
    fn positive_yaw_turns_right() {
        assert_vec_close(fwd(90.0, 0.0), [1.0, 0.0, 0.0], 1e-12);
    }

    #[test]
    fn positive_pitch_looks_up() {
        assert_vec_close(fwd(0.0, 90.0), [0.0, 1.0, 0.0], 1e-12);
    }

    #[test]
    fn roll_keeps_forward_and_turns_camera_clockwise() {
        let m = view_matrix(0.0, 0.0, 90.0);
        assert_vec_close(mat::mul_vec(&m, &[0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], 1e-12);
        // The camera's "right" now points down.
        assert_vec_close(mat::mul_vec(&m, &[1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], 1e-12);
    }

    #[test]
    fn rotation_is_orthonormal() {
        let m = view_matrix(33.0, -12.0, 7.0);
        assert!(mat::max_abs_diff(&mat::mul(&m, &mat::transpose(&m)), &IDENTITY) < 1e-12);
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        assert!(close(det, 1.0));
    }

    fn make() -> Clip {
        let mut c = Clip::new("c", 10.0, 20.0);
        c.keyframes = vec![
            Keyframe::new(10.0, View::new(0.0, 0.0, 0.0, 90.0), Easing::Linear),
            Keyframe::new(14.0, View::new(40.0, 10.0, 0.0, 60.0), Easing::Smooth),
            Keyframe::new(18.0, View::new(40.0, 10.0, 0.0, 60.0), Easing::Hold),
        ];
        c
    }

    #[test]
    fn holds_before_first_and_after_last() {
        let c = make();
        assert_eq!(c.view_at(5.0).yaw, 0.0);
        assert_eq!(c.view_at(30.0).fov, 60.0);
    }

    #[test]
    fn linear_midpoint() {
        let v = make().view_at(12.0);
        assert!(close(v.yaw, 20.0));
        assert!(close(v.pitch, 5.0));
        // FOV interpolates in log space (uniform zoom speed).
        assert!(close(v.fov, (90.0f64 * 60.0).sqrt()));
    }

    #[test]
    fn easings_hit_endpoints() {
        for e in [Easing::Smooth, Easing::Linear, Easing::EaseIn, Easing::EaseOut] {
            assert!(close(ease(e, 0.0), 0.0));
            assert!(close(ease(e, 1.0), 1.0));
        }
        assert_eq!(ease(Easing::Hold, 0.99), 0.0);
    }

    #[test]
    fn set_keyframe_takes_short_way_round() {
        let mut c = Clip::new("c", 0.0, 10.0);
        c.set_keyframe(0.0, View::new(170.0, 0.0, 0.0, 90.0), 1e-3);
        let k = c.set_keyframe(5.0, View::new(-170.0, 0.0, 0.0, 90.0), 1e-3);
        assert!(close(k.view.yaw, 190.0)); // +20°, not -340°
    }

    #[test]
    fn set_keyframe_updates_existing() {
        let mut c = Clip::new("c", 0.0, 10.0);
        c.set_keyframe(2.0, View::new(0.0, 0.0, 0.0, 90.0), 1e-3);
        c.set_keyframe(2.0001, View::new(10.0, 0.0, 0.0, 80.0), 0.01);
        assert_eq!(c.keyframes.len(), 1);
        assert_eq!(c.keyframes[0].view.fov, 80.0);
    }

    #[test]
    fn set_keyframe_clamps_to_clip() {
        let mut c = Clip::new("c", 5.0, 10.0);
        assert_eq!(c.set_keyframe(12.0, View::default(), 1e-3).t, 10.0);
    }

    #[test]
    fn set_keyframe_inserts_sorted() {
        let mut c = Clip::new("c", 0.0, 10.0);
        c.set_keyframe(5.0, View::default(), 1e-3);
        c.set_keyframe(1.0, View::default(), 1e-3);
        let k = c.set_keyframe(3.0, View::new(1.0, 0.0, 0.0, 90.0), 1e-3);
        assert_eq!(k.view.yaw, 1.0);
        assert_eq!(c.keyframes.iter().map(|k| k.t).collect::<Vec<_>>(), [1.0, 3.0, 5.0]);
    }

    #[test]
    fn clamp_keyframes_after_trim() {
        let mut c = make();
        c.end = 15.0;
        c.clamp_keyframes();
        assert_eq!(c.keyframes.iter().map(|k| k.t).collect::<Vec<_>>(), [10.0, 14.0, 15.0]);
    }

    #[test]
    fn wrap180_floors() {
        assert_eq!(wrap180(190.0), -170.0);
        assert_eq!(wrap180(-190.0), 170.0);
        assert_eq!(wrap180(180.0), -180.0);
        assert_eq!(wrap180(-540.0), -180.0);
    }

    #[test]
    fn turn_direction() {
        let mut c = Clip::new("Spin", 0.0, 2.0);
        c.keyframes = vec![Keyframe::new(0.0, View::new(10.0, 0.0, 0.0, 90.0), Easing::Linear), Keyframe::new(2.0, View::new(40.0, 0.0, 0.0, 90.0), Easing::Linear)];
        let mid = |c: &Clip| c.view_at(1.0).yaw;
        assert_eq!(mid(&c), 25.0);
        c.keyframes[0].turn = Turn::Clockwise;
        assert_eq!(mid(&c), 25.0, "already clockwise");
        c.keyframes[0].turn = Turn::Anticlockwise;
        assert_eq!(mid(&c), 10.0 - 165.0, "the long way round, to the left");
        assert_eq!(c.view_at(2.0).yaw, 40.0, "ends on the keyframe");
        c.keyframes[1].view.yaw = 10.0;
        assert_eq!(mid(&c), 10.0 - 180.0, "equal yaws: a full turn");
        c.keyframes[0].turn = Turn::Clockwise;
        assert_eq!(mid(&c), 190.0);
        c.keyframes[1].view.yaw = 10.0 + 720.0;
        assert_eq!(mid(&c), 10.0 + 360.0, "typed spins are kept");
        c.keyframes[0].turn = Turn::Auto;
        c.keyframes[1].view.yaw = 40.0;
        assert_eq!(Turn::Anticlockwise.yaw_change(40.0, 10.0), -30.0);
        // Saved only when not automatic.
        let mut p = Project::new("/x.insv");
        p.clips.push(c.clone());
        assert!(json(&p)["clips"][0]["keyframes"][0].get("turn").is_none());
        p.clips[0].keyframes[0].turn = Turn::Anticlockwise;
        let j = json(&p);
        assert_eq!(j["clips"][0]["keyframes"][0]["turn"], "ccw");
        assert_eq!(Project::from_json(&j).unwrap().clips[0].keyframes[0].turn, Turn::Anticlockwise);
    }

    fn json(p: &Project) -> Value {
        serde_json::from_str(&p.to_json_string()).unwrap()
    }

    #[test]
    fn round_to_decimals() {
        assert_eq!(round_to(12.3456789, 4), 12.3457);
        assert_eq!(round_to(1.0000005, 6), 1.000001);
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ext360-core-test-{}-{}", name, new_id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn level_keeps_picture_and_round_trips() {
        let mut p = Project::default();
        let v = View::new(40.0, -30.0, 12.0, 90.0);
        let before = mat::mul(&p.level, &v.matrix());
        let nv = p.set_level_from_view(&v);
        assert_eq!((nv.pitch, nv.roll), (0.0, 0.0));
        assert!(mat::max_abs_diff(&mat::mul(&p.level, &nv.matrix()), &before) < 1e-12);
        let d = tmpdir("level");
        let path = d.join("p.e360");
        p.save(&path).unwrap();
        assert!(mat::max_abs_diff(&Project::load(&path).unwrap().level, &p.level) < 1e-8);
        fs::remove_dir_all(&d).unwrap();
        let back = p.clear_level(&nv);
        assert!(mat::max_abs_diff(&back.matrix(), &before) < 1e-9);
        assert_eq!(p.level, IDENTITY);
    }

    #[test]
    fn view_from_matrix_inverts_view_matrix() {
        for (y, pi, r) in [(0.0, 0.0, 0.0), (170.0, -60.0, 30.0), (-90.0, 89.0, -170.0), (30.0, 90.0, 10.0), (12.0, -90.0, 0.0)] {
            let v = view_from_matrix(&view_matrix(y, pi, r), 90.0);
            assert!(mat::max_abs_diff(&view_matrix(v.yaw, v.pitch, v.roll), &view_matrix(y, pi, r)) < 1e-9);
        }
    }

    #[test]
    fn round_trip() {
        let mut p = Project::new("/x/VID.insv");
        let mut c = Clip::new("Climb", 1.5, 9.25).with_projection(Projection::Stereographic);
        c.set_keyframe(1.5, View::new(10.0, -20.0, 3.0, 120.0), 1e-3);
        c.set_keyframe(5.0, View::new(30.0, 0.0, 0.0, 80.0), 1e-3);
        c.keyframes[0].ease = Easing::EaseOut;
        p.clips.push(c.clone());
        p.export.width = 1080;
        p.export.height = 1920;
        p.export.encoder = "prores_ks_vulkan".into();
        p.export.prores_profile = "4444".into();
        assert!(json(&p).get("stabilization").is_none(), "only written when on");
        p.stab = StabSettings { mode: crate::gyro::StabMode::Lock, horizon: true, smoothness: 2.5, rolling_shutter: true };
        let d = tmpdir("roundtrip");
        let path = d.join("p.e360");
        p.save(&path).unwrap();
        let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["format"], "ext360-project");
        assert_eq!(raw["clips"][0]["keyframes"][0]["ease"], "ease-out");
        assert_eq!(raw["clips"][0]["projection"], "stereographic");
        let q = Project::load(&path).unwrap();
        fs::remove_dir_all(&d).unwrap();
        assert_eq!(q.source, p.source);
        assert_eq!(q.stab, p.stab);
        assert_eq!((q.export.width, q.export.height), (1080, 1920));
        assert_eq!((q.export.encoder.as_str(), q.export.prores_profile.as_str()), ("prores_ks_vulkan", "4444"));
        let qc = &q.clips[0];
        assert_eq!((qc.name.as_str(), qc.start, qc.end, qc.projection), ("Climb", 1.5, 9.25, Projection::Stereographic));
        assert_eq!(qc.id, c.id);
        assert_eq!(qc.keyframes[0].ease, Easing::EaseOut);
        assert!((qc.view_at(3.0).yaw - c.view_at(3.0).yaw).abs() < 5e-4);
        assert_eq!(q.path.as_deref(), Some(path.as_path()));
    }

    #[test]
    fn load_defaults() {
        let d: Value = serde_json::json!({
            "format": "ext360-project",
            "export": {"width": 640},
            "clips": [{"start": 1, "end": 2, "keyframes": [{"t": 1, "yaw": 0, "pitch": 0, "roll": 0, "fov": 90}]}]
        });
        let p = Project::from_json(&d).unwrap();
        assert_eq!(p.export.width, 640);
        assert_eq!(p.export.height, 1080);
        assert_eq!(p.level, IDENTITY);
        let c = &p.clips[0];
        assert_eq!(c.name, "Clip");
        assert_eq!(c.projection, Projection::Rectilinear);
        assert_eq!(c.id.len(), 8);
        assert_eq!(c.keyframes[0].ease, Easing::Smooth);
        assert!(Project::from_json(&serde_json::json!({"format": "other"})).is_err());
        assert!(Project::from_json(&serde_json::json!({"format": "ext360-project", "clips": 1})).is_err());
    }

    #[test]
    fn new_clip_name_skips_taken() {
        let mut p = Project::default();
        p.clips.push(Clip::new("Clip 2", 0.0, 1.0));
        assert_eq!(p.new_clip_name(), "Clip 3");
        p.clips.push(Clip::new("x", 0.0, 1.0));
        assert_eq!(p.new_clip_name(), "Clip 3");
        assert_eq!(p.clips_at(0.5).len(), 2);
        let id = p.clips[1].id.clone();
        assert_eq!(p.clip_by_id(&id).unwrap().name, "x");
    }

    #[test]
    fn photo_fps_round_trip() {
        let mut p = Project::new("/x/IMG.insp");
        assert!(!p.to_json_string().contains("photo_fps")); // files for videos are unchanged
        p.photo_fps = Some(59.94);
        let back = Project::from_json(&serde_json::from_str(&p.to_json_string()).unwrap()).unwrap();
        assert_eq!(back.photo_fps, Some(59.94));
    }

    #[test]
    fn decimal_frame_rates() {
        assert_eq!(Rational::from_fps(59.94), Rational::new(60000, 1001));
        assert_eq!(Rational::from_fps(23.976), Rational::new(24000, 1001));
        assert_eq!(Rational::from_fps(25.0), Rational::new(25, 1));
        assert_eq!(Rational::from_fps(12.5), Rational::new(25, 2));
    }
}
