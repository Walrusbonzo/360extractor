//! Insta360 dual-fisheye lens model: calibration parsing into shader uniforms
//! (the projection itself is in gpu/shaders/reproject.comp).
//!
//! Insta360 cameras store per-lens calibration ("offset") strings in the protobuf
//! metadata record of the `.insv` trailer:
//!
//! | field  | name         | per-lens tokens (string = `N_<lens0>_<lens1>_..._flags`)        |
//! |--------|--------------|-----------------------------------------------------------------|
//! | 111    | offset_v6    | xi fx fy cx cy yaw pitch roll tx ty tz d0..d12 W H type          |
//! | 112    | orig. v6     | (same; factory value, used if 111 is absent)                    |
//! | 54/56  | offset_v3    | xi fx fy cx cy yaw pitch roll tx ty tz k1 k2 k3 p1 p2 W H type   |
//! | 53/55  | offset_v2    | radius cx cy yaw pitch roll tx ty tz c0..c3 W H type             |
//! | 5/17   | offset (v1)  | radius cx cy yaw pitch roll   (then W H flags once at the end)   |
//!
//! * The last token is a packed `flags` int: version = flags >> 16 (0=v1, 2, 3, 6),
//!   byte 1 = "x" (5 => lens 0 is mirrored), low byte = lens type for v1 strings.
//! * Pixel values are in a side-by-side *calibration* frame W x H; lens k's cx is
//!   offset by k*W/N. Calibration pixel centres are at integer coordinates.
//! * `window_crop_info` (field 27) says the recorded picture is a crop of the
//!   calibrated window (X5: 5376² -> 5312², then scaled to 3840²).
//! * Track order: on X4/X5/X6 files whose field 80 is 1 (TRACK0_STREAM10),
//!   calibration lens 0 is stored in video track 1.
//!
//! Projection models (camera frame: x right, y down, z = optical axis):
//!
//! * [`LensModel::Mei`] (v3 / v6): unified sphere (xi) + RadtanPro distortion.
//! * [`LensModel::Poly`] (v2 / v1): `r = f * theta * (c0 + c1 theta + ... + c4 theta^4)`.
//!
//! Body frame: +z = optical axis of the lens in the *left* half of the
//! side-by-side frame, +x = right, +y = up in that lens's image. [`Lens::r`] is
//! body -> camera. The shader uses the same conventions.

use std::f64::consts::PI;

use anyhow::{anyhow, bail, Result};

use crate::insv::{varint, InsvInfo, Metadata, PbValue};
use crate::mat::{self, Vec3};
use crate::{Mat3, Uniforms};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LensModel {
    /// Unified sphere (xi) + RadtanPro / Brown distortion (offset v3, v6).
    Mei = 0,
    /// Theta polynomial / equidistant (offset v2, v1).
    Poly = 1,
}

impl LensModel {
    /// Value of the `u_lens_type` uniform.
    pub fn as_int(self) -> i32 {
        self as i32
    }
}

/// Protobuf fields holding offset strings, in order of preference.
const OFFSET_FIELD_PREFERENCE: [u32; 8] = [111, 112, 54, 56, 53, 55, 5, 17];

/// Full width of the feathered seam (degrees of arc across the seam).
const BLEND_DEG: f64 = 6.0;
/// Distance (m) at which the two lenses are made to agree.
const STITCH_DISTANCE: f64 = 30.0;

/// Bodies whose two-track files may store the lenses in reversed track order.
const TRACK_ORDER_BODIES: [&str; 6] =
    ["Insta360 X4", "Insta360 X5", "Insta360 X4 Air", "Insta360 X6", "Antigravity A1", "Insta360 DM"];
const MIRRORED_LENS_0: i64 = 5;

// ---- rotation helpers (right-handed active rotations, radians) ----------------------

fn rx(a: f64) -> Mat3 {
    let (c, s) = (a.cos(), a.sin());
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

fn ry(a: f64) -> Mat3 {
    let (c, s) = (a.cos(), a.sin());
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn rz(a: f64) -> Mat3 {
    let (c, s) = (a.cos(), a.sin());
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// Insta360 world -> camera matrix for one lens: `Ry(pitch+90) Rz(yaw) Rx(roll)`
/// (`@ Rz(180)` for calibration lens 0 of a 2-lens body). Angles in degrees.
pub fn vendor_rotation(ypr_deg: [f64; 3], calib_index: usize, num_lenses: usize) -> Mat3 {
    let [yaw, pitch, roll] = ypr_deg.map(f64::to_radians);
    let mut r = mat::mul(&mat::mul(&ry(pitch + PI / 2.0), &rz(yaw)), &rx(roll));
    if calib_index == 0 && num_lenses == 2 {
        // The 180 deg between the two lenses is not in the string; lens 0 gets it.
        r = mat::mul(&r, &rz(PI));
    }
    r
}

/// Built-in r(theta) polynomials for v1-only lens types, theta in DEGREES
/// (telemetry-parser rig_v1_coefficients.rs).
fn v1_poly_deg(lens_type: i64) -> Option<[f64; 4]> {
    Some(match lens_type {
        19 | 33 => [0.024134, -7.4557e-05, 2.0846e-06, -1.4576e-08],
        27 => [0.023693, -5.9584e-05, 1.8402e-06, -1.4809e-08],
        38 => [0.024336, -7.55532e-05, 2.13171e-06, -1.5040305e-08],
        39 => [0.0236785, -5.894477e-05, 1.810191e-06, -1.4521993e-08],
        40 => [0.0259398, -7.3377467e-05, 2.2925e-06, -1.7776969e-08],
        41 => [0.02413266, -7.451592e-05, 2.0839511e-06, -1.4573211e-08],
        43 => [0.02586, -8.1e-05, 2.41e-06, -1.819e-08],
        51 => [0.024446313655691, -7.9118706055e-05, 2.24180908e-06, -1.5675326e-08],
        70 => [0.02235, -5.382e-05, 2.001e-06, -1.392e-08],
        71 => [0.02249, -5.79e-05, 1.932e-06, -1.295e-08],
        83 => [0.024, -6.316e-05, 2.013e-06, -1.456e-08],
        _ => return None,
    })
}

/// Poly coefficients c0..c4 (r = theta * sum c_k theta^k, theta in rad).
fn v1_poly_rad(lens_type: i64) -> Vec<f64> {
    match v1_poly_deg(lens_type) {
        None => vec![1.0, 0.0, 0.0, 0.0, 0.0], // equidistant
        Some(c) => {
            let k = 180.0 / PI;
            let mut out: Vec<f64> = (0..4).map(|i| c[i] * k.powf((i + 1) as f64)).collect();
            out.push(0.0);
            out
        }
    }
}

/// Usable half field of view by lens type, degrees.
pub fn half_field_deg(lens_type: i64) -> f64 {
    match lens_type {
        19 | 33 | 38 | 40 | 41 | 44 | 70 | 71 | 85 | 113 | 131 | 142 | 149 | 150 | 193 => 100.0,
        140 | 141 | 156 => 97.5,
        _ => 95.0,
    }
}

fn poly_theta(c: &[f64], theta: f64) -> f64 {
    let mut sum = 0.0;
    for (i, ci) in c.iter().enumerate() {
        sum += ci * theta.powf(i as f64);
    }
    theta * sum
}

// ---- offset string parsing (calibration-frame values, no scaling) -------------------

/// One lens of an offset string, in calibration-frame pixels (lens-local cx).
#[derive(Debug, Clone, PartialEq)]
pub struct OffsetLens {
    pub model: LensModel,
    pub fx: f64,
    pub fy: f64,
    /// Lens-local: already minus index * frame_w.
    pub cx: f64,
    pub cy: f64,
    pub ypr: [f64; 3],
    pub t: [f64; 3],
    pub xi: f64,
    /// Mei: d0..d12; Poly: c0..c4.
    pub coeffs: Vec<f64>,
    /// v1/v2 image-circle radius (0 = unknown).
    pub radius: f64,
    pub lens_type: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Offset {
    /// 1, 2, 3 or 6.
    pub version: u32,
    /// Flags byte 1 (5 => mirrored lens 0).
    pub x: i64,
    /// Calibration frame (all lenses side by side).
    pub width: i64,
    pub height: i64,
    pub lenses: Vec<OffsetLens>,
}

impl Offset {
    pub fn frame_w(&self) -> f64 {
        self.width as f64 / self.lenses.len() as f64
    }
}

/// Parse an Insta360 offset string (v1, v2, v3 or v6).
pub fn parse_offset(s: &str) -> Result<Offset> {
    let vals: Vec<f64> = s
        .trim()
        .split('_')
        .map(|t| t.trim().parse::<f64>().map_err(|_| anyhow!("could not convert {t:?} to float")))
        .collect::<Result<_>>()?;
    if !vals.iter().all(|v| v.is_finite()) {
        bail!("non-finite token in offset string");
    }
    let flags = *vals.last().unwrap() as i64;
    let gen = flags >> 16;
    let x = (flags >> 8) & 0xFF;
    let num = vals[0] as i64;
    if !(1..=8).contains(&num) {
        bail!("bad lens count {num}");
    }
    let num = num as usize;
    let per = match gen {
        0 => 6,
        2 => 16,
        3 => 19,
        6 => 27,
        _ => bail!("unsupported offset version {gen}"),
    };
    let expected = num * per + if gen == 0 { 4 } else { 2 };
    if vals.len() != expected {
        bail!("offset v{}: {} tokens, expected {expected}", if gen == 0 { 1 } else { gen }, vals.len());
    }

    let mut lenses = Vec::with_capacity(num);
    if gen == 0 {
        // ---- v1
        let (width, height) = (vals[1 + num * per], vals[2 + num * per]);
        let lens_type = flags & 0xFF;
        let frame_w = width / num as f64;
        let th = half_field_deg(lens_type).to_radians();
        let c = v1_poly_rad(lens_type);
        for i in 0..num {
            let b = &vals[1 + i * per..1 + (i + 1) * per];
            let (r, cx, cy) = (b[0], b[1], b[2]);
            let f = r / poly_theta(&c, th); // r(theta_max) = stored radius
            lenses.push(OffsetLens {
                model: LensModel::Poly,
                fx: f,
                fy: f,
                cx: cx - i as f64 * frame_w,
                cy,
                ypr: [b[3], b[4], b[5]],
                t: [0.0; 3],
                xi: 0.0,
                coeffs: c.clone(),
                radius: r,
                lens_type,
            });
        }
        return Ok(Offset { version: 1, x, width: width as i64, height: height as i64, lenses });
    }

    let (mut width, mut height) = (0.0, 0.0);
    for i in 0..num {
        let b = &vals[1 + i * per..1 + (i + 1) * per];
        width = b[per - 3];
        height = b[per - 2];
        let lens_type = b[per - 1] as i64;
        let frame_w = width / num as f64;
        if gen == 2 {
            let (r, cx, cy) = (b[0], b[1], b[2]);
            let mut c = b[9..13].to_vec();
            let th = half_field_deg(lens_type).to_radians();
            let f = r / poly_theta(&c, th);
            c.push(0.0);
            lenses.push(OffsetLens {
                model: LensModel::Poly,
                fx: f,
                fy: f,
                cx: cx - i as f64 * frame_w,
                cy,
                ypr: [b[3], b[4], b[5]],
                t: [b[6], b[7], b[8]],
                xi: 0.0,
                coeffs: c,
                radius: r,
                lens_type,
            });
        } else {
            let (xi, fx, fy, cx, cy) = (b[0], b[1], b[2], b[3], b[4]);
            let d = if gen == 3 {
                // OpenCV order k1 k2 k3 p1 p2 -> RadtanPro d0..d12
                let (k1, k2, k3, p1, p2) = (b[11], b[12], b[13], b[14], b[15]);
                vec![k1, k2, k3, 0.0, 0.0, p2, p1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                b[11..24].to_vec()
            };
            lenses.push(OffsetLens {
                model: LensModel::Mei,
                fx,
                fy,
                cx: cx - i as f64 * frame_w,
                cy,
                ypr: [b[5], b[6], b[7]],
                t: [b[8], b[9], b[10]],
                xi,
                coeffs: d,
                radius: 0.0,
                lens_type,
            });
        }
    }
    Ok(Offset { version: gen as u32, x, width: width as i64, height: height as i64, lenses })
}

/// Crop of the calibrated window recorded in the video (metadata field 27).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowCrop {
    pub src_w: i64,
    pub src_h: i64,
    pub dst_w: i64,
    pub dst_h: i64,
    pub off_x: i64,
    pub off_y: i64,
}

/// Decode `window_crop_info` (metadata field 27, a small protobuf message).
pub fn parse_window_crop(b: &[u8]) -> Option<WindowCrop> {
    let mut vals = std::collections::BTreeMap::<u64, i64>::new();
    let mut i = 0;
    while i < b.len() {
        let (k, j) = varint(b, i).ok()?;
        if k & 7 != 0 {
            return None;
        }
        let (v, j) = varint(b, j).ok()?;
        i = j;
        vals.insert(k >> 3, v as i64); // int32 fields are sign-extended
    }
    let g = |k| vals.get(&k).copied().unwrap_or(0);
    let wc = WindowCrop { src_w: g(1), src_h: g(2), dst_w: g(3), dst_h: g(4), off_x: g(5), off_y: g(6) };
    if wc.src_w.min(wc.src_h).min(wc.dst_w).min(wc.dst_h) <= 0 {
        return None;
    }
    Some(wc)
}

// ---- lens objects in app units ------------------------------------------------------

/// One lens, scaled to a per-lens image of `size` x `size` pixels.
///
/// Pixel values (fx, fy, cx, cy, circle) are in that lens image, corner origin
/// (pixel centres at +0.5). `fx` is negative for a mirrored lens.
#[derive(Debug, Clone, PartialEq)]
pub struct Lens {
    /// Position in the side-by-side frame (0 = left half).
    pub slot: usize,
    /// Lens index inside the offset string.
    pub calib_index: usize,
    /// Per-lens image size S that the pixel values refer to.
    pub size: u32,
    pub model: LensModel,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub xi: f64,
    /// Mei: d0..d12; Poly: c0..c4 (padded with zeros).
    pub coeffs: [f64; 13],
    /// Body -> camera rotation.
    pub r: Mat3,
    /// Optical centre, body frame, metres.
    pub center: Vec3,
    /// Usable half field (rad).
    pub max_theta: f64,
    /// Valid image circle (cx, cy, r) px; r = 0: none.
    pub circle: [f64; 3],
}

impl Lens {
    /// Shader uniforms keyed by full GLSL name (`u_lens_xx[slot]`), plus the
    /// rig-wide `u_lens_inv_dist` / `u_lens_blend`. Pixel quantities are
    /// normalised by S; `u_lens_type` is stored as a whole number.
    pub fn uniforms(&self) -> Uniforms {
        let s = self.size as f64;
        let d = &self.coeffs;
        let i = self.slot;
        let cr = &self.circle;
        let mut u = Uniforms::new();
        let mut put = |name: &str, v: Vec<f64>| {
            u.insert(format!("{name}[{i}]"), v);
        };
        put("u_lens_rx", self.r[0].to_vec());
        put("u_lens_ry", self.r[1].to_vec());
        put("u_lens_rz", self.r[2].to_vec());
        put("u_lens_center", self.center.to_vec());
        put("u_lens_fc", vec![self.fx / s, self.fy / s, self.cx / s, self.cy / s]);
        put("u_lens_type", vec![self.model.as_int() as f64]);
        put("u_lens_param", vec![self.xi, d[4], self.max_theta]);
        put("u_lens_radial", vec![d[0], d[1], d[2], d[3]]);
        put("u_lens_decenter", vec![d[5], d[6], d[7], d[8]]);
        put("u_lens_prism", vec![d[9], d[10], d[11], d[12]]);
        put("u_lens_circle", vec![cr[0] / s, cr[1] / s, cr[2] / s]);
        u.insert("u_lens_inv_dist".into(), vec![1.0 / STITCH_DISTANCE]);
        u.insert("u_lens_blend".into(), vec![BLEND_DEG.to_radians()]);
        u
    }
}

fn pb_text(v: &PbValue) -> Option<String> {
    v.as_bytes().map(|b| String::from_utf8_lossy(b).into_owned())
}

fn select_offset(meta: &Metadata) -> Result<Offset> {
    let mut errors = Vec::new();
    for fnum in OFFSET_FIELD_PREFERENCE {
        let Some(s) = meta.get(&fnum).and_then(pb_text) else { continue };
        if s.trim().is_empty() {
            continue;
        }
        match parse_offset(&s) {
            Ok(off) => return Ok(off),
            Err(e) => errors.push(format!("field {fnum}: {e}")),
        }
    }
    let detail = if errors.is_empty() { String::new() } else { format!(": {}", errors.join("; ")) };
    bail!("no usable offset string{detail}")
}

/// True if calibration lens 0 is stored in video track 1 (the right half of the
/// side-by-side frame). X5 videos are like this; X5 photos are not.
pub(crate) fn track_reversed(meta: &Metadata) -> bool {
    if meta.get(&80) != Some(&PbValue::Int(1)) {
        // 1 = TRACK0_STREAM10
        return false;
    }
    match meta.get(&2) {
        None => true,
        Some(v) => pb_text(v).is_some_and(|m| TRACK_ORDER_BODIES.contains(&m.as_str())),
    }
}

/// Build the two lenses (index = side-by-side slot) from the trailer metadata.
///
/// `lens_size`: per-lens size S (pixels) the returned pixel params refer to.
pub fn lenses_from_calibration(meta: &Metadata, lens_size: u32) -> Result<[Lens; 2]> {
    let off = select_offset(meta)?;
    let n = off.lenses.len();
    if n != 2 {
        bail!("expected a 2-lens body, got {n} lenses");
    }
    let track_reversed = track_reversed(meta);
    let window_crop = meta.get(&27).and_then(PbValue::as_bytes).and_then(parse_window_crop);

    // ---- calibration pixels -> picture pixels ---------------------------------------
    let (frame_w, frame_h) = (off.frame_w(), off.height as f64);
    let (mut shift_x, mut shift_y) = (0.0, 0.0);
    let mut k_cal = 1.0; // calibration px -> window px
    let mut pic_w = frame_w; // window size that maps onto S
    if let Some(wc) = window_crop {
        if frame_w * wc.src_h as f64 == frame_h * wc.src_w as f64 {
            k_cal = wc.src_w as f64 / frame_w;
            // telemetry-parser Offset::windowed: c' = k (c + .5) - .5 - (src - dst)/2 - off
            shift_x = 0.5 * (wc.src_w - wc.dst_w) as f64 + wc.off_x as f64;
            shift_y = 0.5 * (wc.src_h - wc.dst_h) as f64 + wc.off_y as f64;
            pic_w = wc.dst_w as f64;
        }
    }
    let s = lens_size as f64 / pic_w; // window px -> picture px
    let to_pic_x = |c: f64| ((k_cal * (c + 0.5) - 0.5 - shift_x) + 0.5) * s;
    let to_pic_y = |c: f64| ((k_cal * (c + 0.5) - 0.5 - shift_y) + 0.5) * s;
    let circles_of = |o: &Offset| -> Vec<Option<[f64; 3]>> {
        o.lenses.iter().map(|l| Some([to_pic_x(l.cx), to_pic_y(l.cy), l.radius * k_cal * s])).collect()
    };

    // Optional valid image circle from the v1 string (same calibration frame only).
    let mut circles: Vec<Option<[f64; 3]>> = vec![None, None];
    for fnum in [5u32, 17] {
        let Some(v1s) = meta.get(&fnum).and_then(PbValue::as_str) else { continue };
        let Ok(v1) = parse_offset(v1s) else { continue };
        if v1.lenses.len() == n && (v1.width, v1.height) == (off.width, off.height) {
            circles = circles_of(&v1);
            break;
        }
    }
    if matches!(off.version, 1 | 2) {
        circles = circles_of(&off);
    }

    // ---- frames ---------------------------------------------------------------------
    // slot 0 (left half of the side-by-side frame) is the body-front lens.
    let calib_of_slot: [usize; 2] = if track_reversed { [1, 0] } else { [0, 1] };
    let f = mat::diag([1.0, -1.0, 1.0]); // camera (y down) -> body (y up)
    // body <- vendor world: the ideal pose (yaw=pitch=0, roll=90) of the front lens.
    let b = mat::mul(&f, &vendor_rotation([0.0, 0.0, 90.0], calib_of_slot[0], n));
    // rig frame of the translations = camera frame of ideal calibration lens 0.
    let rig = vendor_rotation([0.0, 0.0, 90.0], 0, n);
    let body_from_rig = mat::mul(&b, &mat::transpose(&rig));
    let centers: Vec<Vec3> = off.lenses.iter().map(|l| mat::mul_vec(&body_from_rig, &l.t)).collect();
    let mid: Vec3 = [0, 1, 2].map(|k| 0.5 * (centers[0][k] + centers[1][k]));

    let bt = mat::transpose(&b);
    let make = |slot: usize, ci: usize| -> Lens {
        let l = &off.lenses[ci];
        let rv = vendor_rotation(l.ypr, ci, n);
        let mirror = ci == 0 && off.x == MIRRORED_LENS_0;
        let mut coeffs = [0.0; 13];
        coeffs[..l.coeffs.len()].copy_from_slice(&l.coeffs);
        Lens {
            slot,
            calib_index: ci,
            size: lens_size,
            model: l.model,
            fx: l.fx * k_cal * s * if mirror { -1.0 } else { 1.0 },
            fy: l.fy * k_cal * s,
            cx: to_pic_x(l.cx),
            cy: to_pic_y(l.cy),
            xi: l.xi,
            coeffs,
            r: mat::mul(&rv, &bt), // body -> camera
            center: [0, 1, 2].map(|k| centers[ci][k] - mid[k]),
            max_theta: half_field_deg(l.lens_type).to_radians(),
            circle: circles[ci].unwrap_or([0.0; 3]),
        }
    };
    Ok([make(0, calib_of_slot[0]), make(1, calib_of_slot[1])])
}

/// Lenses for a probed file.
pub fn lenses_for_info(info: &InsvInfo) -> Result<[Lens; 2]> {
    lenses_from_calibration(&info.metadata, info.lens_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic X5-like v6 string: two lenses, frame 10752x5376, ideal poses.
    fn v6_string(flags: i64) -> String {
        let mut t = vec!["2".to_string()];
        for (i, ypr) in [[0.1, -0.2, 90.3], [0.2, 0.3, 89.7]].iter().enumerate() {
            let cx = 2688.0 + i as f64 * 5376.0 + 3.0;
            let mut l = vec![1.2, 1500.0, 1501.0, cx, 2690.0, ypr[0], ypr[1], ypr[2], 0.0, 0.0, if i == 0 { 0.016 } else { -0.016 }];
            l.extend([0.01, -0.002, 0.0003, 0.0, 0.0, 1e-5, -2e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            l.extend([10752.0, 5376.0, 113.0]);
            t.extend(l.iter().map(|v| v.to_string()));
        }
        t.push(flags.to_string());
        t.join("_")
    }

    #[test]
    fn parse_v6() {
        let off = parse_offset(&v6_string(6 << 16)).unwrap();
        assert_eq!((off.version, off.width, off.height, off.lenses.len()), (6, 10752, 5376, 2));
        assert_eq!(off.lenses[1].cx, 2691.0);
        assert_eq!(off.lenses[0].model, LensModel::Mei);
        assert_eq!(off.lenses[0].coeffs.len(), 13);
        assert_eq!(off.lenses[0].lens_type, 113);
    }

    #[test]
    fn parse_v1_and_errors() {
        let off = parse_offset("2_1400_1500_1500_0_0_90_1400_4500_1500_180_0_90_6000_3000_19").unwrap();
        assert_eq!(off.version, 1);
        assert_eq!(off.lenses[1].cx, 1500.0);
        assert_eq!(off.lenses[0].model, LensModel::Poly);
        // r(theta_max) reproduces the stored radius
        let l = &off.lenses[0];
        assert!((l.fx * poly_theta(&l.coeffs, 100f64.to_radians()) - 1400.0).abs() < 1e-9);
        assert!(parse_offset("").is_err());
        assert!(parse_offset("2_1_2").is_err());
        assert!(parse_offset("9_0").is_err());
        assert!(parse_offset("2_nan_0").is_err());
    }

    #[test]
    fn window_crop() {
        // 1: 5376, 2: 5376, 3: 5312, 4: 5312
        let mut b = Vec::new();
        for (f, v) in [(1u8, 5376u64), (2, 5376), (3, 5312), (4, 5312)] {
            b.push(f << 3);
            let mut v = v;
            loop {
                let byte = (v & 0x7f) as u8;
                v >>= 7;
                b.push(byte | if v != 0 { 0x80 } else { 0 });
                if v == 0 {
                    break;
                }
            }
        }
        let wc = parse_window_crop(&b).unwrap();
        assert_eq!((wc.src_w, wc.dst_h, wc.off_x), (5376, 5312, 0));
        assert_eq!(parse_window_crop(&b[..b.len() - 1]), None);
        assert_eq!(parse_window_crop(&[0x0a, 0x00]), None); // wire type 2
    }

    #[test]
    fn lenses_and_uniforms() {
        let mut meta = Metadata::new();
        meta.insert(2, PbValue::Str("Insta360 X5".into()));
        meta.insert(80, PbValue::Int(1));
        meta.insert(111, PbValue::Str(v6_string(6 << 16)));
        let lenses = lenses_from_calibration(&meta, 3840).unwrap();
        assert_eq!((lenses[0].calib_index, lenses[1].calib_index), (1, 0));
        // front lens looks along ~+z, back lens along ~-z
        assert!(lenses[0].r[2][2] > 0.99 && lenses[1].r[2][2] < -0.99);
        // rotation is orthonormal
        let r = &lenses[0].r;
        assert!(mat::max_abs_diff(&mat::mul(r, &mat::transpose(r)), &mat::IDENTITY) < 1e-12);
        // centres are symmetric around the origin
        for k in 0..3 {
            assert!((lenses[0].center[k] + lenses[1].center[k]).abs() < 1e-15);
        }

        let mut u = lenses[0].uniforms();
        u.extend(lenses[1].uniforms());
        assert_eq!(u.len(), 2 * 11 + 2);
        assert_eq!(u["u_lens_type[1]"], vec![0.0]);
        assert_eq!(u["u_lens_inv_dist"], vec![1.0 / 30.0]);
        assert_eq!(u["u_lens_fc[0]"], vec![lenses[0].fx / 3840.0, lenses[0].fy / 3840.0, lenses[0].cx / 3840.0, lenses[0].cy / 3840.0]);

        // without the track-order field: no reversal
        meta.remove(&80);
        let l2 = lenses_from_calibration(&meta, 3840).unwrap();
        assert_eq!(l2[0].calib_index, 0);
    }

    #[test]
    fn mirrored_lens_0() {
        let mut meta = Metadata::new();
        meta.insert(111, PbValue::Str(v6_string((6 << 16) | (5 << 8))));
        let l = lenses_from_calibration(&meta, 3840).unwrap();
        assert!(l[0].fx < 0.0 && l[1].fx > 0.0);
    }
}
