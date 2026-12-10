//! Platform-independent pieces of ext360: .insv probing, the project model,
//! the lens model and spherical-video metadata.

use std::collections::BTreeMap;

pub mod gyro;
pub mod insv;
pub mod lens;
pub mod project;
pub mod spherical;

/// 3x3 matrix, row-major: `m[row][col]`.
pub type Mat3 = [[f64; 3]; 3];

/// Shader uniform values keyed by full GLSL name (`u_lens_rx[1]`, `u_lens_blend`, ...).
/// Scalars are one-element vectors; integer uniforms are stored as whole numbers.
pub type Uniforms = BTreeMap<String, Vec<f64>>;

/// Output projection of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Projection {
    #[default]
    Rectilinear,
    Stereographic,
    Equirect,
}

impl Projection {
    pub const ALL: [Projection; 3] = [Projection::Rectilinear, Projection::Stereographic, Projection::Equirect];

    /// Name used in project files, the CLI and the shader table.
    pub fn name(self) -> &'static str {
        match self {
            Projection::Rectilinear => "rectilinear",
            Projection::Stereographic => "stereographic",
            Projection::Equirect => "equirect",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Projection::Rectilinear => "Normal (rectilinear)",
            Projection::Stereographic => "Wide / tiny planet (stereographic)",
            Projection::Equirect => "360° equirectangular",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == s)
    }

    /// (min, max) horizontal field of view in degrees.
    pub fn fov_limits(self) -> (f64, f64) {
        match self {
            Projection::Rectilinear => (10.0, 160.0),
            Projection::Stereographic => (10.0, 330.0),
            Projection::Equirect => (360.0, 360.0),
        }
    }
}

/// Audio in exported files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioCodec {
    /// The camera's AAC, copied without re-encoding.
    #[default]
    Copy,
    /// Uncompressed 16-bit PCM (in a .mov).
    Pcm16,
    /// Uncompressed 24-bit PCM (in a .mov).
    Pcm24,
}

impl AudioCodec {
    pub const ALL: [AudioCodec; 3] = [AudioCodec::Copy, AudioCodec::Pcm16, AudioCodec::Pcm24];

    /// Name used in project files and the CLI.
    pub fn name(self) -> &'static str {
        match self {
            AudioCodec::Copy => "copy",
            AudioCodec::Pcm16 => "pcm16",
            AudioCodec::Pcm24 => "pcm24",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AudioCodec::Copy => "Stream copy (AAC from the camera, no re-encode)",
            AudioCodec::Pcm16 => "PCM 16-bit (uncompressed, .mov)",
            AudioCodec::Pcm24 => "PCM 24-bit (uncompressed, .mov)",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.name() == s)
    }

    /// The ffmpeg encoder, or None for stream copy.
    pub fn ffmpeg_codec(self) -> Option<&'static str> {
        match self {
            AudioCodec::Copy => None,
            AudioCodec::Pcm16 => Some("pcm_s16le"),
            AudioCodec::Pcm24 => Some("pcm_s24le"),
        }
    }

    pub fn is_pcm(self) -> bool {
        self != AudioCodec::Copy
    }
}

/// Raw frame formats the renderer can write (and ffmpeg reads from the pipe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixFmt {
    Rgba,
    Nv12,
    Yuv422p10le,
    Yuv444p10le,
}

impl PixFmt {
    /// ffmpeg `-pix_fmt` name.
    pub fn name(self) -> &'static str {
        match self {
            PixFmt::Rgba => "rgba",
            PixFmt::Nv12 => "nv12",
            PixFmt::Yuv422p10le => "yuv422p10le",
            PixFmt::Yuv444p10le => "yuv444p10le",
        }
    }

    pub fn frame_bytes(self, width: usize, height: usize) -> usize {
        match self {
            PixFmt::Rgba => width * height * 4,
            PixFmt::Nv12 => width * height * 3 / 2,
            PixFmt::Yuv422p10le => width * height * 2 * 2,
            PixFmt::Yuv444p10le => width * height * 2 * 3,
        }
    }
}

/// Small helpers for [`Mat3`] (row-major) and 3-vectors.
pub mod mat {
    use super::Mat3;

    pub type Vec3 = [f64; 3];

    pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// `a @ b`.
    pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
        let mut out = [[0.0; 3]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        out
    }

    pub fn transpose(m: &Mat3) -> Mat3 {
        let mut out = [[0.0; 3]; 3];
        for (i, row) in m.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                out[j][i] = *v;
            }
        }
        out
    }

    /// `m @ v`.
    pub fn mul_vec(m: &Mat3, v: &Vec3) -> Vec3 {
        [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
    }

    /// Column `j` of `m`.
    pub fn col(m: &Mat3, j: usize) -> Vec3 {
        [m[0][j], m[1][j], m[2][j]]
    }

    pub fn diag(d: Vec3) -> Mat3 {
        [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
    }

    /// Largest absolute element-wise difference (for tests and comparisons).
    pub fn max_abs_diff(a: &Mat3, b: &Mat3) -> f64 {
        let mut m: f64 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                m = m.max((a[i][j] - b[i][j]).abs());
            }
        }
        m
    }
}
