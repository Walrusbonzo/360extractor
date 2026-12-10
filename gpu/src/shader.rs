//! Parameter layout of the reprojection compute shader.
//!
//! The shader is `shaders/reproject.comp`; its SPIR-V (`shaders/reproject.spv`, built
//! by `shaders/build.sh`) is committed, so building the app needs no shader compiler.

use ext360_core::{PixFmt, Projection, Uniforms};

/// The compiled reprojection shader.
pub static SPIRV: &[u8] = include_bytes!("../shaders/reproject.spv");

pub const LOCAL_X: u32 = 16;
pub const LOCAL_Y: u32 = 8;
/// Output pixels per invocation.
pub const BLOCK_W: u32 = 4;
pub const BLOCK_H: u32 = 2;

/// `u_mode.y` code of an output format.
pub fn out_format_code(fmt: PixFmt) -> i32 {
    match fmt {
        PixFmt::Rgba => 0,
        PixFmt::Nv12 => 1,
        PixFmt::Yuv422p10le => 2,
        PixFmt::Yuv444p10le => 3,
    }
}

/// `u_mode.x` code of a projection.
pub fn projection_code(p: Projection) -> i32 {
    match p {
        Projection::Rectilinear => 0,
        Projection::Stereographic => 1,
        Projection::Equirect => 2,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlslType {
    Float,
    Int,
    Vec3,
    Vec4,
    IVec4,
}

impl GlslType {
    fn size(self) -> usize {
        match self {
            GlslType::Float | GlslType::Int => 4,
            GlslType::Vec3 => 12,
            GlslType::Vec4 | GlslType::IVec4 => 16,
        }
    }

    fn align(self) -> usize {
        match self {
            GlslType::Float | GlslType::Int => 4,
            GlslType::Vec3 | GlslType::Vec4 | GlslType::IVec4 => 16,
        }
    }

    fn is_int(self) -> bool {
        matches!(self, GlslType::Int | GlslType::IVec4)
    }
}

use GlslType::*;

/// Uniform block (std140): (type, name, array length). Must match the shader.
pub const PARAMS: &[(GlslType, &str, usize)] = &[
    (Vec4, "u_view0", 1), (Vec4, "u_view1", 1), (Vec4, "u_view2", 1), // rows of view->body rotation
    (IVec4, "u_dims", 1), // side-by-side frame w, h; output w, h
    (IVec4, "u_mode", 1), // projection, output format, full-range input, supersampling n
    (Float, "u_fov", 1), (Float, "u_aspect", 1),
    (Float, "u_lens_size", 1), (Float, "u_lens_inv_dist", 1), (Float, "u_lens_blend", 1),
    (Vec3, "u_lens_rx", 2), (Vec3, "u_lens_ry", 2), (Vec3, "u_lens_rz", 2), (Vec3, "u_lens_center", 2),
    (Vec4, "u_lens_fc", 2), (Int, "u_lens_type", 2), (Vec3, "u_lens_param", 2),
    (Vec4, "u_lens_radial", 2), (Vec4, "u_lens_decenter", 2), (Vec4, "u_lens_prism", 2),
    (Vec3, "u_lens_circle", 2),
    (Vec3, "u_rolling", 1),
];

/// One member of the std140 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    pub name: &'static str,
    pub ty: GlslType,
    pub count: usize,
    pub offset: usize,
    /// Array stride (0 for non-arrays).
    pub stride: usize,
}

/// The members of `spec` with their offsets, and the total block size.
pub fn std140_layout_of(spec: &[(GlslType, &'static str, usize)]) -> (Vec<Member>, usize) {
    let mut out = Vec::with_capacity(spec.len());
    let mut off = 0usize;
    for &(ty, name, count) in spec {
        if count > 1 {
            let stride = (ty.size() + 15) & !15; // std140 arrays: every element padded to 16 bytes
            off = (off + 15) & !15;
            out.push(Member { name, ty, count, offset: off, stride });
            off += stride * count;
        } else {
            let a = ty.align();
            off = (off + a - 1) & !(a - 1);
            out.push(Member { name, ty, count: 1, offset: off, stride: 0 });
            off += ty.size();
        }
    }
    (out, (off + 15) & !15)
}

/// Layout of [`PARAMS`].
pub fn std140_layout() -> &'static (Vec<Member>, usize) {
    static LAYOUT: std::sync::OnceLock<(Vec<Member>, usize)> = std::sync::OnceLock::new();
    LAYOUT.get_or_init(|| std140_layout_of(PARAMS))
}

/// Size of the packed [`PARAMS`] block in bytes.
pub fn params_size() -> usize {
    std140_layout().1
}

pub fn member(name: &str) -> Option<&'static Member> {
    std140_layout().0.iter().find(|m| m.name == name)
}

/// Split `name[3]` into (`name`, 3); a bare name is index 0.
fn parse_key(key: &str) -> Option<(&str, usize)> {
    match key.find('[') {
        None => Some((key, 0)),
        Some(i) => {
            let idx = key[i + 1..].strip_suffix(']')?.parse().ok()?;
            Some((&key[..i], idx))
        }
    }
}

/// Write one value (`name` or `name[i]`) into a packed block. Unknown names are ignored.
/// Integer members take whole numbers (truncated towards zero); the rest become f32.
pub fn pack_value(buf: &mut [u8], key: &str, vals: &[f64]) {
    let Some((name, idx)) = parse_key(key) else { return };
    let Some(m) = member(name) else { return };
    let mut pos = m.offset + idx * m.stride;
    for &v in vals {
        if pos + 4 > buf.len() {
            break;
        }
        let bytes = if m.ty.is_int() { (v as i32).to_le_bytes() } else { (v as f32).to_le_bytes() };
        buf[pos..pos + 4].copy_from_slice(&bytes);
        pos += 4;
    }
}

/// Pack `{name or "name[i]": values}` into the std140 block.
pub fn pack_params(values: &Uniforms) -> Vec<u8> {
    let mut buf = vec![0u8; params_size()];
    for (k, v) in values {
        pack_value(&mut buf, k, v);
    }
    buf
}
