//! Shader layout and GPU rendering tests.

use ext360_core::project::view_matrix;
use ext360_core::{Mat3, PixFmt, Projection, Uniforms};
use ext360_gpu::shader::{self, member, pack_params, std140_layout, PARAMS};
use ext360_gpu::{generic_lens_values, supersampling, Renderer};

fn f32_at(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn i32_at(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

/// The committed SPIR-V must be rebuilt (shaders/build.sh) whenever the shader changes.
#[test]
fn packaged_spirv_matches_source() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let out = std::env::temp_dir().join(format!("ext360_spirv_check_{}.spv", std::process::id()));
    let status = std::process::Command::new("glslc")
        .args(["-fshader-stage=compute", "--target-env=vulkan1.1", "-O"])
        .arg(dir.join("reproject.comp"))
        .arg("-o")
        .arg(&out)
        .status();
    let Ok(status) = status else {
        eprintln!("glslc not installed; skipping");
        return;
    };
    assert!(status.success(), "reproject.comp doesn't compile");
    let built = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);
    assert!(built == shader::SPIRV, "shaders/reproject.spv is stale: run shaders/build.sh");
}

#[test]
fn packaged_spirv_has_magic() {
    assert_eq!(u32::from_le_bytes(shader::SPIRV[..4].try_into().unwrap()), 0x0723_0203);
    assert_eq!(shader::SPIRV.len() % 4, 0);
}

#[test]
fn std140_layout_offsets() {
    let (_, size) = std140_layout();
    let at = |n: &str| member(n).unwrap();
    assert_eq!(at("u_view0").offset, 0);
    assert_eq!(at("u_dims").offset, 48);
    assert_eq!(at("u_fov").offset, 80);
    assert_eq!(at("u_lens_size").offset, 88);
    assert_eq!((at("u_lens_rx").offset, at("u_lens_rx").stride), (112, 16)); // vec3 arrays padded to 16
    assert_eq!((at("u_lens_type").offset, at("u_lens_type").stride), (272, 16));
    assert_eq!(at("u_rolling").offset, 464);
    assert_eq!(*size, 480);
}

#[test]
fn pack_params_values() {
    let mut v = Uniforms::new();
    v.insert("u_dims".into(), vec![7680.0, 3840.0, 1920.0, 1080.0]);
    v.insert("u_fov".into(), vec![1.5]);
    v.insert("u_lens_type[1]".into(), vec![1.0]);
    v.insert("u_lens_rx[1]".into(), vec![0.5, 0.25, 0.125]);
    v.insert("u_unknown".into(), vec![9.0]);
    let buf = pack_params(&v);
    assert_eq!(buf.len(), 480);
    let d = member("u_dims").unwrap().offset;
    assert_eq!([i32_at(&buf, d), i32_at(&buf, d + 4), i32_at(&buf, d + 8), i32_at(&buf, d + 12)], [7680, 3840, 1920, 1080]);
    assert_eq!(f32_at(&buf, member("u_fov").unwrap().offset), 1.5);
    assert_eq!(i32_at(&buf, member("u_lens_type").unwrap().offset + 16), 1);
    let rx = member("u_lens_rx").unwrap().offset + 16;
    assert_eq!([f32_at(&buf, rx), f32_at(&buf, rx + 4), f32_at(&buf, rx + 8)], [0.5, 0.25, 0.125]);
}

#[test]
fn generic_lens_covers_every_lens_parameter() {
    let vals = generic_lens_values();
    let names: std::collections::BTreeSet<&str> = vals.keys().map(|k| k.split('[').next().unwrap()).collect();
    for (_, name, _) in PARAMS {
        if name.starts_with("u_lens_") && *name != "u_lens_size" {
            assert!(names.contains(name), "{name} missing");
        }
    }
}

#[test]
fn supersampling_levels() {
    assert_eq!(supersampling(Projection::Rectilinear, 90.0, 1920, 3840), 1);
    assert_eq!(supersampling(Projection::Equirect, 360.0, 1920, 3840), 3);
    assert_eq!(supersampling(Projection::Equirect, 360.0, 3840, 3840), 2);
    assert_eq!(supersampling(Projection::Rectilinear, 120.0, 1920, 3840), 2);
    assert_eq!(supersampling(Projection::Stereographic, 300.0, 640, 3840), 3);
}

/// A renderer with a uniform full-range Y=200 grey frame, or None without Vulkan.
fn grey_renderer() -> Option<Renderer> {
    let mut r = match Renderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping GPU test: {e:#}");
            return None;
        }
    };
    r.configure(true, generic_lens_values());
    let s = 256usize;
    let mut frame = vec![200u8; 2 * s * s * 3 / 2];
    frame[2 * s * s..].fill(128);
    r.upload(s as u32, &frame).unwrap();
    Some(r)
}

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn gpu_nv12_grey() {
    let Some(mut r) = grey_renderer() else { return };
    let out = r.render(&IDENTITY, 90.0, Projection::Rectilinear, 64, 32, PixFmt::Nv12, None).unwrap();
    assert_eq!(out.len(), 64 * 32 * 3 / 2);
    // full-range 200 -> limited range 16 + 219 * 200/255 = 187.8 -> 188
    assert!(out[..64 * 32].iter().all(|&v| v == 188));
    assert!(out[64 * 32..].iter().all(|&v| v == 128));
}

#[test]
fn gpu_10bit_planar() {
    let Some(mut r) = grey_renderer() else { return };
    for (fmt, chroma_w) in [(PixFmt::Yuv422p10le, 32), (PixFmt::Yuv444p10le, 64)] {
        let out = r.render(&IDENTITY, 90.0, Projection::Rectilinear, 64, 32, fmt, None).unwrap();
        let w: Vec<u16> = out.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        assert_eq!(w.len(), 64 * 32 + 2 * chroma_w * 32);
        assert!(w[..64 * 32].iter().all(|&v| v == 751)); // 64 + 876*200/255
        assert!(w[64 * 32..].iter().all(|&v| v == 512));
    }
}

#[test]
fn gpu_rgba_and_every_projection() {
    let Some(mut r) = grey_renderer() else { return };
    let m = view_matrix(30.0, 10.0, 5.0);
    for proj in Projection::ALL {
        let out = r.render(&m, 120.0, proj, 50, 25, PixFmt::Rgba, None).unwrap();
        assert_eq!(out.len(), 50 * 25 * 4);
        for px in out.as_chunks::<4>().0 {
            assert_eq!(px[3], 255);
            assert!(px[..3].iter().all(|&c| (c as i32 - 200).abs() <= 1), "{proj:?}: {px:?}");
        }
    }
}

#[test]
fn gpu_rolling_shutter_shifts_rows() {
    let Ok(mut r) = Renderer::new() else { return };
    r.configure(true, generic_lens_values());
    // Luma increases to the right inside each lens image.
    let s = 256usize;
    let mut frame = vec![128u8; 2 * s * s * 3 / 2];
    for (i, y) in frame[..2 * s * s].iter_mut().enumerate() {
        *y = ((i % s) * 255 / s) as u8;
    }
    r.upload(s as u32, &frame).unwrap();
    let luma = |r: &mut Renderer, row: usize| {
        let out = r.render(&IDENTITY, 120.0, Projection::Rectilinear, 64, 64, PixFmt::Rgba, None).unwrap();
        out[(row * 64 + 32) * 4] as i32
    };
    let plain = [0, 32, 63].map(|row| luma(&mut r, row));
    // Turning right during the readout: the top rows were read before the middle one,
    // when the scene sat further right in the image.
    r.set_rolling_shutter([0.0, 1.0, 0.0]);
    let fixed = [0, 32, 63].map(|row| luma(&mut r, row));
    assert!(fixed[0] > plain[0] + 5 && fixed[2] < plain[2] - 5, "{plain:?} -> {fixed:?}");
    assert!((fixed[1] - plain[1]).abs() <= 2, "{plain:?} -> {fixed:?}");
    r.set_rolling_shutter([0.0; 3]);
    assert_eq!([0, 32, 63].map(|row| luma(&mut r, row)), plain);
}

#[test]
fn gpu_rejects_unaligned_yuv() {
    let Some(mut r) = grey_renderer() else { return };
    assert!(r.render(&IDENTITY, 90.0, Projection::Rectilinear, 30, 20, PixFmt::Nv12, None).is_err());
}

#[test]
fn gpu_render_without_frame_fails() {
    let Ok(mut r) = Renderer::new() else { return };
    assert!(r.render(&IDENTITY, 90.0, Projection::Rectilinear, 64, 32, PixFmt::Rgba, None).is_err());
}

#[test]
fn gpu_renderers_on_two_threads() {
    let Some(mut a) = grey_renderer() else { return };
    let mut b = grey_renderer().unwrap();
    let t = std::thread::spawn(move || {
        for _ in 0..20 {
            let out = b.render(&IDENTITY, 90.0, Projection::Equirect, 128, 64, PixFmt::Nv12, None).unwrap();
            assert!(out[..128 * 64].iter().all(|&v| v == 188));
        }
    });
    for _ in 0..20 {
        let out = a.render(&IDENTITY, 90.0, Projection::Rectilinear, 128, 64, PixFmt::Nv12, None).unwrap();
        assert!(out[..128 * 64].iter().all(|&v| v == 188));
    }
    t.join().unwrap();
    assert!(!a.device_name().is_empty());
}
