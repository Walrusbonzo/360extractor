//! Vulkan reprojection of dual-fisheye frames.
//!
//! A decoded side-by-side NV12 frame is copied to the GPU; one compute dispatch
//! turns every output pixel into a viewing direction for the chosen projection,
//! rotates it by the view, samples the calibrated lens model to stitch both
//! fisheyes, and writes the result directly in the requested format: RGBA for
//! the preview, NV12 for H.264/HEVC, or 10-bit 4:2:2 / 4:4:4 planar for ProRes.

use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::{bail, Result};
use ash::vk::{self, BufferUsageFlags as U, DescriptorType};
use ext360_core::{Mat3, PixFmt, Projection, Uniforms};

use crate::shader;
use crate::vk::{friendly, Buffer, ComputeKernel, Context};

/// Two ideal equidistant 200° fisheyes back to back, centred in their halves of the frame.
pub fn generic_lens_values() -> Uniforms {
    let max_theta = 100f64.to_radians();
    let f = 0.49 / max_theta; // image circle radius 0.49 S at 100°
    let mut v = Uniforms::new();
    v.insert("u_lens_inv_dist".into(), vec![0.0]);
    v.insert("u_lens_blend".into(), vec![6f64.to_radians()]);
    for (i, sign) in [(0, 1.0), (1, -1.0)] {
        let mut put = |name: &str, vals: &[f64]| {
            v.insert(format!("{name}[{i}]"), vals.to_vec());
        };
        put("u_lens_rx", &[sign, 0.0, 0.0]);
        put("u_lens_ry", &[0.0, -1.0, 0.0]);
        put("u_lens_rz", &[0.0, 0.0, sign]);
        put("u_lens_center", &[0.0, 0.0, 0.0]);
        put("u_lens_fc", &[f, f, 0.5, 0.5]);
        put("u_lens_type", &[1.0]); // theta polynomial; poly(theta) = theta -> equidistant
        put("u_lens_param", &[0.0, 0.0, max_theta]);
        put("u_lens_radial", &[1.0, 0.0, 0.0, 0.0]);
        put("u_lens_decenter", &[0.0, 0.0, 0.0, 0.0]);
        put("u_lens_prism", &[0.0, 0.0, 0.0, 0.0]);
        put("u_lens_circle", &[0.5, 0.5, 0.49]);
    }
    v
}

/// Source pixels per output pixel (along one axis, at the centre of the picture).
fn reduction(proj: Projection, fov_deg: f64, out_w: u32, lens_px: u32) -> f64 {
    let src_px_per_rad = lens_px as f64 / 200f64.to_radians();
    let w = out_w as f64;
    let out_px_per_rad = match proj {
        Projection::Equirect => w / (2.0 * PI),
        Projection::Stereographic => (w / 2.0) / (2.0 * (fov_deg.min(350.0).to_radians() / 4.0).tan()),
        Projection::Rectilinear => (w / 2.0) / (fov_deg.min(179.0).to_radians() / 2.0).tan(),
    };
    src_px_per_rad / out_px_per_rad.max(1e-3)
}

/// Like [`supersampling`], with enough sub-samples for large photos shown small (tiny planets).
pub fn fine_supersampling(proj: Projection, fov_deg: f64, out_w: u32, lens_px: u32) -> u32 {
    supersampling(proj, fov_deg, out_w, lens_px).max(reduction(proj, fov_deg, out_w, lens_px).round().min(8.0) as u32)
}

/// Sub-samples per axis so wide, small outputs of big frames don't alias.
pub fn supersampling(proj: Projection, fov_deg: f64, out_w: u32, lens_px: u32) -> u32 {
    let ratio = reduction(proj, fov_deg, out_w, lens_px);
    if ratio < 1.5 {
        1
    } else if ratio < 2.5 {
        2
    } else {
        3
    }
}

/// Owns the GPU buffers for one stream of frames; all methods run synchronously.
///
/// `Send`, so it can live on a worker thread; several renderers (one per thread)
/// share the process-wide [`Context`].
pub struct Renderer {
    // Field order is drop order: the kernel and buffers go before the context Arc.
    kernel: ComputeKernel,
    params: Buffer,
    staging: Option<Buffer>,
    src: Option<Buffer>,
    dst: Option<Buffer>,
    readback: Option<Buffer>,
    lens_px: u32,
    frame_size: usize,
    has_frame: bool,
    dirty: bool,
    bound: Option<(ash::vk::Buffer, ash::vk::Buffer)>,
    /// Lens uniforms packed once by `configure`; per-frame fields are written over a copy.
    lens_block: Vec<u8>,
    full_range: bool,
    /// Body rotation during one sensor readout (rolling shutter), for the next renders.
    rolling: [f64; 3],
    /// A decoded frame still on the GPU, copied into `src` by the next render.
    gpu_frame: Option<Box<dyn GpuFrame>>,
    ctx: Arc<Context>,
}

impl Renderer {
    /// A renderer on the shared context. The error explains how to get Vulkan if it is missing.
    pub fn new() -> Result<Renderer> {
        let ctx = Context::get().map_err(friendly)?;
        let kernel = ComputeKernel::new(
            &ctx,
            shader::SPIRV,
            &[DescriptorType::STORAGE_BUFFER, DescriptorType::STORAGE_BUFFER, DescriptorType::UNIFORM_BUFFER],
        )?;
        let params = Buffer::new(&ctx, shader::params_size(), U::UNIFORM_BUFFER, true)?;
        Ok(Renderer {
            kernel,
            params,
            staging: None,
            src: None,
            dst: None,
            readback: None,
            lens_px: 0,
            frame_size: 0,
            has_frame: false,
            dirty: false,
            bound: None,
            lens_block: shader::pack_params(&Uniforms::new()),
            full_range: true,
            rolling: [0.0; 3],
            gpu_frame: None,
            ctx,
        })
    }

    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Set the input colour range and lens uniforms (see `generic_lens_values`).
    /// Forgets the uploaded frame.
    pub fn configure(&mut self, full_range: bool, lens: Uniforms) {
        self.lens_block = shader::pack_params(&lens);
        self.full_range = full_range;
        self.has_frame = false;
    }

    /// Correct rolling shutter for the camera turning by `rotation` (body frame,
    /// radians) while the sensors read out. Zero turns it off.
    pub fn set_rolling_shutter(&mut self, rotation: [f64; 3]) {
        self.rolling = rotation;
    }

    /// Use a frame that is already on this renderer's GPU (decoded in-process).
    ///
    /// Its planes are copied into the side-by-side NV12 layout on the GPU by the
    /// next [`render`](Self::render); nothing passes through the CPU.
    pub fn upload_gpu(&mut self, lens_px: u32, frame: Box<dyn GpuFrame>) -> Result<()> {
        let s = lens_px as usize;
        let size = 2 * s * s * 3 / 2;
        if size != self.frame_size || self.src.is_none() {
            self.staging = None;
            self.src = None;
            self.bound = None;
            self.frame_size = 0;
            self.src = Some(Buffer::new(&self.ctx, size, U::STORAGE_BUFFER | U::TRANSFER_DST, false)?);
            self.frame_size = size;
        }
        self.gpu_frame = Some(frame);
        self.lens_px = lens_px;
        self.dirty = false;
        self.has_frame = true;
        Ok(())
    }

    /// Stage a side-by-side NV12 frame (2·lens_px × lens_px luma, then interleaved chroma).
    /// It is copied to the GPU by the next [`render`](Self::render).
    pub fn upload(&mut self, lens_px: u32, nv12: &[u8]) -> Result<()> {
        self.gpu_frame = None;
        let s = lens_px as usize;
        let size = 2 * s * s * 3 / 2;
        if nv12.len() < size {
            bail!("NV12 frame has {} bytes, expected {size} for lens_px {lens_px}", nv12.len());
        }
        if size != self.frame_size || self.staging.is_none() || self.src.is_none() {
            self.staging = None;
            self.src = None;
            self.bound = None;
            self.frame_size = 0;
            self.staging = Some(Buffer::new(&self.ctx, size, U::TRANSFER_SRC, true)?);
            self.src = Some(Buffer::new(&self.ctx, size, U::STORAGE_BUFFER | U::TRANSFER_DST, false)?);
            self.frame_size = size;
        }
        self.staging.as_mut().unwrap().write(&nv12[..size], 0)?;
        self.lens_px = lens_px;
        self.dirty = true;
        self.has_frame = true;
        Ok(())
    }

    /// Render the current frame; returns the result (valid until the next call on this renderer).
    /// `view` is the row-major view→body rotation; `supersample` overrides [`supersampling`].
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        view: &Mat3,
        fov_deg: f64,
        proj: Projection,
        width: u32,
        height: u32,
        fmt: PixFmt,
        supersample: Option<u32>,
    ) -> Result<&[u8]> {
        if !self.has_frame {
            bail!("no frame uploaded");
        }
        if width == 0 || height == 0 {
            bail!("empty output size {width}x{height}");
        }
        if fmt != PixFmt::Rgba && (!width.is_multiple_of(4) || !height.is_multiple_of(2)) {
            bail!("YUV output needs a width divisible by 4 and an even height");
        }
        let n_out = fmt.frame_bytes(width as usize, height as usize);
        if self.dst.as_ref().is_none_or(|b| b.size() < n_out) {
            self.dst = None;
            self.readback = None;
            self.bound = None;
            self.dst = Some(Buffer::new(&self.ctx, n_out, U::STORAGE_BUFFER | U::TRANSFER_SRC, false)?);
            self.readback = Some(Buffer::new(&self.ctx, n_out, U::TRANSFER_DST, true)?);
        }
        let gpu_frame = self.gpu_frame.take();
        let (src, dst) = (self.src.as_ref().unwrap(), self.dst.as_ref().unwrap());
        if self.bound != Some((src.handle(), dst.handle())) {
            self.kernel.bind(&[src, dst, &self.params])?;
            self.bound = Some((src.handle(), dst.handle()));
        }

        let n = supersample.unwrap_or_else(|| supersampling(proj, fov_deg, width, self.lens_px));
        let mut block = self.lens_block.clone();
        let m = view;
        shader::pack_value(&mut block, "u_view0", &[m[0][0], m[0][1], m[0][2], 0.0]);
        shader::pack_value(&mut block, "u_view1", &[m[1][0], m[1][1], m[1][2], 0.0]);
        shader::pack_value(&mut block, "u_view2", &[m[2][0], m[2][1], m[2][2], 0.0]);
        shader::pack_value(
            &mut block,
            "u_dims",
            &[2.0 * self.lens_px as f64, self.lens_px as f64, width as f64, height as f64],
        );
        shader::pack_value(
            &mut block,
            "u_mode",
            &[
                shader::projection_code(proj) as f64,
                shader::out_format_code(fmt) as f64,
                if self.full_range { 1.0 } else { 0.0 },
                n as f64,
            ],
        );
        shader::pack_value(&mut block, "u_fov", &[fov_deg.to_radians()]);
        shader::pack_value(&mut block, "u_aspect", &[width as f64 / height.max(1) as f64]);
        shader::pack_value(&mut block, "u_lens_size", &[self.lens_px as f64]);
        shader::pack_value(&mut block, "u_rolling", &self.rolling);
        self.params.write(&block, 0)?;

        let groups = [
            width.div_ceil(shader::BLOCK_W * shader::LOCAL_X),
            height.div_ceil(shader::BLOCK_H * shader::LOCAL_Y),
            1,
        ];
        let staging = self.staging.as_ref();
        let readback = self.readback.as_ref().unwrap();
        if let Some(mut frame) = gpu_frame {
            let srcs = frame.acquire()?;
            let src_buf = src.handle();
            let record = |dev: &ash::Device, cmd: vk::CommandBuffer| unsafe {
                for img in &srcs {
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(img.planes.iter().fold(vk::ImageAspectFlags::empty(), |a, p| a | p.aspect))
                        .level_count(1)
                        .layer_count(1);
                    let barrier = [vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(img.old_layout)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .subresource_range(range)];
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &barrier,
                    );
                    let regions: Vec<vk::BufferImageCopy> = img
                        .planes
                        .iter()
                        .map(|p| vk::BufferImageCopy {
                            buffer_offset: p.buffer_offset,
                            buffer_row_length: p.buffer_row_length,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers::default().aspect_mask(p.aspect).layer_count(1),
                            image_offset: vk::Offset3D::default(),
                            image_extent: vk::Extent3D { width: p.width, height: p.height, depth: 1 },
                        })
                        .collect();
                    dev.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, src_buf, &regions);
                }
            };
            let waits: Vec<_> = srcs.iter().filter_map(|i| i.wait).collect();
            let signals: Vec<_> = srcs.iter().filter_map(|i| i.signal).collect();
            let r = self.kernel.run_ext(groups, &[], &[(dst, readback, n_out)], Some(&record), &waits, &signals);
            frame.release(r.is_ok());
            r?;
        } else {
            let before: &[crate::vk::Copy] = if self.dirty { &[(staging.unwrap(), src, self.frame_size)] } else { &[] };
            self.kernel.run(groups, before, &[(dst, readback, n_out)])?;
        }
        self.dirty = false;
        Ok(self.readback.as_ref().unwrap().view(n_out))
    }
}

/// One plane of a GPU image and where it goes in the side-by-side NV12 buffer.
pub struct PlaneCopy {
    pub aspect: vk::ImageAspectFlags,
    pub buffer_offset: u64,
    /// Buffer row length in texels of this plane's format (0 = tightly packed).
    pub buffer_row_length: u32,
    pub width: u32,
    pub height: u32,
}

/// A decoded image to copy from, with the timeline semaphore that guards it.
pub struct ImageSource {
    pub image: vk::Image,
    pub old_layout: vk::ImageLayout,
    pub planes: Vec<PlaneCopy>,
    /// Wait for this (semaphore, value) before reading.
    pub wait: Option<(vk::Semaphore, u64)>,
    /// Signal this (semaphore, value) when done.
    pub signal: Option<(vk::Semaphore, u64)>,
}

/// A frame that lives on the renderer's GPU (see [`Renderer::upload_gpu`]).
pub trait GpuFrame: Send {
    /// Lock the frame and describe its images; called right before recording.
    fn acquire(&mut self) -> Result<Vec<ImageSource>>;
    /// After submission: the images are now in TRANSFER_SRC_OPTIMAL and, if
    /// `submitted`, their semaphores were signalled. Unlock the frame.
    fn release(&mut self, submitted: bool);
}
