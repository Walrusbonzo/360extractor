//! Vulkan compute renderer.
//!
//! [`Renderer`] reprojects side-by-side dual-fisheye NV12 frames into
//! rectilinear / stereographic / equirectangular views in RGBA, NV12 or 10-bit
//! planar YUV. All renderers share one process-wide [`vk::Context`] whose queue
//! submissions are serialised, so renderers may run on different threads.

pub mod render;
pub mod shader;
pub mod vk;

pub use render::{fine_supersampling, generic_lens_values, supersampling, GpuFrame, ImageSource, PlaneCopy, Renderer};
pub use vk::{Buffer, ComputeKernel, Context, ExternalDevice, QueueLock};
