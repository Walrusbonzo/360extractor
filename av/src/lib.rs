//! In-process decoding with FFmpeg's libraries, straight onto the GPU.
//!
//! FFmpeg creates one Vulkan device ([`init`]); the renderer
//! ([`ext360_gpu`]) is installed on that same device. Both lens tracks are
//! decoded with Vulkan Video into images on that device, and the renderer
//! copies them GPU-to-GPU into its side-by-side input buffer. Nothing is
//! downloaded to the CPU, piped, or uploaded again.
//!
//! The ffmpeg-subprocess path (`ext360-media`) stays as the fallback for
//! files or machines this can't handle (10-bit video, no Vulkan Video decode).

#![allow(clippy::missing_safety_doc)]

pub mod sys {
    #![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code, unnecessary_transmutes, clippy::all)]
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

mod decode;

use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, bail, Result};
use ash::vk::{self, Handle};
use ext360_gpu::{Context, ExternalDevice};

pub use decode::{NativeFrame, NativeReader, Timeout};

/// FFmpeg error code to text.
pub(crate) fn av_err(code: i32) -> String {
    let mut buf = [0 as std::ffi::c_char; 256];
    unsafe { sys::av_strerror(code, buf.as_mut_ptr(), buf.len()) };
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

/// A raw pointer that may cross threads (FFmpeg objects guarded by FFmpeg's own locks).
#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// FFmpeg's Vulkan device, shared with the renderer for the life of the process.
pub struct VulkanDevice {
    /// AVBufferRef of the AVHWDeviceContext (never freed).
    pub(crate) device_ref: SendPtr<sys::AVBufferRef>,
    /// Codec operations some queue family can decode (VkVideoCodecOperationFlagsKHR).
    decode_ops: u32,
}

static DEVICE: OnceLock<Result<VulkanDevice, String>> = OnceLock::new();

/// Create FFmpeg's Vulkan device and install it as the renderer's device.
///
/// Call this before any renderer is created. Returns an error (and leaves the
/// renderer to create its own device) if FFmpeg can't make a usable device,
/// or if `EXT360_NATIVE_DECODE=0`.
pub fn init() -> Result<&'static VulkanDevice> {
    DEVICE
        .get_or_init(|| {
            if std::env::var("EXT360_NATIVE_DECODE").as_deref() == Ok("0") {
                return Err("disabled by EXT360_NATIVE_DECODE=0".into());
            }
            if Context::current().is_some() {
                return Err("a renderer already exists on another Vulkan device".into());
            }
            create_device().map_err(|e| format!("{e:#}"))
        })
        .as_ref()
        .map_err(|e| anyhow!("{e}"))
}

fn create_device() -> Result<VulkanDevice> {
    unsafe { sys::av_log_set_level(sys::AV_LOG_ERROR as i32) };
    let mut dev: *mut sys::AVBufferRef = ptr::null_mut();
    let index = std::env::var("EXT360_VULKAN_DEVICE").ok().filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()));
    let name = index.map(|s| CString::new(s).unwrap());
    let r = unsafe {
        sys::av_hwdevice_ctx_create(
            &mut dev,
            sys::AV_HWDEVICE_TYPE_VULKAN,
            name.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            ptr::null_mut(),
            0,
        )
    };
    if r < 0 {
        bail!("FFmpeg could not create a Vulkan device: {}", av_err(r));
    }
    let hw = unsafe { &*((*dev).data as *const sys::AVHWDeviceContext) };
    let vkctx = unsafe { &*(hw.hwctx as *const sys::AVVulkanDeviceContext) };

    // Pick a compute queue, preferring a compute-only (async compute) family as
    // the standalone renderer does; note which codecs can be decoded.
    let qfs = &vkctx.qf[..vkctx.nb_qf.max(0) as usize];
    let mut decode_ops = 0u32;
    for q in qfs {
        if q.flags & vk::QueueFlags::VIDEO_DECODE_KHR.as_raw() != 0 {
            decode_ops |= q.video_caps;
        }
    }
    let compute = |q: &&sys::AVVulkanDeviceQueueFamily| q.flags & vk::QueueFlags::COMPUTE.as_raw() != 0;
    let graphics = |q: &&sys::AVVulkanDeviceQueueFamily| q.flags & vk::QueueFlags::GRAPHICS.as_raw() != 0;
    let qf = qfs
        .iter()
        .filter(compute)
        .find(|q| !graphics(q))
        .or_else(|| qfs.iter().find(compute))
        .ok_or_else(|| anyhow!("FFmpeg's Vulkan device has no compute queue"))?;
    let qf_index = qf.idx as u32;

    let gipa: vk::PFN_vkGetInstanceProcAddr = unsafe {
        std::mem::transmute::<_, vk::PFN_vkGetInstanceProcAddr>(
            vkctx.get_proc_addr.ok_or_else(|| anyhow!("FFmpeg's Vulkan device has no vkGetInstanceProcAddr"))?,
        )
    };
    let lock_fn = vkctx.lock_queue;
    let unlock_fn = vkctx.unlock_queue;
    let hwp = SendPtr(hw as *const _ as *mut sys::AVHWDeviceContext);
    let queue_lock: ext360_gpu::QueueLock = Box::new(move |lock: bool| {
        let hwp = hwp;
        unsafe {
            if lock {
                if let Some(f) = lock_fn {
                    f(hwp.0, qf_index, 0)
                }
            } else if let Some(f) = unlock_fn {
                f(hwp.0, qf_index, 0)
            }
        }
    });
    let ext = ExternalDevice {
        get_instance_proc_addr: gipa,
        instance: vk::Instance::from_raw(vkctx.inst as u64),
        physical: vk::PhysicalDevice::from_raw(vkctx.phys_dev as u64),
        device: vk::Device::from_raw(vkctx.act_dev as u64),
        queue_family: qf_index,
        queue_index: 0,
        queue_flags: vk::DeviceQueueCreateFlags::from_raw(vkctx.queue_flags as u32),
        queue_lock: Some(queue_lock),
    };
    Context::install(Arc::new(unsafe { Context::from_external(ext)? }));
    Ok(VulkanDevice { device_ref: SendPtr(dev), decode_ops })
}

impl VulkanDevice {
    /// Whether this device can decode the codec (ffprobe name, e.g. "hevc").
    pub fn can_decode(&self, codec: &str) -> bool {
        let op = match codec {
            "hevc" => vk::VideoCodecOperationFlagsKHR::DECODE_H265,
            "h264" => vk::VideoCodecOperationFlagsKHR::DECODE_H264,
            "av1" => vk::VideoCodecOperationFlagsKHR::DECODE_AV1,
            _ => return false,
        };
        self.decode_ops & op.as_raw() != 0
    }
}

/// Why `info` can't be decoded in-process (None = it can).
pub fn unsupported_reason(info: &ext360_core::insv::InsvInfo) -> Option<String> {
    let dev = match init() {
        Ok(d) => d,
        Err(e) => return Some(format!("no shared Vulkan device ({e})")),
    };
    for s in &info.video_streams {
        if !dev.can_decode(&s.codec) {
            return Some(format!("this GPU has no Vulkan Video decoder for {}", s.codec));
        }
    }
    match decode::is_8bit_420(info) {
        Ok(true) => None,
        Ok(false) => Some("the video isn't 8-bit 4:2:0".into()),
        Err(e) => Some(format!("{e:#}")),
    }
}

pub(crate) fn pix_fmt_name(f: i32) -> String {
    let p = unsafe { sys::av_get_pix_fmt_name(f) };
    if p.is_null() {
        format!("#{f}")
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}
