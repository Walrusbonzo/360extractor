//! Frame sources: in-process Vulkan Video decoding (frames stay on the GPU) or
//! the ffmpeg subprocess pipe (frames come through the CPU).

use std::time::Duration;

use anyhow::Result;
use ext360_core::insv::InsvInfo;
use ext360_gpu::Renderer;
use ext360_media::{Frame, FrameReader, HwAccel};

/// How frames are decoded for a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decode {
    /// In-process with FFmpeg's libraries on the renderer's Vulkan device.
    InProcess,
    /// An ffmpeg subprocess with this backend, frames piped through the CPU.
    Pipe(HwAccel),
}

impl Decode {
    /// Pick the decode path. `pref` is the user's backend choice (None = auto):
    /// auto and Vulkan use in-process decoding when this file and GPU allow it.
    pub fn choose(info: &InsvInfo, pref: Option<HwAccel>) -> (Decode, Option<String>) {
        let note = if matches!(pref, None | Some(HwAccel::Vulkan)) {
            match ext360_av::unsupported_reason(info) {
                None => return (Decode::InProcess, None),
                Some(why) => Some(format!("in-process decoding not used: {why}")),
            }
        } else {
            None
        };
        (Decode::Pipe(ext360_media::detect_hwaccel(info, pref)), note)
    }

    pub fn label(self) -> &'static str {
        match self {
            Decode::InProcess => "GPU (Vulkan, in-process)",
            Decode::Pipe(hw) => hw.short_label(),
        }
    }

    /// The backend an ffmpeg subprocess would use (for the pipe fallback).
    pub fn pipe_hw(self) -> HwAccel {
        match self {
            Decode::InProcess => HwAccel::Vulkan,
            Decode::Pipe(hw) => hw,
        }
    }
}

pub enum Decoded {
    Cpu(Frame),
    Gpu(ext360_av::NativeFrame),
}

impl Decoded {
    pub fn index(&self) -> u64 {
        match self {
            Decoded::Cpu(f) => f.index,
            Decoded::Gpu(f) => f.index,
        }
    }

    /// Hand the frame to the renderer (a GPU frame is copied on the GPU at the next render).
    pub fn upload(self, r: &mut Renderer) -> Result<()> {
        match self {
            Decoded::Cpu(f) => r.upload(f.lens_px, &f.data),
            Decoded::Gpu(f) => r.upload_gpu(f.lens_px, f.frame),
        }
    }
}

pub enum Reader {
    Pipe(FrameReader),
    Native(ext360_av::NativeReader),
}

/// No frame arrived within the timeout.
pub struct Timeout;

impl Reader {
    /// Decode from `start_index`. `lens_px` only applies to the pipe (in-process
    /// decoding is always at full resolution).
    pub fn open(
        info: &InsvInfo,
        start_index: u64,
        lens_px: u32,
        decode: Decode,
        frames: Option<u64>,
        queue_size: usize,
        accurate: bool,
    ) -> Result<Reader> {
        Ok(match decode {
            Decode::InProcess => {
                Reader::Native(ext360_av::NativeReader::new(info, start_index, frames, queue_size, accurate)?)
            }
            Decode::Pipe(hw) => Reader::Pipe(FrameReader::new(info, start_index, lens_px, hw, frames, queue_size, accurate)?),
        })
    }

    /// Ok(None) at the end of the stream (check [`error`](Self::error)).
    pub fn get(&self, timeout: Option<Duration>) -> Result<Option<Decoded>, Timeout> {
        match self {
            Reader::Pipe(r) => r.get(timeout).map(|f| f.map(Decoded::Cpu)).map_err(|_| Timeout),
            Reader::Native(r) => r.get(timeout).map(|f| f.map(Decoded::Gpu)).map_err(|_| Timeout),
        }
    }

    pub fn error(&self) -> String {
        match self {
            Reader::Pipe(r) => r.error(),
            Reader::Native(r) => r.error(),
        }
    }

    pub fn close(&mut self) {
        match self {
            Reader::Pipe(r) => r.close(),
            Reader::Native(r) => r.close(),
        }
    }
}
