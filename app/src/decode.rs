//! Frame sources: in-process Vulkan Video decoding (frames stay on the GPU) or
//! the ffmpeg subprocess pipe (frames come through the CPU). Photos are decoded
//! once and then repeated for as many frames as are asked for.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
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
    /// A photo: one JPEG, decoded on the CPU.
    Photo,
}

impl Decode {
    /// Pick the decode path. `pref` is the user's backend choice (None = auto):
    /// auto and Vulkan use in-process decoding when this file and GPU allow it.
    pub fn choose(info: &InsvInfo, pref: Option<HwAccel>) -> (Decode, Option<String>) {
        if info.photo {
            return (Decode::Photo, None);
        }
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
            Decode::Photo => "CPU (photo)",
        }
    }

    /// The backend an ffmpeg subprocess would use (for the pipe fallback).
    pub fn pipe_hw(self) -> HwAccel {
        match self {
            Decode::InProcess => HwAccel::Vulkan,
            Decode::Pipe(hw) => hw,
            Decode::Photo => HwAccel::None,
        }
    }
}

pub enum Decoded {
    Cpu(Frame),
    /// A photo standing in for frame `index`.
    Photo { index: u64, frame: Arc<Frame> },
    Gpu(ext360_av::NativeFrame),
}

impl Decoded {
    pub fn index(&self) -> u64 {
        match self {
            Decoded::Cpu(f) => f.index,
            Decoded::Photo { index, .. } => *index,
            Decoded::Gpu(f) => f.index,
        }
    }

    pub fn lens_px(&self) -> u32 {
        match self {
            Decoded::Cpu(f) => f.lens_px,
            Decoded::Photo { frame, .. } => frame.lens_px,
            Decoded::Gpu(f) => f.lens_px,
        }
    }

    /// Hand the frame to the renderer (a GPU frame is copied on the GPU at the next render).
    pub fn upload(self, r: &mut Renderer) -> Result<()> {
        match self {
            Decoded::Cpu(f) => r.upload(f.lens_px, &f.data),
            Decoded::Photo { frame, .. } => r.upload(frame.lens_px, &frame.data),
            Decoded::Gpu(f) => r.upload_gpu(f.lens_px, f.frame),
        }
    }
}

pub enum Reader {
    Pipe(FrameReader),
    Native(ext360_av::NativeReader),
    Photo(PhotoReader),
}

/// The last decoded photo, so that seeking, playing and exporting several clips
/// don't decode it again.
static PHOTO: Mutex<Option<(PathBuf, Arc<Frame>)>> = Mutex::new(None);

/// Repeats a photo as frames `next..end`.
pub struct PhotoReader {
    path: PathBuf,
    /// Decoding the JPEG (None if it was already decoded).
    reader: Option<FrameReader>,
    frame: RefCell<Option<Arc<Frame>>>,
    next: Cell<u64>,
    end: u64,
}

impl PhotoReader {
    fn new(info: &InsvInfo, start_index: u64, lens_px: u32, frames: Option<u64>) -> Result<PhotoReader> {
        let cached = PHOTO.lock().unwrap().as_ref().filter(|(p, f)| *p == info.path && f.lens_px == lens_px).map(|c| c.1.clone());
        let reader = match cached {
            Some(_) => None,
            None => Some(FrameReader::new(info, 0, lens_px, HwAccel::None, Some(1), 1, true)?),
        };
        let end = frames.map_or(info.nb_frames, |n| start_index + n);
        Ok(PhotoReader { path: info.path.clone(), reader, frame: RefCell::new(cached), next: Cell::new(start_index), end })
    }

    fn get(&self, timeout: Option<Duration>) -> Result<Option<Decoded>, Timeout> {
        let index = self.next.get();
        if index >= self.end {
            return Ok(None);
        }
        let mut slot = self.frame.borrow_mut();
        if slot.is_none() {
            let Some(r) = &self.reader else { return Ok(None) };
            let Some(f) = r.get(timeout).map_err(|_| Timeout)? else { return Ok(None) };
            let f = Arc::new(f);
            *PHOTO.lock().unwrap() = Some((self.path.clone(), f.clone()));
            *slot = Some(f);
        }
        self.next.set(index + 1);
        Ok(slot.clone().map(|frame| Decoded::Photo { index, frame }))
    }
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
            Decode::Photo => Reader::Photo(PhotoReader::new(info, start_index, lens_px, frames)?),
            Decode::Pipe(hw) => Reader::Pipe(FrameReader::new(info, start_index, lens_px, hw, frames, queue_size, accurate)?),
        })
    }

    /// Ok(None) at the end of the stream (check [`error`](Self::error)).
    pub fn get(&self, timeout: Option<Duration>) -> Result<Option<Decoded>, Timeout> {
        match self {
            Reader::Pipe(r) => r.get(timeout).map(|f| f.map(Decoded::Cpu)).map_err(|_| Timeout),
            Reader::Native(r) => r.get(timeout).map(|f| f.map(Decoded::Gpu)).map_err(|_| Timeout),
            Reader::Photo(r) => r.get(timeout),
        }
    }

    pub fn error(&self) -> String {
        match self {
            Reader::Pipe(r) => r.error(),
            Reader::Native(r) => r.error(),
            Reader::Photo(r) => r.reader.as_ref().map(FrameReader::error).unwrap_or_default(),
        }
    }

    pub fn close(&mut self) {
        match self {
            Reader::Pipe(r) => r.close(),
            Reader::Native(r) => r.close(),
            Reader::Photo(r) => {
                if let Some(r) = &mut r.reader {
                    r.close();
                }
            }
        }
    }
}
