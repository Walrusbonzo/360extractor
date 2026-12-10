//! Demux + Vulkan Video decode of the lens track(s), on a background thread.

use std::collections::VecDeque;
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk::{self, Handle};
use ext360_core::insv::{InsvInfo, Layout};
use ext360_gpu::{GpuFrame, ImageSource, PlaneCopy};

use crate::{av_err, init, pix_fmt_name, sys, SendPtr};

/// -MKTAG('E','O','F',' ')
const AVERROR_EOF: i32 = -0x2046_4F45;
const EAGAIN: i32 = -11;
const NOPTS: i64 = i64::MIN;

/// An owned AVFrame.
struct AvFrame(*mut sys::AVFrame);
unsafe impl Send for AvFrame {}

impl Drop for AvFrame {
    fn drop(&mut self) {
        unsafe { sys::av_frame_free(&mut self.0) };
    }
}

struct Input(*mut sys::AVFormatContext);

impl Input {
    fn open(path: &std::path::Path) -> Result<Input> {
        let c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| anyhow!("path contains NUL"))?;
        let mut fmt: *mut sys::AVFormatContext = ptr::null_mut();
        let r = unsafe { sys::avformat_open_input(&mut fmt, c.as_ptr(), ptr::null(), ptr::null_mut()) };
        if r < 0 {
            bail!("opening {}: {}", path.display(), av_err(r));
        }
        Ok(Input(fmt))
    }

    /// Stream `i` (owned by the format context, valid while it is open).
    fn stream(&self, i: usize) -> Result<*mut sys::AVStream> {
        let f = unsafe { &*self.0 };
        if i >= f.nb_streams as usize {
            bail!("stream {i} not found");
        }
        Ok(unsafe { *f.streams.add(i) })
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        unsafe { sys::avformat_close_input(&mut self.0) };
    }
}

/// Whether every lens track is 8-bit 4:2:0 (what the GPU path handles), from the
/// codec configuration in the file header (no decoding needed).
pub(crate) fn is_8bit_420(info: &InsvInfo) -> Result<bool> {
    let input = Input::open(&info.path)?;
    for s in &info.video_streams {
        let par = unsafe { &*(*input.stream(s.index as usize)?).codecpar };
        if par.format >= 0 {
            if par.format != sys::AV_PIX_FMT_YUV420P && par.format != sys::AV_PIX_FMT_YUVJ420P {
                return Ok(false);
            }
            continue;
        }
        let extra = if par.extradata.is_null() {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(par.extradata, par.extradata_size.max(0) as usize) }
        };
        let ok = match par.codec_id {
            // hvcC: chroma_format_idc in byte 16, bit_depth_luma_minus8 in byte 17.
            sys::AV_CODEC_ID_HEVC => extra.len() > 18 && extra[0] == 1 && extra[16] & 3 == 1 && extra[17] & 7 == 0 && extra[18] & 7 == 0,
            // avcC: profile_idc in byte 1; High 10 / 4:2:2 / 4:4:4 profiles are 100+ (but High itself, 100, is 8-bit 4:2:0).
            sys::AV_CODEC_ID_H264 => extra.len() > 1 && extra[0] == 1 && extra[1] <= 100,
            _ => false,
        };
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

unsafe extern "C" fn pick_vulkan(_ctx: *mut sys::AVCodecContext, fmts: *const sys::AVPixelFormat) -> sys::AVPixelFormat {
    let mut p = fmts;
    unsafe {
        while *p != sys::AV_PIX_FMT_NONE {
            if *p == sys::AV_PIX_FMT_VULKAN {
                return sys::AV_PIX_FMT_VULKAN;
            }
            p = p.add(1);
        }
    }
    sys::AV_PIX_FMT_NONE
}

struct StreamDec {
    index: i32,
    ctx: *mut sys::AVCodecContext,
    /// Stream time base as seconds per tick.
    tb: f64,
    start: i64,
    eof: bool,
    queue: VecDeque<(i64, AvFrame)>,
}

impl Drop for StreamDec {
    fn drop(&mut self) {
        self.queue.clear();
        unsafe { sys::avcodec_free_context(&mut self.ctx) };
    }
}

struct Decoder {
    // Field order matters: decoders and packet go before the input they read from.
    streams: Vec<StreamDec>,
    pkt: *mut sys::AVPacket,
    input: Input,
    fps: f64,
    target: i64,
    accurate: bool,
    flushed: bool,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { sys::av_packet_free(&mut self.pkt) };
    }
}

impl Decoder {
    fn new(info: &InsvInfo, start_index: u64, accurate: bool) -> Result<Decoder> {
        let dev = init()?;
        let input = Input::open(&info.path)?;
        let wanted: Vec<i32> = info.video_streams.iter().map(|s| s.index as i32).collect();
        let nb = unsafe { (*input.0).nb_streams } as usize;
        for i in 0..nb {
            if !wanted.contains(&(i as i32)) {
                unsafe { (*input.stream(i)?).discard = sys::AVDISCARD_ALL };
            }
        }
        let mut streams = Vec::new();
        for &idx in &wanted {
            let st = unsafe { &*input.stream(idx as usize)? };
            let par = st.codecpar;
            let codec = unsafe { sys::avcodec_find_decoder((*par).codec_id) };
            if codec.is_null() {
                bail!("no decoder for stream {idx}");
            }
            let ctx = unsafe { sys::avcodec_alloc_context3(codec) };
            if ctx.is_null() {
                bail!("out of memory");
            }
            let sd = StreamDec {
                index: idx,
                ctx,
                tb: st.time_base.num as f64 / st.time_base.den.max(1) as f64,
                start: if st.start_time != NOPTS { st.start_time } else { 0 },
                eof: false,
                queue: VecDeque::new(),
            };
            unsafe {
                let r = sys::avcodec_parameters_to_context(ctx, par);
                if r < 0 {
                    bail!("decoder setup: {}", av_err(r));
                }
                (*ctx).hw_device_ctx = sys::av_buffer_ref(dev.device_ref.0);
                (*ctx).get_format = Some(pick_vulkan);
                (*ctx).extra_hw_frames = 12;
                (*ctx).pkt_timebase = st.time_base;
                let r = sys::avcodec_open2(ctx, codec, ptr::null_mut());
                if r < 0 {
                    bail!("opening the Vulkan decoder: {}", av_err(r));
                }
            }
            streams.push(sd);
        }
        let pkt = unsafe { sys::av_packet_alloc() };
        let mut d = Decoder { streams, pkt, input, fps: info.fps.as_f64(), target: 0, accurate, flushed: false };
        d.seek(start_index as i64)?;
        Ok(d)
    }

    fn seek(&mut self, index: i64) -> Result<()> {
        self.target = index;
        if index > 0 {
            let start = unsafe { (*self.input.0).start_time };
            let base = if start != NOPTS { start } else { 0 };
            let ts = base + (index as f64 / self.fps * 1e6).round() as i64;
            let r = unsafe { sys::avformat_seek_file(self.input.0, -1, i64::MIN, ts, ts, 0) };
            if r < 0 {
                bail!("seeking: {}", av_err(r));
            }
        }
        for s in &mut self.streams {
            unsafe { sys::avcodec_flush_buffers(s.ctx) };
            s.queue.clear();
            s.eof = false;
        }
        self.flushed = false;
        Ok(())
    }

    /// Move every frame the decoder of stream `k` has ready into its queue.
    fn receive(&mut self, k: usize) -> Result<()> {
        let (fps, target, accurate) = (self.fps, self.target, self.accurate);
        let s = &mut self.streams[k];
        loop {
            let f = AvFrame(unsafe { sys::av_frame_alloc() });
            let r = unsafe { sys::avcodec_receive_frame(s.ctx, f.0) };
            if r == EAGAIN {
                return Ok(());
            }
            if r == AVERROR_EOF {
                s.eof = true;
                return Ok(());
            }
            if r < 0 {
                bail!("decoding: {}", av_err(r));
            }
            let fr = unsafe { &*f.0 };
            let pts = if fr.best_effort_timestamp != NOPTS { fr.best_effort_timestamp } else { fr.pts };
            let idx = ((pts - s.start) as f64 * s.tb * fps).round() as i64;
            if accurate && idx < target {
                continue;
            }
            s.queue.push_back((idx, f));
        }
    }

    fn send(&mut self, k: usize, pkt: *const sys::AVPacket) -> Result<()> {
        loop {
            let r = unsafe { sys::avcodec_send_packet(self.streams[k].ctx, pkt) };
            if r == EAGAIN {
                self.receive(k)?;
                continue;
            }
            if r < 0 && r != AVERROR_EOF {
                bail!("decoding: {}", av_err(r));
            }
            return Ok(());
        }
    }

    /// The next frame of every lens track, with the frame index.
    fn next(&mut self) -> Result<Option<(i64, Vec<AvFrame>)>> {
        loop {
            if self.streams.iter().all(|s| !s.queue.is_empty()) {
                let max = self.streams.iter().map(|s| s.queue[0].0).max().unwrap();
                if self.streams.iter().all(|s| s.queue[0].0 == max) {
                    let frames = self.streams.iter_mut().map(|s| s.queue.pop_front().unwrap().1).collect();
                    return Ok(Some((max, frames)));
                }
                // A track is missing a frame: drop the unmatched ones.
                for s in &mut self.streams {
                    while s.queue.front().is_some_and(|q| q.0 < max) {
                        s.queue.pop_front();
                    }
                }
                continue;
            }
            if self.flushed {
                if self.streams.iter().all(|s| s.eof || !s.queue.is_empty()) {
                    return Ok(None);
                }
                for k in 0..self.streams.len() {
                    self.receive(k)?;
                }
                continue;
            }
            let r = unsafe { sys::av_read_frame(self.input.0, self.pkt) };
            if r < 0 {
                if r != AVERROR_EOF {
                    eprintln!("ext360: reading stopped early: {}", av_err(r));
                }
                for k in 0..self.streams.len() {
                    self.send(k, ptr::null())?;
                    self.receive(k)?;
                }
                self.flushed = true;
                continue;
            }
            let si = unsafe { (*self.pkt).stream_index };
            if let Some(k) = self.streams.iter().position(|s| s.index == si) {
                let res = self.send(k, self.pkt);
                unsafe { sys::av_packet_unref(self.pkt) };
                res?;
                self.receive(k)?;
            } else {
                unsafe { sys::av_packet_unref(self.pkt) };
            }
        }
    }
}

/// Decoded lens images on the GPU, in the renderer's side-by-side layout.
struct VkFrames {
    frames: Vec<AvFrame>,
    lens_px: u32,
    sbs: bool,
    locked: Vec<(SendPtr<sys::AVHWFramesContext>, SendPtr<sys::AVVkFrame>, usize)>,
}

impl VkFrames {
    unsafe fn sources(&mut self) -> Result<Vec<ImageSource>> {
        let s = self.lens_px as u64;
        let mut out = Vec::new();
        for (k, f) in self.frames.iter().enumerate() {
            let fr = unsafe { &*f.0 };
            if fr.format != sys::AV_PIX_FMT_VULKAN || fr.hw_frames_ctx.is_null() {
                bail!("decoder returned {} instead of Vulkan frames", pix_fmt_name(fr.format));
            }
            let fc = unsafe { (*fr.hw_frames_ctx).data } as *mut sys::AVHWFramesContext;
            let sw = unsafe { (*fc).sw_format };
            if sw != sys::AV_PIX_FMT_NV12 {
                bail!("decoded frames are {}, not 8-bit NV12", pix_fmt_name(sw));
            }
            let vkfc = unsafe { (*fc).hwctx } as *mut sys::AVVulkanFramesContext;
            let vkf = fr.data[0] as *mut sys::AVVkFrame;
            if let Some(lock) = unsafe { (*vkfc).lock_frame } {
                unsafe { lock(fc, vkf) };
            }
            let (w, h) = (fr.width as u32, fr.height as u32);
            let x0 = if self.sbs { 0 } else { k as u64 * s };
            let y_size = 2 * s * s;
            let vf = unsafe { &*vkf };
            let two_images = vf.img[1] as u64 != 0;
            let n_img = if two_images { 2 } else { 1 };
            self.locked.push((SendPtr(fc), SendPtr(vkf), n_img));
            let luma = PlaneCopy {
                aspect: if two_images { vk::ImageAspectFlags::COLOR } else { vk::ImageAspectFlags::PLANE_0 },
                buffer_offset: x0,
                buffer_row_length: (2 * s) as u32,
                width: w,
                height: h,
            };
            let chroma = PlaneCopy {
                aspect: if two_images { vk::ImageAspectFlags::COLOR } else { vk::ImageAspectFlags::PLANE_1 },
                buffer_offset: y_size + x0,
                buffer_row_length: s as u32, // two-byte texels: 2S bytes per row
                width: w / 2,
                height: h / 2,
            };
            let src = |i: usize, planes: Vec<PlaneCopy>| ImageSource {
                image: vk::Image::from_raw(vf.img[i] as u64),
                old_layout: vk::ImageLayout::from_raw(vf.layout[i] as i32),
                planes,
                wait: (vf.sem[i] as u64 != 0).then(|| (vk::Semaphore::from_raw(vf.sem[i] as u64), vf.sem_value[i])),
                signal: (vf.sem[i] as u64 != 0).then(|| (vk::Semaphore::from_raw(vf.sem[i] as u64), vf.sem_value[i] + 1)),
            };
            if two_images {
                out.push(src(0, vec![luma]));
                out.push(src(1, vec![chroma]));
            } else {
                out.push(src(0, vec![luma, chroma]));
            }
        }
        Ok(out)
    }

    fn unlock(&mut self, submitted: bool) {
        for (fc, vkf, n) in self.locked.drain(..) {
            unsafe {
                if submitted {
                    let f = &mut *vkf.0;
                    for i in 0..n {
                        f.sem_value[i] += 1;
                        f.layout[i] = vk::ImageLayout::TRANSFER_SRC_OPTIMAL.as_raw() as _;
                        f.access[i] = vk::AccessFlags2::TRANSFER_READ.as_raw() as _;
                    }
                }
                let vkfc = (*fc.0).hwctx as *mut sys::AVVulkanFramesContext;
                if let Some(unlock) = (*vkfc).unlock_frame {
                    unlock(fc.0, vkf.0);
                }
            }
        }
    }
}

impl GpuFrame for VkFrames {
    fn acquire(&mut self) -> Result<Vec<ImageSource>> {
        let r = unsafe { self.sources() };
        if r.is_err() {
            self.unlock(false);
        }
        r
    }

    fn release(&mut self, submitted: bool) {
        self.unlock(submitted);
    }
}

impl Drop for VkFrames {
    fn drop(&mut self) {
        self.unlock(false);
    }
}

/// One decoded frame (both lenses), still on the GPU.
pub struct NativeFrame {
    pub index: u64,
    pub lens_px: u32,
    pub frame: Box<dyn GpuFrame>,
}

/// [`NativeReader::get`] timed out before a frame (or end of stream) arrived.
#[derive(Debug)]
pub struct Timeout;

/// Decodes frames from `start_index` on a background thread (like
/// `ext360_media::FrameReader`, but frames stay on the GPU at full resolution).
pub struct NativeReader {
    rx: Option<Receiver<NativeFrame>>,
    stop: Arc<AtomicBool>,
    error: Arc<Mutex<String>>,
    handle: Option<JoinHandle<()>>,
}

impl NativeReader {
    pub fn new(info: &InsvInfo, start_index: u64, frames: Option<u64>, queue_size: usize, accurate: bool) -> Result<NativeReader> {
        let (tx, rx) = mpsc::sync_channel(queue_size.max(1));
        let stop = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(String::new()));
        let info2 = info.clone();
        let (stop2, error2) = (stop.clone(), error.clone());
        let handle = thread::Builder::new()
            .name("ext360-decode".into())
            .spawn(move || {
                if let Err(e) = run(&info2, start_index, frames, accurate, &tx, &stop2) {
                    *error2.lock().unwrap() = format!("{e:#}");
                }
            })
            .context("starting the decoder thread")?;
        Ok(NativeReader { rx: Some(rx), stop, error, handle: Some(handle) })
    }

    /// The next frame; Ok(None) at the end (or after an error, see [`error`](Self::error)).
    pub fn get(&self, timeout: Option<Duration>) -> Result<Option<NativeFrame>, Timeout> {
        let rx = self.rx.as_ref().unwrap();
        match timeout {
            Some(t) => match rx.recv_timeout(t) {
                Ok(f) => Ok(Some(f)),
                Err(RecvTimeoutError::Timeout) => Err(Timeout),
                Err(RecvTimeoutError::Disconnected) => Ok(None),
            },
            None => Ok(rx.recv().ok()),
        }
    }

    pub fn error(&self) -> String {
        self.error.lock().unwrap().clone()
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.rx = None; // unblocks a full channel
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for NativeReader {
    fn drop(&mut self) {
        self.close();
    }
}

fn run(
    info: &InsvInfo,
    start: u64,
    frames: Option<u64>,
    accurate: bool,
    tx: &SyncSender<NativeFrame>,
    stop: &AtomicBool,
) -> Result<()> {
    let sbs = info.layout == Layout::Sbs;
    let lens_px = info.lens_size;
    let mut dec = Decoder::new(info, start, accurate)?;
    let mut sent = 0u64;
    while frames.is_none_or(|n| sent < n) && !stop.load(Ordering::Relaxed) {
        let Some((idx, fr)) = dec.next()? else { break };
        let w = unsafe { (*fr[0].0).width } as u32;
        let px = if sbs { w / 2 } else { w };
        if px != lens_px {
            bail!("decoded lens images are {px} px, expected {lens_px}");
        }
        let f = NativeFrame {
            index: idx.max(0) as u64,
            lens_px,
            frame: Box::new(VkFrames { frames: fr, lens_px, sbs, locked: vec![] }),
        };
        if tx.send(f).is_err() {
            break;
        }
        sent += 1;
    }
    Ok(())
}
